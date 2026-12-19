#!/usr/bin/env python
"""PPE Detection System script."""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import yaml

from ppe import select as sel
from ppe import sources as src_mod
from ppe.assemble import (
    REPO, Corpus, active_sources, boxes_by_image, config_hash,
    derive_image_regions, grouping_identity, load_configs,
)
from ppe.labels import HEADS, REGION_ITEMS, UNKNOWN, build_target, derive_item_labels
from ppe.regions import (
    clip_box, containment, crop_with_replicate, jitter_box, pad_box,
    random_background_boxes,
)

FOLDS = ["train", "val", "test"]


def crop_cfg():
    return yaml.safe_load((REPO / "configs" / "cls.yaml").read_text(encoding="utf-8"))


def crop_relevant_corpus_cfg(corpus_cfg: dict) -> dict:
    """Project the corpus config down to what actually changes the crops.

    The cache is keyed on crop-generation parameters. Hashing
    the whole corpus config would also invalidate on detection-only flags like
    `link_mode`, silently discarding a valid multi-minute build for no reason --
    and an over-eager rebuild trains the habit of ignoring cache misses, which
    is exactly how a stale cache eventually slips through.
    """
    build = corpus_cfg.get("build", {})
    return {
        "dedup": corpus_cfg.get("dedup"),
        "split": corpus_cfg.get("split"),
        "caps": corpus_cfg.get("caps"),
        "sampling": corpus_cfg.get("sampling"),
        "build": {k: build.get(k) for k in
                  ("min_box_px", "hardhat_mode", "yunet_model",
                   "yunet_score", "hardhat_fallback_tf")},
        "scene_sampling": corpus_cfg.get("scene_sampling"),
        "crop_filters": corpus_cfg.get("crop_filters"),
    }


def mask_domain_weights(rows, corpus_cfg):
    """Decision 2: rebalance mask training data toward ~2:1 web:industrial.

    The ratio is computed over mask POSITIVES, not over every crop carrying a
    valid mask label. SH17 is declared dense for mask, so all 11,915 of its head
    crops become industrial `mask=0` negatives; counting those makes the corpus
    look 0.71:1 web:industrial and turns the reweighting into a no-op, when the
    thing decision 2 targets -- where the model sees masks actually being worn --
    is still heavily web-dominated.
    """
    web = set(corpus_cfg["sampling"]["web_sources"])
    ind = set(corpus_cfg["sampling"]["industrial_sources"])
    target = corpus_cfg["sampling"]["mask_domain_ratio_target"]

    def count(srcs, positives_only):
        n = 0
        for r in rows:
            if r["region"] != "head" or not r["is_region"]:
                continue
            if r.get("source") not in srcs:
                continue
            v = (r.get("items") or {}).get("mask", UNKNOWN)
            if v == UNKNOWN:
                continue
            if positives_only and int(v) != 1:
                continue
            n += 1
        return n

    pos_web, pos_ind = count(web, True), count(ind, True)
    all_web, all_ind = count(web, False), count(ind, False)
    weight = min(1.0, (target * max(pos_ind, 1)) / max(pos_web, 1))
    return {
        "basis": "mask positives",
        "web_positives": pos_web, "industrial_positives": pos_ind,
        "raw_ratio_positives": pos_web / max(pos_ind, 1),
        "web_labelled_all": all_web, "industrial_labelled_all": all_ind,
        "raw_ratio_all_labelled": all_web / max(all_ind, 1),
        "web_sample_weight": weight,
        "effective_ratio_positives": (pos_web * weight) / max(pos_ind, 1),
        "target": target,
    }


def _write_crop(img, box, out_path, size, pad):
    c = crop_with_replicate(img, pad_box(box, pad))
    if c.size == 0:
        return False
    c = cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return cv2.imwrite(str(out_path), c, [cv2.IMWRITE_JPEG_QUALITY, 92])


_face_det = None


def _crop_only_job(args):
    """Re-frame a box-less classification image into a pipeline-shaped head crop."""
    global _face_det
    (path, W, H, items, fold, uid, out_root, cfg, source,
     calib, model, score, seed) = args
    img = cv2.imread(str(path))
    if img is None:
        return None
    h, w = img.shape[:2]
    scale = 1.0
    if max(h, w) > 1280:
        scale = 1280 / max(h, w)
        img_s = cv2.resize(img, (int(w * scale), int(h * scale)))
    else:
        img_s = img
    ih, iw = img_s.shape[:2]
    if _face_det is None:
        _face_det = cv2.FaceDetectorYN.create(str(model), "", (iw, ih), score, 0.3, 5000)
    _face_det.setInputSize((iw, ih))
    _, f = _face_det.detect(img_s)
    if f is None or not len(f):
        return None
    k = int(np.argmax(f[:, -1]))
    fx1, fy1, fw, fh = (f[k, :4].astype(np.float64) / scale)
    C_H, C_W, C_TOP = calib
    head_h, head_w = C_H * fh, C_W * fw
    head_y1 = fy1 - C_TOP * head_h
    cx = fx1 + fw / 2
    box = np.array([cx - head_w / 2, head_y1, cx + head_w / 2, head_y1 + head_h])

    rng = np.random.default_rng(seed)
    jitter = cfg["jitter"] if fold == "train" else 0.0
    b = jitter_box(box, jitter, rng) if jitter else box
    b = clip_box(b, w, h)
    rel = f"head/{fold}/pos/{uid}.jpg"
    if not _write_crop(img, b, out_root / rel, cfg["input_size"], cfg["padding"]):
        return None
    return {"path": rel, "region": "head", "fold": fold, "is_region": True,
            "items": items, "source": source, "reframed_from_face": True}


def _detect_faces(img, model, score):
    """YuNet faces on a BGR image, rescaled back to native coordinates."""
    global _face_det
    h, w = img.shape[:2]
    scale = 1.0
    if max(h, w) > 1280:
        scale = 1280 / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    ih, iw = img.shape[:2]
    if _face_det is None:
        _face_det = cv2.FaceDetectorYN.create(str(model), "", (iw, ih), score, 0.3, 5000)
    _face_det.setInputSize((iw, ih))
    _, f = _face_det.detect(img)
    if f is None or not len(f):
        return np.zeros((0, 4))
    return f[:, :4].astype(np.float64) / scale


def _is_product_shot(box, faces, W, H, cfg):
    """Does this torso box look like a catalogue shot rather than a
    region cut from a scene?

    Two signals, both measured on Roboflow torso boxes: the box fills the frame, and no face sits
    above it. Either alone is weak -- workers photographed from behind have no
    face, and a close-up of a worker fills the frame -- but together they select
    catalogue shots at high precision.
    """
    x1, y1, x2, y2 = box
    area = max(x2 - x1, 0.0) * max(y2 - y1, 0.0) / max(W * H, 1)
    if area <= cfg["min_area_frac"]:
        return False
    if not cfg.get("require_no_face_above", True):
        return True
    for fx, fy, fw, fh in faces:
        fcx = fx + fw / 2.0
        if x1 <= fcx <= x2 and (fy + fh) <= y2 and fy <= y1 + 0.35 * (y2 - y1):
            return False
    return True


def _job(args):
    """Extract every crop for one image. Runs in a worker process."""
    (path, W, H, dets, label_boxes, dense, fold, uid, out_root, cfg,
     neg_cfg, seed, source, ps_cfg) = args
    img = cv2.imread(str(path))
    if img is None:
        return [], 0
    rng = np.random.default_rng(seed)
    size, pad = cfg["input_size"], cfg["padding"]
    jitter = cfg["jitter"] if fold == "train" else 0.0
    rows = []
    dropped = 0

    # product-shot filter: only pays for YuNet on images that actually have torso
    # regions and belong to a source where the person-box rule cannot be used
    if ps_cfg is not None and any(d["region"] == "torso" for d in dets):
        faces = _detect_faces(img, ps_cfg["model"], ps_cfg["score"])
        kept = []
        for det in dets:
            if det["region"] == "torso":
                items0 = derive_item_labels(
                    "torso", det.get("item"),
                    [lb["item"] for lb in label_boxes
                     if containment(np.asarray(lb["box"]),
                                    np.asarray(det["box"], dtype=np.float64)) > 0.5],
                    dense)
                is_pos = int(items0.get("vest", UNKNOWN)) == 1
                if (is_pos or not ps_cfg["positives_only"]) and \
                        _is_product_shot(det["box"], faces, W, H, ps_cfg):
                    dropped += 1
                    continue
            kept.append(det)
        dets = kept

    positives_by_region = defaultdict(list)
    for i, det in enumerate(dets):
        region = det["region"]
        if region not in HEADS:
            continue
        box = np.asarray(det["box"], dtype=np.float64)
        positives_by_region[region].append(box)
        overlapping = [lb["item"] for lb in label_boxes
                       if containment(np.asarray(lb["box"]), box) > 0.5]
        items = derive_item_labels(region, det.get("item"), overlapping, dense)
        b = jitter_box(box, jitter, rng) if jitter else box
        b = clip_box(b, W, H)
        rel = f"{region}/{fold}/pos/{uid}_{i:03d}.jpg"
        if _write_crop(img, b, out_root / rel, size, pad):
            rows.append({"path": rel, "region": region, "fold": fold,
                         "is_region": True, "items": items,
                         "source": det.get("source"), "native": det.get("native_class")})

    # ---- gate negatives ----------------------------------------
    occupied = [b for v in positives_by_region.values() for b in v]
    # cross-region: a hand crop is an is_head negative and vice versa
    for region in HEADS:
        others = [b for r, v in positives_by_region.items() if r != region for b in v]
        rng.shuffle(others)
        for j, box in enumerate(others[:neg_cfg["cross_region_per_image"]]):
            rel = f"{region}/{fold}/neg/{uid}_x{j:02d}.jpg"
            if _write_crop(img, clip_box(box, W, H), out_root / rel, size, pad):
                rows.append({"path": rel, "region": region, "fold": fold,
                             "is_region": False, "items": {}, "source": source, "neg_kind": "cross_region"})
    # background patches
    if occupied or neg_cfg["background_on_empty"]:
        bgs = random_background_boxes(W, H, occupied,
                                      neg_cfg["background_per_image"], rng)
        for region in HEADS:
            for j, box in enumerate(bgs):
                rel = f"{region}/{fold}/neg/{uid}_b{j:02d}.jpg"
                if _write_crop(img, box, out_root / rel, size, pad):
                    rows.append({"path": rel, "region": region, "fold": fold,
                                 "is_region": False, "items": {}, "source": source, "neg_kind": "background"})
    return rows, dropped


def label_config_hash(regions_cfg) -> str:
    """Hash of everything that decides a crop's LABELS but not its pixels.

    Crop pixels depend on box geometry; item labels depend on the `item`
    statements and `dense_items`. The glasses relabel changes only the latter -- SH17
    `glasses` from a positive to a mask -- so re-extracting 355k JPEGs would be
    pure waste. Splitting the hash lets `relabel_crops` rewrite the labels in
    place while `train_cls` still refuses to train against labels that no longer
    match the config, which is the guarantee the cache key is actually after.
    """
    payload = {}
    for name, spec in sorted((regions_cfg.get("sources") or {}).items()):
        payload[name] = {
            "dense_items": spec.get("dense_items"),
            "exclude": spec.get("exclude"),
            "labels": spec.get("labels"),
            "classes": {c: {"role": e.get("role"), "item": e.get("item")}
                        for c, e in sorted((spec.get("classes") or {}).items())},
        }
    return config_hash(payload)


def build_jobs(out_root: Path, quiet: bool = False):
    """Construct the per-image job list, exactly as the build does.

    Shared with `relabel_crops` so a relabel replays the same detection ordering.
    Crop filenames carry the detection's index into this list AFTER the torso
    filters, so any divergence here silently pairs crops with other crops' labels.
    """
    corpus_cfg, regions_cfg = load_configs()
    cls_cfg = crop_cfg()
    cc = cls_cfg["crops"]
    corpus = Corpus()
    act = active_sources(regions_cfg)
    keep, scarce = sel.build_selection(corpus, regions_cfg, corpus_cfg,
                                       verbose=not quiet)
    cap_report = scarce["caps"]
    if not quiet:
        print(f"crop cache: {scarce['scene_representatives']:,} scene "
              f"representatives + {scarce['frames_added']:,} expansion "
              f"= {int(keep.sum()):,} images -> {out_root}")

    merge_iou = regions_cfg["merge_iou"]
    priority = regions_cfg["priority"]
    min_px = corpus_cfg["build"]["min_box_px"]
    neg_cfg = cls_cfg["negatives"]
    filt = corpus_cfg.get("crop_filters") or {}
    req_person = filt.get("torso_requires_person") or {}
    ps = filt.get("torso_product_shot") or {}
    ps_sources = set(ps.get("sources", [])) if ps.get("enabled") else set()
    person_sources = (set(req_person.get("sources", []))
                      if req_person.get("enabled") else set())
    ps_base = {"model": str(REPO / corpus_cfg["build"]["yunet_model"]),
               "score": corpus_cfg["build"]["yunet_score"],
               "positives_only": bool(ps.get("positives_only", True)),
               "min_area_frac": float(ps.get("min_area_frac", 0.25)),
               "require_no_face_above": bool(ps.get("require_no_face_above", True))}

    filt_report = {"torso_dropped_no_person": 0, "torso_dropped_product_shot": 0,
                   "torso_total_before": 0}
    jobs = []
    for name in act:
        spec = regions_cfg["sources"][name]
        if spec.get("crop_only"):
            continue
        d = corpus.data[name]
        off = corpus.offset[name]
        by_img = boxes_by_image(d)
        dense = spec.get("dense_items", []) or []
        for li, im in enumerate(d["images"]):
            gi = off + li
            if not keep[gi]:
                continue
            W, H = im["width"], im["height"]
            if W <= 0 or H <= 0:
                continue
            dets, label_boxes = derive_image_regions(
                name, spec, d["names"], by_img.get(li, []), W, H,
                merge_iou, priority, min_px)
            filt_report["torso_total_before"] += sum(
                1 for x in dets if x["region"] == "torso")
            # A torso region must come from a scene containing a
            # person. Evaluated here because it needs the `person` detections,
            # which are dropped when the list is narrowed to classifier regions.
            if name in person_sources and not any(x["region"] == "person" for x in dets):
                n_t = sum(1 for x in dets if x["region"] == "torso")
                if n_t:
                    filt_report["torso_dropped_no_person"] += n_t
                    dets = [x for x in dets if x["region"] != "torso"]
            dets = [dict(x, source=name) for x in dets if x["region"] in HEADS]
            if not dets:
                continue
            jobs.append((im["path"], W, H, dets, label_boxes, dense,
                         FOLDS[int(corpus.fold[gi])], f"{name}__{li:07d}",
                         out_root, cc, neg_cfg, gi, name,
                         ps_base if name in ps_sources else None))

    # `neg_cfg` is local to this function but the manifest in main() records it.
    # It was left behind when build_jobs was extracted for relabel_crops, and the
    # NameError only fires on a fresh build, which is why it survived until the
    # scene-selection rebuild.
    return jobs, {"corpus": corpus, "keep": keep, "act": act,
                  "corpus_cfg": corpus_cfg, "regions_cfg": regions_cfg,
                  "cls_cfg": cls_cfg, "cc": cc, "cap_report": cap_report,
                  "scarce": scarce, "filt_report": filt_report,
                  "neg_cfg": neg_cfg}


def main(force: bool = False, workers: int = 10) -> dict:
    corpus_cfg, regions_cfg = load_configs()
    cls_cfg = crop_cfg()
    cc = cls_cfg["crops"]
    tag = config_hash(crop_relevant_corpus_cfg(corpus_cfg), regions_cfg, cc,
                      grouping_identity(corpus_cfg))
    out_root = REPO / corpus_cfg["paths"]["cls_out"] / tag
    if (out_root / "manifest.json").exists() and not force:
        print(f"crop cache already built at {out_root} (use --force)")
        return json.loads((out_root / "manifest.json").read_text())

    jobs, ctx = build_jobs(out_root)
    corpus, keep, act = ctx["corpus"], ctx["keep"], ctx["act"]
    cap_report, scarce, filt_report = ctx["cap_report"], ctx["scarce"], ctx["filt_report"]
    neg_cfg = ctx["neg_cfg"]

    print(f"  {len(jobs):,} images to crop ...", flush=True)
    rows = []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for i, (r, drop) in enumerate(ex.map(_job, jobs, chunksize=16)):
            rows.extend(r)
            filt_report["torso_dropped_product_shot"] += drop
            if (i + 1) % 5000 == 0:
                rate = (i + 1) / (time.perf_counter() - t0)
                print(f"    {i + 1:,}/{len(jobs):,}  {rate:.0f} img/s  "
                      f"{len(rows):,} crops", flush=True)
    print(f"  torso filter: {filt_report['torso_dropped_no_person']:,} dropped "
          f"(no person box), {filt_report['torso_dropped_product_shot']:,} dropped "
          f"(product shot), of {filt_report['torso_total_before']:,} derived")

    # ---- crop-only sources (facemask_7553) ----------------------------
    # These ship no boxes, and their framing measures 1.67x tighter than
    # pipeline crops with a wide spread. Using them as-is would inject exactly
    # a silent train/test mismatch, so each is re-framed from a detected face
    # through the per-source calibration and then padded like every other crop.
    reframed = {}
    calib = json.loads(
        (src_mod.CACHE / "a3c_hardhat_expansion.json").read_text()
    )["step1_calibration"]["adopted"]
    for name in act:
        spec = regions_cfg["sources"][name]
        if not spec.get("crop_only"):
            continue
        d = corpus.data[name]
        off = corpus.offset[name]
        lab = spec.get("labels", {})
        co_jobs = []
        for li, im in enumerate(d["images"]):
            if not keep[off + li]:
                continue
            co_jobs.append((
                im["path"], im["width"], im["height"],
                dict(lab.get(im.get("label"), {})),
                FOLDS[int(corpus.fold[off + li])], f"{name}__{li:07d}",
                out_root, cc, name,
                (calib["C_H"], calib["C_W"], calib["C_TOP"]),
                REPO / corpus_cfg["build"]["yunet_model"],
                corpus_cfg["build"]["yunet_score"], off + li,
            ))
        print(f"  {name}: re-framing {len(co_jobs):,} crop-only images "
              f"from detected faces ...", flush=True)
        got = skipped = 0
        with ProcessPoolExecutor(max_workers=workers) as ex:
            for r in ex.map(_crop_only_job, co_jobs, chunksize=32):
                if r is None:
                    skipped += 1
                else:
                    rows.append(r)
                    got += 1
        print(f"    kept {got:,}, dropped {skipped:,} with no detectable face")
        reframed[name] = {"kept": got, "dropped": skipped}

    # ---- summarise -----------------------------------------------------
    summary = {}
    for region, names in HEADS.items():
        per_fold = defaultdict(lambda: {n: {"pos": 0, "neg": 0, "unknown": 0}
                                        for n in names})
        for r in rows:
            if r["region"] != region:
                continue
            t, v = build_target(region, r.get("items", {}), r["is_region"])
            for i, n in enumerate(names):
                if v[i] == 0:
                    per_fold[r["fold"]][n]["unknown"] += 1
                elif t[i] >= 0.5:
                    per_fold[r["fold"]][n]["pos"] += 1
                else:
                    per_fold[r["fold"]][n]["neg"] += 1
        summary[region] = {f: per_fold[f] for f in FOLDS if f in per_fold}

    md = mask_domain_weights(rows, corpus_cfg)
    for r in rows:
        r["weight"] = (md["web_sample_weight"]
                       if (r.get("source") in set(corpus_cfg["sampling"]["web_sources"])
                           and r["region"] == "head")
                       else 1.0)

    out_root.mkdir(parents=True, exist_ok=True)
    (out_root / "crops.json").write_text(json.dumps(rows), encoding="utf-8")
    manifest = {
        "config_hash": tag,
        "label_config_hash": label_config_hash(regions_cfg),
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "crop_config": cc,
        "negatives_config": neg_cfg,
        "source_images_kept": True,
        "n_crops": len(rows),
        "per_region": {r: sum(1 for x in rows if x["region"] == r) for r in HEADS},
        "label_summary": summary,
        "mask_domain": md,
        "caps": cap_report,
        "reframed": reframed,
        # This is now the scene-selection report (one frame per scene,
        # audited expansion policy), not the depth-based scarce recovery it replaced.
        "scarce_recovery": scarce,
        "scene_selection": scarce,
        "torso_filters": filt_report,
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print(f"\ncrop cache -> {out_root}  ({len(rows):,} crops)")

    # Decode once into uint8 memmaps. Training reads these; the JPEGs stay on disk
    # for QA and verification.
    from ppe.pack_crops import pack
    for region in HEADS:
        pack(out_root, region, cc["input_size"], workers)
    return manifest


if __name__ == "__main__":
    import sys
    main(force="--force" in sys.argv)
