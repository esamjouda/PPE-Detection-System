#!/usr/bin/env python
"""PPE Detection System script."""
from __future__ import annotations

import json
import os
import time
from collections import Counter, defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import yaml

from ppe import select as sel
from ppe import sources as src_mod
from ppe.assemble import (
    REGION_IDS, REPO, Corpus, active_sources, boxes_by_image, config_hash,
    derive_image_regions, grouping_identity, load_configs,
)
from ppe.regions import apply_transform, clip_box, to_yolo

FOLDS = ["train", "val", "test"]


# ------------------------------------------------------- YuNet hardhat path
_det = None


def _yunet(model_path, score, w, h):
    global _det
    import cv2
    if _det is None:
        _det = cv2.FaceDetectorYN.create(str(model_path), "", (w, h), score, 0.3, 5000)
    _det.setInputSize((w, h))
    return _det


def _hardhat_job(args):
    """Per-instance implied head boxes for Roboflow Hardhat (decision 5).

    Returns {box_index: [x1,y1,x2,y2]} for boxes where a face was matched.
    """
    import cv2
    path, boxes, model_path, score, calib = args
    img = cv2.imread(str(path))
    if img is None:
        return {}
    h, w = img.shape[:2]
    scale = 1.0
    if max(h, w) > 1280:
        scale = 1280 / max(h, w)
        img = cv2.resize(img, (int(w * scale), int(h * scale)))
    ih, iw = img.shape[:2]
    _, f = _yunet(model_path, score, iw, ih).detect(img)
    if f is None or not len(f):
        return {}
    faces = f[:, :4].astype(np.float64) / scale
    conf = f[:, -1]
    fx1, fy1, fw, fh = faces[:, 0], faces[:, 1], faces[:, 2], faces[:, 3]
    fcx = fx1 + fw / 2
    C_H, C_W, C_TOP = calib
    out = {}
    for k, b in boxes:
        hx1, hy1, hx2, hy2 = b
        bw, bh = hx2 - hx1, hy2 - hy1
        if bw < 12 or bh < 12:
            continue
        ok = ((fcx > hx1 - 0.15 * bw) & (fcx < hx2 + 0.15 * bw)
              & (fy1 > hy1) & (fy1 < hy2 + 0.8 * bh)
              & (fw > 0.3 * bw) & (fw < 1.6 * bw))
        if not ok.any():
            continue
        j = np.flatnonzero(ok)[np.argmax(conf[ok])]
        head_h = C_H * fh[j]
        head_w = C_W * fw[j]
        head_y1 = fy1[j] - C_TOP * head_h
        cx = fx1[j] + fw[j] / 2
        out[k] = [cx - head_w / 2, head_y1, cx + head_w / 2, head_y1 + head_h]
    return out


def compute_hardhat_overrides(corpus, keep, corpus_cfg, workers=10):
    """Run YuNet once over the selected Roboflow Hardhat images."""
    name = "roboflow_ppe_combined"
    if name not in corpus.data:
        return {}
    d = corpus.data[name]
    if "Hardhat" not in d["names"]:
        return {}
    hh = d["names"].index("Hardhat")
    off = corpus.offset[name]
    per_img = defaultdict(list)
    b = d["boxes"]
    sel = b[:, 1].astype(int) == hh
    for gi_local, box in zip(b[sel, 0].astype(int), b[sel, 2:6]):
        if keep[off + gi_local]:
            per_img[int(gi_local)].append(box)

    calib = json.loads(
        (src_mod.CACHE / "a3c_hardhat_expansion.json").read_text()
    )["step1_calibration"]["adopted"]
    calib = (calib["C_H"], calib["C_W"], calib["C_TOP"])
    model = REPO / corpus_cfg["build"]["yunet_model"]
    score = corpus_cfg["build"]["yunet_score"]

    jobs = [(d["images"][i]["path"], list(enumerate(v)), model, score, calib)
            for i, v in per_img.items()]
    keys = list(per_img)
    print(f"  YuNet over {len(jobs):,} Roboflow Hardhat images "
          f"({sum(len(v) for v in per_img.values()):,} boxes) ...", flush=True)
    overrides = {}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for img_i, res in zip(keys, ex.map(_hardhat_job, jobs, chunksize=32)):
            for k, box in res.items():
                overrides[(img_i, k)] = box
    matched = len(overrides)
    total = sum(len(v) for v in per_img.values())
    print(f"  matched {matched:,}/{total:,} boxes "
          f"({100 * matched / max(total, 1):.1f}%) in {time.perf_counter() - t0:.0f}s; "
          f"remainder uses the fixed transform", flush=True)
    return overrides


# ------------------------------------------------------------------- build
def link_or_copy(src: Path, dst: Path, mode: str):
    if dst.exists():
        return
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        if mode == "hardlink":
            os.link(src, dst)
            return
    except OSError:
        pass
    import shutil
    shutil.copy2(src, dst)


def unlink_corrupt_jpegs(out_root: Path) -> dict:
    """Break the hardlink on any JPEG ultralytics would rewrite in place.

    ultralytics' `verify_image_label` re-encodes JPEGs whose end-of-image marker
    is missing ("corrupt JPEG restored and saved") by saving over the same path.
    Our dataset images are hardlinks into data/raw, and a write through a hardlink
    lands on the SOURCE inode -- so the scan silently re-encodes the raw corpus.
    Nothing reports this; the message reads like a repair.

    Replacing those entries with private copies costs a few megabytes and keeps
    the source corpus byte-identical, which reproducibility requires.
    """
    import shutil

    swapped, checked = [], 0
    for fold in FOLDS:
        d = out_root / "images" / fold
        if not d.exists():
            continue
        for p in d.iterdir():
            if p.suffix.lower() not in (".jpg", ".jpeg"):
                continue
            checked += 1
            try:
                with open(p, "rb") as f:
                    f.seek(-2, 2)
                    if f.read() == b"\xff\xd9":
                        continue
            except OSError:
                pass
            tmp = p.with_suffix(p.suffix + ".tmp")
            shutil.copyfile(p, tmp)          # copy content to a fresh inode
            p.unlink()                       # drop this link only
            tmp.rename(p)
            swapped.append(p.name)
    return {"checked": checked, "unlinked": len(swapped), "files": swapped[:50]}


def main(force: bool = False) -> dict:
    corpus_cfg, regions_cfg = load_configs()
    tag = config_hash(corpus_cfg, regions_cfg, grouping_identity(corpus_cfg))
    out_root = REPO / corpus_cfg["paths"]["det_out"] / tag
    if (out_root / "data.yaml").exists() and not force:
        print(f"detection dataset already built at {out_root} (use --force)")
        return json.loads((out_root / "manifest.json").read_text())

    print("loading corpus ...", flush=True)
    corpus = Corpus()
    act = active_sources(regions_cfg)
    print(f"  {corpus.n:,} images, {len(act)} active sources "
          f"(excluded: {[s for s in src_mod.SOURCES if s not in act]})")

    keep, sel_report = sel.build_selection(corpus, regions_cfg, corpus_cfg)
    cap_report = sel_report["caps"]
    for k, v in cap_report.items():
        print(f"  cap {k}: {v['before']:,} -> {v['after']:,} "
              f"({100 * v['share_after']:.1f}% of item, limit {100 * v['limit']:.0f}%)")
    print(f"after caps: {int(keep.sum()):,} images")

    overrides = {}
    if corpus_cfg["build"]["hardhat_mode"] == "per_instance_yunet":
        overrides = compute_hardhat_overrides(corpus, keep, corpus_cfg)
    fallback_tf = corpus_cfg["build"]["hardhat_fallback_tf"]

    merge_iou = regions_cfg["merge_iou"]
    priority = regions_cfg["priority"]
    min_px = corpus_cfg["build"]["min_box_px"]
    link_mode = corpus_cfg["build"]["link_mode"]
    drop_distractor_only = corpus_cfg["build"]["drop_distractor_only_images"]
    keep_src_empty = corpus_cfg["build"]["keep_source_empty_as_background"]
    n_distractor_only = 0

    for f in FOLDS:
        (out_root / "images" / f).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / f).mkdir(parents=True, exist_ok=True)

    counts = {f: Counter() for f in FOLDS}
    per_source_imgs = Counter()
    per_source_boxes = defaultdict(Counter)
    n_images = {f: 0 for f in FOLDS}
    empty = 0
    index_rows = []

    for name in act:
        spec = regions_cfg["sources"][name]
        if spec.get("crop_only"):
            continue
        d = corpus.data[name]
        off = corpus.offset[name]
        by_img = boxes_by_image(d)
        for li, im in enumerate(d["images"]):
            gi = off + li
            if not keep[gi]:
                continue
            W, H = im["width"], im["height"]
            if W <= 0 or H <= 0:
                continue
            ov = None
            if name == "roboflow_ppe_combined" and overrides:
                hh_boxes = [b for c, b in by_img.get(li, [])
                            if d["names"][c] == "Hardhat"]
                if hh_boxes:
                    lut = {}
                    for k in range(len(hh_boxes)):
                        if (li, k) in overrides:
                            lut[tuple(np.round(hh_boxes[k], 3))] = overrides[(li, k)]

                    def ov(box, _lut=lut, _fb=fallback_tf):
                        hit = _lut.get(tuple(np.round(box, 3)))
                        return np.asarray(hit) if hit is not None else apply_transform(box, _fb)

            src_boxes = by_img.get(li, [])
            dets, _ = derive_image_regions(
                name, spec, d["names"], src_boxes, W, H,
                merge_iou, priority, min_px, hardhat_override=ov)
            if not dets and src_boxes and drop_distractor_only:
                # had annotations, all of them dropped -> not background
                n_distractor_only += 1
                continue
            if not dets and not src_boxes and not keep_src_empty:
                continue
            fold = FOLDS[int(corpus.fold[gi])]
            uid = f"{name}__{li:07d}"
            src_path = Path(im["path"])
            dst_img = out_root / "images" / fold / f"{uid}{src_path.suffix.lower()}"
            link_or_copy(src_path, dst_img, link_mode)
            lines = []
            for det in dets:
                cx, cy, w, h = to_yolo(det["box"], W, H)
                if w <= 0 or h <= 0:
                    continue
                lines.append(f"{REGION_IDS[det['region']]} "
                             f"{cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                counts[fold][det["region"]] += 1
                per_source_boxes[name][det["region"]] += 1
            (out_root / "labels" / fold / f"{uid}.txt").write_text(
                "\n".join(lines), encoding="utf-8")
            if not lines:
                empty += 1
            n_images[fold] += 1
            per_source_imgs[name] += 1
            index_rows.append({"uid": uid, "source": name, "fold": fold,
                               "path": str(src_path), "boxes": len(lines)})

    names_sorted = [k for k, _ in sorted(REGION_IDS.items(), key=lambda t: t[1])]
    (out_root / "data.yaml").write_text(yaml.safe_dump({
        "path": str(out_root).replace("\\", "/"),
        "train": "images/train", "val": "images/val", "test": "images/test",
        "nc": len(names_sorted), "names": names_sorted,
    }, sort_keys=False), encoding="utf-8")

    protect = unlink_corrupt_jpegs(out_root)
    if protect["unlinked"]:
        print(f"  {protect['unlinked']:,} JPEGs with a truncated end-of-image "
              f"marker replaced with private copies, so the ultralytics scan "
              f"cannot re-encode the source files through the hardlink")

    manifest = {
        "config_hash": tag,
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "corrupt_jpeg_protection": protect,
        "classes": names_sorted,
        "images": n_images,
        "empty_label_files": empty,
        "dropped_distractor_only_images": n_distractor_only,
        "boxes_per_fold": {f: dict(counts[f]) for f in FOLDS},
        "boxes_total": dict(sum(counts.values(), Counter())),
        "images_per_source": dict(per_source_imgs),
        "boxes_per_source": {k: dict(v) for k, v in per_source_boxes.items()},
        "caps": cap_report,
        "hardhat_mode": corpus_cfg["build"]["hardhat_mode"],
        "hardhat_yunet_overrides": len(overrides),
        "excluded_sources": [s for s in src_mod.SOURCES if s not in act],
        "link_mode": link_mode,
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (out_root / "index.json").write_text(json.dumps(index_rows), encoding="utf-8")
    print(f"\ndetection dataset -> {out_root}")
    return manifest


if __name__ == "__main__":
    import sys
    main(force="--force" in sys.argv)
