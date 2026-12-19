#!/usr/bin/env python
"""PPE Detection System script."""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np
import yaml

from ppe import select as sel
from ppe import sources as src_mod
from ppe.assemble import (REPO, Corpus, active_sources, boxes_by_image,
                          config_hash, derive_image_regions, grouping_identity,
                          load_configs)
from ppe.build_det import compute_hardhat_overrides
from ppe.labels import REGION_ITEMS, UNKNOWN, derive_item_labels
from ppe.regions import apply_transform, containment, to_yolo

FOLDS = ["train", "val", "test"]
REGIONS = ["person", "head", "hand", "torso"]
ITEMS = ["helmet", "mask", "eye_protection", "gloves", "vest"]
REGION_IDX = {r: i for i, r in enumerate(REGIONS)}
ITEM_IDX = {n: i for i, n in enumerate(ITEMS)}
# 9 logits: 4 region + 5 item, in this order. The trainer, the loss and the
# verdict adapter all read this one definition.
NAMES_9 = REGIONS + ITEMS


def det_root(corpus_cfg, regions_cfg) -> Path:
    tag = config_hash(corpus_cfg, regions_cfg, grouping_identity(corpus_cfg))
    return REPO / corpus_cfg["paths"]["det_out"] / tag


def main(force: bool = False) -> dict:
    corpus_cfg, regions_cfg = load_configs()
    det = det_root(corpus_cfg, regions_cfg)
    if not (det / "data.yaml").exists():
        raise SystemExit(f"no detection dataset at {det} -- build it first; the "
                         f"fused arm is a sidecar on it, not a separate build")

    tag = config_hash(corpus_cfg, regions_cfg, grouping_identity(corpus_cfg))
    out_root = REPO / "data" / "fused" / tag
    # Both files, not just the array: items.npz is written first, so a crash
    # between the two leaves a sidecar that looks complete and is not.
    if ((out_root / "items.npz").exists()
            and (out_root / "manifest.json").exists() and not force):
        print(f"fused sidecar already built at {out_root} (use --force)")
        return json.loads((out_root / "manifest.json").read_text())
    out_root.mkdir(parents=True, exist_ok=True)

    print("loading corpus ...", flush=True)
    corpus = Corpus()
    act = active_sources(regions_cfg)
    keep, _ = sel.build_selection(corpus, regions_cfg, corpus_cfg, verbose=False)
    print(f"  {int(keep.sum()):,} images selected (same selection as build_det)")

    overrides = {}
    if corpus_cfg["build"]["hardhat_mode"] == "per_instance_yunet":
        overrides = compute_hardhat_overrides(corpus, keep, corpus_cfg)
    fallback_tf = corpus_cfg["build"]["hardhat_fallback_tf"]
    merge_iou = regions_cfg["merge_iou"]
    priority = regions_cfg["priority"]
    min_px = corpus_cfg["build"]["min_box_px"]
    drop_distractor_only = corpus_cfg["build"]["drop_distractor_only_images"]
    keep_src_empty = corpus_cfg["build"]["keep_source_empty_as_background"]

    uids: list[str] = []
    offsets: list[int] = [0]
    targets: list[np.ndarray] = []
    valids: list[np.ndarray] = []
    box_region: list[int] = []
    known = Counter()
    positive = Counter()
    per_region_boxes = Counter()

    for name in act:
        spec = regions_cfg["sources"][name]
        if spec.get("crop_only"):
            continue
        dense = spec.get("dense_items") or []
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
                        return (np.asarray(hit) if hit is not None
                                else apply_transform(box, _fb))

            src_boxes = by_img.get(li, [])
            dets, label_boxes = derive_image_regions(
                name, spec, d["names"], src_boxes, W, H,
                merge_iou, priority, min_px, hardhat_override=ov)
            if not dets and src_boxes and drop_distractor_only:
                continue
            if not dets and not src_boxes and not keep_src_empty:
                continue

            uid = f"{name}__{li:07d}"
            n_box = 0
            # not `det` -- that name holds the detection dataset Path in this
            # scope, and shadowing it fails only at the very end, after the
            # whole corpus has been walked
            for dbox in dets:
                cx, cy, w, h = to_yolo(dbox["box"], W, H)
                if w <= 0 or h <= 0:
                    continue                       # build_det skips these too
                region = dbox["region"]
                t = np.zeros(len(ITEMS), np.float32)
                v = np.zeros(len(ITEMS), np.float32)
                applicable = REGION_ITEMS.get(region, [])
                if applicable:
                    box_arr = np.asarray(dbox["box"], dtype=np.float64)
                    overlapping = [lb["item"] for lb in label_boxes
                                   if containment(np.asarray(lb["box"]),
                                                  box_arr) > 0.5]
                    items = derive_item_labels(region, dbox.get("item"),
                                               overlapping, dense)
                    for item in applicable:
                        val = int(items.get(item, UNKNOWN))
                        if val != UNKNOWN:
                            j = ITEM_IDX[item]
                            t[j] = float(val)
                            v[j] = 1.0
                            known[item] += 1
                            positive[item] += int(val == 1)
                targets.append(t)
                valids.append(v)
                box_region.append(REGION_IDX[region])
                per_region_boxes[region] += 1
                n_box += 1
            uids.append(uid)
            offsets.append(offsets[-1] + n_box)

    target = (np.stack(targets) if targets
              else np.zeros((0, len(ITEMS)), np.float32))
    valid = (np.stack(valids) if valids
             else np.zeros((0, len(ITEMS)), np.float32))
    np.savez_compressed(
        out_root / "items.npz",
        uid=np.array(uids), offset=np.array(offsets, np.int64),
        target=target, valid=valid,
        region=np.array(box_region, np.int8), items=np.array(ITEMS),
        regions=np.array(REGIONS))

    # ---- imbalance weights, measured rather than chosen ------------------
    # torso is 3.3% of boxes and recalls 0.362 while head is 63% and recalls
    # 0.839; the region loss is dominated by head. Inverse-sqrt frequency,
    # normalised to mean 1, lifts torso ~1.9x and damps head ~0.43x. Full
    # inverse frequency would be 19x on torso, which destabilises the cls term
    # far more than it helps.
    n_r = np.array([per_region_boxes[r] for r in REGIONS], np.float64)
    w_r = 1.0 / np.sqrt(np.maximum(n_r, 1.0))
    w_r = w_r / w_r.mean()
    # Item heads see their own imbalance: pos_weight = neg/pos over the boxes
    # where the item is KNOWN, so masked boxes never enter the ratio. Clipped
    # because a near-absent negative class otherwise produces an enormous weight.
    pos_w = {}
    for i in ITEMS:
        k, p = known[i], positive[i]
        neg = max(k - p, 0)
        pos_w[i] = float(np.clip(neg / max(p, 1), 0.1, 10.0))

    manifest = {
        "tag": tag, "det_dataset": det.name, "det_path": str(det),
        "n_images": len(uids), "n_boxes": int(target.shape[0]),
        "names_9": NAMES_9, "items": ITEMS, "regions": REGIONS,
        "per_region_boxes": dict(per_region_boxes),
        "known_per_item": dict(known),
        "positive_per_item": dict(positive),
        "unknown_per_item": {i: int(target.shape[0]) - known[i] for i in ITEMS},
        "region_class_weights": {r: float(w) for r, w in zip(REGIONS, w_r)},
        "region_weight_scheme": "inverse_sqrt_frequency, mean-normalised",
        "item_pos_weight": pos_w,
        "item_pos_weight_scheme": "neg/pos over KNOWN boxes, clipped [0.1, 10]",
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2),
                                            encoding="utf-8")
    (out_root / "data.yaml").write_text(yaml.safe_dump({
        "path": str(det).replace("\\", "/"),
        "train": "images/train", "val": "images/val", "test": "images/test",
        "names": {i: n for i, n in enumerate(NAMES_9)},
        "nc": len(NAMES_9),
    }, sort_keys=False), encoding="utf-8")

    print(f"\nimages {len(uids):,}  boxes {target.shape[0]:,}")
    print("  per region: " + ", ".join(f"{k} {v:,}"
                                       for k, v in sorted(per_region_boxes.items())))
    print(f"\n{'item':<18}{'known':>10}{'positive':>10}{'unknown':>10}"
          f"{'% known':>9}")
    for i in ITEMS:
        k = known[i]
        print(f"{i:<18}{k:>10,}{positive[i]:>10,}"
              f"{target.shape[0] - k:>10,}{100 * k / max(target.shape[0], 1):>8.1f}%")
    print(f"\nregion class weights (inverse-sqrt freq, mean 1): "
          + ", ".join(f"{r} {w:.3f}" for r, w in
                      zip(REGIONS, manifest["region_class_weights"].values())))
    print("item pos_weight (neg/pos over KNOWN): "
          + ", ".join(f"{k} {v:.2f}" for k, v in pos_w.items()))
    print(f"\nwrote {out_root}")
    return manifest


def verify(corpus_cfg=None, regions_cfg=None) -> tuple[bool, str]:
    """HARD GATE -- the sidecar must align box-for-box with the label files.

    Reproducing build_det's emission order is an assumption until it is checked.
    An off-by-one here trains `vest` against a head box and still converges to
    something that looks like a result.
    """
    if corpus_cfg is None:
        corpus_cfg, regions_cfg = load_configs()
    det = det_root(corpus_cfg, regions_cfg)
    tag = config_hash(corpus_cfg, regions_cfg, grouping_identity(corpus_cfg))
    z = np.load(REPO / "data" / "fused" / tag / "items.npz", allow_pickle=False)
    uid, offset, region = z["uid"], z["offset"], z["region"]

    lab = {}
    for f in FOLDS:
        for p in (det / "labels" / f).glob("*.txt"):
            lab[p.stem] = p
    if len(lab) != len(uid):
        return False, (f"image count differs: sidecar {len(uid):,}, "
                       f"detection labels {len(lab):,}")

    checked = boxes = 0
    for i, u in enumerate(uid):
        u = str(u)
        p = lab.get(u)
        if p is None:
            return False, f"{u} has no label file in {det.name}"
        lines = [ln for ln in p.read_text().splitlines() if ln.strip()]
        n = int(offset[i + 1] - offset[i])
        if len(lines) != n:
            return False, (f"{u}: label file has {len(lines)} boxes, sidecar "
                           f"has {n}")
        for k, ln in enumerate(lines):
            cls = int(ln.split()[0])
            if cls != int(region[offset[i] + k]):
                return False, (f"{u} box {k}: label class {cls} "
                               f"({REGIONS[cls]}) but sidecar region "
                               f"{int(region[offset[i] + k])}")
        checked += 1
        boxes += n
    return True, (f"aligned: {checked:,} images, {boxes:,} boxes, every box's "
                  f"region class matches its label line")


if __name__ == "__main__":
    import argparse

    ap = argparse.ArgumentParser()
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--verify-only", action="store_true")
    a = ap.parse_args()
    if not a.verify_only:
        main(force=a.force)
    ok, why = verify()
    print(f"\nHARD GATE, sidecar/label alignment: {'PASS' if ok else 'FAIL'}")
    print(f"  {why}")
    raise SystemExit(0 if ok else 1)
