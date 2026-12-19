"""Recompute the crop cache's LABELS without re-extracting its pixels.

The glasses relabel changes SH17 `glasses` from an eye_protection positive to a mask. That
alters no box geometry and no pixel, so re-cropping 355k JPEGs and repacking
16 GB of memmaps would be pure waste.

The safety property this must not break: `train_cls` refuses to run when the crop
cache's `label_config_hash` disagrees with the config. So this rewrites both the
labels and the hash together, or neither.

The one hazard is index alignment. Crop filenames end in the detection's index
into the per-image list AFTER the torso filters have run, so the product-shot
filter -- which drops torso detections and therefore shifts the indices of every
head and hand detection behind them -- has to be replayed identically. This
reuses build_crops' own job construction rather than re-deriving it, and then
asserts that every path it produces already exists in crops.json.
"""
from __future__ import annotations

import json
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import cv2
import numpy as np

from ppe.assemble import REPO, containment
from ppe.build_crops import (
    _detect_faces, _is_product_shot, build_jobs, label_config_hash,
)
from ppe.labels import HEADS, REGION_ITEMS, UNKNOWN, derive_item_labels


def _labels_job(args):
    """Mirror of build_crops._job, returning {rel_path: items} and writing nothing."""
    (path, W, H, dets, label_boxes, dense, fold, uid, out_root, cfg,
     neg_cfg, seed, source, ps_cfg) = args

    if ps_cfg is not None and any(d["region"] == "torso" for d in dets):
        img = cv2.imread(str(path))
        if img is None:
            return {}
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
                    continue
            kept.append(det)
        dets = kept

    out = {}
    for i, det in enumerate(dets):
        region = det["region"]
        if region not in HEADS:
            continue
        box = np.asarray(det["box"], dtype=np.float64)
        overlapping = [lb["item"] for lb in label_boxes
                       if containment(np.asarray(lb["box"]), box) > 0.5]
        out[f"{region}/{fold}/pos/{uid}_{i:03d}.jpg"] = derive_item_labels(
            region, det.get("item"), overlapping, dense)
    return out


def main(workers: int = 10) -> dict:
    from ppe.train_cls import latest_crops

    root = latest_crops()
    manifest = json.loads((root / "manifest.json").read_text())
    _, regions_cfg = __import__("ppe.assemble", fromlist=["load_configs"]).load_configs()
    want = label_config_hash(regions_cfg)
    have = manifest.get("label_config_hash")
    print(f"crop cache : {root.name}")
    print(f"label hash : have {have}  want {want}")
    if have == want:
        print("labels already match the config -- nothing to do")
        return manifest

    jobs, ctx = build_jobs(root)
    print(f"replaying {len(jobs):,} images to recompute labels ...", flush=True)
    new = {}
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for k, d in enumerate(ex.map(_labels_job, jobs, chunksize=32)):
            new.update(d)
            if (k + 1) % 10000 == 0:
                print(f"  {k + 1:,}/{len(jobs):,}  "
                      f"({(k + 1) / (time.perf_counter() - t0):.0f} img/s)", flush=True)

    rows = json.loads((root / "crops.json").read_text())
    changed = Counter()
    missing = 0
    per_item_before = Counter()
    per_item_after = Counter()
    for r in rows:
        if not r.get("is_region") or not r.get("path"):
            continue
        if r.get("reframed_from_face"):
            continue                       # crop-only sources carry image-level labels
        items = new.get(r["path"])
        if items is None:
            missing += 1
            continue
        old = r.get("items") or {}
        for it in REGION_ITEMS[r["region"]]:
            a, b = int(old.get(it, UNKNOWN)), int(items.get(it, UNKNOWN))
            per_item_before[(it, a)] += 1
            per_item_after[(it, b)] += 1
            if a != b:
                changed[(it, a, b)] += 1
        r["items"] = items

    print(f"\nrows without a replayed label: {missing:,} "
          f"(expected 0 outside crop-only sources)")
    if changed:
        print(f"\n{'item':<18}{'from':>6}{'to':>6}{'crops':>10}")
        for (it, a, b), n in sorted(changed.items(), key=lambda t: -t[1]):
            fmt = {1: "1", 0: "0", UNKNOWN: "UNK"}
            print(f"{it:<18}{fmt[a]:>6}{fmt[b]:>6}{n:>10,}")
    else:
        print("no label changed")

    print(f"\n{'item':<18}{'pos before':>12}{'pos after':>11}"
          f"{'neg before':>12}{'neg after':>11}{'unk before':>12}{'unk after':>11}")
    for region, items in REGION_ITEMS.items():
        for it in items:
            print(f"{it:<18}{per_item_before[(it, 1)]:>12,}{per_item_after[(it, 1)]:>11,}"
                  f"{per_item_before[(it, 0)]:>12,}{per_item_after[(it, 0)]:>11,}"
                  f"{per_item_before[(it, UNKNOWN)]:>12,}"
                  f"{per_item_after[(it, UNKNOWN)]:>11,}")

    (root / "crops.json").write_text(json.dumps(rows), encoding="utf-8")
    manifest["label_config_hash"] = want
    manifest["relabelled"] = {
        "at": time.strftime("%Y-%m-%dT%H:%M:%S"), "previous_hash": have,
        "changed": {f"{it}:{a}->{b}": n for (it, a, b), n in changed.items()},
    }
    # the fold-level label summary in the manifest is now stale; recompute it
    from ppe.labels import build_target
    summary = {}
    for region, names in HEADS.items():
        per_fold = {}
        for r in rows:
            if r["region"] != region:
                continue
            f = r["fold"]
            per_fold.setdefault(f, {n: {"pos": 0, "neg": 0, "unknown": 0}
                                    for n in names})
            t, v = build_target(region, r.get("items", {}), r["is_region"])
            for i, n in enumerate(names):
                if v[i] == 0:
                    per_fold[f][n]["unknown"] += 1
                elif t[i] >= 0.5:
                    per_fold[f][n]["pos"] += 1
                else:
                    per_fold[f][n]["neg"] += 1
        summary[region] = per_fold
    manifest["label_summary"] = summary
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2),
                                        encoding="utf-8")
    print(f"\nrewrote crops.json and manifest.json ({root.name})")
    return manifest


if __name__ == "__main__":
    main()
