#!/usr/bin/env python
"""PPE Detection System script."""
from __future__ import annotations

import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import yaml

from ppe import select as sel
from ppe import sources as src_mod
from ppe.assemble import (
    REPO, Corpus, active_sources, boxes_by_image, config_hash,
    derive_image_regions, grouping_identity, load_configs,
)
from ppe.build_det import (
    compute_hardhat_overrides, link_or_copy, unlink_corrupt_jpegs,
)
from ppe.labels import UNKNOWN, derive_item_labels
from ppe.regions import apply_transform, containment, to_yolo

FOLDS = ["train", "val", "test"]
# native classes that are explicit negative assertions; the 9-class parts schema
# had to drop these because a flat detector cannot express them
NEGATIVE_NATIVES = {"NO-Hardhat", "NO-Mask", "NO-Goggles", "NO-Gloves",
                    "NO-Safety Vest"}


def flat_cfg() -> dict:
    return yaml.safe_load(
        (REPO / "configs" / "single_stage.yaml").read_text(encoding="utf-8"))


def main(force: bool = False) -> dict:
    corpus_cfg, regions_cfg = load_configs()
    fcfg = flat_cfg()
    classes = fcfg["classes"]
    cid = {c: i for i, c in enumerate(classes)}
    emission = fcfg["emission"]
    person_class = emission["person_class"]
    emit_unknown = bool(emission.get("emit_unknown", False))

    tag = config_hash(corpus_cfg.get("dedup"), corpus_cfg.get("split"),
                      corpus_cfg.get("caps"), corpus_cfg.get("build"),
                      regions_cfg, classes, emission,
                      grouping_identity(corpus_cfg))
    out_root = REPO / "data" / "single" / tag
    if (out_root / "data.yaml").exists() and not force:
        print(f"already built at {out_root} (use --force)")
        return json.loads((out_root / "manifest.json").read_text())

    print("loading corpus ...", flush=True)
    corpus = Corpus()
    act = active_sources(regions_cfg)
    keep, sel_report = sel.build_selection(corpus, regions_cfg, corpus_cfg)
    cap_report = sel_report["caps"]
    print(f"representatives after caps: {int(keep.sum()):,} of {corpus.n:,}")

    overrides = {}
    if corpus_cfg["build"]["hardhat_mode"] == "per_instance_yunet":
        overrides = compute_hardhat_overrides(corpus, keep, corpus_cfg)
    fallback_tf = corpus_cfg["build"]["hardhat_fallback_tf"]

    merge_iou = regions_cfg["merge_iou"]
    priority = regions_cfg["priority"]
    min_px = corpus_cfg["build"]["min_box_px"]
    link_mode = corpus_cfg["build"]["link_mode"]
    drop_distractor = corpus_cfg["build"]["drop_distractor_only_images"]
    keep_src_empty = corpus_cfg["build"]["keep_source_empty_as_background"]

    for f in FOLDS:
        (out_root / "images" / f).mkdir(parents=True, exist_ok=True)
        (out_root / "labels" / f).mkdir(parents=True, exist_ok=True)

    counts = {f: Counter() for f in FOLDS}
    per_source = defaultdict(Counter)
    n_images = {f: 0 for f in FOLDS}
    empty = n_distractor = 0
    unknown_skipped = Counter()
    recovered = Counter()          # negative boxes traceable to NO-* natives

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

            ov = None
            if name == "roboflow_ppe_combined" and overrides:
                hh = [b for c, b in by_img.get(li, []) if d["names"][c] == "Hardhat"]
                if hh:
                    lut = {}
                    for k in range(len(hh)):
                        if (li, k) in overrides:
                            lut[tuple(np.round(hh[k], 3))] = overrides[(li, k)]

                    def ov(box, _lut=lut, _fb=fallback_tf):
                        hit = _lut.get(tuple(np.round(box, 3)))
                        return (np.asarray(hit) if hit is not None
                                else apply_transform(box, _fb))

            src_boxes = by_img.get(li, [])
            dets, label_boxes = derive_image_regions(
                name, spec, d["names"], src_boxes, W, H,
                merge_iou, priority, min_px, hardhat_override=ov)
            if not dets and src_boxes and drop_distractor:
                n_distractor += 1
                continue
            if not dets and not src_boxes and not keep_src_empty:
                continue

            fold = FOLDS[int(corpus.fold[gi])]
            lines = []
            for det in dets:
                region = det["region"]
                box = np.asarray(det["box"], np.float64)
                cx, cy, w, h = to_yolo(box, W, H)
                if w <= 0 or h <= 0:
                    continue
                if region == "person":
                    lines.append(f"{cid[person_class]} {cx:.6f} {cy:.6f} "
                                 f"{w:.6f} {h:.6f}")
                    counts[fold][person_class] += 1
                    per_source[name][person_class] += 1
                    continue
                pairs = emission.get(region)
                if not pairs:
                    continue
                overlapping = [lb["item"] for lb in label_boxes
                               if containment(np.asarray(lb["box"]), box) > 0.5]
                items = derive_item_labels(region, det.get("item"),
                                           overlapping, dense)
                for item, (pos_c, neg_c) in pairs.items():
                    v = items.get(item, UNKNOWN)
                    if v == UNKNOWN:
                        unknown_skipped[f"{region}.{item}"] += 1
                        if not emit_unknown:
                            continue
                    c = pos_c if int(v) == 1 else neg_c
                    lines.append(f"{cid[c]} {cx:.6f} {cy:.6f} {w:.6f} {h:.6f}")
                    counts[fold][c] += 1
                    per_source[name][c] += 1
                    if int(v) == 0 and det.get("native_class") in NEGATIVE_NATIVES:
                        recovered[f"{det['native_class']}->{c}"] += 1

            uid = f"{name}__{li:07d}"
            src_path = Path(im["path"])
            link_or_copy(src_path,
                         out_root / "images" / fold / f"{uid}{src_path.suffix.lower()}",
                         link_mode)
            (out_root / "labels" / fold / f"{uid}.txt").write_text(
                "\n".join(lines), encoding="utf-8")
            if not lines:
                empty += 1
            n_images[fold] += 1

    (out_root / "data.yaml").write_text(yaml.safe_dump({
        "path": str(out_root).replace("\\", "/"),
        "train": "images/train", "val": "images/val", "test": "images/test",
        "nc": len(classes), "names": classes,
    }, sort_keys=False), encoding="utf-8")

    protect = unlink_corrupt_jpegs(out_root)
    if protect["unlinked"]:
        print(f"  {protect['unlinked']:,} truncated JPEGs given private copies "
              f"(source files protected)")

    total = Counter()
    for f in FOLDS:
        total.update(counts[f])
    manifest = {
        "config_hash": tag, "schema": "status_pair_v2",
        "generated": time.strftime("%Y-%m-%dT%H:%M:%S"),
        "classes": classes, "images": n_images,
        "boxes_per_fold": {f: dict(counts[f]) for f in FOLDS},
        "boxes_total": dict(total),
        "boxes_per_source": {k: dict(v) for k, v in per_source.items()},
        "unknown_skipped": dict(unknown_skipped),
        "recovered_negative_natives": dict(recovered),
        "empty_label_files": empty,
        "dropped_distractor_only_images": n_distractor,
        "caps": cap_report, "link_mode": link_mode,
        "hardhat_yunet_overrides": len(overrides),
        "corrupt_jpeg_protection": protect,
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2),
                                            encoding="utf-8")

    print(f"\n  {'fold':<7}{'images':>8}" + "".join(f"{c[:10]:>12}" for c in classes))
    for f in FOLDS:
        print(f"  {f:<7}{n_images[f]:>8,}"
              + "".join(f"{counts[f].get(c, 0):>12,}" for c in classes))
    print(f"  {'TOTAL':<7}{sum(n_images.values()):>8,}"
          + "".join(f"{total.get(c, 0):>12,}" for c in classes))
    print(f"\n  split share vs the 67.0 / 16.5 / 16.5 target")
    for i, f in enumerate(FOLDS):
        tgt = [67.0, 16.5, 16.5][i]
        print(f"  {f:<7}{'':>8}" + "".join(
            f"{100 * counts[f].get(c, 0) / max(total.get(c, 1), 1):>11.1f}%"
            for c in classes) + f"   (target {tgt}%)")
    print(f"\n  worst deviation from target, per class")
    for c in classes:
        dev = max(abs(100 * counts[f].get(c, 0) / max(total.get(c, 1), 1) - t)
                  for f, t in zip(FOLDS, (67.0, 16.5, 16.5)))
        print(f"    {c:<14}{total.get(c, 0):>10,}{dev:>8.1f} pp")

    print(f"\n  UNKNOWN item states that emitted NO box (the masked-BCE rule)")
    for k, v in sorted(unknown_skipped.items(), key=lambda t: -t[1]):
        print(f"    {k:<28}{v:>12,}")
    print(f"\n  negative boxes recovered from explicit NO-* source classes")
    for k, v in sorted(recovered.items(), key=lambda t: -t[1]):
        print(f"    {k:<40}{v:>10,}")
    print(f"    {'TOTAL':<40}{sum(recovered.values()):>10,}")
    print(f"\n  empty labels {empty:,} | distractor-only dropped {n_distractor:,}")
    print(f"\nstatus-pair dataset -> {out_root}")
    return manifest


if __name__ == "__main__":
    import sys
    main(force="--force" in sys.argv)
