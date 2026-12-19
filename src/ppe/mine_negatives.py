"""Hard-negative mining from detector false positives.

The original gates were trained against cross-region crops and random background
patches. A real detector false positive is neither: it is a region that *looks*
like a head, or a hand, or a torso. The assembled cascade measured what that costs -- helmet reads
0.900 end-to-end on matched regions and 0.625 once phantom verdicts are charged,
and every charged number is dominated by gated detections that should have been
rejected.

Method:
  1. run the trained detector over the split's images,
  2. keep boxes with no ground-truth match of the same class at IoU >= 0.5,
  3. crop them exactly as a real region would be cropped, and add them as gate
     negatives with every item label UNKNOWN.

Mining runs at LOW confidence (<= 0.05) on purpose. Step 3 moves the cascade's
operating point down to trade misses for recall, and negatives mined at the
max-F1 confidence would be the wrong distribution for the thing they are meant to
fix -- they would miss precisely the weak detections the new operating point
admits.

Negatives are mined from every fold. Only the TRAIN ones are trained on; val and
test mined negatives exist so the gates can be scored against realistic negatives
rather than against the synthetic ones that made the original gates look good. Whole scene
clusters already sit in one fold, so this introduces no leakage.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import cv2
import numpy as np

from ppe.assemble import REGION_IDS, REPO
from ppe.labels import HEADS
from ppe.regions import clip_box, crop_with_replicate, iou, pad_box

FOLDS = ["train", "val", "test"]
ID_TO_REGION = {v: k for k, v in REGION_IDS.items()}


def _write(img, box, out_path: Path, size: int, pad: float) -> bool:
    c = crop_with_replicate(img, pad_box(np.asarray(box, np.float64), pad))
    if c.size == 0:
        return False
    c = cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    return cv2.imwrite(str(out_path), c, [cv2.IMWRITE_JPEG_QUALITY, 92])


def gt_boxes(label_path: Path, W: int, H: int):
    out = defaultdict(list)
    if not label_path.exists():
        return out
    for line in label_path.read_text().splitlines():
        v = line.split()
        if len(v) != 5:
            continue
        c = int(v[0])
        cx, cy, w, h = (float(x) for x in v[1:])
        out[ID_TO_REGION[c]].append(
            np.array([(cx - w / 2) * W, (cy - h / 2) * H,
                      (cx + w / 2) * W, (cy + h / 2) * H]))
    return out


BLOCK_DIAGONAL = {"roboflow_ppe_combined"}   # measured: image-level Jaccard = I

# (annotated class, target gate) pairs that are unambiguous true negatives.
# `person -> is_torso` is deliberately absent: a torso lies INSIDE a person box,
# so a person crop is a loosely-framed torso, and using it as a negative would
# teach the gate to reject exactly the wide crops the 20% padding produces.
GT_CROSS_PAIRS = {
    ("head", "hand"), ("head", "torso"),
    ("hand", "head"), ("hand", "torso"),
    ("torso", "head"), ("torso", "hand"),
    ("person", "head"), ("person", "hand"),
}


def evaluable_regions(source: str, gt) -> set:
    """Which region classes this image's annotation can actually adjudicate.

    The first mining pass never consulted this, and a manual audit
    found 78% of what it produced were real objects: a `hand` detection on a
    SHWD image has no GT to match because SHWD labels only heads, so it was
    recorded as a false positive by construction. Training gates on those teaches
    them to reject real hands.

    A block-diagonal source needs the image-level test, not the source-level one:
    a Roboflow image from the Gloves sub-dataset annotates gloves and nothing
    else, though the source nominally covers every class.
    """
    from ppe.vocabulary import annotates_region
    out = set()
    for r in HEADS:
        if not annotates_region(source, r):
            continue
        if source in BLOCK_DIAGONAL and not gt.get(r):
            continue
        out.add(r)
    return out


def mine(conf: float = 0.05, max_per_image: int = 3, batch: int = 24,
         folds=("train", "val", "test"), limit: int | None = None,
         vocab_mask: bool = True, cross_class: bool = True) -> dict:
    from ultralytics import YOLO
    from ppe.train_cls import cls_cfg, latest_crops
    from ppe.train_det import det_cfg, latest_det_dataset

    dcfg = det_cfg()
    ds = latest_det_dataset()
    crops = latest_crops()
    cc = cls_cfg()["crops"]
    size, pad = cc["input_size"], cc["padding"]
    weights = REPO / dcfg["project"] / dcfg["name"] / "weights" / "best.pt"
    model = YOLO(str(weights))
    print(f"detector : {weights.parent.parent.name}   conf {conf}")
    print(f"crops    : {crops.name}")

    rows, stats = [], Counter()
    rng = np.random.default_rng(0)
    for fold in folds:
        img_dir = ds / "images" / fold
        paths = sorted(img_dir.iterdir())
        if limit:
            paths = paths[:limit]
        print(f"\n{fold}: {len(paths):,} images", flush=True)
        t0 = time.perf_counter()
        for i in range(0, len(paths), batch):
            chunk = paths[i:i + batch]
            res = model.predict([str(p) for p in chunk], imgsz=dcfg["imgsz"],
                                conf=conf, iou=dcfg["val"]["iou"],
                                max_det=dcfg["val"]["max_det"], verbose=False,
                                device=dcfg["device"])
            for p, r in zip(chunk, res):
                H, W = r.orig_shape
                gt = gt_boxes(ds / "labels" / fold / f"{p.stem}.txt", W, H)
                source = p.stem.split("__")[0]
                ev = evaluable_regions(source, gt) if vocab_mask else set(HEADS)
                xy = r.boxes.xyxy.cpu().numpy()
                cl = r.boxes.cls.cpu().numpy().astype(int)
                cf = r.boxes.conf.cpu().numpy()
                # highest-confidence false positives first: those are the ones the
                # gate will actually be asked about
                order = np.argsort(-cf)
                per_region = Counter()
                img = None
                for k in order:
                    region = ID_TO_REGION[int(cl[k])]
                    if region not in HEADS:
                        continue
                    if per_region[region] >= max_per_image:
                        continue
                    b = xy[k]
                    stats[f"{fold}/{region}/proposed"] += 1
                    if region not in ev:
                        stats[f"{fold}/{region}/unevaluable"] += 1
                        continue
                    if any(iou(b, g) >= 0.5 for g in gt.get(region, [])):
                        continue
                    # Cross-class certainty: a detection that lands on an
                    # annotated box of a DIFFERENT region is a guaranteed true
                    # negative regardless of vocabulary -- that pixel region is
                    # already accounted for, and it is exactly the confusable
                    # case gates exist to reject.
                    kind = "hard"
                    for other, boxes in gt.items():
                        if other == region:
                            continue
                        if any(iou(b, g) >= 0.5 for g in boxes):
                            kind = "cross_class"
                            break
                    if img is None:
                        img = cv2.imread(str(p))
                        if img is None:
                            break
                    tagc = "x" if kind == "cross_class" else region[0]
                    rel = (f"{region}/{fold}/hardneg/"
                           f"{p.stem}_{tagc}{per_region[region]}.jpg")
                    if not _write(img, clip_box(b, W, H), crops / rel, size, pad):
                        continue
                    per_region[region] += 1
                    stats[f"{fold}/{region}/mined"] += 1
                    stats[f"{fold}/{region}/{kind}"] += 1
                    rows.append({"path": rel, "region": region, "fold": fold,
                                 "is_region": False, "items": {},
                                 "source": "hard_negative", "neg_kind": kind,
                                 "det_conf": float(cf[k]), "weight": 1.0})

                # Extra cross-class negatives straight from the annotation: an
                # annotated `head` box IS a true negative for is_hand and
                # is_torso, whatever the detector did. Free and uncontaminated.
                if cross_class:
                    for region in HEADS:
                        cand = [(o, g) for o, boxes in gt.items()
                                if (o, region) in GT_CROSS_PAIRS
                                for g in boxes]
                        rng.shuffle(cand)
                        for other, g in cand[:1]:      # at most one per region
                            if any(iou(g, gg) >= 0.5 for gg in gt.get(region, [])):
                                continue
                            if img is None:
                                img = cv2.imread(str(p))
                                if img is None:
                                    break
                            rel = (f"{region}/{fold}/hardneg/"
                                   f"{p.stem}_g{other[0]}.jpg")
                            if not _write(img, clip_box(g, W, H),
                                          crops / rel, size, pad):
                                continue
                            stats[f"{fold}/{region}/gt_cross"] += 1
                            rows.append({"path": rel, "region": region,
                                         "fold": fold, "is_region": False,
                                         "items": {},
                                         "source": "hard_negative",
                                         "neg_kind": "gt_cross",
                                         "det_conf": 1.0, "weight": 1.0})
            if (i + batch) % (batch * 40) == 0:
                done = min(i + batch, len(paths))
                print(f"  {done:,}/{len(paths):,}  "
                      f"({done / (time.perf_counter() - t0):.0f} img/s, "
                      f"{len(rows):,} mined)", flush=True)
    return rows, stats


def apply_cap(rows, existing, cap_ratio: float) -> tuple[list, dict]:
    """Keep the highest-confidence mined negatives when a gate would exceed the cap.

    `is_torso` was already 11.46:1 negative-heavy before mining. Past roughly 20:1
    the gate's loss is almost entirely negatives and `pos_weight` is doing all the
    work, so the cap is applied by detector confidence -- keeping the false
    positives the detector was most sure about, which are the ones the gate has to
    survive.
    """
    report = {}
    kept = []
    for region in HEADS:
        pos = sum(1 for r in existing
                  if r["region"] == region and r["fold"] == "train" and r["is_region"])
        neg = sum(1 for r in existing
                  if r["region"] == region and r["fold"] == "train" and not r["is_region"])
        mined_train = [r for r in rows if r["region"] == region and r["fold"] == "train"]
        mined_other = [r for r in rows if r["region"] == region and r["fold"] != "train"]
        budget = max(int(cap_ratio * pos) - neg, 0)
        dropped = 0
        if len(mined_train) > budget:
            mined_train = sorted(mined_train, key=lambda r: -r["det_conf"])[:budget]
            dropped = len([r for r in rows
                           if r["region"] == region and r["fold"] == "train"]) - budget
        kept.extend(mined_train)
        kept.extend(mined_other)
        report[region] = {
            "train_pos": pos, "train_neg_before": neg,
            "ratio_before": neg / max(pos, 1),
            "mined_train_kept": len(mined_train), "mined_train_dropped": dropped,
            "train_neg_after": neg + len(mined_train),
            "ratio_after": (neg + len(mined_train)) / max(pos, 1),
            "cap_ratio": cap_ratio,
        }
    return kept, report


def main() -> None:
    from ppe.train_cls import latest_crops

    ap = argparse.ArgumentParser()
    ap.add_argument("--conf", type=float, default=0.05)
    ap.add_argument("--max-per-image", type=int, default=3)
    ap.add_argument("--cap-ratio", type=float, default=20.0)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--reset", action="store_true",
                    help="drop previously mined negatives before mining again")
    ap.add_argument("--no-vocab-mask", action="store_true",
                    help="reproduce the original (contaminated) mining")
    ap.add_argument("--no-cross-class", action="store_true")
    args = ap.parse_args()

    crops = latest_crops()
    existing = json.loads((crops / "crops.json").read_text())
    MINED_KINDS = {"hard", "cross_class", "gt_cross"}
    old = [r for r in existing if r.get("neg_kind") in MINED_KINDS]
    if old and not args.reset:
        raise SystemExit(
            f"this crop cache already holds {len(old):,} hard negatives.\n"
            "  pass --reset to replace them, or the ratios compound silently.")
    if old:
        for r in old:
            (crops / r["path"]).unlink(missing_ok=True)
        existing = [r for r in existing if r.get("neg_kind") not in MINED_KINDS]
        print(f"reset: removed {len(old):,} previously mined negatives")

    rows, stats = mine(args.conf, args.max_per_image, limit=args.limit,
                       vocab_mask=not args.no_vocab_mask,
                       cross_class=not args.no_cross_class)
    kept, cap = apply_cap(rows, existing, args.cap_ratio)

    print(f"\n{'region':<10}{'train pos':>11}{'neg before':>12}{'ratio':>9}"
          f"{'mined':>9}{'dropped':>9}{'neg after':>11}{'ratio':>9}")
    for region, c in cap.items():
        print(f"{region:<10}{c['train_pos']:>11,}{c['train_neg_before']:>12,}"
              f"{c['ratio_before']:>8.2f}:1{c['mined_train_kept']:>9,}"
              f"{c['mined_train_dropped']:>9,}{c['train_neg_after']:>11,}"
              f"{c['ratio_after']:>8.2f}:1")

    print(f"\n{'fold':<7}{'region':<8}{'proposed':>10}{'unevaluable':>13}"
          f"{'mined':>9}{'  of which':>12}{'gt_cross':>10}")
    for fold in FOLDS:
        for region in HEADS:
            pr = stats[f"{fold}/{region}/proposed"]
            if not pr:
                continue
            ue = stats[f"{fold}/{region}/unevaluable"]
            mi = stats[f"{fold}/{region}/mined"]
            xc = stats[f"{fold}/{region}/cross_class"]
            gc = stats[f"{fold}/{region}/gt_cross"]
            print(f"{fold:<7}{region:<8}{pr:>10,}{ue:>13,}{mi:>9,}"
                  f"{f'{xc:,} cross':>12}{gc:>10,}")
    print(f"\nnegative kinds kept: "
          + "  ".join(f"{k}={sum(1 for r in kept if r['neg_kind'] == k):,}"
                      for k in ("hard", "cross_class", "gt_cross")))

    existing.extend(kept)
    (crops / "crops.json").write_text(json.dumps(existing), encoding="utf-8")
    m = json.loads((crops / "manifest.json").read_text())
    m["hard_negatives"] = {
        "conf": args.conf, "max_per_image": args.max_per_image,
        "cap_ratio": args.cap_ratio, "n_added": len(kept),
        "per_gate": cap,
        "per_fold": {f: sum(1 for r in kept if r["fold"] == f) for f in FOLDS},
        "mined_at": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    m["n_crops"] = len(existing)
    (crops / "manifest.json").write_text(json.dumps(m, indent=2), encoding="utf-8")
    print(f"\nadded {len(kept):,} hard negatives -> {crops.name}")
    print("repacking (labels and pixels both changed) ...", flush=True)
    from ppe.pack_crops import pack
    for region in HEADS:
        (crops / f"packed_{region}.json").unlink(missing_ok=True)
        pack(crops, region, m["crop_config"]["input_size"])


if __name__ == "__main__":
    main()
