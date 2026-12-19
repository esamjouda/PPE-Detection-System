#!/usr/bin/env python
"""PPE Detection System script."""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from ppe import verdict
from ppe.assemble import REPO
from ppe.build_single_stage import flat_cfg
from ppe.labels import REGION_ITEMS, UNKNOWN
from ppe.pipeline import ground_truth
from ppe.regions import iou


def latest_single() -> Path:
    root = REPO / "data" / "single"
    c = [p for p in root.iterdir() if (p / "manifest.json").exists()]
    if not c:
        raise SystemExit("no single-stage dataset -- run build_single_stage first")
    return max(c, key=lambda p: (p / "manifest.json").stat().st_mtime)


# Federated evaluable set and all accounting come from ppe.verdict, the single
# implementation both arms share. Nothing in this file reimplements them.


def evaluate_single(n_images: int, confs, federated: bool = True,
                    seed: int = 0) -> dict:
    from ultralytics import YOLO

    fcfg = flat_cfg()
    classes = fcfg["classes"]
    pairs = fcfg["eval"]["item_pair"]
    tcfg = fcfg["train"]
    weights = REPO / tcfg["project"] / tcfg["name"] / "weights" / "best.pt"
    if not weights.exists():
        raise SystemExit(f"no single-stage weights at {weights} -- not trained yet")
    model = YOLO(str(weights))

    gt = ground_truth("test")
    paths = sorted(gt)
    rng = np.random.default_rng(seed)
    if n_images and n_images < len(paths):
        paths = [paths[i] for i in rng.choice(len(paths), n_images, replace=False)]
    print(f"single-stage: {len(paths):,} test images, "
          f"{'federated' if federated else 'standard'} scoring", flush=True)

    runs = {}
    for conf in confs:
        stats = verdict.blank_stats()
        recall = verdict.blank_recall()
        ind = verdict.industrial_sources()
        dom = {d: verdict.blank_stats() for d in ("industrial", "web")}
        t_det = 0.0
        n_done = 0
        B = 24
        for i in range(0, len(paths), B):
            chunk = paths[i:i + B]
            t0 = time.perf_counter()
            res = model.predict([str(p) for p in chunk], imgsz=tcfg["imgsz"],
                                conf=conf, iou=0.7, max_det=300, verbose=False,
                                device=tcfg["device"])
            t_det += time.perf_counter() - t0
            n_done += len(chunk)
            for p, r in zip(chunk, res):
                g = gt[p]
                ev = (verdict.evaluable_items(g["source"], g["regions"])
                      if federated else set(stats))
                xy = r.boxes.xyxy.cpu().numpy()
                cl = r.boxes.cls.cpu().numpy().astype(int)
                pred = defaultdict(list)
                for b, c in zip(xy, cl):
                    pred[classes[int(c)]].append(b)
                props = verdict.proposals_from_flat(pred, pairs)
                verdict.score_scene(g["regions"], props, ev, stats, recall)
                verdict.score_scene(g["regions"], props, ev,
                                    dom[verdict.domain_of(g["source"], ind)])
            if (i + B) % (B * 40) == 0:
                print(f"  conf {conf}: {min(i + B, len(paths)):,}/{len(paths):,}",
                      flush=True)

        out = verdict.summarise(stats, recall)
        out["by_domain"] = {d: verdict.summarise(s)["items"] for d, s in dom.items()}
        out.update(scoring="federated" if federated else "standard",
                   conf=conf, seed=seed, n_images=n_done,
                   fps={"detector": n_done / max(t_det, 1e-9)})
        runs[f"conf{conf}"] = out
        print(f"\n--- single-stage conf {conf} "
              f"({'federated' if federated else 'standard'})")
        print("  region recall: " + "  ".join(
            f"{r}={v['recall']:.3f}" for r, v in out["region_recall"].items()))
        print(f"{'item':<18}{'P mat':>8}{'R mat':>8}{'F1 mat':>9}"
              f"{'F1 chg':>9}{'tp':>7}{'phantom':>9}{'fn':>7}")
        for it, e in out["items"].items():
            print(f"{it:<18}{e['matched']['precision']:>8.3f}"
                  f"{e['matched']['recall']:>8.3f}{e['matched']['f1']:>9.3f}"
                  f"{e['charged']['f1']:>9.3f}{e['tp']:>7,}"
                  f"{e['phantom_fp']:>9,}{e['fn']:>7,}")
        print(f"detector throughput: {out['fps']['detector']:.1f} FPS")

    d = REPO / "runs" / "single"
    d.mkdir(parents=True, exist_ok=True)
    tag = "federated" if federated else "standard"
    (d / f"item_results_{tag}.json").write_text(json.dumps(runs, indent=2),
                                                encoding="utf-8")
    return runs


def evaluate_ablation(n_images: int, confs, federated: bool = True,
                      seed: int = 0) -> dict:
    """Stage 1 alone, same verdict logic.

    The region detector carries no item information, so with Stage 2 removed the
    only honest verdict is UNKNOWN for every item. That scores 0 on every item by
    construction, which is the point: it is the floor the cascade's Stage 2 has to
    beat, and it makes explicit that Stage 1 contributes localisation only.

    The informative number here is region recall -- the ceiling Stage 2 inherits.
    """
    from ppe.pipeline import Cascade
    from ppe.train_det import det_cfg

    cfg_d = det_cfg()
    weights = REPO / cfg_d["project"] / cfg_d["name"] / "weights" / "best.pt"
    cas = Cascade(weights, REPO / "runs" / "cls", imgsz=cfg_d["imgsz"])
    gt = ground_truth("test")
    paths = sorted(gt)
    rng = np.random.default_rng(seed)
    if n_images and n_images < len(paths):
        paths = [paths[i] for i in rng.choice(len(paths), n_images, replace=False)]

    runs = {}
    for conf in confs:
        rr = {r: {"hit": 0, "total": 0} for r in REGION_ITEMS}
        for p in paths:
            img = cv2.imread(str(p))
            if img is None:
                continue
            det = cas.detect(img, conf=conf)
            for g in gt[p]["regions"]:
                region = g["region"]
                rr[region]["total"] += 1
                gb = np.asarray(g["box"], np.float64)
                if any(iou(gb, np.asarray(d["box"], np.float64)) > 0.5
                       for d in det.get(region, [])):
                    rr[region]["hit"] += 1
        runs[f"conf{conf}"] = {
            "conf": conf,
            "region_recall": {r: v["hit"] / max(v["total"], 1) for r, v in rr.items()},
            "items": {it: {"matched": {"f1": 0.0}, "charged": {"f1": 0.0}}
                      for v in REGION_ITEMS.values() for it in v},
            "note": "Stage 1 alone answers UNKNOWN for every item by construction; "
                    "region recall is the ceiling Stage 2 inherits",
        }
        print(f"ablation conf {conf}: " + "  ".join(
            f"{r}={v:.3f}" for r, v in runs[f"conf{conf}"]["region_recall"].items()))

    d = REPO / "runs" / "single"
    d.mkdir(parents=True, exist_ok=True)
    (d / "ablation_stage1_only.json").write_text(json.dumps(runs, indent=2),
                                                 encoding="utf-8")
    return runs


def confusion(split: str = "test") -> dict:
    """Flat-schema confusion matrix -- the head/face and hand/glove confusions
    that motivated the two-stage design, read directly."""
    from ultralytics import YOLO

    fcfg = flat_cfg()
    ds = latest_single()
    tcfg = fcfg["train"]
    weights = REPO / tcfg["project"] / tcfg["name"] / "weights" / "best.pt"
    if not weights.exists():
        raise SystemExit(f"no single-stage weights at {weights}")
    m = YOLO(str(weights))
    r = m.val(data=str(ds / "data.yaml"), imgsz=tcfg["imgsz"], split=split,
              conf=0.001, iou=0.7, max_det=300, device=tcfg["device"],
              project=str(REPO / tcfg["project"]),
              name=f"{tcfg['name']}_{split}", exist_ok=True, plots=True,
              verbose=False)
    cm = r.confusion_matrix.matrix
    names = fcfg["classes"] + ["background"]
    col = cm.sum(axis=0)
    out = {"matrix": cm.tolist(), "names": names,
           "map50": float(r.box.map50), "map": float(r.box.map)}
    print(f"\nconfusion (rows predicted, cols actual), normalised by actual")
    w = max(len(n) for n in names) + 1
    print(" " * w + "".join(f"{n[:9]:>11}" for n in names))
    for i, n in enumerate(names):
        print(f"{n:<{w}}" + "".join(
            f"{(cm[i][j] / col[j] if col[j] else 0):>11.3f}"
            for j in range(len(names))))

    pairs = [("helmet", "no_helmet"), ("no_helmet", "helmet"),
             ("gloves", "no_gloves"), ("no_gloves", "gloves"),
             ("vest", "no_vest"), ("no_vest", "vest"),
             ("mask", "no_mask"), ("goggles", "no_goggles")]
    print(f"\nstatus-pair confusions (the flat schema's characteristic failure)")
    key = {}
    for a, b in pairs:
        if a in fcfg["classes"] and b in fcfg["classes"]:
            i, j = names.index(a), names.index(b)
            v = cm[i][j] / col[j] if col[j] else 0.0
            print(f"  actual {b:<12} predicted as {a:<12} {v:>7.3f}")
            key[f"{b}_as_{a}"] = float(v)
    out["key_confusions"] = key
    (REPO / "runs" / "single" / "confusion.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, default=2000)
    ap.add_argument("--conf", type=float, nargs="+", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--standard", action="store_true",
                    help="also report non-federated scoring, for the delta")
    ap.add_argument("--ablation-only", action="store_true")
    ap.add_argument("--confusion-only", action="store_true")
    args = ap.parse_args()
    confs = args.conf or flat_cfg()["eval"]["conf"]

    if args.ablation_only:
        evaluate_ablation(args.images, confs, seed=args.seed)
        return
    if not args.confusion_only:
        evaluate_single(args.images, confs, federated=True, seed=args.seed)
        if args.standard:
            evaluate_single(args.images, confs, federated=False, seed=args.seed)
        evaluate_ablation(args.images, confs, seed=args.seed)
    confusion("test")


if __name__ == "__main__":
    main()
