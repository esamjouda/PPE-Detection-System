#!/usr/bin/env python
"""PPE Detection System script."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

from ppe.assemble import REPO
from ppe.build_single_stage import flat_cfg
from ppe.eval_single_stage import latest_single
from ppe.train_det import _fmt, determinism_probe


def timing_trial(cfg, data_yaml: Path, n: int = 2) -> dict:
    from ultralytics import YOLO

    print(f"\n=== timing trial: {n} epochs on the real dataset", flush=True)
    t0 = time.perf_counter()
    model = YOLO(cfg["model"])
    model.train(
        data=str(data_yaml), epochs=n, imgsz=cfg["imgsz"], batch=cfg["batch"],
        cache=cfg["cache"], workers=cfg["workers"], seed=cfg["seed"],
        device=cfg["device"], project=str(REPO / cfg["project"]),
        name=cfg["name"] + "_timing", exist_ok=True, val=False, plots=False,
        verbose=False,
    )
    elapsed = time.perf_counter() - t0
    per_epoch = elapsed / max(n, 1)
    total = per_epoch * cfg["epochs"]
    batch = getattr(model.trainer, "batch_size", cfg["batch"])
    print(f"  {n} epochs took {_fmt(elapsed)}  ({per_epoch:.0f}s/epoch, "
          f"batch={batch})")
    print(f"  PROJECTED {cfg['epochs']} epochs: {_fmt(total)}"
          f"  (+ early stop at patience {cfg['patience']})")
    return {"trial_epochs": n, "seconds_per_epoch": round(per_epoch, 1),
            "resolved_batch": batch, "projected_seconds": round(total, 1),
            "projected_human": _fmt(total)}


def train(cfg, data_yaml: Path, resume: bool = False,
          fraction: float = 1.0, name: str | None = None):
    from ultralytics import YOLO

    run_name = name or cfg["name"]
    last = REPO / cfg["project"] / run_name / "weights" / "last.pt"
    t0 = time.perf_counter()
    if resume and last.exists():
        print(f"resuming from {last}")
        model = YOLO(str(last))
        model.train(resume=True)
        return model, time.perf_counter() - t0
    model = YOLO(cfg["model"])
    model.train(
        data=str(data_yaml), epochs=cfg["epochs"], imgsz=cfg["imgsz"],
        batch=cfg["batch"], cache=cfg["cache"], workers=cfg["workers"],
        seed=cfg["seed"], device=cfg["device"], patience=cfg["patience"],
        fraction=fraction,
        project=str(REPO / cfg["project"]), name=run_name, exist_ok=True,
        plots=True, verbose=True,
    )
    return model, time.perf_counter() - t0


def report(cfg, data_yaml: Path, split: str = "test") -> dict:
    from ultralytics import YOLO

    weights = REPO / cfg["project"] / cfg["name"] / "weights" / "best.pt"
    m = YOLO(str(weights))
    r = m.val(data=str(data_yaml), imgsz=cfg["imgsz"], split=split, conf=0.001,
              iou=0.7, max_det=300, device=cfg["device"],
              project=str(REPO / cfg["project"]),
              name=f"{cfg['name']}_{split}", exist_ok=True, plots=False,
              verbose=False)
    classes = flat_cfg()["classes"]
    out = {"split": split, "map50": float(r.box.map50), "map": float(r.box.map),
           "per_class": {}}
    print(f"\n=== single-stage, {split}: mAP50 {out['map50']:.4f}  "
          f"mAP50-95 {out['map']:.4f}")
    print(f"  {'class':<16}{'P':>10}{'R':>10}{'mAP50':>10}")
    for i, n in enumerate(classes):
        try:
            e = {"precision": float(r.box.p[i]), "recall": float(r.box.r[i]),
                 "map50": float(r.box.ap50[i])}
        except (IndexError, TypeError):
            e = None
        out["per_class"][n] = e
        if e:
            print(f"  {n:<16}{e['precision']:>10.4f}{e['recall']:>10.4f}"
                  f"{e['map50']:>10.4f}")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial-only", action="store_true")
    ap.add_argument("--skip-trial", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--determinism", action="store_true",
                    help="S1.6: train twice at seed 0 and compare epoch-1 loss")
    args = ap.parse_args()

    fcfg = flat_cfg()
    cfg = dict(fcfg["train"])
    if args.epochs:
        cfg["epochs"] = args.epochs
    ds = latest_single()
    data_yaml = ds / "data.yaml"
    m = json.loads((ds / "manifest.json").read_text())
    print(f"dataset : {ds.name}  train={m['images']['train']:,} "
          f"val={m['images']['val']:,} test={m['images']['test']:,}")
    print(f"classes : {len(cfg and fcfg['classes'])} {fcfg['classes']}")

    out = REPO / cfg["project"]
    out.mkdir(parents=True, exist_ok=True)

    if args.determinism:
        res = determinism_probe(
            lambda nm: train(cfg, data_yaml, fraction=args.fraction, name=nm),
            cfg, data_yaml, args.fraction, arm="single-stage")
        (out / "determinism.json").write_text(json.dumps(res, indent=2),
                                              encoding="utf-8")
        raise SystemExit(0 if res["identical"] else 1)

    if not args.eval_only:
        if not args.skip_trial and not args.resume:
            info = timing_trial(cfg, data_yaml)
            (out / "timing_trial.json").write_text(json.dumps(info, indent=2),
                                                   encoding="utf-8")
            if args.trial_only:
                return
        _, secs = train(cfg, data_yaml, resume=args.resume,
                        fraction=args.fraction, name=args.name)
        print(f"\ntraining wall time: {_fmt(secs)}")

    res = {s: report(cfg, data_yaml, s) for s in ("val", "test")}
    (out / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
