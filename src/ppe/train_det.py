#!/usr/bin/env python
"""PPE Detection System script."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import yaml

from ppe.assemble import REPO, load_configs

REGIONS = ["person", "head", "hand", "torso"]


def det_cfg() -> dict:
    return yaml.safe_load((REPO / "configs" / "det.yaml").read_text(encoding="utf-8"))


def latest_det_dataset() -> Path:
    root = REPO / "data" / "det"
    cands = [p for p in root.iterdir() if (p / "manifest.json").exists()]
    if not cands:
        raise SystemExit("no detection dataset built -- run build_det first")
    return max(cands, key=lambda p: (p / "manifest.json").stat().st_mtime)


def _fmt(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m" if h else f"{m}m {s:02d}s"


def timing_trial(cfg, data_yaml: Path, workers: int) -> dict:
    """Two real epochs, then extrapolate. Ultralytics' first epoch carries dataset
    scan and warmup, so the projection uses the SECOND epoch's rate and adds the
    first as a one-off.
    """
    from ultralytics import YOLO

    n = int(cfg["timing_trial_epochs"])
    print(f"\n=== timing trial: {n} epochs on the real dataset", flush=True)
    t0 = time.perf_counter()
    model = YOLO(cfg["model"])
    model.train(
        data=str(data_yaml), epochs=n, imgsz=cfg["imgsz"], batch=cfg["batch"],
        cache=cfg["cache"], workers=workers, seed=cfg["seed"], device=cfg["device"],
        project=str(REPO / cfg["project"]), name=cfg["name"] + "_timing",
        exist_ok=True, val=False, plots=False, verbose=False,
    )
    elapsed = time.perf_counter() - t0

    res = model.trainer
    per_epoch = elapsed / max(n, 1)
    total = per_epoch * cfg["epochs"]
    batch = getattr(res, "batch_size", cfg["batch"])
    out = {
        "trial_epochs": n, "trial_seconds": round(elapsed, 1),
        "seconds_per_epoch": round(per_epoch, 1),
        "resolved_batch": batch,
        "projected_epochs": cfg["epochs"],
        "projected_seconds": round(total, 1),
        "projected_human": _fmt(total),
    }
    print(f"  {n} epochs took {_fmt(elapsed)}  ({per_epoch:.0f}s/epoch, "
          f"batch={batch})")
    print(f"  PROJECTED {cfg['epochs']} epochs: {_fmt(total)}"
          f"  (+ early stop at patience {cfg['patience']})")
    return out


def train(cfg, data_yaml: Path, workers: int, resume: bool = False,
          fraction: float = 1.0, name: str | None = None):
    from ultralytics import YOLO
    run_name = name or cfg["name"]
    last = REPO / cfg["project"] / run_name / "weights" / "last.pt"
    t0 = time.perf_counter()
    if resume and last.exists():
        done = 0
        csv = REPO / cfg["project"] / run_name / "results.csv"
        if csv.exists():
            done = max(len(csv.read_text().strip().splitlines()) - 1, 0)
        print(f"resuming from {last} ({done} epochs already done)")
        model = YOLO(str(last))
        model.train(resume=True)
        return model, time.perf_counter() - t0

    model = YOLO(cfg["model"])
    model.train(
        data=str(data_yaml), epochs=cfg["epochs"], imgsz=cfg["imgsz"],
        batch=cfg["batch"], cache=cfg["cache"], workers=workers,
        seed=cfg["seed"], device=cfg["device"], patience=cfg["patience"],
        fraction=fraction,
        project=str(REPO / cfg["project"]), name=run_name, exist_ok=True,
        plots=True, verbose=True,
    )
    return model, time.perf_counter() - t0


# ------------------------------------------------------------- determinism
# Shared by both arms. `batch: -1` (AutoBatch) probes free VRAM, which varies
# between runs, so it resolved to 12 on one run and 11 on the next at seed 0 and
# the epoch-1 loss differed. Neither arm was reproducible. The probe below is the
# check that a PINNED batch fixes it, and it is deliberately one implementation
# used by both trainers -- a determinism check that differs between the arms
# would be the same class of defect as S1.1's three verdict implementations.

def results_rows(project: str, run_name: str) -> list[dict]:
    """Per-epoch rows of results.csv, with the non-reproducible columns dropped.

    `time` is wall clock and will never match. Everything else -- train losses,
    val losses, val metrics, lr -- is a function of the computation and must.
    Comparing the whole row, not just the epoch-1 loss, is the stronger check:
    the val metrics are computed from the WEIGHTS, so they catch a divergence
    that a loss accumulator could average away.
    """
    import csv
    p = REPO / project / run_name / "results.csv"
    if not p.exists():
        return []
    rows = []
    for r in csv.DictReader(p.read_text().splitlines()):
        rows.append({k.strip(): round(float(v), 8)
                     for k, v in r.items()
                     if k and k.strip() not in ("time", "epoch") and v not in (None, "")})
    return rows


def compare_runs(a: list[dict], b: list[dict]) -> tuple[bool, list[str]]:
    if not a or not b or len(a) != len(b):
        return False, [f"row count {len(a)} vs {len(b)}"]
    diffs = []
    for i, (ra, rb) in enumerate(zip(a, b)):
        for k in sorted(set(ra) | set(rb)):
            if ra.get(k) != rb.get(k):
                diffs.append(f"epoch {i + 1}  {k}: {ra.get(k)} vs {rb.get(k)}")
    return not diffs, diffs


def determinism_probe(train_fn, cfg, data_yaml: Path, fraction: float,
                      arm: str) -> dict:
    """Train twice at the same seed and require identical results.csv."""
    import shutil
    out = REPO / cfg["project"]
    out.mkdir(parents=True, exist_ok=True)
    runs = []
    for k in (1, 2):
        nm = f"{cfg['name']}_det{k}"
        shutil.rmtree(out / nm, ignore_errors=True)
        t0 = time.perf_counter()
        train_fn(nm)
        rows = results_rows(cfg["project"], nm)
        runs.append(rows)
        print(f"  {arm} run {k}: {_fmt(time.perf_counter() - t0)}, "
              f"{len(rows)} epochs recorded")
        for i, r in enumerate(rows):
            loss = {k2: v for k2, v in r.items() if "train/" in k2}
            print(f"    epoch {i + 1} train loss {loss}")
    same, diffs = compare_runs(runs[0], runs[1])
    print(f"\n  determinism [{arm}] batch={cfg['batch']} seed={cfg['seed']}: "
          f"{'IDENTICAL' if same else 'DIVERGED'}")
    for d in diffs[:12]:
        print(f"    {d}")
    for nm in (f"{cfg['name']}_det1", f"{cfg['name']}_det2"):
        shutil.rmtree(out / nm, ignore_errors=True)
    return {"arm": arm, "batch": cfg["batch"], "seed": cfg["seed"],
            "fraction": fraction, "identical": same,
            "run1": runs[0], "run2": runs[1], "diffs": diffs}


def evaluate(weights: Path, data_yaml: Path, cfg, split: str = "val") -> dict:
    from ultralytics import YOLO
    m = YOLO(str(weights))
    r = m.val(data=str(data_yaml), imgsz=cfg["imgsz"], split=split,
              conf=cfg["val"]["conf"], iou=cfg["val"]["iou"],
              max_det=cfg["val"]["max_det"], device=cfg["device"],
              project=str(REPO / cfg["project"]), name=f"{cfg['name']}_{split}",
              exist_ok=True, plots=False, verbose=False)
    out = {"split": split, "map50": float(r.box.map50), "map": float(r.box.map),
           "per_class": {}}
    for i, name in enumerate(REGIONS):
        try:
            out["per_class"][name] = {
                "precision": float(r.box.p[i]), "recall": float(r.box.r[i]),
                "map50": float(r.box.ap50[i]), "map": float(r.box.ap[i]),
            }
        except (IndexError, TypeError):
            out["per_class"][name] = None
    return out


def report(res: dict, cfg) -> bool:
    g = cfg["gates"]
    print(f"\n=== detector, {res['split']} split")
    print(f"  mAP50 {res['map50']:.4f}   mAP50-95 {res['map']:.4f}")
    print(f"  {'class':<10}{'precision':>12}{'recall':>10}{'mAP50':>10}{'mAP50-95':>11}")
    ok = True
    for name in REGIONS:
        c = res["per_class"].get(name)
        if not c:
            print(f"  {name:<10}{'--':>12}")
            continue
        flag = ""
        if name in ("head", "hand"):
            gate = g[f"{name}_recall"]
            passed = c["recall"] > gate
            ok &= passed
            flag = f"   {'PASS' if passed else 'FAIL'} (gate > {gate:.2f})"
        elif name == "torso":
            flag = ("   detector-limited" if c["recall"] < g["torso_recall_advisory"]
                    else "   ok (advisory)")
        print(f"  {name:<10}{c['precision']:>12.4f}{c['recall']:>10.4f}"
              f"{c['map50']:>10.4f}{c['map']:>11.4f}{flag}")
    return ok


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--trial-only", action="store_true")
    ap.add_argument("--skip-trial", action="store_true")
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--resume", action="store_true",
                    help="continue from weights/last.pt")
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--imgsz", type=int, default=None)
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--batch", type=int, default=None)
    ap.add_argument("--from-weights", default=None,
                    help="fine-tune from these weights instead of the pretrained "
                         "checkpoint (the 960 fine-tune starts from the 640 model)")
    ap.add_argument("--name", default=None)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--determinism", action="store_true",
                    help="train twice at seed 0 and require identical results.csv")
    args = ap.parse_args()

    cfg = det_cfg()
    for k in ("imgsz", "epochs", "batch", "name"):
        if getattr(args, k) is not None:
            cfg[k] = getattr(args, k)
    if args.from_weights:
        cfg["model"] = args.from_weights
    ds = latest_det_dataset()
    data_yaml = ds / "data.yaml"
    workers = args.workers if args.workers is not None else cfg["workers"]
    m = json.loads((ds / "manifest.json").read_text())
    print(f"dataset : {ds.name}  train={m['images']['train']:,} "
          f"val={m['images']['val']:,} test={m['images']['test']:,}")

    out_dir = REPO / cfg["project"] / cfg["name"]
    weights = out_dir / "weights" / "best.pt"

    if args.determinism:
        res = determinism_probe(
            lambda nm: train(cfg, data_yaml, workers,
                             fraction=args.fraction, name=nm),
            cfg, data_yaml, args.fraction, arm="detector")
        (REPO / cfg["project"] / "determinism.json").write_text(
            json.dumps(res, indent=2), encoding="utf-8")
        raise SystemExit(0 if res["identical"] else 1)

    if args.eval_only:
        if not weights.exists():
            raise SystemExit(f"no trained weights at {weights}")
    else:
        info = {}
        if not args.skip_trial and not args.resume:
            info = timing_trial(cfg, data_yaml, workers)
            (REPO / "runs").mkdir(exist_ok=True)
            (REPO / cfg["project"] / "timing_trial.json").write_text(
                json.dumps(info, indent=2), encoding="utf-8")
            if args.trial_only:
                return
        _, secs = train(cfg, data_yaml, workers, resume=args.resume)
        print(f"\ntraining wall time: {_fmt(secs)}")

    results = {s: evaluate(weights, data_yaml, cfg, s) for s in ("val", "test")}
    passed = all(report(results[s], cfg) for s in ("val", "test"))
    (REPO / cfg["project"] / "results.json").write_text(
        json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nB2.1 gate (head & hand recall > 0.80): "
          f"{'PASS' if passed else 'FAIL'}")


if __name__ == "__main__":
    main()
