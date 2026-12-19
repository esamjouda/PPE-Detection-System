#!/usr/bin/env python
"""PPE Detection System script."""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))      # repo convention; `ppe` is not installed

RUN_A = dict(epochs=40, imgsz=640, batch=24, lr0=0.01,  name="fused_A_640")
RUN_B = dict(epochs=20, imgsz=960, batch=16, lr0=0.003, name="fused_B_960")

# Stage C -- yolo26s, run ONLY after the resolution ablation shows whether resolution pays.
#
#   if  B960 - A960  is a real gain  ->  yolo26s at 960
#   if  it is flat                   ->  yolo26s at 640, and spend the headroom
#                                        on capacity instead of pixels
#
# Batch is the binding constraint, not time. Measured baseline: yolo26n @640
# batch 24 peaked at 3.52 GB of 8 (throughput probe, confirmed 3.61-3.67 GB in the
# determinism runs). Scaling by (imgsz)^2, batch, and ~1.5x for the s-width:
#
#   yolo26s @640  batch 16  ~=  3.5 GB      comfortable
#   yolo26s @960  batch 16  ~=  7.9 GB      will OOM once fragmented
#   yolo26s @960  batch 10  ~=  5.0 GB      the safe point
#
# These are estimates. Measure the real peak with a short two-epoch run before
# scheduling anything overnight.
RUN_C_960 = dict(epochs=45, imgsz=960, batch=10, lr0=0.01, name="fused_C_s960")
RUN_C_640 = dict(epochs=55, imgsz=640, batch=16, lr0=0.01, name="fused_C_s640")


def build_overrides(data: str, weights: str, spec: dict, project: str,
                    seed: int, workers: int, device: int, mosaic: float,
                    resume: str | None = None) -> dict:
    if resume:
        # Ultralytics reads epoch, optimiser state and the original save_dir
        # out of the checkpoint, so the run continues in place rather than
        # starting a new numbered directory.
        return dict(model=resume, data=data, resume=resume,
                    workers=workers, device=device)
    return dict(
        model=weights, data=data,
        epochs=spec["epochs"], imgsz=spec["imgsz"], batch=spec["batch"],
        lr0=spec["lr0"],
        name=spec["name"], project=project,
        seed=seed, workers=workers, device=device,
        cache=False, patience=0,          # fixed schedule; the training
                                          # curves are flat, so early stop would
                                          # only add run-to-run variance
        mosaic=mosaic, close_mosaic=10,
        exist_ok=False, deterministic=True,
        val=True, plots=True,
    )


def run_one(spec, data, weights, args, sidecar, validity, man):
    """One training run through the fused trainer with region-validity masking enabled."""
    import torch
    from ppe.train_fused import FusedTrainer, SidecarView
    from ppe.custom_loss import (MaskedFusedDetectionLoss, load_validity,
                                 attach_b8_mosaic, attach_b8_labels, split_cls_b8)

    ov = build_overrides(data, weights, spec, args.project, args.seed,
                         args.workers, args.device, args.mosaic,
                         resume=getattr(args, "resume", None))
    # --resume applies to the FIRST stage this process runs, then is cleared.
    # Leaving it set made `--stage both --resume <A/last.pt>` finish Run A and
    # then hand Run B the same finished checkpoint, which ultralytics rejects
    # with "training to 40 epochs is finished, nothing to resume" -- after Run A
    # had already completed. Run B is a fine-tune from A's best.pt, never a
    # resume, so it must start clean.
    _resumed = getattr(args, "resume", None)
    args.resume = None
    pos_w = [man["item_pos_weight"][i] for i in man["items"]]

    print(f"\n=== {spec['name']} ===")
    print(f"  weights   {weights}")
    if _resumed:
        print(f"  RESUMING from {_resumed} -- epochs, lr schedule and "
              f"optimiser state come from the checkpoint, not from the spec")
    else:
        print(f"  {spec['epochs']} ep @ {spec['imgsz']}, batch {spec['batch']}, "
              f"lr0 {spec['lr0']}")
    print(f"  item pos_weight : "
          + ", ".join(f"{n} {w:.2f}" for n, w in zip(man["items"], pos_w)))
    print(f"  region weights  : disabled")
    print(f"  region mask     : {'ON' if validity else 'OFF'}  "
          f"mosaic {args.mosaic}")

    trainer = FusedTrainer(
        overrides=ov, sidecar=sidecar, item_pos_weight=pos_w,
        region_weights=None,
        item_gain=args.item_gain, tal_topk=args.tal_topk,
        n_regions=len(man["regions"]),            # 3 regions, torso retired
    )
    # Swap in the masked loss and the vocabulary-grouped mosaic.
    trainer._b8_validity = validity
    if validity is not None:
        _patch_trainer(trainer, validity, MaskedFusedDetectionLoss,
                       attach_b8_mosaic, split_cls_b8, attach_b8_labels)

    t0 = time.perf_counter()
    trainer.train()
    return {"name": spec["name"], "wall_h": round((time.perf_counter() - t0) / 3600, 2),
            "best": str(Path(trainer.save_dir) / "weights" / "best.pt"),
            "save_dir": str(trainer.save_dir), **spec}


def _harden_save_metrics(trainer) -> None:
    """Never let a transient file lock kill a multi-hour run.

    Ultralytics appends one row to results.csv after every epoch with a bare
    `open(self.csv, "a")` and no error handling. On Windows any other process
    holding the file for even a moment -- a reader tailing progress, an indexer,
    an antivirus scan, a sync client -- raises PermissionError, which propagates
    out of `_do_train` and ends the run. This is not hypothetical: it killed
    Run A at epoch 5 of 40 because the CSV was being read to display progress.

    A metrics row is bookkeeping. Losing one is nothing; losing the run is hours.
    Retry a few times, then skip the row and carry on -- the checkpoint in
    weights/ is the artefact that matters, and it is written separately.
    """
    base = trainer.save_metrics

    def save_metrics(*a, **kw):
        for attempt in range(6):
            try:
                return base(*a, **kw)
            except PermissionError:
                if attempt < 5:
                    time.sleep(0.4 * (attempt + 1))
                    continue
                import warnings
                warnings.warn(
                    "results.csv is locked; skipping this epoch's metrics row. "
                    "Training continues and weights are unaffected.",
                    RuntimeWarning, stacklevel=2)
                return None

    trainer.save_metrics = save_metrics


def _patch_trainer(trainer, validity, loss_cls, attach_mosaic, split_fn,
                   attach_labels=None):
    """Wire the region-validity mask into an existing FusedTrainer without forking it.

    Four hooks:
      build_dataset      attach the grouped Mosaic after transforms are built,
                         and again after close_mosaic rebuilds them
      preprocess_batch   split the 3 validity columns out of cls
      _make_criterion    use the masked loss on BOTH end2end branches
    """
    if attach_labels is None:
        from ppe.custom_loss import attach_b8_labels as attach_labels
    base_build = trainer.build_dataset
    base_pre = trainer.preprocess_batch
    base_crit = trainer._make_criterion
    _harden_save_metrics(trainer)

    def build_dataset(img_path, mode="train", batch=None):
        ds = base_build(img_path, mode, batch)
        # Both folds: the validator splits `cls` on its width, so val labels must
        # carry the same 14 columns train does.
        attach_labels(ds, validity)
        if mode == "train":
            attach_mosaic(ds, validity)
            # close_mosaic re-attachment used to be a closure assigned here. It
            # is now a method on the masked dataset class, because an instance
            # attribute holding a local function cannot be pickled to a spawned
            # dataloader worker -- "Can't pickle local object
            # '_patch_trainer.<locals>.build_dataset.<locals>.close_mosaic'".
        return ds

    def preprocess_batch(batch):
        batch = base_pre(batch)
        return split_fn(batch)

    def _make_criterion(model):
        crit = base_crit(model)
        # FusedE2ELoss wraps two FusedDetectionLoss; both must mask or half the
        # gradient still carries the defect.
        for name in ("one2many", "one2one"):
            sub = getattr(crit, name, None)
            if sub is not None:
                sub.__class__ = loss_cls
                sub._install()          # re-classing skips __init__; wrap bce now
        if not hasattr(crit, "one2many"):
            crit.__class__ = loss_cls
            crit._install()
        return crit

    trainer.build_dataset = build_dataset
    trainer.preprocess_batch = preprocess_batch
    trainer._make_criterion = _make_criterion


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--b8", default=str(REPO / "data" / "b8" / "b8"),
                    help="dataset dir written by scripts/build_dataset.py (contains data.yaml, items.npz, manifest)")
    ap.add_argument("--validity", default=None,
                    help="defaults to <--b8>/region_valid.npz, which the dataset build writes "
                         "covering the corpus AND the new train-only sources. The "
                         "copy in data/b8/ covers the corpus only: using it "
                         "would fail open on every Construction-PPE and site-"
                         "negative image and quietly shrink the mask's coverage.")
    ap.add_argument("--model", default=str(REPO / "yolo26n.pt"))
    ap.add_argument("--project", default=str(REPO / "runs" / "fused"))
    ap.add_argument("--run-name",
                    help="override the run directory name. Use it when "
                         "training a DIFFERENT backbone on the same "
                         "schedule, so the arms do not collide.")
    ap.add_argument("--stage", choices=["A", "B", "both", "C"], default="both")
    ap.add_argument("--c-imgsz", type=int, choices=[640, 960],
                    help="Stage C resolution. Do not guess -- read it off the resolution ablation: "
                         "960 if B960-A960 is a real gain, 640 if it is flat.")
    ap.add_argument("--c-model", default="yolo26s.pt")
    ap.add_argument("--run-a-weights", help="skip A and fine-tune from these")
    ap.add_argument("--resume",
                    help="path to a run's weights/last.pt. Continues that "
                         "run in place -- same directory, same epoch counter, "
                         "same optimiser state. Use after a crash instead of "
                         "restarting from epoch 1.")
    ap.add_argument("--no-mask", action="store_true",
                    help="ablation: train without the region-validity mask")
    ap.add_argument("--mosaic", type=float, default=1.0,
                    help="1.0 keeps mosaic with vocabulary-grouped partners; "
                         "0.0 sidesteps the grouping at a real augmentation cost")
    ap.add_argument("--item-gain", type=float, default=1.0)
    ap.add_argument("--tal-topk", type=int, default=10)     # ultralytics default
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=10)
    ap.add_argument("--device", type=int, default=0)
    args = ap.parse_args()

    from ppe.train_fused import SidecarView
    from ppe.custom_loss import load_validity

    b8 = Path(args.b8)
    man = json.loads((b8 / "manifest.json").read_text())
    data = str(b8 / "data.yaml")
    sidecar = SidecarView(b8 / "items.npz")
    vpath = Path(args.validity) if args.validity else b8 / "region_valid.npz"
    base_v = REPO / "data" / "b8" / "region_valid.npz"
    if (vpath.exists() and base_v.exists()
            and base_v.stat().st_mtime > vpath.stat().st_mtime):
        raise SystemExit(
            f"{base_v} is NEWER than {vpath}.\n"
            f"The corpus validity file changed after the dataset was built, so the merged mask "
            f"no longer matches it. Re-run scripts/build_dataset.py before "
            f"training -- otherwise the mask covers the wrong images.")
    validity = None if args.no_mask else load_validity(vpath)

    print(f"Fused run")
    print(f"  dataset  {b8}  ({man['n_images']:,} images, {man['n_boxes']:,} boxes)")
    print(f"  regions  {man['regions']}")
    print(f"  items    {man['items']}")
    if args.no_mask:
        print("  region-validity mask DISABLED (ablation arm)")

    results = []
    weights = args.model
    if args.stage in ("A", "both"):
        spec_a = dict(RUN_A)
        if args.run_name:
            spec_a["name"] = args.run_name
        r = run_one(spec_a, data, weights, args, sidecar, validity, man)
        results.append(r)
        weights = r["best"]
    if args.run_a_weights:
        weights = args.run_a_weights
    if args.stage == "C":
        if not args.c_imgsz:
            raise SystemExit(
                "Stage C needs --c-imgsz, and the value comes from the resolution "
                "ablation, not from preference: pass "
                "960 if B960-A960 is a real gain, 640 if it is flat.")
        spec = RUN_C_960 if args.c_imgsz == 960 else RUN_C_640
        results.append(run_one(spec, data, args.c_model, args, sidecar,
                               validity, man))
        weights = None
    if args.stage in ("B", "both"):
        if weights == args.model:
            raise SystemExit("stage B needs Run A's best.pt -- pass --run-a-weights")
        results.append(run_one(RUN_B, data, weights, args, sidecar, validity, man))

    out = Path(args.project) / "fused_runs.json"
    out.write_text(json.dumps(results, indent=2))
    print(f"\n{'run':12s}{'imgsz':>7s}{'ep':>5s}{'batch':>7s}{'hours':>8s}  best")
    for r in results:
        print(f"{r['name']:12s}{r['imgsz']:7d}{r['epochs']:5d}{r['batch']:7d}"
              f"{r['wall_h']:8.2f}  {r['best']}")
    print(f"\nwrote {out}")
    if len(results) == 2:
        print("\nnext: compare the two runs' best.pt at both resolutions "
              "before choosing the Stage C input size.")


if __name__ == "__main__":
    main()
