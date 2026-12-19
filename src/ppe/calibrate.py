"""Gate thresholds for a range of recall floors.

The gate floor was first fixed at recall >= 0.98 on the argument that rejecting a real
region loses a worker entirely while accepting a phantom is absorbable. Against
the synthetic negatives available then, that cost almost nothing -- false-accept
rates were 1-7%.

Hard-negative mining changed the picture. Against real detector false positives the same
gates accept 73-96% at that floor: is_head 0.727, is_hand 0.883, is_torso 0.964.
At recall 0.98 the gates are barely filtering. The floor is now a real trade, so
step 3 sweeps it instead of inheriting it.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ppe.assemble import REPO
from ppe.labels import HEADS
from ppe.metrics import prf

FLOORS = [0.99, 0.98, 0.95, 0.90, 0.85, 0.80, 0.70]


def gate_thresholds(region: str, floors=FLOORS, workers: int = 6) -> dict:
    """Threshold per recall floor, measured on val, with the cost of each."""
    from torch.utils.data import DataLoader
    import timm
    from ppe.train_cls import (
        CropDataset, cls_cfg, latest_crops, load_rows, open_packed, predict,
    )

    cfg = cls_cfg()
    root = latest_crops()
    names = HEADS[region]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    blob = torch.load(REPO / "runs" / "cls" / region / "best.pt",
                      map_location="cpu", weights_only=False)
    model = timm.create_model(blob["backbone"], pretrained=False,
                              num_classes=len(names))
    model.load_state_dict(blob["state_dict"])
    model = model.to(device).eval()

    rows = load_rows(root, region)
    packed, _ = open_packed(root, region)
    ppath = root / f"packed_{region}.npy" if packed is not None else None
    if packed is not None:
        del packed

    ds = CropDataset(root, rows["val"], region, False, cfg, ppath)
    dl = DataLoader(ds, batch_size=256, shuffle=False, num_workers=workers)
    S, T, V = predict(model, dl, device, names)
    m = V[:, 0] > 0
    y, s = T[m, 0].astype(int), S[m, 0]
    sub = [r for r, k in zip(rows["val"], m) if k]
    hard = np.array([r.get("neg_kind") == "hard" for r in sub])
    syn = np.array([r.get("neg_kind") in ("cross_region", "background")
                    for r in sub])

    out = {"region": region, "floors": {}}
    ths = np.unique(np.quantile(s, np.linspace(0.0, 1.0, 4096)))
    for f in floors:
        best = float(ths[0])
        for t in ths:
            if prf(y, (s >= t).astype(int))[1] >= f:
                best = float(t)
        pred = (s >= best).astype(int)
        p, r, f1 = prf(y, pred)
        neg = y == 0
        out["floors"][str(f)] = {
            "threshold": best, "precision": p, "recall": r, "f1": f1,
            "far_all": float(np.mean(pred[neg])) if neg.any() else float("nan"),
            "far_hard": float(np.mean(pred[hard & neg])) if (hard & neg).any() else None,
            "far_synthetic": float(np.mean(pred[syn & neg])) if (syn & neg).any() else None,
        }
    return out


def main() -> None:
    all_out = {}
    for region in HEADS:
        o = gate_thresholds(region)
        all_out[region] = o
        print(f"\n=== {region} gate (val)")
        print(f"  {'floor':>7}{'threshold':>12}{'precision':>11}{'recall':>9}"
              f"{'FAR synth':>11}{'FAR hard':>10}")
        for f, e in o["floors"].items():
            fh = e["far_hard"]
            fs = e["far_synthetic"]
            print(f"  {f:>7}{e['threshold']:>12.4f}{e['precision']:>11.3f}"
                  f"{e['recall']:>9.3f}"
                  f"{(fs if fs is not None else float('nan')):>11.3f}"
                  f"{(fh if fh is not None else float('nan')):>10.3f}")
    p = REPO / "runs" / "cls" / "gate_thresholds.json"
    p.write_text(json.dumps(all_out, indent=2), encoding="utf-8")
    print(f"\nwrote {p}")


if __name__ == "__main__":
    main()
