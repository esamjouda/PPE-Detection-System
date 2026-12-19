"""Repeat Factor Sampling (Gupta et al., LVIS 2019) -- scaffolding and costing.

The standard fix for the imbalance the region detector exposed: 4,173 torso boxes against 77,019
head. RFS oversamples images containing rare classes at the image level, so it
needs no loss change and no architecture change.

    f(c) = fraction of training images containing class c
    r(c) = max(1, sqrt(t / f(c)))          t is the threshold hyper-parameter
    r(i) = max over classes present in image i of r(c)

An epoch then draws each image r(i) times (fractional parts by Bernoulli).

Not applied. This computes the factors, the resulting effective distribution and
the epoch cost, so the decision after the peer review is made on numbers.

If RFS is adopted it MUST be applied to both arms -- the cascade's detector and
the single-stage baseline -- or the comparison measures sampling, not architecture.
"""
from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

import numpy as np

from ppe.assemble import REPO

# LVIS uses t = 0.001. Larger values are included because our rarest DETECTION
# class sits at f = 0.111 -- two orders of magnitude commoner than an LVIS rare
# class -- so the standard thresholds are inert here and the report needs to show
# where the method would start to bite at all.
DEFAULT_T = [0.001, 0.01, 0.05, 0.1, 0.2, 0.3, 0.5]


def image_class_sets(labels_dir: Path, n_classes: int):
    """[n_images, n_classes] boolean presence, plus per-image box counts."""
    files = sorted(labels_dir.iterdir())
    pres = np.zeros((len(files), n_classes), bool)
    boxes = np.zeros((len(files), n_classes), np.int32)
    for i, p in enumerate(files):
        for line in p.read_text().splitlines():
            v = line.split()
            if len(v) == 5:
                c = int(v[0])
                if 0 <= c < n_classes:
                    pres[i, c] = True
                    boxes[i, c] += 1
    return files, pres, boxes


def repeat_factors(pres: np.ndarray, t: float):
    """Per-class and per-image repeat factors."""
    n = len(pres)
    f = pres.sum(0) / max(n, 1)
    with np.errstate(divide="ignore"):
        rc = np.maximum(1.0, np.sqrt(t / np.where(f > 0, f, np.inf)))
    ri = np.ones(n)
    for i in range(n):
        c = np.flatnonzero(pres[i])
        if len(c):
            ri[i] = rc[c].max()
    return f, rc, ri


def report(labels_dir: Path, names, ts=DEFAULT_T) -> dict:
    n_classes = len(names)
    files, pres, boxes = image_class_sets(labels_dir, n_classes)
    n = len(files)
    base = boxes.sum(0)
    print(f"{n:,} training images, {int(base.sum()):,} boxes\n")

    print(f"{'class':<14}{'images':>9}{'f(c)':>9}{'boxes':>11}{'share':>8}")
    f = pres.sum(0) / max(n, 1)
    for i, c in enumerate(names):
        print(f"{c:<14}{int(pres[:, i].sum()):>9,}{f[i]:>9.4f}"
              f"{int(base[i]):>11,}{100 * base[i] / max(base.sum(), 1):>7.1f}%")

    out = {"n_images": n, "classes": list(names),
           "baseline_boxes": {c: int(base[i]) for i, c in enumerate(names)},
           "settings": {}}
    print(f"\n{'t':>8}{'epoch cost':>12}   effective box share per class")
    for t in ts:
        _, rc, ri = repeat_factors(pres, t)
        eff = (boxes * ri[:, None]).sum(0)
        cost = ri.sum() / max(n, 1)
        out["settings"][str(t)] = {
            "epoch_cost": float(cost),
            "class_repeat": {c: float(rc[i]) for i, c in enumerate(names)},
            "effective_boxes": {c: float(eff[i]) for i, c in enumerate(names)},
            "effective_share": {c: float(eff[i] / max(eff.sum(), 1))
                                for i, c in enumerate(names)},
            "max_image_repeat": float(ri.max()),
        }
        share = "  ".join(f"{c[:6]}={100 * eff[i] / max(eff.sum(), 1):.1f}%"
                          for i, c in enumerate(names))
        print(f"{t:>8}{cost:>11.2f}x   {share}")

    print(f"\nper-class repeat factor r(c)")
    print(f"{'class':<14}" + "".join(f"{t:>9}" for t in ts))
    for i, c in enumerate(names):
        row = [out["settings"][str(t)]["class_repeat"][c] for t in ts]
        print(f"{c:<14}" + "".join(f"{v:>9.2f}" for v in row))

    # RFS acts on how many IMAGES contain a class, not on how many boxes each
    # image holds. Where the imbalance is density -- SHWD frames carrying ~100
    # heads against 1-2 torsos elsewhere -- the method cannot reach it.
    print(f"\nboxes per image containing the class (what RFS cannot change)")
    print(f"{'class':<14}{'images':>9}{'boxes':>11}{'boxes/img':>12}")
    for i, c in enumerate(names):
        ni = int(pres[:, i].sum())
        print(f"{c:<14}{ni:>9,}{int(base[i]):>11,}"
              f"{base[i] / max(ni, 1):>12.2f}")
        out.setdefault("density", {})[c] = float(base[i] / max(ni, 1))
    inert = all(out["settings"][str(t)]["epoch_cost"] < 1.005 for t in ts[:3])
    out["inert_at_standard_thresholds"] = bool(inert)
    return out


def main() -> None:
    import argparse
    import yaml

    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", default="det",
                    help="'det' for the cascade detector, 'single' for the baseline")
    args = ap.parse_args()

    root = REPO / "data" / args.dataset
    cands = [p for p in root.iterdir() if (p / "manifest.json").exists()]
    ds = max(cands, key=lambda p: (p / "manifest.json").stat().st_mtime)
    names = yaml.safe_load((ds / "data.yaml").read_text())["names"]
    print(f"dataset {args.dataset}/{ds.name}, {len(names)} classes\n")
    out = report(ds / "labels" / "train", names)
    out["dataset"] = f"{args.dataset}/{ds.name}"
    p = REPO / "data" / "analysis_cache" / f"b30_rfs_{args.dataset}.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {p}")
    print("\nNOT APPLIED. If adopted, RFS must be applied to BOTH arms or the "
          "single-stage comparison measures sampling rather than architecture.")


if __name__ == "__main__":
    main()
