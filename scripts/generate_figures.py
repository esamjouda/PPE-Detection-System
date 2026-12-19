#!/usr/bin/env python
"""PPE Detection System script."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ITEMS = ["helmet", "mask", "eye_protection", "gloves", "vest"]
NICE = {"helmet": "Helmet", "mask": "Mask", "eye_protection": "Eye protection",
        "gloves": "Gloves", "vest": "Vest"}


def _display(cm, labels, title, path, normalize=False, figsize=(7.6, 6.6),
             values_format=None):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay

    m = cm.astype(float)
    if normalize:
        col = m.sum(axis=0, keepdims=True)
        m = np.divide(m, np.where(col == 0, 1, col))
        values_format = values_format or ".2f"
    else:
        values_format = values_format or "d"
        m = cm

    fig, ax = plt.subplots(figsize=figsize)
    disp = ConfusionMatrixDisplay(confusion_matrix=m, display_labels=labels)
    disp.plot(ax=ax, cmap="Blues", colorbar=True, values_format=values_format,
              xticks_rotation=0)
    # sklearn labels the axes "True label" / "Predicted label"; it puts true on
    # x. Our matrix is stored predicted-by-true, which is the same orientation.
    ax.set_xlabel("True label", fontsize=12)
    ax.set_ylabel("Predicted label", fontsize=12)
    ax.set_title(title, fontsize=13, pad=12)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)
    print(f"wrote {path}")


def regions(js: Path, out: Path, headline: str, pre: str = '') -> None:
    d = json.loads(js.read_text())
    key = "masked" if headline == "judged" else "unmasked"
    cm = np.array(d[key]["matrix"], np.int64)
    labels = [n.capitalize() for n in d["names"]]
    t = f"Confusion Matrix (conf = {d['conf']:g})"
    _display(cm, labels, t, out / f"{pre}confusion_regions.png")
    _display(cm, labels, t, out / f"{pre}confusion_regions_normalized.png",
             normalize=True)

    rows = []
    col, row = cm.sum(0), cm.sum(1)
    K = len(labels) - 1
    for i in range(K):
        p = cm[i, i] / row[i] if row[i] else 0.0
        r = cm[i, i] / col[i] if col[i] else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        rows.append({"class": labels[i], "support": int(col[i]),
                     "precision": round(p, 4), "recall": round(r, 4),
                     "f1": round(f, 4)})
    (out / f"{pre}metrics_regions.json").write_text(json.dumps(
        {"conditions": {"confidence": d["conf"], "iou": d["iou"],
                        "imgsz": d["imgsz"], "split": d["split"],
                        "tuned": False}, "per_class": rows}, indent=2))
    print(f"{'class':12s}{'support':>9s}{'P':>9s}{'R':>9s}{'F1':>9s}")
    for r in rows:
        print(f"{r['class']:12s}{r['support']:9,}{r['precision']:9.3f}"
              f"{r['recall']:9.3f}{r['f1']:9.3f}")


def items(npz: Path, out: Path, thr: float, normalize: bool = False,
          pre: str = '') -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

    z = np.load(npz, allow_pickle=False)
    present = [it for it in ITEMS if f"{it}_p" in z]
    fig, axes = plt.subplots(1, len(present), figsize=(4.0 * len(present), 4.6))
    if len(present) == 1:
        axes = [axes]
    summary = []
    for ax, it in zip(axes, present):
        p = np.asarray(z[f"{it}_p"], np.float64).ravel()
        y = np.asarray(z[f"{it}_y"], np.int64).ravel()
        m = (y == 0) | (y == 1)
        p, y = p[m], y[m]
        pred = (p >= thr).astype(int)
        # label 1 = present, 0 = absent; order them present-first for reading
        cm = confusion_matrix(y, pred, labels=[1, 0]).T
        shown = cm.astype(float)
        if normalize:
            colsum = shown.sum(axis=0, keepdims=True)
            shown = np.divide(shown, np.where(colsum == 0, 1, colsum))
        disp = ConfusionMatrixDisplay(confusion_matrix=shown if normalize else cm,
                                      display_labels=["Present", "Absent"])
        disp.plot(ax=ax, cmap="Blues", colorbar=False,
                  values_format=".2f" if normalize else "d",
                  xticks_rotation=0)
        ax.set_title(NICE.get(it, it), fontsize=12.5, pad=10)
        ax.set_xlabel("True label", fontsize=10.5)
        ax.set_ylabel("Predicted label" if it == present[0] else "", fontsize=10.5)
        tp, fp, fn, tn = cm[0, 0], cm[0, 1], cm[1, 0], cm[1, 1]
        pr = tp / max(tp + fp, 1)
        rc = tp / max(tp + fn, 1)
        f1 = 2 * pr * rc / (pr + rc) if pr + rc else 0.0
        prev = float((y == 1).mean()) if len(y) else 0.0
        summary.append({"item": it, "support": int(len(y)),
                        "prevalence": round(prev, 4),
                        "precision": round(pr, 4), "recall": round(rc, 4),
                        "f1": round(f1, 4),
                        "baseline_f1": round(2 * prev / (1 + prev) if prev else 0, 4),
                        "specificity": round(tn / max(tn + fp, 1), 4)})
    fig.suptitle(f"Confusion Matrix (conf = {thr:g})", fontsize=14)
    fig.tight_layout(rect=(0, 0, 1, 0.94))
    p1 = out / (f"{pre}confusion_items_normalized.png" if normalize
                else f"{pre}confusion_items.png")
    fig.savefig(p1, dpi=200)
    plt.close(fig)
    print(f"wrote {p1}")

    if normalize:
        return
    (out / f"{pre}metrics_items.json").write_text(json.dumps(
        {"conditions": {"threshold": thr, "split": "test", "tuned": False},
         "per_item": summary}, indent=2))
    print(f"\n{'item':16s}{'support':>9s}{'prev':>7s}{'P':>8s}{'R':>8s}"
          f"{'F1':>8s}{'base':>8s}")
    for r in summary:
        print(f"{r['item']:16s}{r['support']:9,}{r['prevalence']:7.3f}"
              f"{r['precision']:8.3f}{r['recall']:8.3f}{r['f1']:8.3f}"
              f"{r['baseline_f1']:8.3f}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--regions", help="region confusion JSON from the final evaluation (its producer is not included)")
    ap.add_argument("--items", help="per-item score npz")
    ap.add_argument("--threshold", type=float, default=0.50)
    ap.add_argument("--headline", choices=["all", "judged"], default="judged")
    ap.add_argument("--prefix", default="",
                    help="filename prefix, e.g. yolo2026n_1280. Keeps "
                         "one arm's figures from overwriting another's.")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    pre = (a.prefix + "_") if a.prefix and not a.prefix.endswith("_") else a.prefix
    if a.regions:
        regions(Path(a.regions), out, a.headline, pre)
    if a.items:
        items(Path(a.items), out, a.threshold, False, pre)
        items(Path(a.items), out, a.threshold, True, pre)


if __name__ == "__main__":
    main()
