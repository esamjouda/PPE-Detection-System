#!/usr/bin/env python
"""PPE Detection System script."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

ITEMS = ["helmet", "mask", "eye_protection", "gloves", "vest"]


def prf(tp, fp, fn):
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def trivial_floor(y: np.ndarray) -> float:
    """F1 of a constant 'yes' -- the number every reported F1 must beat."""
    prev = float(y.mean()) if len(y) else 0.0
    return 2 * prev / (1 + prev) if prev else 0.0


def curve(p: np.ndarray, y: np.ndarray, grid: np.ndarray) -> list[dict]:
    out = []
    for t in grid:
        pred = p >= t
        tp = int((pred & (y == 1)).sum())
        fp = int((pred & (y == 0)).sum())
        fn = int((~pred & (y == 1)).sum())
        tn = int((~pred & (y == 0)).sum())
        pr, rc, f1 = prf(tp, fp, fn)
        out.append({"t": float(t), "tp": tp, "fp": fp, "fn": fn, "tn": tn,
                    "P": pr, "R": rc, "F1": f1,
                    # the class the application actually cares about
                    "violation_recall": tn / max(tn + fp, 1),
                    "violation_precision": tn / max(tn + fn, 1)})
    return out


def select(rows: list[dict], min_precision: float) -> tuple[dict, str]:
    """Best F1 subject to precision >= floor; fall back with the reason recorded."""
    ok = [r for r in rows if r["P"] >= min_precision and r["tp"] + r["fp"] > 0]
    if ok:
        return max(ok, key=lambda r: r["F1"]), f"max F1 s.t. P >= {min_precision}"
    # No threshold reaches the floor. Do not silently fall back to raw F1 -- that
    # is how vest landed on the grid floor. Take the highest-precision point and
    # say so.
    best = max(rows, key=lambda r: (r["P"], r["F1"]))
    return best, (f"NO threshold reaches P >= {min_precision}; "
                  f"took max precision (P={best['P']:.3f}). Treat this item as "
                  f"not operable at the requested precision.")


def load(path: str, gated: bool = False) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """`gated` multiplies the item probability by the region confidence.

    Hierarchical gating: P_hat = P(item) * P(region). The claim is that an item
    asserted on a box the detector is unsure about should not be asserted as
    strongly. It costs no retraining, so it is MEASURED rather than adopted --
    The item-score export records the region confidence of the matched anchor as `<item>_r`
    exactly so this can be compared instead of argued about.

    Note it can only ever lower a score, so it moves the ranking, not the values:
    it helps only if region confidence and item correctness are correlated
    ACROSS boxes. If the margin column does not move, the correlation is not
    there and the variant should be dropped rather than kept for tidiness.
    """
    z = np.load(path, allow_pickle=False)
    out = {}
    for it in ITEMS:
        if f"{it}_p" in z and f"{it}_y" in z:
            p = np.asarray(z[f"{it}_p"], np.float64).ravel()
            y = np.asarray(z[f"{it}_y"], np.int64).ravel()
            if gated:
                if f"{it}_r" not in z:
                    raise SystemExit(
                        f"--gated needs region confidences: '{it}_r' is absent "
                        f"from {path}. Regenerate the item scores with region confidences.")
                r = np.asarray(z[f"{it}_r"], np.float64).ravel()
                if len(r) != len(p):
                    raise SystemExit(f"{it}_r has {len(r)} rows, {it}_p has {len(p)}")
                p = p * r
            m = (y == 0) | (y == 1)          # KNOWN only; UNKNOWN never scored
            out[it] = (p[m], y[m])
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--scores", required=True, help="VAL scores npz -- tune here")
    ap.add_argument("--apply", help="TEST scores npz -- report here")
    ap.add_argument("--min-precision", type=float, default=0.80)
    ap.add_argument("--grid", type=int, default=199)
    ap.add_argument("--gated", action="store_true",
                    help="score P(item)*P(region) instead of P(item). Free to "
                         "evaluate; adopt only if the margin column moves.")
    ap.add_argument("--out", default="runs/compare/item_thresholds.md")
    a = ap.parse_args()

    grid = np.linspace(0.005, 0.995, a.grid)
    val = load(a.scores, a.gated)
    test = load(a.apply, a.gated) if a.apply else {}

    chosen, report = {}, {}
    for it, (p, y) in val.items():
        rows = curve(p, y, grid)
        best, why = select(rows, a.min_precision)
        chosen[it] = best["t"]
        report[it] = {"val": best, "reason": why,
                      "val_n_pos": int((y == 1).sum()), "val_n_neg": int((y == 0).sum()),
                      "val_floor": trivial_floor(y)}
        if it in test:
            tp_, ty = test[it]
            r = curve(tp_, ty, np.array([best["t"]]))[0]
            report[it]["test"] = r
            report[it]["test_n_pos"] = int((ty == 1).sum())
            report[it]["test_n_neg"] = int((ty == 0).sum())
            report[it]["test_floor"] = trivial_floor(ty)

    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.with_suffix(".json").write_text(json.dumps(
        {"min_precision": a.min_precision, "thresholds": chosen,
         "report": report}, indent=2, default=float))

    L = ["# Item thresholds and honest metrics"
         + (" -- hierarchical gating variant" if a.gated else ""), "",
         f"Selection: **max F1 subject to precision >= {a.min_precision}**.",
         "Tuned on val, applied unchanged to test.", "",
         *(["Scores are `P(item) * P(region)`, not `P(item)`. Compare the "
            "`margin` column against the ungated run: if it does not move, "
            "region confidence and item correctness are uncorrelated across "
            "boxes and the variant buys nothing.", ""] if a.gated else []),
         "`floor` is the F1 of a constant \"yes\" -- `2*prev/(1+prev)`. "
         "**`margin` is the number that means something.**",
         "`viol. recall` is `P(pred=0 | truth=0)` -- the class a compliance "
         "system exists to catch.", "",
         "| item | thr | n+ | n- | prev | F1 | floor | margin | P | R | viol. recall |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for it in ITEMS:
        if it not in report:
            continue
        src = "test" if "test" in report[it] else "val"
        r = report[it][src]
        npos = report[it][f"{src}_n_pos"]
        nneg = report[it][f"{src}_n_neg"]
        floor = report[it][f"{src}_floor"]
        prev = npos / max(npos + nneg, 1)
        mark = " **!**" if r["F1"] - floor < 0.10 else ""
        L.append(f"| {it}{mark} | {chosen[it]:.3f} | {npos:,} | {nneg:,} | "
                 f"{prev:.3f} | {r['F1']:.3f} | {floor:.3f} | "
                 f"{r['F1'] - floor:+.3f} | {r['P']:.3f} | {r['R']:.3f} | "
                 f"{r['violation_recall']:.3f} |")
    L += ["", "**!** marks an item whose F1 is within 0.10 of the trivial floor "
              "-- the metric is not informative there, whatever the number says.",
          ""]
    for it in ITEMS:
        if it in report and "NO threshold" in report[it]["reason"]:
            L.append(f"- `{it}`: {report[it]['reason']}")
    out.write_text("\n".join(L), encoding="utf-8")

    print("\n".join(L))
    print(f"\nwrote {out} and {out.with_suffix('.json')}")


if __name__ == "__main__":
    main()
