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
import torch

from ppe import verdict
from ppe.assemble import REPO
from ppe.build_fused import ITEMS, REGIONS
from ppe.labels import REGION_ITEMS
from ppe.pipeline import ground_truth
from ppe.train_fused import fused_cfg

# Six points, not three. The baseline comparison established this the hard way: with
# only {0.05, 0.15, 0.30} the best value sat at the boundary with matched F1
# still rising, so "optimal" was assumed rather than located. Re-swept over five
# it turned out 0.05 really was an interior optimum -- but that was luck, not
# method. This arm gets the finer grid from the start, and the same grid as the
# baseline so the per-arm-best table compares like with like.
CONFS = [0.01, 0.025, 0.05, 0.10, 0.15, 0.30]
GRID_LO, GRID_HI = 0.02, 0.98
MIN_TUNE_SAMPLES = 50   # of the MINORITY class, below which F1 is noise


def weights_path() -> Path:
    c = fused_cfg()
    return REPO / c["project"] / c["name"] / "weights" / "best.pt"


def load_model():
    from ultralytics import YOLO
    c = fused_cfg()
    w = weights_path()
    if not w.exists():
        raise SystemExit(f"no fused weights at {w}")
    m = YOLO(str(w)).model.to(c["device"]).eval().float()
    return m, c


def _letterbox_tensor(img, imgsz: int, device):
    """-> (tensor, top, left, ratio). One definition, used by both paths."""
    h0, w0 = img.shape[:2]
    r = min(imgsz / h0, imgsz / w0)
    nh, nw = int(round(h0 * r)), int(round(w0 * r))
    canvas = np.full((imgsz, imgsz, 3), 114, np.uint8)
    top, left = (imgsz - nh) // 2, (imgsz - nw) // 2
    canvas[top:top + nh, left:left + nw] = cv2.resize(
        img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    t = torch.from_numpy(canvas[:, :, ::-1].transpose(2, 0, 1).copy())
    return t.unsqueeze(0).to(device).float() / 255.0, top, left, r


@torch.no_grad()
def raw_forward(model, img, imgsz: int, device):
    """-> boxes (N,4) xyxy in ORIGINAL image pixels, region id, region score, items (N,5)."""
    h0, w0 = img.shape[:2]
    x, top, left, r = _letterbox_tensor(img, imgsz, device)
    out = model(x)
    branch = out[1]["one2one"] if isinstance(out, tuple) else out["one2one"]
    # `boxes` is (4, A) LTRB DISTANCES IN STRIDE UNITS -- the DFL projection is
    # already applied by the head, but dist2bbox is not. Treating them as xyxy
    # produces coordinates in the range 0-13 that clamp to degenerate boxes,
    # which is what the self-check caught.
    from ultralytics.utils.tal import dist2bbox, make_anchors
    anchor_points, stride_tensor = make_anchors(
        branch["feats"], model.model[-1].stride, 0.5)
    d = branch["boxes"][0].T.unsqueeze(0)          # (1, A, 4)
    xyxy = dist2bbox(d, anchor_points.unsqueeze(0), xywh=False)[0] * stride_tensor
    scores = branch["scores"][0].sigmoid()        # (9, A)
    reg = scores[:len(REGIONS)]
    item = scores[len(REGIONS):]
    conf, rid = reg.max(0)                        # (A,)
    b = xyxy                                       # (A, 4) letterboxed pixels
    # undo letterbox
    b = b.clone()
    b[:, [0, 2]] -= left
    b[:, [1, 3]] -= top
    b /= r
    b[:, [0, 2]] = b[:, [0, 2]].clamp(0, w0)
    b[:, [1, 3]] = b[:, [1, 3]].clamp(0, h0)
    return (b.cpu().numpy(), rid.cpu().numpy(), conf.cpu().numpy(),
            item.T.cpu().numpy())


def detections(model, img, imgsz, device, conf_th: float, max_det: int = 300):
    b, rid, conf, items = raw_forward(model, img, imgsz, device)
    keep = np.flatnonzero(conf >= conf_th)
    if keep.size > max_det:
        keep = keep[np.argsort(-conf[keep])[:max_det]]
    return b[keep], rid[keep], conf[keep], items[keep]


def proposals_from_fused(boxes, rid, items, thresholds) -> list:
    """Region boxes carrying thresholded item assertions."""
    out = []
    for i in range(len(boxes)):
        region = REGIONS[int(rid[i])]
        applicable = REGION_ITEMS.get(region, [])
        asserted = {}
        for it in applicable:
            j = ITEMS.index(it)
            asserted[it] = int(items[i][j] >= thresholds[it])
        out.append({"region": region, "box": np.asarray(boxes[i], np.float64),
                    "accepted": True, "items": asserted})
    return out


def _scan(model, cfg, split, n_images, conf_th, seed=0):
    """Predicted item scores paired with ground truth, for threshold tuning."""
    gt = ground_truth(split)
    paths = sorted(gt)
    rng = np.random.default_rng(seed)
    if n_images and n_images < len(paths):
        paths = [paths[i] for i in rng.choice(len(paths), n_images, replace=False)]
    pairs = {it: ([], []) for it in ITEMS}
    for k, p in enumerate(paths):
        img = cv2.imread(str(p))
        if img is None:
            continue
        b, rid, conf, items = detections(model, img, cfg["imgsz"],
                                         cfg["device"], conf_th)
        g = gt[p]
        for reg in g["regions"]:
            region = reg["region"]
            if region not in REGION_ITEMS:
                continue
            gb = np.asarray(reg["box"], np.float64)
            best, bi = 0.5, -1
            for i in range(len(b)):
                if REGIONS[int(rid[i])] != region:
                    continue
                v = verdict.iou(gb, np.asarray(b[i], np.float64))
                if v > best:
                    best, bi = v, i
            if bi < 0:
                continue
            for it, truth in reg["items"].items():
                if truth == verdict.UNKNOWN or it not in REGION_ITEMS[region]:
                    continue
                pairs[it][0].append(float(items[bi][ITEMS.index(it)]))
                pairs[it][1].append(int(truth))
        if (k + 1) % 400 == 0:
            print(f"  tuning scan {k + 1:,}/{len(paths):,}", flush=True)
    return pairs


def tune_thresholds(model, cfg, n_images, conf_th) -> dict:
    pairs = _scan(model, cfg, "val", n_images, conf_th)
    out, degenerate = {}, {}
    print(f"\n{'item':<18}{'thr':>8}{'F1':>8}{'n+':>8}{'n-':>8}")
    for it in ITEMS:
        s = np.asarray(pairs[it][0], np.float64)
        y = np.asarray(pairs[it][1], np.int64)
        if s.size == 0 or y.sum() == 0:
            out[it] = 0.5
            print(f"{it:<18}{0.5:>8.3f}{'-':>8}{int(y.sum()):>8}{int((y == 0).sum()):>8}")
            continue
        best_t, best_f = 0.5, -1.0
        for t in np.unique(np.round(np.linspace(GRID_LO, GRID_HI, 49), 3)):
            pred = (s >= t).astype(int)
            _, _, f = verdict.prf(int(((pred == 1) & (y == 1)).sum()),
                                  int(((pred == 1) & (y == 0)).sum()),
                                  int(((pred == 0) & (y == 1)).sum()))
            if f > best_f:
                best_t, best_f = float(t), f
        out[it] = best_t
        n_pos, n_neg = int(y.sum()), int((y == 0).sum())
        # A threshold on the edge of the grid is not located, it is clipped --
        # the same failure as a confidence sweep whose optimum sits at the
        # boundary. And a handful of negatives makes F1 maximal at "always
        # positive", which pins the threshold to the floor and looks tuned.
        flag = ""
        if best_t <= GRID_LO + 1e-9 or best_t >= GRID_HI - 1e-9:
            flag += "  <-- AT GRID EDGE, not located"
        if min(n_pos, n_neg) < MIN_TUNE_SAMPLES:
            flag += f"  <-- only {min(n_pos, n_neg)} of the minority class"
        print(f"{it:<18}{best_t:>8.3f}{best_f:>8.3f}{n_pos:>8}{n_neg:>8}{flag}")
        degenerate[it] = bool(flag)
    if any(degenerate.values()):
        bad = [k for k, v in degenerate.items() if v]
        print("")
        print(f"  !! thresholds not trustworthy for {bad} -- tune on more "
              f"images (--tune-images 0 uses the whole val fold)")
    return out


def evaluate(n_images, confs, thresholds, seed=0, federated=True) -> dict:
    model, cfg = load_model()
    gt = ground_truth("test")
    paths = sorted(gt)
    rng = np.random.default_rng(seed)
    if n_images and n_images < len(paths):
        paths = [paths[i] for i in rng.choice(len(paths), n_images, replace=False)]
    ind = verdict.industrial_sources()
    runs = {}
    for conf in confs:
        stats = defaultdict(lambda: defaultdict(int))
        recall = {r: {"hit": 0, "total": 0} for r in REGION_ITEMS}
        dom = {d: defaultdict(lambda: defaultdict(int))
               for d in ("industrial", "web")}
        t_all, n_done = 0.0, 0
        for k, p in enumerate(paths):
            img = cv2.imread(str(p))
            if img is None:
                continue
            t0 = time.perf_counter()
            b, rid, conf_s, items = detections(model, img, cfg["imgsz"],
                                               cfg["device"], conf)
            props = proposals_from_fused(b, rid, items, thresholds)
            t_all += time.perf_counter() - t0
            n_done += 1
            g = gt[p]
            # same signature the other two arms use: source + gt regions,
            # never anything an arm predicted, or the arms would be
            # scored on different subsets
            ev = (verdict.evaluable_items(g["source"], g["regions"])
                  if federated else set(ITEMS))
            verdict.score_scene(g["regions"], props, ev, stats, recall)
            verdict.score_scene(g["regions"], props, ev,
                                dom[verdict.domain_of(g["source"], ind)])
            if (k + 1) % 500 == 0:
                print(f"  conf {conf}: {k + 1:,}/{len(paths):,}", flush=True)
        out = verdict.summarise(stats, recall)
        out["by_domain"] = {d: verdict.summarise(s)["items"]
                            for d, s in dom.items()}
        out.update(conf=conf, seed=seed, n_images=n_done,
                   scoring="federated" if federated else "standard",
                   item_thresholds=thresholds,
                   fps={"end_to_end": n_done / max(t_all, 1e-9)})
        runs[f"conf{conf}"] = out
        print(f"\n--- fused conf {conf}")
        print(f"{'item':<18}{'P mat':>8}{'R mat':>8}{'F1 mat':>9}{'F1 chg':>9}"
              f"{'tp':>7}{'phantom':>9}{'fn':>7}")
        for it, e in out["items"].items():
            print(f"{it:<18}{e['matched']['precision']:>8.3f}"
                  f"{e['matched']['recall']:>8.3f}{e['matched']['f1']:>9.3f}"
                  f"{e['charged']['f1']:>9.3f}{e['tp']:>7,}"
                  f"{e['phantom_fp']:>9,}{e['fn']:>7,}")
        print("  region recall: " + "  ".join(
            f"{r}={v['recall']:.3f}" for r, v in out["region_recall"].items()))
        print(f"  throughput: {out['fps']['end_to_end']:.1f} FPS")
    d = REPO / "runs" / "fused"
    d.mkdir(parents=True, exist_ok=True)
    tag = "federated" if federated else "standard"
    (d / f"item_results_{tag}.json").write_text(json.dumps(runs, indent=2),
                                                encoding="utf-8")
    return runs


def decode_selfcheck(n: int = 5, tol: float = 2.0) -> bool:
    """Compare this decode NUMERICALLY against the model's own postprocess.

    A plausibility check ("are the boxes inside the image?") catches a broken
    decode but cannot say what is broken. Matching coordinates against
    `out[0]` -- which ultralytics produced from the same anchors -- pins it: if
    a box this function emits is not within a couple of pixels of the box the
    model reports for the same detection, the decode is wrong.

    Only region-class rows are comparable. `Detect.postprocess` argmaxes across
    all nine channels, so its item-class rows are detections this arm would
    never emit.
    """
    model, cfg = load_model()
    gt = ground_truth("test")
    paths = sorted(gt)[:n]
    ok, checked = True, 0
    for p in paths:
        img = cv2.imread(str(p))
        if img is None:
            continue
        h0, w0 = img.shape[:2]
        b, rid, conf, _ = raw_forward(model, img, cfg["imgsz"], cfg["device"])
        # the model's own answer, mapped back to original pixels the same way
        xt, top, left, r = _letterbox_tensor(img, cfg["imgsz"], cfg["device"])
        with torch.no_grad():
            ref = model(xt)[0][0]
        for row in ref:
            cls = int(row[5])
            if cls >= len(REGIONS) or float(row[4]) < 0.25:
                continue
            rb = row[:4].clone()
            rb[[0, 2]] -= left
            rb[[1, 3]] -= top
            rb /= r
            rb = rb.cpu().numpy()
            # this decode clamps to the image; the reference does not, so clamp
            # it too or a box that legitimately runs off the edge reads as a
            # mismatch
            rb[[0, 2]] = rb[[0, 2]].clip(0, w0)
            rb[[1, 3]] = rb[[1, 3]].clip(0, h0)
            same = b[(rid == cls)]
            if same.size == 0:
                continue
            dist = np.abs(same - rb).sum(1).min()
            checked += 1
            if dist > tol * 4:
                ok = False
                print(f"  FAIL {Path(p).name}: {REGIONS[cls]} box off by "
                      f"{dist:.1f}px total  mine≈{same[np.abs(same - rb).sum(1).argmin()].round(1)}"
                      f"  ref={rb.round(1)}")
    print(f"decode self-check: {'PASS' if ok else 'FAIL'}  "
          f"({checked} region detections compared against the model's own "
          f"postprocess)")
    return ok and checked > 0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, default=0)
    ap.add_argument("--tune-images", type=int, default=1200)
    ap.add_argument("--conf", type=float, nargs="+", default=CONFS)
    ap.add_argument("--tune-conf", type=float, default=0.15)
    ap.add_argument("--selfcheck-only", action="store_true")
    a = ap.parse_args()

    if not decode_selfcheck():
        raise SystemExit("decode self-check failed")
    if a.selfcheck_only:
        return
    model, cfg = load_model()
    print("\ntuning item thresholds on val")
    th = tune_thresholds(model, cfg, a.tune_images, a.tune_conf)
    (REPO / "runs" / "fused").mkdir(parents=True, exist_ok=True)
    (REPO / "runs" / "fused" / "item_thresholds.json").write_text(
        json.dumps(th, indent=2), encoding="utf-8")
    evaluate(a.images, a.conf, th)


if __name__ == "__main__":
    main()
