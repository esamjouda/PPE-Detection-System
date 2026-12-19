"""Sliced inference probe for `hand` (the SAHI technique), and its FPS cost.

Why this is not the `sahi` package: it is not installed, and the environment is
fixed. Adding it pulls shapely, pybboxes, fire and terminaltables into a stack
that has been stable across three stages. The technique -- tile with overlap, run
the detector per tile, map boxes back, merge with NMS -- is 60 lines, and
implementing it directly keeps the measurement under our control and the
environment untouched. If the peer review wants the package specifically, say so
and it can be installed deliberately.

Inference-time and model-agnostic, so this needs no retrain. It targets exactly
the failure an earlier probe isolated: SH17 `hands` below 128px native score 0.000-0.276,
because a 100px hand in a 2,400px image is 27px after the resize to 640. A
640-pixel tile of that image leaves the same hand at ~100px.

If sliced inference is adopted it MUST be applied to both arms, or the
single-stage comparison measures inference strategy rather than architecture.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from ppe.assemble import REGION_IDS, REPO
from ppe.regions import iou

REGIONS = [k for k, _ in sorted(REGION_IDS.items(), key=lambda t: t[1])]
SIZE_BINS = [(0, 32), (32, 64), (64, 128), (128, 1e9)]


def tiles(W: int, H: int, size: int, overlap: float):
    step = max(int(size * (1 - overlap)), 1)
    xs = list(range(0, max(W - size, 0) + 1, step)) or [0]
    ys = list(range(0, max(H - size, 0) + 1, step)) or [0]
    if xs[-1] + size < W:
        xs.append(max(W - size, 0))
    if ys[-1] + size < H:
        ys.append(max(H - size, 0))
    return [(x, y, min(x + size, W), min(y + size, H)) for y in ys for x in xs]


def nms(boxes, scores, cls, thr: float = 0.6):
    keep = []
    order = np.argsort(-scores)
    while len(order):
        i = order[0]
        keep.append(i)
        rest = order[1:]
        if not len(rest):
            break
        drop = [j for j in rest
                if cls[j] == cls[i] and iou(boxes[i], boxes[j]) > thr]
        order = np.array([j for j in rest if j not in drop], dtype=int)
    return keep


def sliced_predict(model, img, imgsz: int, tile: int, overlap: float,
                   conf: float, include_full: bool = True, device=0):
    H, W = img.shape[:2]
    crops, offs = [], []
    for x1, y1, x2, y2 in tiles(W, H, tile, overlap):
        crops.append(img[y1:y2, x1:x2])
        offs.append((x1, y1))
    if include_full:
        crops.append(img)
        offs.append((0, 0))

    B, boxes, scores, cls = 16, [], [], []
    for i in range(0, len(crops), B):
        res = model.predict(crops[i:i + B], imgsz=imgsz, conf=conf, iou=0.7,
                            max_det=300, verbose=False, device=device)
        for r, (ox, oy) in zip(res, offs[i:i + B]):
            xy = r.boxes.xyxy.cpu().numpy()
            if not len(xy):
                continue
            xy = xy + np.array([ox, oy, ox, oy], np.float64)
            boxes.append(xy)
            scores.append(r.boxes.conf.cpu().numpy())
            cls.append(r.boxes.cls.cpu().numpy().astype(int))
    if not boxes:
        return np.zeros((0, 4)), np.zeros(0), np.zeros(0, int), len(crops)
    boxes = np.concatenate(boxes)
    scores = np.concatenate(scores)
    cls = np.concatenate(cls)
    k = nms(boxes, scores, cls)
    return boxes[k], scores[k], cls[k], len(crops)


def load_gt(path: Path, W: int, H: int):
    out = defaultdict(list)
    if not path.exists():
        return out
    for line in path.read_text().splitlines():
        v = line.split()
        if len(v) != 5:
            continue
        c = int(v[0])
        cx, cy, w, h = (float(x) for x in v[1:])
        out[REGIONS[c]].append(np.array([(cx - w / 2) * W, (cy - h / 2) * H,
                                         (cx + w / 2) * W, (cy + h / 2) * H]))
    return out


def probe(n_images: int, tile_sizes, overlap: float, conf: float,
          match_iou: float, source: str | None) -> dict:
    from ultralytics import YOLO
    from ppe.train_det import det_cfg, latest_det_dataset

    cfg = det_cfg()
    ds = latest_det_dataset()
    model = YOLO(str(REPO / cfg["project"] / cfg["name"] / "weights" / "best.pt"))
    paths = sorted((ds / "images" / "test").iterdir())
    if source:
        paths = [p for p in paths if p.stem.startswith(source + "__")]
    rng = np.random.default_rng(0)
    if n_images < len(paths):
        paths = [paths[i] for i in sorted(rng.choice(len(paths), n_images,
                                                     replace=False))]
    print(f"PROBE ONLY: {len(paths):,} images"
          f"{f' from {source}' if source else ''}, conf {conf}, "
          f"match IoU {match_iou}\n", flush=True)

    out = {"n_images": len(paths), "source": source, "conf": conf,
           "match_iou": match_iou, "overlap": overlap, "modes": {}}

    modes = [("baseline", None)] + [(f"sliced{t}", t) for t in tile_sizes]
    for label, tile in modes:
        hit = defaultdict(int)
        tot = defaultdict(int)
        hit_sz = defaultdict(int)
        tot_sz = defaultdict(int)
        t_total, n_tiles = 0.0, 0
        for p in paths:
            img = cv2.imread(str(p))
            if img is None:
                continue
            H, W = img.shape[:2]
            gt = load_gt(ds / "labels" / "test" / f"{p.stem}.txt", W, H)
            t0 = time.perf_counter()
            if tile is None:
                r = model.predict(img, imgsz=cfg["imgsz"], conf=conf, iou=0.7,
                                  max_det=300, verbose=False,
                                  device=cfg["device"])[0]
                boxes = r.boxes.xyxy.cpu().numpy()
                cls = r.boxes.cls.cpu().numpy().astype(int)
                nt = 1
            else:
                boxes, _s, cls, nt = sliced_predict(
                    model, img, cfg["imgsz"], tile, overlap, conf,
                    device=cfg["device"])
            t_total += time.perf_counter() - t0
            n_tiles += nt
            for ri, region in enumerate(REGIONS):
                G = gt.get(region, [])
                P = [b for b, c in zip(boxes, cls) if int(c) == ri]
                used = set()
                for j, g in enumerate(G):
                    tot[region] += 1
                    side = float(min(g[2] - g[0], g[3] - g[1]))
                    matched = False
                    for k, b in enumerate(P):
                        if k in used:
                            continue
                        if iou(b, g) >= match_iou:
                            used.add(k)
                            matched = True
                            break
                    for lo, hi in SIZE_BINS:
                        if lo <= side < hi:
                            tot_sz[(region, (lo, hi))] += 1
                            if matched:
                                hit_sz[(region, (lo, hi))] += 1
                            break
                    if matched:
                        hit[region] += 1
        fps = len(paths) / max(t_total, 1e-9)
        e = {"fps": fps, "tiles_per_image": n_tiles / max(len(paths), 1),
             "recall": {r: hit[r] / max(tot[r], 1) for r in REGIONS if tot[r]},
             "n": {r: tot[r] for r in REGIONS if tot[r]},
             "hand_by_size": {f"{lo}-{int(hi) if hi < 1e8 else 'inf'}px":
                              {"recall": (hit_sz[("hand", (lo, hi))]
                                          / tot_sz[("hand", (lo, hi))])
                               if tot_sz[("hand", (lo, hi))] else None,
                               "n": tot_sz[("hand", (lo, hi))]}
                              for lo, hi in SIZE_BINS}}
        out["modes"][label] = e
        print(f"{label:<12} {fps:>6.1f} FPS  {e['tiles_per_image']:>5.1f} "
              f"passes/img   " + "  ".join(
                  f"{r}={e['recall'].get(r, float('nan')):.3f}" for r in REGIONS))

    def cell(entry):
        if entry["recall"] is None:
            return "--"
        return f"{entry['recall']:.3f} (n={entry['n']:,})"

    print(f"\nhand recall by box size")
    hdr = list(out["modes"]["baseline"]["hand_by_size"])
    print(f"{'mode':<12}" + "".join(f"{h:>17}" for h in hdr))
    for label, mode in out["modes"].items():
        e = mode["hand_by_size"]
        print(f"{label:<12}" + "".join(f"{cell(e[h]):>17}" for h in hdr))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, default=100)
    ap.add_argument("--tiles", type=int, nargs="+", default=[512, 640])
    ap.add_argument("--overlap", type=float, default=0.2)
    ap.add_argument("--conf", type=float, default=0.25)
    ap.add_argument("--match-iou", type=float, default=0.45)
    ap.add_argument("--source", default=None)
    args = ap.parse_args()
    out = probe(args.images, args.tiles, args.overlap, args.conf,
                args.match_iou, args.source)
    p = REPO / "data" / "analysis_cache" / "b31_sliced_probe.json"
    p.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(f"\nwrote {p}")
    print("\nThis is a 100-image PROBE, not a result. NOT APPLIED. If adopted it "
          "must be applied to BOTH arms.")


if __name__ == "__main__":
    main()
