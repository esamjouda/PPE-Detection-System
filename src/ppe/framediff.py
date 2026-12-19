"""Frame-to-frame difference inside a near-duplicate group.

Lifted out of an analysis script because the builders depend on it now: a manual
audit made frame selection conditional on *how* two frames differ, so this is pipeline
code, not analysis.

Frame similarity is detection-set agreement:

    sim(A,B) = sum(IoU over matched pairs) / max(|A|, |B|)

matched within region class by nearest centroid, boxes normalised to [0,1] so a
resized duplicate scores 1.0. Dividing by max(|A|,|B|) rather than the match count
charges for boxes that have no counterpart.

That single number conflates two phenomena which a manual audit showed must be
treated in opposite ways, so `frame_pair` also returns them separately:

  matched_iou -- geometry agreement among boxes that DID match. Low means the
                 subject moved: new pose, new position, new occlusion. Worth
                 keeping.
  count_ratio -- min(|A|,|B|) / max(|A|,|B|). Low means one frame annotates more
                 boxes than the other. The audit rendered 100 such pairs and found the
                 object plainly visible but unlabelled in 96 of them, so a low
                 count ratio is a missing annotation, not a subject entering
                 frame. Those frames must NOT be added.

IoU is also unreadable without box scale: it falls to zero once two boxes are
displaced by roughly their own width, so a 16 px head scores 0 after moving 16 px
while a 300 px person box shifted the same distance still scores ~0.9.
Displacement is therefore reported as a fraction of the image diagonal.
"""
from __future__ import annotations

import time

import numpy as np

from ppe.assemble import (
    REGION_IDS, active_sources, boxes_by_image, derive_image_regions,
)

REGIONS = [k for k, _ in sorted(REGION_IDS.items(), key=lambda t: t[1])]
PAIR_SAMPLE = 60          # frames sampled per group for the pairwise statistics
MOVED_IOU = 0.5           # matched-box IoU below this = geometry moved
MOVED_DISP = 0.05         # or displaced more than this fraction of the diagonal
COUNT_STABLE = 0.9        # count ratio at or above this = box count unchanged


def _iou_rows(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    x1 = np.maximum(a[:, 0], b[:, 0])
    y1 = np.maximum(a[:, 1], b[:, 1])
    x2 = np.minimum(a[:, 2], b[:, 2])
    y2 = np.minimum(a[:, 3], b[:, 3])
    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    aa = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    ba = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    return inter / np.maximum(aa + ba - inter, 1e-12)


def match_same_region(a: np.ndarray, b: np.ndarray):
    """Greedy nearest-centroid matching within one region class."""
    ca = np.column_stack(((a[:, 0] + a[:, 2]) / 2, (a[:, 1] + a[:, 3]) / 2))
    cb = np.column_stack(((b[:, 0] + b[:, 2]) / 2, (b[:, 1] + b[:, 3]) / 2))
    d = np.linalg.norm(ca[:, None, :] - cb[None, :, :], axis=2)
    ai, bi, used_a, used_b = [], [], set(), set()
    for flat in np.argsort(d, axis=None):
        i, j = divmod(int(flat), len(b))
        if i in used_a or j in used_b:
            continue
        used_a.add(i)
        used_b.add(j)
        ai.append(i)
        bi.append(j)
        if len(used_a) == len(a) or len(used_b) == len(b):
            break
    return ai, bi, d


def frame_pair(A: np.ndarray, B: np.ndarray):
    """(sim, displacements, box_scales, matched_iou, count_ratio)."""
    na, nb = len(A), len(B)
    if na == 0 and nb == 0:
        return 1.0, [], [], 1.0, 1.0
    if na == 0 or nb == 0:
        return 0.0, [], [], 0.0, 0.0
    total = 0.0
    disp, scale, mious = [], [], []
    for r in range(len(REGIONS)):
        a = A[A[:, 0] == r][:, 1:]
        b = B[B[:, 0] == r][:, 1:]
        if not len(a) or not len(b):
            continue
        ai, bi, d = match_same_region(a, b)
        if not ai:
            continue
        v = _iou_rows(a[ai], b[bi])
        total += float(v.sum())
        mious.extend(v.tolist())
        disp.extend((d[ai, bi] / np.sqrt(2.0)).tolist())
        wa = (np.maximum(a[ai, 2] - a[ai, 0], 0)
              * np.maximum(a[ai, 3] - a[ai, 1], 0))
        scale.extend(np.sqrt(wa).tolist())
    return (total / max(na, nb), disp, scale,
            float(np.mean(mious)) if mious else 0.0,
            min(na, nb) / max(na, nb))


def frame_sim(A: np.ndarray, B: np.ndarray) -> float:
    return frame_pair(A, B)[0]


def build_frame_boxes(corpus, regions_cfg, corpus_cfg, wanted: np.ndarray,
                      verbose=True):
    """gi -> (k,5) [region_id, x1,y1,x2,y2] normalised to the image."""
    merge_iou = regions_cfg["merge_iou"]
    priority = regions_cfg["priority"]
    min_px = corpus_cfg["build"]["min_box_px"]
    out = {}
    t0 = time.perf_counter()
    for name in active_sources(regions_cfg):
        spec = regions_cfg["sources"][name]
        if spec.get("crop_only"):
            continue
        d = corpus.data[name]
        off = corpus.offset[name]
        by_img = boxes_by_image(d)
        for li, im in enumerate(d["images"]):
            gi = off + li
            if not wanted[gi] or im["width"] <= 0 or im["height"] <= 0:
                continue
            dets, _ = derive_image_regions(
                name, spec, d["names"], by_img.get(li, []),
                im["width"], im["height"], merge_iou, priority, min_px)
            if not dets:
                out[gi] = np.zeros((0, 5), np.float64)
                continue
            rows = np.empty((len(dets), 5), np.float64)
            for k, det in enumerate(dets):
                b = np.asarray(det["box"], np.float64)
                rows[k] = (REGION_IDS[det["region"]],
                           b[0] / im["width"], b[1] / im["height"],
                           b[2] / im["width"], b[3] / im["height"])
            out[gi] = rows
        if verbose:
            print(f"  {name:<24} {time.perf_counter() - t0:6.1f}s", flush=True)
    return out


def group_stats(members, boxes, rng) -> dict:
    m = members
    if len(m) > PAIR_SAMPLE:
        m = np.sort(rng.choice(m, PAIR_SAMPLE, replace=False))
    B = [boxes.get(int(g), np.zeros((0, 5))) for g in m]
    sims, disp, scale, mi, cr = [], [], [], [], []
    for i in range(len(B)):
        for j in range(i + 1, len(B)):
            s, d, sc, m_iou, c_rat = frame_pair(B[i], B[j])
            sims.append(s)
            disp.extend(d)
            scale.extend(sc)
            mi.append(m_iou)
            cr.append(c_rat)
    counts = np.array([len(b) for b in B], np.float64)
    return {
        "median_iou": float(np.median(sims)) if sims else 1.0,
        "p10_iou": float(np.percentile(sims, 10)) if sims else 1.0,
        "matched_iou": float(np.median(mi)) if mi else 1.0,
        "count_ratio": float(np.median(cr)) if cr else 1.0,
        "median_disp": float(np.median(disp)) if disp else 0.0,
        "median_scale": float(np.median(scale)) if scale else 0.0,
        "count_var": float(counts.var()),
        "sampled": int(len(m)),
        "boxless": bool(all(len(b) == 0 for b in B)),
    }


def classify(s: dict) -> str:
    """geometry_moved | count_changed | both | redundant

    Audit verdict: `count_changed` and `both` are NOT expandable. 96% of count
    differences between two near-duplicate frames are a visible object the sparser
    frame failed to annotate, so adding that frame trains a real worker as
    background.
    """
    moved = s["matched_iou"] < MOVED_IOU or s["median_disp"] > MOVED_DISP
    changed = s["count_ratio"] < COUNT_STABLE
    if moved and changed:
        return "both"
    if moved:
        return "geometry_moved"
    if changed:
        return "count_changed"
    return "redundant"


def diversity_order(members, boxes, seed_gi, k):
    """Farthest-point order: repeatedly take the frame least like those chosen."""
    B = {int(g): boxes.get(int(g), np.zeros((0, 5))) for g in members}
    order = [int(seed_gi)]
    rest = [int(g) for g in members if int(g) != int(seed_gi)]
    if not rest:
        return order
    best_sim = np.array([frame_sim(B[g], B[order[0]]) for g in rest])
    while len(order) < k and rest:
        p = int(np.argmin(best_sim))
        g = rest.pop(p)
        best_sim = np.delete(best_sim, p)
        order.append(g)
        if not rest:
            break
        best_sim = np.maximum(
            best_sim, np.array([frame_sim(B[h], B[g]) for h in rest]))
    return order
