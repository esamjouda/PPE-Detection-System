"""Pure geometry for region derivation. No I/O, no config loading, no globals.

These are the functions where silent bugs live, so they are kept free of side
effects.

Box convention throughout: xyxy in pixels, (x1, y1) top-left inclusive.
"""
from __future__ import annotations

from typing import Iterable, Sequence

import numpy as np

Box = Sequence[float]

# A transform is (cx_off, w_sc, y_off, h_sc), matching the measured convention:
#   region_cx = box_cx + cx_off*box_w    region_w = w_sc*box_w
#   region_y1 = box_y1 + y_off*box_h     region_h = h_sc*box_h
IDENTITY = (0.0, 1.0, 0.0, 1.0)


def apply_transform(box: Box, tf: Sequence[float]) -> np.ndarray:
    """Map a native annotation box onto its unified region box."""
    x1, y1, x2, y2 = map(float, box)
    w, h = x2 - x1, y2 - y1
    cx_off, w_sc, y_off, h_sc = map(float, tf)
    cx = x1 + w / 2.0 + cx_off * w
    nw, nh = w_sc * w, h_sc * h
    ny1 = y1 + y_off * h
    return np.array([cx - nw / 2.0, ny1, cx + nw / 2.0, ny1 + nh], dtype=np.float64)


def clip_box(box: Box, width: float, height: float) -> np.ndarray:
    """Clamp to image bounds. Never inverts the box."""
    x1, y1, x2, y2 = map(float, box)
    x1 = min(max(x1, 0.0), width)
    x2 = min(max(x2, 0.0), width)
    y1 = min(max(y1, 0.0), height)
    y2 = min(max(y2, 0.0), height)
    if x2 < x1:
        x1 = x2 = (x1 + x2) / 2.0
    if y2 < y1:
        y1 = y2 = (y1 + y2) / 2.0
    return np.array([x1, y1, x2, y2], dtype=np.float64)


def box_area(box: Box) -> float:
    x1, y1, x2, y2 = map(float, box)
    return max(x2 - x1, 0.0) * max(y2 - y1, 0.0)


def iou(a: Box, b: Box) -> float:
    ax1, ay1, ax2, ay2 = map(float, a)
    bx1, by1, bx2, by2 = map(float, b)
    ix = max(min(ax2, bx2) - max(ax1, bx1), 0.0)
    iy = max(min(ay2, by2) - max(ay1, by1), 0.0)
    inter = ix * iy
    union = box_area(a) + box_area(b) - inter
    return inter / union if union > 0 else 0.0


def containment(inner: Box, outer: Box) -> float:
    """Fraction of `inner`'s area lying inside `outer`. 0 if inner is empty."""
    a = box_area(inner)
    if a <= 0:
        return 0.0
    ix1, iy1 = max(inner[0], outer[0]), max(inner[1], outer[1])
    ix2, iy2 = min(inner[2], outer[2]), min(inner[3], outer[3])
    return (max(ix2 - ix1, 0.0) * max(iy2 - iy1, 0.0)) / a


def pad_box(box: Box, pad: float) -> np.ndarray:
    """Expand by `pad` of width/height on each side (0.20 in the configs)."""
    x1, y1, x2, y2 = map(float, box)
    w, h = x2 - x1, y2 - y1
    return np.array([x1 - w * pad, y1 - h * pad, x2 + w * pad, y2 + h * pad],
                    dtype=np.float64)


def jitter_box(box: Box, amount: float, rng: np.random.Generator) -> np.ndarray:
    """Random +/-`amount` relative jitter on x, y, w and h independently.

    This is what matches training crops to the offset,
    mis-scaled boxes the classifier receives from the detector at inference. It
    is a distribution match, not an augmentation nicety.
    """
    x1, y1, x2, y2 = map(float, box)
    w, h = x2 - x1, y2 - y1
    dx, dy = rng.uniform(-amount, amount, 2) * (w, h)
    dw, dh = rng.uniform(-amount, amount, 2) * (w, h)
    cx, cy = x1 + w / 2.0 + dx, y1 + h / 2.0 + dy
    nw, nh = max(w + dw, 1e-6), max(h + dh, 1e-6)
    return np.array([cx - nw / 2.0, cy - nh / 2.0, cx + nw / 2.0, cy + nh / 2.0],
                    dtype=np.float64)


def merge_same_region(
    boxes: Sequence[Box],
    priorities: Sequence[float],
    iou_threshold: float,
) -> list[int]:
    """Greedy priority NMS over boxes of ONE region class in ONE image.

    Sources like CPPE-5 annotate Mask, Goggles and Face_Shield on a single face,
    each of which derives a head box. Without this they would stack three
    near-identical boxes on the same pixels -- reintroducing the
    duplicate-region defect this merge exists to remove.

    Returns the indices to keep, highest priority first, ties broken by area so
    the result is deterministic.
    """
    order = sorted(range(len(boxes)), key=lambda i: (-priorities[i], -box_area(boxes[i]), i))
    keep: list[int] = []
    for i in order:
        if all(iou(boxes[i], boxes[j]) < iou_threshold for j in keep):
            keep.append(i)
    return keep


def to_yolo(box: Box, width: float, height: float) -> tuple[float, float, float, float]:
    """xyxy pixels -> normalized cx, cy, w, h. Assumes the box is already clipped."""
    x1, y1, x2, y2 = map(float, box)
    return (
        ((x1 + x2) / 2.0) / width,
        ((y1 + y2) / 2.0) / height,
        (x2 - x1) / width,
        (y2 - y1) / height,
    )


def from_yolo(cx: float, cy: float, w: float, h: float,
              width: float, height: float) -> np.ndarray:
    """Normalized cx, cy, w, h -> xyxy pixels. Inverse of to_yolo."""
    bw, bh = w * width, h * height
    x, y = cx * width, cy * height
    return np.array([x - bw / 2.0, y - bh / 2.0, x + bw / 2.0, y + bh / 2.0],
                    dtype=np.float64)


def map_to_native(box: Box, infer_size: tuple[float, float],
                  native_size: tuple[float, float]) -> np.ndarray:
    """Map a box from detector-input coordinates back to native frame pixels.

    The crop must come from the ORIGINAL frame, not the
    resized detector input. Off-by-scale bugs here are silent and destroy crop
    quality, which is why this is a separate tested function.
    """
    iw, ih = infer_size
    nw, nh = native_size
    sx, sy = nw / iw, nh / ih
    x1, y1, x2, y2 = map(float, box)
    return np.array([x1 * sx, y1 * sy, x2 * sx, y2 * sy], dtype=np.float64)


def crop_with_replicate(img: np.ndarray, box: Box) -> np.ndarray:
    """Crop, edge-replicating where the box falls outside the frame.

    Padded crops must survive boxes that clip the frame
    edge; returning a truncated crop instead would silently change the framing
    the classifier sees for exactly the hardest cases.
    """
    import cv2

    h, w = img.shape[:2]
    x1, y1, x2, y2 = (int(round(v)) for v in box)
    if x2 <= x1:
        x2 = x1 + 1
    if y2 <= y1:
        y2 = y1 + 1
    left, top = max(0, -x1), max(0, -y1)
    right, bottom = max(0, x2 - w), max(0, y2 - h)
    sx1, sy1 = max(x1, 0), max(y1, 0)
    sx2, sy2 = min(x2, w), min(y2, h)
    if sx2 <= sx1 or sy2 <= sy1:
        return np.zeros((max(y2 - y1, 1), max(x2 - x1, 1), img.shape[2]), img.dtype)
    core = img[sy1:sy2, sx1:sx2]
    if left or top or right or bottom:
        core = cv2.copyMakeBorder(core, top, bottom, left, right, cv2.BORDER_REPLICATE)
    return core


def random_background_boxes(
    width: int, height: int, occupied: Iterable[Box], n: int,
    rng: np.random.Generator, max_iou: float = 0.05, tries: int = 60,
) -> list[np.ndarray]:
    """Sample boxes that avoid every annotated region -- gate negatives."""
    occ = [np.asarray(o, dtype=np.float64) for o in occupied]
    out: list[np.ndarray] = []
    for _ in range(n):
        for _ in range(tries):
            s = rng.uniform(0.05, 0.35) * min(width, height)
            ar = rng.uniform(0.7, 1.4)
            bw, bh = s * ar, s / ar
            if bw >= width or bh >= height:
                continue
            x1 = rng.uniform(0, width - bw)
            y1 = rng.uniform(0, height - bh)
            cand = np.array([x1, y1, x1 + bw, y1 + bh])
            if all(iou(cand, o) <= max_iou for o in occ):
                out.append(cand)
                break
    return out
