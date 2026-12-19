"""Three-state label derivation and validity masking.

UNKNOWN is the dominant state in this corpus -- 54-94% per item even after
merging -- so it is represented explicitly and carried into training as a
per-sample, per-label validity mask. Training UNKNOWN as negative would teach
the model that most faces are unmasked and would not show up as a training
failure.

Pure functions only.
"""
from __future__ import annotations

from typing import Mapping, Sequence

import numpy as np

UNKNOWN = -1

# Output layout per classifier. Index 0 is always the validity gate.
HEADS: dict[str, list[str]] = {
    "head":  ["is_head", "helmet", "mask", "eye_protection"],
    "hand":  ["is_hand", "gloves"],
    "torso": ["is_torso", "vest"],
}
# Which items each region's classifier is responsible for
REGION_ITEMS: dict[str, list[str]] = {k: v[1:] for k, v in HEADS.items()}


def derive_item_labels(
    region: str,
    source_item: Mapping[str, int] | None,
    overlapping_label_items: Sequence[Mapping[str, int]],
    dense_items: Sequence[str],
) -> dict[str, int]:
    """Resolve one region instance's item labels to 1 / 0 / UNKNOWN.

    Precedence, strongest first:
      1. the item carried by the class the region box came from
         (e.g. Roboflow `NO-Hardhat` -> helmet=0) -- this is an explicit
         statement by the annotator about this exact instance;
      2. a `label`-role box overlapping this region asserting the item
         (e.g. SH17 `face-guard` inside a `head` box -> eye_protection=1);
      3. a `label`-role box overlapping this region MASKING the item, written as
         value UNKNOWN. This exists for SH17 `glasses`: under the corrected
         definition (after the glasses relabel) prescription spectacles are neither PPE eyewear
         nor evidence of its absence, so they must suppress the dense rule rather
         than fall through it. Without this the 1,945 spectacle-wearing heads
         would silently become eye_protection=0 negatives, which is a worse error
         than the positives they replaced;
      4. if the source is dense for that item, absence means 0;
      5. otherwise UNKNOWN.

    A positive assertion outranks a mask: a head wearing both spectacles and a
    face-guard is a genuine positive.

    `dense_items` is measured, not assumed (SH17 covers 97.0% of
    detected faces, CHVG only 38.8% and so declares nothing dense).
    """
    out = {item: UNKNOWN for item in REGION_ITEMS[region]}
    for item in out:
        if source_item and item in source_item:
            out[item] = int(source_item[item])
            continue
        hit = any(item in m and int(m[item]) == 1 for m in overlapping_label_items)
        masked = any(item in m and int(m[item]) == UNKNOWN
                     for m in overlapping_label_items)
        if hit:
            out[item] = 1
        elif masked:
            out[item] = UNKNOWN
        elif item in dense_items:
            out[item] = 0
    return out


def build_target(region: str, item_labels: Mapping[str, int],
                 is_region: bool) -> tuple[np.ndarray, np.ndarray]:
    """Return (target, valid_mask) for one crop, in HEADS[region] order.

    The gate dimension is always valid: every crop is either a real region or a
    known negative. Item dimensions are only valid for positives -- asking
    "is this hand gloved?" of a background patch is meaningless, so those
    dimensions are masked off rather than given a value.
    """
    names = HEADS[region]
    target = np.zeros(len(names), dtype=np.float32)
    valid = np.zeros(len(names), dtype=np.float32)

    target[0] = 1.0 if is_region else 0.0
    valid[0] = 1.0

    if is_region:
        for i, item in enumerate(names[1:], start=1):
            v = item_labels.get(item, UNKNOWN)
            if v != UNKNOWN:
                target[i] = float(v)
                valid[i] = 1.0
    return target, valid


def masked_bce(logits, target, valid, pos_weight=None):
    """BCE-with-logits averaged over valid entries only.

    One implementation for all three classifiers:
    every head is a validity gate plus item sigmoids.

    `pos_weight` is a per-dimension tensor scaling the positive term, used to
    correct the gate imbalance measured earlier (`is_torso` 14.57:1 negative-heavy,
    `is_head` 0.47:1 positive-heavy) without rebuilding the crop cache. It must
    not silently change the item dimensions, so callers pass 1.0 for those.
    """
    import torch
    import torch.nn.functional as F

    loss = F.binary_cross_entropy_with_logits(
        logits, target, reduction="none", pos_weight=pos_weight)
    denom = valid.sum().clamp(min=1.0)
    return (loss * valid).sum() / denom


def label_summary(rows: Sequence[tuple[np.ndarray, np.ndarray]],
                  region: str) -> dict[str, dict[str, int]]:
    """Positive / negative / UNKNOWN counts per label, for the build report."""
    names = HEADS[region]
    out = {n: {"pos": 0, "neg": 0, "unknown": 0} for n in names}
    for target, valid in rows:
        for i, n in enumerate(names):
            if valid[i] == 0:
                out[n]["unknown"] += 1
            elif target[i] >= 0.5:
                out[n]["pos"] += 1
            else:
                out[n]["neg"] += 1
    return out
