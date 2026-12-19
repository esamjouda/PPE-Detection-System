"""The single implementation of association, visibility gating and accounting.

Before this module existed there were three copies of this logic -- two in
`pipeline.py` and one in `eval_single_stage.py` -- and the project's headline
number was going to be the difference between two of them. A comparison whose
arms run different code is not a comparison, and the failure is silent: both
sides produce plausible numbers.

Both architectures reduce to the same object, a **proposal**:

    {"region": "head", "box": [x1,y1,x2,y2], "accepted": bool,
     "items": {"helmet": 1}}

`accepted` is visibility gating. `items` carries only what the arm asserts;
anything absent is "not asserted" and scores as 0 for that item.

The ONLY legitimate difference between the arms is how proposals are built:

    cascade   detector box -> classifier sigmoid on the crop -> threshold
    baseline  a `helmet` / `no_helmet` class box IS the region and the assertion

Everything after `build_proposals` is shared by construction, because there is
one function.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from ppe.labels import HEADS, REGION_ITEMS, UNKNOWN
from ppe.regions import iou

MATCH_IOU = 0.5
MERGE_IOU = 0.55


def blank_stats() -> dict:
    return {it: {"tp": 0, "fp": 0, "fn": 0, "phantom_fp": 0}
            for v in REGION_ITEMS.values() for it in v}


def blank_recall() -> dict:
    return {r: {"hit": 0, "total": 0} for r in HEADS}


# --------------------------------------------------------- proposal builders
def proposals_from_cascade(regions: dict, cls_out: dict, gate_th: dict) -> list:
    """Cascade arm: detector regions + classifier output."""
    out = []
    for region, boxes in regions.items():
        for box, res in zip(boxes, cls_out.get(region, [])):
            out.append({
                "region": region,
                "box": np.asarray(box, np.float64),
                "accepted": bool(res["gate_score"] >= gate_th[region]),
                "items": {it: int(e["value"]) for it, e in res["items"].items()},
            })
    return out


def proposals_from_flat(pred_by_class: dict, item_pair: dict,
                        merge_iou: float = MERGE_IOU) -> list:
    """Baseline arm: status-pair class boxes.

    A `helmet` box IS a head region asserting helmet=1; `no_helmet` is the same
    region asserting 0. Boxes of the same region that coincide are one region
    making several assertions, so they are merged -- otherwise a head carrying
    helmet, mask and goggles boxes would count as three separate head proposals
    and be charged twice as phantoms.

    `accepted` is True for every proposal: the baseline has no validity gate, and
    its detection confidence already served that role at the threshold. Giving it
    a gate it does not have would be inventing an advantage.
    """
    region_of = {}
    for item, (pos_c, neg_c) in item_pair.items():
        region = next(r for r, v in REGION_ITEMS.items() if item in v)
        region_of[pos_c] = (region, item, 1)
        region_of[neg_c] = (region, item, 0)

    flat = []
    for cname, boxes in pred_by_class.items():
        if cname not in region_of:
            continue
        region, item, value = region_of[cname]
        for b in boxes:
            flat.append({"region": region, "box": np.asarray(b, np.float64),
                         "item": item, "value": value})

    out = []
    by_region = defaultdict(list)
    for f in flat:
        by_region[f["region"]].append(f)
    for region, group in by_region.items():
        used = [False] * len(group)
        for i, f in enumerate(group):
            if used[i]:
                continue
            used[i] = True
            box = f["box"]
            items = {f["item"]: f["value"]}
            for j in range(i + 1, len(group)):
                if used[j]:
                    continue
                if iou(box, group[j]["box"]) >= merge_iou:
                    used[j] = True
                    # a positive assertion wins over a negative one on the same
                    # region, mirroring the cascade's per-item threshold
                    it, v = group[j]["item"], group[j]["value"]
                    items[it] = max(items.get(it, 0), v)
            out.append({"region": region, "box": box, "accepted": True,
                        "items": items})
    return out


# ------------------------------------------------------------------ scoring
def score_scene(gt_regions, proposals, evaluable, stats, region_recall=None,
                match_iou: float = MATCH_IOU) -> None:
    """Accumulate one image into `stats`. Shared by both arms.

    `evaluable` is the federated set of items this image's annotation can
    adjudicate. Items outside it are neither scored nor charged.
    """
    by_region = defaultdict(list)
    for k, p in enumerate(proposals):
        by_region[p["region"]].append(k)
    claimed = set()

    for g in gt_regions:
        region = g["region"]
        if region not in HEADS:
            continue
        if region_recall is not None:
            region_recall[region]["total"] += 1
        gb = np.asarray(g["box"], np.float64)
        best, bk = match_iou, -1
        for k in by_region.get(region, []):
            if k in claimed:
                continue
            v = iou(gb, proposals[k]["box"])
            if v > best:
                best, bk = v, k
        if bk >= 0:
            claimed.add(bk)
            if region_recall is not None:
                region_recall[region]["hit"] += 1
        accepted = bk >= 0 and proposals[bk]["accepted"]

        for it, truth in g["items"].items():
            if truth == UNKNOWN or it not in evaluable:
                continue
            pred = int(proposals[bk]["items"].get(it, 0)) if accepted else 0
            if truth == 1 and pred == 1:
                stats[it]["tp"] += 1
            elif truth == 1:
                stats[it]["fn"] += 1
            elif pred == 1:
                stats[it]["fp"] += 1

    # phantom verdicts: an accepted proposal matching no annotated region that
    # nonetheless asserts an item
    for k, p in enumerate(proposals):
        if k in claimed or not p["accepted"]:
            continue
        for it, v in p["items"].items():
            if int(v) == 1 and it in evaluable:
                stats[it]["fp"] += 1
                stats[it]["phantom_fp"] += 1


def prf(tp, fp, fn):
    p = tp / max(tp + fp, 1)
    r = tp / max(tp + fn, 1)
    return p, r, (2 * p * r / (p + r) if p + r else 0.0)


def summarise(stats, region_recall=None) -> dict:
    out = {"items": {}}
    for it, s in stats.items():
        mp, mr, mf = prf(s["tp"], s["fp"] - s["phantom_fp"], s["fn"])
        cp, cr, cf = prf(s["tp"], s["fp"], s["fn"])
        out["items"][it] = {"matched": {"precision": mp, "recall": mr, "f1": mf},
                            "charged": {"precision": cp, "recall": cr, "f1": cf},
                            **s}
    if region_recall is not None:
        out["region_recall"] = {r: {"recall": v["hit"] / max(v["total"], 1), **v}
                                for r, v in region_recall.items()}
    return out


# ----------------------------------------------------------------- domains
# Decision 2 named these as the industrial sources, and the mask reweighting is
# built on them. `mask` and `gloves` are the two items whose training data is
# dominated by web portraiture, so an aggregate number for them flatters
# deployment: a mask classifier that works on studio headshots is not evidence it
# works on a site. Both arms are split by the SAME function for the same reason
# `evaluable_items` is one function.
def industrial_sources() -> set:
    from ppe.assemble import load_configs
    corpus_cfg, _ = load_configs()
    return set((corpus_cfg.get("sampling") or {}).get("industrial_sources", []))


def domain_of(source: str, industrial: set) -> str:
    return "industrial" if source in industrial else "web"


# -------------------------------------------------------- federated evaluable
def _dense_map() -> dict:
    """{source: {items it is DENSE for}} -- absence of that item is a statement."""
    from ppe.assemble import load_configs
    _, regions_cfg = load_configs()
    return {n: set(sp.get("dense_items") or [])
            for n, sp in (regions_cfg.get("sources") or {}).items()
            if not sp.get("exclude")}


def needs_explicit_statement(source: str, item: str) -> bool:
    """True when this source cannot adjudicate `item` from absence alone.

    This was `BLOCK_DIAGONAL = {"roboflow_ppe_combined"}` -- a
    per-SOURCE set, so every other source was judged by source-level
    `annotates_item()`. That is right for a source dense in the item and wrong
    otherwise: chvg declares `vest` and `eye_protection` in its vocabulary with
    `dense_items: []`, so its images were marked evaluable for items they cannot
    adjudicate. It was harmless only because the `truth == UNKNOWN` guard caught
    them -- the vocabulary was wrong and the scoring survived by accident.

    Per (source, item) is the right granularity. A per-source flag would push
    sh17 -- dense for four items and not for vest -- into requiring an explicit
    statement for helmet too, discarding valid negatives from the densest source
    in the corpus.
    """
    return item not in _dense_map().get(source, set())



def evaluable_items(source: str, gt_regions) -> set:
    """Items this image's annotation can adjudicate (federated rule).

    ONE implementation, called by both arms, depending only on the image's
    source and ground truth -- never on what an arm predicted. If it depended on
    predictions the two arms would be scored on different subsets.
    """
    from ppe.vocabulary import annotates_item
    stated = {it for g in gt_regions for it, v in g["items"].items()
              if v != UNKNOWN}
    out = set()
    for _region, items in REGION_ITEMS.items():
        for it in items:
            if not annotates_item(source, it):
                continue
            if needs_explicit_statement(source, it) and it not in stated:
                continue
            out.add(it)
    return out
