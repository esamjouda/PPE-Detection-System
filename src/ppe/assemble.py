"""Corpus assembly: representative selection, capping, region derivation.

Implements the corpus assembly policy. Everything here is driven by
configs/corpus.yaml and configs/regions.yaml -- no thresholds are inlined.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from ppe import sources as src_mod
from ppe.labels import REGION_ITEMS, UNKNOWN, derive_item_labels
from ppe.regions import (
    IDENTITY, apply_transform, clip_box, containment, merge_same_region,
)

REPO = Path(__file__).resolve().parents[2]
REGION_IDS = {"person": 0, "head": 1, "hand": 2, "torso": 3}
ITEMS = ["helmet", "vest", "gloves", "mask", "eye_protection"]


# ------------------------------------------------------------------ config
def load_configs():
    corpus = yaml.safe_load((REPO / "configs" / "corpus.yaml").read_text(encoding="utf-8"))
    regions = yaml.safe_load((REPO / "configs" / "regions.yaml").read_text(encoding="utf-8"))
    return corpus, regions


def config_hash(*objs) -> str:
    blob = json.dumps(objs, sort_keys=True, default=str).encode()
    return hashlib.sha1(blob).hexdigest()[:12]


def grouping_identity(corpus_cfg) -> str:
    """Content hash of the split and scene assignment.

    `corpus_cfg["split"]` names a FILE. Rewriting that file in place -- which is
    exactly what happens when the split is rebuilt -- leaves the name unchanged,
    so a dataset tag derived from the config alone stays the same and the builder
    happily reuses a dataset partitioned by the previous split. That is a silent
    correctness failure: the model would train on one fold assignment and be
    evaluated against another.

    Found the hard way. b18_outcomes.npz turned out to predate the
    `eye_protection` redefinition by eight hours, so the split had been balancing
    a quantity 23.7% larger than the labels the builders emit; rebuilding it
    produced an identical tag and would have reused the stale datasets.
    """
    parts = []
    for name in (Path(corpus_cfg["split"]["source"]).name, "scenes.npz"):
        p = src_mod.CACHE / name
        h = hashlib.sha256()
        if p.exists():
            with p.open("rb") as f:
                for chunk in iter(lambda: f.read(1 << 20), b""):
                    h.update(chunk)
        parts.append(f"{name}:{h.hexdigest()[:16]}")
    return hashlib.sha1("|".join(parts).encode()).hexdigest()[:12]


def active_sources(regions_cfg) -> list[str]:
    out = []
    for name in src_mod.SOURCES:
        spec = regions_cfg["sources"].get(name)
        if spec is None or spec.get("exclude"):
            continue
        out.append(name)
    return out


# --------------------------------------------------- corpus index + clusters
class Corpus:
    """Global view over every source, aligned with the dedup cluster and split arrays."""

    def __init__(self, split_file: str | None = None):
        z = np.load(src_mod.CACHE / "b5_clusters.npz", allow_pickle=True)
        self.cluster = z["cluster"]
        self.src = z["src"]
        if split_file is None:
            corpus_cfg, _ = load_configs()
            split_file = Path(corpus_cfg["split"]["source"]).name
        s = np.load(src_mod.CACHE / split_file, allow_pickle=True)
        self.fold = s["img_fold"]
        assert (s["src"] == self.src).all(), "cluster/split source ordering mismatch"

        self.data, self.offset = {}, {}
        off = 0
        for name in src_mod.SOURCES:
            d = src_mod.load_cached(name)
            self.data[name] = d
            self.offset[name] = off
            off += len(d["images"])
        assert off == len(self.cluster), (
            f"corpus rows {off} != cluster rows {len(self.cluster)}; "
            "rebuild data/analysis_cache/b5_clusters.npz")
        self.n = off
        self.source_of = np.array([src_mod.SOURCES[i] for i in range(len(src_mod.SOURCES))],
                                  dtype=object)

    def global_index(self, source: str, local: int) -> int:
        return self.offset[source] + local

    def image(self, gi: int):
        name = src_mod.SOURCES[int(self.src[gi])]
        return name, self.data[name]["images"][gi - self.offset[name]]


# ------------------------------------------------- representative selection
def label_richness(corpus: Corpus, regions_cfg) -> np.ndarray:
    """Distinct (region, item) statements an image makes -- decision 4's metric."""
    rich = np.zeros(corpus.n, dtype=np.float32)
    for name in src_mod.SOURCES:
        spec = regions_cfg["sources"].get(name)
        if spec is None or spec.get("exclude"):
            continue
        d = corpus.data[name]
        off = corpus.offset[name]
        ni = len(d["images"])
        if spec.get("crop_only"):
            rich[off:off + ni] = 1.0
            continue
        classes = spec.get("classes", {})
        names, boxes = d["names"], d["boxes"]
        seen = np.zeros((ni, 4 + 5), dtype=bool)
        items = ["helmet", "vest", "gloves", "mask", "eye_protection"]
        cls = boxes[:, 1].astype(int)
        img = boxes[:, 0].astype(int)
        for ci, cname in enumerate(names):
            entry = classes.get(cname)
            if not entry or entry.get("role") == "drop":
                continue
            sel = cls == ci
            if not sel.any():
                continue
            if entry.get("role") == "detect" and entry.get("region") in REGION_IDS:
                seen[img[sel], REGION_IDS[entry["region"]]] = True
            for it in (entry.get("item") or {}):
                if it in items:
                    seen[img[sel], 4 + items.index(it)] = True
        rich[off:off + ni] = seen.sum(1)
    return rich


def choose_representatives(corpus: Corpus, regions_cfg, corpus_cfg,
                          groups: np.ndarray | None = None) -> np.ndarray:
    """One image per near-duplicate group (decisions 4 and 7).

    Richest labels win, except where that choice drops below `min_long_side`
    while another candidate stays above it -- then resolution wins.

    `groups` defaults to the single-linkage component, which is what the first build used.
    The scene build passes the complete-linkage SCENE instead: components chain, so a component
    can hold hundreds of distinct scenes and one representative for all of them
    throws the rest away. Note that richness counts distinct (region, item)
    statements, so it cannot tell four annotated people from three -- it happens to
    pick the better-annotated frame 96% of the time, but by correlation, not
    by construction.
    """
    rich = label_richness(corpus, regions_cfg)
    long_side = np.zeros(corpus.n, dtype=np.int32)
    for name in src_mod.SOURCES:
        d = corpus.data[name]
        off = corpus.offset[name]
        for i, im in enumerate(d["images"]):
            long_side[off + i] = max(im["width"], im["height"])

    allowed = np.zeros(corpus.n, bool)
    for name in active_sources(regions_cfg):
        off = corpus.offset[name]
        allowed[off:off + len(corpus.data[name]["images"])] = True

    min_ls = corpus_cfg["dedup"]["min_long_side"]
    keep = np.zeros(corpus.n, bool)
    if not corpus_cfg["dedup"]["cluster_representatives_only"]:
        return allowed

    g = corpus.cluster if groups is None else groups
    order = np.argsort(g, kind="stable")
    cl = g[order]
    starts = np.flatnonzero(np.r_[True, cl[1:] != cl[:-1]])
    ends = np.r_[starts[1:], len(cl)]
    for s, e in zip(starts, ends):
        members = order[s:e]
        members = members[allowed[members]]
        if not len(members):
            continue
        best = members[np.lexsort((-long_side[members], -rich[members]))][0]
        if long_side[best] < min_ls:
            hi = members[long_side[members] >= min_ls]
            if len(hi):
                best = hi[np.lexsort((-long_side[hi], -rich[hi]))][0]
        keep[best] = True
    return keep


def apply_caps(corpus: Corpus, keep: np.ndarray, regions_cfg, corpus_cfg):
    """Decision 3: cap a source's share of an item, by dropping whole clusters."""
    caps = corpus_cfg["caps"]["max_source_share"]
    report = {}
    for item, per_source in caps.items():
        counts = np.zeros(corpus.n, dtype=np.int32)
        for name in active_sources(regions_cfg):
            spec = regions_cfg["sources"][name]
            d = corpus.data[name]
            off = corpus.offset[name]
            for ci, cname in enumerate(d["names"]):
                entry = spec.get("classes", {}).get(cname)
                if not entry or item not in (entry.get("item") or {}):
                    continue
                sel = d["boxes"][:, 1].astype(int) == ci
                np.add.at(counts, off + d["boxes"][sel, 0].astype(int), 1)
        total = int(counts[keep].sum())
        for source, share in per_source.items():
            si = src_mod.SOURCES.index(source)
            mine = int(counts[keep & (corpus.src == si)].sum())
            budget = int(share * total)
            before = mine
            if mine > budget:
                # drop whole clusters, smallest contribution first, until under budget
                cand = np.flatnonzero(keep & (corpus.src == si) & (counts > 0))
                cand = cand[np.argsort(counts[cand])]
                for gi in cand:
                    if mine <= budget:
                        break
                    keep[gi] = False
                    mine -= int(counts[gi])
                    total -= int(counts[gi])
                    budget = int(share * total)
            report[f"{source}.{item}"] = {
                "before": before, "after": mine,
                "share_after": mine / max(total, 1), "limit": share,
            }
    return keep, report


# ------------------------------------------------------- region derivation
def derive_image_regions(source: str, spec: dict, names, boxes_for_image,
                         width: int, height: int, merge_iou: float,
                         priority: dict, min_box_px: int,
                         hardhat_override=None):
    """Return (detections, label_boxes) for one image.

    detections   : list of dicts {region, box, item, native_class}
    label_boxes  : list of dicts {box, item} from `label`-role classes
    """
    classes = spec.get("classes", {})
    dets, label_boxes = [], []
    for cid, box in boxes_for_image:
        entry = classes.get(names[cid])
        if not entry or entry.get("role") == "drop":
            continue
        role = entry["role"]
        if role == "label":
            label_boxes.append({"box": np.asarray(box, dtype=np.float64),
                                "item": entry.get("item") or {}})
            continue
        if role != "detect":
            continue
        tf = entry.get("tf", IDENTITY)
        if hardhat_override is not None and names[cid] == "Hardhat":
            region_box = hardhat_override(box)
        else:
            region_box = apply_transform(box, IDENTITY if tf == "identity" else tf)
        region_box = clip_box(region_box, width, height)
        if (region_box[2] - region_box[0]) < min_box_px or \
           (region_box[3] - region_box[1]) < min_box_px:
            continue
        dets.append({
            "region": entry["region"], "box": region_box,
            "item": entry.get("item") or {},
            "native_class": names[cid],
            "priority": priority.get(entry.get("method", "identity"), 1),
        })

    # collapse stacked boxes of the same region (e.g. CPPE-5 Mask+Goggles+Shield)
    out = []
    for region in REGION_IDS:
        idx = [i for i, d in enumerate(dets) if d["region"] == region]
        if not idx:
            continue
        sub = [dets[i] for i in idx]
        keep = merge_same_region([s["box"] for s in sub],
                                 [s["priority"] for s in sub], merge_iou)
        kept = [dict(sub[k], item=dict(sub[k]["item"])) for k in keep]
        # A merged box inherits the item statements of the boxes it absorbed --
        # CPPE-5's Mask and Goggles on one face must yield one head box that
        # still says both mask=1 and eye_protection=1.
        for j, other in enumerate(sub):
            if j in keep:
                continue
            best = max(range(len(keep)),
                       key=lambda k: containment(other["box"], sub[keep[k]]["box"]))
            if containment(other["box"], sub[keep[best]]["box"]) > 0.5:
                for it, v in other["item"].items():
                    kept[best]["item"].setdefault(it, v)
        out.extend(kept)
    return out, label_boxes


def image_label_outcomes(source, spec, names, boxes_for_image, width, height,
                         merge_iou, priority, min_box_px):
    """Per-image crop-level outcome vector: region counts, item positives, item
    negatives.

    This is what the classifier actually sees, and it is NOT the same thing as
    counting item statements attached to detect-role classes. That cruder count
    (used by the first split rebuild) omits `label`-role boxes -- SH17 `glasses`,
    CHVG `glass` -- and omits dense-derived negatives, and it pools positives with
    negatives. For eye_protection those omissions are most of the signal: 814
    detect-role statements against 2,836 derived crop positives. Balancing the
    crude count leaves the real positives unbalanced, which is how val ended up
    with 10.3% of eye_protection positives while the dimension read 16.5%.
    """
    dets, label_boxes = derive_image_regions(
        source, spec, names, boxes_for_image, width, height,
        merge_iou, priority, min_box_px)
    dense = spec.get("dense_items", []) or []
    regions = np.zeros(len(REGION_IDS))
    pos = np.zeros(len(ITEMS))
    neg = np.zeros(len(ITEMS))
    for det in dets:
        regions[REGION_IDS[det["region"]]] += 1
        if det["region"] not in REGION_ITEMS:
            continue
        box = np.asarray(det["box"], dtype=np.float64)
        overlapping = [lb["item"] for lb in label_boxes
                       if containment(np.asarray(lb["box"]), box) > 0.5]
        items = derive_item_labels(det["region"], det.get("item"), overlapping, dense)
        for it, v in items.items():
            if v == UNKNOWN or it not in ITEMS:
                continue
            (pos if int(v) == 1 else neg)[ITEMS.index(it)] += 1
    return dets, regions, pos, neg


def corpus_outcomes(corpus: Corpus, regions_cfg, corpus_cfg,
                    subset: np.ndarray | None = None) -> np.ndarray:
    """[n_images, 1 + 4 regions + 5 item-positives + 5 item-negatives].

    Column 0 is 1.0 for images the builders will actually emit (distractor-only
    images -- annotations that were all dropped classes -- are excluded, matching
    `drop_distractor_only_images`).
    """
    W = 1 + len(REGION_IDS) + 2 * len(ITEMS)
    D = np.zeros((corpus.n, W), dtype=np.float64)
    merge_iou = regions_cfg["merge_iou"]
    priority = regions_cfg["priority"]
    min_px = corpus_cfg["build"]["min_box_px"]

    for name in active_sources(regions_cfg):
        spec = regions_cfg["sources"][name]
        d = corpus.data[name]
        off = corpus.offset[name]
        if spec.get("crop_only"):
            lab = spec.get("labels") or {}
            for li, im in enumerate(d["images"]):
                gi = off + li
                if subset is not None and not subset[gi]:
                    continue
                D[gi, 0] = 1.0
                for it, v in lab.get(im.get("label"), {}).items():
                    if it in ITEMS:
                        k = 1 + len(REGION_IDS) + ITEMS.index(it) + \
                            (0 if int(v) == 1 else len(ITEMS))
                        D[gi, k] += 1
            continue
        by_img = boxes_by_image(d)
        for li, im in enumerate(d["images"]):
            gi = off + li
            if subset is not None and not subset[gi]:
                continue
            if im["width"] <= 0 or im["height"] <= 0:
                continue
            dets, regions, pos, neg = image_label_outcomes(
                name, spec, d["names"], by_img.get(li, []),
                im["width"], im["height"], merge_iou, priority, min_px)
            if not dets and by_img.get(li):
                continue                    # distractor-only: builder drops it
            D[gi, 0] = 1.0
            D[gi, 1:1 + len(REGION_IDS)] = regions
            D[gi, 1 + len(REGION_IDS):1 + len(REGION_IDS) + len(ITEMS)] = pos
            D[gi, 1 + len(REGION_IDS) + len(ITEMS):] = neg
    return D


def outcome_column(item: str, value: int) -> int:
    return 1 + len(REGION_IDS) + ITEMS.index(item) + (0 if value == 1 else len(ITEMS))


def expand_scarce_clusters(corpus: Corpus, keep: np.ndarray, D: np.ndarray,
                           regions_cfg, corpus_cfg):
    """Allow up to N frames per cluster, for scarce labels only.

    One representative per cluster is right for helmet, which clears its gate by
    52x. It is actively harmful for `vest` negatives (451 training crops) and
    `eye_protection` positives, where the redundancy being discarded is the only
    remaining source of instances.

    Redundancy is checked per (target, source) before expanding: a source whose
    clusters for that label are already deep -- Roboflow goggles at 46x -- gains
    nothing but correlated copies, so it stays at one frame. The rule is applied
    from measured mean cluster depth, not from a source allow-list.
    """
    cfg = corpus_cfg.get("scarce_recovery") or {}
    report = {"enabled": bool(cfg.get("enabled")), "targets": {}}
    if not cfg.get("enabled"):
        return keep, report

    max_frames = int(cfg.get("max_frames_per_cluster", 3))
    max_depth = float(cfg.get("max_cluster_redundancy", 5.0))
    rich = label_richness(corpus, regions_cfg)
    long_side = np.zeros(corpus.n, dtype=np.int32)
    for name in src_mod.SOURCES:
        d = corpus.data[name]
        off = corpus.offset[name]
        for i, im in enumerate(d["images"]):
            long_side[off + i] = max(im["width"], im["height"])

    allowed = np.zeros(corpus.n, bool)
    for name in active_sources(regions_cfg):
        off = corpus.offset[name]
        allowed[off:off + len(corpus.data[name]["images"])] = True

    # clusters that survived capping, identified by their kept representative
    live_clusters = set(corpus.cluster[keep].tolist())
    added_total = 0
    for tgt in cfg.get("targets", []):
        item, value = tgt["item"], int(tgt["value"])
        col = outcome_column(item, value)
        has = (D[:, col] > 0) & allowed
        entry = {"raw_images": int(has.sum()), "per_source": {}}
        for name in active_sources(regions_cfg):
            si = src_mod.SOURCES.index(name)
            mine = has & (corpus.src == si)
            if not mine.any():
                continue
            cl = corpus.cluster[mine]
            uniq, counts = np.unique(cl, return_counts=True)
            depth = float(counts.mean())
            rec = {"raw_images": int(mine.sum()), "clusters": int(len(uniq)),
                   "mean_cluster_depth": round(depth, 2), "added": 0}
            if depth > max_depth:
                rec["skipped"] = f"depth {depth:.1f} > {max_depth}"
                entry["per_source"][name] = rec
                continue
            add = 0
            for c in uniq:
                if c not in live_clusters:
                    continue
                members = np.flatnonzero(mine & (corpus.cluster == c))
                already = int(keep[members].sum())
                room = max_frames - max(already, 1)
                if room <= 0:
                    continue
                cand = members[~keep[members]]
                if not len(cand):
                    continue
                order = cand[np.lexsort((-long_side[cand], -rich[cand]))][:room]
                keep[order] = True
                add += len(order)
            rec["added"] = add
            added_total += add
            entry["per_source"][name] = rec
        report["targets"][f"{item}={value}"] = entry
    report["images_added"] = added_total
    return keep, report


def boxes_by_image(d):
    """{image index: [(class_id, xyxy), ...]}"""
    out = {}
    b = d["boxes"]
    if not len(b):
        return out
    img = b[:, 0].astype(int)
    order = np.argsort(img, kind="stable")
    b = b[order]
    img = img[order]
    starts = np.flatnonzero(np.r_[True, img[1:] != img[:-1]])
    ends = np.r_[starts[1:], len(img)]
    for s, e in zip(starts, ends):
        out[int(img[s])] = [(int(r[1]), r[2:6]) for r in b[s:e]]
    return out
