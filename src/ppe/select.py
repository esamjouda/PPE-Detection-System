"""Scene-aware frame selection -- the sampling half of the two-level grouping.

One representative per SCENE (complete linkage), not per component (single
linkage). Analysis measured the difference: 2,497 components of depth >= 3 hold 5,792
scenes, so component-level selection was discarding 3,295 distinct images.

Expansion beyond one frame per scene is governed by a manual audit. 100
rendered frame pairs where one frame carried a box the other did not:

    96 missing annotation    0 genuine entry/exit    4 unclear
    95% CI [90.2%, 98.4%]

So a differing box count between two near-duplicate frames is a labelling
failure, not a subject walking into shot, and the sparser frame is a training
image in which a visible worker is marked background. Adding it reproduces the
unknown-as-negative defect that has already cost this project twice. The audit
fired the >40% branch:

    expand ONLY scenes whose geometry moved with the box count stable
    every other multi-frame scene stays at one representative

Two filters, not one. The categorical rule above is applied first, then a
MONOTONE GUARD on every individual candidate frame:

    add a candidate only if its box count >= the representative's

The categorical rule is a per-scene median and can pass a scene in which some
individual frames are still degraded. The guard encodes the audit finding directly,
needs no inspection, and generalises to scenes the audit never sampled: a frame carrying
fewer boxes than the representative of the same scene is, 96 times in 100, a frame
where somebody forgot to label a worker.

The audit's second finding is why this is safe to be strict about: the existing
representative is already the richer-annotated frame in 96% of pairs, so the
frames the guard rejects are the degraded copies, not the useful ones.

`apply_caps` still runs afterwards, unchanged, on the new structure.
"""
from __future__ import annotations

import numpy as np

from ppe import framediff as fd
from ppe.assemble import (
    Corpus, active_sources, apply_caps, choose_representatives, label_richness,
    load_configs,
)
from ppe import sources as src_mod

EXPANDABLE = ("geometry_moved",)


def sampling_cfg(corpus_cfg) -> dict:
    """Policy from configs/corpus.yaml, with the measured defaults."""
    c = corpus_cfg.get("scene_sampling") or {}
    return {"cap": int(c.get("frames_per_scene", 1)),
            "expandable": tuple(c.get("expand_kinds") or EXPANDABLE),
            "monotone_guard": bool(c.get("monotone_guard", True))}


def emitting_mask(corpus: Corpus, regions_cfg, D: np.ndarray) -> np.ndarray:
    allowed = np.zeros(corpus.n, bool)
    for name in active_sources(regions_cfg):
        off = corpus.offset[name]
        allowed[off:off + len(corpus.data[name]["images"])] = True
    return (D[:, 0] > 0) & allowed


def group_members(keys: np.ndarray, mask: np.ndarray) -> dict:
    idx = np.flatnonzero(mask)
    order = idx[np.argsort(keys[idx], kind="stable")]
    k = keys[order]
    starts = np.flatnonzero(np.r_[True, k[1:] != k[:-1]])
    ends = np.r_[starts[1:], len(k)]
    return {int(k[s]): order[s:e] for s, e in zip(starts, ends)}


def classify_scenes(corpus, regions_cfg, corpus_cfg, scene, emits,
                    verbose=True):
    """-> (stats by scene id, boxes by image) for multi-frame scenes."""
    members = group_members(scene, emits & (scene >= 0))
    multi = {c: m for c, m in members.items() if len(m) >= 2}
    wanted = np.zeros(corpus.n, bool)
    for m in multi.values():
        wanted[m] = True
    if verbose:
        print(f"multi-frame scenes: {len(multi):,} "
              f"({sum(len(m) for m in multi.values()):,} images)")
        print("deriving region boxes ...", flush=True)
    boxes = fd.build_frame_boxes(corpus, regions_cfg, corpus_cfg, wanted,
                                 verbose=verbose)
    rng = np.random.default_rng(0)
    stats = {}
    for c, m in sorted(multi.items()):
        s = fd.group_stats(m, boxes, rng)
        s["kind"] = "boxless" if s["boxless"] else fd.classify(s)
        s["depth"] = int(len(m))
        stats[c] = s
    return stats, boxes, members


def select(corpus: Corpus, regions_cfg, corpus_cfg, scene: np.ndarray,
           D: np.ndarray, cap: int | None = None, expandable=None,
           precomputed=None, verbose=True, monotone_guard: bool | None = None):
    """-> (keep mask, report).

    Defaults come from configs/corpus.yaml `scene_sampling`. The shipped policy
    is cap 1 -- one frame per scene, no expansion -- so `precomputed` is not even
    needed unless a caller raises the cap.
    """
    pol = sampling_cfg(corpus_cfg)
    cap = pol["cap"] if cap is None else cap
    expandable = pol["expandable"] if expandable is None else expandable
    monotone_guard = (pol["monotone_guard"] if monotone_guard is None
                      else monotone_guard)
    emits = emitting_mask(corpus, regions_cfg, D)
    keep = choose_representatives(corpus, regions_cfg, corpus_cfg, groups=scene)
    keep &= emits
    keep, caps = apply_caps(corpus, keep, regions_cfg, corpus_cfg)
    base = int(keep.sum())

    if cap <= 1 and precomputed is None:
        # nothing to classify: no frame is ever added, so the whole geometry pass
        # would be computed and discarded
        stats, boxes = {}, {}
        members = group_members(scene, emits & (scene >= 0))
    elif precomputed is None:
        stats, boxes, members = classify_scenes(
            corpus, regions_cfg, corpus_cfg, scene, emits, verbose=verbose)
    else:
        stats, boxes, members = precomputed

    live = {int(s) for s in scene[keep].tolist()}
    rich = label_richness(corpus, regions_cfg)
    added = 0
    rejected_by_guard = 0
    boxes_added = 0
    boxes_rep = 0
    kinds = {}
    for c, s in stats.items():
        kinds[s["kind"]] = kinds.get(s["kind"], 0) + 1
    if cap > 1:
        for c, s in stats.items():
            if c not in live or s["kind"] not in expandable:
                continue
            m = members[c]
            seed = m[keep[m]]
            seed_gi = int(seed[0]) if len(seed) else int(m[np.argmax(rich[m])])
            n_rep = len(boxes.get(seed_gi, ()))
            order = fd.diversity_order(m, boxes, seed_gi, cap)
            for gi in order[:cap]:
                if keep[gi]:
                    continue
                n_gi = len(boxes.get(int(gi), ()))
                if monotone_guard and n_gi < n_rep:
                    rejected_by_guard += 1
                    continue
                keep[gi] = True
                added += 1
                boxes_added += n_gi
                boxes_rep += n_rep

    report = {
        "cap": cap, "expandable": list(expandable),
        "monotone_guard": bool(monotone_guard),
        "scene_representatives": base, "frames_added": added,
        "frames_rejected_by_guard": rejected_by_guard,
        "boxes_per_added_frame": boxes_added / max(added, 1),
        "boxes_per_representative_of_those_scenes": boxes_rep / max(added, 1),
        "images": int(keep.sum()),
        "scene_kinds": kinds,
        "caps": caps,
    }
    if verbose:
        print(f"\nscene representatives after caps : {base:,}")
        print(f"expandable scenes ({'+'.join(expandable)}): "
              f"{sum(kinds.get(k, 0) for k in expandable):,}")
        print(f"frames added at cap {cap}            : {added:,}"
              f"  (guard rejected {rejected_by_guard:,})")
        print(f"boxes per added frame            : "
              f"{report['boxes_per_added_frame']:.2f} vs "
              f"{report['boxes_per_representative_of_those_scenes']:.2f} "
              f"for their representatives")
        print(f"total images                     : {int(keep.sum()):,}")
        print("  scene kinds: " + "  ".join(f"{k}={v:,}"
                                            for k, v in sorted(kinds.items())))
    return keep, report


def build_selection(corpus: Corpus, regions_cfg, corpus_cfg, verbose=True):
    """THE selection. Every builder and the evaluation ground truth call this.

    Previously build_det used representatives only while build_crops and
    pipeline.ground_truth added scarce-label frames on top, so the detection set,
    the crop cache and the evaluation ground truth were three different image
    sets that happened to overlap. With one frame per scene there is no expansion
    to disagree about, and one function to change if that ever stops being true.
    """
    from ppe.scenes import load
    _, scene = load()
    assert len(scene) == corpus.n, "scenes.npz does not match the corpus"
    D = np.load(src_mod.CACHE / "b18_outcomes.npz")["D"]
    return select(corpus, regions_cfg, corpus_cfg, scene, D, verbose=verbose)


def load_all(split_file: str | None = None):
    """Everything the builders need, loaded once.

    `split_file` overrides the one in corpus.yaml. The split builder needs this:
    corpus.yaml already points at the split it is about to write, and `Corpus`
    loads that file at construction.
    """
    from ppe.scenes import load
    corpus_cfg, regions_cfg = load_configs()
    corpus = Corpus(split_file=split_file)
    component, scene = load()
    assert len(scene) == corpus.n, "scenes.npz does not match the corpus"
    D = np.load(src_mod.CACHE / "b18_outcomes.npz")["D"]
    assert len(D) == corpus.n
    return corpus, corpus_cfg, regions_cfg, component, scene, D
