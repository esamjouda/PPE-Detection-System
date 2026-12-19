"""Two-level grouping: single-linkage components, complete-linkage scenes.

The perceptual dedup built clusters as connected components of the "dHash Hamming
<= 6" graph. Connected components is SINGLE linkage, so a component only
guarantees that each member is within 6 of *some* other member -- not of all of
them. Analysis measured the consequence: components up to 2,679 frames with
internal distances to 37, holding hundreds of visually distinct scenes.

Both levels are needed, and for different jobs:

  component (single linkage) -- the SPLIT unit. Any pair within Hamming 6 lands
      in the same component, so assigning whole components to folds makes
      cross-fold leakage zero by construction.

  scene (complete linkage)   -- the SAMPLING unit. Every member is within the
      threshold of every other member, so a scene really is one scene. The frame
      cap applies per scene.

Splitting on scenes instead would be a mistake, and it is the trap the naive fix
walks into: complete linkage bounds cluster diameter, so two images 5 apart can
land in *different* scenes, and different scenes can land in different folds.
That is leakage. Splitting on components and sampling on scenes gets both.

Scene ids are only computed for images the builders can emit. Everything else
gets -1; it is never sampled, and it still rides along with its component at
split time.
"""
from __future__ import annotations

import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import pdist

from ppe import sources as src_mod
from ppe.assemble import REPO, Corpus, active_sources, load_configs

SCENES = src_mod.CACHE / "scenes.npz"


def dhash_bits(path):
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    g = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).flatten()


def _corpus() -> Corpus:
    """A corpus for scene assignment, which never reads fold labels.

    `Corpus` loads the split named in corpus.yaml at construction. That file is
    written by the SPLIT stage, which runs after this one, so on a clean rebuild
    it does not exist yet. Any split works here because scene assignment depends
    only on pixels and the Hamming threshold -- so fall back to whichever one is
    present rather than making stage 0 depend on stage 1's output.
    """
    corpus_cfg, _ = load_configs()
    want = Path(corpus_cfg["split"]["source"]).name
    for name in (want, "b7c_split.npz", "b7b_split.npz", "b7_split.npz"):
        if (src_mod.CACHE / name).exists():
            if name != want:
                print(f"note: {want} not written yet; folds read from {name} "
                      f"(unused -- scene assignment ignores folds)")
            return Corpus(split_file=name)
    raise SystemExit("no split file at all in data/analysis_cache")


def compute(corpus: Corpus | None = None, workers: int = 12, verbose=True):
    """-> (component[n], scene[n]) with scene = -1 where undefined."""
    corpus_cfg, regions_cfg = load_configs()
    thr = int(corpus_cfg["dedup"]["hamming_threshold"])
    corpus = corpus or _corpus()
    D = np.load(src_mod.CACHE / "b18_outcomes.npz")["D"]
    allowed = np.zeros(corpus.n, bool)
    for name in active_sources(regions_cfg):
        off = corpus.offset[name]
        allowed[off:off + len(corpus.data[name]["images"])] = True
    emits = (D[:, 0] > 0) & allowed

    component = corpus.cluster.astype(np.int64)
    scene = np.full(corpus.n, -1, np.int64)

    idx = np.flatnonzero(emits)
    cl = component[idx]
    order = idx[np.argsort(cl, kind="stable")]
    cs = component[order]
    starts = np.flatnonzero(np.r_[True, cs[1:] != cs[:-1]])
    ends = np.r_[starts[1:], len(cs)]
    groups = {int(cs[s]): order[s:e] for s, e in zip(starts, ends)}

    # depth 1 and 2 need no work: a lone image is its own scene, and two members
    # of a component are within the threshold of each other by construction.
    small = {c: m for c, m in groups.items() if len(m) <= 2}
    big = {c: m for c, m in groups.items() if len(m) > 2}
    if verbose:
        print(f"components (emitting) : {len(groups):,}")
        print(f"  depth <= 2          : {len(small):,} -- scene = component")
        print(f"  depth >= 3          : {len(big):,} "
              f"({sum(len(m) for m in big.values()):,} images) -- re-clustering")

    need = [int(g) for m in big.values() for g in m]
    paths = []
    for gi in need:
        _, im = corpus.image(gi)
        paths.append(im["path"])
    bits = {}
    if paths:
        with ThreadPoolExecutor(max_workers=workers) as ex:
            for gi, b in zip(need, ex.map(dhash_bits, paths)):
                if b is not None:
                    bits[gi] = b
        if verbose:
            print(f"  hashed {len(bits):,}/{len(need):,}")

    next_id = 0
    for c, m in sorted(small.items()):
        scene[m] = next_id
        next_id += 1
    n_split = 0
    for c, m in sorted(big.items()):
        have = [int(g) for g in m if int(g) in bits]
        missing = [int(g) for g in m if int(g) not in bits]
        if len(have) >= 2:
            X = np.array([bits[g] for g in have], np.float64)
            d = pdist(X, metric="hamming") * X.shape[1]
            lab = fcluster(linkage(d, method="complete"), t=thr,
                           criterion="distance")
            k = int(lab.max())
            for j, g in enumerate(have):
                scene[g] = next_id + int(lab[j]) - 1
            next_id += k
            n_split += k - 1
        elif have:
            scene[have[0]] = next_id
            next_id += 1
        # an unreadable image cannot be compared; give it its own scene rather
        # than silently folding it into someone else's
        for g in missing:
            scene[g] = next_id
            next_id += 1

    if verbose:
        n_sc = int(len(np.unique(scene[scene >= 0])))
        print(f"scenes                : {n_sc:,} "
              f"(+{n_split:,} over {len(groups):,} components)")
    return component, scene


def load():
    if not SCENES.exists():
        raise SystemExit(f"no {SCENES} -- run `python -m ppe.scenes` first")
    z = np.load(SCENES)
    return z["component"], z["scene"]


def main() -> None:
    corpus = _corpus()
    component, scene = compute(corpus)
    np.savez_compressed(SCENES, component=component, scene=scene)
    print(f"\nwrote {SCENES}")
    # a scene must never straddle two components, or the split unit is not a
    # superset of the sampling unit and the leakage argument collapses
    ok = True
    valid = scene >= 0
    order = np.argsort(scene[valid], kind="stable")
    sc = scene[valid][order]
    cp = component[valid][order]
    starts = np.flatnonzero(np.r_[True, sc[1:] != sc[:-1]])
    ends = np.r_[starts[1:], len(sc)]
    for s, e in zip(starts, ends):
        if len(np.unique(cp[s:e])) != 1:
            ok = False
            print(f"  FAIL scene {sc[s]} straddles components "
                  f"{np.unique(cp[s:e])}")
            break
    print(f"invariant, every scene inside one component: "
          f"{'HOLDS' if ok else 'VIOLATED'}")
    raise SystemExit(0 if ok else 1)


if __name__ == "__main__":
    main()
