#!/usr/bin/env python
"""PPE Detection System script."""
from __future__ import annotations

import argparse
import json
import os
import shutil
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]

OLD_REGIONS = ["person", "head", "hand", "torso"]
NEW_REGIONS = ["person", "head", "hand"]
ITEMS = ["helmet", "mask", "eye_protection", "gloves", "vest"]
REGION_ITEMS = {"person": ["vest"],
                "head": ["helmet", "mask", "eye_protection"],
                "hand": ["gloves"]}


def _dense_vest() -> set:
    """The dense-vest rule lives in configs/regions.yaml, not here.

    Hard-coding it made two sources of truth: this constant and the config that
    `verdict.needs_explicit_statement` reads. They would have drifted.
    """
    import sys
    sys.path.insert(0, str(REPO / "src"))
    from ppe.assemble import load_configs
    _, regions_cfg = load_configs()
    return {n for n, sp in (regions_cfg.get("sources") or {}).items()
            if "vest" in (sp.get("dense_items") or [])}


DENSE_VEST = _dense_vest()             # dense-vest sources, audited manually
UNKNOWN = -1

# torso = person[top + 0.15h : top + 0.60h]
TORSO_TOP, TORSO_BOT = 0.15, 0.60

# ---------------------------------------------------------------------------
# Ultralytics Construction-PPE
# ---------------------------------------------------------------------------
CPPE_DIR = REPO / "data" / "raw" / "Ultralytics_Construction_PPE"
CPPE_SOURCE = "ultralytics_construction_ppe"
CPPE_NAMES = ["helmet", "gloves", "vest", "boots", "goggles", "none", "Person",
              "no_helmet", "no_goggle", "no_gloves", "no_boots"]

# Transforms fitted through the shared `person` reference; see the module
# docstring. Convention, identical to configs/regions.yaml:
#     region_cx = box_cx + cx_off*box_w      region_w  = w_sc*box_w
#     region_y1 = box_y1 + y_off*box_h       region_h  = h_sc*box_h
CPPE_HEAD_TF = {
    "helmet":    (0.031, 0.965, -0.208, 1.615),
    "no_helmet": (0.022, 0.945, -0.091, 1.268),
}

# native class -> how it is consumed
#   ("region", region, item, value)  emit a detection box
#   ("attr",   region, item, value)  statement only, attached by containment
#   ("drop",)
CPPE_MAP = {
    "Person":     ("region", "person", None, None),
    "helmet":     ("region", "head", "helmet", 1),
    "no_helmet":  ("region", "head", "helmet", 0),
    "gloves":     ("region", "hand", "gloves", 1),
    "no_gloves":  ("region", "hand", "gloves", 0),
    "vest":       ("attr", "person", "vest", 1),
    "none":       ("attr", "person", "vest", 0),      # measured, see docstring
    "goggles":    ("attr", "head", "eye_protection", 1),
    "no_goggle":  ("attr", "head", "eye_protection", 0),
    "boots":      ("drop",),
    "no_boots":   ("drop",),
}


def read_label(p: Path) -> np.ndarray:
    if not p.exists():
        return np.zeros((0, 5), np.float32)
    rows = [[float(v) for v in ln.split()] for ln in p.read_text().splitlines()
            if len(ln.split()) == 5]
    return np.array(rows, np.float32) if rows else np.zeros((0, 5), np.float32)


def to_xyxy(b: np.ndarray) -> np.ndarray:
    """normalised xywh -> normalised xyxy"""
    if not len(b):
        return np.zeros((0, 4), np.float32)
    return np.stack([b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2,
                     b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2], 1)


def containment(inner: np.ndarray, outer: np.ndarray) -> np.ndarray:
    """(n_inner, n_outer) fraction of `inner`'s area inside `outer`."""
    if not len(inner) or not len(outer):
        return np.zeros((len(inner), len(outer)), np.float32)
    ix1, iy1, ix2, iy2 = inner[:, 0:1], inner[:, 1:2], inner[:, 2:3], inner[:, 3:4]
    iw = np.clip(np.minimum(ix2, outer[:, 2]) - np.maximum(ix1, outer[:, 0]), 0, None)
    ih = np.clip(np.minimum(iy2, outer[:, 3]) - np.maximum(iy1, outer[:, 1]), 0, None)
    area = np.clip((ix2 - ix1) * (iy2 - iy1), 1e-9, None)
    return (iw * ih / area).astype(np.float32)


def apply_tf(b: np.ndarray, tf) -> np.ndarray:
    """native xywhn -> region xywhn, using the regions.yaml transform convention."""
    cx_off, w_sc, y_off, h_sc = tf
    w, h = w_sc * b[2], h_sc * b[3]
    y1 = (b[1] - b[3] / 2) + y_off * b[3]
    cx = b[0] + cx_off * b[2]
    return np.array([np.clip(cx, 0, 1), np.clip(y1 + h / 2, 0, 1),
                     np.clip(w, 0, 1), np.clip(h, 0, 1)], np.float32)


def merge_same_class(boxes: list, iou_th: float) -> list:
    """Collapse boxes of one region that overlap above `iou_th`; keep the largest.

    WHY THIS LIVES HERE AND NOT IN regions.yaml
    -------------------------------------------
    `merge_iou` was lowered 0.55 -> 0.45 in configs/regions.yaml, and cppe5's
    Mask/Goggles were demoted from `detect` to `label`. Neither takes effect for
    this dataset, because this builder reads the ALREADY-BUILT labels in data/det/<hash>,
    not the raw sources -- those config edits only apply on a full corpus
    rebuild. Rebuilding is deliberately out of scope (the corpus,
    dedup and split stay byte-identical so the comparison measures only the schema change).

    So the merge is re-applied here, on the built labels, at the same 0.45.
    Measured target: 782 head boxes overlap another head at IoU>0.30 (0.65% of
    120,099), 304 at >0.40, 92 at >0.50 -- of which cppe5 alone contributes
    242 / 202 / 78 from just 1,322 boxes, because Mask and Goggles are
    extrapolated to a head with h_sc 2.209 and 3.092 and land too far apart to
    have merged at 0.55.

    That scatter is what teaches a multi-modal head-size distribution, which is
    why the detector emits two differently-scaled boxes for one head. Inference
    keeps its own containment guard (ppe_demo.suppress_contained); this removes
    the cause rather than the symptom.
    """
    if len(boxes) < 2:
        return list(range(len(boxes)))
    B = to_xyxy(np.array(boxes, np.float32))
    area = (B[:, 2] - B[:, 0]) * (B[:, 3] - B[:, 1])
    order = list(np.argsort(-area))          # largest wins -- it is the head box
    keep = []
    for i in order:
        drop = False
        for j in keep:
            iw = max(0.0, min(B[i, 2], B[j, 2]) - max(B[i, 0], B[j, 0]))
            ih = max(0.0, min(B[i, 3], B[j, 3]) - max(B[i, 1], B[j, 1]))
            inter = iw * ih
            if inter / max(area[i] + area[j] - inter, 1e-9) > iou_th:
                drop = True
                break
        if not drop:
            keep.append(int(i))
    return sorted(keep)


def person_from_torso(t: np.ndarray) -> np.ndarray:
    """Invert torso = person[0.15h : 0.60h]. Width is taken as the torso's."""
    xc, yc, w, h = t
    ph = h / (TORSO_BOT - TORSO_TOP)
    top = (yc - h / 2) - TORSO_TOP * ph
    return np.array([xc, np.clip(top + ph / 2, 0, 1), np.clip(w, 0, 1),
                     np.clip(ph, 0, 1)], np.float32)


# ---------------------------------------------------------------------------
# image materialisation
# ---------------------------------------------------------------------------
def link_image(src: Path, dst: Path, mode: dict) -> str:
    """Hardlink src -> dst, degrading to symlink then copy.

    Hardlink is right here: same NTFS volume, so 33k links are near-free in both
    space and time, and unlike a symlink they need no developer mode. The mode
    actually used is counted so the manifest records what happened.
    """
    if dst.exists():
        mode["existing"] += 1
        return "existing"
    dst.parent.mkdir(parents=True, exist_ok=True)
    try:
        os.link(src, dst)
        mode["hardlink"] += 1
        return "hardlink"
    except OSError:
        pass
    try:
        os.symlink(src, dst)
        mode["symlink"] += 1
        return "symlink"
    except OSError:
        pass
    shutil.copy2(src, dst)
    mode["copy"] += 1
    return "copy"


def index_images(root: Path) -> dict:
    """{fold: {stem: Path}} -- one listdir per fold instead of 33k globs."""
    out = {}
    for fold in ("train", "val", "test"):
        d = root / "images" / fold
        out[fold] = {p.stem: p for p in d.iterdir()} if d.exists() else {}
    return out


def dhash_bits(path: Path):
    import cv2
    img = cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)
    if img is None:
        return None
    g = cv2.resize(img, (9, 8), interpolation=cv2.INTER_AREA)
    return (g[:, 1:] > g[:, :-1]).flatten()


def leakage_filter(new_paths: list, holdout_paths: list, max_dist: int,
                   log: list, cache: Path | None = None) -> set:
    """Drop new TRAIN images that perceptually duplicate a val/test image.

    The new sources go to train only, so the only leakage they can create is a
    train image that is really a held-out image. dHash-64 with Hamming <= max_dist
    is the same gate the corpus used.

    NOTE the two known false-positive modes from the OOD pass: a group photo of
    workers and a medical coverall shot came out at d=5 despite being different
    scenes, because dHash sees an 8x8 luminance gradient and nothing else. Matches
    are logged rather than merely counted, so a suspicious drop can be eyeballed.
    """
    if not new_paths or not holdout_paths:
        return set()
    want = {str(p) for p in holdout_paths}
    H, kept = None, None
    if cache is not None and cache.exists():
        z = np.load(cache, allow_pickle=False)
        cached = [str(x) for x in z["path"]]
        # The cache is keyed on the exact holdout set. Reuse it only if that set
        # is unchanged -- an index built against a different one would compare
        # each new image to the wrong row and report a match on the wrong file.
        if set(cached) == want:
            H, kept = z["bits"], cached
    if H is None:
        rows, kept = [], []
        for p in holdout_paths:
            b = dhash_bits(p)
            if b is not None:
                rows.append(b)
                kept.append(str(p))
        if not rows:
            return set()
        H = np.packbits(np.array(rows, bool), axis=1)
        if cache is not None:
            cache.parent.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                cache, bits=H,
                path=np.array(kept, dtype=f"<U{max(len(k) for k in kept)}"))
    holdout_paths = kept
    drop = set()
    for p in new_paths:
        b = dhash_bits(p)
        if b is None:
            continue
        q = np.packbits(np.array(b, bool)[None], axis=1)
        d = np.unpackbits(H ^ q, axis=1).sum(1)
        j = int(d.argmin())
        if d[j] <= max_dist:
            drop.add(str(p))
            log.append({"new": str(p), "holdout": str(holdout_paths[j]),
                        "hamming": int(d[j])})
    return drop


# ---------------------------------------------------------------------------
# new-source readers -- each yields fully-formed records
# ---------------------------------------------------------------------------
def iter_construction_ppe(contain_th: float, skip: set, it_ix: dict):
    """Yield (uid, image_path, lines, tgt, val, region_valid) for Construction-PPE.

    region_valid follows the vocabulary rule: dense where absence is a statement, else
    the image's own evidence. `person` is dense (every worker is boxed);
    `head` and `hand` are only annotated where a helmet/glove class appears, so
    they take image evidence.
    """
    for fold in ("train", "val", "test"):
        ld = CPPE_DIR / "labels" / fold
        idir = CPPE_DIR / "images" / fold
        if not ld.exists():
            continue
        for lp in sorted(ld.glob("*.txt")):
            ip = None
            for ext in (".jpg", ".jpeg", ".png", ".JPG", ".PNG"):
                c = idir / f"{lp.stem}{ext}"
                if c.exists():
                    ip = c
                    break
            if ip is None or str(ip) in skip:
                continue                      # 10 orphan label files in train
            L = read_label(lp)
            if not len(L):
                continue
            cls = L[:, 0].astype(int)
            B = L[:, 1:]

            regions = {"person": [], "head": [], "hand": []}
            attrs = {"person": [], "head": []}      # (box_xyxy, item, value)
            saw = {"person": False, "head": False, "hand": False}

            for i in range(len(L)):
                if not (0 <= cls[i] < len(CPPE_NAMES)):
                    continue
                name = CPPE_NAMES[cls[i]]
                spec = CPPE_MAP.get(name, ("drop",))
                if spec[0] == "drop":
                    continue
                kind, region, item, value = spec
                if kind == "region":
                    box = B[i] if name not in CPPE_HEAD_TF else \
                        apply_tf(B[i], CPPE_HEAD_TF[name])
                    if box[2] <= 0 or box[3] <= 0:
                        continue
                    regions[region].append((box, item, value))
                    saw[region] = True
                else:
                    attrs[region].append((to_xyxy(B[i:i + 1])[0], item, value))

            if not any(regions.values()):
                continue

            lines, tgt, val = [], [], []
            for rname, rid in (("person", 0), ("head", 1), ("hand", 2)):
                rl = regions[rname]
                if not rl:
                    continue
                boxes = np.array([r[0] for r in rl], np.float32)
                bx = to_xyxy(boxes)
                # attach statements by containment
                pending = attrs.get(rname, [])
                stmt = [dict() for _ in rl]
                if pending:
                    A = np.array([p[0] for p in pending], np.float32)
                    C = containment(A, bx)
                    for ai in range(len(pending)):
                        j = int(np.argmax(C[ai]))
                        if C[ai, j] < contain_th:
                            continue
                        _, item, value = pending[ai]
                        # a positive assertion wins: `none` and `vest` overlap on
                        # 4.2% of persons, where the vest is the true statement
                        stmt[j][item] = max(stmt[j].get(item, value), value)
                for k, (box, item, value) in enumerate(rl):
                    t = np.zeros(5, np.float32)
                    v = np.zeros(5, np.float32)
                    if item is not None:
                        t[it_ix[item]] = float(value)
                        v[it_ix[item]] = 1.0
                    for iname, ival in stmt[k].items():
                        t[it_ix[iname]] = float(ival)
                        v[it_ix[iname]] = 1.0
                    lines.append((rid, box))
                    tgt.append(t)
                    val.append(v)

            rv = [1,                                    # person: dense
                  1 if saw["head"] else 0,
                  1 if saw["hand"] else 0]
            yield (f"{CPPE_SOURCE}__{fold}_{lp.stem}", ip, lines, tgt, val, rv)


def iter_site_negatives(path: Path, skip: set):
    """Site negatives: empty label files, all-class valid."""
    if not path.exists():
        return
    keep = json.loads(path.read_text()).get("keep", [])
    for rec in keep:
        ip = Path(rec["path"])
        if not ip.exists() or str(ip) in skip:
            continue
        yield (f"site_neg__{ip.stem}", ip, [], [], [], [1, 1, 1])


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--det", required=True, help="data/det/<hash>")
    ap.add_argument("--old-items", required=True, help="data/fused/<hash>/items.npz")
    ap.add_argument("--pseudo", default=str(REPO / "data" / "b8" / "pseudo_person.npz"))
    ap.add_argument("--validity", default=str(REPO / "data" / "b8" / "region_valid.npz"),
                    help="region-validity file for the corpus; new sources are appended")
    ap.add_argument("--site-negatives",
                    default=str(REPO / "data" / "b8" / "site_negatives.json"))
    ap.add_argument("--tag", default="b8")
    ap.add_argument("--contain", type=float, default=0.70,
                    help="fraction of a torso that must lie inside a person box")
    ap.add_argument("--orphan-policy", choices=["drop", "expand"], default="drop")
    ap.add_argument("--head-merge-iou", type=float, default=0.45,
                    help="re-apply the corpus merge on the built labels; see "
                         "merge_same_class(). 0 disables.")
    ap.add_argument("--no-construction-ppe", action="store_true",
                    help="ablation: build without the Construction-PPE source")
    ap.add_argument("--hand-glove", action="store_true",
                    help="override the pre-committed exclusion of Roboflow "
                         "hand-and-glove. 1,086 of 20,049 images survive the "
                         "<0.15-of-frame filter, against a 2,000 floor.")
    ap.add_argument("--leak-hamming", type=int, default=5,
                    help="dHash distance at which a new train image counts as a "
                         "duplicate of a val/test image; 0 disables the check")
    ap.add_argument("--keep-stale", action="store_true",
                    help="do not wipe a previous build's labels/images/caches "
                         "first. Only for debugging -- stale labels train.")
    ap.add_argument("--out-root", default=str(REPO / "data" / "b8"))
    a = ap.parse_args()

    if a.hand_glove:
        raise SystemExit(
            "Roboflow hand-and-glove is excluded by a pre-committed gate and no "
            "ingest exists for it. Median hand box 0.352 of frame (226 px @640) "
            "vs the corpus median 46 px = 4.9x, worse than the 3.50x that "
            "excluded facemask_12k. 1,086 images survive the <0.15 filter "
            "against a 2,000 floor. Re-run the measurement before overriding.")

    det = Path(a.det)
    index = json.loads((det / "index.json").read_text())
    src_of = {e["uid"]: e["source"] for e in index}
    fold_of = {e["uid"]: e["fold"] for e in index}

    # ---- old item sidecar, box-for-box aligned with the det label files ----
    z = np.load(a.old_items, allow_pickle=False)
    old_uid = [str(u) for u in z["uid"]]
    old_off = z["offset"]
    old_t, old_v, old_r = z["target"], z["valid"], z["region"]
    old_slice = {u: (int(old_off[i]),
                     int(old_off[i + 1]) if i + 1 < len(old_off) else len(old_r))
                 for i, u in enumerate(old_uid)}
    it_ix = {n: i for i, n in enumerate(ITEMS)}
    assert [str(x) for x in z["items"]] == ITEMS, "item order drift"

    # ---- pseudo persons ----
    pseudo: dict[str, np.ndarray] = {}
    pp = Path(a.pseudo)
    if pp.exists():
        zp = np.load(pp, allow_pickle=False)
        po, pb = zp["offset"], zp["boxes"]
        for i, u in enumerate(zp["uid"]):
            s, e = int(po[i]), int(po[i + 1])
            if e > s:
                pseudo[str(u)] = pb[s:e]
        print(f"pseudo persons: {sum(len(v) for v in pseudo.values()):,} boxes "
              f"over {len(pseudo):,} images")
    else:
        print(f"WARNING: {pp} missing -- building without pseudo-labelled persons")

    out_root = Path(a.out_root) / a.tag
    # A previous build's leftovers are not harmless. A label file for a uid this
    # pass no longer emits (dropped by the leakage gate, say) stays on disk beside
    # a still-linked image and gets trained on; and ultralytics' `*.cache` next to
    # the labels dir is keyed on the directory, not on content, so it would load a
    # previous run's box counts without a word. Start clean.
    if out_root.exists() and not a.keep_stale:
        for sub in ("labels", "images"):
            d = out_root / sub
            if d.exists():
                shutil.rmtree(d)
        for c in out_root.glob("*.cache"):
            c.unlink()
    (out_root / "labels").mkdir(parents=True, exist_ok=True)
    src_imgs = index_images(det)
    link_mode = Counter()

    n_uid, n_off, n_reg = [], [0], []
    n_tgt, n_val = [], []
    stats = Counter()
    vest_by_src: dict[str, Counter] = defaultdict(Counter)
    region_count = Counter()
    fold_count = Counter()

    def emit(uid: str, fold: str, lines: list, tgts: list, vals: list) -> None:
        for c, _ in lines:
            region_count[NEW_REGIONS[c]] += 1
        lp = out_root / "labels" / fold
        lp.mkdir(parents=True, exist_ok=True)
        (lp / f"{uid}.txt").write_text(
            "".join(f"{c} {b[0]:.6f} {b[1]:.6f} {b[2]:.6f} {b[3]:.6f}\n"
                    for c, b in lines))
        n_reg.extend(c for c, _ in lines)
        n_tgt.extend(tgts)
        n_val.extend(vals)
        n_uid.append(uid)
        n_off.append(len(n_reg))
        fold_count[fold] += 1
        stats["images"] += 1

    # =======================================================================
    # 1. the existing corpus
    # =======================================================================
    for e in index:
        uid, fold, src = e["uid"], e["fold"], e["source"]
        old = read_label(det / "labels" / fold / f"{uid}.txt")
        s, en = old_slice.get(uid, (0, 0))
        sc_t, sc_v, sc_r = old_t[s:en], old_v[s:en], old_r[s:en]
        if len(old) != len(sc_r):
            raise SystemExit(f"sidecar misaligned for {uid}: "
                             f"{len(old)} label rows vs {len(sc_r)} sidecar rows")

        cls = old[:, 0].astype(int)
        boxes = old[:, 1:]

        keep_person = [boxes[i] for i in range(len(old)) if cls[i] == 0]
        keep_head = [(boxes[i], sc_t[i], sc_v[i]) for i in range(len(old)) if cls[i] == 1]
        if a.head_merge_iou > 0 and len(keep_head) > 1:
            k = merge_same_class([h[0] for h in keep_head], a.head_merge_iou)
            stats["head_boxes_merged"] += len(keep_head) - len(k)
            vest_by_src[src]["head_merged"] += len(keep_head) - len(k)
            keep_head = [keep_head[i] for i in k]
        keep_hand = [(boxes[i], sc_t[i], sc_v[i]) for i in range(len(old)) if cls[i] == 2]
        torso = [(boxes[i], sc_t[i], sc_v[i]) for i in range(len(old)) if cls[i] == 3]

        # ---- merge pseudo persons ----
        persons = list(keep_person)
        if uid in pseudo:
            persons.extend(list(pseudo[uid]))
        stats["persons_human"] += len(keep_person)
        stats["persons_pseudo"] += len(pseudo.get(uid, []))

        # ---- vest evidence: attach each torso to the person containing it ----
        vest_state = [UNKNOWN] * len(persons)
        if torso:
            t_xyxy = to_xyxy(np.array([t[0] for t in torso], np.float32))
            p_xyxy = to_xyxy(np.array(persons, np.float32)) if persons \
                else np.zeros((0, 4), np.float32)
            C = containment(t_xyxy, p_xyxy)
            claimed = np.zeros(len(torso), bool)
            for ti in range(len(torso)):
                if not len(persons):
                    break
                pi = int(np.argmax(C[ti]))
                if C[ti, pi] < a.contain:
                    continue
                claimed[ti] = True
                tv, tval = torso[ti][1], torso[ti][2]
                if tval[it_ix["vest"]] > 0:
                    v = 1 if tv[it_ix["vest"]] > 0.5 else 0
                    # a positive assertion wins over a negative on the same person
                    vest_state[pi] = max(vest_state[pi], v) if vest_state[pi] != UNKNOWN else v
            # ---- orphans ----
            for ti in np.flatnonzero(~claimed):
                tval = torso[ti][2]
                if tval[it_ix["vest"]] <= 0:
                    continue
                stats["orphan_torso_with_vest_label"] += 1
                lab = 1 if torso[ti][1][it_ix["vest"]] > 0.5 else 0
                stats[f"orphan_vest_{lab}"] += 1
                if a.orphan_policy == "expand":
                    persons.append(person_from_torso(torso[ti][0]))
                    vest_state.append(lab)
                    stats["persons_from_orphan_torso"] += 1

        # ---- dense-vest rule: a person in a dense-vest source with no garment ----
        if src in DENSE_VEST:
            for i, st in enumerate(vest_state):
                if st == UNKNOWN:
                    vest_state[i] = 0
                    stats["vest_neg_from_dense_rule"] += 1

        # ---- emit ----
        lines, tgts, vals = [], [], []
        for i, pb in enumerate(persons):
            lines.append((0, pb))
            t = np.zeros(5, np.float32); v = np.zeros(5, np.float32)
            if vest_state[i] != UNKNOWN:
                t[it_ix["vest"]] = float(vest_state[i])
                v[it_ix["vest"]] = 1.0
                vest_by_src[src][f"vest_{vest_state[i]}"] += 1
            tgts.append(t); vals.append(v)
        for box, t, v in keep_head:
            lines.append((1, box))
            t2 = t.copy(); v2 = v.copy()
            v2[it_ix["gloves"]] = 0.0; v2[it_ix["vest"]] = 0.0   # not applicable
            tgts.append(t2); vals.append(v2)
        for box, t, v in keep_hand:
            lines.append((2, box))
            t2 = t.copy(); v2 = v.copy()
            for it in ("helmet", "mask", "eye_protection", "vest"):
                v2[it_ix[it]] = 0.0
            tgts.append(t2); vals.append(v2)

        emit(uid, fold, lines, tgts, vals)

        ip = src_imgs.get(fold, {}).get(uid)
        if ip is None:
            raise SystemExit(f"image for {uid} not found under {det/'images'/fold}")
        link_image(ip, out_root / "images" / fold / ip.name, link_mode)

    print(f"corpus: {stats['images']:,} images, {len(n_reg):,} boxes")

    # =======================================================================
    # 2. the new sources -- TRAIN ONLY
    # =======================================================================
    new_valid: dict[str, list] = {}
    leak_log: list = []
    new_records = []

    if not a.no_construction_ppe and CPPE_DIR.exists():
        recs = list(iter_construction_ppe(a.contain, set(), it_ix))
        new_records.extend([("construction_ppe", r) for r in recs])
    elif not CPPE_DIR.exists():
        print(f"WARNING: {CPPE_DIR} not found -- building without Construction-PPE")

    sn = Path(a.site_negatives)
    if sn.exists():
        new_records.extend([("site_negatives", r)
                            for r in iter_site_negatives(sn, set())])
    else:
        print(f"WARNING: {sn} missing -- building without the "
              f"site negatives")

    if new_records and a.leak_hamming > 0:
        holdout = [p for f in ("val", "test") for p in src_imgs[f].values()]
        print(f"leakage gate: {len(new_records):,} new train images against "
              f"{len(holdout):,} held-out images, dHash <= {a.leak_hamming} ...",
              flush=True)
        dropped = leakage_filter([r[1][1] for r in new_records], holdout,
                                 a.leak_hamming, leak_log,
                                 cache=Path(a.out_root) / "holdout_dhash.npz")
        if dropped:
            new_records = [r for r in new_records if str(r[1][1]) not in dropped]
        print(f"  {len(dropped):,} dropped as duplicates of held-out images")
        stats["new_images_dropped_as_leakage"] = len(dropped)

    for kind, (uid, ip, lines, tgts, vals, rv) in new_records:
        emit(uid, "train", lines, tgts, vals)
        link_image(ip, out_root / "images" / "train" / f"{uid}{ip.suffix}", link_mode)
        new_valid[uid] = rv
        stats[f"new_{kind}_images"] += 1
        stats[f"new_{kind}_boxes"] += len(lines)
        for c, _ in lines:
            vest_by_src[kind][f"region_{NEW_REGIONS[c]}"] += 1
        for t, v in zip(tgts, vals):
            for it in ITEMS:
                if v[it_ix[it]] > 0:
                    vest_by_src[kind][f"{it}_{int(t[it_ix[it]])}"] += 1

    # =======================================================================
    # 3. sidecar, validity, yaml, manifest
    # =======================================================================
    T = np.array(n_tgt, np.float32) if n_tgt else np.zeros((0, 5), np.float32)
    V = np.array(n_val, np.float32) if n_val else np.zeros((0, 5), np.float32)
    R = np.array(n_reg, np.int64)
    # The uid dtype is SIZED, not guessed. The earlier "<U40" fitted the corpus exactly;
    # `ultralytics_construction_ppe__train_<stem>` is 36 chars before the stem, so
    # a fixed width would truncate silently -- and both SidecarView and
    # ValidityView key on str(uid), so a truncated key is a permanent lookup miss
    # that fails OPEN. No error, just a class quietly losing supervision.
    UW = f"<U{max((len(u) for u in n_uid), default=1)}"
    np.savez_compressed(out_root / "items.npz",
                        uid=np.array(n_uid, dtype=UW),
                        offset=np.array(n_off, np.int64),
                        target=T, valid=V, region=R,
                        items=np.array(ITEMS), regions=np.array(NEW_REGIONS))

    # region validity: the corpus rows, plus the new sources' own rows.
    # Written INTO the dataset dir so the root stays self-contained and so a
    # stale copy cannot be picked up from data/b8/.
    base = Path(a.validity)
    vmap: dict[str, list] = {}
    if base.exists():
        zb = np.load(base, allow_pickle=False)
        for u, row in zip(zb["uid"], zb["valid"]):
            vmap[str(u)] = [int(x) for x in row]
    else:
        print(f"WARNING: {base} missing. "
              f"Every corpus image will fail OPEN and the validity mask will be inert.")
    vmap.update(new_valid)
    missing = [u for u in n_uid if u not in vmap]
    if missing:
        print(f"WARNING: {len(missing):,} images have no validity row "
              f"(e.g. {missing[0]}); they fail open")
    vu = [u for u in n_uid if u in vmap]
    np.savez_compressed(out_root / "region_valid.npz",
                        uid=np.array(vu, dtype=UW),
                        valid=np.array([vmap[u] for u in vu], np.uint8))

    known = {it: int((V[:, it_ix[it]] > 0).sum()) for it in ITEMS}
    pos = {it: int(((V[:, it_ix[it]] > 0) & (T[:, it_ix[it]] > 0.5)).sum()) for it in ITEMS}
    neg = {it: known[it] - pos[it] for it in ITEMS}
    # neg/pos over KNOWN, clipped -- same scheme as the four-region model
    pw = {it: float(np.clip(neg[it] / max(pos[it], 1), 0.1, 10.0)) for it in ITEMS}

    names = {i: n for i, n in enumerate(NEW_REGIONS + ITEMS)}
    (out_root / "data.yaml").write_text(
        # `path` is THIS directory, not the detection dataset. Ultralytics maps
        # images -> labels by string substitution, so pointing at data/det would
        # silently load the old 4-class labels. See the module docstring.
        f"path: {out_root.resolve().as_posix()}\ntrain: images/train\n"
        f"val: images/val\ntest: images/test\nnames:\n"
        + "".join(f"  {i}: {n}\n" for i, n in names.items())
        + f"nc: {len(names)}\n")

    manifest = {
        "tag": a.tag, "det_dataset": det.name, "det_path": str(det),
        "dataset_root": str(out_root.resolve()),
        "n_images": len(n_uid), "n_boxes": int(len(R)),
        "images_per_fold": dict(fold_count),
        "image_link_mode": dict(link_mode),
        "regions": NEW_REGIONS, "items": ITEMS,
        "region_items": REGION_ITEMS,
        "per_region_boxes": dict(region_count),
        "known_per_item": known, "positive_per_item": pos, "negative_per_item": neg,
        "item_pos_weight": pw,
        "item_pos_weight_scheme": "neg/pos over KNOWN boxes, clipped [0.1, 10]",
        "region_class_weights": None,
        "region_class_weight_note":
            "disabled for the final model. The 1.871x torso weight did not move torso "
            "(0.230 vs the baseline's 0.252) and torso no longer exists.",
        "dense_vest_sources": sorted(DENSE_VEST),
        "containment_threshold": a.contain,
        "orphan_policy": a.orphan_policy,
        "head_merge_iou": a.head_merge_iou,
        "new_sources": {
            "ultralytics_construction_ppe": {
                "included": bool(not a.no_construction_ppe and CPPE_DIR.exists()),
                "fold": "train",
                "head_transforms": {k: list(v) for k, v in CPPE_HEAD_TF.items()},
                "transform_method":
                    "fitted through the shared `person` reference against 34,212 "
                    "corpus person/head pairs; verified by re-measurement",
                "none_is_vest_negative":
                    "measured: vest and none are mutually exclusive on 95.8% of "
                    "person boxes and share their geometry",
            },
            "site_negatives": {"included": sn.exists(), "fold": "train"},
            "roboflow_hand_and_glove": {
                "included": False,
                "reason": "4.9x framing mismatch (median hand 0.352 of frame vs "
                          "corpus 46 px @640); 1,086 of 20,049 images survive the "
                          "<0.15 filter against a pre-committed 2,000 floor",
            },
            "roboflow_gloves_and_bare_hands": {
                "included": False,
                "reason": "classes are gloverotation / paper / surgical-gloves",
            },
        },
        "leakage_gate": {"hamming": a.leak_hamming,
                         "dropped": len(leak_log), "matches": leak_log[:50]},
        "stats": dict(stats),
        "vest_by_source": {k: dict(v) for k, v in vest_by_src.items()},
    }
    (out_root / "manifest.json").write_text(json.dumps(manifest, indent=2))

    print(f"\n=== Fused dataset: {out_root} ===")
    print(f"images {len(n_uid):,}   boxes {len(R):,}")
    print("folds:  " + ", ".join(f"{k} {v:,}" for k, v in sorted(fold_count.items())))
    print("images: " + ", ".join(f"{k} {v:,}" for k, v in sorted(link_mode.items())))
    print("regions:", ", ".join(f"{k} {v:,}" for k, v in region_count.items()))
    print(f"\n{'item':16s}{'known':>10s}{'pos':>10s}{'neg':>10s}{'pos_weight':>12s}"
          f"{'prevalence':>12s}{'always-yes F1':>15s}")
    for it in ITEMS:
        prev = pos[it] / max(known[it], 1)
        floor = 2 * prev / (1 + prev) if prev else 0.0
        print(f"{it:16s}{known[it]:10,}{pos[it]:10,}{neg[it]:10,}{pw[it]:12.2f}"
              f"{prev:12.3f}{floor:15.3f}")
    print(f"\npersons: human {stats['persons_human']:,} + pseudo "
          f"{stats['persons_pseudo']:,} = {region_count['person']:,}")
    print(f"vest negatives from the dense-vest rule: "
          f"{stats['vest_neg_from_dense_rule']:,}")
    print(f"duplicate head boxes merged at IoU {a.head_merge_iou}: "
          f"{stats['head_boxes_merged']:,}  (expected ~300; cppe5 should dominate)")
    if stats["new_construction_ppe_images"]:
        print(f"\nConstruction-PPE: {stats['new_construction_ppe_images']:,} "
              f"images, {stats['new_construction_ppe_boxes']:,} boxes (train)")
    if stats["new_site_negatives_images"]:
        print(f"site negatives    : {stats['new_site_negatives_images']:,} "
              f"images (train, empty labels, all-class valid)")
    if stats["new_images_dropped_as_leakage"]:
        print(f"leakage gate dropped {stats['new_images_dropped_as_leakage']:,} "
              f"new images duplicating a val/test image")
    if stats["orphan_torso_with_vest_label"]:
        print(f"\nORPHAN torso boxes carrying a vest label: "
              f"{stats['orphan_torso_with_vest_label']:,} "
              f"(vest=1 {stats['orphan_vest_1']:,}, vest=0 {stats['orphan_vest_0']:,})")
        print(f"  policy '{a.orphan_policy}' -- "
              + ("labels lost" if a.orphan_policy == "drop"
                 else f"{stats['persons_from_orphan_torso']:,} person boxes synthesised"))
    print(f"\nwrote {out_root}/images, labels, items.npz, region_valid.npz, "
          f"data.yaml, manifest.json")
    print(f"\nNEXT: --validity now defaults to {out_root}/region_valid.npz for "
          f"training -- the file in data/b8/ covers the corpus only.")


if __name__ == "__main__":
    main()
