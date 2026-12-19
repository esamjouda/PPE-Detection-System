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
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from ppe.assemble import REPO
from ppe.labels import HEADS, UNKNOWN, build_target, masked_bce
from ppe.metrics import (
    best_f1_threshold, bootstrap_f1_ci, prf, recall_constrained_threshold,
)

FOLDS = ["train", "val", "test"]


def cls_cfg() -> dict:
    return yaml.safe_load((REPO / "configs" / "cls.yaml").read_text(encoding="utf-8"))


def latest_crops() -> Path:
    root = REPO / "data" / "cls"
    cands = [p for p in root.iterdir() if (p / "manifest.json").exists()]
    if not cands:
        raise SystemExit("no crop cache built -- run build_crops first")
    return max(cands, key=lambda p: (p / "manifest.json").stat().st_mtime)


def check_label_hash(root: Path) -> None:
    """Refuse to train against labels that no longer match the config.

    The crop cache is keyed on the parameters that decide its PIXELS, so a
    label-only config change (the glasses relabel) does not invalidate the directory. That
    saves a pointless 355k-crop rebuild, but it removes the cache key's protection
    unless the labels are checked separately -- and training on stale labels
    produces a plausible-looking model with no symptom anywhere.
    """
    from ppe.assemble import load_configs
    from ppe.build_crops import label_config_hash

    _, regions_cfg = load_configs()
    want = label_config_hash(regions_cfg)
    have = json.loads((root / "manifest.json").read_text()).get("label_config_hash")
    if have != want:
        raise SystemExit(
            f"crop labels are stale: cache has {have}, config wants {want}.\n"
            f"  run:  python -m ppe.relabel_crops     (rewrites labels, keeps pixels)\n"
            f"  or:   python -m ppe.build_crops --force   (full rebuild)")


def _fmt(seconds: float) -> str:
    h, rem = divmod(int(seconds), 3600)
    m, s = divmod(rem, 60)
    return f"{h}h {m:02d}m" if h else f"{m}m {s:02d}s"


# ------------------------------------------------------------------- dataset
class CropDataset(Dataset):
    """Reads from the packed uint8 memmap when one exists, else from the JPEGs.

    Both paths return identical pixels; the memmap only removes 355k JPEG decodes
    per epoch, which is what the classifier was actually spending its time on.
    """

    def __init__(self, root: Path, rows, region: str, train: bool, cfg,
                 packed_path: Path | None = None):
        self.root = root
        self.rows = rows
        self.region = region
        self.train = train
        self.names = HEADS[region]
        # Only the PATH is stored. Windows starts dataloader workers with spawn,
        # which pickles the dataset -- holding an open memmap here would try to
        # ship 7.9 GB down a pipe to every worker. Each worker opens it itself.
        self.packed_path = packed_path
        self._packed = None
        aug = cfg["train"]["augment"]
        self.hflip = aug["hflip"] if train else 0.0
        self.cj = aug["color_jitter"] if train else 0.0
        self.erase = aug["random_erasing"] if train else 0.0
        # timm's mobilenetv3 default normalisation
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        if self.packed_path is not None:
            if self._packed is None:
                self._packed = np.load(self.packed_path, mmap_mode="r")
            img = np.asarray(self._packed[r["_pack_index"]])
        else:
            img = cv2.imread(str(self.root / r["path"]))
            if img is None:
                img = np.zeros((128, 128, 3), np.uint8)
            img = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        rng = np.random

        if self.hflip and rng.rand() < self.hflip:
            img = img[:, ::-1]
        x = img.astype(np.float32) / 255.0
        if self.cj:
            # brightness / contrast / saturation, one draw each
            x = x * (1.0 + rng.uniform(-self.cj, self.cj))
            m = x.mean()
            x = (x - m) * (1.0 + rng.uniform(-self.cj, self.cj)) + m
            g = x.mean(axis=2, keepdims=True)
            x = g + (x - g) * (1.0 + rng.uniform(-self.cj, self.cj))
            x = np.clip(x, 0.0, 1.0)
        x = (x - self.mean) / self.std
        x = np.ascontiguousarray(x.transpose(2, 0, 1))
        if self.erase and rng.rand() < self.erase:
            h, w = x.shape[1:]
            eh, ew = rng.randint(h // 8, h // 3), rng.randint(w // 8, w // 3)
            y0, x0 = rng.randint(0, h - eh), rng.randint(0, w - ew)
            x[:, y0:y0 + eh, x0:x0 + ew] = rng.randn(3, eh, ew).astype(np.float32)

        target, valid = build_target(self.region, r.get("items") or {}, r["is_region"])
        return (torch.from_numpy(x), torch.from_numpy(target),
                torch.from_numpy(valid))


def load_rows(root: Path, region: str):
    """Rows per fold, tagged with their index into the packed array.

    The packing order is the crops.json order filtered to this region, so the tag
    has to be assigned before the fold split -- getting this wrong would silently
    train on mismatched image/label pairs, which no metric would reveal.
    """
    rows = json.loads((root / "crops.json").read_text())
    out = defaultdict(list)
    k = 0
    for r in rows:
        if r["region"] != region or not r.get("path"):
            continue
        r["_pack_index"] = k
        k += 1
        out[r["fold"]].append(r)
    return out


def open_packed(root: Path, region: str):
    p = root / f"packed_{region}.npy"
    meta = root / f"packed_{region}.json"
    if not (p.exists() and meta.exists()):
        return None, 0
    m = json.loads(meta.read_text())
    return np.load(p, mmap_mode="r"), m["n"]


# --------------------------------------------------------------------- model
def build_model(region: str, cfg):
    import timm
    n = len(HEADS[region])
    return timm.create_model(cfg["model"]["backbone"],
                             pretrained=cfg["model"]["pretrained"],
                             num_classes=n)


def gate_pos_weight(rows, region: str, device) -> torch.Tensor:
    """pos_weight for the gate dimension only.

    `is_torso` was measured at 14.57:1 negative-heavy and `is_head` at 0.47:1
    positive-heavy. Rebuilding the cache to fix that would change the crop
    distribution for every other label too; scaling the loss corrects the gate in
    isolation. Item dimensions keep weight 1 -- their imbalance is a property of
    the world (most heads are unmasked) and is not something to undo.
    """
    n = len(HEADS[region])
    pos = sum(1 for r in rows if r["is_region"])
    neg = len(rows) - pos
    w = torch.ones(n, dtype=torch.float32)
    if pos:
        w[0] = max(neg / pos, 1e-3)
    return w.to(device)


# ------------------------------------------------------------------ evaluate
@torch.no_grad()
def predict(model, loader, device, names):
    model.eval()
    S, T, V = [], [], []
    for x, t, v in loader:
        x = x.to(device, non_blocking=True)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(x)
        S.append(torch.sigmoid(logits.float()).cpu().numpy())
        T.append(t.numpy())
        V.append(v.numpy())
    return np.concatenate(S), np.concatenate(T), np.concatenate(V)


def select_thresholds(scores, targets, valid, names, cfg) -> dict:
    """Gate on a recall floor, items on F1. See ppe/metrics.py for why."""
    out = {}
    gate_recall = cfg["thresholds"]["gate_min_recall"]
    for i, n in enumerate(names):
        m = valid[:, i] > 0
        y, s = targets[m, i].astype(int), scores[m, i]
        if i == 0:
            r = recall_constrained_threshold(y, s, gate_recall)
            r["objective"] = f"recall >= {gate_recall}"
        else:
            t, f = best_f1_threshold(y, s)
            p, rec, _ = prf(y, (s >= t).astype(int))
            r = {"threshold": t, "f1": f, "precision": p, "recall": rec,
                 "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum()),
                 "objective": "max F1"}
        out[n] = r
    return out


def gate_by_negative_kind(scores, targets, valid, names, threshold, rows) -> dict:
    """False-accept rate at the deployed gate threshold, split by negative type.

    This is the measurement of how optimistic the original gates were. `cross_region`
    and `background` negatives are synthetic -- a hand crop, a patch of sky. A
    `hard` negative is a real detector false positive: a region the detector
    thought was a head. The gap between the two rates is what the synthetic
    negatives were hiding.
    """
    out = {}
    m = valid[:, 0] > 0
    y = targets[m, 0].astype(int)
    s = scores[m, 0]
    sub = [r for r, k in zip(rows, m) if k]
    neg = y == 0
    for kind in ("cross_region", "background", "hard", "cross_class", "gt_cross"):
        idx = np.array([i for i, r in enumerate(sub)
                        if neg[i] and r.get("neg_kind") == kind], dtype=int)
        if not len(idx):
            continue
        out[kind] = {"n": int(len(idx)),
                     "false_accept_rate": float(np.mean(s[idx] >= threshold))}
    syn = np.array([i for i, r in enumerate(sub)
                    if neg[i] and r.get("neg_kind") in ("cross_region", "background")],
                   dtype=int)
    hard = np.array([i for i, r in enumerate(sub)
                     if neg[i] and r.get("neg_kind") == "hard"], dtype=int)
    # `gt_cross` and `cross_class` are the only pools that are guaranteed clean:
    # both come from a box the annotator drew for a DIFFERENT region, so they are
    # true negatives whatever else the image failed to label. The audit put the
    # `hard` pool at 78% real objects, so its rate is not a false-accept rate.
    clean = np.array([i for i, r in enumerate(sub)
                      if neg[i] and r.get("neg_kind") in ("gt_cross", "cross_class")],
                     dtype=int)
    if len(syn) and len(hard):
        a = float(np.mean(s[syn] >= threshold))
        b = float(np.mean(s[hard] >= threshold))
        out["synthetic_vs_hard"] = {"synthetic": a, "hard": b,
                                    "ratio": b / max(a, 1e-9)}
    if len(clean):
        out["clean_far"] = {"n": int(len(clean)),
                            "false_accept_rate": float(np.mean(s[clean] >= threshold))}
    return out


def score_split(scores, targets, valid, names, thresholds, ci_for=()) -> dict:
    out = {}
    for i, n in enumerate(names):
        m = valid[:, i] > 0
        y = targets[m, i].astype(int)
        pred = (scores[m, i] >= thresholds[n]["threshold"]).astype(int)
        p, r, f = prf(y, pred)
        e = {"precision": p, "recall": r, "f1": f,
             "n_pos": int((y == 1).sum()), "n_neg": int((y == 0).sum()),
             "n_valid": int(m.sum()), "threshold": thresholds[n]["threshold"]}
        if i == 0:
            neg = y == 0
            e["false_accept_rate"] = float(np.mean(pred[neg])) if neg.any() else float("nan")
        if n in ci_for or i == 0 or True:
            lo, hi = bootstrap_f1_ci(y, pred)
            e["f1_ci95"] = [lo, hi]
        out[n] = e
    return out


# --------------------------------------------------------------------- train
def run(region: str, args) -> dict:
    cfg = cls_cfg()
    tcfg = cfg["train"]
    root = latest_crops()
    check_label_hash(root)
    names = HEADS[region]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(tcfg["seed"])
    np.random.seed(tcfg["seed"])

    rows = load_rows(root, region)
    drop = set(getattr(args, "exclude_sources", None) or [])
    if drop:
        n0 = len(rows["train"])
        rows["train"] = [r for r in rows["train"] if r.get("source") not in drop]
        print(f"  parity: dropped {n0 - len(rows['train']):,} TRAIN crops from "
              f"{sorted(drop)}; val/test unchanged")
    if getattr(args, "no_hard_negatives", False):
        n_before = len(rows["train"])
        rows["train"] = [r for r in rows["train"] if r.get("neg_kind") != "hard"]
        print(f"  control: dropped {n_before - len(rows['train']):,} mined "
              f"negatives from TRAIN; val/test keep theirs")
    print(f"\n{'=' * 78}\n== {region}_cls   crops: " +
          "  ".join(f"{f}={len(rows[f]):,}" for f in FOLDS) + f"\n{'=' * 78}")

    packed, n_packed = open_packed(root, region)
    if packed is None and not args.no_pack:
        from ppe.pack_crops import pack
        print("  no packed cache -- building one (decode once, not 30 times)")
        pack(root, region, cfg["crops"]["input_size"], args.workers or 10)
        packed, n_packed = open_packed(root, region)
    total = sum(len(rows[f]) for f in FOLDS)
    if packed is not None and n_packed != total:
        print(f"  packed array has {n_packed:,} rows but crops.json has "
              f"{total:,} -- ignoring it and reading JPEGs")
        packed = None
    packed_path = None
    if packed is not None:
        packed_path = root / f"packed_{region}.npy"
        print(f"  packed cache: {packed.shape[0]:,} crops, "
              f"{packed.nbytes / 2**30:.2f} GB memmapped")
        del packed
    ds = {f: CropDataset(root, rows[f], region, f == "train", cfg, packed_path)
          for f in FOLDS}
    # Decision 2: the mask domain reweighting lives in the sampler, so the web
    # data is down-weighted rather than discarded.
    w = np.array([float(r.get("weight", 1.0)) for r in rows["train"]], np.float64)
    sampler = None
    if region == "head" and not np.allclose(w, w[0]):
        sampler = WeightedRandomSampler(torch.from_numpy(w), len(w), replacement=True)
        print(f"  weighted sampler active (mask domain): "
              f"{int((w < 1.0).sum()):,} crops at weight {w.min():.3f}")

    dl = {
        "train": DataLoader(ds["train"], batch_size=tcfg["batch_size"],
                            shuffle=sampler is None, sampler=sampler,
                            num_workers=args.workers, pin_memory=True,
                            drop_last=True, persistent_workers=args.workers > 0),
        **{f: DataLoader(ds[f], batch_size=tcfg["batch_size"] * 2, shuffle=False,
                         num_workers=args.workers, pin_memory=True,
                         persistent_workers=args.workers > 0) for f in ("val", "test")},
    }

    model = build_model(region, cfg).to(device).to(memory_format=torch.channels_last)
    pw = gate_pos_weight(rows["train"], region, device)
    print(f"  gate pos_weight[{names[0]}] = {pw[0].item():.3f}")
    opt = torch.optim.AdamW(model.parameters(), lr=tcfg["lr"],
                            weight_decay=tcfg["weight_decay"])
    epochs = args.epochs or tcfg["epochs"]
    steps = len(dl["train"])
    warm = tcfg["warmup_epochs"] * steps
    total = epochs * steps

    def lr_at(step):
        if step < warm:
            return step / max(warm, 1)
        p = (step - warm) / max(total - warm, 1)
        return 0.5 * (1 + np.cos(np.pi * min(p, 1.0)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_at)

    # ---- timing estimate before committing ----------------------------
    # Windows starts dataloader workers with spawn, which costs 10-15s. Timing
    # from step 0 charges that to every epoch and inflated the first estimate by
    # roughly 3x, so the warmup steps are discarded.
    warmup, probe = 25, 100
    t0 = None
    model.train()
    for i, (x, t, v) in enumerate(dl["train"]):
        if i >= warmup + probe:
            break
        x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
        t, v = t.to(device), v.to(device)
        with torch.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            loss = masked_bce(model(x), t, v, pos_weight=pw)
        loss.backward()
        opt.step()
        opt.zero_grad(set_to_none=True)
        if i == warmup - 1:
            torch.cuda.synchronize() if device.type == "cuda" else None
            t0 = time.perf_counter()
    torch.cuda.synchronize() if device.type == "cuda" else None
    probe_s = time.perf_counter() - (t0 or time.perf_counter())
    n_timed = max(min(steps, warmup + probe) - warmup, 1)
    per_epoch = probe_s / n_timed * steps
    print(f"  probe: {n_timed} steps in {probe_s:.1f}s "
          f"({n_timed * tcfg['batch_size'] / probe_s:.0f} img/s) -> "
          f"~{per_epoch:.0f}s/epoch, PROJECTED {epochs} epochs: "
          f"{_fmt(per_epoch * epochs)}")
    if args.trial_only:
        return {"region": region, "projected_seconds": per_epoch * epochs}

    best_score, best_state, bad = -1.0, None, 0
    hist = []
    for ep in range(epochs):
        model.train()
        te = time.perf_counter()
        tot, nb = 0.0, 0
        for x, t, v in dl["train"]:
            x = x.to(device, non_blocking=True).to(memory_format=torch.channels_last)
            t, v = t.to(device), v.to(device)
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=device.type == "cuda"):
                loss = masked_bce(model(x), t, v, pos_weight=pw)
            loss.backward()
            opt.step()
            opt.zero_grad(set_to_none=True)
            sched.step()
            tot += float(loss.detach())
            nb += 1

        S, T, V = predict(model, dl["val"], device, names)
        # Selection metric: the SMALLEST margin any item has to its own gate.
        #
        # A plain mean over items is dominated by whichever labels are easy --
        # helmet and mask converge in ~5 epochs and then sit still, so the mean
        # goes flat while eye_protection is still climbing, and patience fires on
        # an item that has already finished. The first head_cls run stopped at
        # epoch 13 holding epoch 7's weights (0.916) when 30 epochs reached 0.935.
        # Scoring the worst margin makes the binding constraint drive selection,
        # which is the same thing the gates ask.
        g = cfg["gates"]
        fs, margins = [], []
        for i, n in enumerate(names[1:], start=1):
            m = V[:, i] > 0
            f = prf(T[m, i].astype(int), (S[m, i] >= 0.5).astype(int))[2]
            fs.append(f)
            target = g["eye_protection_f1"] if n == "eye_protection" else g["per_label_f1"]
            margins.append(f - target)
        gm = V[:, 0] > 0
        gate = recall_constrained_threshold(
            T[gm, 0].astype(int), S[gm, 0], cfg["thresholds"]["gate_min_recall"])
        sel = float(min(margins)) if margins else gate.get("f1", 0.0)
        hist.append({"epoch": ep + 1, "loss": tot / max(nb, 1),
                     "val_worst_margin": sel,
                     "val_item_f1": float(np.mean(fs)) if fs else None,
                     "val_per_item": {n: fs[i] for i, n in enumerate(names[1:])},
                     "gate_precision": gate.get("precision")})
        print(f"  epoch {ep + 1:>3}/{epochs}  loss {tot / max(nb, 1):.4f}  "
              f"margin {sel:+.4f}  mean item-F1 "
              f"{(np.mean(fs) if fs else 0):.4f}  gate P "
              f"{gate.get('precision', 0):.3f}  ("
              + " ".join(f"{n[:3]}={fs[i]:.3f}" for i, n in enumerate(names[1:]))
              + f") ({time.perf_counter() - te:.0f}s)")
        if sel > best_score + 1e-5:
            best_score, bad = sel, 0
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        else:
            bad += 1
            if bad >= tcfg.get("patience", 6):
                print(f"  early stop at epoch {ep + 1}")
                break

    if best_state:
        model.load_state_dict(best_state)

    # ---- thresholds on val, adjudication on test ----------------------
    Sv, Tv, Vv = predict(model, dl["val"], device, names)
    thresholds = select_thresholds(Sv, Tv, Vv, names, cfg)
    res = {
        "region": region, "crops_root": root.name, "epochs_run": len(hist),
        "history": hist, "thresholds": thresholds,
        "val": score_split(Sv, Tv, Vv, names, thresholds),
    }
    St, Tt, Vt = predict(model, dl["test"], device, names)
    res["test"] = score_split(St, Tt, Vt, names, thresholds)
    gt = thresholds[names[0]]["threshold"]
    res["gate_by_negative_kind"] = {
        "val": gate_by_negative_kind(Sv, Tv, Vv, names, gt, rows["val"]),
        "test": gate_by_negative_kind(St, Tt, Vt, names, gt, rows["test"]),
    }

    tag = getattr(args, "tag", None)
    out = REPO / "runs" / "cls" / (f"{region}_{tag}" if tag else region)
    out.mkdir(parents=True, exist_ok=True)
    torch.save({"state_dict": model.state_dict(), "region": region,
                "names": names, "thresholds": thresholds,
                "backbone": cfg["model"]["backbone"],
                "input_size": cfg["crops"]["input_size"],
                "padding": cfg["crops"]["padding"]}, out / "best.pt")
    (out / "results.json").write_text(json.dumps(res, indent=2), encoding="utf-8")
    report(res, cfg)
    return res


def report(res: dict, cfg) -> None:
    region = res["region"]
    names = HEADS[region]
    g = cfg["gates"]
    print(f"\n--- {region}_cls results "
          f"(thresholds chosen on val, adjudicated on test)")
    print(f"  {'label':<17}{'split':<7}{'thr':>7}{'P':>8}{'R':>8}{'F1':>8}"
          f"{'F1 95% CI':>18}{'n+':>8}{'n-':>9}")
    for i, n in enumerate(names):
        for split in ("val", "test"):
            e = res[split][n]
            lo, hi = e.get("f1_ci95", [float('nan')] * 2)
            print(f"  {n if split == 'val' else '':<17}{split:<7}"
                  f"{e['threshold']:>7.3f}{e['precision']:>8.3f}{e['recall']:>8.3f}"
                  f"{e['f1']:>8.3f}{f'[{lo:.3f}, {hi:.3f}]':>18}"
                  f"{e['n_pos']:>8,}{e['n_neg']:>9,}")
        if i == 0:
            far = res["test"][n].get("false_accept_rate")
            t = res["thresholds"][n]
            print(f"  {'':<17}gate objective: {t['objective']}"
                  f"{'' if t.get('achievable', True) else '  (FLOOR NOT REACHABLE)'}"
                  f"   false-accept rate (test) {far:.4f}")

    gbk = (res.get("gate_by_negative_kind") or {}).get("test") or {}
    if gbk:
        print(f"\n  gate false-accept rate by negative type (test, "
              f"threshold {res['thresholds'][names[0]]['threshold']:.3f})")
        print(f"  {'negative type':<20}{'n':>10}{'false-accept':>15}   note")
        notes = {"cross_region": "synthetic", "background": "synthetic",
                 "hard": "~78% real objects (c3 audit) -- NOT a false-accept rate",
                 "cross_class": "clean: landed on another region's GT box",
                 "gt_cross": "clean: IS another region's annotated box"}
        for kind in ("cross_region", "background", "hard", "cross_class", "gt_cross"):
            e = gbk.get(kind)
            if e:
                print(f"  {kind:<20}{e['n']:>10,}{e['false_accept_rate']:>15.4f}"
                      f"   {notes.get(kind, '')}")
        cl = gbk.get("clean_far")
        if cl:
            print(f"  -> FALSE-ACCEPT RATE ON CLEAN NEGATIVES: "
                  f"{cl['false_accept_rate']:.4f}  (n={cl['n']:,})")
            print(f"     This is the honest number. The `hard` row is not, and "
                  f"the original evaluation used that row.")
    else:
        print("\n  gate metrics are OPTIMISTIC. The negatives here are cross-region "
              "crops and\n  random background patches; a real detector false "
              "positive is a region that\n  LOOKS like the target. The gates are "
              "not calibrated until hard-negative\n  mining runs against detector "
              "output (deferred).")

    print(f"\n  gate check (per-label F1 >= {g['per_label_f1']}):")
    for i, n in enumerate(names[1:], start=1):
        thr = g["eye_protection_f1"] if n == "eye_protection" else g["per_label_f1"]
        e = res["test"][n]
        lo, hi = e.get("f1_ci95", [float("nan")] * 2)
        if lo <= thr <= hi:
            verdict = f"CI STRADDLES {thr:.2f} -- undecided"
        elif e["f1"] >= thr:
            verdict = "PASS"
        else:
            verdict = "FAIL"
        print(f"    {n:<18}test F1 {e['f1']:.3f}  CI [{lo:.3f}, {hi:.3f}]  "
              f"vs {thr:.2f}  -> {verdict}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("region", choices=list(HEADS) + ["all"])
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--workers", type=int, default=None)
    ap.add_argument("--trial-only", action="store_true")
    ap.add_argument("--no-pack", action="store_true",
                    help="read JPEGs directly instead of the packed memmap")
    ap.add_argument("--no-hard-negatives", action="store_true",
                    help="control for hard-negative mining: drop mined negatives from TRAIN "
                         "while keeping them in val/test, so the with/without "
                         "comparison is made on identical evaluation data")
    ap.add_argument("--tag", default=None,
                    help="write results under runs/cls/<region>_<tag> instead of "
                         "overwriting the deployed model")
    ap.add_argument("--exclude-sources", nargs="+", default=None,
                    help="drop these sources from TRAIN only (parity run: "
                         "facemask_7553 is classification-only data the "
                         "single-stage baseline structurally cannot consume, so "
                         "the architecture comparison needs a run without it)")
    args = ap.parse_args()
    if args.workers is None:
        args.workers = cls_cfg()["train"]["workers"]

    regions = list(HEADS) if args.region == "all" else [args.region]
    out = {}
    for r in regions:
        out[r] = run(r, args)
    (REPO / "runs" / "cls").mkdir(parents=True, exist_ok=True)
    (REPO / "runs" / "cls" / "summary.json").write_text(
        json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
