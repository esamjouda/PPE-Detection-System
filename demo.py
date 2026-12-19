#!/usr/bin/env python3
"""PPE demo -- Run A vs Run B, live.

Self-contained: does not import the `ppe` package. Everything it needs is here,
in `configs/demo.yaml` and in `weights/`.

    python demo.py                          # interactive menu
    python demo.py --image site.jpg
    python demo.py --camera 0               # live, press q to quit
    python demo.py --camera 0 --model B     # one model, twice the speed
    python demo.py --image site.jpg --mode safety
    python demo.py --image site.jpg --model B --imgsz 1280
    python demo.py --image site.jpg --save out.jpg --json out.json

THE TWO MODELS
--------------
    A   trained at 640.               ~300 FPS.  mAP50 0.717
    B   A, then fine-tuned at 960.    ~160 FPS.  mAP50 0.753

B is better on every class. It also keeps improving at 1280 (0.763) while A gets
WORSE there (0.710) -- A was never trained at that scale. So `--imgsz 1280` is
worth trying with B and is a mistake with A.

THE TWO MODES
-------------
    balanced   (default) most answers right overall.
    safety     leans toward reporting missing gear. Catches more violations,
               and wrongly accuses more compliant workers.

Both are measured, not invented -- see the thresholds in configs/demo.yaml.
Region and item thresholds both change with the mode.

WHAT THE SYSTEM CANNOT DO
-------------------------
It has no "unsure" answer. Every item it looks at gets a yes or a no. And it can
only judge people it finds: it misses about 1 person in 9 and 4 hands in 10, so
gloves in particular are under-reported. End to end it catches roughly 62-89% of
real violations depending on the item.

PORTING NOTE (e.g. to NCNN)
---------------------------
The model emits 8 numbers per anchor: 3 region classes + 5 item attributes. They
are NOT 8 competing classes. A standard YOLO decode argmaxes across all of them,
which lets `helmet` outscore `head` on the same anchor and emit an item as if it
were an object. Correct decode: argmax over channels 0-2 ONLY for the box class
and score, then read channels 3-7 as independent sigmoids AT THAT SAME ANCHOR.
See `Model.forward`, marked THE CONTRACT.
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path
import yaml

import cv2
import numpy as np
import torch

HERE = Path(__file__).resolve().parent
W = HERE / "weights"

REGIONS = ["person", "head", "hand"]
ITEMS = ["helmet", "mask", "eye_protection", "gloves", "vest"]
REGION_ITEMS = {"person": ["vest"],
                "head": ["helmet", "mask", "eye_protection"],
                "hand": ["gloves"]}
# Short, but never ambiguous. "eyes" would read as a body part rather than as
# equipment, so eye protection is shown as "goggles". Nothing here exceeds 7
# characters, which is what keeps two chips inside one person's box width.
SHORT = {"helmet": "helmet", "mask": "mask", "eye_protection": "goggles",
         "gloves": "gloves", "vest": "vest"}

# Load configuration from configs/demo.yaml
with open(HERE / "configs" / "demo.yaml") as f:
    _config = yaml.safe_load(f)

MODELS = _config["MODELS"]
REGION_TH = _config["REGION_TH"]
ITEM_TH = _config["ITEM_TH"]
CONTAIN_TH = _config["CONTAIN_TH"]

OK = (90, 200, 90)          # BGR - compliant
BAD = (60, 60, 235)         # violation
WARN = (60, 190, 245)       # could not check -- NOT the same as compliant
DIM = (150, 150, 150)       # context only, nothing to judge
BANNER = (32, 32, 32)


def letterbox(img, imgsz):
    h0, w0 = img.shape[:2]
    r = min(imgsz / h0, imgsz / w0)
    nh, nw = int(round(h0 * r)), int(round(w0 * r))
    canvas = np.full((imgsz, imgsz, 3), 114, np.uint8)
    top, left = (imgsz - nh) // 2, (imgsz - nw) // 2
    canvas[top:top + nh, left:left + nw] = cv2.resize(
        img, (nw, nh), interpolation=cv2.INTER_LINEAR)
    t = torch.from_numpy(canvas[:, :, ::-1].transpose(2, 0, 1).copy())
    return t.unsqueeze(0).float() / 255.0, top, left, r


def suppress_contained(boxes, ids, scores, th):
    n = len(boxes)
    if n < 2:
        return list(range(n))
    order = sorted(range(n), key=lambda i: -scores[i])
    keep = [True] * n
    for oi, i in enumerate(order):
        if not keep[i]:
            continue
        for j in order[oi + 1:]:
            if not keep[j] or ids[j] != ids[i]:
                continue
            bx, by = boxes[j], boxes[i]
            iw = max(0.0, min(bx[2], by[2]) - max(bx[0], by[0]))
            ih = max(0.0, min(bx[3], by[3]) - max(bx[1], by[1]))
            area = max((bx[2] - bx[0]) * (bx[3] - bx[1]), 1e-9)
            if iw * ih / area >= th:
                keep[j] = False
    return [i for i in range(n) if keep[i]]


class Model:
    def __init__(self, tag, dev, imgsz=None, mode="balanced"):
        from ultralytics import YOLO
        spec = MODELS[tag]
        p = W / spec["file"]
        if not p.exists():
            raise SystemExit(f"missing weights: {p}")
        self.tag = tag
        self.label = spec["label"]
        self.imgsz = imgsz or spec["imgsz"]
        self.mode = mode
        self.dev = dev
        self.m = YOLO(str(p)).model.to(dev).eval().float()
        nc = int(getattr(self.m, "nc", 8))
        self.n_reg = nc - len(ITEMS)
        if self.n_reg != len(REGIONS):
            raise SystemExit(f"{p.name} has nc={nc}, expected {len(REGIONS)}+5")

        # Thresholds come from configs/demo.yaml (loaded at import).
        key = tag
        if tag == "B" and self.imgsz >= 1200:
            key = "B@1280"
        self.region_th = dict(REGION_TH[key][mode])
        self.item_th = dict(ITEM_TH[mode])
        self.th_key = key

    @torch.no_grad()
    def forward(self, img):
        from ultralytics.utils.tal import dist2bbox, make_anchors
        h0, w0 = img.shape[:2]
        x, top, left, ratio = letterbox(img, self.imgsz)
        out = self.m(x.to(self.dev))
        e2e = (("one2one" in out) if isinstance(out, dict) else
               (isinstance(out, (list, tuple)) and len(out) > 1
                and isinstance(out[1], dict) and "one2one" in out[1]))

        # ---- THE CONTRACT ------------------------------------------------
        # Whatever the head, the region is the argmax over channels 0..2 ONLY,
        # and the item attributes are read from THAT SAME anchor.
        if e2e:
            # YOLO26 / YOLOv10: dual-branch, already de-duplicated, no NMS.
            branch = out[1]["one2one"] if isinstance(out, tuple) else out["one2one"]
            ap, st = make_anchors(branch["feats"], self.m.model[-1].stride, 0.5)
            d = branch["boxes"][0].T.unsqueeze(0)      # LTRB in STRIDE UNITS
            xyxy = dist2bbox(d, ap.unsqueeze(0), xywh=False)[0] * st
            s = branch["scores"][0].sigmoid()
            conf, rid = s[:self.n_reg].max(0)
            items = s[self.n_reg:].T
        else:
            # YOLOv8 / v11 / v12: one tensor (1, 4+nc, A), xywh in letterbox
            # pixels, scores ALREADY sigmoided, and NMS still required.
            y = (out[0] if isinstance(out, (list, tuple)) else out)[0]
            cx, cy, bw, bh = y[:4]
            xyxy = torch.stack([cx - bw / 2, cy - bh / 2,
                                cx + bw / 2, cy + bh / 2], 1)
            s = y[4:]
            conf, rid = s[:self.n_reg].max(0)
            items = s[self.n_reg:].T
            k = torch.nonzero(conf >= min(self.region_th.values())).flatten()
            if k.numel():
                from torchvision.ops import batched_nms
                # per region class -- ultralytics' own NMS argmaxes across all 8
                # channels and would let an item outscore a region
                k = k[batched_nms(xyxy[k], conf[k], rid[k], 0.7)]
            xyxy, conf, rid, items = xyxy[k], conf[k], rid[k], items[k]
        # ------------------------------------------------------------------

        keep = torch.nonzero(conf >= min(self.region_th.values())).flatten()
        b = xyxy[keep].clone()
        b[:, [0, 2]] -= left
        b[:, [1, 3]] -= top
        b /= ratio
        b[:, [0, 2]] = b[:, [0, 2]].clamp(0, w0)
        b[:, [1, 3]] = b[:, [1, 3]].clamp(0, h0)
        b, rid = b.cpu().numpy(), rid[keep].cpu().numpy()
        conf, items = conf[keep].cpu().numpy(), items[keep].cpu().numpy()

        sel = [i for i in range(len(b))
               if conf[i] >= self.region_th[REGIONS[int(rid[i])]]]
        b, rid, conf, items = b[sel], rid[sel], conf[sel], items[sel]
        k = suppress_contained(b.tolist(), rid.tolist(), conf.tolist(), CONTAIN_TH)

        dets = []
        for i in k:
            region = REGIONS[int(rid[i])]
            worn = {it: {"worn": bool(items[i][ITEMS.index(it)] >= self.item_th[it]),
                         "p": round(float(items[i][ITEMS.index(it)]), 3)}
                    for it in REGION_ITEMS[region]}
            dets.append({"region": region, "conf": round(float(conf[i]), 3),
                         "box": [round(float(v), 1) for v in b[i]],
                         "items": worn})
        return dets


# ---------------------------------------------------------------- rendering
CARD_BG = (28, 28, 28)
CARD_FG = (238, 238, 238)
F = cv2.FONT_HERSHEY_SIMPLEX


def _overlaps(a, b):
    return not (a[2] <= b[0] or b[2] <= a[0] or a[3] <= b[1] or b[3] <= a[1])


def _contain(inner, outer):
    """Fraction of `inner` that lies inside `outer`."""
    iw = max(0.0, min(inner[2], outer[2]) - max(inner[0], outer[0]))
    ih = max(0.0, min(inner[3], outer[3]) - max(inner[1], outer[1]))
    a = max((inner[2] - inner[0]) * (inner[3] - inner[1]), 1e-9)
    return iw * ih / a


def group_by_person(dets, th=0.55):
    """Attach each head/hand to the person containing it.

    One caption per worker instead of one per body part. A head box and a hand
    box are not separate findings -- they are two things known about the same
    person -- and labelling them separately is what turned a five-worker photo
    into fifteen overlapping captions.
    """
    people = [d for d in dets if d["region"] == "person"]
    parts = [d for d in dets if d["region"] != "person"]
    groups = [{"person": p, "parts": [], "box": p["box"]} for p in people]
    loose = []
    for q in parts:
        best, bi = th, -1
        for k, g in enumerate(groups):
            c = _contain(q["box"], g["person"]["box"])
            if c > best:
                best, bi = c, k
        if bi < 0:
            loose.append(q)
        else:
            groups[bi]["parts"].append(q)
    for q in loose:                       # a head with no person around it
        groups.append({"person": None, "parts": [q], "box": q["box"]})
    return groups


def verdict(group):
    """-> (worn, missing, unchecked) for one worker.

    THE THIRD LIST IS NOT OPTIONAL. An item can only be judged if the body part
    it lives on was detected: helmet/mask/goggles need a head, gloves need a
    hand. If the head was missed, nothing is known about the helmet -- and
    reporting that worker as "fully equipped" is a lie the earlier version told.

    It is also the contradiction it produced: the same worker came out green in
    one panel and red in the other purely because one model found the head and
    the other did not. Silence was being rendered as compliance.
    """
    members = ([group["person"]] if group["person"] else []) + group["parts"]
    seen_regions = {d["region"] for d in members}
    # One status per item. If any observation says it is missing (one bare hand
    # beside a gloved one), the worker is missing it: an item must never be
    # listed as both worn and missing.
    status = {}
    for d in members:
        for k, v in d["items"].items():
            status[k] = status.get(k, True) and bool(v["worn"])
    worn = [SHORT[k] for k, ok in status.items() if ok]
    missing = [SHORT[k] for k, ok in status.items() if not ok]
    unchecked = []
    for region, items in REGION_ITEMS.items():
        if region not in seen_regions:
            unchecked += [SHORT[i] for i in items if SHORT[i] not in unchecked]
    return worn, missing, unchecked


def _card(img, x, y, lines, taken, scale=0.44, pad=5, lead=5):
    """A small dark card with coloured rows. Placed clear of existing cards."""
    sizes = [cv2.getTextSize(t, F, scale, 1)[0] for t, _ in lines]
    w = max(sz[0] for sz in sizes) + 2 * pad
    rh = max(sz[1] for sz in sizes) + lead
    h = rh * len(lines) + pad
    x = max(2, min(x, img.shape[1] - w - 2))
    top = max(33, y - h)
    for _ in range(30):
        rect = (x, top, x + w, top + h)
        if not any(_overlaps(rect, t) for t in taken):
            break
        top += 6
        if top + h > img.shape[0] - 24:
            top = max(33, y - h)
            x = min(x + w + 4, img.shape[1] - w - 2)
    rect = (x, top, x + w, top + h)
    taken.append(rect)
    over = img.copy()
    cv2.rectangle(over, (x, top), (x + w, top + h), CARD_BG, -1)
    cv2.addWeighted(over, 0.78, img, 0.22, 0, img)
    for n, (txt, col) in enumerate(lines):
        cv2.putText(img, txt, (x + pad, top + rh * (n + 1) - lead // 2 + 1),
                    F, scale, col, 1, cv2.LINE_AA)
    return rect


def draw(img, dets, title, sub=""):
    """One card per worker. Colour is the verdict, text is the detail.

    A compliance view that names what people ARE wearing and stays silent about
    what they are NOT has hidden the only thing that matters -- so both are
    always shown, missing first.
    """
    out = img.copy()
    groups = group_by_person(dets)
    groups.sort(key=lambda g: -((g["box"][2] - g["box"][0])
                                * (g["box"][3] - g["box"][1])))
    taken = [(0, 0, out.shape[1], 32)]
    # Workers are detected people. A head or hand with no person box around it is
    # still drawn and captioned, but counted separately as "unattached".
    n_bad = n_part = n_loose = 0
    loose_bad = False

    # pass 1 - geometry. Person outlined by verdict, body parts hairline grey.
    for g in groups:
        worn, missing, unchecked = verdict(g)
        if g["person"] is None:
            n_loose += 1
            loose_bad = loose_bad or bool(missing)
        elif missing:
            n_bad += 1
        elif unchecked:
            n_part += 1
        if missing:
            col = BAD
        elif unchecked:
            col = WARN            # cannot claim compliance on an unseen head
        elif worn:
            col = OK
        else:
            col = DIM
        x1, y1, x2, y2 = (int(v) for v in g["box"])
        cv2.rectangle(out, (x1, y1), (x2, y2), col, 2)
        # corner ticks read as a frame rather than a slab of colour
        L = max(10, min(26, (x2 - x1) // 5))
        for (cx, cy, dx, dy) in ((x1, y1, 1, 1), (x2, y1, -1, 1),
                                 (x1, y2, 1, -1), (x2, y2, -1, -1)):
            cv2.line(out, (cx, cy), (cx + dx * L, cy), col, 4)
            cv2.line(out, (cx, cy), (cx, cy + dy * L), col, 4)
        for q in g["parts"]:
            a, b, c, d2 = (int(v) for v in q["box"])
            cv2.rectangle(out, (a, b), (c, d2), (210, 210, 210), 1)

    # pass 2 - cards, so no box can be painted over a caption
    n = 0
    for g in groups:
        worn, missing, unchecked = verdict(g)
        if g["person"]:
            n += 1
        if not (worn or missing or unchecked):
            continue
        x1, y1 = int(g["box"][0]), int(g["box"][1])
        lines = [(f"worker {n}" if g["person"] else "unattached",
                  (255, 255, 255))]
        if missing:
            lines.append(("MISSING   " + ", ".join(missing), BAD))
        if worn:
            lines.append(("wearing   " + ", ".join(worn), OK))
        if unchecked:
            lines.append(("not seen  " + ", ".join(unchecked), WARN))
        _card(out, x1, y1 - 4, lines, taken)

    # banner
    cv2.rectangle(out, (0, 0), (out.shape[1], 32), BANNER, -1)
    cv2.putText(out, title, (10, 21), F, 0.58, (255, 255, 255), 1, cv2.LINE_AA)
    bits = []
    if n_bad:
        bits.append(f"{n_bad} missing gear")
    if n_part:
        bits.append(f"{n_part} not fully seen")
    n_workers = len(groups) - n_loose
    ok_n = n_workers - n_bad - n_part
    if ok_n:
        bits.append(f"{ok_n} fully equipped")
    if n_loose:
        bits.append(f"{n_loose} unattached")
    noun = "worker" if n_workers == 1 else "workers"
    tag = f"{n_workers} {noun}:  " + ",  ".join(bits) if groups else "nobody found"
    (tw, _), _ = cv2.getTextSize(tag, F, 0.52, 1)
    cv2.putText(out, tag, (out.shape[1] - tw - 10, 21), F, 0.52,
                BAD if (n_bad or loose_bad) else (WARN if n_part else OK), 1, cv2.LINE_AA)
    h = out.shape[0]
    cv2.rectangle(out, (0, h - 24), (out.shape[1], h), BANNER, -1)
    cv2.putText(out, "green = all gear on     red = gear missing     amber = "
                     "body part not found, so that gear could not be checked",
                (10, h - 8),
                F, 0.42, (205, 205, 205), 1, cv2.LINE_AA)
    return out


def summarise(dets):
    from collections import Counter
    n = Counter(d["region"] for d in dets)
    miss = Counter(SHORT[k] for d in dets for k, v in d["items"].items()
                   if not v["worn"])
    good = Counter(SHORT[k] for d in dets for k, v in d["items"].items()
                   if v["worn"])
    unk = Counter()
    for g in group_by_person(dets):
        for u in verdict(g)[2]:
            unk[u] += 1
    found = " ".join(f"{k}:{n[k]}" for k in REGIONS if n[k])
    bad = " ".join(f"{k}x{v}" for k, v in miss.items())
    ok = " ".join(f"{k}x{v}" for k, v in good.items())
    unseen = " ".join(f"{k}x{v}" for k, v in unk.items())
    return found or "nothing found", bad, ok, unseen


def run_image(models, img):
    panels, payload, lines = [], {}, []
    for m in models:
        t0 = time.perf_counter()
        dets = m.forward(img)
        ms = (time.perf_counter() - t0) * 1000
        found, bad, ok, unseen = summarise(dets)
        lines.append(f"  {m.label:16s} {ms:6.0f} ms   {found}"
                     + (f"   WEARING {ok}" if ok else "")
                     + (f"   MISSING {bad}" if bad else "   nothing missing")
                     + (f"   NOT CHECKED {unseen}" if unseen else ""))
        panels.append(draw(img, dets, f"{m.label}  @{m.imgsz}  {ms:.0f} ms",
                           bad or "all gear present"))
        payload[m.tag] = dets
    print("\n".join(lines))
    canvas = np.hstack(panels) if len(panels) > 1 else panels[0]
    return canvas, payload


def _ask(prompt, options, default=None):
    """options: list of (key, label). Returns the chosen key."""
    print()
    print(prompt)
    for k, lab in options:
        mark = "  (enter)" if k == default else ""
        print(f"   {k}) {lab}{mark}")
    keys = {k.lower() for k, _ in options}
    while True:
        try:
            r = input("> ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            print()
            sys.exit(0)
        if not r and default is not None:
            return default
        if r in keys:
            return r
        print(f"   pick one of {', '.join(sorted(keys))}")


def _ask_path():
    while True:
        try:
            r = input("\npath to the photo\n> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            sys.exit(0)
        r = r.strip('"').strip("'")
        if not r:
            print("   a path is needed")
            continue
        if Path(r).exists():
            return r
        print(f"   no such file: {r}")


def interactive():
    """Menu-driven runner: pick the model, the mode, then the source."""
    print("=" * 58)
    print("  PPE detection demo")
    print("=" * 58)

    have = [t for t in ("B", "A", "V8") if (W / MODELS[t]["file"]).exists()]
    if not have:
        raise SystemExit(f"no weights found in {W}")
    opts, keymap = [], {}
    blurb = {"B": "YOLO26n @960",
             "A": "YOLO26n @640",
             "V8": "YOLOv8n @640"}
    for i, t in enumerate(have, 1):
        opts.append((str(i), blurb[t]))
        keymap[str(i)] = t
    if len(have) > 1:
        k = str(len(have) + 1)
        opts.append((k, "all of them, side by side"))
        keymap[k] = "all"
    m = _ask("Which model?", opts, default="1")
    model = keymap[m]

    d = _ask("How should it decide?",
             [("1", "balanced - most answers right overall"),
              ("2", "safety   - leans toward reporting missing gear")],
             default="1")
    mode = {"1": "balanced", "2": "safety"}[d]

    src = _ask("What do you want to run it on?",
               [("1", "live camera"),
                ("2", "a photo")], default="1")

    class A:
        pass
    a = A()
    a.model, a.mode = model, mode
    a.imgsz = a.save = a.json = None
    a.device = "cuda" if torch.cuda.is_available() else "cpu"
    a.image = a.video = None
    a.camera = None

    if src == "1":
        cam = _ask("Which camera?", [("0", "default (0)"), ("1", "camera 1"),
                                     ("2", "camera 2")], default="0")
        a.camera = int(cam)
    elif src == "2":
        a.image = _ask_path()
    return a


def _run(a):
    dev = torch.device(a.device)
    if a.model in ("both", "all"):
        tags = [t for t in ("A", "B", "V8") if (W / MODELS[t]["file"]).exists()]
        if a.model == "both":
            tags = [t for t in tags if t != "V8"] or tags
    else:
        tags = [a.model]
    models = [Model(t, dev, a.imgsz, a.mode) for t in tags]

    print(f"\ndevice {dev}   mode {a.mode}")
    for m in models:
        rt = "  ".join(f"{k} {v:.2f}" for k, v in m.region_th.items())
        print(f"  {m.label:16s} @{m.imgsz:<5d} find: {rt}")

    if a.camera is not None or a.video:
        cap = cv2.VideoCapture(a.camera if a.camera is not None else a.video)
        if not cap.isOpened():
            raise SystemExit("cannot open that video source")
        print("\nlive - press q in the window to stop")
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            panels = []
            for m in models:
                t0 = time.perf_counter()
                dets = m.forward(frame)
                fps = 1.0 / max(time.perf_counter() - t0, 1e-6)
                panels.append(draw(frame, dets,
                                   f"{m.label}  @{m.imgsz}  {fps:.0f} FPS"))
            cv2.imshow("PPE", np.hstack(panels) if len(panels) > 1 else panels[0])
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break
        cap.release()
        cv2.destroyAllWindows()
        return

    if a.image:
        img = cv2.imread(a.image)
        if img is None:
            raise SystemExit(f"cannot read {a.image}")
        print()
        canvas, payload = run_image(models, img)
        if a.json:
            Path(a.json).write_text(json.dumps(payload, indent=2))
            print(f"wrote {a.json}")
        out = a.save or str(Path(a.image).with_name(
            Path(a.image).stem + "_out.jpg"))
        cv2.imwrite(out, canvas)
        print(f"  -> {out}")
        cv2.imshow("PPE", canvas)
        cv2.waitKey(0)
        cv2.destroyAllWindows()
        return

    samples = sorted(q for q in HERE.glob("*.jp*g") if "_out" not in q.name)
    if not samples:
        raise SystemExit("no sample photos beside this script")
    for sp in samples:
        img = cv2.imread(str(sp))
        if img is None:
            continue
        print(f"\n{sp.name}")
        canvas, _ = run_image(models, img)
        outp = sp.with_name(sp.stem + "_out.jpg")
        cv2.imwrite(str(outp), canvas)
        print(f"  -> {outp.name}")


def main() -> None:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    src = ap.add_mutually_exclusive_group()
    src.add_argument("--image", help="a photo")
    src.add_argument("--camera", type=int, help="webcam index, e.g. 0")
    src.add_argument("--video", help="a video file")
    ap.add_argument("--model", choices=["A", "B", "V8", "both", "all"])
    ap.add_argument("--mode", choices=["balanced", "safety"])
    ap.add_argument("--imgsz", type=int,
                    help="override input size. B gains at 1280; A degrades.")
    ap.add_argument("--save", help="write the annotated image here")
    ap.add_argument("--json", help="write the raw detections here")
    ap.add_argument("--device",
                    default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--no-menu", action="store_true",
                    help="skip the questions and use the flags/defaults")
    a = ap.parse_args()

    # No flags at all -> ask. Any flag given -> honour it and stay quiet, so the
    # script is still usable from another program or a batch file.
    chose = any([a.image, a.camera is not None, a.video, a.model, a.mode])
    if not chose and not a.no_menu:
        a = interactive()
    else:
        a.model = a.model or "B"
        a.mode = a.mode or "balanced"
    _run(a)


if __name__ == "__main__":
    main()
