"""The assembled cascade: detect -> associate -> gate -> classify -> verdict.

This is the only place the two stages meet, and the only place where the numbers
include the detector's misses. A region the detector never proposes cannot be
classified at any threshold, so per-item end-to-end F1 is always at or below the
crop-level F1 the classifiers report -- the gap between them is the cost of the cascade.
"""
from __future__ import annotations

import argparse
import json
import time
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np
import torch
import yaml

from ppe.assemble import (
    REGION_IDS, REPO, Corpus, active_sources, boxes_by_image,
    derive_image_regions, load_configs,
)
from ppe.labels import HEADS, REGION_ITEMS, UNKNOWN, derive_item_labels
from ppe.regions import containment, crop_with_replicate, iou, pad_box
from ppe.train_cls import cls_cfg, latest_crops
from ppe.train_det import det_cfg, latest_det_dataset

ID_TO_REGION = {v: k for k, v in REGION_IDS.items()}
FOLDS = ["train", "val", "test"]

# Set from the CLI so the 640 and 960 detectors can be swept through the same
# code path; the 960 fine-tune comparison needs both measured identically to compare them.
DET_OVERRIDE: dict = {}
# Federated charged accounting. Set False to reproduce the original numbers.
FEDERATED = True


class Cascade:
    """Detector plus the three crop classifiers, wired for inference.

    Crops are taken with the SAME padding as training and no jitter: the
    jitter exists to make training match this, not the other way round.
    """

    def __init__(self, det_weights: Path, cls_dir: Path, device=None, imgsz=640):
        from ultralytics import YOLO
        import timm

        self.device = device or torch.device(
            "cuda" if torch.cuda.is_available() else "cpu")
        self.imgsz = imgsz
        self.det = YOLO(str(det_weights))
        self.models, self.meta = {}, {}
        for region in HEADS:
            ck = cls_dir / region / "best.pt"
            if not ck.exists():
                raise SystemExit(f"missing classifier weights: {ck}")
            blob = torch.load(ck, map_location="cpu", weights_only=False)
            m = timm.create_model(blob["backbone"], pretrained=False,
                                  num_classes=len(blob["names"]))
            m.load_state_dict(blob["state_dict"])
            self.models[region] = m.to(self.device).eval()
            self.meta[region] = blob
        self.mean = np.array([0.485, 0.456, 0.406], np.float32)
        self.std = np.array([0.229, 0.224, 0.225], np.float32)
        self.gate_override = {}

    def set_gate_recall(self, floor: float | None) -> dict:
        """Swap every gate to the threshold that hits `floor` recall on val.

        This was first pinned at 0.98. Against real detector false positives that
        floor lets 73-96% through, so it is now a knob rather than a given.
        """
        self.gate_override = {}
        if floor is None:
            return {}
        p = REPO / "runs" / "cls" / "gate_thresholds.json"
        if not p.exists():
            raise SystemExit("run `python -m ppe.calibrate` first")
        cal = json.loads(p.read_text())
        for region in HEADS:
            e = cal[region]["floors"].get(str(floor))
            if e is None:
                raise SystemExit(f"no calibration for gate recall {floor}")
            self.gate_override[region] = e["threshold"]
        return dict(self.gate_override)

    def gate_threshold(self, region: str) -> float:
        if region in self.gate_override:
            return self.gate_override[region]
        names = self.meta[region]["names"]
        return self.meta[region]["thresholds"][names[0]]["threshold"]

    # ---------------------------------------------------------------- crops
    def _batch(self, img, boxes, region):
        size = self.meta[region]["input_size"]
        pad = self.meta[region]["padding"]
        out = np.empty((len(boxes), 3, size, size), np.float32)
        for i, b in enumerate(boxes):
            c = crop_with_replicate(img, pad_box(np.asarray(b, np.float64), pad))
            if c.size == 0:
                c = np.zeros((size, size, 3), np.uint8)
            c = cv2.resize(c, (size, size), interpolation=cv2.INTER_AREA)
            c = cv2.cvtColor(c, cv2.COLOR_BGR2RGB).astype(np.float32) / 255.0
            out[i] = ((c - self.mean) / self.std).transpose(2, 0, 1)
        return torch.from_numpy(out)

    @torch.no_grad()
    def classify(self, img, regions):
        """regions: {region_name: [box, ...]} -> {region_name: [result, ...]}"""
        out = {}
        for region, boxes in regions.items():
            if not boxes:
                out[region] = []
                continue
            x = self._batch(img, boxes, region).to(self.device)
            with torch.autocast("cuda", dtype=torch.bfloat16,
                                enabled=self.device.type == "cuda"):
                logits = self.models[region](x)
            s = torch.sigmoid(logits.float()).cpu().numpy()
            names = self.meta[region]["names"]
            th = self.meta[region]["thresholds"]
            gt = self.gate_threshold(region)
            res = []
            for row in s:
                gate_ok = bool(row[0] >= gt)
                items = {}
                for i, n in enumerate(names[1:], start=1):
                    items[n] = {"score": float(row[i]),
                                "value": int(row[i] >= th[n]["threshold"])}
                res.append({"gate_score": float(row[0]), "gate": gate_ok,
                            "items": items})
            out[region] = res
        return out

    # ------------------------------------------------------------ detection
    @torch.no_grad()
    def detect(self, img, conf=0.25, iou_th=0.7):
        r = self.det.predict(img, imgsz=self.imgsz, conf=conf, iou=iou_th,
                             device=self.device, verbose=False)[0]
        boxes = r.boxes.xyxy.cpu().numpy()
        cls = r.boxes.cls.cpu().numpy().astype(int)
        conf_v = r.boxes.conf.cpu().numpy()
        out = defaultdict(list)
        for b, c, cf in zip(boxes, cls, conf_v):
            out[ID_TO_REGION[c]].append({"box": b, "conf": float(cf)})
        return out

    # --------------------------------------------------------------- verdict
    def __call__(self, img, conf=0.25):
        det = self.detect(img, conf=conf)
        regions = {r: [d["box"] for d in det.get(r, [])] for r in HEADS}
        cls = self.classify(img, regions)

        # association: each classifier region belongs to the person box that most
        # contains it. Regions with no person become their own subject, so a
        # missed person box degrades attribution rather than dropping the worker.
        persons = [d["box"] for d in det.get("person", [])]
        subjects = [{"person": p, "regions": {}} for p in persons]
        orphans = []
        for region in HEADS:
            for box, res in zip(regions[region], cls[region]):
                if not res["gate"]:
                    continue                      # visibility gating
                best, bv = -1, 0.5
                for j, p in enumerate(persons):
                    c = containment(np.asarray(box), np.asarray(p))
                    if c > bv:
                        best, bv = j, c
                if best >= 0:
                    subjects[best]["regions"].setdefault(region, []).append((box, res))
                else:
                    orphans.append({"person": None,
                                    "regions": {region: [(box, res)]}})
        for s in subjects + orphans:
            s["verdict"] = self._verdict(s["regions"])
        return {"detections": det, "subjects": subjects + orphans}

    @staticmethod
    def _verdict(regions):
        """Per-subject compliance. An item with no gated region behind it is
        UNKNOWN, not a violation -- the plan's missing != negative rule applies at
        inference too, or an occluded worker reads as non-compliant.
        """
        out = {}
        for region, items in REGION_ITEMS.items():
            got = regions.get(region, [])
            for it in items:
                if not got:
                    out[it] = UNKNOWN
                    continue
                out[it] = int(max(r["items"][it]["value"] for _, r in got))
        return out


# ------------------------------------------------------------------ evaluate
def ground_truth(fold: str = "test") -> dict:
    """Region boxes with item labels for one fold, from the same derivation the
    builders use."""
    corpus_cfg, regions_cfg = load_configs()
    corpus = Corpus()
    from ppe import select as sel
    keep, _ = sel.build_selection(corpus, regions_cfg, corpus_cfg, verbose=False)

    fi = FOLDS.index(fold)
    merge_iou = regions_cfg["merge_iou"]
    priority = regions_cfg["priority"]
    min_px = corpus_cfg["build"]["min_box_px"]
    out = {}
    for name in active_sources(regions_cfg):
        spec = regions_cfg["sources"][name]
        if spec.get("crop_only"):
            continue
        d = corpus.data[name]
        off = corpus.offset[name]
        by_img = boxes_by_image(d)
        dense = spec.get("dense_items", []) or []
        for li, im in enumerate(d["images"]):
            gi = off + li
            if not keep[gi] or int(corpus.fold[gi]) != fi:
                continue
            W, H = im["width"], im["height"]
            if W <= 0 or H <= 0:
                continue
            dets, label_boxes = derive_image_regions(
                name, spec, d["names"], by_img.get(li, []), W, H,
                merge_iou, priority, min_px)
            if not dets:
                continue
            recs = []
            for det in dets:
                if det["region"] not in HEADS:
                    continue
                box = np.asarray(det["box"], np.float64)
                overlapping = [lb["item"] for lb in label_boxes
                               if containment(np.asarray(lb["box"]), box) > 0.5]
                items = derive_item_labels(det["region"], det.get("item"),
                                           overlapping, dense)
                recs.append({"region": det["region"],
                             "box": [float(v) for v in box], "items": items})
            if recs:
                out[im["path"]] = {"source": name, "regions": recs}
    return out


def sweep(n_images: int, confs, gate_floors, seed: int = 0) -> dict:
    """One detector+classifier pass per confidence, scored at every gate floor.

    The gate threshold is applied to a stored score rather than inside the
    forward pass, so 5 confidences x 4 floors costs 5 passes instead of 20. This
    matters: the sweep is the only way to see that the two knobs interact.
    """
    cfg_d, _ = det_cfg(), cls_cfg()
    if DET_OVERRIDE.get("name"):
        cfg_d["name"] = DET_OVERRIDE["name"]
    if DET_OVERRIDE.get("imgsz"):
        cfg_d["imgsz"] = DET_OVERRIDE["imgsz"]
    weights = REPO / cfg_d["project"] / cfg_d["name"] / "weights" / "best.pt"
    print(f"detector: {cfg_d['name']} @ imgsz {cfg_d['imgsz']}")
    cas = Cascade(weights, REPO / "runs" / "cls", imgsz=cfg_d["imgsz"])
    cal = json.loads((REPO / "runs" / "cls" / "gate_thresholds.json").read_text())

    gt = ground_truth("test")
    paths = sorted(gt)
    rng = np.random.default_rng(seed)
    if n_images and n_images < len(paths):
        paths = [paths[i] for i in rng.choice(len(paths), n_images, replace=False)]
    print(f"sweep over {len(paths):,} test images: confs {list(confs)}, "
          f"gate floors {list(gate_floors)}", flush=True)

    runs = {}
    for conf in confs:
        records = []
        t_det = t_cls = 0.0
        n_done = 0
        for k, p in enumerate(paths):
            img = cv2.imread(str(p))
            if img is None:
                continue
            t0 = time.perf_counter()
            det = cas.detect(img, conf=conf)
            t1 = time.perf_counter()
            regions = {r: [d["box"] for d in det.get(r, [])] for r in HEADS}
            cls = cas.classify(img, regions)
            t2 = time.perf_counter()
            t_det += t1 - t0
            t_cls += t2 - t1
            n_done += 1
            records.append({"path": p, "regions": regions, "cls": cls})
            if (k + 1) % 500 == 0:
                print(f"  conf {conf}: {k + 1:,}/{len(paths):,}", flush=True)

        for floor in gate_floors:
            th = ({r: cal[r]["floors"][str(floor)]["threshold"] for r in HEADS}
                  if floor is not None else
                  {r: cas.gate_threshold(r) for r in HEADS})
            out = score_records(records, gt, th, federated=FEDERATED)
            out.update(conf=conf, gate_recall=floor, gate_thresholds=th,
                       n_images=n_done, federated=FEDERATED,
                       fps={"detector": n_done / max(t_det, 1e-9),
                            "classifiers": n_done / max(t_cls, 1e-9),
                            "end_to_end": n_done / max(t_det + t_cls, 1e-9),
                            "ms_per_image": 1000.0 * (t_det + t_cls) / max(n_done, 1)})
            runs[f"conf{conf}_gate{floor}"] = out
    return runs


def score_records(records, gt, gate_th, federated: bool = True) -> dict:
    """Score cached cascade detections -- a thin adapter over ppe.verdict.

    This function builds proposals and does nothing else. All association,
    visibility gating and accounting lives in `verdict.score_scene`, which the
    single-stage arm calls too. Three copies of this logic used to exist; the
    project's headline number would have been the difference between two of them.
    """
    from ppe import verdict

    stats = verdict.blank_stats()
    recall = verdict.blank_recall()
    ind = verdict.industrial_sources()
    dom = {d: verdict.blank_stats() for d in ("industrial", "web")}
    for rec in records:
        g = gt.get(rec["path"])
        if g is None:
            continue
        ev = (verdict.evaluable_items(g["source"], g["regions"]) if federated
              else set(stats))
        props = verdict.proposals_from_cascade(rec["regions"], rec["cls"], gate_th)
        verdict.score_scene(g["regions"], props, ev, stats, recall)
        # same function, separate accumulator -- the domain split cannot diverge
        # between the arms because neither arm implements it
        verdict.score_scene(g["regions"], props, ev,
                            dom[verdict.domain_of(g["source"], ind)])
    out = verdict.summarise(stats, recall)
    out["by_domain"] = {d: verdict.summarise(s)["items"] for d, s in dom.items()}
    return out


def evaluate(n_images: int, conf: float, seed: int = 0,
             gate_recall: float | None = None) -> dict:
    cfg_d, cfg_c = det_cfg(), cls_cfg()
    weights = REPO / cfg_d["project"] / cfg_d["name"] / "weights" / "best.pt"
    cas = Cascade(weights, REPO / "runs" / "cls", imgsz=cfg_d["imgsz"])
    ov = cas.set_gate_recall(gate_recall)
    if ov:
        print("gate thresholds at recall floor "
              f"{gate_recall}: " + "  ".join(f"{k}={v:.4f}" for k, v in ov.items()))

    gt = ground_truth("test")
    paths = sorted(gt)
    rng = np.random.default_rng(seed)
    if n_images and n_images < len(paths):
        paths = [paths[i] for i in rng.choice(len(paths), n_images, replace=False)]
    print(f"end-to-end evaluation over {len(paths):,} test images "
          f"(conf {conf})", flush=True)

    # Two accountings, reported side by side because neither alone is honest.
    #
    #  matched   : score only detections that hit an annotated region. Ignores
    #              false-positive regions entirely -- an upper bound.
    #  charged   : additionally count every gated detection that matched no
    #              annotation and asserted an item. That is what a phantom verdict
    #              costs in the field -- but the corpus is NOT exhaustively
    #              annotated (only SH17 is dense), so some of those detections are
    #              real regions the annotator skipped. A lower bound.
    #
    # The truth is between them, and the gap is a direct read on how much the
    # deferred hard-negative mining is worth.
    stats = {it: {"tp": 0, "fp": 0, "fn": 0, "phantom_fp": 0}
             for r in REGION_ITEMS for it in REGION_ITEMS[r]}
    region_recall = {r: {"hit": 0, "total": 0} for r in HEADS}
    t_det = t_cls = 0.0
    n_done = 0
    for k, p in enumerate(paths):
        img = cv2.imread(str(p))
        if img is None:
            continue
        t0 = time.perf_counter()
        det = cas.detect(img, conf=conf)
        t1 = time.perf_counter()
        regions = {r: [d["box"] for d in det.get(r, [])] for r in HEADS}
        cls = cas.classify(img, regions)
        t2 = time.perf_counter()
        t_det += t1 - t0
        t_cls += t2 - t1
        n_done += 1

        claimed = {r: set() for r in HEADS}
        for g in gt[p]["regions"]:
            region = g["region"]
            region_recall[region]["total"] += 1
            gb = np.asarray(g["box"], np.float64)
            best, bi = 0.5, -1
            for i, b in enumerate(regions[region]):
                v = iou(gb, np.asarray(b, np.float64))
                if v > best:
                    best, bi = v, i
            matched = bi >= 0 and cls[region][bi]["gate"]
            if bi >= 0:
                region_recall[region]["hit"] += 1
                claimed[region].add(bi)
            for it, truth in g["items"].items():
                if truth == UNKNOWN:
                    continue
                pred = (cls[region][bi]["items"][it]["value"] if matched else 0)
                if truth == 1 and pred == 1:
                    stats[it]["tp"] += 1
                elif truth == 1 and pred == 0:
                    stats[it]["fn"] += 1
                elif truth == 0 and pred == 1:
                    stats[it]["fp"] += 1

        # Phantom verdicts: a detection matching no ground-truth region, which the
        # gate nonetheless accepted, asserting an item. Without this the metric
        # rewards dropping the detector confidence to zero -- every GT region gets
        # proposed and the false positives cost nothing.
        for region in HEADS:
            for i, res in enumerate(cls[region]):
                if i in claimed[region] or not res["gate"]:
                    continue
                for it, e in res["items"].items():
                    if e["value"] == 1:
                        stats[it]["fp"] += 1
                        stats[it]["phantom_fp"] = stats[it].get("phantom_fp", 0) + 1
        if (k + 1) % 500 == 0:
            print(f"  {k + 1:,}/{len(paths):,}", flush=True)

    out = {"n_images": n_done, "conf": conf, "gate_recall": gate_recall,
           "gate_thresholds": ov, "items": {}, "region_recall": {}, "fps": {}}
    def prf_of(tp, fp, fn):
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        return p, r, (2 * p * r / (p + r) if p + r else 0.0)

    print(f"\n{'':<18}{'--- matched regions only ---':^29}"
          f"{'--- phantom verdicts charged ---':^33}")
    print(f"{'item':<18}{'P':>9}{'R':>9}{'F1':>9}{'':>2}{'P':>9}{'R':>9}{'F1':>9}"
          f"{'tp':>8}{'fp':>7}{'phantom':>9}{'fn':>7}")
    for it, s in stats.items():
        mp, mr, mf = prf_of(s["tp"], s["fp"] - s["phantom_fp"], s["fn"])
        cp, cr, cf = prf_of(s["tp"], s["fp"], s["fn"])
        out["items"][it] = {
            "matched": {"precision": mp, "recall": mr, "f1": mf},
            "charged": {"precision": cp, "recall": cr, "f1": cf},
            "precision": cp, "recall": cr, "f1": cf, **s}
        print(f"{it:<18}{mp:>9.3f}{mr:>9.3f}{mf:>9.3f}{'':>2}"
              f"{cp:>9.3f}{cr:>9.3f}{cf:>9.3f}"
              f"{s['tp']:>8,}{s['fp']:>7,}{s['phantom_fp']:>9,}{s['fn']:>7,}")

    print(f"\n{'region':<18}{'detector recall @IoU0.5':>26}")
    for r, v in region_recall.items():
        rr = v["hit"] / max(v["total"], 1)
        out["region_recall"][r] = {"recall": rr, **v}
        print(f"{r:<18}{rr:>25.3f}   ({v['hit']:,}/{v['total']:,})")

    det_fps = n_done / max(t_det, 1e-9)
    cls_fps = n_done / max(t_cls, 1e-9)
    e2e = n_done / max(t_det + t_cls, 1e-9)
    out["fps"] = {"detector": det_fps, "classifiers": cls_fps, "end_to_end": e2e,
                  "ms_per_image": 1000.0 * (t_det + t_cls) / max(n_done, 1)}
    print(f"\nthroughput  detector {det_fps:.1f} FPS | classifiers {cls_fps:.1f} FPS"
          f" | end-to-end {e2e:.1f} FPS ({out['fps']['ms_per_image']:.1f} ms/image)")

    d = REPO / "runs" / "e2e"
    d.mkdir(parents=True, exist_ok=True)
    (d / "results.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--images", type=int, default=1500)
    ap.add_argument("--conf", type=float, nargs="+", default=[0.05, 0.15, 0.30],
                    help="detector confidences to evaluate; the "
                         "cascade's recall/precision trade lives here")
    ap.add_argument("--gate-recall", type=float, nargs="+", default=[None],
                    help="gate recall floors to evaluate (needs ppe.calibrate)")
    ap.add_argument("--out", default="results.json")
    ap.add_argument("--sweep", action="store_true",
                    help="one pass per confidence, scored at every gate floor")
    ap.add_argument("--det-name", default=None,
                    help="detector run name under runs/det (e.g. yolo26n_960ft)")
    ap.add_argument("--det-imgsz", type=int, default=None)
    ap.add_argument("--no-federated", action="store_true",
                    help="reproduce the original charged accounting (contaminated)")
    args = ap.parse_args()
    if args.no_federated:
        globals()["FEDERATED"] = False
    if args.det_name:
        DET_OVERRIDE["name"] = args.det_name
    if args.det_imgsz:
        DET_OVERRIDE["imgsz"] = args.det_imgsz
    if args.sweep:
        runs = sweep(args.images, args.conf, args.gate_recall)
    else:
        runs = {}
        for g in args.gate_recall:
            for c in args.conf:
                key = f"conf{c}" + (f"_gate{g}" if g is not None else "")
                runs[key] = evaluate(args.images, c, gate_recall=g)
    if len(runs) > 1:
        items = list(next(iter(runs.values()))["items"])
        for variant in ("matched", "charged"):
            print(f"\n{'=' * 96}\nper-item end-to-end F1 ({variant})")
            print(f"  {'conf':>6}{'gate':>7}" + "".join(f"{i[:9]:>11}" for i in items)
                  + f"{'mean':>9}{'FPS':>8}")
            for k, r in runs.items():
                f1s = [r["items"][i][variant]["f1"] for i in items]
                print(f"  {r['conf']:>6}"
                      f"{(r['gate_recall'] if r['gate_recall'] else '-'):>7}"
                      + "".join(f"{v:>11.3f}" for v in f1s)
                      + f"{np.mean(f1s):>9.3f}{r['fps']['end_to_end']:>8.1f}")
    d = REPO / "runs" / "e2e"
    d.mkdir(parents=True, exist_ok=True)
    (d / args.out).write_text(json.dumps(runs, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
