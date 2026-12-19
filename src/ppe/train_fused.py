#!/usr/bin/env python
"""PPE Detection System script."""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import torch
import yaml
from ultralytics.data.dataset import YOLODataset
from ultralytics.utils import DEFAULT_CFG
from ultralytics.models.yolo.detect import DetectionTrainer, DetectionValidator

from ppe.assemble import REPO
from ppe.build_fused import ITEMS, NAMES_9, REGIONS, det_root
from ppe.fused_loss import FusedDetectionLoss, FusedE2ELoss

N_ITEMS = len(ITEMS)


def fused_cfg() -> dict:
    p = REPO / "configs" / "fused.yaml"
    return yaml.safe_load(p.read_text(encoding="utf-8"))


def sidecar_root(corpus_cfg=None, regions_cfg=None) -> Path:
    from ppe.assemble import load_configs
    if corpus_cfg is None:
        corpus_cfg, regions_cfg = load_configs()
    from ppe.assemble import config_hash, grouping_identity
    tag = config_hash(corpus_cfg, regions_cfg, grouping_identity(corpus_cfg))
    return REPO / "data" / "fused" / tag


def load_sidecar(root: Path) -> dict[str, tuple[np.ndarray, np.ndarray]]:
    """Eager dict form -- for tests and offline analysis, NOT for the trainer.

    Building 65,888 small arrays is fine in one process and ruinous across
    twenty: on Windows every DataLoader worker receives a pickled copy of the
    dataset, and shipping this alongside 24-megapixel image decodes is what
    made a val worker fail to decode a perfectly good JPEG. The trainer uses
    `SidecarView` instead, which ships a path.
    """
    z = np.load(root / "items.npz", allow_pickle=False)
    uid, off = z["uid"], z["offset"]
    t, v = z["target"], z["valid"]
    return {str(u): (t[off[i]:off[i + 1]], v[off[i]:off[i + 1]])
            for i, u in enumerate(uid)}


class SidecarView:
    """Path-only handle; each worker opens the arrays itself.

    Pickles as a single string, so worker startup copies nothing.
    """

    def __init__(self, path):
        self.path = str(path)
        self._d = None

    def _load(self):
        z = np.load(self.path, allow_pickle=False)
        uid = z["uid"]
        self._d = {"idx": {str(u): i for i, u in enumerate(uid)},
                   "off": z["offset"], "t": z["target"], "v": z["valid"]}

    def get(self, stem):
        if self._d is None:
            self._load()
        i = self._d["idx"].get(stem)
        if i is None:
            return None
        a, b = int(self._d["off"][i]), int(self._d["off"][i + 1])
        return self._d["t"][a:b], self._d["v"][a:b]

    def __len__(self):
        if self._d is None:
            self._load()
        return len(self._d["idx"])

    def __getstate__(self):
        return {"path": self.path, "_d": None}      # never pickle the arrays

    def __setstate__(self, st):
        self.path, self._d = st["path"], None


class FusedDataset(YOLODataset):
    """YOLODataset that carries per-box item labels inside `cls`."""

    def __init__(self, *args, sidecar=None, **kwargs):
        self.sidecar = sidecar or {}
        self.n_items = N_ITEMS
        super().__init__(*args, **kwargs)

    def update_labels_info(self, label: dict) -> dict:
        label = super().update_labels_info(label)
        cls = label["cls"]                       # (n, 1) region ids
        n = cls.shape[0]
        stem = Path(label["im_file"]).stem
        hit = self.sidecar.get(stem) if self.sidecar is not None else None
        if hit is None or hit[0].shape[0] != n:
            # No sidecar row, or a count mismatch: mask everything rather than
            # guess. A silent misalignment would train items against the wrong
            # boxes, so this fails safe by supervising none of them.
            t = np.zeros((n, self.n_items), np.float32)
            v = np.zeros((n, self.n_items), np.float32)
        else:
            t, v = hit[0].astype(np.float32), hit[1].astype(np.float32)
        label["cls"] = np.concatenate([cls.astype(np.float32), t, v], axis=1)
        return label

    def load_image(self, i, rect_mode=True):
        """Retry a failed decode instead of killing the run.

        A worker failed to decode a val JPEG that reads perfectly from the main
        process -- a transient failure under memory pressure, not a bad file.
        Ultralytics raises FileNotFoundError and the whole run dies, hours in.
        Retry a couple of times; only give up if it is genuinely unreadable, and
        never substitute a blank image, which would quietly poison training.
        """
        last = None
        for attempt in range(3):
            try:
                return super().load_image(i, rect_mode)
            except Exception as e:                           # noqa: BLE001
                last = e
                if attempt < 2:
                    time.sleep(0.25 * (attempt + 1))
        raise last

    @staticmethod
    def collate_fn(batch: list[dict]) -> dict:
        # Format writes torch.zeros(0, 1) for an image with no labels, and this
        # corpus deliberately keeps background images. torch.cat of (0, 1) with
        # (n, 11) raises on the class axis, so widen the empties first.
        w = max(int(b["cls"].shape[1]) for b in batch)
        for b in batch:
            if b["cls"].shape[1] != w:
                b["cls"] = torch.zeros((b["cls"].shape[0], w),
                                       dtype=torch.float32)
        return YOLODataset.collate_fn(batch)


def split_cls(batch: dict) -> dict:
    """(n, 11) -> cls (n,1) + item_target (n,5) + item_valid (n,5)."""
    c = batch["cls"]
    if c.ndim == 2 and c.shape[1] == 1 + 2 * N_ITEMS:
        batch["item_target"] = c[:, 1:1 + N_ITEMS]
        batch["item_valid"] = c[:, 1 + N_ITEMS:]
        batch["cls"] = c[:, :1]
    elif "item_target" not in batch:
        n = c.shape[0]
        batch["item_target"] = torch.zeros((n, N_ITEMS), device=c.device)
        batch["item_valid"] = torch.zeros((n, N_ITEMS), device=c.device)
    return batch


class FusedValidator(DetectionValidator):
    """Validation is over the 4 region classes; item columns are not mAP'd."""

    n_regions = None          # set by FusedTrainer.get_validator; None = the original 4

    def preprocess(self, batch):
        # The final model packs three extra region-validity columns into `cls`
        # (width 14 vs the original 11). `split_cls` only recognises 11 and would leave `cls` at full
        # width, so the region ids handed to the metric would be a 14-wide
        # tensor. Dispatch on the actual width instead of assuming.
        c = batch.get("cls")
        if c is not None and getattr(c, "ndim", 0) == 2 and c.shape[1] == 14:
            from ppe.custom_loss import split_cls_b8
            batch = split_cls_b8(batch)
        else:
            batch = split_cls(batch)
        return super().preprocess(batch)

    def postprocess(self, preds):
        """Keep region predictions only.

        The head takes its top-k across all nine channels, so a helmeted head
        can be emitted twice -- once as `head`, once as `helmet` -- and the
        item entry can never match a region ground truth. Left in, it counts as
        a false positive and depresses the metric that selects best.pt.

        This drops item-class rows; it does not need to recover anything,
        because the loss now supervises item channels toward 0 on background
        anchors, so items no longer crowd regions out of the top-k.
        """
        out = super().postprocess(preds)
        n_reg = self.n_regions if self.n_regions is not None else len(REGIONS)
        kept = []
        for d in out:
            m = d["cls"] < n_reg
            kept.append({k: (v[m] if hasattr(v, "shape") and v.shape[:1] == m.shape
                             else v) for k, v in d.items()})
        return kept


class FusedTrainer(DetectionTrainer):
    def __init__(self, cfg=DEFAULT_CFG, overrides=None, _callbacks=None, *,
                 sidecar=None, item_pos_weight=None, region_weights=None,
                 item_gain=1.0, tal_topk=10, n_regions=None):
        self._sidecar = sidecar or {}
        self._item_pos_weight = item_pos_weight
        self._region_weights = region_weights
        self._item_gain = item_gain
        self._tal_topk = tal_topk
        # None keeps the original 4-region schema. The final model passes 3 (torso retired).
        self._n_regions = len(REGIONS) if n_regions is None else int(n_regions)
        super().__init__(cfg, overrides, _callbacks)

    def build_dataset(self, img_path, mode="train", batch=None):
        ds = super().build_dataset(img_path, mode, batch)
        ds.sidecar = self._sidecar
        ds.n_items = N_ITEMS
        ds.__class__ = FusedDataset            # keep every other attribute
        return ds

    def preprocess_batch(self, batch):
        batch = super().preprocess_batch(batch)
        return split_cls(batch)

    def get_validator(self):
        self.loss_names = "box_loss", "cls_loss", "dfl_loss"
        v = FusedValidator(self.test_loader, save_dir=self.save_dir,
                           args=self.args, _callbacks=self.callbacks)
        # The validator drops item-class rows by comparing cls < n_regions, and
        # splits `cls` on the original 11-column layout. Both are schema-dependent, so
        # tell it which schema it is validating rather than letting it assume 4.
        v.n_regions = self._n_regions
        return v

    def get_model(self, cfg=None, weights=None, verbose=True):
        model = super().get_model(cfg, weights, verbose)
        if self._region_weights is not None:
            w = torch.zeros(len(NAMES_9), dtype=torch.float32)
            w[:len(REGIONS)] = torch.as_tensor(self._region_weights,
                                               dtype=torch.float32)
            w[len(REGIONS):] = 1.0     # item channels take their own pos_weight
            model.class_weights = w
        return model

    def _make_criterion(self, model):
        if getattr(model, "end2end", False):
            # yolo26n is end2end: its head emits {'one2many','one2one'} and the
            # criterion must be the dual-branch wrapper. A bare v8DetectionLoss
            # subclass never sees 'boxes'.
            return FusedE2ELoss(model, item_pos_weight=self._item_pos_weight,
                                item_gain=self._item_gain,
                                tal_topk=self._tal_topk,
                                n_regions=self._n_regions)
        return FusedDetectionLoss(model, item_pos_weight=self._item_pos_weight,
                                  item_gain=self._item_gain,
                                  tal_topk=self._tal_topk,
                                  n_regions=self._n_regions)

    def _setup_train(self, *a, **kw):
        # Not in get_model: v8DetectionLoss reads `model.args`, which ultralytics
        # attaches after get_model returns. And not via a closure on
        # `init_criterion` -- torch.save pickles the model, and a local function
        # cannot be pickled, so the run trains a whole epoch and then dies at the
        # first checkpoint.
        super()._setup_train(*a, **kw)
        from ultralytics.utils.torch_utils import unwrap_model
        m = unwrap_model(self.model)
        m.criterion = self._make_criterion(m)


def _fmt(s: float) -> str:
    h, r = divmod(int(s), 3600)
    m, sec = divmod(r, 60)
    return f"{h}h {m:02d}m" if h else f"{m}m {sec:02d}s"


def main() -> None:
    from ppe.assemble import load_configs

    ap = argparse.ArgumentParser()
    ap.add_argument("--epochs", type=int, default=None)
    ap.add_argument("--fraction", type=float, default=1.0)
    ap.add_argument("--name", default=None)
    ap.add_argument("--no-class-weights", action="store_true",
                    help="ablation: train without region class weighting")
    ap.add_argument("--cls-gain", type=float, default=None)
    ap.add_argument("--tal-topk", type=int, default=None)
    ap.add_argument("--item-gain", type=float, default=None)
    a = ap.parse_args()

    cfg = fused_cfg()
    corpus_cfg, regions_cfg = load_configs()
    root = sidecar_root(corpus_cfg, regions_cfg)
    man = json.loads((root / "manifest.json").read_text())
    det = det_root(corpus_cfg, regions_cfg)
    if man["det_dataset"] != det.name:
        raise SystemExit(f"sidecar was built for {man['det_dataset']} but the "
                         f"current detection dataset is {det.name}")

    sidecar = SidecarView(root / "items.npz")
    pos_w = [man["item_pos_weight"][i] for i in man["items"]]
    reg_w = (None if a.no_class_weights
             else [man["region_class_weights"][r] for r in man["regions"]])

    print(f"fused arm: {len(sidecar):,} images with item labels, "
          f"{man['n_boxes']:,} boxes")
    print(f"  item pos_weight : "
          + ", ".join(f"{n} {w:.2f}" for n, w in zip(man["items"], pos_w)))
    print(f"  region weights  : "
          + ("disabled (ablation)" if reg_w is None
             else ", ".join(f"{n} {w:.3f}"
                            for n, w in zip(man["regions"], reg_w))))

    # data.yaml lives in the fused dir but points at the detection images, so the
    # arm trains on byte-identical images, boxes and folds.
    overrides = dict(
        model=cfg["model"], data=str(root / "data.yaml"),
        epochs=a.epochs or cfg["epochs"], imgsz=cfg["imgsz"],
        batch=cfg["batch"], seed=cfg["seed"], device=cfg["device"],
        workers=cfg["workers"], cache=cfg["cache"], patience=cfg["patience"],
        # absolute, as train_det does: a relative project nests the run
        # under ultralytics' own runs/detect/ and downstream code then
        # cannot find runs/fused/<name>/weights/best.pt
        project=str(REPO / cfg["project"]), name=a.name or cfg["name"],
        exist_ok=True,
        fraction=a.fraction, val=True, plots=False, verbose=True,
        cls=(a.cls_gain if a.cls_gain is not None
             else cfg.get("cls_gain", 0.5)),
    )
    print(f"  cls gain        : {overrides['cls']}  (ultralytics default 0.5)")
    print(f"  tal_topk        : {a.tal_topk if a.tal_topk is not None else cfg.get('tal_topk', 10)}  (default 10)")
    t0 = time.perf_counter()
    tr = FusedTrainer(overrides=overrides, sidecar=sidecar,
                      item_pos_weight=pos_w, region_weights=reg_w,
                      item_gain=(a.item_gain if a.item_gain is not None
                                 else cfg.get("item_gain", 1.0)),
                      tal_topk=int(a.tal_topk if a.tal_topk is not None
                                   else cfg.get("tal_topk", 10)))
    tr.train()
    print(f"\ntraining wall time: {_fmt(time.perf_counter() - t0)}")


if __name__ == "__main__":
    main()
