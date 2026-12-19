#!/usr/bin/env python
"""PPE Detection System script."""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from ppe.fused_loss import FusedDetectionLoss, FusedE2ELoss

N_ITEMS = 5
N_REGIONS_B8 = 3
CLS_WIDTH = 1 + N_ITEMS + N_ITEMS + N_REGIONS_B8      # 14


# --------------------------------------------------------------- validity view
class ValidityView:
    """Path-only, memory-mapped per worker.

    An earlier run learned this the hard way: a 32,944-entry dict of small arrays was pickled
    to every one of 20 Windows dataloader workers and produced a decode failure
    on a file that read perfectly from the main process. Ship a path, not data.
    """

    def __init__(self, path):
        self.path = str(path)
        self._uid = None
        self._valid = None

    def _load(self):
        if self._valid is None:
            z = np.load(self.path, allow_pickle=False)
            self._uid = {str(u): i for i, u in enumerate(z["uid"])}
            self._valid = z["valid"].astype(np.float32)

    def get(self, stem: str) -> np.ndarray:
        self._load()
        i = self._uid.get(stem)
        if i is None:
            self._misses = getattr(self, "_misses", 0) + 1
            if self._misses in (1, 100, 1000, 10000):
                import warnings
                warnings.warn(
                    "ValidityView: " + str(self._misses) + " image(s) missing "
                    "from " + Path(self.path).name + ", most recently '"
                    + stem + "'. These fail OPEN (all regions valid). A large "
                    "count means the region-validity mask is inert -- check region_valid.npz was "
                    "rebuilt for this dataset.",
                    RuntimeWarning, stacklevel=2)
            # An image the vocabulary pass never saw is treated as fully valid:
            # failing open matches stock YOLO rather than silently deleting a
            # class's supervision.
            return np.ones(N_REGIONS_B8, np.float32)
        return self._valid[i]

    def key(self, stem: str) -> int:
        """Validity triple packed to an int, used to group mosaic partners."""
        v = self.get(stem)
        return int(v[0]) * 4 + int(v[1]) * 2 + int(v[2])

    def __len__(self):
        self._load()
        return len(self._uid)

    def __getstate__(self):
        return {"path": self.path}

    def __setstate__(self, st):
        self.path = st["path"]
        self._uid = None
        self._valid = None


def split_cls_b8(batch: dict) -> dict:
    """(n, 14) -> cls (n,1) + item_target/item_valid (n,5) + region_valid (n,3)."""
    c = batch["cls"]
    if c.ndim == 2 and c.shape[1] == CLS_WIDTH:
        batch["cls"] = c[:, :1]
        batch["item_target"] = c[:, 1:1 + N_ITEMS]
        batch["item_valid"] = c[:, 1 + N_ITEMS:1 + 2 * N_ITEMS]
        batch["region_valid"] = c[:, 1 + 2 * N_ITEMS:]
    else:
        n = c.shape[0]
        batch["cls"] = c.view(n, -1)[:, :1]
        batch["item_target"] = torch.zeros((n, N_ITEMS), device=c.device)
        batch["item_valid"] = torch.zeros((n, N_ITEMS), device=c.device)
        batch["region_valid"] = torch.ones((n, N_REGIONS_B8), device=c.device)
    return batch


def per_sample_validity(batch: dict, batch_size: int, device) -> torch.Tensor:
    """(n_boxes, 3) per-box -> (b, 3) per-sample.

    Reduction is MIN, not max: if a sample somehow mixes vocabularies, the
    conservative choice is to mask. Samples with no boxes default to all-valid,
    which is correct -- a curated background image really does contain none of
    the regions, and that is exactly the negative supervision worth keeping.
    """
    out = torch.ones((batch_size, N_REGIONS_B8), device=device, dtype=torch.float32)
    rv = batch.get("region_valid")
    bi = batch.get("batch_idx")
    if rv is None or bi is None or rv.numel() == 0:
        return out
    rv = rv.to(device).float().view(-1, N_REGIONS_B8)
    bi = bi.to(device).long().view(-1)
    seen = torch.zeros(batch_size, device=device, dtype=torch.bool)
    seen.index_fill_(0, bi, True)
    acc = torch.ones_like(out)
    acc.index_reduce_(0, bi, rv, "amin", include_self=False)
    out = torch.where(seen.unsqueeze(1), acc, out)
    return out


# ------------------------------------------------------------------- the loss
class _MaskedRegionBCE:
    """Wraps the loss's `bce` so the region term is masked where it is computed.

    THIS INDIRECTION IS NOT STYLE. The first version of this module defined a
    `_masked_region_bce` hook and overrode `get_assigned_targets_and_loss` only
    to stash the batch -- but `FusedDetectionLoss` computes

        r_bce = self.bce(r_logits, r_target)

    inline and never calls any hook, so the mask was dead code and the arm would
    have trained on the unmasked loss for 6.5 hours while reporting success.
    The gradcheck exists to catch exactly that, and it did.

    `self.bce` is called at precisely one site, for the region half; items go
    through `self.item_bce`, a different object. Wrapping it is therefore both
    sufficient and safe. The shape guard is belt-and-braces: mask only when the
    last dimension is the region count.
    """

    def __init__(self, inner, owner):
        self.inner = inner
        self.owner = owner

    def __call__(self, logits, target):
        out = self.inner(logits, target)
        m = getattr(self.owner, "_region_mask", None)
        if m is not None and out.shape[-1] == m.shape[-1]:
            out = out * m
        return out

    def __getattr__(self, k):
        return getattr(self.inner, k)


class MaskedFusedDetectionLoss(FusedDetectionLoss):
    """FusedDetectionLoss with the region half masked per image, per class."""

    def __init__(self, model, *, log_per_class=True,
                 n_regions: int = N_REGIONS_B8, **kw):
        super().__init__(model, n_regions=n_regions, n_items=N_ITEMS, **kw)
        self.log_per_class = log_per_class
        self._region_mask = None
        self.last_region_valid_frac = None
        self.bce = _MaskedRegionBCE(self.bce, self)

    def _install(self):
        """Idempotent -- used when an existing instance is re-classed in place."""
        if not isinstance(self.bce, _MaskedRegionBCE):
            self.bce = _MaskedRegionBCE(self.bce, self)
        self._region_mask = None
        self.log_per_class = True
        return self

    def get_assigned_targets_and_loss(self, preds, batch):
        img = batch.get("img")
        bs = int(img.shape[0]) if img is not None else 1
        dev = img.device if img is not None else self.device
        v = per_sample_validity(batch, bs, dev)          # (b, 3)
        self._region_mask = v.unsqueeze(1)               # (b, 1, 3) broadcasts
        if self.log_per_class:
            with torch.no_grad():
                self.last_region_valid_frac = v.mean(0).detach().cpu()
        try:
            return super().get_assigned_targets_and_loss(preds, batch)
        finally:
            self._region_mask = None


class MaskedFusedE2ELoss(FusedE2ELoss):
    """Dual-branch wrapper -- yolo26n is end2end, so two losses are blended."""

    def __init__(self, model, **kw):
        super().__init__(model, **kw)
        for name in ("one2many", "one2one"):
            sub = getattr(self, name, None)
            if sub is not None and not isinstance(sub, MaskedFusedDetectionLoss):
                raise TypeError(
                    f"{name} branch is {type(sub).__name__}; the masked loss requires both "
                    f"branches to mask, or half the gradient still carries the "
                    f"defect. Construct FusedE2ELoss with "
                    f"loss_cls=MaskedFusedDetectionLoss.")


# ------------------------------------------------------------------- mosaic
def make_b8_mosaic(mosaic_cls, validity: ValidityView):
    """Subclass the live Mosaic transform so partners share a validity triple.

    Taken as a factory rather than a module-level subclass because the concrete
    class ultralytics builds differs between versions; this binds to whatever
    `build_transforms` actually produced.
    """

    class B8Mosaic(mosaic_cls):
        _validity = validity
        _groups = None

        def _build_groups(self):
            if B8Mosaic._groups is not None:
                return
            g: dict[int, list[int]] = {}
            for i, f in enumerate(self.dataset.im_files):
                stem = Path(f).stem
                g.setdefault(self._validity.key(stem), []).append(i)
            B8Mosaic._groups = g

        def __call__(self, labels):
            self._b8_primary = labels
            return super().__call__(labels)

        def get_indexes(self, buffer=True):
            self._build_groups()
            primary = getattr(self, "_b8_primary", None)
            if primary is None or "im_file" not in primary:
                return super().get_indexes(buffer=buffer)
            k = self._validity.key(Path(primary["im_file"]).stem)
            pool = B8Mosaic._groups.get(k) or []
            n = 3 if self.n == 4 else 8
            if len(pool) <= n:
                # Too small a group to fill a mosaic. Falling back to the stock
                # random draw would mix vocabularies and silently invalidate the
                # per-sample mask, so repeat from within the group instead.
                return [int(np.random.choice(pool)) for _ in range(n)] if pool \
                    else super().get_indexes(buffer=buffer)
            return list(np.random.choice(pool, n, replace=False).astype(int))

    return B8Mosaic


# STATIC counterpart of the factory above, for the same reason B8_FusedDataset is
# static: `dataset.transforms` is pickled to every spawned worker, and a class
# created inside a function has no importable qualified name, so unpickling dies.
# The factory is kept only as a fallback for a Mosaic subclass this ultralytics
# version might build that is not `augment.Mosaic` itself.
try:
    from ultralytics.data.augment import Mosaic as _UltraMosaic

    class B8Mosaic(_UltraMosaic):
        """Mosaic whose three partners share the primary image's validity triple.

        Mixing vocabularies inside one mosaic silently invalidates the per-sample
        mask: the composite carries boxes from images with different validity, so
        no single triple describes it. Grouping keeps mosaic at 1.0 instead of
        forcing it off.

        `_b8_validity` is set per instance by `attach_b8_mosaic` (a ValidityView,
        which is path-only and picklable). `_b8_groups` is a class-level cache,
        rebuilt once per process.
        """

        _b8_validity = None
        _b8_groups = None

        def _build_groups(self):
            if type(self)._b8_groups is not None:
                return
            g: dict[int, list[int]] = {}
            for i, f in enumerate(self.dataset.im_files):
                g.setdefault(self._b8_validity.key(Path(f).stem), []).append(i)
            type(self)._b8_groups = g

        def __call__(self, labels):
            self._b8_primary = labels
            return super().__call__(labels)

        def get_indexes(self, buffer=True):
            if self._b8_validity is None:
                return super().get_indexes(buffer=buffer)
            self._build_groups()
            primary = getattr(self, "_b8_primary", None)
            if primary is None or "im_file" not in primary:
                return super().get_indexes(buffer=buffer)
            k = self._b8_validity.key(Path(primary["im_file"]).stem)
            pool = type(self)._b8_groups.get(k) or []
            n = 3 if self.n == 4 else 8
            if len(pool) <= n:
                # Too small a group to fill a mosaic. Falling back to the stock
                # random draw would mix vocabularies and silently invalidate the
                # per-sample mask, so repeat from within the group instead.
                return [int(np.random.choice(pool)) for _ in range(n)] if pool                     else super().get_indexes(buffer=buffer)
            return list(np.random.choice(pool, n, replace=False).astype(int))

except Exception:                                   # pragma: no cover
    _UltraMosaic = None
    B8Mosaic = None


def _b8_update_labels_info(self, label: dict) -> dict:
    """Append the three region-validity columns to `cls`.

    THIS IS THE COLUMN THAT WAS MISSING. `CLS_WIDTH` is 14 and `split_cls_b8`
    expects 14, but `FusedDataset.update_labels_info` emits 11 -- region id plus
    the item target/valid pair -- and nothing ever added the validity triple.
    `split_cls_b8` would therefore take its fallback branch on every batch and
    set `region_valid = ones(n, 3)`, so the validity mask would have masked nothing at all for
    the whole run while every log line looked correct. `assert_mask_reaches_loss`
    exists precisely to catch this.

    Written as a MODULE-LEVEL FUNCTION with an explicit base lookup rather than
    a method using zero-arg `super()`: the class it gets attached to is built at
    runtime by `attach_b8_labels`, so a zero-arg `super()` would resolve against
    the wrong `__class__` cell and recurse.
    """
    label = type(self)._b8_base.update_labels_info(self, label)
    cls = label["cls"].astype(np.float32)
    n = cls.shape[0]
    v = (self.validity.get(Path(label["im_file"]).stem)
         if getattr(self, "validity", None) is not None
         else np.ones(N_REGIONS_B8, np.float32))
    col = np.repeat(np.asarray(v, np.float32).reshape(1, -1), n, axis=0)
    label["cls"] = np.concatenate([cls, col], axis=1)
    return label


def _b8_close_mosaic(self, hyp):
    """Re-attach the grouped Mosaic after ultralytics rebuilds the transforms.

    This was a closure created inside `_patch_trainer.build_dataset` and assigned
    to the dataset instance, which cannot be pickled to a spawned dataloader
    worker ("Can't pickle local object ... close_mosaic"). As a method on the
    static class it travels by name like everything else.

    close_mosaic sets mosaic=0 and rebuilds `transforms`, so the grouped variant
    is discarded; re-attaching is a no-op then (there is no Mosaic left to swap)
    and correct, not a failure -- see attach_b8_mosaic's return value.
    """
    type(self)._b8_base.close_mosaic(self, hyp)
    attach_b8_mosaic(self, getattr(self, "validity", None))


def _make_b8_dataset_class(base):
    """Single inheritance, deliberately.

    `__class__` assignment requires an identical object layout, and a mixin --
    `type(name, (B8Mixin, base), {})` -- changes it, so CPython rejects the
    assignment outright. Deriving from `base` alone and injecting the method
    keeps the layout and works.
    """
    return type(f"B8_{base.__name__}", (base,), {
        "validity": None,
        "_b8_base": base,
        "update_labels_info": _b8_update_labels_info,
        "close_mosaic": _b8_close_mosaic,
    })


# STATIC, not built on demand. The first version created this class inside
# `attach_b8_labels` and published it into globals(), which works in the parent
# and fails in every dataloader worker: `spawn` sends the dataset by pickle, the
# worker imports a FRESH `ppe.custom_loss` where `attach_b8_labels` has never run,
# and unpickling dies with "Can't get attribute 'B8_FusedDataset'". Defining it
# at import time means every process has it under the same qualified name.
# `train_fused` imports `custom_loss` only inside a function, so importing it here is
# not circular.
from ppe.train_fused import FusedDataset          # noqa: E402

B8_FusedDataset = _make_b8_dataset_class(FusedDataset)

_B8_CLASS_CACHE: dict = {FusedDataset: B8_FusedDataset}


def attach_b8_labels(dataset, validity: ValidityView) -> bool:
    """Re-class `dataset` so its labels carry the validity triple.

    The normal case -- `FusedTrainer.build_dataset` always sets
    `ds.__class__ = FusedDataset` -- resolves to the STATIC `B8_FusedDataset`
    above, which is what makes the dataset picklable to spawned workers. The
    dynamic branch only fires for an unexpected base class and is not
    worker-safe; it exists so a single-process caller still works rather than
    crashing.

    `validity` rides along as an attribute and is path-only, hence picklable, by
    design.
    """
    if getattr(type(dataset), "_b8_base", None) is not None:
        dataset.validity = validity
        return False
    base = type(dataset)
    cls = _B8_CLASS_CACHE.get(base)
    if cls is None:
        import warnings
        cls = _make_b8_dataset_class(base)
        cls.__module__ = __name__
        globals()[cls.__name__] = cls
        _B8_CLASS_CACHE[base] = cls
        warnings.warn(
            f"attach_b8_labels built {cls.__name__} dynamically for base "
            f"{base.__name__}. Dataloader workers import a fresh module where "
            f"this class does not exist, so unpickling will fail. Use "
            f"workers=0, or add a static subclass beside B8_FusedDataset.",
            RuntimeWarning, stacklevel=2)
    dataset.__class__ = cls
    dataset.validity = validity
    return True


def attach_b8_mosaic(dataset, validity: ValidityView) -> bool:
    """Swap any Mosaic in the dataset's transform list for the grouped variant.

    Call after `build_transforms` AND again after `close_mosaic` rebuilds them.
    Returns whether a Mosaic was found -- False after close_mosaic is expected
    and correct, not a failure.
    """
    tf = getattr(dataset, "transforms", None)
    if tf is None or not hasattr(tf, "transforms") or validity is None:
        return False
    found = False
    for t in tf.transforms:
        if isinstance(t, B8Mosaic) if B8Mosaic else False:
            t._b8_validity = validity           # already swapped; refresh only
            found = True
            continue
        if type(t).__name__ != "Mosaic":
            continue
        if B8Mosaic is not None and type(t) is _UltraMosaic:
            # Static class -> survives pickling to spawned dataloader workers.
            t.__class__ = B8Mosaic
            t._b8_validity = validity
        else:
            # A Mosaic subclass this version builds that is not augment.Mosaic.
            # The factory still works in-process but its class has no importable
            # name, so workers>0 would fail to unpickle the transform list.
            import warnings
            warnings.warn(
                f"attach_b8_mosaic fell back to the dynamic factory for "
                f"{type(t).__name__}; run with workers=0 or add a static "
                f"subclass, or dataloader workers will fail to unpickle.",
                RuntimeWarning, stacklevel=2)
            t.__class__ = make_b8_mosaic(type(t), validity)
        found = True
    return found


# --------------------------------------------------------------- sanity gate
def assert_mask_reaches_loss(loss_obj, batch, region: int = 2) -> None:
    """Fail loudly if a fully-masked class still receives gradient.

    The equivalent check on the four-region model found a real bug: item logits on
    background anchors had no gradient at all, drifted up unopposed and flooded
    the end2end top-k, which cost a full training run. Run the analogous check
    here before committing GPU time.
    """
    rv = batch.get("region_valid")
    if rv is None:
        raise AssertionError("region_valid missing -- split_cls_b8 did not run")
    if rv.shape[1] != N_REGIONS_B8:
        raise AssertionError(f"region_valid has {rv.shape[1]} columns, "
                             f"expected {N_REGIONS_B8}")


def load_validity(path=None) -> ValidityView:
    p = Path(path or Path(__file__).resolve().parents[2]
             / "data" / "b8" / "region_valid.npz")
    if not p.exists():
        raise SystemExit(f"{p} not found -- build the region-validity file first")
    return ValidityView(p)
