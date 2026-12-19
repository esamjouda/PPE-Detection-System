#!/usr/bin/env python
"""PPE Detection System script."""
from __future__ import annotations

import inspect

import torch
import torch.nn as nn
from ultralytics.utils.loss import E2ELoss, v8DetectionLoss
from ultralytics.utils.tal import make_anchors

N_REGIONS = 4
N_ITEMS = 5


def assert_parent_shape() -> None:
    """Fail at construction if the vendored assumptions no longer hold."""
    src = inspect.getsource(v8DetectionLoss.get_assigned_targets_and_loss)
    required = [
        "self.assigner(",              # assignment still happens here
        "target_scores",               # and still returns these names
        "target_gt_idx",
        "self.bce(pred_scores",        # cls term still a per-element BCE map
        "self.class_weights",          # native per-class weighting still present
    ]
    missing = [r for r in required if r not in src]
    if missing:
        raise RuntimeError(
            "ultralytics v8DetectionLoss has changed shape; FusedDetectionLoss "
            f"is copied from it and must be re-derived. Missing: {missing}")


class FusedDetectionLoss(v8DetectionLoss):
    """Region loss as stock; item loss masked to KNOWN labels on foreground."""

    def __init__(self, model, item_pos_weight=None, item_gain: float = 1.0,
                 n_regions: int = N_REGIONS, n_items: int = N_ITEMS,
                 tal_topk: int = 10, tal_topk2=None):
        assert_parent_shape()
        # tal_topk is the number of candidate anchors the assigner may make
        # positive per GT. Raising it gives rare and small objects more positive
        # anchors, which is aimed squarely at torso (3.3% of boxes, 0.362
        # recall). It also changes assignment for every class, so it is a real
        # deviation from the baseline arms and is recorded as one.
        super().__init__(model, tal_topk=tal_topk, tal_topk2=tal_topk2)
        self.n_regions, self.n_items = n_regions, n_items
        if self.nc != n_regions + n_items:
            raise ValueError(f"model has nc={self.nc}, expected "
                             f"{n_regions + n_items} ({n_regions} region + "
                             f"{n_items} item)")
        # A dict here would silently order by insertion, so require a sequence
        # in the sidecar's ITEMS order and check its length. A transposed weight
        # vector trains every item against another item's imbalance and looks
        # entirely normal in the loss curve.
        pw = None
        if item_pos_weight is not None:
            if isinstance(item_pos_weight, dict):
                raise TypeError(
                    "pass item_pos_weight as a sequence in manifest['items'] "
                    "order, e.g. [m['item_pos_weight'][i] for i in m['items']] "
                    "-- a dict makes the ordering implicit")
            if len(item_pos_weight) != n_items:
                raise ValueError(f"item_pos_weight has {len(item_pos_weight)} "
                                 f"entries, expected {n_items}")
            pw = torch.as_tensor(item_pos_weight, dtype=torch.float32,
                                 device=self.device)
        # reduction="none" so the mask is applied per element, before any mean
        self.item_bce = nn.BCEWithLogitsLoss(reduction="none", pos_weight=pw)
        self.item_gain = float(item_gain)

    # -- the same scatter `preprocess` uses, applied to the item tensors so they
    #    land in the padded (bs, max_gt, .) layout target_gt_idx indexes into
    def _preprocess_items(self, batch, batch_size: int, max_gt: int):
        idx = batch["batch_idx"].view(-1).long().to(self.device)
        t = batch["item_target"].to(self.device).float().view(-1, self.n_items)
        v = batch["item_valid"].to(self.device).float().view(-1, self.n_items)
        out_t = torch.zeros(batch_size, max_gt, self.n_items, device=self.device)
        out_v = torch.zeros(batch_size, max_gt, self.n_items, device=self.device)
        if idx.numel():
            offsets = torch.zeros(batch_size + 1, dtype=torch.long,
                                  device=self.device)
            offsets.scatter_add_(0, idx + 1, torch.ones_like(idx))
            offsets = offsets.cumsum(0)
            within = torch.arange(idx.numel(), device=self.device) - offsets[idx]
            keep = within < max_gt
            out_t[idx[keep], within[keep]] = t[keep]
            out_v[idx[keep], within[keep]] = v[keep]
        return out_t, out_v

    def get_assigned_targets_and_loss(self, preds, batch):
        loss = torch.zeros(3, device=self.device)          # box, cls, dfl
        pred_distri, pred_scores = (
            preds["boxes"].permute(0, 2, 1).contiguous(),
            preds["scores"].permute(0, 2, 1).contiguous(),
        )
        anchor_points, stride_tensor = make_anchors(preds["feats"], self.stride, 0.5)
        dtype = pred_scores.dtype
        batch_size = pred_scores.shape[0]
        imgsz = torch.tensor(preds["feats"][0].shape[2:], device=self.device,
                             dtype=dtype) * self.stride[0]

        targets = torch.cat((batch["batch_idx"].view(-1, 1),
                             batch["cls"].view(-1, 1), batch["bboxes"]), 1)
        targets = self.preprocess(targets.to(self.device), batch_size,
                                  scale_tensor=imgsz[[1, 0, 1, 0]])
        gt_labels, gt_bboxes = targets.split((1, 4), 2)
        mask_gt = gt_bboxes.sum(2, keepdim=True).gt_(0.0)

        pred_bboxes = self.bbox_decode(anchor_points, pred_distri)

        _, target_bboxes, target_scores, fg_mask, target_gt_idx = self.assigner(
            pred_scores.detach().sigmoid(),
            (pred_bboxes.detach() * stride_tensor).type(gt_bboxes.dtype),
            anchor_points * stride_tensor,
            gt_labels, gt_bboxes, mask_gt,
        )
        target_scores_sum = max(target_scores.sum(), 1)

        # ---- region term: stock BCE over channels 0..3 --------------------
        r_logits = pred_scores[..., :self.n_regions]
        r_target = target_scores[..., :self.n_regions].to(dtype)
        r_bce = self.bce(r_logits, r_target)
        if self.class_weights is not None:
            # parent stores these as (1, 1, nc) -- slice the CLASS axis, not the
            # batch axis. `[:n_regions]` silently returns all nc weights and then
            # fails to broadcast 9 against 4.
            r_bce = r_bce * self.class_weights[..., :self.n_regions]
        loss_region = r_bce.sum() / target_scores_sum

        # ---- item term: masked BCE over channels 4..8, foreground only ----
        max_gt = gt_labels.shape[1]
        it_t, it_v = self._preprocess_items(batch, batch_size, max_gt)
        # target_gt_idx is (bs, anchors) into the padded GT axis
        gather = target_gt_idx.unsqueeze(-1).expand(-1, -1, self.n_items)
        a_t = it_t.gather(1, gather)
        a_v = it_v.gather(1, gather)

        # BACKGROUND anchors are supervised toward 0, exactly as stock YOLO
        # supervises every non-target class on every anchor -- and exactly as
        # the region half above already does.
        #
        # Supervising items on foreground only, which this did first, leaves
        # item logits on background with NO gradient at all. They drift up
        # unopposed, and because the end2end head argmaxes across all nine
        # channels they then dominate the output: 2,939 of 3,052 detections came
        # back as item classes, which can never match a region ground truth.
        # Region recall collapsed to 0.099 while precision rose to 0.945.
        #
        # This is NOT the defect the masking exists to prevent. That one is a
        # ground-truth box whose item label is missing being taught as absent --
        # a FOREGROUND anchor with an UNKNOWN label, which `a_v` still protects.
        # An anchor the assigner calls background is a different object.
        fg = fg_mask.unsqueeze(-1).to(a_t.dtype)
        a_t = a_t * fg                       # target 0 off the foreground
        a_v = a_v * fg + (1.0 - fg)          # validity on fg, full weight on bg
        i_logits = pred_scores[..., self.n_regions:]
        i_bce = self.item_bce(i_logits, a_t.to(dtype))
        # Same denominator as the region term, not a per-element mean. The
        # region half follows YOLO's convention -- BCE summed over every anchor
        # and class, divided by target_scores_sum -- so dividing the item half
        # by the same positive mass keeps the two on one scale and lets them
        # track each other as training progresses. `item_gain` then means what
        # it says instead of drifting with the supervised-dimension count.
        #
        # Measured at initialisation on a batch carrying positive item labels:
        # region 9.04, item 0.166, so the item half is ~1.8% of the cls term at
        # gain 1.0. Batches with NO positive items give a far smaller item term
        # -- BCE against all-zero targets at YOLO's cls bias init
        # (sigmoid ~8.7e-5) is genuinely near zero, which is correct behaviour
        # and not evidence of a scaling fault.
        denom = a_v.sum()
        loss_item = (i_bce * a_v).sum() / target_scores_sum
        # Split recorded so the invariant that matters stays checkable: an
        # UNKNOWN label on a FOREGROUND anchor must contribute exactly nothing.
        # Total item loss is no longer zero on a masked batch -- background is
        # supervised toward 0 -- so the foreground part has to be isolated.
        fg_contrib = (i_bce * (a_v * fg)).sum()

        loss[1] = loss_region + self.item_gain * loss_item

        if fg_mask.sum():
            loss[0], loss[2] = self.bbox_loss(
                pred_distri, pred_bboxes, anchor_points,
                target_bboxes / stride_tensor, target_scores,
                target_scores_sum, fg_mask, imgsz, stride_tensor,
            )

        loss[0] *= self.hyp.box
        loss[1] *= self.hyp.cls
        loss[2] *= self.hyp.dfl
        # stashed for the smoke test, which asserts on the split rather than on
        # the fused scalar
        self.last_terms = {"region": loss_region.detach(),
                           "item": loss_item.detach(),
                           "item_foreground": fg_contrib.detach(),
                           "n_item_supervised": denom.detach(),
                           "n_foreground_supervised": (a_v * fg).sum().detach()}
        return ((fg_mask, target_gt_idx, target_bboxes, anchor_points,
                 stride_tensor),
                loss, dict(zip(self.loss_names, loss.detach())))


class FusedE2ELoss(E2ELoss):
    """End-to-end wrapper, because yolo26n's head is dual-branch.

    yolo26n sets `end2end=True`, so `DetectionModel.init_criterion` returns
    `E2ELoss`, not `v8DetectionLoss`. E2ELoss holds TWO detection losses -- a
    one-to-many branch and a one-to-one branch -- and blends them with a weight
    that decays across training. Subclassing v8DetectionLoss alone therefore
    never runs: the head emits {'one2many', 'one2one'} and the parent's
    `loss()` looks for 'boxes'.

    Both baseline arms trained through this same dual-branch path, so keeping it is
    what preserves parity; only the loss each branch computes changes.

    Stock uses topk 10 / 7. `tal_topk` sets the one-to-many value and the
    one-to-one keeps the same 3-step offset beneath it.
    """

    def __init__(self, model, item_pos_weight=None, item_gain: float = 1.0,
                 tal_topk: int = 10, n_regions: int = N_REGIONS,
                 n_items: int = N_ITEMS):
        # `n_regions` defaults to 4 so the four-region model is unchanged. The final model retires `torso` and
        # passes 3. Without this parameter the sub-losses were always built with
        # 4 and rejected an nc=8 model outright -- and re-classing them to
        # MaskedFusedDetectionLoss afterwards could not help, because
        # construction fails first.
        super().__init__(model, loss_fn=v8DetectionLoss)
        self.one2many = FusedDetectionLoss(
            model, item_pos_weight=item_pos_weight, item_gain=item_gain,
            tal_topk=tal_topk, n_regions=n_regions, n_items=n_items)
        self.one2one = FusedDetectionLoss(
            model, item_pos_weight=item_pos_weight, item_gain=item_gain,
            tal_topk=max(tal_topk - 3, 1), tal_topk2=1,
            n_regions=n_regions, n_items=n_items)

    @property
    def last_terms(self):
        """Region/item split from the one-to-one branch, for the smoke test."""
        return getattr(self.one2one, "last_terms", None)
