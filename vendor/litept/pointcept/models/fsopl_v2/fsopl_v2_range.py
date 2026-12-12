"""Single-stage Range-only FSOPL with post-backward historical EMA updates."""

import torch
from torch.nn import functional as F

from pointcept.engines.hooks.default import HookBase
from pointcept.models.builder import MODELS
from pointcept.models.default import DefaultSegmentorV2
from pointcept.models.utils.structure import Point
from .range_adapter import GenericResidualAdapter, RangeGatedResidualAdapter
from .range_basis import LocalLinearRangeBasis
from .range_prototype_memory import RangePrototypeMemory
from .losses import historical_prototype_loss


@MODELS.register_module()
class FSOPLv2RangeSegmentor(DefaultSegmentorV2, HookBase):
    def __init__(
        self, num_classes, backbone_out_channels, range_nodes, backbone=None,
        criteria=None, adapter_mode="range", adapter_hidden_dim=32,
        enable_prototype=True, prototype_momentum=0.99,
        prototype_temperature=0.15, lambda_R=0.1, range_control="real",
        constant_range=0.0, eps=1e-8,
    ):
        super().__init__(num_classes, backbone_out_channels, backbone, criteria)
        if adapter_mode not in ("none", "generic", "range"):
            raise ValueError("adapter_mode must be none, generic or range")
        if range_control not in ("real", "shuffle", "constant"):
            raise ValueError("range_control must be real, shuffle or constant")
        if lambda_R < 0 or prototype_temperature <= 0 or eps <= 0:
            raise ValueError("Invalid prototype loss settings")
        self.num_classes = num_classes
        self.channels = backbone_out_channels
        self.basis = LocalLinearRangeBasis(range_nodes)
        self.adapter_mode = adapter_mode
        self.adapter = None
        if adapter_mode == "range":
            self.adapter = RangeGatedResidualAdapter(backbone_out_channels, len(range_nodes), adapter_hidden_dim)
        elif adapter_mode == "generic":
            self.adapter = GenericResidualAdapter(backbone_out_channels, adapter_hidden_dim)
        self.enable_prototype = enable_prototype
        self.memory = RangePrototypeMemory(num_classes, len(range_nodes), backbone_out_channels,
                                           prototype_momentum, eps) if enable_prototype else None
        self.prototype_temperature = prototype_temperature
        self.lambda_R = lambda_R
        self.range_control = range_control
        self.constant_range = constant_range
        self.eps = eps
        self._pending = None
        self._accumulated = None
        self._step_scale = None
        self._step_output = None

    def before_step(self):
        if self.trainer.cfg.enable_amp:
            self._step_scale = self.trainer.scaler.get_scale()

    def _condition(self, obs_range, offset):
        r = obs_range.float().reshape(-1)
        if self.range_control == "constant":
            return torch.full_like(r, self.constant_range)
        if self.range_control == "shuffle":
            r = r.clone()
            start = 0
            for end in offset.tolist():
                r[start:end] = r[start:end][torch.randperm(end-start, device=r.device)]
                start = end
        return r

    def forward(self, input_dict, return_point=False):
        if self.training and self.enable_prototype and self._pending is not None:
            raise RuntimeError("Uncommitted prototype statistics: call ModelHook.after_step after backward")
        if "obs_range" not in input_dict:
            raise KeyError("obs_range is required from RTPSEGRangeDataset before augmentation")
        obs_range = input_dict["obs_range"]
        point = self.backbone(Point(input_dict))
        if not isinstance(point, Point):
            raise TypeError("FSOPLv2RangeSegmentor requires a point-returning backbone")
        while "pooling_parent" in point:
            parent = point.pop("pooling_parent")
            inverse = point.pop("pooling_inverse")
            parent.feat = torch.cat([parent.feat, point.feat[inverse]], dim=-1)
            point = parent
        feature = point.feat
        if feature.shape != (obs_range.numel(), self.channels):
            raise ValueError("Backbone features and sampled obs_range must be point-aligned")
        alpha = self.basis(self._condition(obs_range, input_dict["offset"]))
        if self.adapter_mode == "range":
            adapted = self.adapter(feature, alpha)
        elif self.adapter_mode == "generic":
            adapted = self.adapter(feature)
        else:
            adapted = feature
        logits = self.seg_head(adapted)
        if not torch.isfinite(logits).all() or not torch.isfinite(adapted).all():
            raise FloatingPointError("Nonfinite FSOPL-v2 features or logits")
        output = {}
        if "segment" in input_dict:
            labels = input_dict["segment"].long().reshape(-1)
            label_valid = (labels >= 0) & (labels < self.num_classes)
            labels = labels.masked_fill(~label_valid, -1)
            loss_seg = self.criteria(logits, labels) if label_valid.any() else logits.sum()*0
            output["loss"] = loss_seg
        elif self.training:
            raise KeyError("Training requires segment labels")
        if self.training:
            loss_proto = adapted.sum()*0
            diagnostics = {
                "prototype_positive_similarity": loss_proto.detach(),
                "prototype_margin": loss_proto.detach(),
            }
            if self.enable_prototype:
                z = F.normalize(adapted.float(), dim=-1, eps=self.eps)
                loss_proto, diagnostics = historical_prototype_loss(
                    z, labels, alpha, self.memory, self.prototype_temperature)
                # Only detached observations are staged. Active memory is untouched
                # until the existing Trainer has finished backward/optimizer.step.
                self._pending = (z.detach(), labels.detach(), alpha.detach())
            loss = loss_seg + self.lambda_R * loss_proto
            if not torch.isfinite(loss):
                raise FloatingPointError("Nonfinite FSOPL-v2 loss")
            output = dict(loss=loss, loss_seg=loss_seg.detach(), loss_proto=loss_proto.detach(),
                          loss_total=loss.detach(), **diagnostics)
            output["adapter_relative_norm"] = (
                (adapted.detach()-feature.detach()).float().norm(dim=-1)
                / (feature.detach().float().norm(dim=-1)+self.eps)).mean()
            output["prototype_valid_ratio"] = self.memory.prototype_valid.float().mean() if self.memory else loss.detach()*0
            output["prototype_update_count"] = self.memory.prototype_update_count.float().mean() if self.memory else loss.detach()*0
            output["prototype_memory_change"] = loss.detach()*0
            self._step_output = output if self.enable_prototype else None
        else:
            output["seg_logits"] = logits
        if return_point:
            point.feat = adapted
            output["point"] = point
        return output

    @torch.no_grad()
    def after_step(self):
        if not self.enable_prototype or self._pending is None:
            return
        sums, weights = self.memory.statistics(*self._pending)
        self._pending = None
        if self._accumulated is None:
            self._accumulated = (sums, weights)
        else:
            self._accumulated[0].add_(sums)
            self._accumulated[1].add_(weights)
        # Under gradient accumulation, all microbatches use the same old memory.
        if self.trainer is not None and getattr(self.trainer, "_gradient_accumulation_counter", 0):
            return
        skipped = (self._step_scale is not None and self.trainer is not None
                   and self.trainer.scaler.get_scale() < self._step_scale)
        if not skipped:
            change = self.memory.update(*self._accumulated)
            if self._step_output is not None:
                self._step_output["prototype_memory_change"] = change
                self._step_output["prototype_update_count"] = self.memory.prototype_update_count.float().mean()
        self._accumulated = None
        self._step_output = None


# Importing the new model registers its independent evaluator without changing
# the existing hooks or evaluator implementation.
from pointcept.engines.hooks.fsopl_range import FSOPLRangeEvaluator  # noqa: E402,F401
