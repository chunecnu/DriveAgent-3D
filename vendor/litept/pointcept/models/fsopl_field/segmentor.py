"""Continuous Range-conditioned prototype-field segmentor."""

import torch
from torch.nn import functional as F

from pointcept.engines.hooks.default import HookBase
from pointcept.models.builder import MODELS
from pointcept.models.default import DefaultSegmentorV2
from pointcept.models.utils.structure import Point
from pointcept.models.fsopl_v2.range_adapter import GenericResidualAdapter, RangeGatedResidualAdapter
from pointcept.models.fsopl_v2.range_basis import LocalLinearRangeBasis

from .losses import continuous_range_prototype_loss
from .memory import ContinuousRangePrototypeMemory


@MODELS.register_module()
class ContinuousRangeFieldSegmentor(DefaultSegmentorV2, HookBase):
    def __init__(
        self,
        num_classes,
        backbone_out_channels,
        prototype_range_nodes,
        adapter_range_nodes=None,
        backbone=None,
        criteria=None,
        adapter_mode="range",
        adapter_hidden_dim=32,
        enable_prototype=True,
        bandwidth=4.0,
        memory_half_life=700.0,
        kappa=None,
        kappa_ratio=1.0 / 3.0,
        prototype_temperature=0.15,
        lambda_R=0.1,
        query_chunk_size=32768,
        kernel_radius=0.0,
        range_control="real",
        constant_range=0.0,
        eps=1e-8,
    ):
        super().__init__(num_classes, backbone_out_channels, backbone, criteria)
        if adapter_mode not in ("none", "generic", "range"):
            raise ValueError("adapter_mode must be none, generic or range")
        if range_control not in ("real", "shuffle", "constant"):
            raise ValueError("range_control must be real, shuffle or constant")
        if lambda_R < 0 or prototype_temperature <= 0:
            raise ValueError("invalid prototype loss settings")
        if adapter_range_nodes is None:
            adapter_range_nodes = prototype_range_nodes
        self.num_classes = int(num_classes)
        self.channels = int(backbone_out_channels)
        self.adapter_mode = adapter_mode
        self.adapter_basis = LocalLinearRangeBasis(adapter_range_nodes)
        if adapter_mode == "range":
            self.adapter = RangeGatedResidualAdapter(
                self.channels, len(adapter_range_nodes), adapter_hidden_dim
            )
        elif adapter_mode == "generic":
            self.adapter = GenericResidualAdapter(self.channels, adapter_hidden_dim)
        else:
            self.adapter = None
        self.enable_prototype = bool(enable_prototype)
        self.memory = (
            ContinuousRangePrototypeMemory(
                num_classes=self.num_classes,
                range_nodes=prototype_range_nodes,
                channels=self.channels,
                bandwidth=bandwidth,
                half_life=memory_half_life,
                kappa=kappa,
                kappa_ratio=kappa_ratio,
                query_chunk_size=query_chunk_size,
                kernel_radius=kernel_radius,
                eps=eps,
            )
            if self.enable_prototype
            else None
        )
        self.prototype_temperature = float(prototype_temperature)
        self.lambda_R = float(lambda_R)
        self.range_control = range_control
        self.constant_range = float(constant_range)
        self.eps = float(eps)
        self._pending = None
        self._accumulated = None
        self._step_scale = None
        self._step_output = None

    def before_step(self):
        if self.trainer is not None and self.trainer.cfg.enable_amp:
            self._step_scale = self.trainer.scaler.get_scale()

    def _condition(self, obs_range, offset):
        r = obs_range.float().reshape(-1)
        if self.range_control == "constant":
            return torch.full_like(r, self.constant_range)
        if self.range_control == "shuffle":
            r = r.clone()
            start = 0
            for end in offset.tolist():
                end = int(end)
                r[start:end] = r[start:end][torch.randperm(end - start, device=r.device)]
                start = end
        return r

    def forward(self, input_dict, return_point=False):
        if self.training and self.enable_prototype and self._pending is not None:
            raise RuntimeError("uncommitted prototype statistics; call ModelHook.after_step")
        if "obs_range" not in input_dict:
            raise KeyError("obs_range is required by ContinuousRangeFieldSegmentor")
        obs_range = input_dict["obs_range"].float().reshape(-1)
        point = self.backbone(Point(input_dict))
        if not isinstance(point, Point):
            raise TypeError("the backbone must return Point")
        while "pooling_parent" in point:
            parent = point.pop("pooling_parent")
            inverse = point.pop("pooling_inverse")
            parent.feat = torch.cat([parent.feat, point.feat[inverse]], dim=-1)
            point = parent
        feature = point.feat
        if feature.shape != (obs_range.numel(), self.channels):
            raise ValueError("backbone features and obs_range are not point aligned")
        conditioned_range = self._condition(obs_range, input_dict["offset"])
        alpha = self.adapter_basis(conditioned_range)
        if self.adapter_mode == "range":
            adapted = self.adapter(feature, alpha)
        elif self.adapter_mode == "generic":
            adapted = self.adapter(feature)
        else:
            adapted = feature
        logits = self.seg_head(adapted)
        if not torch.isfinite(adapted).all() or not torch.isfinite(logits).all():
            raise FloatingPointError("nonfinite features or logits")
        output = {}
        labels = None
        if "segment" in input_dict:
            labels = input_dict["segment"].long().reshape(-1)
            valid = (labels >= 0) & (labels < self.num_classes)
            labels = labels.masked_fill(~valid, -1)
            loss_seg = self.criteria(logits, labels) if valid.any() else logits.sum() * 0
            output["loss"] = loss_seg
        elif self.training:
            raise KeyError("training requires segment labels")
        if self.training:
            loss_proto = adapted.sum() * 0
            diagnostics = {
                "prototype_positive_similarity": loss_proto.detach(),
                "prototype_margin": loss_proto.detach(),
                "prototype_query_count": loss_proto.detach(),
                "prototype_support": loss_proto.detach(),
            }
            if self.enable_prototype:
                z = F.normalize(adapted.float(), dim=-1, eps=self.eps)
                loss_proto, diagnostics = continuous_range_prototype_loss(
                    z, labels, conditioned_range, self.memory, self.prototype_temperature
                )
                self._pending = (z.detach(), labels.detach(), conditioned_range.detach())
            loss = loss_seg + self.lambda_R * loss_proto
            if not torch.isfinite(loss):
                raise FloatingPointError("nonfinite total loss")
            output = dict(
                loss=loss,
                loss_seg=loss_seg.detach(),
                loss_proto=loss_proto.detach(),
                loss_total=loss.detach(),
                **diagnostics,
            )
            output["adapter_relative_norm"] = (
                (adapted.detach() - feature.detach()).float().norm(dim=-1)
                / (feature.detach().float().norm(dim=-1) + self.eps)
            ).mean()
            if self.memory is not None:
                output.update(self.memory.diagnostics())
            else:
                zero = loss.detach() * 0
                output.update(
                    node_valid_ratio=zero,
                    global_valid_ratio=zero,
                    support_mass_median=zero,
                    effective_kappa=zero,
                )
            output["prototype_memory_change"] = loss.detach() * 0
            self._step_output = output if self.enable_prototype else None
        elif "segment" in input_dict:
            output["seg_logits"] = logits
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
        if self.trainer is not None and getattr(self.trainer, "_gradient_accumulation_counter", 0):
            return
        skipped = (
            self._step_scale is not None
            and self.trainer is not None
            and self.trainer.scaler.get_scale() < self._step_scale
        )
        if not skipped:
            change_before = self.memory.feature_sum.clone()
            self.memory.update(*self._accumulated)
            change = (self.memory.feature_sum - change_before).norm()
            if self._step_output is not None:
                self._step_output["prototype_memory_change"] = change
        self._accumulated = None
        self._step_output = None
