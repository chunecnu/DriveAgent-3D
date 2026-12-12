import torch
import torch.nn as nn
import torch.nn.functional as F

from pointcept.engines.hooks.default import HookBase
from pointcept.models.builder import MODELS
from pointcept.models.default import DefaultSegmentorV2
from pointcept.models.semantic_observation_prototype import (
    ConditionalResidualGenerator,
    ObservationEncoder,
    ObservationPrototypeBank,
    ObservationRouter,
    ResidualCorrector,
    SemanticAnchorBank,
    diversity_loss,
    residual_loss,
)
from pointcept.models.utils.structure import Point


@MODELS.register_module()
class FSOPLSegmentor(DefaultSegmentorV2, HookBase):
    """FSOPL wrapper around an unchanged Pointcept backbone."""

    def __init__(
        self,
        num_classes,
        backbone_out_channels,
        backbone=None,
        criteria=None,
        enable_semantic_anchor=True,
        enable_observation_module=True,
        enable_observation_basis=True,
        enable_router=True,
        enable_residual_generator=True,
        enable_canonicalization=False,
        prototype_dim=64,
        num_observation_prototypes=8,
        num_observation_basis=None,
        semantic_temperature=0.1,
        observation_temperature=0.1,
        lambda_sem=0.2,
        lambda_obs=0.5,
        lambda_div=0.01,
        prototype_warmup_epochs=0,
        canonicalization_ramp_epochs=0,
        residual_target_type="anchor",
        obs_loss_type="cosine",
        residual_condition_type="feature",
        detach_soft_anchor_for_residual=True,
        return_fsopl_analysis=False,
        fail_on_nonfinite=False,
        current_epoch=0,
        **kwargs,
    ):
        super().__init__(
            num_classes,
            backbone_out_channels,
            backbone,
            criteria,
            **kwargs,
        )
        self.num_classes = num_classes
        self.enable_semantic_anchor = enable_semantic_anchor
        self.enable_observation_module = enable_observation_module
        self.enable_observation_basis = (
            enable_observation_basis and enable_observation_module
        )
        self.enable_router = enable_router
        self.enable_residual_generator = enable_residual_generator
        self.enable_canonicalization = enable_canonicalization
        self.lambda_sem = lambda_sem
        self.lambda_obs = lambda_obs
        self.lambda_div = lambda_div
        self.prototype_warmup_epochs = prototype_warmup_epochs
        self.canonicalization_ramp_epochs = canonicalization_ramp_epochs
        self.residual_target_type = residual_target_type
        self.obs_loss_type = obs_loss_type
        self.residual_condition_type = residual_condition_type
        self.detach_soft_anchor_for_residual = detach_soft_anchor_for_residual
        self.return_fsopl_analysis = return_fsopl_analysis
        self.fail_on_nonfinite = fail_on_nonfinite
        self.current_epoch = current_epoch
        self.current_iteration = -1
        self.prototype_dim = prototype_dim
        self.semantic = SemanticAnchorBank(
            backbone_out_channels,
            prototype_dim,
            num_classes,
            semantic_temperature,
        )
        self.observation_encoder = ObservationEncoder(1, prototype_dim)
        num_observation_basis = (
            num_observation_prototypes
            if num_observation_basis is None
            else num_observation_basis
        )
        self.observation_basis = ObservationPrototypeBank(
            num_observation_basis, prototype_dim
        )
        self.router = ObservationRouter(observation_temperature)
        self.residual_generator = ConditionalResidualGenerator(
            prototype_dim, prototype_dim
        )
        self.canonicalizer = ResidualCorrector(
            prototype_dim,
            prototype_dim,
            anchor_dim=(
                prototype_dim if residual_condition_type == "soft_anchor" else None
            ),
        )
        self.back_projection = nn.Linear(prototype_dim, backbone_out_channels)

    def set_epoch(self, epoch):
        self.current_epoch = int(epoch)

    def set_iteration(self, iteration):
        self.current_iteration = int(iteration)

    def before_epoch(self):
        self.set_epoch(self.trainer.epoch)

    def before_step(self):
        self.set_iteration(self.trainer.comm_info["iter"])

    def _canonicalization_beta(self):
        if self.current_epoch < self.prototype_warmup_epochs:
            return 0.0
        if self.canonicalization_ramp_epochs <= 0:
            return 1.0
        return min(
            1.0,
            (self.current_epoch - self.prototype_warmup_epochs + 1)
            / self.canonicalization_ramp_epochs,
        )

    def _descriptor(self, input_dict, coord):
        descriptor = input_dict.get("observation_descriptor")
        if descriptor is None:
            descriptor = ObservationEncoder.descriptor(
                coord,
                input_dict.get("offset"),
            )
        return descriptor.float()

    def forward(self, input_dict, return_point=False):
        point = self.backbone(Point(input_dict))
        if isinstance(point, Point):
            while "pooling_parent" in point.keys():
                parent = point.pop("pooling_parent")
                inverse = point.pop("pooling_inverse")
                if inverse.numel() and (
                    inverse.min() < 0 or inverse.max() >= point.feat.shape[0]
                ):
                    raise RuntimeError(
                        "LitePT pooling inverse is out of range: "
                        f"min={int(inverse.min())}, max={int(inverse.max())}, "
                        f"feature_points={point.feat.shape[0]}"
                    )
                parent.feat = torch.cat([parent.feat, point.feat[inverse]], dim=-1)
                point = parent
            feature, coord = point.feat, point.coord
        else:
            feature, coord = point, input_dict["coord"]

        embedding, semantic_logits = self.semantic(feature)
        basis = (
            self.observation_basis()
            if self.enable_observation_basis
            else torch.zeros(
                1,
                self.prototype_dim,
                device=feature.device,
                dtype=feature.dtype,
            )
        )
        descriptor = self._descriptor(input_dict, coord)
        encoded = self.observation_encoder(descriptor)
        if self.enable_router and self.enable_observation_basis:
            observation_mix, routing, entropy, top = self.router(encoded, basis)
        else:
            observation_mix = encoded
            routing = torch.ones(
                feature.shape[0], 1, device=feature.device, dtype=feature.dtype
            )
            entropy = torch.zeros(
                feature.shape[0], device=feature.device, dtype=feature.dtype
            )
            top = torch.zeros(
                feature.shape[0], 2, device=feature.device, dtype=torch.long
            )

        semantic_probability = F.softmax(semantic_logits, dim=-1)
        normalized_anchors = F.normalize(self.semantic.anchors, dim=-1)
        soft_anchor = semantic_probability @ normalized_anchors
        residual_condition = (
            soft_anchor.detach()
            if self.detach_soft_anchor_for_residual
            else soft_anchor
        )
        if self.residual_condition_type == "soft_anchor":
            residual = (
                self.residual_generator(residual_condition, observation_mix)
                if self.enable_residual_generator
                else torch.zeros_like(embedding)
            )
        else:
            residual = (
                self.residual_generator(embedding, observation_mix)
                if self.enable_residual_generator
                else torch.zeros_like(embedding)
            )

        canonical = embedding
        alpha = torch.zeros_like(embedding)
        beta = embedding.new_tensor(self._canonicalization_beta())
        canonicalization_delta = torch.zeros_like(embedding)
        if self.enable_observation_module and self.enable_residual_generator:
            if self.residual_condition_type == "soft_anchor":
                gated_canonical, alpha = self.canonicalizer(
                    embedding,
                    observation_mix,
                    residual,
                    residual_condition,
                )
            else:
                gated_canonical, alpha = self.canonicalizer(
                    embedding, observation_mix, residual
                )
            canonicalization_delta = beta * (embedding - gated_canonical)
            if self.enable_canonicalization:
                canonical = embedding - canonicalization_delta

        seg_feature = (
            self.back_projection(canonical)
            if self.enable_observation_module and self.enable_residual_generator
            else feature
        )
        seg_logits = self.seg_head(seg_feature)

        if self.training:
            segment = input_dict["segment"].long()
            valid = (segment >= 0) & (segment < self.num_classes)
            segment_for_loss = segment.masked_fill(~valid, -1)
            loss_seg = self.criteria(seg_logits, segment_for_loss)
            loss_sem = loss_seg.new_zeros(())
            loss_obs = loss_seg.new_zeros(())
            loss_div = loss_seg.new_zeros(())
            if self.enable_semantic_anchor and valid.any():
                loss_sem = F.cross_entropy(semantic_logits[valid], segment[valid])

            active = self.current_epoch >= self.prototype_warmup_epochs
            if (
                active
                and self.enable_observation_module
                and self.enable_residual_generator
                and valid.any()
            ):
                labels = segment[valid]
                with torch.no_grad():
                    anchor = F.normalize(self.semantic.anchors, dim=-1)[labels]
                    target = embedding.detach()[valid]
                    target_norm = target.norm(dim=-1, keepdim=True)
                    anchor.mul_(target_norm)
                    target.sub_(anchor)
                loss_obs = residual_loss(
                    residual[valid], target, self.obs_loss_type
                )
            if (
                active
                and self.enable_observation_module
                and self.enable_observation_basis
            ):
                loss_div = diversity_loss(self.observation_basis.basis)

            loss = (
                loss_seg
                + self.lambda_sem * loss_sem
                + self.lambda_obs * loss_obs
                + self.lambda_div * loss_div
            )
            components = {
                "seg": loss_seg,
                "semantic": loss_sem,
                "observation": loss_obs,
                "diversity": loss_div,
                "seg_logits": seg_logits,
                "semantic_logits": semantic_logits,
                "embedding": embedding,
                "observation_embedding": encoded,
                "residual": residual,
                "routing": routing,
                "observation_mix": observation_mix,
                "semantic_probability": semantic_probability,
                "soft_semantic_anchor": soft_anchor,
                "alpha": alpha,
                "canonical": canonical,
            }
            invalid_components = [
                name
                for name, value in components.items()
                if not torch.isfinite(value).all()
            ]
            invalid_batch = bool(invalid_components)
            if invalid_batch:
                message = (
                    f"Non-finite FSOPL tensor at epoch={self.current_epoch}, "
                    f"iteration={self.current_iteration}: "
                    + ", ".join(invalid_components)
                )
                if self.fail_on_nonfinite:
                    raise FloatingPointError(message)
                loss = seg_logits.sum() * 0.0

            output = {
                "loss": loss,
                "routing_entropy": entropy.mean(),
                "routing_max_weight": routing.max(dim=-1).values.mean(),
                "correction_gate": alpha.mean(),
                "semantic_confidence": semantic_probability.max(dim=-1).values.mean(),
                "soft_anchor_norm": soft_anchor.norm(dim=-1).mean(),
                "residual_norm": residual.norm(dim=-1).mean(),
                "canonicalization_delta_norm": canonicalization_delta.norm(
                    dim=-1
                ).mean(),
                "canonicalization_ratio": (
                    canonicalization_delta.norm(dim=-1)
                    / embedding.norm(dim=-1).clamp_min(1e-6)
                ).mean(),
                "canonicalization_beta": beta,
                "invalid_batch": loss.new_tensor(float(invalid_batch)),
                "loss_seg": torch.nan_to_num(loss_seg.detach()),
                "loss_sem": torch.nan_to_num(loss_sem.detach()),
                "loss_obs": torch.nan_to_num(loss_obs.detach()),
                "loss_div": torch.nan_to_num(loss_div.detach()),
                "invalid_seg": loss.new_tensor(
                    float(not torch.isfinite(loss_seg).all())
                ),
                "invalid_sem": loss.new_tensor(
                    float(not torch.isfinite(loss_sem).all())
                ),
                "invalid_obs": loss.new_tensor(
                    float(not torch.isfinite(loss_obs).all())
                ),
                "invalid_div": loss.new_tensor(
                    float(not torch.isfinite(loss_div).all())
                ),
                "invalid_seg_logits": loss.new_tensor(
                    float(not torch.isfinite(seg_logits).all())
                ),
                "invalid_embedding": loss.new_tensor(
                    float(not torch.isfinite(embedding).all())
                ),
                "invalid_obs_embedding": loss.new_tensor(
                    float(not torch.isfinite(encoded).all())
                ),
                "invalid_residual": loss.new_tensor(
                    float(not torch.isfinite(residual).all())
                ),
            }
            if invalid_batch:
                output["invalid_component_count"] = loss.new_tensor(
                    float(len(invalid_components))
                )
        elif "segment" in input_dict:
            segment = input_dict["segment"].long()
            valid = (segment >= 0) & (segment < self.num_classes)
            segment_for_loss = segment.masked_fill(~valid, -1)
            output = {
                "loss": self.criteria(seg_logits, segment_for_loss),
                "seg_logits": seg_logits,
            }
        else:
            output = {"seg_logits": seg_logits}

        if not self.training and self.fail_on_nonfinite:
            analysis_components = {
                "embedding": embedding,
                "semantic_logits": semantic_logits,
                "semantic_probability": semantic_probability,
                "soft_semantic_anchor": soft_anchor,
                "observation_embedding": encoded,
                "routing_weight": routing,
                "observation_mix": observation_mix,
                "predicted_residual": residual,
                "alpha": alpha,
                "corrected_embedding": canonical,
                "seg_logits": seg_logits,
            }
            invalid_components = [
                name
                for name, value in analysis_components.items()
                if not torch.isfinite(value).all()
            ]
            if invalid_components:
                raise FloatingPointError(
                    f"Non-finite FSOPL tensor at epoch={self.current_epoch}, "
                    f"iteration={self.current_iteration}: "
                    + ", ".join(invalid_components)
                )

        if not self.training and self.return_fsopl_analysis:
            output.update(
                {
                    "semantic_probability": semantic_probability,
                    "soft_semantic_anchor": soft_anchor,
                    "routing_weight": routing,
                    "routing_entropy": entropy,
                    "top1_basis": top[:, 0],
                    "top2_basis": top[:, -1],
                    "alpha": alpha,
                    "residual_norm": residual.norm(dim=-1),
                    "canonicalization_delta": canonicalization_delta,
                }
            )
        if return_point:
            output["point"] = point
        return output
