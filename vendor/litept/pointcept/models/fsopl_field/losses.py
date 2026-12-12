"""Losses for the continuous Range-conditioned prototype field."""

import torch
import torch.distributed as dist
from torch.nn import functional as F


def continuous_range_prototype_loss(z, labels, obs_range, memory, temperature):
    if temperature <= 0:
        raise ValueError("prototype temperature must be positive")
    cosine, available, support = memory.similarities(z, obs_range)
    field_finite = (
        torch.isfinite(support).all() & torch.isfinite(cosine[available]).all()
    ).to(dtype=torch.int32)
    if dist.is_available() and dist.is_initialized():
        dist.all_reduce(field_finite, op=dist.ReduceOp.MIN)
    if not bool(field_finite):
        raise FloatingPointError("nonfinite continuous prototype field output")
    labels = labels.long().reshape(-1)
    valid_label = (labels >= 0) & (labels < cosine.shape[1])
    target = labels.clamp(0, cosine.shape[1] - 1)
    query = valid_label & available.gather(1, target[:, None]).squeeze(1)
    selected = cosine[query]
    selected_available = available[query]
    targets = labels[query]
    if query.any():
        logits = (selected / temperature).masked_fill(~selected_available, -torch.inf)
        loss_sum = F.cross_entropy(logits, targets, reduction="sum")
        with torch.no_grad():
            positive = selected.gather(1, targets[:, None]).squeeze(1)
            negative_mask = selected_available.clone()
            negative_mask.scatter_(1, targets[:, None], False)
            has_negative = negative_mask.any(-1)
            negative = selected.masked_fill(~negative_mask, -torch.inf).max(-1).values
            margin_sum = (positive[has_negative] - negative[has_negative]).sum()
    else:
        loss_sum = z.sum() * 0
        positive = z.new_zeros(0)
        has_negative = query.new_zeros(0)
        margin_sum = z.new_zeros(())
    packed = torch.stack(
        (
            loss_sum.detach(),
            query.sum().float(),
            positive.detach().sum(),
            margin_sum.detach(),
            has_negative.sum().float(),
            support[query]
            .gather(1, targets[:, None])
            .sum()
            .detach()
            if query.any()
            else z.new_zeros(()),
        )
    )
    world = 1
    if dist.is_available() and dist.is_initialized():
        world = dist.get_world_size()
        dist.all_reduce(packed)
    denominator = packed[1].clamp_min(1)
    loss = loss_sum * world / denominator
    loss = loss + (packed[0] / denominator - loss.detach())
    return loss, {
        "prototype_positive_similarity": packed[2] / denominator,
        "prototype_margin": packed[3] / packed[4].clamp_min(1),
        "prototype_query_count": packed[1],
        "prototype_support": packed[5] / denominator,
    }
