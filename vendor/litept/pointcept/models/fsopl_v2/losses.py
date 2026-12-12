"""Masked historical prototype cross entropy, averaged over valid queries."""

import torch
import torch.distributed as dist
from torch.nn import functional as F


def historical_prototype_loss(z, labels, alpha, memory, temperature):
    if temperature <= 0:
        raise ValueError("prototype_temperature must be positive")
    cosine, available = memory.similarities(z, alpha)
    label_valid = (labels >= 0) & (labels < cosine.shape[1])
    target = labels.clamp(0, cosine.shape[1]-1)
    query = label_valid & available.gather(1, target[:, None]).squeeze(1)
    # Select supervised rows before softmax: all-masked rows must never enter CE.
    selected = cosine[query]
    selected_valid = available[query]
    targets = labels[query]
    if query.any():
        logits = (selected / temperature).masked_fill(~selected_valid, -torch.inf)
        loss_sum = F.cross_entropy(logits, targets, reduction="sum")
        with torch.no_grad():
            positive = selected.gather(1, targets[:, None]).squeeze(1)
            negative_valid = selected_valid.clone()
            negative_valid.scatter_(1, targets[:, None], False)
            has_negative = negative_valid.any(-1)
            negative = selected.masked_fill(~negative_valid, -torch.inf).max(-1).values
            margin_sum = (positive[has_negative]-negative[has_negative]).sum()
    else:
        loss_sum = z.sum() * 0
        positive = z.new_zeros(0)
        has_negative = query.new_zeros(0)
        margin_sum = z.new_zeros(())
    packed = torch.stack((loss_sum.detach(), query.sum().float(), positive.detach().sum(),
                          margin_sum.detach(), has_negative.sum().float()))
    world = 1
    if dist.is_available() and dist.is_initialized():
        world = dist.get_world_size()
        dist.all_reduce(packed)
    denominator = packed[1].clamp_min(1)
    loss = loss_sum * world / denominator
    # Preserve the DDP global-mean gradient while logging the same mean on every rank.
    loss = loss + (packed[0]/denominator - loss.detach())
    return loss, {
        "prototype_positive_similarity": packed[2] / denominator,
        "prototype_margin": packed[3] / packed[4].clamp_min(1),
    }
