"""Historical, non-parametric class-by-range EMA memory."""

import torch
import torch.distributed as dist
from torch import nn
from torch.nn import functional as F


class RangePrototypeMemory(nn.Module):
    def __init__(self, num_classes, num_nodes, channels, momentum=0.99, eps=1e-8):
        super().__init__()
        if not 0 <= momentum < 1 or eps <= 0:
            raise ValueError("prototype momentum must be in [0,1), and eps positive")
        self.momentum = momentum
        self.eps = eps
        shape = (num_classes, num_nodes)
        self.register_buffer("prototype_memory", torch.zeros(*shape, channels))
        self.register_buffer("prototype_valid", torch.zeros(shape, dtype=torch.bool))
        self.register_buffer("prototype_update_count", torch.zeros(shape, dtype=torch.long))
        self.register_buffer("prototype_weight_sum", torch.zeros(shape))

    def similarities(self, z, alpha):
        # Targets are an immutable snapshot for this backward pass. Computing
        # the dot product before interpolation avoids saving [N,C,D] targets.
        memory = self.prototype_memory.detach().clone()
        valid = self.prototype_valid.detach().clone()
        scores, availability = [], []
        for c in range(memory.shape[0]):
            weights = alpha * valid[c].to(alpha.dtype)
            mass = weights.sum(-1)
            weights = weights / mass.clamp_min(self.eps)[:, None]
            prototype = weights @ memory[c]
            norm = prototype.norm(dim=-1)
            available = (mass > 0) & (norm > self.eps)
            score = ((z @ memory[c].T) * weights).sum(-1) / norm.clamp_min(self.eps)
            scores.append(score)
            availability.append(available)
        return torch.stack(scores, dim=1), torch.stack(availability, dim=1)

    @torch.no_grad()
    def statistics(self, z, labels, alpha):
        classes, nodes, channels = self.prototype_memory.shape
        sums = self.prototype_memory.new_zeros((classes * nodes, channels))
        weights = self.prototype_weight_sum.new_zeros(classes * nodes)
        valid = (labels >= 0) & (labels < classes)
        valid &= torch.isfinite(z).all(-1) & torch.isfinite(alpha).all(-1)
        z, labels, alpha = z.detach()[valid].float(), labels[valid], alpha.detach()[valid].float()
        for k in range(nodes):
            index = labels * nodes + k
            sums.index_add_(0, index, z * alpha[:, k, None])
            weights.index_add_(0, index, alpha[:, k])
        return sums.reshape(classes, nodes, channels), weights.reshape(classes, nodes)

    @torch.no_grad()
    def update(self, sums, weights):
        sums, weights = sums.clone(), weights.clone()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(sums)
            dist.all_reduce(weights)
        batch = sums / (weights[..., None] + self.eps)
        observed = (weights > 0) & (batch.norm(dim=-1) > self.eps)
        observed &= torch.isfinite(batch).all(-1)
        batch = F.normalize(batch, dim=-1, eps=self.eps)
        old = self.prototype_memory.clone()
        historical = observed & self.prototype_valid
        fresh = observed & ~self.prototype_valid
        candidate = F.normalize(self.momentum * old + (1-self.momentum) * batch,
                                dim=-1, eps=self.eps)
        # A cancelling EMA direction has no unit-vector interpretation.
        historical &= candidate.norm(dim=-1) > self.eps
        self.prototype_memory[historical] = candidate[historical]
        self.prototype_memory[fresh] = batch[fresh]
        updated = historical | fresh
        self.prototype_valid[updated] = True
        self.prototype_update_count[updated] += 1
        self.prototype_weight_sum += weights
        if historical.any():
            return (1-(old[historical] * self.prototype_memory[historical]).sum(-1)).clamp_min(0).mean()
        return old.new_zeros(())
