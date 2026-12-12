"""Fixed, compact-support linear coordinates on physical range."""

import torch
from torch import nn


class LocalLinearRangeBasis(nn.Module):
    def __init__(self, range_nodes):
        super().__init__()
        nodes = torch.as_tensor(range_nodes, dtype=torch.float32)
        if (nodes.ndim != 1 or nodes.numel() == 0 or not torch.isfinite(nodes).all()
                or (nodes < 0).any() or not (nodes[1:] > nodes[:-1]).all()):
            raise ValueError("range_nodes must be finite, nonnegative and strictly increasing")
        self.register_buffer("range_nodes", nodes.clone())

    def forward(self, obs_range):
        r = obs_range.float().reshape(-1)
        if not torch.isfinite(r).all() or (r < 0).any():
            raise ValueError("obs_range must contain finite nonnegative physical distances")
        nodes = self.range_nodes
        if nodes.numel() == 1:
            return r.new_ones((r.numel(), 1))
        r = r.clamp(nodes[0], nodes[-1])
        right = torch.searchsorted(nodes, r.contiguous(), right=True).clamp(1, len(nodes)-1)
        left = right - 1
        t = (r - nodes[left]) / (nodes[right] - nodes[left])
        alpha = r.new_zeros((r.numel(), nodes.numel()))
        alpha.scatter_(1, left[:, None], (1-t)[:, None])
        alpha.scatter_add_(1, right[:, None], t[:, None])
        return alpha
