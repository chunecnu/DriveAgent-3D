"""Online continuous Range-conditioned prototype field memory.

The memory stores decayed feature sums and observation mass on a fine Range
grid.  Queries use a Gaussian kernel and shrink the local conditional mean
towards the global class mean before taking its direction.
"""

import torch
import torch.distributed as dist
from torch import nn


class ContinuousRangePrototypeMemory(nn.Module):
    def __init__(
        self,
        num_classes,
        range_nodes,
        channels,
        bandwidth=4.0,
        half_life=700.0,
        kappa=None,
        kappa_ratio=1.0 / 3.0,
        query_chunk_size=32768,
        kernel_radius=0.0,
        eps=1e-8,
    ):
        super().__init__()
        nodes = torch.as_tensor(range_nodes, dtype=torch.float32)
        if (
            nodes.ndim != 1
            or nodes.numel() == 0
            or not torch.isfinite(nodes).all()
            or (nodes < 0).any()
            or (nodes[1:] <= nodes[:-1]).any()
        ):
            raise ValueError("range_nodes must be finite, nonnegative and increasing")
        if bandwidth <= 0 or half_life <= 0 or kappa_ratio < 0:
            raise ValueError("bandwidth, half_life must be positive and kappa_ratio nonnegative")
        if kappa is not None and kappa < 0:
            raise ValueError("kappa must be nonnegative or None")
        if query_chunk_size < 1 or kernel_radius < 0 or eps <= 0:
            raise ValueError("invalid query or numerical settings")

        self.num_classes = int(num_classes)
        self.channels = int(channels)
        self.bandwidth = float(bandwidth)
        self.half_life = float(half_life)
        self.beta = 2.0 ** (-1.0 / self.half_life)
        self.kappa = None if kappa is None else float(kappa)
        self.kappa_ratio = float(kappa_ratio)
        self.query_chunk_size = int(query_chunk_size)
        self.kernel_radius = float(kernel_radius)
        self.eps = float(eps)
        self.register_buffer("range_nodes", nodes)
        shape = (self.num_classes, nodes.numel())
        self.register_buffer("feature_sum", torch.zeros(*shape, self.channels))
        self.register_buffer("observation_mass", torch.zeros(*shape))
        self.register_buffer("node_valid", torch.zeros(*shape, dtype=torch.bool))
        self.register_buffer("update_count", torch.zeros(*shape, dtype=torch.long))

    @property
    def num_nodes(self):
        return self.range_nodes.numel()

    @torch.no_grad()
    def _deposition(self, obs_range):
        """Return neighboring node indices and linear deposition weights."""
        r = obs_range.float().reshape(-1)
        if not torch.isfinite(r).all() or (r < 0).any():
            raise ValueError("obs_range must contain finite nonnegative values")
        if self.num_nodes == 1:
            index = torch.zeros_like(r, dtype=torch.long)
            return index, index, torch.ones_like(r), torch.zeros_like(r)
        clipped = r.clamp(self.range_nodes[0], self.range_nodes[-1])
        right = torch.searchsorted(self.range_nodes, clipped.contiguous(), right=True)
        right = right.clamp(1, self.num_nodes - 1)
        left = right - 1
        t = (clipped - self.range_nodes[left]) / (
            self.range_nodes[right] - self.range_nodes[left]
        )
        return left, right, 1.0 - t, t

    @torch.no_grad()
    def statistics(self, z, labels, obs_range):
        """Accumulate the current batch into class-by-Range sufficient sums."""
        z = z.detach().float().reshape(-1, self.channels)
        labels = labels.detach().long().reshape(-1)
        obs_range = obs_range.detach().float().reshape(-1)
        valid = (labels >= 0) & (labels < self.num_classes)
        valid &= torch.isfinite(z).all(-1) & torch.isfinite(obs_range)
        sums = self.feature_sum.new_zeros((self.num_classes * self.num_nodes, self.channels))
        weights = self.observation_mass.new_zeros(self.num_classes * self.num_nodes)
        if not valid.any():
            return sums.reshape_as(self.feature_sum), weights.reshape_as(self.observation_mass)
        z, labels, obs_range = z[valid], labels[valid], obs_range[valid]
        left, right, wl, wr = self._deposition(obs_range)
        base = labels * self.num_nodes
        sums.index_add_(0, base + left, z * wl[:, None])
        weights.index_add_(0, base + left, wl)
        if self.num_nodes > 1:
            sums.index_add_(0, base + right, z * wr[:, None])
            weights.index_add_(0, base + right, wr)
        return sums.reshape_as(self.feature_sum), weights.reshape_as(self.observation_mass)

    @torch.no_grad()
    def update(self, sums, weights):
        """Advance the memory by one optimizer update."""
        sums = sums.detach().to(device=self.feature_sum.device, dtype=torch.float32).clone()
        weights = weights.detach().to(device=self.observation_mass.device, dtype=torch.float32).clone()
        if dist.is_available() and dist.is_initialized():
            dist.all_reduce(sums)
            dist.all_reduce(weights)
        observed = weights > 0
        self.feature_sum.mul_(self.beta).add_(sums)
        self.observation_mass.mul_(self.beta).add_(weights)
        self.node_valid.logical_or_(observed)
        self.update_count[observed] += 1
        return observed

    def _effective_kappa(self):
        if self.kappa is not None:
            return self.observation_mass.new_tensor(self.kappa)
        positive = self.observation_mass[self.observation_mass > self.eps]
        if positive.numel() == 0:
            return self.observation_mass.new_zeros(())
        return positive.median() * self.kappa_ratio

    def _kernel(self, query_range):
        distance = query_range[:, None] - self.range_nodes[None, :]
        kernel = torch.exp(-0.5 * (distance / self.bandwidth).square())
        if self.kernel_radius > 0:
            kernel = kernel.masked_fill(distance.abs() > self.kernel_radius * self.bandwidth, 0)
        return kernel

    def similarities(self, z, obs_range):
        """Return cosine scores and class availability for every query point."""
        z = z.float().reshape(-1, self.channels)
        query_range = obs_range.float().reshape(-1)
        if z.shape[0] != query_range.numel():
            raise ValueError("z and obs_range must be point aligned")
        if not torch.isfinite(query_range).all() or (query_range < 0).any():
            raise ValueError("obs_range must contain finite nonnegative values")
        # These sufficient statistics grow with the number of training points
        # and quickly exceed FP16's maximum finite value (65504).  The trainer
        # wraps the whole forward pass in autocast, so explicitly keep every
        # memory contraction in FP32 while leaving the backbone under AMP.
        with torch.autocast(device_type=z.device.type, enabled=False):
            global_mass = self.observation_mass.float().sum(dim=1)
            global_sum = self.feature_sum.float().sum(dim=1)
            global_mean = global_sum / global_mass[:, None].clamp_min(self.eps)
            global_norm = global_mean.norm(dim=-1)
            global_valid = (global_mass > self.eps) & (global_norm > self.eps)
            kappa = self._effective_kappa().float()
            scores = z.new_full((z.shape[0], self.num_classes), -torch.inf)
            availability = torch.zeros(
                (z.shape[0], self.num_classes), dtype=torch.bool, device=z.device
            )
            support = z.new_zeros((z.shape[0], self.num_classes))
            for start in range(0, z.shape[0], self.query_chunk_size):
                end = min(start + self.query_chunk_size, z.shape[0])
                kernel = self._kernel(query_range[start:end]).float()
                # The chunked einsum avoids constructing an [N, C, K, D]
                # tensor while evaluating all classes in one contraction.
                local_sum = torch.einsum(
                    "nk,ckd->ncd", kernel, self.feature_sum.float()
                )
                local_mass = kernel @ self.observation_mass.float().T
                regularized = (local_sum + kappa * global_mean[None, :, :]) / (
                    local_mass[:, :, None] + kappa
                ).clamp_min(self.eps)
                norm = regularized.norm(dim=-1)
                valid = (norm > self.eps) & global_valid[None, :]
                chunk_scores = (
                    z[start:end, None, :] * regularized
                ).sum(-1) / norm.clamp_min(self.eps)
                scores[start:end] = chunk_scores.masked_fill(~valid, -torch.inf)
                availability[start:end] = valid
                support[start:end] = local_mass
        return scores, availability, support

    @torch.no_grad()
    def diagnostics(self):
        positive = self.observation_mass > self.eps
        global_mass = self.observation_mass.sum(dim=1)
        global_mean = self.feature_sum.sum(dim=1) / global_mass[:, None].clamp_min(self.eps)
        global_valid = (global_mass > self.eps) & (global_mean.norm(dim=-1) > self.eps)
        return {
            "node_valid_ratio": positive.float().mean(),
            "global_valid_ratio": global_valid.float().mean(),
            "support_mass_median": self.observation_mass[positive].median()
            if positive.any()
            else self.observation_mass.new_zeros(()),
            "effective_kappa": self._effective_kappa(),
        }
