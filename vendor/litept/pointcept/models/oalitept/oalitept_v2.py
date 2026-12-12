"""OALitePT with shared geometric aggregation and point-to-scale attention."""

import torch
import torch.nn as nn
import torch_scatter
import spconv.pytorch as spconv

from pointcept.models.builder import MODELS
from pointcept.models.modules import PointModule, PointSequential
from pointcept.models.utils.structure import Point
from .oalitept_v1 import OALitePT, OALocalBlock


class _SegmentReduce(torch.autograd.Function):
    """CSR reduction whose backward avoids ATen scatter/gather kernels."""

    @staticmethod
    def forward(ctx, src, cluster, order, pointer, reduce):
        ctx.reduce = reduce
        ctx.save_for_backward(cluster, pointer)
        return torch_scatter.segment_csr(
            src.index_select(0, order).contiguous(), pointer, reduce=reduce
        )

    @staticmethod
    def backward(ctx, grad_output):
        cluster, pointer = ctx.saved_tensors
        grad_src = grad_output.index_select(0, cluster)
        if ctx.reduce == "mean":
            counts = (pointer[1:] - pointer[:-1]).to(grad_src.dtype)
            grad_src = grad_src / counts.index_select(0, cluster).view(
                -1, *([1] * (grad_src.ndim - 1))
            )
        elif ctx.reduce != "sum":
            raise RuntimeError(f"unsupported differentiable reduction: {ctx.reduce}")
        return grad_src, None, None, None, None


class _ExpandGroups(torch.autograd.Function):
    """Map group rows to points with a CSR sum in the reverse direction."""

    @staticmethod
    def forward(ctx, grouped, cluster, order, pointer):
        ctx.save_for_backward(order, pointer)
        return grouped.index_select(0, cluster)

    @staticmethod
    def backward(ctx, grad_output):
        order, pointer = ctx.saved_tensors
        grad_grouped = torch_scatter.segment_csr(
            grad_output.index_select(0, order).contiguous(), pointer, reduce="sum"
        )
        return grad_grouped, None, None, None


class OALocalBlockV2(PointModule):
    """Share a nonlinear relation function and value projection across scales.

    Neighborhoods contain batch-isolated cluster indices and normalized relative
    grid positions. They are computed once per encoder stage and reused by its
    blocks; feature means and attention weights are recomputed in each block.
    """

    def __init__(self, channels, num_scales=3, grid_sizes=(4, 8, 16)):
        super().__init__()
        if num_scales < 1 or len(grid_sizes) != num_scales:
            raise ValueError("grid_sizes must match a positive num_scales")
        if any(size <= 0 for size in grid_sizes):
            raise ValueError("grid_sizes must be positive")
        self.channels = channels
        self.num_scales = num_scales
        self.grid_sizes = tuple(grid_sizes)
        self.attention_scale = channels ** -0.5

        self.feature = nn.Sequential(
            nn.Linear(channels, channels, bias=False),
            nn.LayerNorm(channels),
            nn.GELU(),
        )
        self.value = nn.Sequential(
            nn.Linear(channels, channels, bias=False),
            nn.LayerNorm(channels),
            nn.GELU(),
        )
        self.relation_feat = nn.Linear(channels, channels, bias=False)
        self.relation_pos = nn.Linear(3, channels, bias=False)
        self.relation = nn.Sequential(
            nn.GELU(),
            nn.Linear(channels, channels, bias=False),
        )
        self.query = nn.Linear(channels, channels, bias=False)
        self.key = nn.Linear(channels, channels, bias=False)

        self.fuse = nn.Sequential(
            nn.Linear(channels * 2, channels, bias=False),
            nn.LayerNorm(channels),
            nn.GELU(),
        )
        self.local_conv = PointSequential(
            spconv.SubMConv3d(
                channels,
                channels,
                kernel_size=3,
                padding=1,
                bias=True,
            ),
            nn.Linear(channels, channels),
            nn.LayerNorm(channels),
        )

    @staticmethod
    @torch.no_grad()
    def build_neighborhoods(point, grid_sizes):
        # Reuse v1's grouping so comparisons use the same spatial partitions.
        clusters = OALocalBlock.build_clusters(point, grid_sizes)
        coord = point.grid_coord.float()
        neighborhoods = []
        for size, cluster in zip(grid_sizes, clusters):
            if cluster.ndim != 1 or cluster.numel() != coord.shape[0]:
                raise ValueError("cluster must provide one index per point")
            cluster = cluster.long()
            num_groups = int(cluster.max().item()) + 1
            if int(cluster.min().item()) < 0:
                raise RuntimeError("invalid negative neighborhood index")
            order = torch.argsort(cluster)
            counts = torch.bincount(cluster, minlength=num_groups)
            pointer = torch.cat(
                (counts.new_zeros(1), counts.cumsum(dim=0)), dim=0
            )
            center = torch_scatter.segment_csr(
                coord.index_select(0, order).contiguous(), pointer, reduce="mean"
            )
            relative_pos = (coord - center.index_select(0, cluster)) / size
            neighborhoods.append((cluster, relative_pos, order, pointer))
        return tuple(neighborhoods)

    @staticmethod
    def _reduce(src, cluster, order, pointer, reduce):
        if src.shape[0] != cluster.shape[0]:
            raise ValueError("reduction source and cluster must have matching rows")
        return _SegmentReduce.apply(src, cluster, order, pointer, reduce)

    @staticmethod
    def _expand(grouped, cluster, order, pointer):
        return _ExpandGroups.apply(grouped, cluster, order, pointer)

    def aggregate(self, feat, neighborhoods):
        """Return one context per point without materializing point-pair edges."""
        if len(neighborhoods) != self.num_scales:
            raise ValueError("neighborhoods must match num_scales")

        # FP32 reductions avoid overflowing large groups under mixed precision.
        hidden = self.feature(feat).float()
        value = self.value(feat)
        value_fp32 = value.float()
        scale_feats = []
        for cluster, relative_pos, order, pointer in neighborhoods:
            mean = self._reduce(
                hidden, cluster, order, pointer, reduce="mean"
            )
            # The nonlinearity follows centering: the group mean must not cancel
            # as a common additive term in the subsequent group softmax.
            score = self.relation(
                self.relation_feat(
                    hidden - self._expand(mean, cluster, order, pointer)
                )
                + self.relation_pos(relative_pos)
            ).float()
            with torch.no_grad():
                score_max = torch_scatter.segment_csr(
                    score.detach().index_select(0, order).contiguous(),
                    pointer,
                    reduce="max",
                )
                score_max = score_max.index_select(0, cluster)
            weight = torch.exp(score - score_max)
            weight_sum = self._reduce(
                weight, cluster, order, pointer, reduce="sum"
            )
            weight = weight / self._expand(
                weight_sum, cluster, order, pointer
            ).clamp_min(1e-12)
            pooled = self._reduce(
                value_fp32 * weight, cluster, order, pointer, reduce="sum"
            )
            pooled = self._expand(pooled, cluster, order, pointer)
            scale_feats.append(pooled.to(value.dtype))

        scale_feats = torch.stack(scale_feats, dim=1)
        query = self.query(feat).float().unsqueeze(1)
        key = self.key(scale_feats).float()
        # Score products and softmax stay in FP32 even when Q/K are projected
        # under autocast. There is no learned or hand-tuned temperature.
        score = (query * key).sum(dim=-1) * self.attention_scale
        scale_weight = torch.softmax(score, dim=1)
        context = (scale_feats.float() * scale_weight.unsqueeze(-1)).sum(dim=1)
        return context.to(value.dtype)

    def forward(self, point, neighborhoods):
        feat = point.feat
        context = self.aggregate(feat, neighborhoods)
        fused = self.fuse(torch.cat([feat, context], dim=1)) + feat

        point.feat = fused
        point.sparse_conv_feat = point.sparse_conv_feat.replace_feature(fused)
        point = self.local_conv(point)
        point.feat = point.feat + fused
        point.sparse_conv_feat = point.sparse_conv_feat.replace_feature(point.feat)
        return point


@MODELS.register_module("OALitePT-v2")
class OALitePTV2(OALitePT):
    """Reuse the v1 topology, replacing only this instance's local blocks.

    Constructor options are inherited from OALitePT-v1. Pooling, deep attention,
    decoder and module paths retain their v1 layout, including the ``block``
    names used for optimizer parameter groups. The v1 class is never modified.
    """

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        for encoder in self.enc[:3]:
            for name, block in list(encoder.named_children()):
                if isinstance(block, OALocalBlock):
                    encoder.add_module(
                        name,
                        OALocalBlockV2(
                            channels=block.channels,
                            num_scales=block.num_scales,
                            grid_sizes=block.grid_sizes,
                        ),
                    )

    def forward(self, data_dict):
        point = data_dict if isinstance(data_dict, Point) else Point(data_dict)
        point.sparsify()
        point = self.embedding(point)
        for stage, encoder in enumerate(self.enc):
            if stage < 3:
                block_start = 0
                if stage > 0:
                    point = encoder[0](point)
                    block_start = 1
                neighborhoods = OALocalBlockV2.build_neighborhoods(
                    point, self.oa_grid_sizes[stage]
                )
                for index in range(block_start, len(encoder)):
                    point = encoder[index](point, neighborhoods)
            else:
                point = encoder(point)

        for decoder in self.dec:
            point = decoder(point)
        return point
