from functools import partial

import torch
import torch.nn as nn
import torch_scatter
import spconv.pytorch as spconv
from torch_geometric.nn.pool import voxel_grid
from timm.layers import DropPath

from pointcept.models.builder import MODELS
from pointcept.models.modules import PointModule, PointSequential
from pointcept.models.litept.litept_v1 import (
    Block,
    Embedding,
    GridPooling,
    GridUnpooling,
)
from pointcept.models.utils.structure import Point


class OALocalBlock(PointModule):
    """LitePT-compatible multi-scale adaptive sparse local block."""

    def __init__(self, channels, num_scales=3, grid_sizes=(4, 8, 16)):
        super().__init__()
        if len(grid_sizes) != num_scales:
            raise ValueError("grid_sizes must match num_scales")
        self.channels = channels
        self.num_scales = num_scales
        self.grid_sizes = tuple(grid_sizes)

        self.proj = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(channels, channels, bias=False),
                    nn.LayerNorm(channels),
                    nn.GELU(),
                )
                for _ in range(num_scales)
            ]
        )
        self.local_weight = nn.ModuleList(
            [
                nn.Sequential(
                    nn.Linear(channels, channels, bias=False),
                    nn.LayerNorm(channels),
                    nn.GELU(),
                )
                for _ in range(num_scales)
            ]
        )
        self.weight = nn.ModuleList(
            [nn.Linear(channels, channels, bias=False) for _ in range(num_scales)]
        )
        self.adaptive = nn.Linear(channels, num_scales, bias=False)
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
    def build_clusters(point, grid_sizes):
        coord = point.grid_coord.float()
        clusters = []
        for grid_size in grid_sizes:
            cluster = voxel_grid(pos=coord, size=grid_size, batch=point.batch)
            _, cluster = torch.unique(cluster, sorted=True, return_inverse=True)
            clusters.append(cluster)
        return tuple(clusters)

    def forward(self, point, clusters):
        if len(clusters) != self.num_scales:
            raise ValueError("clusters must match num_scales")
        feat = point.feat
        scale_feats = []
        for index, cluster in enumerate(clusters):
            score = self.local_weight[index](feat)
            score = score - torch_scatter.scatter(
                score, cluster, dim=0, reduce="mean"
            )[cluster]
            score = self.weight[index](score)
            score_max = torch_scatter.scatter(
                score, cluster, dim=0, reduce="max"
            )[cluster]
            score = torch.exp(score - score_max)
            score = score / (
                torch_scatter.scatter(score, cluster, dim=0, reduce="sum")[cluster]
                + 1e-6
            )
            value = self.proj[index](feat) * score
            scale_feats.append(
                torch_scatter.scatter(value, cluster, dim=0, reduce="sum")[cluster]
            )

        scale_feats = torch.stack(scale_feats, dim=1)
        scale_weight = torch.softmax(self.adaptive(feat), dim=1)
        adaptive_feat = torch.sum(
            scale_feats * scale_weight.unsqueeze(-1), dim=1
        )
        fused = self.fuse(torch.cat([feat, adaptive_feat], dim=1)) + feat

        point.feat = fused
        point.sparse_conv_feat = point.sparse_conv_feat.replace_feature(fused)
        shortcut = fused
        point = self.local_conv(point)
        point.feat = point.feat + shortcut
        point.sparse_conv_feat = point.sparse_conv_feat.replace_feature(point.feat)
        return point


@MODELS.register_module("OALitePT-v1")
class OALitePT(PointModule):
    def __init__(
        self,
        in_channels=4,
        order=("z", "z-trans", "hilbert", "hilbert-trans"),
        stride=(2, 2, 2, 2),
        enc_depths=(2, 2, 2, 6, 2),
        enc_channels=(36, 72, 144, 252, 504),
        enc_num_head=(2, 4, 8, 14, 28),
        enc_patch_size=(1024, 1024, 1024, 1024, 1024),
        enc_rope_freq=(100.0, 100.0, 100.0, 100.0, 100.0),
        dec_depths=(0, 0, 0, 0),
        dec_channels=(72, 72, 144, 252),
        dec_num_head=(4, 4, 8, 14),
        dec_patch_size=(1024, 1024, 1024, 1024),
        dec_rope_freq=(100.0, 100.0, 100.0, 100.0),
        enc_conv=None,
        enc_attn=None,
        dec_conv=None,
        dec_attn=None,
        enc_mode=False,
        mlp_ratio=4,
        qkv_bias=True,
        qk_scale=None,
        attn_drop=0.0,
        proj_drop=0.0,
        drop_path=0.3,
        pre_norm=True,
        shuffle_orders=True,
        oa_num_scales=3,
        oa_grid_sizes=((4, 8, 16), (4, 8, 16), (4, 8, 16)),
    ):
        super().__init__()
        self.num_stages = len(enc_depths)
        self.order = [order] if isinstance(order, str) else order
        self.shuffle_orders = shuffle_orders
        self.oa_grid_sizes = tuple(tuple(x) for x in oa_grid_sizes)
        if oa_num_scales != 3:
            raise ValueError("OALitePT requires three scales per local stage")
        if len(self.oa_grid_sizes) != 3 or any(
            len(sizes) != oa_num_scales for sizes in self.oa_grid_sizes
        ):
            raise ValueError("oa_grid_sizes must define three scales for each stage")
        if self.num_stages != len(stride) + 1:
            raise ValueError("enc_depths and stride have incompatible lengths")

        bn_layer = partial(nn.BatchNorm1d, eps=1e-3, momentum=0.01)
        ln_layer = nn.LayerNorm
        act_layer = nn.GELU
        self.embedding = Embedding(
            in_channels=in_channels,
            embed_channels=enc_channels[0],
            norm_layer=bn_layer,
            act_layer=act_layer,
        )

        drop_values = [x.item() for x in torch.linspace(0, drop_path, sum(enc_depths))]
        self.enc = nn.ModuleList()
        cursor = 0
        for stage in range(self.num_stages):
            modules = PointSequential()
            if stage > 0:
                modules.add(
                    GridPooling(
                        in_channels=enc_channels[stage - 1],
                        out_channels=enc_channels[stage],
                        stride=stride[stage - 1],
                        norm_layer=bn_layer,
                        act_layer=act_layer,
                        re_serialization=stage >= 3,
                        serialization_order=self.order,
                    ),
                    name="down",
                )
            for block_index in range(enc_depths[stage]):
                if stage < 3:
                    module = OALocalBlock(
                        channels=enc_channels[stage],
                        num_scales=oa_num_scales,
                        grid_sizes=self.oa_grid_sizes[stage],
                    )
                else:
                    module = Block(
                        channels=enc_channels[stage],
                        num_heads=enc_num_head[stage],
                        patch_size=enc_patch_size[stage],
                        mlp_ratio=mlp_ratio,
                        qkv_bias=qkv_bias,
                        qk_scale=qk_scale,
                        attn_drop=attn_drop,
                        proj_drop=proj_drop,
                        drop_path=drop_values[cursor],
                        norm_layer=ln_layer,
                        act_layer=act_layer,
                        pre_norm=pre_norm,
                        order_index=block_index % len(self.order),
                        cpe_indice_key=f"stage{stage}",
                        enable_conv=False,
                        enable_attn=True,
                        rope_freq=enc_rope_freq[stage],
                    )
                modules.add(module, name=f"block{block_index}")
                cursor += 1
            self.enc.append(modules)

        self.dec = nn.ModuleList()
        decoder_channels = list(dec_channels) + [enc_channels[-1]]
        decoder_drop_values = [
            x.item() for x in torch.linspace(0, drop_path, sum(dec_depths))
        ]
        cursor = 0
        for stage in reversed(range(self.num_stages - 1)):
            modules = PointSequential()
            modules.add(
                GridUnpooling(
                    in_channels=decoder_channels[stage + 1],
                    skip_channels=enc_channels[stage],
                    out_channels=decoder_channels[stage],
                    norm_layer=bn_layer,
                    act_layer=act_layer,
                ),
                name="up",
            )
            for block_index in range(dec_depths[stage]):
                values = list(decoder_drop_values)
                module = Block(
                    channels=decoder_channels[stage],
                    num_heads=dec_num_head[stage],
                    patch_size=dec_patch_size[stage],
                    mlp_ratio=mlp_ratio,
                    qkv_bias=qkv_bias,
                    qk_scale=qk_scale,
                    attn_drop=attn_drop,
                    proj_drop=proj_drop,
                    drop_path=values[cursor] if values else 0.0,
                    norm_layer=ln_layer,
                    act_layer=act_layer,
                    pre_norm=pre_norm,
                    order_index=block_index % len(self.order),
                    cpe_indice_key=f"stage{stage}",
                    enable_conv=False,
                    enable_attn=False,
                    rope_freq=dec_rope_freq[stage],
                )
                modules.add(module, name=f"block{block_index}")
                cursor += 1
            self.dec.append(modules)

    def forward(self, data_dict):
        point = data_dict if isinstance(data_dict, Point) else Point(data_dict)
        point.sparsify()
        point = self.embedding(point)
        skips = []
        for stage, encoder in enumerate(self.enc):
            if stage < 3:
                if stage > 0:
                    point = encoder[0](point)
                    block_start = 1
                else:
                    block_start = 0
                clusters = OALocalBlock.build_clusters(
                    point, self.oa_grid_sizes[stage]
                )
                for index in range(block_start, len(encoder)):
                    point = encoder[index](point, clusters)
            else:
                point = encoder(point)
            skips.append(point)

        for decoder in self.dec:
            point = decoder(point)
        return point
