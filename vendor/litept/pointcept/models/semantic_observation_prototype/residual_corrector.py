import torch
import torch.nn as nn


class ResidualCorrector(nn.Module):
    def __init__(self, semantic_dim, observation_dim, anchor_dim=None):
        super().__init__()
        anchor_dim = 0 if anchor_dim is None else anchor_dim
        self.gate = nn.Sequential(
            nn.Linear(semantic_dim + anchor_dim + observation_dim, semantic_dim),
            nn.Sigmoid(),
        )

    def forward(
        self, semantic_feature, observation_feature, residual, soft_anchor=None
    ):
        condition = [semantic_feature]
        if soft_anchor is not None:
            condition.append(soft_anchor)
        condition.append(observation_feature)
        alpha = self.gate(torch.cat(condition, dim=-1))
        return semantic_feature - alpha * residual, alpha
