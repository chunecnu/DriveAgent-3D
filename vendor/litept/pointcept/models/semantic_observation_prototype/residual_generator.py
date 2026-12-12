import torch
import torch.nn as nn


class ConditionalResidualGenerator(nn.Module):
    def __init__(self, semantic_dim, observation_dim, hidden_dim=None):
        super().__init__()
        hidden_dim = hidden_dim or max(semantic_dim, observation_dim)
        self.net = nn.Sequential(
            nn.Linear(semantic_dim + observation_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, semantic_dim),
        )

    def forward(self, semantic_feature, observation_feature):
        return self.net(torch.cat([semantic_feature, observation_feature], dim=-1))
