"""Final-feature adapters for the specified Range-only ablations."""

import torch
from torch import nn


class RangeGatedResidualAdapter(nn.Module):
    def __init__(self, channels, num_nodes, hidden_dim=32):
        super().__init__()
        if hidden_dim < 1:
            raise ValueError("adapter_hidden_dim must be positive")
        self.norm = nn.LayerNorm(channels)
        self.feature = nn.Linear(channels, hidden_dim)
        self.range_gate = nn.Linear(num_nodes, hidden_dim, bias=False)
        self.activation = nn.GELU()
        self.output = nn.Linear(hidden_dim, channels, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, feature, alpha):
        content = self.activation(self.feature(self.norm(feature)))
        gate = torch.tanh(self.range_gate(alpha.to(feature.dtype)))
        return feature + self.output(content * gate)


class GenericResidualAdapter(nn.Module):
    def __init__(self, channels, hidden_dim=32):
        super().__init__()
        self.norm = nn.LayerNorm(channels)
        self.feature = nn.Linear(channels, hidden_dim)
        self.activation = nn.GELU()
        self.output = nn.Linear(hidden_dim, channels, bias=False)
        nn.init.zeros_(self.output.weight)

    def forward(self, feature):
        return feature + self.output(self.activation(self.feature(self.norm(feature))))
