import torch
import torch.nn as nn
import torch.nn.functional as F


class SemanticAnchorBank(nn.Module):
    def __init__(self, input_dim, prototype_dim, num_classes, temperature=0.1):
        super().__init__()
        self.projection = nn.Sequential(
            nn.Linear(input_dim, prototype_dim),
            nn.LayerNorm(prototype_dim),
            nn.GELU(),
            nn.Linear(prototype_dim, prototype_dim),
        )
        self.anchors = nn.Parameter(torch.randn(num_classes, prototype_dim) * 0.02)
        self.temperature = temperature

    def forward(self, feature):
        embedding = self.projection(feature)
        logits = (
            F.normalize(embedding, dim=-1)
            @ F.normalize(self.anchors, dim=-1).t()
        )
        return embedding, logits / self.temperature
