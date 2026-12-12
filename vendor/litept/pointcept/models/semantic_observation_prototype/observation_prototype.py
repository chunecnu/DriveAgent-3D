import torch
import torch.nn as nn
import torch.nn.functional as F


class ObservationPrototypeBank(nn.Module):
    def __init__(self, num_prototypes=8, prototype_dim=64):
        super().__init__()
        self.basis = nn.Parameter(torch.randn(num_prototypes, prototype_dim) * 0.02)

    def forward(self):
        return F.normalize(self.basis, dim=-1)
