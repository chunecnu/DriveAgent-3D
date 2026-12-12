import torch.nn as nn
import torch.nn.functional as F


class ObservationRouter(nn.Module):
    def __init__(self, temperature=0.1):
        super().__init__()
        self.temperature = temperature

    def forward(self, encoded, basis):
        weights = F.softmax(
            F.normalize(encoded, dim=-1) @ basis.t() / self.temperature, dim=-1
        )
        mixture = weights @ basis
        entropy = -(weights * weights.clamp_min(1e-8).log()).sum(-1)
        return (
            mixture,
            weights,
            entropy,
            weights.topk(min(2, weights.shape[-1]), dim=-1).indices,
        )
