import torch
import torch.nn as nn


class ObservationEncoder(nn.Module):
    def __init__(self, input_dim, output_dim, hidden_dim=32):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, output_dim),
        )

    def forward(self, descriptor):
        return self.net(descriptor)

    @staticmethod
    def descriptor(coord, offset=None):
        coord = coord.float()
        normalized_range = coord.norm(dim=-1)
        if offset is None:
            normalized_range = normalized_range / normalized_range.max().clamp_min(1e-3)
        else:
            offset = offset.reshape(-1).long()
            counts = offset.diff(prepend=offset.new_zeros(1))
            if int(counts.sum()) != coord.shape[0]:
                raise ValueError(
                    "Observation descriptor received offsets that do not match "
                    f"coord length: {int(counts.sum())} != {coord.shape[0]}"
                )
            start = 0
            normalized_range = normalized_range.clone()
            for end_value in offset:
                end = int(end_value)
                normalized_range[start:end] /= normalized_range[start:end].max().clamp_min(
                    1e-3
                )
                start = end
        return normalized_range.unsqueeze(-1)
