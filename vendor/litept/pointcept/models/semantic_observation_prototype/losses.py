import torch
import torch.nn.functional as F


def diversity_loss(basis):
    basis = F.normalize(basis, dim=-1)
    identity = torch.eye(basis.shape[0], device=basis.device, dtype=basis.dtype)
    return (basis @ basis.t() - identity).pow(2).mean()


def residual_loss(predicted, target, loss_type="cosine"):
    if loss_type == "smooth_l1":
        return F.smooth_l1_loss(predicted, target)
    return (1.0 - F.cosine_similarity(predicted, target, dim=-1)).mean()
