"""Batched PyTorch equivalents of the three geometry ops used during TrackAny3D inference."""
import torch


def arange(data, number):
    ids = torch.arange(number, device=data.device).expand(data.size(0), -1)
    return data[:, :number].contiguous(), ids.int()


def knn_gather(features, indices):
    batch = torch.arange(len(features), device=features.device)[:, None, None]
    return features[batch, indices]


def knn_points(queries, reference, K, return_nn):
    distances = (queries[:, :, None] - reference[:, None]).square().sum(-1)
    values, indices = distances.topk(K, dim=-1, largest=False, sorted=True)
    return values, indices, knn_gather(reference, indices) if return_nn else None


def sample_farthest_points(points, K):
    batch, count, _ = points.shape
    ids = torch.empty((batch, K), dtype=torch.long, device=points.device)
    nearest = points.new_full((batch, count), float("inf"))
    current = torch.zeros(batch, dtype=torch.long, device=points.device)
    rows = torch.arange(batch, device=points.device)
    for i in range(K):
        ids[:, i] = current
        dist = (points - points[rows, current][:, None]).square().sum(-1)
        nearest = torch.minimum(nearest, dist)
        current = nearest.argmax(dim=1)
    return points[rows[:, None], ids], ids
