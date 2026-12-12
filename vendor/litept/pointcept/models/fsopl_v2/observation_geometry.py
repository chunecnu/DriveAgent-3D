"""LiDAR observation geometry computed in the original sensor frame.

This module deliberately contains no model registration or trainable component.
It provides numerical primitives for validating local PCA normals and incidence
before these quantities are used by any FSOPL-v2 model.
"""

from __future__ import annotations

from collections.abc import Iterable

import numpy as np
from scipy.spatial import cKDTree


_EPS = 1e-12


def _validate_points(points: np.ndarray) -> np.ndarray:
    points = np.asarray(points, dtype=np.float64)
    if points.ndim != 2 or points.shape[1] != 3:
        raise ValueError(f"points must have shape [N, 3], got {points.shape}")
    if points.shape[0] < 3:
        raise ValueError("at least three points are required")
    if not np.isfinite(points).all():
        raise ValueError("points contain NaN or Inf")
    return np.ascontiguousarray(points)


def _validate_scales(values: Iterable[int], point_count: int) -> tuple[int, ...]:
    values = tuple(sorted(set(int(value) for value in values)))
    if not values or values[0] < 3:
        raise ValueError("neighborhood sizes must contain integers >= 3")
    if values[-1] >= point_count:
        raise ValueError(
            f"largest neighborhood ({values[-1]}) must be smaller than N ({point_count})"
        )
    return values


def _empty_result(point_count: int) -> dict[str, np.ndarray]:
    nan = np.full(point_count, np.nan, dtype=np.float32)
    return {
        "normal": np.full((point_count, 3), np.nan, dtype=np.float32),
        "lambda0": nan.copy(),
        "lambda1": nan.copy(),
        "lambda2": nan.copy(),
        "neighbor_count": np.zeros(point_count, dtype=np.int32),
        "support_radius": nan.copy(),
        "surface_variation": nan.copy(),
        "planarity": nan.copy(),
        "linearity": nan.copy(),
        "eigengap01_rel_l1": nan.copy(),
        "normal_valid": np.zeros(point_count, dtype=bool),
    }


def _pca_from_padded_neighbors(
    points: np.ndarray,
    neighbor_index: np.ndarray,
    neighbor_count: np.ndarray,
    support_radius: np.ndarray,
    *,
    chunk_size: int,
    abs_eigen_eps: float,
    relative_rank_eps: float,
) -> dict[str, np.ndarray]:
    """Estimate PCA statistics from a padded [N, M] neighbor index array."""
    point_count, max_neighbors = neighbor_index.shape
    result = _empty_result(point_count)
    result["neighbor_count"] = neighbor_count.astype(np.int32, copy=False)
    result["support_radius"] = support_radius.astype(np.float32, copy=False)

    for start in range(0, point_count, chunk_size):
        end = min(start + chunk_size, point_count)
        index = neighbor_index[start:end]
        count = neighbor_count[start:end]
        mask = np.arange(max_neighbors)[None, :] < count[:, None]
        safe_index = np.where(mask, index, 0)
        neighbors = points[safe_index]
        weight = mask[..., None]
        denominator = np.maximum(count, 1)[:, None]
        centroid = np.sum(neighbors * weight, axis=1) / denominator
        centered = (neighbors - centroid[:, None, :]) * weight
        covariance = np.einsum("nki,nkj->nij", centered, centered)
        covariance /= denominator[:, :, None]

        eigenvalues, eigenvectors = np.linalg.eigh(covariance)
        eigenvalues = np.maximum(eigenvalues, 0.0)
        lambda0, lambda1, lambda2 = eigenvalues.T
        eigen_sum = eigenvalues.sum(axis=1)

        finite = np.isfinite(eigenvalues).all(axis=1) & np.isfinite(eigenvectors).all(
            axis=(1, 2)
        )
        enough = count >= 3
        # lambda1 must be non-negligible for the smallest-eigenvalue direction
        # to be unique. A line-like rank-1 neighborhood has no unique normal.
        rank_two = (lambda2 > abs_eigen_eps) & (
            lambda1 > np.maximum(abs_eigen_eps, relative_rank_eps * lambda2)
        )
        valid = finite & enough & rank_two

        sl = slice(start, end)
        result["normal"][sl] = eigenvectors[:, :, 0].astype(np.float32)
        result["lambda0"][sl] = lambda0.astype(np.float32)
        result["lambda1"][sl] = lambda1.astype(np.float32)
        result["lambda2"][sl] = lambda2.astype(np.float32)
        result["surface_variation"][sl] = (
            lambda0 / (eigen_sum + _EPS)
        ).astype(np.float32)
        result["planarity"][sl] = (
            (lambda1 - lambda0) / (lambda2 + _EPS)
        ).astype(np.float32)
        result["linearity"][sl] = (
            (lambda2 - lambda1) / (lambda2 + _EPS)
        ).astype(np.float32)
        # The often suggested eigengap / lambda2 equals planarity exactly.
        # This lambda1-normalized version is retained as a distinct diagnostic.
        result["eigengap01_rel_l1"][sl] = (
            (lambda1 - lambda0) / (lambda1 + _EPS)
        ).astype(np.float32)
        result["normal_valid"][sl] = valid

    for key in (
        "normal",
        "lambda0",
        "lambda1",
        "lambda2",
        "surface_variation",
        "planarity",
        "linearity",
        "eigengap01_rel_l1",
    ):
        value = result[key]
        if value.ndim == 1:
            value[~result["normal_valid"]] = np.nan
        else:
            value[~result["normal_valid"], :] = np.nan
    return result


def _query_knn(
    points: np.ndarray, max_neighbors: int, workers: int
) -> tuple[np.ndarray, np.ndarray]:
    tree = cKDTree(points)
    distance, index = tree.query(points, k=max_neighbors + 1, workers=workers)
    row = np.arange(points.shape[0])[:, None]
    non_self = index != row
    counts = non_self.sum(axis=1)
    if not np.all(counts == max_neighbors):
        raise RuntimeError("self point was not returned exactly once by cKDTree")
    return (
        index[non_self].reshape(points.shape[0], max_neighbors),
        distance[non_self].reshape(points.shape[0], max_neighbors),
    )


def estimate_knn_pca(
    points: np.ndarray,
    k_values: Iterable[int],
    *,
    workers: int = -1,
    chunk_size: int = 32768,
    abs_eigen_eps: float = 1e-12,
    relative_rank_eps: float = 1e-6,
) -> dict[int, dict[str, np.ndarray]]:
    """Estimate local PCA geometry for several K values with one KNN query."""
    points = _validate_points(points)
    k_values = _validate_scales(k_values, points.shape[0])
    neighbor_index, neighbor_distance = _query_knn(points, k_values[-1], workers)
    output = {}
    for k in k_values:
        output[k] = _pca_from_padded_neighbors(
            points,
            neighbor_index[:, :k],
            np.full(points.shape[0], k, dtype=np.int32),
            neighbor_distance[:, k - 1],
            chunk_size=chunk_size,
            abs_eigen_eps=abs_eigen_eps,
            relative_rank_eps=relative_rank_eps,
        )
    return output


def _query_radius_padded(
    points: np.ndarray,
    radius: float,
    *,
    min_neighbors: int,
    max_neighbors: int | None,
    workers: int,
    fallback_to_knn: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    if not np.isfinite(radius) or radius <= 0:
        raise ValueError("radius must be a positive finite value")
    tree = cKDTree(points)
    lists = tree.query_ball_point(points, radius, workers=workers, return_sorted=True)
    if max_neighbors is None:
        max_neighbors = max(max(len(item) - 1, 0) for item in lists)
    max_neighbors = int(max_neighbors)
    if max_neighbors < min_neighbors:
        raise ValueError("max_neighbors must be >= min_neighbors")

    knn_index = knn_distance = None
    if fallback_to_knn:
        knn_index, knn_distance = _query_knn(points, min_neighbors, workers)

    padded = np.zeros((points.shape[0], max_neighbors), dtype=np.int64)
    counts = np.zeros(points.shape[0], dtype=np.int32)
    support = np.full(points.shape[0], np.nan, dtype=np.float64)
    for point_index, candidates in enumerate(lists):
        candidates = np.asarray(candidates, dtype=np.int64)
        candidates = candidates[candidates != point_index]
        if candidates.size:
            delta = points[candidates] - points[point_index]
            distance = np.linalg.norm(delta, axis=1)
            order = np.argsort(distance, kind="stable")[:max_neighbors]
            candidates, distance = candidates[order], distance[order]
        else:
            distance = np.empty(0, dtype=np.float64)
        if candidates.size < min_neighbors and fallback_to_knn:
            candidates = knn_index[point_index]
            distance = knn_distance[point_index]
        count = min(candidates.size, max_neighbors)
        if count:
            padded[point_index, :count] = candidates[:count]
            support[point_index] = distance[count - 1]
        counts[point_index] = count
    return padded, counts, support


def estimate_radius_pca(
    points: np.ndarray,
    radii: Iterable[float],
    *,
    min_neighbors: int = 3,
    max_neighbors: int | None = None,
    workers: int = -1,
    chunk_size: int = 32768,
    abs_eigen_eps: float = 1e-12,
    relative_rank_eps: float = 1e-6,
) -> dict[float, dict[str, np.ndarray]]:
    """Estimate PCA normals from strict physical-radius neighborhoods."""
    points = _validate_points(points)
    output = {}
    for radius in sorted(set(float(value) for value in radii)):
        index, count, support = _query_radius_padded(
            points,
            radius,
            min_neighbors=min_neighbors,
            max_neighbors=max_neighbors,
            workers=workers,
            fallback_to_knn=False,
        )
        output[radius] = _pca_from_padded_neighbors(
            points,
            index,
            count,
            support,
            chunk_size=chunk_size,
            abs_eigen_eps=abs_eigen_eps,
            relative_rank_eps=relative_rank_eps,
        )
    return output


def estimate_hybrid_pca(
    points: np.ndarray,
    radius: float,
    *,
    min_neighbors: int,
    max_neighbors: int,
    workers: int = -1,
    chunk_size: int = 32768,
    abs_eigen_eps: float = 1e-12,
    relative_rank_eps: float = 1e-6,
) -> dict[str, np.ndarray]:
    """Radius neighborhood capped at max_neighbors with KNN minimum fallback."""
    points = _validate_points(points)
    index, count, support = _query_radius_padded(
        points,
        radius,
        min_neighbors=min_neighbors,
        max_neighbors=max_neighbors,
        workers=workers,
        fallback_to_knn=True,
    )
    return _pca_from_padded_neighbors(
        points,
        index,
        count,
        support,
        chunk_size=chunk_size,
        abs_eigen_eps=abs_eigen_eps,
        relative_rank_eps=relative_rank_eps,
    )


def compute_incidence_cos(
    points: np.ndarray,
    normals: np.ndarray,
    *,
    sensor_origin: np.ndarray | None = None,
    normal_valid: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Return abs(n dot ray) and a validity mask in the sensor frame."""
    points = _validate_points(points)
    normals = np.asarray(normals, dtype=np.float64)
    if normals.shape != points.shape:
        raise ValueError(f"normals must have shape {points.shape}, got {normals.shape}")
    origin = (
        np.zeros(3, dtype=np.float64)
        if sensor_origin is None
        else np.asarray(sensor_origin, dtype=np.float64).reshape(3)
    )
    ray = points - origin
    range_meter = np.linalg.norm(ray, axis=1)
    normal_norm = np.linalg.norm(normals, axis=1)
    valid = (
        np.isfinite(ray).all(axis=1)
        & np.isfinite(normals).all(axis=1)
        & (range_meter > _EPS)
        & (normal_norm > _EPS)
    )
    if normal_valid is not None:
        valid &= np.asarray(normal_valid, dtype=bool)
    incidence = np.full(points.shape[0], np.nan, dtype=np.float32)
    ray_direction = ray[valid] / range_meter[valid, None]
    unit_normal = normals[valid] / normal_norm[valid, None]
    incidence[valid] = np.clip(
        np.abs(np.einsum("ij,ij->i", unit_normal, ray_direction)), 0.0, 1.0
    ).astype(np.float32)
    return incidence, valid
