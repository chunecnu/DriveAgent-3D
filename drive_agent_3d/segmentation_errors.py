"""Per-frame counts in nuScenes training-ID order; rows are truth, columns prediction."""

import numpy as np

from .nuscenes_classes import NAMES


def confusion_matrix(truth, prediction, names=NAMES):
    valid = truth != -1
    # Promote before multiplying: nuScenes training labels are stored as int8.
    pairs = truth[valid].astype(np.int64) * len(names) + prediction[valid].astype(np.int64)
    return np.bincount(pairs, minlength=len(names) ** 2).reshape(len(names), len(names))


def ranked_errors(matrix):
    """Return (truth ID, prediction ID, points), largest first with stable ID tie breaks."""
    return sorted(
        ((int(i), int(j), int(matrix[i, j])) for i, j in zip(*matrix.nonzero()) if i != j),
        key=lambda pair: (-pair[2], pair[0], pair[1]),
    )


def iou_metrics(matrix, names=NAMES):
    """Macro IoU (%) over classes with a nonzero union on full-resolution valid points."""
    intersection = np.diag(matrix)
    union = matrix.sum(axis=0) + matrix.sum(axis=1) - intersection
    present = union > 0
    scores = np.divide(100.0 * intersection, union, out=np.zeros(len(names)), where=present)
    return {
        "valid_points": int(matrix.sum()),
        "classes_in_mean": int(present.sum()),
        "miou_percent": float(scores[present].mean()) if present.any() else None,
        "per_class": {
            name: {"intersection": int(intersection[i]), "union": int(union[i]),
                   "iou_percent": float(scores[i]) if present[i] else None}
            for i, name in enumerate(names)
        },
    }
