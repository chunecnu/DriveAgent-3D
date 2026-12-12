"""Attribute labeled nuScenes returns to same-class 3-D boxes in vehicle coordinates."""
import sqlite3
import numpy as np

from .nearest_window import canonical_category, collect_window, nearest_row, window_receipt
from .nuscenes_classes import NAMES


def box_nearest(points, labels, boxes, category):
    name = "pedestrian" if category == "person" else category
    if name not in NAMES[:10]:
        raise ValueError(f"nuScenes 没有该目标的可用实例框类别：{category}")
    rows = np.flatnonzero(labels == NAMES.index(name))
    xyz = points[rows, :3]
    candidates = []
    for box in boxes:
        if box["name"] != name:
            continue
        local = (xyz - box["center"]) @ np.asarray(box["rotation"])
        inside = np.all(np.abs(local) <= np.asarray(box["size"]) * .5 + 1e-6, axis=1)
        candidates.append((box["instance_token"], rows[inside]))
    return nearest_row(points, candidates)


def nuscenes_action(state, name, semantic, boxes_for):
    def apply(category):
        category = canonical_category(category)
        try:
            observations = ((n, box_nearest(xyz, truth, boxes_for(n), category))
                            for n, (xyz, truth, _pred) in semantic.frames.items())
            plan = collect_window(name, category, observations, dataset="nuScenes",
                                  evidence="GT lidarseg returns inside same-class annotated boxes, instance_token")
        except (KeyError, ValueError, OSError, sqlite3.Error) as error:
            return {"error": str(error)}
        state["nearest_window"] = plan
        for key in ("diagnosis", "comparison", "spatial_selection", "class_filter"):
            state.pop(key, None)
        return window_receipt(plan)
    return apply
