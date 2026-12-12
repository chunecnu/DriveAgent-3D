"""Filter original LiDAR points by semantic label and ego-frame ground-plane geometry."""

from dataclasses import dataclass
from typing import Literal

import streamlit as st
from .scene_alignment import load_calibrations

from agents import function_tool
import numpy as np

from .nuscenes_classes import NAMES

Direction = Literal["all", "front", "back", "left", "right", "front_left", "front_right",
                    "back_left", "back_right"]
Source = Literal["current", "truth", "prediction", "reference", "candidate"]
calibrations_for = st.cache_resource(show_spinner=False)(load_calibrations)


def ego_coordinates(root, frame, points):
    transform = calibrations_for(root)[frame.calibration_token]
    return points[:, :3] @ transform[:3, :3].T + transform[:3, 3]


@dataclass
class SpatialQuery:
    ego_xyz: np.ndarray
    truth: np.ndarray
    prediction: np.ndarray | None
    default_source: str
    previous: dict | None = None
    selection: dict | None = None

    reference: np.ndarray | None = None

    @property
    def previous_description(self):
        return {k: v for k, v in (self.previous or {}).items() if k != "indices"}

    def match(self, category, direction, max_distance_m, source, within_previous=False):
        source = self.default_source if source == "current" else source
        layers = {"truth": self.truth, "prediction": self.prediction}
        if self.reference is not None:
            layers.update(reference=self.reference, candidate=self.prediction)
        labels = layers.get(source)
        if labels is None:
            return {"error": "本视图没有请求的模型输出。可选择已有图层或语义真值。"}
        if category not in NAMES or (max_distance_m is not None and
                                    (not np.isfinite(max_distance_m) or max_distance_m < 0)):
            return {"error": "需要有效训练类别和非负的水平距离。"}
        x, y = self.ego_xyz[:, 0], self.ego_xyz[:, 1]
        distance = np.hypot(x, y)
        mask = labels == NAMES.index(category)
        if within_previous:
            previous = self.selection if self.selection is not None else self.previous
            if previous is None:
                return {"error": "尚无可继续筛选的空间高亮。"}
            subset = np.zeros(len(labels), dtype=bool)
            subset[previous["indices"]] = True
            mask &= subset
        if max_distance_m is not None:
            mask &= distance <= max_distance_m
        sides = {"front": x > 0, "back": x < 0, "left": y > 0, "right": y < 0}
        if direction != "all":
            for part in direction.split("_"):
                mask &= sides[part]
        args = dict(category=category, direction=direction, max_distance_m=max_distance_m, source=source, within_previous=within_previous)
        count = int(mask.sum())
        self.selection = {**args, "indices": np.flatnonzero(mask)}
        return {**args, "points": count, "highlighted": bool(count), "coordinate_frame": "自车中心，水平距离（米）"}


def spatial_tools(query, record):
    @function_tool
    def highlight_spatial_class(category: str, direction: Direction = "all",
                                max_distance_m: float | None = None, source: Source = "current") -> dict:
        """Start a new search on this full frame. Highlight points from a semantic layer in
        an ego-relative direction within a horizontal radius. In paired view reference=A, candidate=B.
        """
        args = dict(category=category, direction=direction, max_distance_m=max_distance_m, source=source)
        return record("highlight_spatial_class", args, query.match(**args))

    @function_tool
    def refine_spatial_selection(category: str, source: Source) -> dict:
        """Within the last highlighted point indices, keep those classified as category by source.
        For the paired view use reference for model A, candidate for B and truth for ground truth.
        """
        args = dict(category=category, source=source)
        return record("refine_spatial_selection", args,
                      query.match(category, "all", None, source, within_previous=True))

    tools = [highlight_spatial_class]
    if query.previous is not None:
        tools.append(refine_spatial_selection)
    return tools
