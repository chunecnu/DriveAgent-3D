"""网页和 Agent 共用的场景操作。"""

from dataclasses import dataclass, field
from math import hypot
from typing import Literal

from .demo_scene import OBJECTS

Layer = Literal["detection", "segmentation", "occupancy"]
Category = Literal["car", "pedestrian"]


@dataclass
class ViewState:
    layer: Layer = "detection"
    selected_id: str | None = None
    events: list[dict] = field(default_factory=list)

    def record(self, tool, arguments, result):
        self.events.append({"tool": tool, "arguments": arguments, "result": result})
        return result


def select_layer(view: ViewState, layer: Layer) -> dict:
    view.layer = layer
    view.selected_id = None
    return view.record("select_layer", {"layer": layer}, {"visible_layer": layer})


def highlight_nearest(view: ViewState, category: Category) -> dict:
    candidates = (obj for obj in OBJECTS if obj.category == category)
    nearest = min(candidates, key=lambda obj: hypot(*obj.center[:2]))
    view.layer = "detection"
    view.selected_id = nearest.object_id
    result = {
        "object_id": nearest.object_id,
        "xy_distance_m": round(hypot(*nearest.center[:2]), 2),
        "center_m": nearest.center,
        "visible_layer": view.layer,
    }
    return view.record("highlight_nearest", {"category": category}, result)
