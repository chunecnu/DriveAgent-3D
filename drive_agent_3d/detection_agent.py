"""Lookup and focus visible nuScenes objects in ego coordinates."""
from collections import Counter
from dataclasses import dataclass, field
from math import hypot, isfinite
from typing import Literal

from agents import Agent, function_tool

from . import APP_NAME
from .detection_data import CLASSES
from .detection_comparison import ERROR_TYPES

Layer = Literal["prediction", "annotation"]
Direction = Literal["all", "front", "rear", "left", "right", "front_left", "front_right", "rear_left", "rear_right"]


def matching_boxes(layers, layer, category, direction, radius):
    if layer not in layers:
        raise ValueError("该图层未显示或尚未运行检测，请先在页面启用。")
    if category is not None and category not in CLASSES:
        raise ValueError("请选择有效的 nuScenes 检测类别。")
    if radius is not None and (not isfinite(radius) or radius < 0):
        raise ValueError("距离必须是非负有限数。")
    matches = []
    for obj in layers[layer]:
        x, y = obj["center"][:2]
        distance = hypot(x, y)
        sides = {"front": x > 0, "rear": x < 0, "left": y > 0, "right": y < 0}
        if category is not None and obj["name"] != category:
            continue
        if direction != "all" and not all(sides[p] for p in direction.split("_")):
            continue
        if radius is None or distance <= radius:
            matches.append((distance, obj["id"], obj))
    matches.sort(key=lambda m: (m[0], m[1]))
    return matches


@dataclass
class DetectionQuery:
    context: dict
    layers: dict
    events: list = field(default_factory=list)
    focus: str | None = None

    comparison: object | None = None
    position: int = 0
    difference: dict | None = None

    def compare(self, whole_window, scene, frame, category, detector, difference, highlight):
        data = self.comparison
        if data is None:
            return {"error": "请在检测页同时选择所需的检测模型。"}
        if category and category not in self.context["classes"]:
            return {"error": "该类别不在当前检测类别筛选范围内。"}
        if difference == "shared_miss" and detector is None:
            detector = data.models[0]
        if difference and (difference not in ERROR_TYPES or detector not in data.models):
            return {"error": "请指定已选的模型和有效的差异类型。", "detectors": data.models}
        if frame is not None:
            addr = (scene or self.context["scene"], frame)
            positions = [i for i, address in enumerate(data.addresses) if address == addr]
        elif whole_window:
            positions = [i for i, address in enumerate(data.addresses) if not scene or address[0] == scene]
        else:
            positions = [self.position] if scene in (None, self.context["scene"]) else []
        if not positions:
            return {"error": "指定的场景或帧不在当前窗口。"}
        result = data.report(positions, category)
        result.update(confidence_threshold=self.context["score_threshold"],
                      start=data.addresses[positions[0]], end=data.addresses[positions[-1]])
        if not category and not difference:
            result["by_category"] = {name: data.report(positions, name)["models"] for name in self.context["classes"]}
        if len(positions) > 1:
            result["per_frame"] = [dict(scene=data.addresses[i][0], frame=data.addresses[i][1],
                                        models=data.report([i], category)["models"]) for i in positions]
        if difference:
            observations = []
            count = 0
            for i in positions:
                boxes = data.objects(i, detector, difference, category)
                count += len(boxes)
                for b in boxes[:max(0, 25-len(observations))]:
                    observations.append(dict(scene=data.addresses[i][0], frame=data.addresses[i][1],
                                             id=b["id"], category=b["name"], center_ego_m=list(b["center"]),
                                             confidence=b.get("score")))
            result.update(detector=detector, difference=difference, count=count if result["scored_frames"] else None, examples=observations)
            if highlight and result["scored_frames"]:
                self.difference = dict(model=detector, kind=difference, category=category, positions=positions)
                result["highlighted_boxes"] = count
        self.events.append({"tool": "compare_detection_models", "arguments": {"detector": detector,
                            "category": category, "difference": difference}, "result": result})
        return result

    def lookup(self, layer, category, direction, radius, nearest):
        args = dict(layer=layer, category=category, direction=direction, radius=radius, nearest=nearest)
        try:
            matches = matching_boxes(self.layers, layer, category, direction, radius)
        except ValueError as exc:
            result = {"error": str(exc)}
        else:
            result = {"count": len(matches), "categories": dict(Counter(m[2]["name"] for m in matches))}
            if nearest:
                self.focus = ""
            if nearest and matches:
                distance, self.focus, obj = matches[0]
                result["highlight"] = {"id": self.focus, "name": obj["name"], "center_ego_m": obj["center"],
                                       "distance_m": distance, "score": obj.get("score")}
        result = {**self.context, **args, **result}
        self.events.append({"tool": "query_boxes", "arguments": args, "result": result})
        return result


def build_detection_agent(view, model):
    @function_tool
    def query_boxes(layer: Layer, category: str | None = None, direction: Direction = "all",
                    radius_m: float | None = None, highlight_nearest: bool = False, detector: str | None = None) -> dict:
        """Count visible boxes by class and optionally highlight the nearest box center.
        Use the displayed source. Prefer prediction when available; if only annotations are shown,
        use annotation for an unspecified source. Report the actual source.
        """
        if layer == "prediction" and view.comparison:
            layer = detector or view.comparison.models[0]
        return view.lookup(layer, category, direction, radius_m, highlight_nearest)

    @function_tool
    def compare_detection_models(whole_window: bool = False, scene: str | None = None,
                                 frame: int | None = None, category: str | None = None,
                                 detector: str | None = None,
                                 difference: Literal["false_positive","missed","unique_hit","unique_miss","shared_miss"] | None = None,
                                 highlight: bool = False) -> dict:
        """Compare all selected detectors against the same GT in the submitted frame or window.
        Set detector and difference for error boxes; unique_hit/miss are relative to all other detectors.
        Use the English nuScenes category. Frame is a 1-based number within scene.
        """
        return view.compare(whole_window, scene, frame, category, detector, difference, highlight)

    @function_tool
    def inspect_selected_boxes() -> dict:
        """Return the selected box centers, categories, distances and detection scores in this frame."""
        selected = view.context.get("selected_ids", [])
        boxes = {b["id"]: (source, b) for source, rows in view.layers.items() for b in rows}
        observed = []
        for key in selected:
            if key in boxes:
                source, b = boxes[key]
                observed.append(dict(id=key, source=source, category=b["name"], center_ego_m=list(b["center"]),
                                     distance_m=hypot(*b["center"][:2]), size_m=list(b["size"]), score=b.get("score")))
        return dict(scene=view.context["scene"], frame=view.context["frame"], boxes=observed,
                    absent=[key for key in selected if key not in boxes])

    tools = [query_boxes, inspect_selected_boxes]
    if view.comparison:
        tools.append(compare_detection_models)
    selection_help = "" if view.comparison else "独立检测页支持多选检测模型比较，涉及两个模型时请提示在侧栏同时勾选所需模型。"
    return Agent(name=APP_NAME, model=model, tools=tools,
                 instructions=f"{selection_help}当前 nuScenes 检测帧：{view.context}。可见图层 {list(view.layers)}。"
                              "用户询问所选目标之间的差异时调用 inspect_selected_boxes。多选模型比较优劣、漏检、误检或互补时调用 compare_detection_models，明确所选帧或窗口、阈值和覆盖。高亮差异时传 highlight=true。按请求指标比较，避免将局部诊断称作官方 mAP 或 NDS。区别同一目标在多帧的观测次数与独立实例数。"
                              f"检测类别 {CLASSES}。位置、数量和高亮必须查询工具。预测和人工标注分别报告。"
                              "预测框来自工具结果中 detector 指定的模型。切换模型后，以这次查询的框、分数及编号为准。"
                              "用户未指定来源时优先使用当前可见的预测；仅有标注时使用 annotation 并说明来源。用户明确指定来源时遵循其要求。"
                              "前方是自车 +x、左侧是 +y，按框中心水平距离定位。报告置信度时使用预测分数。"
                              "当前类别和分数筛选对查询生效。没有运行模型时仍可普通对话。")
