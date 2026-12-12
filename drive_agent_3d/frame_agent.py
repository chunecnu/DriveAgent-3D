"""Agent tools bound to one real nuScenes frame, prediction source and protocol."""

from dataclasses import dataclass, field

import numpy as np
from agents import Agent, function_tool

from . import APP_NAME
from .nuscenes_classes import NAMES
from .semantic_commands import SceneSegmentation, batch_tool
from .semantic_filter import GUIDE, SemanticFilter, filter_tool
from .spatial_query import SpatialQuery, spatial_tools
from .segmentation_diagnosis import GUIDE as DIAGNOSIS_GUIDE, diagnosis_tool
from .segmentation_errors import iou_metrics, ranked_errors


@dataclass
class FrameAnalysis:
    context: dict
    matrix: np.ndarray | None
    events: list = field(default_factory=list)
    selected_row: int | None = None

    spatial: SpatialQuery | None = None

    semantic: SemanticFilter | None = None
    commands: SceneSegmentation | None = None
    diagnosis: dict | None = None
    nearest_action: object = None

    def record(self, tool, arguments, result):
        result = {**self.context, **result}
        self.events.append({"tool": tool, "arguments": arguments, "result": result})
        return result

    def get_error_ranking(self, limit: int):
        pairs = ranked_errors(self.matrix)
        rows = [{"rank": n, "truth_class": NAMES[i], "predicted_class": NAMES[j], "points": count}
                for n, (i, j, count) in enumerate(pairs[:max(0, limit)], start=1)]
        return self.record("get_error_ranking", {"limit": limit}, {
            "valid_points": int(self.matrix.sum()), "error_points": sum(p[2] for p in pairs),
            "pair_count": len(pairs), "ranking": rows,
        })

    def highlight_error_pair(self, truth_class: str, predicted_class: str):
        args = {"truth_class": truth_class, "predicted_class": predicted_class}
        for row, (i, j, count) in enumerate(ranked_errors(self.matrix)):
            if (NAMES[i], NAMES[j]) == (truth_class, predicted_class):
                self.selected_row = row
                return self.record("highlight_error_pair", args, {
                    "highlighted": True, **args, "points": count, "rank": row + 1,
                })
        return self.record("highlight_error_pair", args, {
            "highlighted": False, "reason": "本帧没有该误分对。",
        })


def build_frame_agent(frame, model):
    @function_tool
    def get_frame_iou() -> dict:
        """Compute this frame's mIoU and per-class IoU percentages, intersections and unions."""
        return frame.record("get_frame_iou", {}, iou_metrics(frame.matrix))

    @function_tool
    def get_error_ranking(limit: int) -> dict:
        """Return the first limit confusion pairs ranked by count for the current frame."""
        return frame.get_error_ranking(limit)

    @function_tool
    def highlight_error_pair(truth_class: str, predicted_class: str) -> dict:
        """Highlight a confusion pair using the exact training class names from the ranking."""
        return frame.highlight_error_pair(truth_class, predicted_class)

    tools = [get_frame_iou, get_error_ranking, highlight_error_pair] if frame.matrix is not None else []
    spatial_context = ""
    if frame.nearest_action:
        from .nearest_window import nearest_tool
        tools.append(nearest_tool(frame.nearest_action))
    if frame.matrix is not None:
        number = frame.context.get("frame", 1)
        tools.append(diagnosis_tool(frame, {number: frame.matrix}, {number: (frame.context.get("scene"), number)}))
        spatial_context = DIAGNOSIS_GUIDE
    if frame.spatial is not None:
        tools.extend(spatial_tools(frame.spatial, frame.record))
        spatial_context += (f"当前可定位类别 {NAMES}，人行道=sidewalk。上次空间筛选：{frame.spatial.previous_description}。"
                           "用户说前后左右或视图中心前方时，默认按自车中心及车头方向定位，回答说明坐标基准。"
                           "若明确按屏幕/相机视线则说明当前只支持自车坐标。"
                           "对已有空间点索引跨标签来源复核时调用 refine_spatial_selection。需要建立这个索引时用 highlight_spatial_class。")
    if frame.commands is not None:
        tools.append(batch_tool(frame.commands, frame.context["scene"]))
    if frame.semantic is not None:
        tools.append(filter_tool(frame.semantic))
        spatial_context += GUIDE + f" 当前类别选区：{frame.semantic.selection}。"
    metrics_guide = (
            "涉及当前帧数字、排名、类别时必须查询当前工具。按点数排名，忽略标签已排除。"
            "按名次定位时先用 get_error_ranking 查询足够多的条目，再用返回的两个类别名"
            "调用 highlight_error_pair。若用户延续上轮高亮，如‘那第二种呢’，继续查询并高亮。"
            "若只询问统计就只查询。若该名次不存在，说明实际有多少组。"
            "点云一次高亮一组误分。mIoU、逐类 IoU 或交并集用 get_frame_iou，"
            "报告本帧非空并集类别数；空并集为未定义，忽略点已排除。"
    ) if frame.matrix is not None else "当前只有真值标注；模型评测需要本帧预测。"
    return Agent(
        name=APP_NAME,
        instructions=(
            "逐帧最近目标或最近的车换车换色时调用 highlight_nearest_each_scan（如已提供），严格限于所选窗口。 "
            f"你分析当前 nuScenes 帧 {frame.context}。一般对话直接回答。本帧测量和定位使用已注册工具。{spatial_context}"
            f"{metrics_guide}"
            "报告本帧结果时根据工具的实际返回，将误分原因的假设和实测结果区分开。"
        ),
        model=model,
        tools=tools,
    )
