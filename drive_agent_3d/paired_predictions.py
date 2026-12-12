"""Pointwise changes between two aligned predictions of a nuScenes validation scan."""

from dataclasses import dataclass, field
from typing import Literal

from agents import Agent, function_tool
import numpy as np

from . import APP_NAME
from .nuscenes_classes import NAMES
from .spatial_query import SpatialQuery, spatial_tools
from .segmentation_errors import confusion_matrix, iou_metrics, ranked_errors

BASELINE = "LitePT-S · Baseline · epoch 43"
RANGEPROTO = "LitePT-S · RangeProto · epoch 140"
Group = Literal["both", "corrected", "new_errors"]
VIEWS = {"both": "两组同时显示", "corrected": "只看纠正点", "new_errors": "只看新增误分"}


@dataclass
class PairedFrame:
    context: dict
    truth: np.ndarray
    reference: np.ndarray
    candidate: np.ndarray
    events: list = field(default_factory=list)
    focus: str | None = None
    spatial: SpatialQuery | None = None

    def __post_init__(self):
        self.valid = self.truth >= 0
        self.corrected = self.valid & (self.reference != self.truth) & (self.candidate == self.truth)
        self.new_errors = self.valid & (self.reference == self.truth) & (self.candidate != self.truth)

    def transitions(self, group):
        mask = self.corrected if group == "corrected" else self.new_errors
        matrix = confusion_matrix(self.reference[mask], self.candidate[mask])
        return [{"truth": NAMES[j if group == "corrected" else i],
                 "reference": NAMES[i], "candidate": NAMES[j], "points": count}
                for i, j, count in ranked_errors(matrix)]

    def compare_frame_iou(self):
        reference = iou_metrics(confusion_matrix(self.truth, self.reference))
        candidate = iou_metrics(confusion_matrix(self.truth, self.candidate))
        delta = None
        if reference["valid_points"]:
            delta = candidate["miou_percent"] - reference["miou_percent"]
        report = {**self.context, "reference_metrics": reference, "candidate_metrics": candidate,
                  "miou_change_percentage_points": delta}
        self.events.append({"tool": "compare_frame_iou", "arguments": {}, "result": report})
        return report

    def compare(self, group: Group):
        # A model may ask for the two groups in separate tool calls in one turn.
        self.focus = group if self.focus is None or self.focus == group else "both"
        fixed = int(self.corrected.sum())
        added = int(self.new_errors.sum())
        result = {**self.context, "valid_points": int(self.valid.sum()),
                  "corrected": fixed, "new_errors": added, "net_correct_points": fixed-added,
                  "highlight": self.focus}
        for category in ("corrected", "new_errors"):
            if self.focus in ("both", category):
                result[category + "_transitions"] = self.transitions(category)
        self.events.append({"tool": "compare_predictions", "arguments": {"group": group}, "result": result})
        return result


def build_paired_agent(frame, model):
    @function_tool
    def compare_frame_iou() -> dict:
        """Get both models' frame mIoU and per-class IoU, plus the mIoU change in percentage points."""
        return frame.compare_frame_iou()

    @function_tool
    def compare_predictions(group: Group) -> dict:
        """Compare the selected reference and candidate models at the same original points, and highlight both
        groups, only corrected points, or only newly incorrect points, as requested."""
        return frame.compare(group)

    tools = [compare_frame_iou, compare_predictions]
    spatial_guide = ""
    if frame.spatial is not None:
        def record(tool, args, result):
            result = {**frame.context, **result}
            frame.events.append({"tool": tool, "arguments": args, "result": result})
            return result
        tools.extend(spatial_tools(frame.spatial, record))
        spatial_guide = (f"空间查询类别 {NAMES}，上轮选区 {frame.spatial.previous_description}。"
                         "自车前后左右和范围查询用 highlight_spatial_class，明确标签来源。"
                         "reference 为 A，candidate 为 B。就看刚才这片时调用 refine_spatial_selection。"
                         "在 B 判为人行道、A 判为地形的选区内验证 B 是否纠正，用 truth 再筛 sidewalk。")
    return Agent(name=APP_NAME, model=model, tools=tools,
                 instructions=(
                     f"{spatial_guide}你分析此帧 {frame.context}。工具返回 error 时不要声称已定位或点数为零。定量问题或高亮请求必须调用工具。"
                     "使用上下文中的实际模型名，差值方向为 candidate 减 reference。纠正点指参考模型错而对比模型对，新增误分恰好相反；忽略标签排除。"
                     "用户想看两类时 group=both（绿色纠正、橙色新增），只看其一则选择相应组。"
                     "mIoU 和逐类 IoU 用 compare_frame_iou，差值用百分点。每个模型单独排除并集为零的类，"
                     "报告各自实际计入的类别数，仅询问指标时只调用该工具。"
                     "报告实测点数、主要的真值和预测变化，保留英文类别名。净变化是正确点数差，"
                     "不要将它解释为 mIoU 或据此推断全验证集效果、算法成因。"
                 ))
