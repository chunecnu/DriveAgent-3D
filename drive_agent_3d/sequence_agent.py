"""Compare full-resolution confusion counts across an ordered nuScenes window."""

from dataclasses import dataclass, field
from fractions import Fraction
from typing import Callable
import sqlite3

import numpy as np
from agents import Agent, function_tool

from .box_cloud import box_returns
from . import APP_NAME
from .nuscenes_classes import NAMES
from .semantic_commands import SceneSegmentation, batch_tool
from .semantic_filter import ALIASES, GUIDE, SemanticFilter, filter_tool
from .segmentation_diagnosis import GUIDE as DIAGNOSIS_GUIDE, diagnosis_tool
from .segmentation_errors import iou_metrics


@dataclass
class SequenceAnalysis:
    context: dict
    matrices: dict[int, np.ndarray]
    events: list = field(default_factory=list)
    result: dict | None = None
    semantic: SemanticFilter | None = None

    boxes_for: Callable | None = None
    addresses: dict = field(default_factory=dict)
    commands: SceneSegmentation | None = None
    diagnosis: dict | None = None
    nearest_action: object = None

    def measure_distance(self, category=None, frame_number=None):
        view = self.semantic
        number = self.context["playback_frame"] if frame_number is None else frame_number
        if number not in view.frames:
            return {"error": "指定帧不在当前回放窗口中。"}
        scene, local = self.addresses[number]
        spec = view.selection or {}
        categories = spec.get("categories", [])
        if category is None and len(categories) == 1:
            category = categories[0]
        category = ALIASES.get(category, category)
        if category not in NAMES:
            return {"error": "请指出要测量的类别。", "selected_classes": categories}
        xyz, truth, pred = view.frames[number]
        use_selection = category in categories and view.applies_to(number)
        source = spec["source"] if use_selection else self.context["distance_label_source"]
        labels = pred if source == "prediction" else truth
        rows = view.indices(number) if use_selection else np.arange(len(labels))
        points = xyz[rows[labels[rows] == NAMES.index(category)]]
        result = dict(scene=scene, frame=local, playback_frame=number, category=category,
                      source=source, selected_points=len(points), selection_applied=use_selection,
                      box_source="nuScenes 原始标注", origin="当前帧自车坐标原点", instances=[])
        if len(points):
            result["nearest_point_3d_m"] = round(float(np.linalg.norm(points, axis=1).min()), 3)
            try:
                boxes = [b for b in self.boxes_for(number) if b["name"] == category]
            except (OSError, KeyError, ValueError, sqlite3.Error) as error:
                result["box_error"] = str(error)
            else:
                inside, counts = box_returns(points, len(points), boxes)
                result["unmatched_points"] = int((~inside).sum())
                for box in boxes:
                    hits = counts[box["id"]][1]
                    if hits:
                        center = np.asarray(box["center"])
                        result["instances"].append(dict(instance=box["instance_token"], points_in_box=hits,
                            center_ego_xyz_m=center.round(3).tolist(),
                            center_3d_m=round(float(np.linalg.norm(center)), 3),
                            center_horizontal_m=round(float(np.linalg.norm(center[:2])), 3)))
                result["instances"].sort(key=lambda row: row["center_3d_m"])
        self.events.append({"tool": "measure_semantic_distance", "arguments": {"frame_number": number, "category": category},
                            "result": result})
        return result

    def get_window_iou(self, frame_number=None):
        report = dict(self.context)
        if frame_number is None:
            report["window"] = iou_metrics(np.sum(list(self.matrices.values()), axis=0))
            report["frames"] = []
            for number, matrix in self.matrices.items():
                metrics = iou_metrics(matrix)
                report["frames"].append({"frame": number, "miou_percent": metrics["miou_percent"],
                                         "classes_in_mean": metrics["classes_in_mean"]})
        elif frame_number in self.matrices:
            report.update(frame=frame_number, **iou_metrics(self.matrices[frame_number]))
        else:
            report["error"] = "指定帧不在当前窗口中。"
        self.events.append({"tool": "get_window_iou", "arguments": {"frame_number": frame_number},
                            "result": report})
        return report

    def compare_pair_rates(self, truth_class, predicted_class, focus_frame=None):
        args = {"truth_class": truth_class, "predicted_class": predicted_class, "focus_frame": focus_frame}
        result = {**self.context, **args, "frames": [], "highest_frames": [], "highlight": None}
        if truth_class not in NAMES or predicted_class not in NAMES or truth_class == predicted_class:
            result["error"] = "需要两个不同的有效训练类别。"
        else:
            i, j = NAMES.index(truth_class), NAMES.index(predicted_class)
            rates = {}
            for number, matrix in self.matrices.items():
                total, wrong = int(matrix[i].sum()), int(matrix[i, j])
                if total:
                    rates[number] = Fraction(wrong, total)
                result["frames"].append({
                    "frame": number, "misclassified": wrong, "truth_points": total,
                    "percent": round(100 * float(rates[number]), 4) if total else None,
                })
            if rates:
                highest = max(rates.values())
                winners = [n for n, rate in rates.items() if rate == highest]
                result["highest_frames"] = winners
                focus = winners[0] if focus_frame is None else focus_frame
                if focus in rates and self.matrices[focus][i, j]:
                    result["highlight"] = {"frame": focus, "truth_id": i, "prediction_id": j,
                                           "points": int(self.matrices[focus][i, j])}
                elif focus_frame is not None and focus_frame not in self.matrices:
                    result["error"] = "指定帧不在当前窗口中。"
        self.result = result
        self.events.append({"tool": "compare_pair_rates", "arguments": args, "result": result})
        return result


def build_sequence_agent(analysis, model):
    @function_tool
    def get_window_iou(frame_number: int | None = None) -> dict:
        """Get pooled window mIoU, per-class IoU and frame mIoUs, or IoU details for a scene frame."""
        return analysis.get_window_iou(frame_number)

    @function_tool
    def compare_pair_rates(truth_class: str, predicted_class: str, focus_frame: int | None = None) -> dict:
        """Compare a directed error rate across all selected frames and highlight exact points.
        By default highlight the earliest highest-rate frame. Supply an absolute scene frame
        number only when the user explicitly asks to locate a particular frame.
        """
        return analysis.compare_pair_rates(truth_class, predicted_class, focus_frame)

    tools = [get_window_iou, compare_pair_rates] if analysis.matrices else []
    guide = ""
    if analysis.nearest_action:
        from .nearest_window import nearest_tool
        tools.append(nearest_tool(analysis.nearest_action))
    if analysis.commands is not None:
        tools.append(batch_tool(analysis.commands, analysis.context["scene"]))
    if analysis.semantic is not None:
        tools.append(filter_tool(analysis.semantic, analysis.context.get("playback_frame")))
        guide = GUIDE + f" 当前类别选区：{analysis.semantic.selection}。"
    if analysis.matrices:
        tools.append(diagnosis_tool(analysis, analysis.matrices, analysis.addresses))
        guide += DIAGNOSIS_GUIDE
    if analysis.boxes_for is not None:
        @function_tool
        async def measure_semantic_distance(category: str | None = None, frame_number: int | None = None) -> dict:
            """Measure highlighted semantic points and matched same-class GT box centers from the ego origin.
            Defaults to the frame visible when the question was sent. frame_number is the playback number.
            """
            return analysis.measure_distance(category, frame_number)
        tools.append(measure_semantic_distance)
        guide += ("当前帧是用户发送问题时播放器实际显示的帧。单说把画面里的行人分割出来默认作用于当前帧，"
                  "isolate_semantic_points 传 scope=current；指定整段、所有帧时传 window。"
                  "续改已有选区沿用其范围。测距离必须调用 measure_semantic_distance，默认当前帧。"
                  "若明确指刚才高亮的那一帧，用选区 frame_number 或 last_selection_frame。"
                  "当前帧 IoU 用 playback_frame，跨场景工具参数按播放编号、回答按场景内帧号。"
                  "报告点来源、实际场景与帧号，距离说明是标注框中心到自车原点的三维或水平距离。"
                  "用户问人或车的中心距离时，先列出每个匹配框的 center_3d_m 并明确三维距离；"
                  "若报告 center_horizontal_m 则标注水平距离，最近回波只能另列。"
                  "同类多个实例说明数量，按距离列出；无匹配框时只报告实际最近回波距离。")
    return Agent(name=APP_NAME, model=model, tools=tools,
                 instructions=(
            "逐帧最近目标或最近的车换车换色时调用 highlight_nearest_each_scan（如已提供），严格限于所选窗口。 "
                     f"{guide}当前窗口信息：{analysis.context}。类别词表：{', '.join(NAMES)}。"
                     "人行道是 sidewalk，地形是 terrain。根据真实类别到预测类别的方向调用工具。"
                     "涉及帧号、数量、比例或高亮必须调用本窗口工具，类别或方向不明确先澄清。"
                     "mIoU 或逐类 IoU 用 get_window_iou；窗口先累计混淆矩阵，再平均非空并集类别的 IoU。"
                     "指标问题只报告所问统计，说明范围与计入类别数。对于误分比例问题，"
                     "给出场景中的实际帧号、误分点数/真值类点数、百分比以及高亮结果。"
                     "忽略分母为零的帧；若全部无分母，说明无法排名。并列最高时列出并列帧，"
                     "只按 highlight 字段说实际高亮了哪帧。若全为零说明没有该类误分点。"
                 ))
