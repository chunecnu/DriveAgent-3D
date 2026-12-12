"""Two-model statistics for a contiguous window of original validation keyframes."""

from dataclasses import dataclass, field
from fractions import Fraction

from agents import Agent, function_tool
import numpy as np

from . import APP_NAME
from .nuscenes_classes import NAMES
from .paired_predictions import PairedFrame
from .segmentation_errors import confusion_matrix, iou_metrics


def contiguous_runs(numbers):
    runs = []
    for number in numbers:
        if not runs or number != runs[-1][-1] + 1:
            runs.append([])
        runs[-1].append(number)
    return runs


def correction_masks(frame, truth_class, wrong_class):
    truth_id, wrong_id = NAMES.index(truth_class), NAMES.index(wrong_class)
    errors = (frame.truth == truth_id) & (frame.reference == wrong_id)
    return errors, errors & (frame.candidate == truth_id)


@dataclass
class PairedWindow:
    context: dict
    frames: dict[int, PairedFrame]
    events: list = field(default_factory=list)
    ranking: dict | None = None

    def window_iou(self):
        result = dict(self.context)
        for role in ("reference", "candidate"):
            pooled = np.zeros((len(NAMES), len(NAMES)), dtype=np.int64)
            for frame in self.frames.values():
                pooled += confusion_matrix(frame.truth, getattr(frame, role))
            result[role + "_metrics"] = iou_metrics(pooled)
        self.events.append({"tool": "window_iou", "arguments": {}, "result": result})
        return result

    def correction_rates(self, truth_class, wrong_class):
        args = {"truth_class": truth_class, "wrong_class": wrong_class}
        result = {**self.context, **args, "rows": [], "highest_frames": [], "jump_to": None}
        if truth_class not in NAMES or wrong_class not in NAMES or truth_class == wrong_class:
            result["error"] = "请指定两个不同的训练类别。"
        else:
            rates = {}
            for number, frame in self.frames.items():
                errors, corrected = correction_masks(frame, truth_class, wrong_class)
                total, fixed = int(errors.sum()), int(corrected.sum())
                if total:
                    rates[number] = Fraction(fixed, total)
                result["rows"].append({"frame": number, "reference_errors": total, "corrected": fixed,
                                       "percent": 100 * fixed / total if total else None})
            if rates:
                best = max(rates.values())
                winners = sorted(number for number, rate in rates.items() if rate == best)
                result.update(highest_frames=winners, jump_to=winners[0])
            self.ranking = result
        self.events.append({"tool": "correction_rates", "arguments": args, "result": result})
        return result


def build_window_agent(window, model):
    @function_tool
    def window_iou() -> dict:
        """Get each selected model's pooled mIoU (%) and class IoUs for the entire window."""
        return window.window_iou()

    @function_tool
    def correction_rates(truth_class: str, wrong_class: str) -> dict:
        """Rank scene frames by the fraction of A's truth_class -> wrong_class errors fixed by B.
        Jump to the earliest highest-rate frame and highlight exactly the corrected original points.
        """
        return window.correction_rates(truth_class, wrong_class)

    return Agent(name=APP_NAME, model=model, tools=[window_iou, correction_rates],
                 instructions=(
                     f"当前连续帧窗口 {window.context}。reference 是 A，candidate 是 B，按实际模型名回答。"
                     f"类别有 {', '.join(NAMES)}。人行道是 sidewalk，地形是 terrain。"
                     "所有统计与定位必须调用工具。整体 mIoU 从累计混淆矩阵计算，仅平均并集非零的类。"
                     "误分纠正率分母是 A 将真值类错分为指定类别的点数，分子是其中 B 改对的点数。"
                     "报告场景帧号、分子/分母、百分比和实际跳转。分母为零时无比例，"
                     "若全部无分母则无法排名；并列列出所有最高帧，若分子为零则无纠正点可高亮。"
                 ))
