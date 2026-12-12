"""Compare selected detectors against the same annotated objects in each keyframe."""
from collections import defaultdict
from math import hypot


MODEL_COLORS = {"CenterPoint": "#e68429", "BEVFusion": "#6987f5"}
ERROR_TYPES = {
    "false_positive": "误检预测框", "missed": "漏检标注框",
    "unique_hit": "仅该模型检出的目标", "unique_miss": "仅该模型漏检的目标",
    "shared_miss": "各模型共同漏检的目标",
}
RULE = "同类预测按置信度降序，与最近的未匹配标注一对一匹配，水平中心距离小于阈值。指标按当前筛选的标注框计算。"


def match_boxes(truth, predictions, radius):
    available = defaultdict(dict)
    for box in truth:
        available[box["name"]][box["id"]] = box
    hits, extras = {}, []
    for box in sorted(predictions, key=lambda b: (-b["score"], b["id"])):
        x, y = box["center"][:2]
        candidates = available[box["name"]]
        distance, gt_id = min(
            ((hypot(x - gt["center"][0], y - gt["center"][1]), gt_id)
             for gt_id, gt in candidates.items()), default=(float("inf"), ""))
        if distance < radius:
            hits[gt_id] = (box, distance)
            del candidates[gt_id]
        else:
            extras.append(box)
    return hits, extras


class DetectionComparison:
    def __init__(self, addresses, annotations, predictions, radius):
        self.addresses = addresses
        self.models = tuple(predictions)
        self.radius = radius
        self.frames = []
        self.missing = []
        for i, truth in enumerate(annotations):
            absent = [m for m in self.models if predictions[m][i] is None]
            self.missing.append(absent)
            results = {m: match_boxes(truth, predictions[m][i], radius)
                       for m in self.models if m not in absent}
            self.frames.append((truth, results))

    def objects(self, i, model, kind, category=None):
        truth, results = self.frames[i]
        if self.missing[i]:
            return []
        hits, extras = results[model]
        if kind == "false_positive":
            objects = extras
        else:
            others = [results[m][0] for m in self.models if m != model]
            objects = []
            for gt in truth:
                key = gt["id"]
                if kind == "missed" and key not in hits:
                    objects.append(gt)
                elif kind == "unique_miss" and key not in hits and all(key in other for other in others):
                    objects.append(gt)
                elif kind == "shared_miss" and key not in hits and all(key not in other for other in others):
                    objects.append(gt)
                elif kind == "unique_hit" and key in hits and all(key not in other for other in others):
                    objects.append(hits[key][0])
        return [b for b in objects if not category or b["name"] == category]

    def report(self, indices, category=None):
        indices = list(indices)
        missing = [{"scene": self.addresses[i][0], "frame": self.addresses[i][1],
                    "models": self.missing[i]} for i in indices if self.missing[i]]
        rows = []
        # Only score frames with predictions from every selected detector.
        for model in self.models:
            tp = fp = fn = count = 0
            error_m = 0.
            for i in indices:
                if self.missing[i]:
                    continue
                truth, results = self.frames[i]
                hits, extras = results[model]
                distances = [d for box, d in hits.values() if not category or box["name"] == category]
                total = sum(1 for box in truth if not category or box["name"] == category)
                tp += len(distances)
                fp += sum(1 for box in extras if not category or box["name"] == category)
                fn += total - len(distances)
                error_m += sum(distances)
                count += 1
            if count:
                rows.append(dict(model=model, matched=tp, false_positive=fp, missed=fn,
                                 precision=tp / (tp + fp) if tp + fp else None,
                                 recall=tp / (tp + fn) if tp + fn else None,
                                 center_error_m=error_m / tp if tp else None))
        return dict(rule=RULE, match_radius_m=self.radius, category=category, requested_frames=len(indices),
                    scored_frames=len(indices)-len(missing), missing=missing, models=rows)
