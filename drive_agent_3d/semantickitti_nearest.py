"""Per-scan nearest annotated objects in the ordered SemanticKITTI playback window."""
from .nearest_window import (
    collect_window,
    receipt_text as receipt_text,
    simple_window_category as simple_window_category,
    window_receipt as window_receipt,
)
from .semantickitti import NAMES, NearestUnavailable, nearest_instance, read_panoptic_scan
from .semantickitti_errors import class_name


def measure_window(folder, scans, category):
    category = class_name(category)
    if category not in NAMES[:8]:
        raise ValueError("逐帧最近目标需要有实例编号的类别。")

    def observations():
        for scan in scans:
            points, truth, instances = read_panoptic_scan(folder, scan)
            try:
                hit = nearest_instance(points, truth, instances, category)
            except NearestUnavailable as exc:
                row = dict(instance_id=None, points=0, distance=None, reason=str(exc))
            else:
                row = dict(instance_id=hit["instance_id"], points=hit["points"],
                           distance=hit["min_horizontal_distance_m"], tied=hit["tied_instances"])
            yield scan, row

    return collect_window(folder.name, category, observations(), dataset="SemanticKITTI",
                          evidence="SemanticKITTI ground-truth instance IDs")
