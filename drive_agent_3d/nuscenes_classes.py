"""nuScenes training taxonomy from NuScenesDataset.get_learning_map(-1)."""

import numpy as np

NAMES = (
    "barrier", "bicycle", "bus", "car", "construction_vehicle", "motorcycle",
    "pedestrian", "traffic_cone", "trailer", "truck", "driveable_surface",
    "other_flat", "sidewalk", "terrain", "manmade", "vegetation",
)
COLORS = (
    "#708090", "#dc143c", "#ff4500", "#ff9e00", "#e99646", "#ff3d63",
    "#0000e6", "#2f4f4f", "#ff8c00", "#ff6347", "#00cfbf", "#af004b",
    "#4b004b", "#70b43c", "#deb887", "#00af00",
)
RAW_TO_TRAIN = np.array([
    -1, -1, 6, 6, 6, -1, 6, -1, -1, 0, -1, -1, 7, -1, 1, 2,
    2, 3, 4, -1, -1, 5, 8, 9, 10, 11, 12, 13, 14, -1, 15, -1,
], dtype=np.int8)
