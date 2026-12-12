"""合成一帧自车坐标系点云，x 向前，y 向左，z 向上，单位为米。"""

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class SceneObject:
    object_id: str
    category: str
    center: tuple[float, float, float]
    size: tuple[float, float, float]


OBJECTS = (
    SceneObject("pedestrian_01", "pedestrian", (8, 3, 0.85), (0.65, 0.55, 1.7)),
    SceneObject("pedestrian_02", "pedestrian", (21, -5, 0.9), (0.6, 0.6, 1.8)),
    SceneObject("car_01", "car", (12, -2, 0.8), (4.5, 1.9, 1.6)),
    SceneObject("car_02", "car", (26, 2, 0.75), (4.2, 1.8, 1.5)),
)

LAYERS = {"detection": "目标检测", "segmentation": "语义分割", "occupancy": "语义占据"}


def sample_cloud():
    """返回点坐标与逐点类别，固定种子方便复核。"""
    rng = np.random.default_rng(42)
    road = rng.uniform((-6, -10, -0.04), (32, 10, 0.04), size=(1800, 3))
    clouds = [road]
    labels = ["road"] * len(road)
    for obj in OBJECTS:
        offsets = rng.uniform(-0.5, 0.5, size=(260, 3))
        faces = rng.integers(0, 3, size=len(offsets))
        offsets[np.arange(len(offsets)), faces] = rng.choice([-0.5, 0.5], len(offsets))
        clouds.append(offsets * obj.size + obj.center)
        labels.extend([obj.category] * len(offsets))
    return np.vstack(clouds), np.array(labels)
