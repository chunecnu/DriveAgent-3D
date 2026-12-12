"""Copy the official LiDAR layers into an inference-only namespace for MMCV 2."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "vendor/openoccupancy/projects/occ_plugin"
TARGET = ROOT / ".runtime/openoccupancy/occ_layers"


def prepare():
    TARGET.mkdir(parents=True, exist_ok=True)
    (TARGET / "__init__.py").touch()
    files = ["occupancy/voxel_encoder/sparse_lidar_enc.py", "occupancy/backbones/resnet3d.py",
             "occupancy/necks/fpn3d.py", "occupancy/dense_heads/occ_head.py",
             "occupancy/dense_heads/lovasz_softmax.py", "utils/nusc_param.py",
             "utils/semkitti.py", "utils/coordinate_transform.py"]
    for name in files:
        source = SOURCE / name
        lines = []
        for line in source.read_text().splitlines():
            if line.startswith(("from mmdet3d.models.builder import", "from mmdet.models import",
                                "@MIDDLE_ENCODERS.", "@BACKBONES.", "@NECKS.", "@HEADS.")):
                continue  # Inference constructs these four layers explicitly.
            if line.strip() == "@auto_fp16()":
                continue  # The official configs run this neck in FP32.
            line = line.replace("from mmcv.runner import BaseModule, auto_fp16", "from mmengine.model import BaseModule")
            line = line.replace("from mmcv.runner import BaseModule", "from mmengine.model import BaseModule")
            line = line.replace("from mmdet.core import reduce_mean", "from mmdet.utils import reduce_mean")
            line = line.replace("from projects.occ_plugin.utils import", "from .coordinate_transform import")
            line = line.replace("from projects.occ_plugin.utils.", "from .")
            lines.append(line)
        (TARGET / source.name).write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    prepare()
