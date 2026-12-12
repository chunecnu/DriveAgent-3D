"""Adapt the vendored OccProphet inference layers to the platform's MMCV 2 runtime."""
from pathlib import Path
import re

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "vendor/occprophet/projects/occ_plugin"
TARGET = ROOT / ".runtime/occprophet/forecast_layers"
FILES = [
    "occupancy/backbones/resnet.py", "occupancy/necks/attention.py", "occupancy/necks/unet_trans.py",
    "occupancy/image2bev/ViewTransformerLSSBEVDepth.py", "occupancy/image2bev/ViewTransformerLSSVoxel.py",
    "occupancy/dense_heads/occ_head.py", "occupancy/dense_heads/lovasz_softmax.py",
    "utils/nusc_param.py", "utils/semkitti.py", "utils/gaussian.py",
    "datasets/pipelines/loading_bevdet.py", "datasets/pipelines/loading_occupancy.py",
    "occupancy/detectors/occprophet.py",
]


def prepare():
    TARGET.mkdir(parents=True, exist_ok=True)
    (TARGET / "__init__.py").touch()
    for name in FILES:
        code = (SOURCE / name).read_text()
        code = re.sub(r"^@(BACKBONES|NECKS|HEADS|DETECTORS|PIPELINES|MIDDLE_ENCODERS)\.register_module\(\)\n", "", code, flags=re.M)
        code = re.sub(r"^\s*@(?:force_fp32|auto_fp16)\([^\n]*\)\n", "\n", code, flags=re.M)
        code = re.sub(r"^from (?:mmdet\.datasets\.builder|mmdet\.models\.builder|mmdet3d\.models\.builder|mmdet3d\.core\.bbox|mmdet3d.utils|mmcv.runner) import (?!BaseModule).*\n", "", code, flags=re.M)
        code = code.replace("from mmcv.runner import BaseModule", "from mmengine.model import BaseModule")
        code = code.replace("from mmdet.models.utils import ResLayer", "from mmdet.models.layers import ResLayer")
        code = code.replace("from mmdet.models import HEADS", "").replace("from mmdet.models import DETECTORS", "")
        code = code.replace("from mmdet.core import reduce_mean", "from mmdet.utils import reduce_mean")
        code = code.replace("from projects.occ_plugin.utils.", "from .")
        code = code.replace("from projects.occ_plugin.ops.occ_pooling import occ_pool", "from forecast_ops import occ_pool")
        code = code.replace("from mmdet3d.models import builder", "").replace("from .bevdepth import BEVDepth", "from torch.nn import Module as BEVDepth")
        if name.endswith("unet_trans.py"):
            code += '\n\ndef build_middle_encoder(cfg):\n    params = dict(cfg)\n    return globals()[params.pop("type")](**params)\n'
        (TARGET / Path(name).name).write_text(code)


if __name__ == "__main__":
    prepare()
