"""Prepare the upstream inference modules, independent of the Lightning training stack."""
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
SOURCE = APP / "vendor/trackany3d"
TARGET = APP / ".runtime/trackany3d"
MODULES = (
    "models/base_model.py", "models/TrackAny/model.py", "models/TrackAny/RECON.py",
    "models/TrackAny/MOE.py", "models/TrackAny/rpn.py", "models/TrackAny/utils/pytorch_utils.py",
    "utils/checkpoint.py", "datasets/utils/bounding_box.py", "datasets/utils/point_cloud.py",
    "datasets/utils/pcd_utils.py", "tasks/trackany_task.py",
)
CHANGES = {
    "models/TrackAny/model.py": [("'pretrained/base.pth'", "cfg.base_checkpoint")],
    "models/TrackAny/RECON.py": [
        ("from utils import misc", "import trackany_ops as misc"),
        ("from utils.logger import *", "from logging import getLogger\ndef print_log(message, logger):\n    getLogger(logger).info(message)"),
        ("map_location=torch.device('cuda:1')", "map_location='cpu', weights_only=True"),
        ('print(f"Loaded {name} and frozen")', 'pass'),
    ],
    "models/TrackAny/rpn.py": [("from pytorch3d.ops import", "from trackany_ops import")],
    "tasks/trackany_task.py": [("from .base_task import BaseTask", "from torch.nn import Module as BaseTask")],
}


def prepare():
    for mod in MODULES:
        path = TARGET / mod
        path.parent.mkdir(parents=True, exist_ok=True)
        directory = path.parent
        while directory != TARGET:
            init = directory / "__init__.py"
            if not init.exists():
                init.touch()
            directory = directory.parent
        source = (SOURCE / mod).read_text()
        for original, replacement in CHANGES.get(mod, []):
            if source.count(original) != 1:
                raise RuntimeError(f"Upstream source changed: {mod}: {original}")
            source = source.replace(original, replacement)
        if not path.exists() or path.read_text() != source:
            path.write_text(source)


if __name__ == "__main__":
    prepare()
