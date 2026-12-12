"""Toronto-3D tiles with lossless point correspondence to the source PLY."""

import json
from pathlib import Path

import numpy as np

from .builder import DATASETS
from .defaults import DefaultDataset


@DATASETS.register_module()
class Toronto3DDataset(DefaultDataset):
    """Read outputs of preprocessing/toronto_3d/preprocess_toronto_3d.py.

    Labels are ALREADY mapped to -1 and 0..7 by preprocessing. Validation and
    test default to the same held-out scene L002; this is not an independent
    validation/test split. Explicit scene lists support a separate dev split.
    """

    SPLITS = dict(train=("L001", "L003", "L004"), val=("L002",), test=("L002",))

    def __init__(self, scenes=None, **kwargs):
        self.scenes = tuple(scenes) if scenes is not None else None
        if isinstance(scenes, str):
            raise TypeError("scenes must be a list/tuple, e.g. ['L002']")
        super().__init__(**kwargs)

    def get_data_list(self):
        if self.split not in self.SPLITS:
            raise ValueError(f"Unknown Toronto-3D split: {self.split}")
        scenes = self.scenes if self.scenes is not None else self.SPLITS[self.split]
        data_list = []
        self.scene_manifests = {}
        for scene in scenes:
            if scene not in ("L001", "L002", "L003", "L004"):
                raise ValueError(f"Unknown Toronto-3D scene: {scene}")
            scene_dir = Path(self.data_root) / scene
            manifest_path = scene_dir / "manifest.json"
            if not manifest_path.is_file():
                raise FileNotFoundError(
                    f"Missing {manifest_path}. Run the Toronto-3D preprocessing script; "
                    "data_root must point to processed tiles, not raw PLY files."
                )
            manifest = json.loads(manifest_path.read_text())
            if manifest.get("format_version") != 1:
                raise ValueError(f"Unsupported Toronto-3D format: {manifest_path}")
            self.scene_manifests[scene] = manifest
            for tile in manifest["tiles"]:
                # All-unlabeled tiles contribute no metric and yield NaN CE loss.
                # Full test inference retains them to reconstruct ALL original points.
                if not self.test_mode and tile["labeled_points"] == 0:
                    continue
                data_list.append(str(scene_dir / tile["name"]))
        if not data_list:
            raise ValueError(f"No usable Toronto-3D tiles for split={self.split}, scenes={scenes}")
        return data_list

    def get_data(self, idx):
        path = Path(self.data_list[idx % len(self.data_list)])
        data = {key: np.load(path / f"{key}.npy")
                for key in ("coord", "color", "strength", "segment")}
        segment = data["segment"].reshape(-1).astype(np.int32)
        if np.any((segment < -1) | (segment > 7)):
            raise ValueError(f"Expected pre-mapped labels -1..7 in {path}")
        segment[segment == -1] = self.ignore_index
        data["segment"] = segment
        data["coord"] = data["coord"].astype(np.float32)
        data["color"] = data["color"].astype(np.float32)
        # A fixed monotonic transform; no statistics fitted to held-out scenes.
        data["strength"] = np.log1p(data["strength"].astype(np.float32)).reshape(-1, 1)
        if self.split == "train" and not self.test_mode:
            # Avoid all-ignored random crops; evaluation still includes every point.
            keep = segment != self.ignore_index
            data = {key: value[keep] for key, value in data.items()}
        data["name"] = self.get_data_name(idx)
        data["split"] = self.split
        return data

    def get_data_name(self, idx):
        path = Path(self.data_list[idx % len(self.data_list)])
        return f"{path.parent.name}_{path.name}"
