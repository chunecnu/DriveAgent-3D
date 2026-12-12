"""Training-only two-frame mixing, before geometric augmentation/voxelization."""
import numpy as np
import random
from .builder import DATASETS
from .rcp import NuScenesRCPDataset, SensorRangePreservation
from .lidar_mix import LaserPolarMix, POINT_KEYS


@DATASETS.register_module()
class NuScenesMixDataset(NuScenesRCPDataset):
    def __init__(self, mixing=None, **kwargs):
        if kwargs.get("split") != "train" or kwargs.get("test_mode", False):
            raise ValueError("NuScenesMixDataset is Train-only; use unmixed validation data")
        if kwargs.get("cache", False):
            raise ValueError("Mixing requires fresh raw frame dictionaries")
        transforms = kwargs.get("transform") or []
        if any(t.get("type") == "SensorRangePreservation" for t in transforms):
            raise ValueError("NuScenesMixDataset captures sensor range before mixing itself")
        super().__init__(**kwargs)
        if len(self.data_list) < 2:
            raise ValueError("Mixing requires at least two training frames")
        if any("gt_segment_path" not in x or x["token"] not in self.scene_map for x in self.data_list):
            raise ValueError("Every mixing partner must have Train GT and Train scene identity")
        if any(not 0 <= self.scene_map[x['token']] < 700 for x in self.data_list):
            raise ValueError('Every source must map to one of the 700 original Train scenes')
        self.mixer = LaserPolarMix(**(mixing or {}))
        # OpenPCSeg: shuffle partner list once, preserving that pairing.
        self.partner_indices = list(range(len(self.data_list)))
        random.shuffle(self.partner_indices)
        # Same two-angle distribution; fixed for this dataset and its workers.
        self.polar_omega = (np.random.random() * 2 * np.pi / 3,
                            (np.random.random() + 1) * 2 * np.pi / 3)

    def get_source_data(self, idx):
        idx = int(idx) % len(self.data_list)
        sample = SensorRangePreservation()(super().get_data(idx))
        n = len(sample["coord"])
        sample.update(source_frame_index=np.full(n, idx, np.int64),
                      source_point_index=np.arange(n, dtype=np.int64),
                      copy_index=np.zeros(n, np.int64), index_valid_keys=list(POINT_KEYS))
        return sample

    def get_mixed_data(self, idx, partner_idx=None, method=None):
        idx = int(idx) % len(self.data_list)
        if partner_idx is None:
            partner_idx = self.partner_indices[idx]
        if not 0 <= partner_idx < len(self.data_list):
            raise ValueError("Partner must belong to the training split")
        mixed = self.mixer(self.get_source_data(idx), self.get_source_data(partner_idx), method=method, omega=self.polar_omega)
        mixed["mix_partner_index"] = partner_idx
        return mixed

    def prepare_train_data(self, idx):
        return self.transform(self.get_mixed_data(idx))
