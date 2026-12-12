"""Single-keyframe nuScenes with acquisition range preserved through sampling."""

import numpy as np

from .builder import DATASETS
from .nuscenes import NuScenesDataset


@DATASETS.register_module()
class NuScenesRangeDataset(NuScenesDataset):
    def get_data(self, idx):
        # Parent reads raw LIDAR_TOP sensor-frame XYZ, without sweep transforms.
        data = super().get_data(idx)
        data['obs_range'] = np.linalg.norm(data['coord'], axis=1).astype(np.float32)
        if not np.isfinite(data['obs_range']).all():
            raise ValueError(f"Nonfinite physical range in {data['name']}")
        keys = list(data.get('index_valid_keys', [
            'coord', 'color', 'normal', 'superpoint', 'strength', 'segment', 'instance'
        ]))
        if 'obs_range' not in keys:
            keys.append('obs_range')
        data['index_valid_keys'] = keys
        return data
