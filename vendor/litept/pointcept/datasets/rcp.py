"""Raw sensor range and Train-only Scene identity; existing augmentation intact."""
import json
from pathlib import Path
import numpy as np
from .nuscenes import NuScenesDataset
from pointcept.utils.nuscenes_paths import resolve_nuscenes_raw_root
from .builder import DATASETS
from .transform import TRANSFORMS

@TRANSFORMS.register_module()
class SensorRangePreservation:
    def __call__(self,data):
        if 'sensor_range' in data:raise RuntimeError('Sensor range must be captured exactly once before augmentation')
        xyz=data['coord']
        if xyz.ndim!=2 or xyz.shape[1]!=3 or not np.isfinite(xyz).all():raise ValueError('Invalid original LiDAR XYZ')
        data['sensor_range']=np.linalg.norm(xyz,axis=1).astype(np.float32)
        keys=list(data.get('index_valid_keys',['coord','color','normal','superpoint','strength','segment','instance']))
        data['index_valid_keys']=list(dict.fromkeys(keys+['sensor_range','scene_index']))
        return data

@DATASETS.register_module()
class NuScenesRCPDataset(NuScenesDataset):
    def __init__(self,scene_map_file,**kwargs):
        super().__init__(**kwargs)
        self.raw_root = resolve_nuscenes_raw_root(self.data_root)
        mapping=json.loads(Path(scene_map_file).read_text())
        if mapping['num_train_scenes']!=700:raise ValueError('Expected 700 independent Train Scenes')
        self.scene_map=mapping['sample_to_scene_index']
        self.label_lut=np.full(256,-999,np.int64)
        for k,v in self.learning_map.items():self.label_lut[k]=v

    def get_data(self,idx):
        # Same XYZ, strength scale and class map as NuScenesDataset.get_data;
        # the exact LUT replaces only the Python-per-point np.vectorize lookup.
        entry=self.data_list[idx%len(self.data_list)];raw=self.raw_root
        points=np.fromfile(raw/entry['lidar_path'],np.float32).reshape(-1,5)
        if 'gt_segment_path' in entry:
            labels=np.fromfile(raw/entry['gt_segment_path'],np.uint8);segment=self.label_lut[labels]
            if len(segment)!=len(points) or np.any(segment==-999):raise ValueError('LiDAR/GT length or class-map mismatch')
        else:segment=np.full(len(points),self.ignore_index,np.int64)
        scene=self.scene_map.get(entry['token'],-1)
        if self.split=='train' and scene<0:raise ValueError('Train Scene mapping missing')
        return dict(coord=points[:,:3],strength=points[:,3,None]/255,segment=segment,
            name=self.get_data_name(idx),scene_index=np.full(len(points),scene,np.int64))
