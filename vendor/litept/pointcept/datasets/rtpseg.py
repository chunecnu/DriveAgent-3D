"""RTPSeg point cloud semantic segmentation dataset."""

import glob
import os

import numpy as np
import torch

from .builder import DATASETS
from .defaults import DefaultDataset


@DATASETS.register_module()
class RTPSEGDataset(DefaultDataset):
    """Load RTPSeg scenes stored as Pointcept-style ``.pth`` files."""

    # Raw label 0 is unlabeled/background; raw labels 1-18 are the 18 classes
    # listed in the RTPSeg configuration and are converted to 0-17.
    LABEL_MAP = np.full(19, -1, dtype=np.int32)
    LABEL_MAP[1:] = np.arange(18)

    def get_data_list(self):
        split_dir = os.path.join(self.data_root, self.split)
        return sorted(glob.glob(os.path.join(split_dir, "**", "*.pth"), recursive=True))

    def get_data(self, idx):
        data_path = self.data_list[idx % len(self.data_list)]
        data = torch.load(data_path, map_location="cpu")
        data_dict = {
            key: value.numpy() if torch.is_tensor(value) else value
            for key, value in data.items()
        }
        data_dict["name"] = self.get_data_name(idx)
        data_dict["split"] = self.get_split_name(idx)
        data_dict["coord"] = data_dict["coord"].astype("float32")
        data_dict["strength"] = data_dict["strength"].astype("float32")
        segment = data_dict["segment"].reshape(-1).astype("int32")
        data_dict["segment"] = self.LABEL_MAP[segment]
        return data_dict

    def get_data_name(self, idx):
        data_path = self.data_list[idx % len(self.data_list)]
        scene = os.path.basename(os.path.dirname(data_path))
        frame = os.path.splitext(os.path.basename(data_path))[0]
        return f"{scene}_{frame}"
