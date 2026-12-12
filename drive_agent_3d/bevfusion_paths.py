"""Project-local MMDetection3D BEVFusion model files."""
from pathlib import Path

PROJECT = Path(__file__).resolve().parents[1]
RUNTIME = PROJECT / ".runtime/bevfusion"
CONFIGS = RUNTIME / "projects/BEVFusion/configs"
MODEL = "bevfusion_lidar-cam_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d"
CONFIG = CONFIGS / (MODEL + ".py")
LIDAR_CONFIG = CONFIGS / "bevfusion_lidar_voxel0075_second_secfpn_8xb4-cyclic-20e_nus-3d.py"
WEIGHT = PROJECT / "assets/bevfusion" / (MODEL + "-5239b1af.pth")
