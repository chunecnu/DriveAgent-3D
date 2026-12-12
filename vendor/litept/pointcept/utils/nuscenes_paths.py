"""Resolve nuScenes layouts without importing GPU dependencies."""
from pathlib import Path


def resolve_nuscenes_raw_root(data_root):
    """Accept either ROOT/raw/samples or ROOT/samples; prefer the raw layout."""
    root = Path(data_root).expanduser().resolve()
    for candidate in (root / 'raw', root):
        if (candidate / 'samples' / 'LIDAR_TOP').is_dir():
            return candidate
    raise FileNotFoundError(
        f'Cannot find nuScenes LiDAR files under {root / "raw/samples/LIDAR_TOP"} '
        f'or {root / "samples/LIDAR_TOP"}'
    )
