"""OpenOccupancy v0.1 native z,y,x sparse labels and x,y,z prediction grids."""
import numpy as np

SHAPE = (512, 512, 40)


def annotation_rows(path):
    rows = np.load(path, allow_pickle=False, mmap_mode="r")
    if rows.ndim != 2 or rows.shape[1] < 4 or not np.issubdtype(rows.dtype, np.integer):
        raise ValueError(f"标注格式异常：{path.name}")
    labels = rows[:, -1]
    xyz = rows[:, 2::-1]
    if np.any((labels < 0) | (labels > 16)) or np.any(xyz < 0) or np.any(xyz >= SHAPE):
        raise ValueError(f"标注类别或坐标异常：{path.name}")
    return xyz, labels


def prediction_grid(path):
    with np.load(path, allow_pickle=False) as data:
        grid = data["grid"]
    if grid.shape != SHAPE or grid.dtype != np.uint8 or grid.max() > 16:
        raise ValueError(f"预测网格异常：{path.name}")
    return grid


def occupied_cells(path, annotation):
    if annotation:
        xyz, labels = annotation_rows(path)
        keep = labels != 0
        return xyz[keep], labels[keep].astype(np.uint8)
    grid = prediction_grid(path)
    xyz = np.column_stack(np.nonzero(grid))
    return xyz, grid[tuple(xyz.T)]
