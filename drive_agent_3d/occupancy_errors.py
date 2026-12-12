"""Rank directed occupancy errors and recover their exact native voxel coordinates."""
import os
from pathlib import Path
import sqlite3
from typing import Literal

from agents import function_tool
import numpy as np
import streamlit as st

from .nuscenes_classes import NAMES
from .nuscenes_lidarseg import DEFAULT_ROOT
from .occupancy_data import annotation_rows, prediction_grid
from .occupancy_inference import MODELS
from .occupancy_metrics import annotated_cells, evaluation_files, frame_histogram

CLASSES = ("free", *NAMES)
Model = Literal["LiDAR baseline", "LiDAR CONet"]


def class_id(name):
    name = {"人行道": "sidewalk", "地形": "terrain", "空闲": "free"}.get(name, name)
    if name not in CLASSES:
        raise ValueError("OCC 类别可选 " + ", ".join(CLASSES))
    return CLASSES.index(name)


def error_coordinates(xyz, labels, prediction, source, dest):
    linear, truth = annotated_cells(xyz, labels, prediction.shape)
    flat = prediction.ravel()
    if source == 0:
        # Unlisted ground-truth cells alone are free. Listed noise is ignored.
        hits = np.setdiff1d(np.flatnonzero(flat == dest), linear, assume_unique=True)
    else:
        hits = linear[(truth == source) & (flat[linear] == dest)]
    return np.column_stack(np.unravel_index(hits, prediction.shape))


def read_error_cells(gt, prediction, source, dest):
    return error_coordinates(*annotation_rows(gt), prediction_grid(prediction), class_id(source), class_id(dest))


def rank_confusions(root, scene, first, last, models, source, dest, sort_by, rank, limit, include_free, ascending):
    if rank < 1 or not 1 <= limit <= 100:
        raise ValueError("名次从 1 开始，返回条数为 1–100。")
    if source is not None and dest is not None and class_id(source) == class_id(dest):
        raise ValueError("真值与预测相同属于正确分类。请选择不同的类别。")
    choices = range(0 if include_free else 1, len(CLASSES))
    sources = choices if source is None else [class_id(source)]
    destinations = choices if dest is None else [class_id(dest)]
    models = list(dict.fromkeys(models or MODELS))
    if any(m not in MODELS for m in models):
        raise ValueError("未知 OCC 模型。")
    manifests, missing = {}, {}
    for model in models:
        files, scope = evaluation_files(root, scene, model, first, last)
        if "error" in scope:
            missing[model] = scope
        manifests[model] = files
    if missing:
        return {"error": "请求的范围缺少标注或预测，未进行排名。缺少的预测可在 OCC 页面生成。", "missing": missing}

    rows, absent = [], []
    first = scope["first_frame"]
    for model, files in manifests.items():
        for number, (gt, pred) in enumerate(files, first):
            stamps = [gt.stat().st_mtime_ns, pred.stat().st_mtime_ns]
            hist = frame_histogram(gt, pred, *stamps)
            for src in sources:
                total = int(hist[src].sum())
                if not total:
                    if source is not None:
                        absent.append(dict(model=model, frame=number))
                    continue
                for dst in destinations:
                    if src == dst:
                        continue
                    count = int(hist[src, dst])
                    if not count and (source is None or dest is None):
                        continue
                    rows.append(dict(scene=scene, model=model, frame=number, source=CLASSES[src], dest=CLASSES[dst],
                                     count=count, total=total, percent=100*count/total, file_stamps=stamps))

    metric = "count" if sort_by == "count" else "percent"
    # Stable tie order follows model selection, frame number and taxonomy order.
    rows.sort(key=lambda row: row[metric], reverse=not ascending)
    result = dict(scene=scene, first_frame=first, last_frame=scope["last_frame"], models=models,
                  source=source, dest=dest, sort_by=sort_by, ascending=ascending, defined_rows=len(rows),
                  undefined_source_frames=absent, rank=rank, ranking=rows[:limit],
                  denominator="该帧全部真值源类体素（包含模型预测为空闲的体素）")
    if rank <= len(rows):
        selected = rows[rank-1]
        result.update(selected=selected, tied_rows=sum(r[metric] == selected[metric] for r in rows))
    return result


@function_tool
async def query_occupancy_confusions(scene: str, first_frame: int | None = None, last_frame: int | None = None,
                                     models: list[Model] | None = None, source: str | None = None,
                                     dest: str | None = None, sort_by: Literal["rate", "count"] = "rate",
                                     rank: int = 1, limit: int = 10, include_free: bool = False,
                                     ascending: bool = False, highlight: bool = True) -> dict:
    """Compare directed errors on native 0.2 m OpenOccupancy voxels for every (model,frame,pair).
    Frames are 1-based inclusive; first alone is one frame, neither is whole scene. Omit models for both.
    source is the true class, dest is predicted. Use English nuScenes class names. Omit a class to discover
    observed confusion pairs; include_free includes unoccupied in discovery, explicit free always works.
    Rate divides pair count by all true source voxels in this frame. Missing source has undefined rate.
    Pick rank 1 for the highest (ascending for lowest), rank 2 for the next. Highlight opens the selected
    model and frame with the exact pair of voxels; disable for a numbers-only request.
    """
    try:
        result = rank_confusions(Path(os.getenv("NUSCENES_ROOT") or DEFAULT_ROOT), scene, first_frame,
                                 last_frame, models, source, dest, sort_by, rank, limit, include_free, ascending)
    except (ValueError, KeyError, OSError, sqlite3.Error) as error:
        return {"error": str(error)}
    if "error" in result:
        return result
    st.session_state["occ_error_query"] = {k: result[k] for k in
        ("scene", "first_frame", "last_frame", "models", "source", "dest", "sort_by", "ascending", "rank")}
    st.session_state["occ_error_query"]["include_free"] = include_free
    selected = result.get("selected")
    result["highlight_scheduled"] = bool(highlight and selected and selected["count"])
    if result["highlight_scheduled"]:
        st.session_state["requested_workspace"] = dict(workspace="occupancy", scene=scene, frame=selected["frame"],
                                                      voxel_error=selected.copy())
    for row in result["ranking"]:
        row.pop("file_stamps", None)
    if selected:
        selected.pop("file_stamps", None)
    return result
