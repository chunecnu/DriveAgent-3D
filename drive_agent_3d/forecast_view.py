"""Paired, synchronized 4D occupancy forecasts and aligned nuScenes annotations."""
from base64 import b64encode
import os
from pathlib import Path
import subprocess

import numpy as np
import streamlit as st

from .i18n import ui_choice, dataframe

from .workspace_layout import scene_toolbar, workspace_panels

from .box_cloud import DEFAULT, attach_returns, selected_mode

from .forecast_data import catalog, metrics, result_path, run, window
from .general_chat import render_general_chat
from .public_site import public_site
from .nuscenes_lidarseg import DEFAULT_ROOT
from .occupancy_view import LOWER, coarsen, exposed_faces
from .replay_view import cloud_packet, replay, rgb
from .scene_alignment import rigid_transform

LABELS = ("可移动类 GMO", "静态类 GSO")
COLORS = ("#ff964c", "#65b7c9")


@st.cache_data(show_spinner=False, max_entries=6)
def packets(path, selected, factor):
    result = []
    palette = rgb(COLORS)
    with np.load(path) as data:
        for pred, truth in zip(data["pred"], data["truth"]):
            pair = []
            for grid in (pred, truth):
                xyz = np.column_stack(np.nonzero(grid if selected == (1, 2) else grid == selected[0]))
                labels = grid[tuple(xyz.T)]
                cells, classes = coarsen(xyz, labels, factor)
                edge = 0.2 * factor
                packet = cloud_packet(LOWER + (cells + .5) * edge, palette[classes-1])
                packet.update(voxelEdge=edge, voxelRotation=np.eye(3).ravel().tolist(),
                              faces=b64encode(exposed_faces(cells, factor).tobytes()).decode())
                pair.append(packet)
            result.append(pair)
    return result


def render_forecast():
    st.header("4D 占用预测")
    root = Path(os.getenv("NUSCENES_ROOT") or DEFAULT_ROOT)
    context = {"任务": "4D 占用预测", "模型": "OccProphet"}
    assistant = None
    try:
        scenes = sorted(k for k,v in catalog(root).items() if len(v) >= 7)
        if not scenes:
            raise ValueError("验证集没有可用的七帧窗口。")
        scene_field, anchor_field = scene_toolbar([1, 1])
        scene = ui_choice(scene_field.selectbox, "验证场景", scenes, index=scenes.index("scene-0003") if "forecast_scene" not in st.session_state and "scene-0003" in scenes else 0,
                                    key="forecast_scene")
        anchors = range(3, len(catalog(root)[scene])-3)
        anchor = ui_choice(anchor_field.selectbox, "预测起点（最后观测帧）", anchors, key="forecast_anchor")
        frames = window(root, scene, anchor)
        context.update({"场景":scene, "最后观测帧":anchor, "预测帧":list(range(anchor+1,anchor+5))})
        st.caption(f"OccProphet · {scene} · 观测第 {anchor-2}–{anchor} 帧的六路相机，预测第 {anchor+1}–{anchor+4} 帧")
        path = result_path(root, frames)
        if not path.exists():
            if public_site():
                st.caption("此窗口尚无已生成的 4D 预测。 / No archived forecast for this window.")
            elif st.button("运行 4D 预测", type="primary"):
                with st.spinner("正在使用本机 GPU 预测未来四帧，并对齐标注…"):
                    run(root, frames, path)
        if path.exists():
            choice = st.sidebar.radio("显示类别", ("全部前景", *LABELS), key="forecast_class")
            selected = (1,2) if choice == "全部前景" else (LABELS.index(choice)+1,)
            factor = ui_choice(st.sidebar.selectbox, "显示体素边长", (4,2), format_func=lambda n:f"{.2*n:.1f} m", key="forecast_scale")
            stats = metrics(root, scene, anchor)
            def transform(frame, name):
                return rigid_transform(dict(rotation=frame[name+"_rotation"], translation=frame[name+"_translation"]))

            anchor_lidar = transform(frames[2], "ego2global") @ transform(frames[2], "lidar2ego")
            seconds = [r["seconds"] for r in stats["frames"]]
            tiles = []
            for future, pair, lead in zip(frames[3:], packets(path,selected,factor), seconds):
                pose = np.linalg.solve(anchor_lidar, transform(future, "ego2global"))
                tile = dict(clouds=pair, boxes=[], ego=pose[:3,3].tolist(), forward=pose[:3,0].tolist(),
                            up=pose[:3,2].tolist(), horizon=lead)
                if selected_mode() != DEFAULT:
                    attach_returns(tile, root, future["lidar_token"], pose @ transform(future, "lidar2ego"))
                tiles.append(tile)
            if selected_mode() != DEFAULT:
                st.caption("两侧叠加对应未来时刻的实测雷达回波，供回看对照。OccProphet 的预测输入仍为观测窗口内的六路相机。")
            plot, assistant = workspace_panels()
            with plot:
                replay(tiles, [s-seconds[0] for s in seconds], list(range(anchor+1,anchor+5)),
                       f"forecast_{scene}_{anchor}", mode="forecast", legend=list(zip(LABELS,COLORS)))
                st.caption("左侧为预测，右侧为未来标注。两侧共用时间轴、视角和缩放，坐标原点为最后观测帧的雷达。")
            st.subheader("未来四帧的占用 IoU")
            rows = []
            def row(label, scores):
                return {"时间范围":label, **{name: ("—" if scores[key] is None else f"{100*scores[key]:.2f}%")
                        for name,key in zip((*LABELS, "前景 mIoU"), ("GMO_IoU", "GSO_IoU", "foreground_mIoU"))}}
            for r in stats["frames"]:
                rows.append(row(f"第 {r['frame']} 帧 · +{r['seconds']:.3f} s", r))
            rows.append(row("四帧合并", stats["pooled"]))
            dataframe(rows, hide_index=True, width="stretch")
            st.caption("指标使用完整 0.2 m 网格。四帧合并先累计交并集，再对 GMO 和 GSO 的 IoU 取平均。GMO 包含停着的车辆。")
    except (KeyError, ValueError, OSError, RuntimeError, subprocess.TimeoutExpired) as error:
        st.error(str(error))
    with assistant if assistant is not None else st.container():
        render_general_chat(context)
