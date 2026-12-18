"""Pack pose-aligned observations once for the client-side BEV player."""
from base64 import b64encode
from io import BytesIO
from pathlib import Path

import numpy as np
import streamlit as st
import streamlit.components.v1 as components

from .nuscenes_classes import COLORS, NAMES
from .tracking_view import UNIT
from .workspace_layout import divider
from .vehicle_view import camera_command

_player = components.declare_component("lidar_replay", path=str(Path(__file__).with_name("replay_frontend")))
SEMANTIC_PALETTE = ("#788695", *COLORS)


def rgb(hex_colors):
    return np.array([list(bytes.fromhex(c[1:])) for c in hex_colors], dtype=np.uint8)


def quantize_cloud(points):
    # A local origin keeps even long windows within the int16 centimetre range.
    origin = (points.min(axis=0) + points.max(axis=0)) / 2 if len(points) else np.zeros(3)
    offset = points - origin
    step = max(.01, float(np.abs(offset).max(initial=0)) / 32766)
    packed = np.rint(offset / step).astype("<i2")
    return packed, origin, step


def cloud_packet(points, colors, static_mask=None):
    """Send centimetre coordinates and RGB once, with persistent points first."""
    points = np.asarray(points)
    if static_mask is not None:
        order = np.concatenate((np.flatnonzero(static_mask), np.flatnonzero(~static_mask)))
        points, colors = points[order], colors[order]
    packed, origin, step = quantize_cloud(points)
    return dict(xyz=b64encode(packed.tobytes()).decode(), origin=origin.tolist(), step=step,
                rgb=b64encode(np.ascontiguousarray(colors, dtype=np.uint8).tobytes()).decode(),
                persistent=int(np.count_nonzero(static_mask)) if static_mask is not None else 0)


def scan_preview(xyz, colors):
    """A small oblique projection of this scan, separate from the full resolution buffers."""
    from PIL import Image

    pixels = np.empty((78, 144, 3), np.uint8)
    pixels[:] = (18, 25, 31)
    if len(xyz):
        stride = max(1, len(xyz) // 14000)
        sample = xyz[::stride]
        x, y, z = (sample - np.median(sample[::19], axis=0)).T
        u = np.rint(72 - 2.8 * y + .8 * x).astype(int)
        v = np.rint(41 - 1.45 * x - .42 * y - 2.4 * z).astype(int)
        inside = (u >= 0) & (u < 144) & (v >= 0) & (v < 78)
        pixels[v[inside], u[inside]] = colors[::stride][inside]
    out = BytesIO()
    Image.fromarray(pixels).save(out, format="JPEG", quality=70)
    return out.getvalue()


def streamed_scan(xyz, colors, groups, raw_count, coordinates, *, private_packets=None):
    """Publish one colored scan for the frame-local WebGL buffer window."""
    from streamlit import runtime

    packed, origin, step = quantize_cloud(xyz)
    binary = packed.tobytes() + colors.tobytes()
    if private_packets is None:
        url = runtime.get_instance().media_file_mgr.add(binary, "application/octet-stream", coordinates)
    else:
        from .waymo_device import store_packet
        url = store_packet(binary, private_packets)
    thumb = scan_preview(xyz, colors)
    # Paired Waymo previews have exactly the same lifetime and access check as their scans.
    preview = (store_packet(thumb, private_packets) if private_packets is not None else
               "data:image/jpeg;base64," + b64encode(thumb).decode("ascii"))
    return dict(url=url, preview=preview, count=len(xyz), rawCount=raw_count, origin=origin.tolist(),
                step=step, groups=groups)


def box_packet(box, *, source):
    corners = (UNIT * box["size"]) @ np.asarray(box["rotation"]).T + box["center"]
    result = dict(id=box["id"], corners=corners.round(3).tolist(), name=box["name"], source=source, tracked=True)
    result["trail"] = np.asarray(box["history"]).round(3).tolist()
    return result


def semantic_rgb(values, mode):
    if mode != "原始反射强度":
        return rgb(SEMANTIC_PALETTE)[np.asarray(values, dtype=int) + 1]
    stops = rgb(("#440154", "#3b528b", "#21918c", "#5ec962", "#fde725"))
    return np.stack([np.interp(values, np.linspace(0, 255, len(stops)), channel)
                     for channel in stops.T], axis=1).astype(np.uint8)


def replay(frames, times, numbers, key, *, index=0, focus="", mode=None, seek_token=None, on_change=None, legend=None, shared_height=False, query_scope=None, highlight_command=None, initial_index=None, focus_ids=(), play_request=None):
    if legend is None:
        legend = list(zip(("忽略", *NAMES), SEMANTIC_PALETTE)) if mode and mode != "原始反射强度" else []
        if mode == "OCC":
            legend = list(zip(NAMES, COLORS))
    acknowledgement = st.session_state.get(key) if on_change else None
    with st.container(key="drive_scene_resize", gap=None):
        with st.container(key="drive_replay_surface", height=400, border=False):
            _player(dataset=st.session_state.get("dataset_choice"), playRequest=play_request, focusIds=list(focus_ids), cameraCommand=camera_command(), queryScope=query_scope, highlightCommand=highlight_command,
                    questionAck=st.session_state.get("replay_reply_ack") if query_scope else None,
                    initialIndex=initial_index, fusion=mode == "fusion", paired=mode == "forecast", cursorAck=acknowledgement, frames=frames, times=list(times), numbers=numbers, index=index, focus=focus,
                    legend=legend, seekToken=seek_token, sync=on_change is not None, intensity=mode == "原始反射强度", key=key, on_change=on_change,
                    default=None)
        if not shared_height:
            divider("scene")


def scan_layer(points, colors, static_mask=None):
    """Keep a scan in arrays until its disjoint display layers can share one media file."""
    return {"points": points, "colors": colors}


def merge_scan_layers(layers):
    """Join display layers with a common original-point ordering for XYZ and RGB."""
    points, colors, groups = [], [], []
    first = 0
    for item in layers:
        xyz = item["points"]
        if len(xyz) == 0:
            continue
        tint = np.broadcast_to(item["colors"], xyz.shape)
        points.append(xyz)
        colors.append(tint)
        group = {k: item[k] for k in ("layer", "opacity", "diameter") if k in item}
        groups.append(dict(first=first, count=len(xyz), **({"diameter": 1.65} | group)))
        first += len(xyz)
    xyz = np.concatenate(points) if points else np.empty((0, 3), dtype=np.float32)
    tint = np.concatenate(colors).astype(np.uint8, copy=False) if colors else np.empty((0, 3), dtype=np.uint8)
    return xyz, tint, groups


def publish_layers(layers, raw_count, key):
    xyz, tint, groups = merge_scan_layers(layers)
    return streamed_scan(xyz, tint, groups, raw_count, key)


def replay_point_limit(panel, key):
    from .i18n import language, ui_choice
    help_text = ("Full uses every point in the active scan. Preview displays up to 30,000 points per scan."
                 if language() == "en" else "完整点云保留当前扫描的全部点。轻量预览每帧最多显示 30,000 点。")
    density = ui_choice(panel.selectbox, "回放点云密度", ["完整点云", "轻量预览"], key=key, help=help_text)
    return 30000 if density == "轻量预览" else None
