"""Frame-local result cards for ranked SemanticKITTI instances."""
from base64 import b64encode
from io import BytesIO
import re
from uuid import uuid4

import numpy as np
from PIL import Image
import streamlit as st

from .semantickitti import NAMES, read_panoptic_scan

SELECTED = "#ff863b"
NEIGHBOR = "#63e1e5"


def vehicle_count(prompt):
    """Only consume unambiguous current-scan requests. Pass filters and follow-ups to the agent."""
    zh = re.fullmatch(
        r"(?:请|帮我|给我|请帮我)?(?:标出|显示|高亮|标记|找出)(?:这一?帧|当前帧|本帧)?"
        r"(?:(?:距离|离)(?:我|自车))?最近的?([一两二三四五六七八九1-9])辆(?:汽车|车|轿车)[。！!]?",
        re.sub(r"\s+", "", prompt))
    if zh:
        digit = zh[1].replace("两", "二")
        return int(digit) if digit.isdigit() else "一二三四五六七八九".index(digit) + 1
    en = re.fullmatch(r"(?:highlight|mark|show) (?:the )?([1-9]|three) (?:closest|nearest) cars"
                      r"(?: in (?:this|the current) (?:scan|frame))?[.!]?", prompt.strip(), re.I)
    if en:
        return 3 if en[1].lower() == "three" else int(en[1])
    return None


def ranked_cars(points, truth, instances, count):
    if truth is None or instances is None:
        return []
    indices = np.flatnonzero(truth == NAMES.index("car"))
    ids = instances[indices]
    distance = np.hypot(*points[indices, :2].astype(np.float64).T)
    if not np.isfinite(distance).all():
        raise ValueError("Non-finite car coordinates")
    # Unknown IDs cannot be combined into a fictitious car or treated as a reliable rank.
    limit = distance[ids == 0].min(initial=np.inf)
    ranking = []
    for identity in np.unique(ids[ids != 0]):
        mask = ids == identity
        nearest = float(distance[mask].min())
        if nearest < limit:
            ranking.append(dict(instance_id=int(identity), points=int(mask.sum()),
                                min_horizontal_distance_m=nearest))
    return sorted(ranking, key=lambda r:(r["min_horizontal_distance_m"], r["instance_id"]))[:count]


def rank_reply(folder, numbers, source, frame_number, count, lang):
    en = lang == "en"
    if source != "原始标注":
        return "Select ground truth to use instance IDs." if en else "按车辆实例排序需要切换到「原始标注」。"
    scan = numbers[0] if len(numbers) == 1 else frame_number
    if scan not in numbers:
        return "Pause on a scan and retry." if en else "请在要查看的扫描帧上暂停后重试。"
    try:
        targets = ranked_cars(*read_panoptic_scan(folder, scan), count)
    except (OSError, ValueError):
        return "Could not read this scan." if en else "无法读取这帧的点云或实例标注。"
    if not targets:
        return ("No reliably ranked car instances in this scan." if en else
                "这一帧没有可确定距离排名的汽车实例。")
    selection = dict(**targets[0], sequence=folder.name, category="car", source=source,
                     scan_id=scan, window_position=numbers.index(scan)+1,
                     window=(folder.name, source, numbers[0], numbers[-1], len(numbers)),
                     seek_token=uuid4().hex, ranked=targets)
    from .semantickitti_view import queue_highlight
    queue_highlight("sk_pending_instance", selection)
    return (f"Highlighted **{len(targets)} cars** in scan {scan:06d}, ordered by horizontal distance "
            "to the nearest labeled point on each car." if en else
            f"扫描 {scan:06d} 已高亮 **{len(targets)} 辆车**，按各车最近标注点到雷达的水平距离排序。")


def _thumbnail(xyz, tint):
    """Project only this object's returns, with a shared scale on both axes."""
    cloud = xyz[::max(1, len(xyz)//2200)]
    # Orient the widest footprint axis horizontally, using an oblique view for depth.
    xy = cloud[:, :2] - cloud[:, :2].mean(axis=0)
    _, axes = np.linalg.eigh(xy.T @ xy)
    along, across = xy @ axes[:, 1], xy @ axes[:, 0]
    xy = np.column_stack((.95 * along - .3 * across, .14 * along + .38 * across - cloud[:, 2]))
    xy -= (xy.max(axis=0) + xy.min(axis=0)) / 2
    scale = min(89/max(1e-4, np.ptp(xy[:, 0])), 60/max(1e-4, np.ptp(xy[:, 1])))
    px = np.rint(xy*scale + [51,38]).astype(int)
    raster = np.full((76,102,3), (18,25,31), np.uint8)
    raster[px[:, 1],px[:, 0]] = tuple(bytes.fromhex(tint[1:]))
    buf = BytesIO()
    Image.fromarray(raster).save(buf, "PNG")
    return b64encode(buf.getvalue()).decode("ascii")


def decorate_targets(instance, ids, xyz, tint):
    markers = []
    for target in instance["ranked"]:
        identity = target["instance_id"]
        mask = ids == identity
        if not mask.any():
            continue
        selected = identity == instance["instance_id"]
        color = SELECTED if selected else NEIGHBOR
        tint[mask] = tuple(bytes.fromhex(color[1:]))
        points = xyz[mask]
        target["icon"] = _thumbnail(points,color)
        markers.append(dict(id=identity, selected=selected, center=points.mean(axis=0).tolist(),
                            near=target["min_horizontal_distance_m"], low=points.min(axis=0).tolist(),
                            high=points.max(axis=0).tolist()))
    return markers


def _select_target(identity):
    value = st.session_state.get("sk_instance") or {}
    for row in value.get("ranked", []):
        if row["instance_id"] == identity:
            value.update({k:row[k] for k in ("instance_id","points","min_horizontal_distance_m")})
            value["seek_token"] = uuid4().hex
            break


def result_cards():
    instance = st.session_state.get("sk_instance") or {}
    if not instance.get("ranked"):
        return
    en = st.session_state.get("ui_language") == "en"
    rules = []
    with st.container(key="vehicle_results", gap=None):
        for row in instance["ranked"]:
            identity = row["instance_id"]
            key = f"vehicle_card_{identity}"
            selected = identity == instance["instance_id"]
            label = f"**{'Car' if en else '汽车'} #{identity}** *{row['points']:,} {'pts' if en else '点'}*"
            distance = row["min_horizontal_distance_m"]
            st.button(label, key=key, on_click=_select_target, args=(identity,), width="stretch",
                      type="primary" if selected else "secondary", help=f"{distance:.2f} m")
            rules.append(f'.st-key-{key} button::before{{background-image:url(data:image/png;base64,{row.get("icon","")})}}'
                         f'.st-key-{key} button::after{{content:"{distance:.2f} m  ›"}}')
        st.html("<style>" + "".join(rules) + "</style>")
        locate, isolate = ("Locate car", "Isolate") if en else ("定位车辆", "仅看目标")
        st.html(f'<div class="vehicle-tools"><button data-vehicle="locate">{locate}</button>'
                f'<button data-vehicle="isolate" aria-pressed="false">{isolate}</button></div>')
