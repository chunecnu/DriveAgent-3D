"""Dataset-neutral nearest-instance commands, window boundaries, colors and receipts."""
from colorsys import hsv_to_rgb
import re

_ZH = {"car": "汽车", "person": "行人", "truck": "卡车", "bicycle": "自行车",
       "motorcycle": "摩托车", "bus": "公交车", "bicyclist": "骑车人", "motorcyclist": "骑摩托车的人",
       "other-vehicle": "其他车辆", "pedestrian": "行人"}
_ALIASES = {**{zh: en for en, zh in _ZH.items()}, "车": "car", "轿车": "car", "小汽车": "car",
            "人": "person", "pedestrian": "person", "行人": "person", "公交": "bus"}

def canonical_category(name):
    value = name.strip().lower()
    return _ALIASES.get(value, value)

_FIRST_COLORS = ("#55b8ff", "#ff9d4d", "#8cd451", "#df87fb", "#ffd166", "#55d6be")


def instance_color(index):
    if index < len(_FIRST_COLORS):
        return _FIRST_COLORS[index]
    channels = hsv_to_rgb((index * .61803398875) % 1, .56, 1)
    return "#" + "".join(f"{round(c * 255):02x}" for c in channels)


def collect_window(sequence, category, observations, *, dataset, evidence):
    """Group measured scans without extending the caller's selection or copying point clouds."""
    rows, colors, segments, switches = {}, {}, [], []
    for pos, (scan, row) in enumerate(observations, 1):
        identity = row["instance_id"]
        if identity is not None and identity not in colors:
            colors[identity] = instance_color(len(colors))
        rows[scan] = row
        boundary = bool(segments and segments[-1].get("scene") != row.get("scene"))
        if not segments or boundary or segments[-1]["instance_id"] != identity:
            if segments and not boundary and segments[-1]["instance_id"] is not None and identity is not None:
                switches.append(scan)
            segments.append(dict(instance_id=identity, color=colors.get(identity), first=scan,
                                 position=pos, points=0, min_distance=None))
        segment = segments[-1]
        if "scene" in row:
            segment.update(scene=row["scene"], local_last=row["local"])
            segment.setdefault("local_first", row["local"])
        segment.update(last=scan, end_position=pos)
        segment["points"] += row["points"]
        distance = row["distance"]
        if distance is not None and (segment["min_distance"] is None or distance < segment["min_distance"]):
            segment["min_distance"] = distance
    if not rows:
        raise ValueError("请先选择回放帧。")
    return dict(dataset=dataset, evidence=evidence, sequence=sequence, category=category, rows=rows, colors=colors, segments=segments,
                switches=switches, matched=sum(r["instance_id"] is not None for r in rows.values()))


def window_receipt(plan):
    scans = list(plan["rows"])
    extra = {"scene_count": plan["scene_count"]} if "scene_count" in plan else {}
    return dict(**extra, sequence=plan["sequence"], category=plan["category"], frames=len(scans),
                first=scans[0], last=scans[-1], matched=plan["matched"], switch_count=len(plan["switches"]),
                switch_scans=plan["switches"][:12], segments=plan["segments"][:12],
                segment_count=len(plan["segments"]), dataset=plan["dataset"], source=plan["evidence"],
                distance="minimum horizontal range to an assigned return in its original sensor or vehicle frame (m)")


def receipt_text(data, lang):
    en = lang == "en"
    native_scan = data["dataset"] == "SemanticKITTI"
    def frame_id(number):
        return f"{number:06d}" if native_scan else str(number)
    noun = ("scans" if en else "扫描") if native_scan else ("frames" if en else "帧")
    scope = f"`{frame_id(data['first'])}–{frame_id(data['last'])}`"
    category = data["category"] if en else _ZH.get(data["category"], data["category"])
    first_line = (
        f"{data['dataset']} · {data['sequence']}, {noun} {scope} ({data['frames']} frames). "
        f"Highlighted the nearest **{category}** in {data['matched']} frames. "
        f"Observed target changes between consecutive frames: **{data['switch_count']}**."
        if en else
        f"{data['dataset']} · {data['sequence']}，本次只分析{noun} {scope}，共 **{data['frames']} 帧**。"
        f"其中 {data['matched']} 帧高亮了最近的**{category}**，相邻帧间目标切换 **{data['switch_count']} 次**。"
    )
    if "scene_count" in data:
        first_line = (f"Waymo · {data['scene_count']} scenes, {data['frames']} frames. Nearest **{category}** highlighted "
                      f"in {data['matched']} frames. Target changes within scenes: **{data['switch_count']}**."
                      if en else f"Waymo · {data['scene_count']} 个场景，共 {data['frames']} 帧。"
                      f"其中 {data['matched']} 帧高亮了最近的**{category}**，场景内部目标切换 **{data['switch_count']} 次**。")
        noun = "playlist positions" if en else "播放序号"
    if data["dataset"] == "Waymo":
        first_line += (" IDs are estimates from semantic clusters and pose-based association."
                       if en else " 实例 ID 由语义点聚类和位姿关联估计。")
    elif data["dataset"] == "nuScenes":
        first_line += (" IDs come from annotated boxes containing same-class points."
                       if en else " 实例 ID 来自包含同类语义点的原始标注框。")
    if data["switch_scans"]:
        scans = ", ".join(f"`{frame_id(n)}`" for n in data["switch_scans"])
        suffix = "…" if data["switch_count"] > len(data["switch_scans"]) else ""
        first_line += (f" Switch {noun}: {scans}{suffix}." if en else f"切换发生在{noun} {scans}{suffix}。")
    playlist = "scene_count" in data
    header = ("| Playback | Scene / local scans | Instance | Cloud color |" if en else "| 播放序号 | 场景 / 场景内帧号 | 实例 ID | 点云颜色 |") if playlist else (
        f"| {noun.title()} | Instance | Cloud color |" if en else f"| {noun}号 | 实例 ID | 点云颜色 |")
    lines = [first_line, "", header, "|---|---|---|---|" if playlist else "|---|---|---|"]
    for s in data["segments"]:
        identity = s["instance_id"]
        span = f"`{frame_id(s['first'])}–{frame_id(s['last'])}`"
        if playlist:
            label = s["scene"].removeprefix("segment-").removesuffix("_with_camera_labels")
            span += f" | `{label}` · {s['local_first']}–{s['local_last']}"
        lines.append(f"| {span} | {identity if identity is not None else '—'} | "
                     f"{s['color'] or ('Background' if en else '仅背景')} |")
    if data["segment_count"] > len(data["segments"]):
        lines.append("")
        lines.append(f"First {len(data['segments'])} intervals shown. Frame cards cover the whole window."
                     if en else f"表中列出前 {len(data['segments'])} 段，时间轴可查看窗口内每一帧。")
    lines.extend(["", "Distance uses the nearest labeled return in the horizontal LiDAR plane. "
                  "The same ID keeps its color. Unselected points appear gray." if en else
                  "距离取当前帧原点到归属该实例点的最小水平距离。同一实例保持同色，其余点显示为灰色。"])
    return "\n".join(lines)


# Only handle simple window-wide display requests locally. Let the Agent interpret
# questions with explicit frame ranges, spatial limits, model comparisons or other actions.
_SIMPLE_ZH = re.compile(
    r"请|给我|帮我|把|将|高亮|标出|显示|展示|标记|出来|显示出来|给|用|以|在|这段|当前|所选|选定|回放|窗口|中间|中|里|"
    r"所有帧|每一帧|每帧|逐帧|一直|连续|始终|距离|离|我|自车|雷达|最近|的|那辆|那台|那个|一辆|一台|"
    r"小汽车|轿车|汽车|车|行人|自行车|卡车|摩托车|人|不同|如果|有|发生|目标|实例|切换|换车|换|颜色|色|时|就|也|并|后|自动|[，。！、,!.\s]"
)


def simple_window_category(prompt):
    text = prompt.strip()
    english = re.fullmatch(
        r"(?:please )?(?:highlight|show|mark) (?:the )?(?:nearest|closest) (car|pedestrian|bicycle|truck|motorcycle) "
        r"(?:in |for )?(?:each|every) (?:selected )?(?:frame|scan)"
        r"(?:[,;]? (?:and )?(?:change|switch) colou?rs? (?:when|if) (?:the )?(?:target|car|id) changes)?[.!]?",
        text, re.I)
    if english:
        name = english[1].lower()
        return "person" if name == "pedestrian" else name
    if _SIMPLE_ZH.sub("", text) or "最近" not in text:
        return None
    if not re.search("高亮|标出|显示|展示|标记", text) or not re.search("每帧|每一帧|逐帧|一直|始终|换色|切换颜色|换车", text):
        return None
    names = re.findall(r"自行车|摩托车|小汽车|汽车|轿车|卡车|行人|(?<!换)车", text.replace("自车","").replace("换车",""))
    categories = {canonical_category(n) for n in names}
    return next(iter(categories)) if len(categories) == 1 else None


def nearest_row(points, candidates):
    """Candidates carry a stable or explicitly estimated ID and original point indices."""
    import numpy as np
    best = None
    tied = 0
    for identity, indices in candidates:
        if not len(indices):
            continue
        xy = points[indices, :2].astype(np.float64)
        distance = float(np.sqrt(np.square(xy).sum(axis=1).min()))
        if best is None or distance < best[0]:
            best, tied = (distance, identity, indices), 1
        elif distance == best[0]:
            tied += 1
            if identity < best[1]:
                best = (distance, identity, indices)
    if best is None:
        return dict(instance_id=None, indices=np.empty(0, dtype=np.intp), points=0, distance=None, tied=0)
    distance, identity, indices = best
    return dict(instance_id=identity, indices=indices, points=len(indices), distance=distance, tied=tied)


def inspection(plan, number):
    row = plan["rows"][number]
    return dict(kind="nearest", instanceId=row["instance_id"], points=row["points"], distance=row["distance"],
                tied=row.get("tied", 0), color=plan["colors"].get(row["instance_id"]), label=plan["category"],
                estimated=plan["dataset"] == "Waymo", frameNumber=True)


def nearest_tool(apply):
    from agents import function_tool

    @function_tool
    async def highlight_nearest_each_scan(category: str) -> dict:
        """Color the closest instance in each displayed scan, giving different IDs different colors.
        Use the exact selected playback window. Accept a Chinese or English object class.
        Report the returned identity source; Waymo association IDs are estimates.
        """
        return apply(category)

    return highlight_nearest_each_scan
