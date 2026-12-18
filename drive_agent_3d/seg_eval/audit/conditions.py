"""Explicit observation predicates. Unreported conditions are never treated as negatives."""

from bisect import bisect_right, bisect_left
from collections import Counter, defaultdict
from hashlib import sha256
import json
import math
import re

import numpy as np

from ...public_site import public_site
from ..sources import nu_root, VERSION
from ..temporal import max_gap, segments
from .catalog import ROOT, opened
from .report import scope
from .reliability import minimum

MANUAL = ROOT / "assets" / "segmentation_tags"
ENV = {
    "night": "夜间",
    "rain": "雨",
    "intersection": "路口",
    "parking": "停车场景",
    "construction": "施工描述",
    "bridge": "桥梁",
    "tunnel": "隧道",
    "fog": "雾",
    "snow": "雪",
    "limited_visibility": "能见度低",
}
RANGES = ("0-10", "10-20", "20-30", "30-40", "40-50", "50-70", "70+")
DENSITIES = ("1-5", "6-10", "11-20", "21-50", "51-100", "101+")
DIRECTIONS = {"front": "正前方", "left": "左侧", "rear": "正后方", "right": "右侧"}
TRAFFIC = {
    "busy": "30 m 内至少 10 个交通参与者",
    "light": "30 m 内少于 10 个交通参与者",
}
EGO = {
    "turning": "自车转向 ≥ 5°/s",
    "stopped": "自车速度 < 0.5 m/s",
    "driving": "自车速度 ≥ 0.5 m/s",
}
MOTION = {
    "moving": "目标位移速度 ≥ 2 m/s",
    "steady": "目标位移速度 < 0.5 m/s",
    "lateral": "目标横向位移速度 ≥ 1.5 m/s",
}
LABELS = {
    **ENV,
    **DIRECTIONS,
    **TRAFFIC,
    **EGO,
    **MOTION,
    "near_vehicle": "3 m 内有其他机动车中心",
    **{"range_" + x: x + " m" for x in RANGES},
    **{"points_" + x: x + " 点" for x in DENSITIES},
}
EN = {
    **{k: k.replace("_", " ").capitalize() for k in LABELS},
    **{"range_" + x: x + " m" for x in RANGES},
    **{"points_" + x: x + " pts" for x in DENSITIES},
    "busy": "≥10 road users within 30 m",
    "light": "<10 road users within 30 m",
    "near_vehicle": "Other motor vehicle within 3 m",
    "turning": "Ego turn ≥5°/s",
    "moving": "Object ≥2 m/s",
    "steady": "Object <0.5 m/s",
    "lateral": "Lateral speed ≥1.5 m/s",
    "stopped": "Ego <0.5 m/s",
    "driving": "Ego ≥0.5 m/s",
}
MOTOR = {
    "car",
    "truck",
    "bus",
    "motorcycle",
    "trailer",
    "construction_vehicle",
    "other-vehicle",
}
TRAFFIC_LABELS = MOTOR | {
    "person",
    "pedestrian",
    "bicyclist",
    "bicycle",
    "motorcyclist",
}
VERSION_TAGS = 1


def inputs(ds):
    native = nu_root() / VERSION / "scene.json" if ds == "nuscenes" else None
    manual = MANUAL / (ds + ".json") if not public_site() else None
    return [p if p and p.is_file() else None for p in (native, manual)]


def revision(ds):
    h = sha256(str(VERSION_TAGS).encode())
    for p in inputs(ds):
        h.update(p.read_bytes() if p else b"-")
    return h.hexdigest()[:16]


def validate(q):
    tags = set(q.get("tags") or ())
    any_tags = set(q.get("any_tags") or ())
    if not (tags | any_tags) <= LABELS.keys():
        raise ValueError("未知场景条件 / Unknown scenario tag")
    for choices in (
        DIRECTIONS,
        TRAFFIC,
        ("moving", "steady"),
        ("steady", "lateral"),
        ("stopped", "driving"),
        ["range_" + x for x in RANGES],
        ["points_" + x for x in DENSITIES],
    ):
        if len(tags.intersection(choices)) > 1:
            raise ValueError("同一条件存在冲突，请改用任一条件 · Mutually exclusive filters")
    if q.get("max_points") is not None:
        minimum(q["max_points"])
    if any_tags and not any(compatible(tags, tag) for tag in any_tags):
        raise ValueError("同时条件与任一条件冲突 · Incompatible filter groups")
    return tags


def compatible(required, tag):
    try:
        validate({"tags": [*required, tag]})
        return True
    except ValueError:
        return False


def annotations(ds):
    native, manual = inputs(ds)
    source = {}
    custom = defaultdict(list)
    if native:
        for row in json.loads(native.read_text()):
            text = row.get("description", "").lower()
            source[row["name"]] = {
                tag for tag in ENV if re.search(r"\b" + tag + r"\b", text)
            }
    if manual:
        rows = json.loads(manual.read_text())
        if not isinstance(rows, list):
            raise ValueError("Expected a scene tag list")
        for row in rows:
            if (
                not isinstance(row, dict)
                or not isinstance(row.get("scene"), str)
                or set(row) - {"scene", "tags", "first", "last"}
            ):
                raise ValueError("Invalid scene tag entry")
            a, b = row.get("first", 0), row.get("last", 10**9)
            tags = row.get("tags")
            if (
                type(a) is not int
                or type(b) is not int
                or not 0 <= a <= b
                or not isinstance(tags, list)
                or not tags
                or not all(isinstance(k, str) and k in ENV for k in tags)
            ):
                raise ValueError("Invalid frame range or scene tag")
            custom[row["scene"]].append((a, b, set(tags)))
    return source, custom


def _environment_tags(source, custom, scene, n, sources):
    labels = set(source.get(scene, ()))
    for tag in labels:
        sources[tag].add("description")
    for a, b, tags in custom.get(scene, ()):
        if a <= n <= b:
            for tag in tags:
                sources[tag].add("manual")
            labels.update(tags)
    return labels


class Environment:
    """Positive labels on valid scans in the requested model and frame range."""

    def __init__(self, spec):
        ds = spec["dataset"]
        self.sources = defaultdict(set)
        self.scenes = defaultdict(set)
        self.scans = Counter()
        self.combinations = set()
        source, custom = annotations(ds)
        if not source and not custom:
            return
        where, args = scope(spec)
        sql = """SELECT f.scene,f.n FROM frames f JOIN metrics m USING(scene,n)
                 WHERE m.model=? AND m.status='ok' """
        with opened(ds, spec["model"], spec["revision"]) as (db, _):
            for scene, n in db.execute(sql + where, (spec["model"], *args)):
                tags = _environment_tags(source, custom, scene, n, self.sources)
                if tags:
                    self.combinations.add(frozenset(tags))
                    self.scans.update(tags)
                    for key in tags:
                        self.scenes[key].add(scene)

    def choices(self):
        return [k for k in LABELS if k not in ENV or k in self.sources]

    def catalog(self):
        return dict(
            tags={k: LABELS[k] for k in self.choices()},
            description_tags=sorted(k for k, v in self.sources.items() if "description" in v),
            manual_tags=sorted(k for k, v in self.sources.items() if "manual" in v),
            environment_coverage={
                k: dict(scenes=len(self.scenes[k]), valid_scans=self.scans[k])
                for k in sorted(self.sources)
            },
            environment_rule=(
                "Description tags match the exact English word in the scene description "
                "and apply to the scene. These are weak cues, not verified frame labels. "
                "Manual labels apply only in the supplied scan ranges. "
                "Coverage counts valid scans before filtering objects."
            ),
            mode="All tags AND, plus at least one of any_tags if given. Unreported environment unknown. Range in horizontal m [lower,upper), point intervals inclusive. Direction tags are 90-degree sectors. The front parameter selects the x>0 half-plane.",
        )

    def label(self, key, en=False):
        name = (EN if en else LABELS)[key]
        if key not in self.sources:
            return name
        parts = [name]
        if "description" in self.sources[key]:
            parts.append(f'description contains "{key}"' if en else f"描述含 {key}")
        if "manual" in self.sources[key]:
            parts.append("manual" if en else "人工补充")
        count = len(self.scenes[key])
        parts.append(f"{count} scene(s)" if en else f"{count} 个场景")
        return " · ".join(parts)

    def problem(self, tags, en=False, any_tags=()):
        # Refuse a partial union when a requested environment has no evidence.
        for tag in any_tags:
            issue = self.problem([tag], en)
            if issue:
                return issue
        if any_tags and not any(
            compatible(tags, k) and not self.problem([*tags, k], en) for k in any_tags
        ):
            return "Incompatible filter groups" if en else "同时条件与任一条件没有交集"
        required = set(tags) & ENV.keys()
        if not required or any(required <= group for group in self.combinations):
            return None
        missing = required - self.sources.keys()
        names = " · ".join(
            (EN if en else LABELS)[k] for k in sorted(missing or required)
        )
        if missing:
            return (
                f"No annotations for {names} in this range. Event counts are unknown."
                if en
                else f"当前范围缺少「{names}」标注，无法统计这些条件下的事件。"
            )
        return (
            f"No valid scan is tagged with all of {names}. Select fewer conditions."
            if en
            else f"没有同时标注「{names}」的有效帧，请减少环境条件。"
        )


def sector(x, y):
    if abs(x) >= abs(y):
        return "front" if x >= 0 else "rear"
    return "left" if y > 0 else "right"


def intrinsic(v):
    return (
        "range_" + RANGES[bisect_right((10, 20, 30, 40, 50, 70), v["distance"])],
        "points_" + DENSITIES[bisect_left((5, 10, 20, 50, 100), v["points"])],
        sector(v["x"], v["y"]),
    )


def _pose(ego, world):
    if not ego or not world:
        return None
    left = np.frombuffer(ego, "<f8").reshape(4, 4)
    right = np.frombuffer(world, "<f8").reshape(4, 4)
    if not np.isfinite(left).all() or not np.isfinite(right).all():
        return None
    try:
        m = right @ np.linalg.inv(left)
    except np.linalg.LinAlgError:
        return None
    return m if abs(np.linalg.det(m[:3, :3]) - 1) < 0.02 else None


class Context:
    """Only GT geometry and scene metadata enter these filters, never a predicted label."""

    def __init__(self, db, spec, names):
        ds = spec["dataset"]
        self.ds = ds
        self.frames = {}
        self.hits = Counter()
        self.available = Counter()
        self.observed = 0
        self.tag_version = revision(ds)
        source, custom = annotations(ds)
        self.sources = defaultdict(set)
        where, args = scope(spec)
        sql = """SELECT f.scene,f.n,f.stamp,f.ego,f.world FROM frames f
            JOIN metrics m USING(scene,n) WHERE m.model=? AND m.status='ok' """
        prev = None
        for scene, n, stamp, ego, world in db.execute(
            sql + where + " ORDER BY f.scene,f.n", (spec["model"], *args)
        ):
            labels = _environment_tags(source, custom, scene, n, self.sources)
            pose = _pose(ego, world)
            if (
                pose is not None
                and prev
                and prev[0] == scene
                and prev[1] + 1 == n
                and 0 < stamp - prev[2] <= max_gap(ds)
            ):
                dt = stamp - prev[2]
                old = prev[3]
                speed = math.hypot(pose[0, 3] - old[0, 3], pose[1, 3] - old[1, 3]) / dt
                yaw = lambda m: math.atan2(m[1, 0], m[0, 0])
                turn = (
                    abs(math.degrees(math.remainder(yaw(pose) - yaw(old), 2 * math.pi)))
                    / dt
                )
                labels.add("driving" if speed >= 0.5 else "stopped")
                if turn >= 5:
                    labels.add("turning")
                self.available["ego"] += 1
            prev = (scene, n, stamp, pose) if pose is not None else None
            self.frames[scene, n] = dict(stamp=stamp, tags=labels, pose=pose, vehicles=[], count=0)
        for scene, n, cls, uid, x, y in db.execute(
            "SELECT f.scene,f.n,f.cls,f.id,f.x,f.y FROM objects f WHERE 1=1" + where, args
        ):
            f = self.frames.get((scene, n))
            if not f or names[cls] not in TRAFFIC_LABELS:
                continue
            f["count"] += int(x * x + y * y <= 900)
            if names[cls] in MOTOR:
                f["vehicles"].append((x, y, cls, uid))
        for f in self.frames.values():
            f["tags"].add("busy" if f["count"] >= 10 else "light")
            self.hits.update(f["tags"])

    def describe(self):
        return dict(
            tag_revision=self.tag_version,
            frames=len(self.frames),
            ego_measured_frames=self.available["ego"],
            observations=self.observed,
            motion_estimates=self.available["motion"],
            positive_frames=dict(self.hits),
            environment_sources={k: sorted(v) for k, v in self.sources.items()},
            source_types="Scene description keywords are weak scene-wide cues. Manual tags apply to supplied ranges. Unknown otherwise. Geometry uses assigned GT. Motion uses pose estimates.",
        )

    def label(self, run):
        j = 0
        for i, v in enumerate(run):
            f = self.frames[v["scene"], v["n"]]
            tags = set(f["tags"])
            x, y, z = v["x"], v["y"], v["z"]
            if any(
                (cls != v["cls"] or uid != v["uid"])
                and (a - x) ** 2 + (b - y) ** 2 <= 9
                for a, b, cls, uid in f["vehicles"]
            ):
                tags.add("near_vehicle")
            # Compare centers in world coordinates over ~0.5s to limit single-scan jitter.
            while j + 1 < i and v["time"] - run[j + 1]["time"] >= 0.4:
                j += 1
            old = run[j]
            dt = v["time"] - old["time"]
            if 0.4 <= dt <= 1.25 and f["pose"] is not None:
                prev = self.frames[old["scene"], old["n"]]["pose"]
                if prev is not None:
                    m = f["pose"]
                    delta = (
                        m @ (x, y, z, 1) - prev @ (old["x"], old["y"], old["z"], 1)
                    )[:3] / dt
                    speed = math.hypot(delta[0], delta[1])
                    if speed >= 2:
                        tags.add("moving")
                    elif speed < 0.5:
                        tags.add("steady")
                    if abs(float(delta @ m[:3, 1])) >= 1.5:
                        tags.add("lateral")
                    self.available["motion"] += 1
            self.observed += 1
            v["conditions"] = (*intrinsic(v), *sorted(tags))
            yield v


def filtered(run, ctx, q, required):
    cap = q.get("max_points")
    optional = set(q.get("any_tags") or ())
    matching = (
        v
        for v in ctx.label(run)
        if (cap is None or v["points"] <= cap)
        and required.issubset(v["conditions"])
        and (not optional or not optional.isdisjoint(v["conditions"]))
    )
    yield from segments(matching, max_gap(ctx.ds))
