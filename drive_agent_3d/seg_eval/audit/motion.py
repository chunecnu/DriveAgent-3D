"""Visible instance runs. Geometry is independent of the evaluated predictions."""

from bisect import bisect_right
from collections import Counter, defaultdict
from dataclasses import dataclass, asdict
from itertools import groupby
import math
import numpy as np

from ..temporal import segments, max_gap
from ..sources import TAXONOMY, EVIDENCE
from ..study import require_access
from .catalog import opened, THINGS
from .events import Rules, track_runs
from .conditions import Context, TRAFFIC_LABELS
from .report import scope

BANDS = ("still", "slow", "normal", "fast", "rapid", "unknown")
RANGE = (10, 20, 30, 40, 50, 70)
DENSITY = (6, 11, 21, 51, 101)
PEOPLE = {"person", "pedestrian"}
CYCLES = {"bicycle", "bicyclist"}
ACTORS = PEOPLE | CYCLES | {"motorcyclist", "motorcycle"}


def categories(ds):
    return [c for c in TAXONOMY[ds] if c in THINGS[ds] & TRAFFIC_LABELS]


def edges(category):
    if category in PEOPLE:
        return (0.3, 1.0, 2.0, 4.0)
    if category in CYCLES:
        return (0.5, 2.0, 5.0, 8.0)
    return (0.5, 3.0, 10.0, 20.0)


def band(speed, limits):
    return "unknown" if speed is None else BANDS[bisect_right(limits, speed)]


def percent(a, b):
    return 100 * a / b if b else None


def motion(run, ctx, category, limits):
    """Trailing displacement in the world frame, expressed in current ego axes."""
    previous = 0
    for i, v in enumerate(run):
        frame = ctx.frames[v["scene"], v["n"]]
        pose = frame["pose"]
        v.update(
            speed=None,
            closing=None,
            longitudinal=None,
            lateral=None,
            quality="short",
            state="unknown",
            ego="unknown",
            tags=set(),
            world=None,
        )
        if pose is None or not all(
            map(math.isfinite, (v["time"], v["x"], v["y"], v["z"]))
        ):
            v["quality"] = "invalid"
            previous = i + 1
            continue
        v["world"] = (pose @ (v["x"], v["y"], v["z"], 1))[:3]
        v["ego"] = next(
            (x for x in ("turning", "driving", "stopped") if x in frame["tags"]),
            "unknown",
        )
        while previous + 1 < i and v["time"] - run[previous + 1]["time"] >= 0.4:
            previous += 1
        old = run[previous]
        dt = v["time"] - old["time"]
        if not 0.4 <= dt <= 1.25 or old["world"] is None:
            continue
        vel = (v["world"] - old["world"]) / dt
        speed = math.hypot(*vel[:2])
        if not math.isfinite(speed) or speed > (
            13 if category in PEOPLE else 30 if category in CYCLES else 80
        ):
            v["quality"] = "jump"
            continue
        v.update(
            speed=speed,
            state=band(speed, limits),
            longitudinal=float(vel @ pose[:3, 0]),
            lateral=float(vel @ pose[:3, 1]),
            closing=(old["distance"] - v["distance"]) / dt,
            quality=(
                "estimated_id"
                if ctx.ds == "waymo"
                else "box" if ctx.ds == "nuscenes" else "median"
            ),
        )
    return run


def longest(run, flag):
    best = None
    for matched, part in groupby(run, flag):
        if matched:
            group = list(part)
            result = dict(
                first=group[0]["n"],
                last=group[-1]["n"],
                frames=len(group),
                seconds=group[-1]["time"] - group[0]["time"],
            )
            if best is None or (result["seconds"], result["frames"]) > (
                best["seconds"],
                best["frames"],
            ):
                best = result
    return best


def lifecycle(run, low=50, stable=3):
    """A delay ends at the onset of the first confirmed good run; right-censor at gaps."""
    first = confirmed = lost = None
    good = flips = switches = 0
    delays = []
    for i, v in enumerate(run):
        ok = v["recall"] >= low
        if i:
            prev = run[i - 1]
            flips += int(ok != (prev["recall"] >= low))
            switches += int(
                None not in (v["major"], prev["major"]) and v["major"] != prev["major"]
            )
        if not ok:
            if lost is None:
                lost = v["time"]
            good = 0
            continue
        if first is None:
            first = v
        good += 1
        if good == stable:
            onset = run[i + 1 - stable]
            if confirmed is None:
                confirmed = onset
            if lost is not None:
                delays.append(onset["time"] - lost)
                lost = None
    span = run[-1]["time"] - run[0]["time"]
    result = dict(
        duration_s=span,
        full_miss=longest(run, lambda v: v["hits"] == 0),
        low_run=longest(run, lambda v: v["recall"] < low),
        switches=switches,
        flips=flips,
        flips_per_s=flips / span if span else None,
        recovery_s=delays,
        unresolved=lost is not None,
        initial_distance=run[0]["distance"],
        missed_frames=sum(v["hits"] < v["points"] for v in run),
        nearest_miss=min(
            (v["distance"] for v in run if v["hits"] < v["points"]), default=None
        ),
    )
    for key, v in (("first_hit", first), ("stable", confirmed)):
        result[key + "_frame"] = v["n"] if v else None
        result[key + "_delay_s"] = v["time"] - run[0]["time"] if v else None
        result[key + "_distance"] = v["distance"] if v else None
    return result


# These are observation-based review cues, not ground-truth lane maneuvers.
BEHAVIORS = {
    "approach": "相对接近",
    "away": "相对远离",
    "lateral": "横向移动",
    "cross": "前方横穿候选",
    "enter": "进入前向区域",
    "exit": "离开前向区域",
    "follow": "前方同向",
    "opposite": "对向接近",
    "overtake": "侧方超越候选",
    "start": "由静到动",
    "stop": "由动到静",
    "turn": "自车转弯",
    "near_vehicle": "邻近机动车",
    "emerge": "近距首次观测",
    "occlusion": "疑似车辆遮挡",
    "reappear": "点数恢复",
    "crowd": "邻近同类",
    "confusion": "主预测类别变化",
}


CROSS_SIDE_M = 0.35


def lateral_min(category):
    return 0.4 if category in PEOPLE else 1.0


def behaviors(run, ctx, category):
    """Mark changes only at the crossing, not every observation of a long track."""
    prev = None
    shadow = None
    side_anchor = None
    rear = None
    for i, v in enumerate(run):
        tags = v["tags"]
        x, y, d = v["x"], v["y"], v["distance"]
        if v["ego"] == "turning":
            tags.add("turn")
        frame = ctx.frames[v["scene"], v["n"]]
        if any(
            (c != v["cls"] or uid != v["uid"]) and (a - x) ** 2 + (b - y) ** 2 <= 9
            for a, b, c, uid in frame["vehicles"]
        ):
            tags.add("near_vehicle")
        if any(
            uid != v["uid"] and (a - x) ** 2 + (b - y) ** 2 <= 9
            for a, b, uid in frame.get("neighbors", [])
        ):
            tags.add("crowd")
        if (
            i == 0
            and d < 15
            and frame.get("previous_valid")
            and frame.get("prior_id_absent")
        ):
            tags.add("emerge")
        if (
            prev
            and prev["major"] is not None
            and v["major"] is not None
            and prev["major"] != v["major"]
        ):
            tags.add("confusion")
        if v["speed"] is not None:
            if v["closing"] >= 0.5:
                tags.add("approach")
            if v["closing"] <= -0.5:
                tags.add("away")
            lateral = abs(v["lateral"]) >= lateral_min(category)
            if lateral:
                tags.add("lateral")
            if (
                x > 0
                and abs(y) <= 2
                and v["longitudinal"] >= 0.5
                and v["ego"] == "driving"
            ):
                tags.add("follow")
            if x > 0 and v["longitudinal"] < -0.5 and v["closing"] >= 0.5:
                tags.add("opposite")
            if prev and prev["speed"] is not None:
                if prev["state"] == "still" and v["state"] != "still":
                    tags.add("start")
                if prev["state"] != "still" and v["state"] == "still":
                    tags.add("stop")
            if prev and min(x, prev["x"]) > 0 and lateral and v["ego"] != "turning":
                if abs(prev["y"]) > 2 >= abs(y) and prev["y"] * v["lateral"] < 0:
                    tags.add("enter")
                if abs(prev["y"]) <= 2 < abs(y) and y * v["lateral"] > 0:
                    tags.add("exit")
                if (
                    side_anchor
                    and side_anchor["y"] * y < 0
                    and abs(y) >= CROSS_SIDE_M
                    and y * v["lateral"] > 0
                ):
                    tags.add("cross")
            if (
                rear
                and x > 1
                and 2 < abs(y) < 8
                and v["longitudinal"] > 0
                and v["time"] - rear["time"] <= 5
                and y * rear["y"] > 0
            ):
                tags.add("overtake")
                rear = None
        if x <= 0 or v["ego"] == "turning":
            side_anchor = None
        elif abs(y) >= CROSS_SIDE_M:
            side_anchor = v
        if x < -1 and 2 < abs(y) < 8:
            rear = v
        # A vehicle center in a narrow line-of-sight corridor AND a count collapse.
        # Require range continuity; this does not certify physical occlusion.
        if (
            prev
            and d > 2
            and prev["points"] >= 10
            and v["points"] <= 0.45 * prev["points"]
            and abs(d - prev["distance"]) <= max(1, 0.15 * d)
        ):
            if any(
                (c != v["cls"] or uid != v["uid"])
                and 0 < (a * x + b * y) / d < d - 1
                and abs(a * y - b * x) / d <= 1
                for a, b, c, uid in frame["vehicles"]
            ):
                tags.add("occlusion")
                shadow = prev
        if shadow:
            if v["time"] - shadow["time"] > 4:
                shadow = None
            elif v["points"] >= 0.8 * shadow["points"]:
                tags.add("reappear")
                shadow = None
        prev = v
    return run


@dataclass(frozen=True)
class Query:
    category: str
    state: str = "all"
    behavior: str = "all"
    order: str = "priority"
    bounds: tuple = ()
    stable: int = 3
    max_points: int | None = None
    min_miss_s: float = 0.0
    uid: str = ""
    distance_bin: int | None = None
    density_bin: int | None = None

    def validate(self, ds):
        if self.category not in categories(ds):
            raise ValueError(
                "该数据集没有此独立目标类 / No such instance label in this dataset"
            )
        if (
            self.state not in (*BANDS, "moving", "all")
            or self.behavior not in (*BEHAVIORS, "all")
            or self.order not in ("priority", "errors", "duration", "distance", "time")
        ):
            raise ValueError("Invalid motion filter")
        if (
            type(self.stable) != int
            or not 1 <= self.stable <= 50
            or not math.isfinite(self.min_miss_s)
            or self.min_miss_s < 0
        ):
            raise ValueError("Invalid motion duration")
        if self.max_points is not None and (
            type(self.max_points) != int or self.max_points < 1
        ):
            raise ValueError("Invalid point limit")
        if self.bounds and (
            len(self.bounds) != 4
            or not all(math.isfinite(x) and 0 < x <= 100 for x in self.bounds)
            or any(a >= b for a, b in zip(self.bounds, self.bounds[1:]))
        ):
            raise ValueError(
                "速度分界值必须严格递增 / Four increasing speed edges required"
            )
        for i, edges_ in ((self.distance_bin, RANGE), (self.density_bin, DENSITY)):
            if i is not None and (type(i) != int or not 0 <= i <= len(edges_)):
                raise ValueError("Invalid bin")


def bins(v):
    return (
        bisect_right(RANGE, v["distance"]),
        v["state"],
        bisect_right(DENSITY, v["points"]),
    )


def eligible(v, q, rules):
    a, b, c = bins(v)
    return (
        v["points"] >= rules.min_points
        and (not q.max_points or v["points"] <= q.max_points)
        and (not rules.front_only or v["x"] > 0)
        and (not rules.half_width or abs(v["y"]) <= rules.half_width)
        and (rules.min_distance is None or v["distance"] >= rules.min_distance)
        and (rules.max_distance is None or v["distance"] < rules.max_distance)
        and (
            q.state in ("all", b)
            or (q.state == "moving" and b not in ("still", "unknown"))
        )
        and (q.behavior == "all" or q.behavior in v["tags"])
        and (q.distance_bin is None or q.distance_bin == a)
        and (q.density_bin is None or q.density_bin == c)
    )


def stats(acc):
    n, gt, hits, miss, rec = acc
    return dict(
        observations=n,
        gt=gt,
        hits=hits,
        missed=gt - hits,
        recall=percent(hits, gt),
        mean_recall=rec / n if n else None,
        full_misses=miss,
        full_miss_pct=percent(miss, n),
    )


def add(acc, v):
    for i, x in enumerate(
        (1, v["points"], v["hits"], int(v["hits"] == 0), v["recall"])
    ):
        acc[i] += x


def priority(v, span, category):
    # Transparent ordering for review, not a probability of collision.
    return dict(
        near=(
            3
            if v["distance"] < 10
            else 2 if v["distance"] < 20 else 1 if v["distance"] < 30 else 0
        ),
        ahead=2 * int(v["x"] > 0 and abs(v["y"]) <= 2),
        closing=int((v["closing"] or 0) >= 1),
        crossing=2 * int(bool({"enter", "cross"} & v["tags"])),
        vulnerable=int(category in ACTORS),
        persistent=2 * int(span >= 0.5),
        full=int(v["hits"] == 0),
    )


def event(run, q, rules, names):
    v = min(run, key=lambda v: (v["recall"], v["hits"] - v["points"], v["time"]))
    span = run[-1]["time"] - run[0]["time"]
    factors = priority(v, span, q.category)
    hist = sum((r["hist"].astype("int64") for r in run))
    hist[v["cls"]] = 0
    classes = np.flatnonzero(hist == hist.max())
    major = int(classes[0]) if len(classes) == 1 and hist.max() else None
    return dict(
        scene=v["scene"],
        uid=v["uid"],
        category=q.category,
        cls=v["cls"],
        first=run[0]["n"],
        last=run[-1]["n"],
        focus=v["n"],
        distance=v["distance"],
        nearest=min(r["distance"] for r in run),
        state=v["state"],
        speed=v["speed"],
        closing=v["closing"],
        quality=v["quality"],
        x=v["x"],
        y=v["y"],
        frames=len(run),
        span_s=span,
        low_recall=v["recall"],
        errors=int(hist.sum()),
        support=sum(r["points"] for r in run),
        major=major,
        wrong_as=names[major] if major is not None else None,
        behaviors=sorted(set.union(*(r["tags"] for r in run))),
        factors=factors,
        score=sum(factors.values()),
        run_start=v["run_start"],
        run_end=v["run_end"],
    )


def as_case(e):
    return {
        **e,
        "kind": "object",
        "id": 0,
        "priority": None,
        "tags": "17",
        "motion_case": True,
    }


def load_runs(db, meta, spec, q, only=None):
    where, args = scope(spec)
    cls = meta["names"].index(q.category)
    where += " AND o.cls=?"
    args = [*args, cls]
    if only:
        where += " AND o.scene=? AND o.id=? AND o.n BETWEEN ? AND ?"
        args.extend([only["scene"], only["uid"], only["run_start"], only["run_end"]])
    elif q.uid:
        where += " AND o.id=?"
        args.append(q.uid)
    # Keep one preceding reference for ego and near-entry checks during replay.
    # Bound context construction to the selected scene; retain the original scope.
    narrow = spec
    suffix = ""
    params = ()
    if only:
        lower = max(0, only["run_start"] - 1)
        if spec["start"] is not None:
            lower = max(lower, spec["start"])
        if spec.get("clips"):
            lower = max(
                lower,
                next(a for scene, a, b in spec["clips"] if scene == only["scene"]),
            )
        narrow = dict(
            spec, clips=None, scene=only["scene"], start=lower, end=only["run_end"]
        )
        suffix = " AND o.scene=? AND o.n BETWEEN ? AND ?"
        params = (only["scene"], lower, only["run_end"])
    ctx = Context(db, narrow, meta["names"])
    # Neighbors are GT centers. Never derive motion from model output.
    for scene, n, x, y, uid in db.execute(
        "SELECT o.scene,o.n,o.x,o.y,o.id FROM objects o WHERE o.cls=?" + suffix,
        (cls, *params),
    ):
        f = ctx.frames.get((scene, n))
        if f is not None:
            f.setdefault("neighbors", []).append((x, y, uid))
    for run in track_runs(db, meta, spec["model"], where, args, Rules()):
        v = run[0]
        prior = ctx.frames.get((v["scene"], v["n"] - 1))
        f = ctx.frames[v["scene"], v["n"]]
        f["previous_valid"] = prior is not None and 0 < v["time"] - prior[
            "stamp"
        ] <= max_gap(ctx.ds)
        f["prior_id_absent"] = not prior or not any(
            uid == v["uid"] for _, _, uid in prior.get("neighbors", [])
        )
        motion(run, ctx, q.category, q.bounds or edges(q.category))
        behaviors(run, ctx, q.category)
        for v in run:
            v.update(run_start=run[0]["n"], run_end=run[-1]["n"])
        yield run


def order_key(e, order):
    first = {
        "priority": -e["score"],
        "errors": -e["errors"],
        "duration": -e["span_s"],
        "distance": e["nearest"],
        "time": 0,
    }[order]
    return (
        first,
        -e["errors"] if order != "time" else 0,
        e["scene"],
        e["first"],
        e["uid"],
    )


def analyze(spec, q):
    ds = spec["dataset"]
    require_access(ds)
    q.validate(ds)
    rules = Rules(**spec["rules"])
    if q.max_points and q.max_points < rules.min_points:
        raise ValueError("Invalid point interval")
    grid = defaultdict(lambda: [0] * 5)
    overall = [0] * 5
    quality = Counter()
    ids = set()
    events = []
    delays = []
    visible = 0
    with opened(ds, spec["model"], spec["revision"]) as (db, meta):
        where, params = scope(spec)
        total, valid = db.execute(
            "SELECT count(*),coalesce(sum(m.status='ok'),0) FROM frames f LEFT JOIN metrics m ON f.scene=m.scene AND f.n=m.n AND m.model=? WHERE 1=1 "
            + where,
            [spec["model"], *params],
        ).fetchone()
        for run in load_runs(db, meta, spec, q):
            visible += len(run)
            selected = [v for v in run if eligible(v, q, rules)]
            if not selected:
                continue
            ids.add((run[0]["scene"], run[0]["uid"]))
            for v in selected:
                quality[v["quality"]] += 1
                add(overall, v)
                add(grid[bins(v)], v)
            # Split after filtering: a discarded frame cannot bridge failures.
            for part in segments(selected, max_gap(ds)):
                life = lifecycle(part, rules.low, q.stable)
                delays.append(life["stable_delay_s"])
                for fail, group in groupby(part, lambda x: x["recall"] < rules.low):
                    if fail:
                        seq = list(group)
                        if seq[-1]["time"] - seq[0]["time"] >= q.min_miss_s:
                            events.append(event(seq, q, rules, meta["names"]))
    events.sort(key=lambda e: order_key(e, q.order))
    valid_delays = [v for v in delays if v is not None]
    return dict(
        spec=spec,
        query=asdict(q),
        basis=EVIDENCE[ds],
        limits=q.bounds or edges(q.category),
        summary=dict(
            **stats(overall),
            source_observations=visible,
            tracks=len(ids),
            events=len(events),
            expected=total,
            valid=valid,
            quality=dict(quality),
            selected_runs=len(delays),
            unconfirmed=len(delays) - len(valid_delays),
            median_stable_delay_s=(
                float(np.median(valid_delays)) if valid_delays else None
            )
        ),
        grid=[
            dict(range_bin=d, state=b, density_bin=p, **stats(val))
            for (d, b, p), val in sorted(grid.items())
        ],
        events=events,
    )
