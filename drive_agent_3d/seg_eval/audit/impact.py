"""Directional segmentation errors and contiguous exposure episodes on an audit receipt."""

import json
import hashlib
import gzip
import os
import tempfile
from collections import Counter, defaultdict
from itertools import groupby

import numpy as np
from . import catalog, motion, report
from ..temporal import max_gap, segments
from ..study import require_access

VERSION = 1


def verify(condition):
    if not condition:
        raise ValueError(
            "错分统计与评测归档不一致，请重新建立索引 / Inconsistent audit archive"
        )


ACT = set(
    "person pedestrian bicyclist motorcyclist bicycle motorcycle car truck bus trailer construction_vehicle other-vehicle".split()
)
ROAD = {"road", "driveable_surface"}
SOLID = set(
    "building fence trunk tree-trunk pole barrier traffic_cone construction-cone".split()
)
ENV = set(
    "vegetation terrain other_flat sidewalk parking other-ground manmade sign traffic-sign traffic-light curb walkable lane-marker".split()
)


def family(c):
    if c in {"person", "pedestrian"}:
        return "person"
    if c in {"bicyclist", "motorcyclist"}:
        return "rider"
    if c in {"bicycle", "motorcycle"}:
        return "cycle"
    return "vehicle"


def direction(a, b):
    if a == b:
        return "correct"
    if a in ACT:
        return "internal" if b in ACT else "road" if b in ROAD else "background"
    if b in ACT:
        return "ghost"
    if a in SOLID and b in ROAD:
        return "clear"
    if a in ROAD and b in SOLID:
        return "block"
    return "other"


def exposed(v, width=2):
    return (
        v["lost"] * 2 > v["points"]
        and v["points"] >= 10
        and 0 < v["x"] <= 30
        and abs(v["y"]) <= width
        and v["ego"] == "driving"
        and v["closing"] is not None
        and v["closing"] >= 0.5
        and v["quality"] in ("box", "median", "estimated_id")
    )


def longest(rows, check):
    span = -1
    for yes, part in groupby(rows, check):
        if yes:
            sub = list(part)
            span = max(span, sub[-1]["time"] - sub[0]["time"])
    return span


def rank(rows):
    span = longest(rows, exposed)
    p = (
        0
        if span >= 0.5
        else 1
        if any(v["lost"] * 2 > v["points"] for v in rows)
        else 2
        if any(v["lost"] or v["cross"] for v in rows)
        else 3
    )
    return p, span


def events(run, cat, names, gap):
    for part in segments((v for v in run if v["hits"] * 2 <= v["points"]), gap):
        p, span = rank(part)
        a, b = part[0], part[-1]
        support = longest(
            part, lambda v: v["lost"] * 2 > v["points"] and v["points"] >= 10
        )
        wider = longest(part, lambda v: exposed(v, 3))
        narrower = longest(part, lambda v: exposed(v, 1.5))
        focus = max(
            (v for v in part if p != 0 or exposed(v)),
            key=lambda v: (
                v["lost"] / v["points"],
                1 - v["hits"] / v["points"],
                v["points"],
            ),
        )
        hist = np.sum([v["hist"] for v in part], axis=0)
        hits = int(hist[a["cls"]])
        hist[a["cls"]] = 0
        top = "/".join(names[i] for i in np.flatnonzero(hist == hist.max()))
        yield dict(
            priority="P" + str(p),
            scene=a["scene"],
            category=cat,
            uid=a["uid"],
            first=a["n"],
            last=b["n"],
            frames=len(part),
            seconds=b["time"] - a["time"],
            sustained_s=support if support >= 0 else None,
            width3_s=wider if wider >= 0 else None,
            width15_s=narrower if narrower >= 0 else None,
            exposure_s=span if span >= 0 else None,
            points=hits + int(hist.sum()),
            errors=int(hist.sum()),
            other_family=sum(v["cross"] for v in part),
            to_env=sum(v["lost"] for v in part),
            to_road=sum(v["road"] for v in part),
            main=top,
            main_count=int(hist.max()),
            focus=focus["n"],
            focus_gt=focus["points"],
            focus_errors=focus["points"] - focus["hits"],
            focus_env=focus["lost"],
            focus_x=focus["x"],
            focus_y=focus["y"],
            focus_speed=focus["speed"],
            focus_closing=focus["closing"],
            quality=focus["quality"],
            ego=focus["ego"],
        )


def compute(spec, progress=None):
    ds, m = spec["dataset"], spec["model"]
    with catalog.opened(ds, m, spec["revision"]) as (db, meta):
        with report.report(spec) as r:
            names = r.names
            verify(names == meta["names"])
            verify(set(names) <= ACT | ROAD | SOLID | ENV)
            k = len(names)
            mat = r.matrix.copy()
            data = dict(
                ds=ds,
                revision=spec["revision"],
                model=m,
                frames=r.info["expected"],
                ok=r.info["coverage"]["ok"],
                points=int(mat.sum()),
                actors=int(sum(mat[i].sum() for i, c in enumerate(names) if c in ACT)),
                errors=int(mat.sum() - mat.trace()),
                groups={},
                slices={},
                stats={},
                spec=spec,
                version=VERSION,
            )
        counts = Counter()
        cube = np.zeros((7, k, k), np.int64)
        peak = np.zeros_like(mat)
        hits = np.zeros_like(mat)
        near_frames = np.zeros_like(mat)
        front = np.zeros_like(mat)
        mass = np.zeros_like(mat)
        pins = []
        loc = {}
        scenes = set()
        for s, n, t, status, size, buf, _, _ in report.frame_source(db, spec):
            if status != "ok":
                continue
            scenes.add(s)
            slices = catalog.array(buf, -1, k, k)
            h = slices[:7]
            front += slices[7]
            near = h[:3].sum(0)
            near_frames += near > 0
            mass += near >= 10
            for i, j in zip(*np.where(near >= 10)):
                kind = direction(names[i], names[j])
                if kind in ("ghost", "clear", "block"):
                    pins.append(
                        dict(
                            scene=s,
                            frame=n,
                            gt=names[i],
                            pred=names[j],
                            group=kind,
                            within30=int(near[i, j]),
                            points_gt=int(near[i].sum()),
                        )
                    )
            cube += h
            wide = h.sum(0)
            hits += wide > 0
            for i, j in zip(*np.where(wide > peak)):
                loc[i, j] = [s, n]
            np.maximum(wide, peak, out=peak)
        verify(np.array_equal(cube.sum(0), mat))
        data["scenes"] = len(scenes)
        pairs = []
        for i, a in enumerate(names):
            for j, b in enumerate(names):
                key = direction(a, b)
                counts[key] += int(mat[i, j])
                if not mat[i, j]:
                    continue
                s, n = loc[i, j]
                pairs.append(
                    dict(
                        gt=a,
                        pred=b,
                        group=key,
                        count=int(mat[i, j]),
                        gt_total=int(mat[i].sum()),
                        affected_frames=int(hits[i, j]),
                        near_frames=int(near_frames[i, j]),
                        near10=int(mass[i, j]),
                        front=int(front[i, j]),
                        peak=int(peak[i, j]),
                        scene=s,
                        frame=n,
                        **{str(z): int(h[i, j]) for z, h in zip(catalog.GROUPS, cube)},
                    )
                )
        data["groups"] = dict(counts)
        pairs.sort(key=lambda x: -x["count"])
        data["flows"] = pairs
        data["pins"] = sorted(pins, key=lambda x: -x["within30"])
        verify(sum(counts.values()) == data["points"])
        env = [i for i, a in enumerate(names) if a not in ACT]
        rd = next(i for i, a in enumerate(names) if a in ROAD)
        seen = np.zeros_like(mat)
        ev = []
        bins = {}
        for cat in motion.categories(ds):
            obs = Counter()
            cross = [
                i for i, a in enumerate(names) if a in ACT and family(a) != family(cat)
            ]
            if progress:
                progress(cat)
            for run in motion.load_runs(db, meta, spec, motion.Query(cat)):
                for v in run:
                    h = v["hist"]
                    verify(int(h.sum()) == v["points"] and v["hits"] == h[v["cls"]])
                    seen[v["cls"]] += h
                    v["lost"] = int(h[env].sum())
                    v["cross"] = int(h[cross].sum())
                    v["road"] = int(h[rd])
                    miss = v["lost"] * 2 > v["points"]
                    obs.update(
                        dict(
                            observations=1,
                            major=int(miss),
                            unknown=int(v["speed"] is None),
                            points=v["points"],
                            lost=v["lost"],
                        )
                    )
                    dist = "near" if v["distance"] < 30 else "far"
                    den = "sparse" if v["points"] < 10 else "dense"
                    for axis, val in [
                        ("joint", dist + "-" + den),
                        (
                            "range",
                            "0-10"
                            if v["distance"] < 10
                            else "10-30"
                            if v["distance"] < 30
                            else "30+",
                        ),
                        ("motion", v["state"]),
                        (
                            "density",
                            "1-9"
                            if v["points"] < 10
                            else "10-49"
                            if v["points"] < 50
                            else "50+",
                        ),
                        (
                            "location",
                            "front"
                            if 0 < v["x"] <= 30 and abs(v["y"]) <= 2
                            else "outside",
                        ),
                    ]:
                        bins.setdefault((cat, axis, val), Counter()).update(
                            dict(
                                total=1,
                                major=int(miss),
                                points=v["points"],
                                lost=v["lost"],
                            )
                        )
                ev.extend(events(run, cat, names, max_gap(ds)))
            data["stats"][cat] = dict(obs)
        verify(np.all(seen <= mat))
        data["associated"] = int(seen.sum())
        data["linked_env"] = int(seen[:, env].sum())
        data["slices"] = [
            dict(category=c, axis=a, band=b, **x) for (c, a, b), x in bins.items()
        ]

        ev.sort(
            key=lambda r: (
                r["priority"],
                -(r["sustained_s"] or 0),
                -r["seconds"],
                -r["to_env"],
                -r["errors"],
            )
        )
        data["events"] = ev
        data["tiers"] = dict(Counter(e["priority"] for e in ev))
        data["sensitivity"] = [
            sum((e["exposure_s"] or 0) >= s for e in ev) for s in (0.3, 0.5, 1.0)
        ]
        return digest(data)


def batch(x):
    return float(x["sustained_s"] or 0) >= 0.5


def uid(x):
    return x["scene"], x["category"], x["uid"]


def digest(d):
    events = d["events"]
    static = d["pins"]
    sustained = [x for x in events if batch(x)]
    ped = [x for x in sustained if x["category"] in ("person", "pedestrian")]

    def summary(rows):
        return dict(
            events=len(rows),
            ids=len(set(map(uid, rows))),
            scenes=len(set(x["scene"] for x in rows)),
            errors=sum(int(x["errors"]) for x in rows),
            to_env=sum(int(x["to_env"]) for x in rows),
            all_points=sum(int(x["points"]) for x in rows),
            top_id=max(Counter(map(uid, rows)).values(), default=0),
        )

    d["total"] = summary(events)
    d["sustained"] = summary(sustained)
    d["ped"] = summary(ped)
    d["duration"] = [
        sum(float(e["sustained_s"] or 0) >= t for e in events) for t in (0.3, 0.5, 1.0)
    ]
    d["width"] = [
        sum(float(e[k] or 0) >= 0.5 for e in events)
        for k in ("width15_s", "exposure_s", "width3_s")
    ]
    d["static"] = {}
    for g in ("ghost", "clear", "block"):
        a = [x for x in static if x["group"] == g]
        d["static"][g] = dict(
            frames=len({(v["scene"], v["frame"]) for v in a}),
            scenes=len({v["scene"] for v in a}),
        )
    groups = defaultdict(list)
    for v in sustained:
        groups[v["category"], v["main"]].append(v)
    rows = []
    for (a, b), group in groups.items():
        rep = max(group, key=lambda e: (float(e["sustained_s"]), int(e["to_env"])))
        rows.append(
            dict(
                category=a,
                main=b,
                **summary(group),
                sample_scene=rep["scene"],
                sample_id=rep["uid"],
                sample_frame=rep["focus"],
            )
        )
    rows.sort(key=lambda x: (-x["ids"], -x["events"]))
    d["top"] = rows[:4]
    d["who"] = Counter(x["category"] for x in sustained).most_common(5)
    d["dest"] = Counter(x["main"] for x in sustained).most_common(5)
    d["p1single"] = sum(
        x["priority"] == "P1" and x["first"] == x["last"] for x in events
    )
    d["p1few"] = sum(x["priority"] == "P1" and int(x["focus_gt"]) < 10 for x in events)
    d["joint"] = {
        x["band"]: x
        for x in d["slices"]
        if x["category"] in ("person", "pedestrian") and x["axis"] == "joint"
    }

    d["topics"] = rows
    return d


def key(spec):
    return hashlib.sha256(
        json.dumps([VERSION, spec], sort_keys=True).encode()
    ).hexdigest()


def analyze(spec, progress=None):
    """Only cache complete validation receipts. Recheck access even on cache hits."""
    ds = spec["dataset"]
    require_access(ds)
    with catalog.opened(ds, spec["model"], spec["revision"]):
        pass
    if spec.get("scene") or spec.get("clips") or spec.get("start") is not None:
        return compute(spec, progress)
    path = report.report_path(spec).with_suffix(".impact.json.gz")
    if path.exists():
        try:
            with gzip.open(path, "rt", encoding="utf-8") as f:
                d = json.load(f)
            if d.get("spec") == spec and d.get("version") == VERSION:
                return d
        except (OSError, EOFError, ValueError):
            pass
    d = compute(spec, progress)
    try:
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
            name = f.name
        try:
            with gzip.open(name, "wt", encoding="utf-8", compresslevel=2) as f:
                json.dump(d, f, ensure_ascii=False, allow_nan=False)
            os.replace(name, path)
        finally:
            if os.path.exists(name):
                os.unlink(name)
    except OSError:
        pass
    return d


def current(s, progress=None):
    spec = s["spec"]
    require_access(spec["dataset"])
    d = s.get("impact_result")
    if not d or d.get("spec") != spec or d.get("version") != VERSION:
        d = analyze(spec, progress)
        s["impact_result"] = d
        s.pop("impact_file", None)
    return d
