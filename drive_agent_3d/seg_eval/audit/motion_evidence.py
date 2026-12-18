"""Materialize a bounded window from verified scans; analysis always uses original rows."""

import base64
import numpy as np
from .catalog import aligned, indices, opened
from .conditions import _pose
from .motion import Query, load_runs, lifecycle, percent, require_access


def spatial(points, ok):
    """Object slices in current ego axes. Depth is radial distance, not box orientation."""
    groups = {}

    def split(name, mask):
        n = int(mask.sum())
        hits = int((mask & ok).sum())
        groups[name] = dict(gt=n, hits=hits, missed=n - hits, recall=percent(hits, n))

    z = points[:, 2]
    height = float(np.ptp(z))
    cut = np.digitize(z, z.min() + np.array([1, 2]) * height / 3)
    for i, key in enumerate(("bottom", "middle", "top")):
        split(key, cut == i if height > 0 else np.full(len(z), i == 1))
    for key, other, axis in (
        ("near", "far", np.linalg.norm(points[:, :2], axis=1)),
        ("left", "right", points[:, 1]),
    ):
        one = axis <= np.median(axis) if key == "near" else axis >= np.median(axis)
        split(key, one)
        split(other, ~one)
    shift = (
        float(np.linalg.norm(points[ok].mean(axis=0) - points.mean(axis=0)))
        if ok.any()
        else None
    )
    return dict(parts=groups, centroid_shift_m=shift, height_m=height)


def project(run, pose):
    # A gap has no implied constant-velocity extrapolation.
    return [
        (
            None
            if pose is None or r["world"] is None
            else ((r["world"] - pose[:3, 3]) @ pose[:3, :3])[:2].round(4).tolist()
        )
        for r in run
    ]


def compact(pts):
    # Shared cm precision on the wire. Adaptive scale prevents clipping distant returns.
    step = max(0.01, float(np.max(np.abs(pts), initial=0)) / 32766)
    return dict(
        step=step,
        xyz=base64.b64encode(np.rint(pts / step).astype("<i2").tobytes()).decode(),
    )


def packet(db, meta, model, v, run):
    scene, n, c = v["scene"], v["n"], v["cls"]
    _, xyz, gt, pred, ego, world = aligned(db, meta, model, scene, n)
    ix = indices(db, scene, n, c, v["uid"])
    if (
        len(ix) != v["points"]
        or not (gt[ix] == c).all()
        or not np.array_equal(
            np.bincount(pred[ix], minlength=len(meta["names"])), v["hist"]
        )
    ):
        raise ValueError("实例与原始扫描不一致 / Instance scan mismatch")
    pts = xyz @ ego[:3, :3].T + ego[:3, 3]
    mask = np.isfinite(pts).all(axis=1)
    if not mask[ix].all():
        raise ValueError("Invalid instance coordinates")
    mask[ix] = False
    pose = _pose(ego.tobytes(), world.tobytes())
    trajectory = project(run, pose)
    target = pts[ix]
    ok = pred[ix] == c
    errors = sorted(
        [(meta["names"][i], int(x)) for i, x in enumerate(v["hist"]) if i != c and x],
        key=lambda p: -p[1],
    )
    return dict(
        n=n,
        background=compact(pts[mask]),
        target=compact(target),
        pred=pred[ix].astype(int).tolist(),
        original=len(pts),
        center=np.median(target, axis=0).tolist(),
        trail=trajectory,
        errors=errors,
        **spatial(target, ok)
    )


def recovery(run, low, stable):
    rows = []
    for i, v in enumerate(run):
        if "occlusion" not in v["tags"]:
            continue
        stop = next(
            (j for j in range(i + 1, len(run)) if "occlusion" in run[j]["tags"]),
            len(run),
        )
        restored = next(
            (j for j in range(i + 1, stop) if "reappear" in run[j]["tags"]), None
        )
        life = (
            lifecycle(run[restored:stop], low, stable) if restored is not None else {}
        )
        rows.append(
            dict(
                drop=v["n"],
                before=run[i - 1]["points"],
                after=v["points"],
                restored=None if restored is None else run[restored]["n"],
                stable=life.get("stable_frame"),
                delay_after_restore_s=life.get("stable_delay_s"),
            )
        )
    return rows


def evidence(out, e, n=None, radius=4, *, forward=False):
    spec = out["spec"]
    ds, m = spec["dataset"], spec["model"]
    require_access(ds)
    q = Query(**out["query"])
    q.validate(ds)
    low = spec["rules"]["low"]
    n = e["focus"] if n is None else n
    with opened(ds, m, spec["revision"]) as (db, meta):
        run = next(load_runs(db, meta, spec, q, only=e), None)
        if (
            not run
            or (run[0]["n"], run[-1]["n"]) != (e["run_start"], e["run_end"])
            or not run[0]["n"] <= n <= run[-1]["n"]
        ):
            raise ValueError("轨迹范围已变化，请重新筛选 / Re-select the track")
        # During continuous playback the previous window already covered history.
        start = (
            n - run[0]["n"]
            if forward
            else max(0, min(len(run) - 2 * radius - 1, n - run[0]["n"] - radius))
        )
        rows = [
            {
                **{
                    key: v[key]
                    for key in (
                        "n",
                        "time",
                        "x",
                        "y",
                        "distance",
                        "speed",
                        "state",
                        "quality",
                        "closing",
                        "longitudinal",
                        "lateral",
                        "points",
                        "hits",
                        "recall",
                        "ego",
                    )
                },
                "tags": sorted(v["tags"]),
            }
            for v in run
        ]
        return dict(
            rows=rows,
            life=lifecycle(run, low, q.stable),
            recovery=recovery(run, low, q.stable),
            frames=[
                packet(db, meta, m, v, run) for v in run[start : start + 2 * radius + 1]
            ],
            names=meta["names"],
            low=low,
            cls=e["cls"],
            focus=e["focus"],
            current=n,
        )
