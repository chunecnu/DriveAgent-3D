"""Paired census, independent of stored cases. Raw point arrays live for one scan only."""

from collections import Counter, defaultdict
from contextlib import contextmanager, nullcontext
from threading import Lock
import numpy as np
from . import catalog
from .report import scope
from .events import Rules
from ..study import comparisons, study
from ..index import unpack
from ..metrics import evaluate, transitions
from ..temporal import max_gap

_BUSY = Lock()


@contextmanager
def _job():
    if not _BUSY.acquire(blocking=False):
        raise ValueError("回归任务执行中，请稍后重试 / Regression already running")
    try:
        yield
    finally:
        _BUSY.release()


def _inventory(db, spec, model):
    where, args = scope(spec)
    return {
        (r["scene"], r["n"]): r
        for r in db.execute(
            """
        SELECT f.scene,f.n,f.stamp,f.token,f.signature,m.status,m.pred_hash
        FROM frames f LEFT JOIN metrics m ON f.scene=m.scene AND f.n=m.n AND m.model=?
        WHERE 1=1 """
            + where,
            (model, *args),
        )
    }


def _components(track, rows, threshold):
    # Only overlapping intervals on the same track can represent the same failure.
    intervals = []
    for side in (0, 1):
        start = None
        for j, v in enumerate(rows):
            if v[side + 2] * 100 < threshold * v[1]:
                if start is None:
                    start = j
            elif start is not None:
                intervals.append((start, j - 1, side))
                start = None
        if start is not None:
            intervals.append((start, len(rows) - 1, side))
    groups = []
    for start, end, side in sorted(intervals):
        if not groups or start > groups[-1][1]:
            groups.append([start, end, [], []])
        g = groups[-1]
        g[1] = max(end, g[1])
        g[side + 2].append((rows[start][0], rows[end][0]))
    for start, end, a, b in groups:
        if not a:
            label = "new"
        elif not b:
            label = "resolved"
        elif len(a) > 1 and len(b) > 1:
            label = "restructured"
        elif len(a) > 1:
            label = "merged"
        elif len(b) > 1:
            label = "split"
        else:
            label = "persistent"
        part = rows[start : end + 1]
        gt = sum(v[1] for v in part)
        x, y = (gt - sum(v[j] for v in part) for j in (2, 3))
        col = 3 if b else 2
        focus = min(part, key=lambda v: (v[col] / v[1], v[col] - v[1], v[0]))[0]
        yield dict(
            scene=track[0],
            cls=track[1],
            uid=track[2],
            first=part[0][0],
            last=part[-1][0],
            focus=focus,
            status=label,
            reference_intervals=a,
            candidate_intervals=b,
            gt=gt,
            old_fn=x,
            new_fn=y,
            net_new=y - x,
        )


def _bootstrap(units):
    # Paired resampling of whole scenes, or contiguous 100-scan blocks on KITTI.
    # Use identical classes in each pair and identical weights on each side.
    x = np.asarray(list(units.values()), dtype=float)
    if len(x) < 5:
        return None
    rng = np.random.default_rng(2026)
    weights = rng.multinomial(len(x), np.full(len(x), 1 / len(x)), size=1000)
    tp, union = np.moveaxis(np.tensordot(weights, x, axes=1), 2, 0)
    shared = (union > 0).all(1)
    iou = np.divide(tp, union, out=np.zeros_like(tp), where=union > 0)
    usable = shared.sum(1) > 0
    delta = ((iou[:, 1] - iou[:, 0]) * shared).sum(1)[usable] * 100 / shared.sum(1)[usable]
    return np.percentile(delta, [2.5, 97.5]).tolist() if len(delta) else None


def _counts(cube):
    idx = np.arange(len(cube))
    stable = int(cube[idx, idx, idx].sum())
    corrected = int(cube[idx, :, idx].sum()) - stable
    new = int(cube[idx, idx, :].sum()) - stable
    both = int(cube.sum()) - stable - new - corrected
    return dict(
        stable=stable,
        corrected=corrected,
        new=new,
        both_wrong=both,
        changed_wrong=both - int(cube[:, idx, idx].sum()) + stable,
        net_new=new - corrected,
    )


def _indexed(pair, db, key, record, models, k):
    # Paired snapshots include exact native-point transitions. Cross-check both
    # class matrices against the active single-model archives before reuse.
    row = pair.db.execute("SELECT * FROM frames WHERE scene=? AND n=?", key).fetchone()
    if (
        not row
        or row["status"] != "ok"
        or row["token"] != record["token"]
        or row["stamp"] != record["stamp"]
    ):
        raise ValueError("Rebuild paired index or verify raw scans")
    ids, counts = unpack(row["hist"]).T
    hist = (
        np.bincount(ids % (k**3), weights=counts, minlength=k**3).astype(np.int64).reshape(k, k, k)
    )
    if pair.reverse:
        hist = hist.swapaxes(1, 2)
    for side, model in enumerate(models):
        buf = db.execute(
            "SELECT hist FROM metrics WHERE model=? AND scene=? AND n=?", (model, *key)
        ).fetchone()[0]
        if not np.array_equal(catalog.array(buf, -1, k, k)[:7].sum(0), hist.sum(2 - side)):
            raise ValueError("Paired index disagrees with archive. Verify raw scans.")
    return hist


def _object_rows(db, key, t, p, q, rules, cols, k):
    for cls, uid, buf, x, y, size, blob in db.execute(
        "SELECT cls,id,ix,x,y,size,hist FROM objects INDEXED BY scan_objects WHERE scene=? AND n=?",
        key,
    ):
        d = (x * x + y * y) ** 0.5
        if (
            size < rules.min_points
            or (rules.front_only and x <= 0)
            or (rules.min_distance and d < rules.min_distance)
            or (rules.max_distance and d >= rules.max_distance)
            or (rules.half_width and abs(y) > rules.half_width)
        ):
            continue
        if t is None:
            hist = catalog.array(blob, -1, k)
            yield (
                (key[0], cls, uid),
                (key[1], size, int(hist[cols[0], cls]), int(hist[cols[1], cls])),
            )
            continue
        idx = np.cumsum(catalog.array(buf, -1))
        if len(idx) != size or not np.all(t[idx] == cls):
            raise ValueError("Invalid reference object membership")
        yield (
            (key[0], cls, uid),
            (
                key[1],
                size,
                int(np.count_nonzero(p[idx] == cls)),
                int(np.count_nonzero(q[idx] == cls)),
            ),
        )


def compare(spec, candidate, progress=None, *, verify_raw=False):
    ds, model = spec["dataset"], spec["model"]
    if model == candidate:
        raise ValueError("请选择两个不同版本 / Choose distinct archives")
    models = (model, candidate)
    indexed = not verify_raw and models in comparisons(ds)
    with (
        _job(),
        catalog.opened(ds, model, spec["revision"]) as (db, meta),
        catalog.opened(ds, candidate) as (other, m),
        study(ds, models) if indexed else nullcontext() as pair,
    ):
        if meta["revision"] != m["revision"] or candidate not in meta["models"]:
            pair = None
        cols = [meta["models"].index(mdl) for mdl in models] if pair else None
        names = meta["names"]
        k = len(names)
        custom = catalog.manifest(ds, m["folder"]) if m.get("folder") else None
        a, b = _inventory(db, spec, model), _inventory(other, spec, candidate)
        keys = sorted(a.keys() | b.keys())
        if not keys:
            raise ValueError("Empty scope")
        cube = np.zeros((k, k, k), dtype=np.int64)
        rules = Rules(**spec["rules"])
        frames, events, missing = [], [], []
        units = defaultdict(lambda: np.zeros((2, 2, k), dtype=np.int64))
        active = {}
        gap = max_gap(ds)
        for j, key in enumerate(keys):
            if progress and j % 50 == 0:
                progress(j, len(keys))
            scene, n = key
            statuses = [z[key]["status"] if key in z else "absent" for z in (a, b)]
            if statuses != ["ok", "ok"]:
                missing.append(dict(scene=scene, n=n, reference=statuses[0], candidate=statuses[1]))
                continue
            if any(a[key][x] != b[key][x] for x in ("token", "stamp", "signature")):
                raise ValueError(f"Scan/GT mismatch · {scene} / {n}")
            if pair:
                hist = _indexed(pair, db, key, a[key], models, k)
                t = p = q = None
            else:
                frame, xyz, t, p, _, _ = catalog.aligned(db, meta, model, *key)
                q = catalog.prediction(ds, frame, candidate, xyz, custom)
                if catalog.hash_arrays(q) != b[key]["pred_hash"]:
                    raise ValueError(f"Candidate changed · {scene} / {n}")
                code = (t.astype(np.int32) * k + p) * k + q
                hist = np.bincount(code[t >= 0], minlength=k**3).reshape(cube.shape)
            cube += hist
            frames.append(dict(scene=scene, n=n, points=int(hist.sum()), **_counts(hist)))
            unit = (scene, n // 100 if ds == "semantickitti" else 0)
            for side, h in enumerate((hist.sum(2), hist.sum(1))):
                units[unit][side, 0] += h.diagonal()
                units[unit][side, 1] += h.sum(0) + h.sum(1) - h.diagonal()
            stamp = a[key]["stamp"]
            current = {}
            for track, v in _object_rows(db, key, t, p, q, rules, cols, k):
                last, run = active.pop(track, (None, []))
                if run and (run[-1][0] + 1 != n or not 0 < stamp - last <= gap):
                    events.extend(_components(track, run, rules.low))
                    run = []
                run.append(v)
                current[track] = stamp, run
            for track, (_, run) in active.items():
                events.extend(_components(track, run, rules.low))
            active = current
        for track, (_, run) in active.items():
            events.extend(_components(track, run, rules.low))
        if progress:
            progress(len(keys), len(keys))
        result = evaluate(cube, names)
        for i, row in enumerate(result["rows"]):
            persistent_fp = int(cube[:, i, i].sum() - cube[i, i, i])
            row.update(
                fp_stable=persistent_fp,
                fp_fixed=row["a"]["fp"] - persistent_fp,
                fp_new=row["b"]["fp"] - persistent_fp,
            )
        shared = [r["delta"]["iou"] for r in result["rows"] if r["delta"]["iou"] is not None]
        result.update(_counts(cube))
        return dict(
            **result,
            paired_revision=pair.meta["revision"] if pair else None,
            spec=spec,
            candidate=candidate,
            candidate_revision=m["revision"],
            matched=len(frames),
            expected=len(keys),
            missing=missing,
            complete=not missing,
            frames=sorted(frames, key=lambda f: -f["net_new"]),
            events=sorted(events, key=lambda e: -e["net_new"]),
            event_counts=dict(Counter(e["status"] for e in events)),
            threshold=rules.low,
            units=len(units),
            unit="100 scans" if ds == "semantickitti" else "scene",
            common_delta_miou=float(np.mean(shared)) if shared else None,
            paired_ci95=_bootstrap(units),
            transitions=transitions(cube, names),
        )


def replay(change, case, data):
    """Use reference ownership on both sides even if candidate IDs differ."""
    from .review import region

    spec = change["reference_spec"]
    f, _, t, p = data[:4]
    with catalog.opened(spec["dataset"], spec["model"], spec["revision"]) as (db, meta):
        ref = catalog.aligned(db, meta, spec["model"], f.scene, f.n)
        if (
            ref[0].token != f.token
            or not np.array_equal(ref[1], data[1])
            or not np.array_equal(t, ref[2])
        ):
            raise ValueError("Replay alignment mismatch")
        area = region(db, meta, case, ref) if case["kind"] == "object" else t >= 0
        old = area & (ref[3] != t)
        new = area & (p != t)
        return area, (old & ~new, new & ~old, old & new)
