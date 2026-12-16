"""Inspect and freeze exact native row selections. No inference or access to network weights."""

import hashlib
import io
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile
from zipfile import BadZipFile, ZipFile, ZIP_DEFLATED
import zlib
import numpy as np
from .catalog import ROOT, THINGS, aligned, opened, indices, grid_indices, hash_arrays
from .report import summary
from ..study import require_access
from ..evidence import boundary_mask, camera_views, projection
from ...public_site import public_site

SAVED = ROOT / "cases" / "validation"


def footprint(xyz, wrong, seed):
    grid = np.floor(xyz[:, :2]).astype(np.int64)
    cells = set(map(tuple, grid[wrong].tolist()))
    keep = set()
    queue = [seed]
    while queue:
        p = queue.pop()
        if p in cells:
            cells.remove(p)
            keep.add(p)
            x, y = p
            queue.extend(((x + 1, y), (x - 1, y), (x, y - 1), (x, y + 1)))
    if not keep:
        return np.zeros(len(xyz), bool)
    v = np.asarray(list(keep), dtype="<i8")
    return np.isin(grid[:, 0] * (1 << 32) + grid[:, 1], v[:, 0] * (1 << 32) + v[:, 1], kind="sort")


def region(db, meta, case, data):
    frame, xyz, t, p, ego, world = data
    k = case["cls"]
    kind = case["kind"]
    uid = case["uid"]
    valid = t >= 0
    if kind == "object":
        area = np.zeros(len(t), bool)
        area[indices(db, frame.scene, frame.n, k, uid)] = True
        if not np.all(t[area] == k):
            raise ValueError("Instance annotation changed")
    elif kind == "fp":
        area = valid & (t != k)
    elif kind == "cell":
        xy = grid_indices(xyz, world)
        things = np.asarray([c in THINGS[meta["dataset"]] for c in meta["names"]])
        area = valid & ~things[t] & (xy == list(map(int, uid.split(",")))).all(1)
    elif kind == "area":
        area = (t == k) & footprint(xyz, (t == k) & (p != k), tuple(map(int, uid.split(","))))
    elif kind in ("edge", "interior"):
        edge = boundary_mask(xyz, t, k, 0.2)
        area = (t == k) & (edge if kind == "edge" else ~edge)
    else:
        area = t == k
    if case.get("group") and kind in ("slice", "pair", "fp"):
        area &= point_slice(xyz, ego, case["group"])
    return area


def bad(case, area, p):
    if case["kind"] in ("fp", "cell"):
        return area & (p == case["cls"])
    if case["kind"] == "pair":
        return area & (p == case["major"])
    return area & (p != case["cls"])


def point_slice(xyz, ego, group):
    from .catalog import GROUPS
    from ..metrics import EDGES

    if not group:
        return np.ones(len(xyz), bool)
    i = GROUPS.index(group)
    if i < 7:
        return np.searchsorted(EDGES, np.linalg.norm(xyz.astype(float), axis=1), side="right") == i
    x, y, z = (xyz @ ego[:3, :3].T + ego[:3, 3]).T
    if i < 11:
        return np.where(abs(x) >= abs(y), np.where(x >= 0, 0, 2), np.where(y >= 0, 1, 3)) == i - 7
    return np.searchsorted([-1, 0, 2], z, side="right") == i - 11


def view_data(db, meta, model, case, n):
    data = aligned(db, meta, model, case["scene"], n)
    f, xyz, t, p, ego, world = data
    area = region(db, meta, case, data)
    errors = bad(case, area, p)
    return data, area, errors


def exact_roi(t, p, names, selected):
    mask = np.asarray(selected, dtype=bool)
    if mask.shape != t.shape:
        raise ValueError("ROI from another scan.")
    use = mask & (t >= 0)
    k = len(names)
    h = np.bincount(t[use].astype(int) * k + p[use], minlength=k * k).reshape(k, k)
    return summary(h, names)


def replay_interval(db, model, case, pad=2, focus=None, window=9):
    a, b = case["first"], case["last"]
    center = case["focus"] if focus is None else int(focus)
    if not 0 <= pad <= 50 or not 1 <= window <= 25 or not a - pad <= center <= b + pad:
        raise ValueError("Invalid replay interval.")
    lo, hi = a - pad, b + pad
    if case.get("event_id") or case.get("diagnostic") in ("regression", "regression_frame"):
        lo, hi = max(lo, case["context_first"]), min(hi, case["context_last"])
    available = dict(
        db.execute(
            "SELECT n,status FROM metrics WHERE model=? AND scene=? AND n BETWEEN ? AND ?",
            (model, case["scene"], lo, hi),
        )
    )
    if available.get(center) != "ok":
        raise ValueError("Selected scan missing.")
    left = right = center
    while available.get(left - 1) == "ok":
        left -= 1
    while available.get(right + 1) == "ok":
        right += 1
    start = max(left, min(right - window + 1, center - window // 2))
    return list(range(start, min(right + 1, start + window))), center, left, right


def camera_images(ds, frame, xyz, errors, *, with_original=False):
    if public_site():
        return []
    if ds == "nuscenes":
        return camera_views(frame, xyz[errors], with_original=with_original)
    if ds != "semantickitti":
        return []
    from PIL import Image, ImageDraw

    path = frame.root / "image_2" / f"{frame.n:06}.png"
    if not path.exists():
        return []
    with Image.open(path) as im:
        img = im.convert("RGB")
    mat = dict(
        s.split(":", 1) for s in (frame.root / "calib.txt").read_text().splitlines() if ":" in s
    )
    P, Tr = (np.fromstring(mat[a], sep=" ").reshape(3, 4) for a in ["P2", "Tr"])
    uv = projection(xyz[errors], P @ np.vstack((Tr, [0, 0, 0, 1])), *img.size)
    original = (img.copy(),) if with_original else ()
    draw = ImageDraw.Draw(img)
    for x, y in uv:
        draw.ellipse((x - 2, y - 2, x + 2, y + 2), fill="#ff513e")
    return [("image_2", len(uv), 0.0, img, *original)]


def case_key(spec, case):
    return hashlib.sha256(json.dumps([spec, case], sort_keys=True).encode()).hexdigest()[:20]


SEGMENT_SIZE = 200
SESSION_CASES = 50
SESSION_BYTES = 64 * 1024**2
FULL = "浏览器会话的案例存储已满 / Session case storage full."


def session_hint(private, case, en):
    n, size = len(private), sum(map(len, private.values())) / 1024**2
    count = (case["last"] - case["first"]) // SEGMENT_SIZE + 1
    if en:
        base = f"Browser session · {n}/{SESSION_CASES} cases · {size:.1f}/{SESSION_BYTES // 1024**2} MiB"
        return base + (f" · {count} segments saved as one case" if count > 1 else "")
    base = f"浏览器会话 · 已存 {n}/{SESSION_CASES} 例 · {size:.1f}/{SESSION_BYTES // 1024**2} MiB"
    return base + (f" · 将自动分 {count} 段，合为一例复测" if count > 1 else "")


def _save_stream(spec, case, note, stream, filters, cursor, *, budget=None):
    length = case["last"] - case["first"] + 1
    if length < 1:
        raise ValueError("Invalid frame interval.")
    chunk = SEGMENT_SIZE if budget is not None else length
    split = length > chunk
    records = []
    with (
        opened(spec["dataset"], spec["model"], spec["revision"]) as (db, meta),
        ZipFile(stream, "w", compression=ZIP_DEFLATED) as z,
    ):
        # One atomic archive per parent. Separate numbered members let us read
        # a single mask without decompressing a segment or merging child cases.
        parts = []
        for first in range(case["first"], case["last"] + 1, chunk):
            last = min(first + chunk - 1, case["last"])
            prefix = f"part-{len(parts):04d}/" if split else ""
            begin = len(records)
            for n in range(first, last + 1):
                data, area, errors = view_data(db, meta, spec["model"], case, n)
                f, xyz, t, p, ego, world = data
                if not area.any():
                    raise ValueError("No annotated points in saved region.")
                # Store the complete tested region including former correct points.
                if case["kind"] == "pair":
                    # Only previously correct points can become new errors.
                    area = area & (errors | (p == case["cls"]))
                packed = np.packbits(np.stack((area, errors)), axis=1)
                z.writestr(prefix + f"{n}.bin", packed.tobytes())
                records.append(
                    dict(
                        n=n,
                        token=f.token,
                        points=len(t),
                        hash=hash_arrays(xyz.astype("<f4"), t.astype("i1")),
                    )
                )
                if prefix:
                    records[-1]["member"] = prefix + f"{n}.bin"
                if budget is not None and stream.tell() > budget:
                    raise ValueError(FULL)
            if split:
                parts.append(
                    dict(
                        first=first,
                        last=last,
                        frames=len(records) - begin,
                        parent=case.get("event_id") or case_key(spec, case),
                        prefix=prefix,
                    )
                )
        info = dict(
            key=case_key(spec, case),
            spec=spec,
            case=case,
            note=note[:240],
            records=records,
            filters=filters or {},
            cursor=cursor,
        )
        if parts:
            info["segments"] = parts
        z.writestr("manifest.json", json.dumps(info, ensure_ascii=False))
    return info


def save(spec, case, note="", private=None, *, filters=None, cursor=-1):
    require_access(spec["dataset"])
    if public_site() or private is not None:
        if private is None:
            raise PermissionError("Session storage required")
        key = case_key(spec, case)
        if key not in private and len(private) >= SESSION_CASES:
            raise ValueError(FULL)
        budget = SESSION_BYTES - sum(len(v) for k, v in private.items() if k != key)
        buf = io.BytesIO()
        info = _save_stream(spec, case, note, buf, filters, cursor, budget=budget)
        if buf.tell() > budget:
            raise ValueError(FULL)
        private[info["key"]] = buf.getvalue()
        return info
    SAVED.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=SAVED, delete=False) as f:
        path = Path(f.name)
        try:
            info = _save_stream(spec, case, note, f, filters, cursor)
            f.flush()
            os.replace(path, SAVED / (info["key"] + ".zip"))
            return info
        finally:
            path.unlink(missing_ok=True)


def archive(key, private=None):
    if not isinstance(key, str) or len(key) != 20 or any(c not in "0123456789abcdef" for c in key):
        raise ValueError("Invalid case ID.")
    if private is not None:
        return ZipFile(io.BytesIO(private[key]))
    if public_site():
        raise PermissionError("Workstation cases are private.")
    return ZipFile(SAVED / (key + ".zip"))


def manifest(key, private=None):
    """Validate the index once. Mask contents are checked against each live frame later."""
    from ..sources import TAXONOMY

    try:
        with archive(key, private) as z:
            info = json.loads(z.read("manifest.json"))
        spec, case, records = info["spec"], info["case"], info["records"]
        if (
            info["key"] != key
            or not isinstance(info["note"], str)
            or not all(
                isinstance(spec[k], str) and spec[k] for k in ("model", "revision", "dataset")
            )
            or not isinstance(spec["rules"], dict)
            or type(case["cls"]) is not int
            or not 0 <= case["cls"] < len(TAXONOMY[spec["dataset"]])
            or not isinstance(case["scene"], str)
            or not case["scene"]
            or not case["kind"]
            or any(type(case[k]) is not int for k in ("first", "last", "focus"))
            or not case["first"] <= case["focus"] <= case["last"]
            or not isinstance(records, list)
            or not records
            or len(records) != case["last"] - case["first"] + 1
            or any(
                type(record["n"]) is not int
                or record["n"] != case["first"] + i
                or not isinstance(record.get("member", ""), str)
                or not {"points", "hash", "token"} <= record.keys()
                for i, record in enumerate(records)
            )
        ):
            raise ValueError("Invalid manifest")
        return info
    except PermissionError:
        raise
    except (
        BadZipFile,
        OSError,
        KeyError,
        ValueError,
        TypeError,
        AttributeError,
        RuntimeError,
        EOFError,
        zlib.error,
    ) as exc:
        raise ValueError("案例无法读取 · Unreadable saved case") from exc


def saved(ds, private=None, *, rejected=None):
    require_access(ds)
    ids = private if private is not None else sorted(p.stem for p in SAVED.glob("*.zip"))
    for key in ids:
        try:
            info = manifest(key, private)
        except ValueError:
            if rejected is not None:
                rejected.append(key)
            continue
        if info["spec"]["dataset"] == ds:
            yield info


def saved_comparison(z, record, case, xyz, truth, p):
    size = len(truth)
    if size != record["points"] or record["hash"] != hash_arrays(
        xyz.astype("<f4"), truth.astype("i1")
    ):
        raise ValueError("Point order or GT changed.")
    packed = np.frombuffer(z.read(record.get("member", f"{record['n']}.bin")), np.uint8)
    if len(packed) != 2 * ((size + 7) // 8) or p.shape != truth.shape:
        raise ValueError("Saved mask or prediction length changed.")
    area, old = np.unpackbits(packed.reshape(2, -1), axis=1, count=size).astype(bool)
    if np.any(old & ~area) or np.any(area & (truth < 0)):
        raise ValueError("Invalid saved region.")
    now = area & (p != case["cls"]) if case["kind"] == "pair" else bad(case, area, p)
    return area, (old & ~now, now & ~old, now & old)


def changed(z, record, case, xyz, truth, p):
    return saved_comparison(z, record, case, xyz, truth, p)[1]


def saved_frame(change, case, data, private=None):
    """Read the same immutable region for the viewer and the agent, including pair errors."""
    if change.get("reference_spec"):
        from .regression import replay

        return replay(change, case, data)
    frame, xyz, truth, p = data[:4]
    with archive(change["key"], private) as z:
        info = json.loads(z.read("manifest.json"))
        # Row numbers are local to a report version. Only a detached legacy
        # selection may lose its old row number; the full region must still match.
        expected = info["case"]
        if case["id"] == 0:
            expected = {**expected, "id": 0}
        if expected != case or case["scene"] != frame.scene:
            raise ValueError("Wrong saved case.")
        record = next((v for v in info["records"] if v["n"] == frame.n), None)
        if record is None:
            if case["first"] <= frame.n <= case["last"]:
                raise ValueError("Missing saved frame.")
            return None  # Context frame, outside the measured interval.
        if record["token"] != frame.token:
            raise ValueError("Frame identity changed.")
        return saved_comparison(z, record, case, xyz, truth, p)


def retest(ds, candidate, keys, private=None):
    from .batch import measure

    yield from measure(ds, candidate, keys, private)["rows"]


def frame_addresses(report, source, model):
    """Ordered, usable frame addresses. Independent of case filters and thresholds."""
    clips = report.spec.get("clips") or ()
    by_scene = {name: [] for name, _, _ in clips}
    # A retest may be missing frames present in the original report.
    available = None
    if model != report.spec["model"]:
        available = {
            (row[0], row[1])
            for row in source.execute(
                "SELECT scene,n FROM metrics WHERE model=? AND status='ok'", (model,)
            )
        }
    for scene, n in report.db.execute(
        "SELECT scene,n FROM frame_stats WHERE status='ok' ORDER BY scene,n"
    ):
        if available is None or (scene, n) in available:
            by_scene.setdefault(scene, []).append(n)
    return [(scene, n) for scene, frames in by_scene.items() for n in frames]


def open_frame(state, scene, n, *, resume=False):
    # Keep the original case and its focus so it can be restored independently.
    state["frame_review"] = dict(scene=scene, n=n, anchor=(scene, n))
    state["resume"] = resume
    state.pop("roi", None)


def point_summary(gt, pred, names, mask=None):
    """GT-conditioned transitions, with ignored labels excluded from both counts."""
    valid = gt >= 0
    selected = valid if mask is None else valid & mask
    width = len(names)
    pairs = np.bincount(
        gt[selected].astype(int) * width + pred[selected], minlength=width * width
    ).reshape(width, width)
    totals = summary(pairs, names)
    correct = int(pairs.trace())
    transitions = sorted(
        ((int(pairs[i, j]), names[i], names[j]) for i, j in zip(*np.nonzero(pairs)) if i != j),
        key=lambda row: -row[0],
    )
    return dict(
        valid=totals["points"],
        correct=correct,
        errors=totals["points"] - correct,
        ignored=int((~valid).sum()) if mask is None else int((mask & ~valid).sum()),
        accuracy=totals["accuracy"],
        miou=totals["miou"],
        transitions=[dict(truth=t, prediction=p, points=n) for n, t, p in transitions],
        classes=[row for row in totals["rows"] if row["union"]],
    )
