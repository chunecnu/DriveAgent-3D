"""Draw real, co-registered LiDAR subsets. Rasterization never enters a metric."""

import base64
import io
import math
import sqlite3

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .catalog import array, opened
from .review import view_data

MISS = (255, 101, 67)
FALSE = (255, 190, 59)
HIT = (85, 221, 190)
BG = (19, 31, 42)


def _bitmap(
    points, wrong, right, *, fp=False, view="plan", bounds=None, thumbnail=False
):
    """Forward up in the plan; an orthographic close-up along the minor horizontal axis."""
    zoom = view == "detail"
    hero = view == "hero"
    w, h = (1200, 586) if hero else (1000, 510)
    use = (wrong | right) if thumbnail else wrong if wrong.any() else right
    if not use.any() and bounds is None:
        return None
    target = points[use] if use.any() else np.zeros((1, 3))
    lo, hi = target.min(0), target.max(0)
    center = (lo + hi) * 0.5
    # Plan view includes ego and the spatial extent of every selected point.
    if view == "plan":
        xy = np.column_stack((-points[:, 1], -points[:, 0]))
        bounds = xy[use] if bounds is None else bounds
        lo = np.minimum(bounds.min(0), -3)
        hi = np.maximum(bounds.max(0), 3)
        origin = (lo + hi) * 0.5
        scale = min(
            (w - 126) / max(hi[0] - lo[0], 26), (h - 108) / max(hi[1] - lo[1], 18)
        )
    else:
        theta = math.atan2(float(center[1]), float(center[0])) + math.pi / 2
        if len(target) > 3:
            v = np.linalg.eigh(np.cov(target[:, :2].T))[1][:, -1]
            theta = math.atan2(v[1], v[0])
        if hero:
            theta += 0.44
        width = max(float(np.ptp(target[:, 0])), float(np.ptp(target[:, 1])))
        tilt = (0.57 if width > 6 else 0.2) if zoom else 0.49
        axis = np.array([np.cos(theta), np.sin(theta), 0])
        up = np.array([axis[1] * np.sin(tilt), -axis[0] * np.sin(tilt), np.cos(tilt)])
        xy = (points - center) @ np.stack([axis, -up], axis=1)
        section = xy[use]
        if hero:
            origin = np.zeros(2)
            scale = min(
                (w - 136) / max(float(np.ptp(section[:, 0])), 25),
                (h - 100) / max(float(np.ptp(section[:, 1])), 14),
            )
        else:
            extent = section.max(0) - section.min(0)
            origin = (section.min(0) + section.max(0)) * 0.5
            scale = min((w - 135) / max(extent[0], 4.0), (h - 96) / max(extent[1], 2.2))
            depth = (points - center) @ np.cross(axis, up)
    pix = np.rint((xy - origin) * scale + [w * 0.5, h * 0.5]).astype(np.int32)
    x, y = pix.T
    pad = 12 if thumbnail else 5
    keep = (x >= pad) & (x < w - pad) & (y >= pad) & (y < h - pad)
    if zoom:
        keep &= (
            np.abs(depth) < (max(2.2, float(np.max(np.abs(depth[use]))) + 1))
        ) | use
    a = np.full((h, w, 3), BG, np.uint8)
    if view == "plan":
        spacing = 10 if scale < 14 else 5
        start = np.rint([w * 0.5, h * 0.5] - origin * scale).astype(int)
        for j in range(-60, 61):
            px, py = (start + round(j * scale * spacing)).tolist()
            if 0 <= px < w:
                a[:, px] = (37, 53, 65)
            if 0 <= py < h:
                a[py, :] = (37, 53, 65)

    def paint(mask, colors, radius):
        ix, iy = x[mask], y[mask]
        for dx in range(-radius, radius + 1):
            for dy in range(-radius, radius + 1):
                if dx * dx + dy * dy <= radius * radius + 1:
                    a[iy + dy, ix + dx] = colors

    context = keep & ~wrong & ~right
    # Height is for contrast only. Labels are drawn last and never decimated.
    level = np.clip((points[context, 2] + 2) * 15 + 100, 85, 173)
    paint(
        context,
        np.column_stack((level - 18, level + 7, level + 22)),
        0 if context.sum() > 27000 else 1,
    )

    def marker(n, radius):
        if thumbnail:
            return 11 if n <= 10 else 7 if n < 100 else 4 if n < 850 else 2
        return radius

    paint(keep & right, HIT, marker(int(right.sum()), 1 if right.sum() > 1000 else 2))
    n = int(wrong.sum())
    paint(
        keep & wrong,
        FALSE if fp else MISS,
        marker(n, 4 if n <= 90 else 3 if n <= 850 else 2),
    )
    img = Image.fromarray(a)
    g = ImageDraw.Draw(img)
    font = ImageFont.load_default(size=20)
    if view == "plan":
        cx, cy = map(int, start)
        g.polygon(
            [(cx, cy - 11), (cx - 8, cy + 9), (cx, cy + 5), (cx + 8, cy + 9)],
            fill="#f5f9fa",
        )
        g.text(
            (cx + 12, cy - 11),
            "EGO",
            fill="white",
            font=font,
            stroke_width=3,
            stroke_fill=BG,
        )
        g.line((w - 42, 72, w - 42, 29), fill="white", width=2)
        g.polygon([(w - 42, 20), (w - 50, 36), (w - 34, 36)], fill="white")
        g.text((w - 103, 30), "+X", font=font, fill="white")
    if (view == "plan" or hero) and wrong.any():
        tl = pix[use].min(0) - 19
        br = pix[use].max(0) + 19
        for i, j in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
            px = int(tl[0] if i > 0 else br[0])
            py = int(tl[1] if j > 0 else br[1])
            g.line((px + i * 16, py, px, py, px, py + j * 16), fill="#fff3d8", width=3)
    dist = min((0.2, 0.5, 1, 2, 5, 10, 20, 50, 100), key=lambda x: abs(scale * x - 96))
    dx = round(dist * scale)
    g.rounded_rectangle((16, h - 57, dx + 108, h - 14), radius=4, fill=BG)
    g.line(
        (30, h - 42, 30, h - 34, 30 + dx, h - 34, 30 + dx, h - 42),
        fill="white",
        width=2,
    )
    g.text((40 + dx, h - 48), f"{dist:g} m", fill="white", font=font)
    with io.BytesIO() as f:
        img.save(f, format="PNG", compress_level=4)
        return "data:image/png;base64," + base64.b64encode(f.getvalue()).decode("ascii")


def trace_for(db, meta, model, c):
    if c["kind"] != "object":
        return []
    col = meta["models"].index(model)
    trace = []
    for n, h in db.execute(
        "SELECT n,hist FROM objects WHERE scene=? AND cls=? AND id=? AND n BETWEEN ? AND ? ORDER BY n",
        (c["scene"], c["cls"], c["uid"], c["first"], c["last"]),
    ):
        counts = array(h, -1, len(meta["names"]))[col]
        trace.append((n, int(counts.sum()), int(counts[c["cls"]])))
    if (
        len(trace) != c["last"] - c["first"] + 1
        or sum(v - hit for _, v, hit in trace) != c["errors"]
        or sum(v for _, v, _ in trace) != c["support"]
    ):
        raise ValueError("Instance selection is stale")
    return trace


def _whole_scan(points, truth, pred, error, ds, names):
    """Three co-registered raster projections of one *full* scan, including the ignored area."""
    from ... import nuscenes_classes, semantickitti, waymo_data
    from .review import point_summary

    taxonomy = {
        "nuscenes": nuscenes_classes,
        "waymo": waymo_data,
        "semantickitti": semantickitti,
    }[ds]
    color_of = dict(zip(taxonomy.NAMES, taxonomy.COLORS))
    palette = np.array(
        [list(bytes.fromhex(color_of.get(name, "#8ba9bb")[1:])) for name in names],
        np.uint8,
    )
    valid = truth >= 0
    wrong = valid & (truth != pred)
    xy = np.column_stack((-points[:, 1], -points[:, 0]))
    lo, hi = np.minimum(xy.min(0), 0), np.maximum(xy.max(0), 0)
    sideways = hi[1] - lo[1] > hi[0] - lo[0]
    if sideways:
        xy = np.column_stack((points[:, 0], -points[:, 1]))
        lo, hi = np.minimum(xy.min(0), 0), np.maximum(xy.max(0), 0)
    # A single scale and an identical projection. Correctness colors never depend on the case filter.
    w, h, gutter = 720, 432, 12
    scale = min((w - 50) / max(1, hi[0] - lo[0]), (h - 50) / max(1, hi[1] - lo[1]))
    pix = np.rint((xy - (lo + hi) / 2) * scale + [w / 2, h / 2]).astype(int)
    a = np.full((h, 3 * w + 2 * gutter, 3), 255, np.uint8)
    for k in range(3):
        offset = k * (w + gutter)
        panel = a[:, offset : offset + w]
        panel[:] = BG
        # Foreground errors stay visible where multiple ranges project to one pixel.
        for mask in (~valid, valid & ~wrong, wrong, error):
            x, y = pix[mask].T
            if k == 2:
                colors = np.where(wrong[mask, None], (251, 108, 84), (63, 176, 159))
            else:
                colors = palette[(truth if k == 0 else pred)[mask]]
            colors = np.where(valid[mask, None], colors, (84, 100, 114))
            for dx, dy in ((0, 0), (-1, 0), (1, 0), (0, 1), (0, -1)):
                panel[y + dy, x + dx] = colors
    img = Image.fromarray(a)
    draw = ImageDraw.Draw(img)
    bounds = pix[error]
    x0, y0 = bounds.min(0) - 14
    x1, y1 = bounds.max(0) + 14
    for j in range(3):
        start = j * (w + gutter)
        arrow = (
            [(0, 0), (-11, -9), (15, 0), (-11, 9)]
            if sideways
            else [(0, 0), (-9, 11), (0, -15), (9, 11)]
        )
        draw.polygon([(start + 33 + x, 32 + y) for x, y in arrow], fill="#fbfbfb")
        draw.text(
            (start + 53, 19), "+X", font=ImageFont.load_default(size=21), fill="white"
        )
        for x, i in ((x0, 1), (x1, -1)):
            for y, sign in ((y0, 1), (y1, -1)):
                draw.line(
                    (start + x + i * 13, y, start + x, y, start + x, y + sign * 13),
                    fill="#fff8cb",
                    width=3,
                )
    with io.BytesIO() as f:
        img.save(f, format="PNG", compress_level=3)
        uri = "data:image/png;base64," + base64.b64encode(f.getvalue()).decode("ascii")
    return dict(uri=uri, stats=point_summary(truth, pred, names), palette=color_of)


def _photo(ds, data, error, enabled):
    """Reuse the workbench projection path. Cameras are explicitly local and opt-in."""
    if not enabled or ds == "waymo":
        return None
    from .review import camera_images

    try:
        views = camera_images(ds, data[0], data[1], error, with_original=True)
        if not views or not views[0][1]:
            return None
        channel, visible, dt, img, original = views[0]

        def encode(image):
            with io.BytesIO() as buf:
                image.save(buf, format="JPEG", quality=90)
                return "data:image/jpeg;base64," + base64.b64encode(
                    buf.getvalue()
                ).decode("ascii")

        return dict(
            channel=channel,
            visible=visible,
            dt=dt,
            uri=encode(img),
            raw=encode(original),
        )
    except (OSError, ValueError, KeyError, IndexError, sqlite3.Error):
        return None


def _strip(r, db, meta, c, data, area, error):
    """Select only real observations in the exported scope. Never imply ID continuity for pairs."""
    if c["kind"] not in ("object", "pair", "fp"):
        return []
    focus = c["focus"]
    if c["kind"] == "object":
        lo, hi = c["first"], c["last"]
        if lo == hi:
            return []
        middle = focus if lo < focus < hi else (lo + hi) // 2
        wanted = sorted({lo, middle, hi})
    else:
        wanted = range(focus - 1, focus + 2)
    samples = []
    support = []
    for n in wanted:
        ok = r.db.execute(
            "SELECT 1 FROM frame_stats WHERE scene=? AND n=? AND status='ok'",
            (c["scene"], n),
        ).fetchone()
        if not ok:
            continue
        scan, region, bad = (
            (data, area, error)
            if n == focus
            else view_data(db, meta, r.spec["model"], c, n)
        )
        _, xyz, t, p, ego, _ = scan
        pts = xyz @ ego[:3, :3].T + ego[:3, 3]
        is_fp = c["kind"] == "fp"
        hit = (t == p) & (p == c["cls"]) & (True if is_fp else region)
        denom = int((hit | bad).sum()) if is_fp else int(region.sum())
        leader = None
        if c["kind"] == "object" and denom:
            hist = np.bincount(p[region].astype(int))
            if hist.max() * 2 > denom:
                leader = int(hist.argmax())
        samples.append(
            dict(
                n=n, denom=denom, bad=int(bad.sum()), hit=int(hit.sum()), leader=leader
            )
        )
        support.append((pts, bad, hit))
    if len(samples) < 2:
        return []
    # Fixed ego-centered plan extents for this example, including recoveries with zero errors.
    affected = np.concatenate([pts[bad, :2] for pts, bad, _ in support])
    if not len(affected):
        return []
    xy = np.column_stack((-affected[:, 1], -affected[:, 0]))
    bounds = np.array([xy.min(0), xy.max(0)])
    for sample, (pts, bad, hit) in zip(samples, support):
        sample["image"] = _bitmap(
            pts, bad, hit, fp=c["kind"] == "fp", view="plan", bounds=bounds
        )
    return samples


def plate(r, c, hero=False, *, comparison=False, photos=False):
    """Use the same aligned data and bit mask as interactive playback, including FP direction."""
    s = r.spec
    fp = c["kind"] in ("fp", "cell")
    with opened(s["dataset"], s["model"], s["revision"]) as (db, meta):
        data, area, error = view_data(db, meta, s["model"], c, c["focus"])
        _, xyz, truth, pred, ego, _ = data
        trace = trace_for(db, meta, s["model"], c)
        photo = _photo(s["dataset"], data, error, photos)
        strip = []
        if comparison:
            try:
                strip = _strip(r, db, meta, c, data, area, error)
            except (FileNotFoundError, ValueError, IndexError, OSError, sqlite3.Error):
                # Context frames are optional. Never replace a missing neighbor with another date.
                pass
    if c["first"] == c["last"] and int(error.sum()) != c["errors"]:
        raise ValueError("Mask does not match the pinned case")
    if trace and next(total - hit for n, total, hit in trace if n == c["focus"]) != int(
        error.sum()
    ):
        raise ValueError("Object mask differs from frame histogram")
    if not error.any():
        raise ValueError("No labeled error at focus")
    correct = (
        (truth == pred) & (pred == c["cls"]) & (area if not fp else c["kind"] == "fp")
    )
    points = xyz @ ego[:3, :3].T + ego[:3, 3]
    freq = np.bincount(
        (truth if fp else pred)[error].astype(int), minlength=len(r.names)
    )
    details = [
        (r.names[i], int(freq[i])) for i in np.argsort(-freq, kind="stable") if freq[i]
    ]
    # A pair mask contains only one wrong destination by definition. Use the
    # whole GT class to explain its other outcomes, and measure the error extent.
    boundary = None
    if c["kind"] == "pair":
        from ..evidence import boundary_mask

        boundary = int((boundary_mask(xyz, truth, c["cls"], 0.2) & error).sum())
        composition = np.bincount(
            pred[truth == c["cls"]].astype(int), minlength=len(r.names)
        )
        details = [
            (r.names[i], int(composition[i]))
            for i in np.argsort(-composition, kind="stable")
            if composition[i]
        ]
    from .case_study import measure

    patch = measure(
        points,
        truth,
        pred,
        error,
        area,
        r.names,
        draw=comparison,
        isolated=c["kind"] == "object",
    )
    views = ("plan", "detail", "hero") if hero else ("plan", "detail")
    return dict(
        case=c,
        patch=patch,
        photo=photo,
        strip=strip,
        trace=trace,
        fp=fp,
        details=details,
        error=int(error.sum()),
        boundary=boundary,
        correct=int(correct.sum()),
        total=int((truth >= 0).sum()),
        whole=_whole_scan(points, truth, pred, error, s["dataset"], r.names)
        if comparison
        else None,
        images={v: _bitmap(points, error, correct, fp=fp, view=v) for v in views},
    )
