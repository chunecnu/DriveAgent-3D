"""Resolve BEV evidence from the same archive and receipt as the mined episode."""

import base64
import io
import sqlite3
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from . import catalog
from .impact import ACT, verify, batch
from ..study import require_access


def examples(d):
    # Show exposure, broadest topic, and a different failure mechanism.
    ev = d["events"]
    if not ev:
        return []
    chosen = []
    if ev[0]["priority"] == "P0":
        chosen.append(ev[0])
    for row in d["top"]:
        e = next(
            x
            for x in ev
            if batch(x)
            and x["scene"] == row["sample_scene"]
            and x["category"] == row["category"]
            and x["uid"] == row["sample_id"]
            and x["focus"] == row["sample_frame"]
        )
        if e not in chosen:
            chosen.append(e)
            break
    if not chosen:
        chosen.append(ev[0])
    if len(chosen) < 2:
        candidates = [x for x in ev if x != chosen[0]]
        if candidates:
            chosen.append(
                max(
                    candidates,
                    key=lambda x: (
                        x["priority"] == "P3",
                        x["category"] != chosen[0]["category"],
                        x["focus_errors"],
                    ),
                )
            )
    return chosen


def static_picks(d):
    return [
        next(x for x in d["pins"] if x["group"] == g)
        for g, a in d["static"].items()
        if a["frames"]
    ]


def proof(d, e):
    ds = d["ds"]
    with catalog.opened(ds, d["model"], d["revision"]) as (db, meta):
        scene = e["scene"]
        obj = "uid" in e
        n = e["focus"] if obj else e["frame"]
        _, xyz, gt, pred, ego, _ = catalog.aligned(db, meta, d["model"], scene, n)
        names = meta["names"]
        c = names.index(e["category"] if obj else e["gt"])
        if obj:
            ix = catalog.indices(db, scene, n, c, e["uid"])
            verify(len(ix) == e["focus_gt"] and np.all(gt[ix] == c))
            errors = ix[pred[ix] != c]
            verify(len(errors) == e["focus_errors"])
            toenv = errors[
                ~np.isin(pred[errors], [i for i, t in enumerate(names) if t in ACT])
            ]
            verify(len(toenv) == e["focus_env"])
        else:
            mask = (gt == c) & (pred == names.index(e["pred"]))
            if "within30" in e:
                mask &= np.linalg.norm(xyz, axis=1) < 30
            ix = errors = toenv = np.flatnonzero(mask)
            verify(len(ix) == e.get("within30", e.get("peak")))
        pts = (xyz @ ego[:3, :3].T + ego[:3, 3])[:, :2]
        verify(len(errors) > 0 and np.isfinite(pts[ix]).all())
        hist = np.bincount(pred[errors], minlength=len(names))
        dist = sorted(
            ((names[i], int(a)) for i, a in enumerate(hist) if a), key=lambda x: -x[1]
        )
        x, y = pts[errors].T
        return dict(
            record=e,
            n=n,
            dist=dist,
            errors=len(errors),
            corridor=int(((x > 0) & (x <= 30) & (abs(y) <= 2)).sum()),
            image=render(pts, ix, errors, toenv),
        )


def read(d, e):
    require_access(d["ds"])
    try:
        return proof(d, e)
    except PermissionError:
        raise
    except (OSError, ValueError, KeyError, IndexError, sqlite3.Error, RuntimeError):
        # Never silently substitute a different frame or continue with a stale revision.
        with catalog.opened(d["ds"], d["model"], d["revision"]):
            pass
        return dict(
            record=e,
            n=e.get("focus", e.get("frame")),
            image=None,
            dist=[],
            corridor=None,
            errors=None,
        )


def render(pts, ix, errors, toenv):
    x, y = pts[ix].mean(0)
    w, h = 960, 520
    scale = min(
        26,
        (w - 85) / (2 * np.max(abs(pts[ix, 1] - y / 2)) + 3),
        (h - 85) / (2 * np.max(abs(pts[ix, 0] - x / 2)) + 3),
    )
    u = np.rint(w / 2 - (pts[:, 1] - y / 2) * scale).astype(int)
    v = np.rint(h / 2 - (pts[:, 0] - x / 2) * scale).astype(int)
    cx, cy = round(w / 2 + y / 2 * scale), round(h / 2 + x / 2 * scale)
    a = np.zeros((h, w), dtype="uint8")
    for z in range(-20, 21):
        ox, oy = cx + round(z * 5 * scale), cy + round(z * 5 * scale)
        if 0 <= ox < w:
            a[:, ox] = 1
        if 0 <= oy < h:
            a[oy, :] = 1
    for pos, r, col in [
        (np.arange(len(u)), 1, 2),
        (ix, 2, 3),
        (errors, 3, 4),
        (toenv, 3, 5),
    ]:
        for dx in range(-r, r + 1):
            for dy in range(-r, r + 1):
                if dx**2 + dy**2 > r * r:
                    continue
                i, j = u[pos] + dx, v[pos] + dy
                ok = (i >= 0) & (i < w) & (j >= 0) & (j < h)
                a[j[ok], i[ok]] = col
    im = Image.fromarray(a)
    draw = ImageDraw.Draw(im)
    draw.polygon(
        [(cx, cy - 17), (cx + 10, cy + 12), (cx, cy + 7), (cx - 10, cy + 12)],
        fill=6,
    )
    left, right, top, bottom = (
        min(u[ix]) - 14,
        max(u[ix]) + 14,
        min(v[ix]) - 14,
        max(v[ix]) + 14,
    )
    for i, d1 in [(left, 1), (right, -1)]:
        for j, d2 in [(top, 1), (bottom, -1)]:
            draw.line([(i + d1 * 12, j), (i, j), (i, j + d2 * 12)], fill=6, width=2)
    draw.line([(26, h - 24), (26 + 5 * scale, h - 24)], fill=6, width=3)
    draw.text(
        (25, h - 52),
        "5 m",
        fill=6,
        font=ImageFont.load_default(size=20),
    )
    im.putpalette(bytes.fromhex("172730 293943 84959d 4cdbc4 f5cb66 ff7754 f1f5f7"))
    bio = io.BytesIO()
    im.save(bio, "PNG", optimize=True, bits=4)
    return "data:image/png;base64," + base64.b64encode(bio.getvalue()).decode()
