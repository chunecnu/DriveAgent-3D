"""Recover original points and independent geometric evidence for an indexed failure."""

import json
from contextlib import closing
from functools import lru_cache

import numpy as np

from .metrics import ratio
from .sources import VERSION, Scan, identity, nu_db, nu_root, read_pair, sk, wm
from .study import require_access


@lru_cache(maxsize=3)
def _labels(root, mtime):
    return {
        r["sample_data_token"]: r["filename"]
        for r in json.loads((root / VERSION / "lidarseg.json").read_text())
    }


def scan_for(study, scene, n):
    require_access(study.dataset)
    data = study.db.execute(
        "SELECT token,stamp,status,signature FROM frames WHERE scene=? AND n=?",
        (scene, n),
    ).fetchone()
    if not data or data["status"] != "ok":
        raise ValueError("No paired prediction for this scan.")
    token, stamp = data["token"], data["stamp"]
    return locate(study.dataset, scene, n, stamp, token), data["signature"]


def locate(dataset, scene, n, stamp, token):
    if dataset == "nuscenes":
        root = nu_root()
        with closing(nu_db(root)) as db:
            file = db.execute(
                "SELECT file FROM scans WHERE scene=? AND token=?", (scene, token)
            ).fetchone()
        if not file:
            raise ValueError("No such sample in this scene.")
        path = root / file[0]
        label = (
            root
            / _labels(root, (root / VERSION / "lidarseg.json").stat().st_mtime_ns)[
                token
            ]
        )
    elif dataset == "semantickitti":
        base = sk.sequence_root() / scene
        path, label = (
            base / "velodyne" / (token + ".bin"),
            base / "labels" / (token + ".label"),
        )
    else:
        folder = wm.waymo_root() / "validation" / scene / token
        path, label = folder / "coord.npy", folder / "segment.npy"
    return Scan(scene, n, stamp, token, path, label)


def aligned(study, scene, n):
    frame, signature = scan_for(study, scene, n)
    xyz, gt, a, b, extra = read_pair(study.dataset, frame, study.original_models)
    if identity(xyz, gt, a, b) != signature:
        raise ValueError(
            "Prediction or point order changed. Rebuild the evaluation before replay."
        )
    if study.reverse:
        a, b = b, a
    return frame, xyz, gt, a, b, extra


def masks(
    study, frame, xyz, gt, a, b, category=None, instance=None, band=None, wrong=None
):
    region = gt >= 0
    if instance is not None:
        if not category:
            raise ValueError("Select an instance category.")
        region[:] = False
        region[study.point_indices(frame.scene, frame.n, category, instance)] = True
    if band is not None:
        if band not in range(len(study.ranges)):
            raise ValueError("Invalid band")
        region &= (
            np.searchsorted(
                study.meta["edges"],
                np.linalg.norm(xyz.astype(float), axis=1),
                side="right",
            )
            == band
        )
    target = (
        region if category is None else region & (gt == study.names.index(category))
    )
    added = target & (a == gt) & (b != gt)
    fixed = target & (a != gt) & (b == gt)
    if wrong is not None:
        j = study.names.index(wrong)
        added &= b == j
        fixed &= a == j
    fp = (
        region & (gt != b)
        if category is None
        else region & (gt != b) & (b == study.names.index(category))
    )
    return dict(
        truth=target,
        corrected=fixed,
        new=added,
        persistent=target & (gt != a) & (gt != b),
        missed=target & (gt != b),
        false_positive=fp,
    )


def boundary_mask(xyz, gt, category, radius):
    """Return GT points of class category with a different valid GT class within radius in 3D."""
    if not 0 < radius <= 5 or not np.isfinite(xyz).all():
        raise ValueError("Invalid boundary radius or coordinates.")
    found = np.zeros(len(gt), bool)
    p = np.flatnonzero(gt == category)
    q = np.flatnonzero((gt >= 0) & (gt != category))
    if not len(p) or not len(q):
        return found
    xyz = xyz.astype(float)
    cells = np.floor(xyz / radius).astype(np.int64)
    cells -= cells.min(axis=0)
    width = cells.max(axis=0) + 3
    if np.max(width) > 1_000_000:
        raise ValueError("Boundary radius too small for this coordinate range.")
    strides = np.array([width[1] * width[2], width[2], 1])
    keys = cells @ strides
    q = q[np.argsort(keys[q])]
    lookup = keys[q]
    for delta in np.ndindex(3, 3, 3):
        if not len(p):
            break
        k = keys[p] + (np.array(delta) - 1) @ strides
        left = np.searchsorted(lookup, k)
        count = np.searchsorted(lookup, k, "right") - left
        # Limit intermediate arrays even for dense local neighborhoods.
        counts = count.cumsum()
        if counts[-1]:
            for index in range(0, counts[-1], 200000):
                pos = np.arange(index, min(counts[-1], index + 200000))
                owner = np.searchsorted(counts, pos, "right")
                neighbor = q[left[owner] + pos - counts[owner] + count[owner]]
                dist2 = np.sum((xyz[p[owner]] - xyz[neighbor]) ** 2, axis=1)
                found[p[owner[dist2 <= radius**2]]] = True
            p = p[~found[p]]
    return found


def frame_evidence(
    study, scene, n, category, *, instance=None, band=None, wrong=None, radius=0.2
):
    frame, xyz, gt, a, b, _ = aligned(study, scene, n)
    m = masks(study, frame, xyz, gt, a, b, category, instance, band, wrong)
    near = boundary_mask(xyz, gt, study.names.index(category), radius)

    def group(included):
        t = included & m["truth"]
        size = int(t.sum())
        return dict(
            gt=size,
            recall_a=ratio((t & (a == gt)).sum(), size),
            recall_b=ratio((t & (b == gt)).sum(), size),
            new=int((included & m["new"]).sum()),
            corrected=int((included & m["corrected"]).sum()),
        )

    dest, counts = np.unique(b[m["new"]], return_counts=True)
    return dict(
        scene=scene,
        frame=n,
        category=category,
        instance=instance,
        boundary_radius_m=radius,
        total=group(gt >= 0),
        boundary=group(near),
        interior=group(~near),
        boundary_share_of_new_percent=ratio((near & m["new"]).sum(), m["new"].sum()),
        new_as={study.names[i]: int(c) for i, c in zip(dest, counts)},
    )


def projection(xyz, mat, width, height):
    """Points inside the optical frustum only. Occlusion cannot be inferred here."""
    uvw = xyz @ mat[:, :3].T + mat[:, 3]
    front = uvw[:, 2] > 0
    uv = uvw[:, :2] / np.where(front, uvw[:, 2], 1)[:, None]
    return uv[
        front
        & (uv[:, 0] >= 0)
        & (uv[:, 1] >= 0)
        & (uv[:, 0] < width)
        & (uv[:, 1] < height)
    ]


def camera_views(frame, points, *, with_original=False):
    from ..public_site import public_site

    if public_site():
        raise PermissionError("Local cameras only")
    from sqlite3 import connect

    from PIL import Image, ImageDraw

    from ..detection_data import scan_data
    from ..fusion_cameras import camera_index, projection_matrix

    if not len(points):
        return []
    with closing(nu_db(frame.root)) as db:
        _, sensor, pose, sample = scan_data(db, frame.root, frame.token, 1)
    with closing(
        connect(camera_index(frame.root).resolve().as_uri() + "?mode=ro", uri=True)
    ) as db:
        rows = db.execute(
            """SELECT channel,file,width,height,p.mat,c.mat,c.intrinsic,ts FROM cameras s
            JOIN poses p ON s.pose=p.token JOIN calibrations c ON s.cal=c.token WHERE sample=?""",
            (sample,),
        ).fetchall()
    views = []
    for channel, file, w, h, world, cal, intr, ts in rows:
        mat = projection_matrix(
            pose @ sensor,
            *(
                np.frombuffer(blob, "<f8").reshape(k, k)
                for blob, k in [(world, 4), (cal, 4), (intr, 3)]
            ),
        )
        uv = projection(points, mat, w, h)
        if not len(uv) or not (frame.root / file).is_file():
            continue
        with Image.open(frame.root / file) as img:
            view = img.convert("RGB")
        original = (view.copy(),) if with_original else ()
        draw = ImageDraw.Draw(view)
        for x, y in uv:
            draw.ellipse((x - 4, y - 4, x + 4, y + 4), fill="#ff5918", outline="white")
        views.append((channel, len(uv), round(ts * 1.0e-6 - frame.time, 4), view, *original))
    return sorted(views, key=lambda x: -x[1])
