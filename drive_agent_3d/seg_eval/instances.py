"""Frame-local instance observations. Count only uniquely owned, same-class GT points."""

import zlib
from collections import defaultdict

import numpy as np

from .metrics import dominant
from .sources import TAXONOMY, wm


def owned(xyz, gt, names, boxes):
    """Conservative x broad phase, then exact oriented box and ownership checks."""
    ids = np.flatnonzero(
        np.isin(gt, [names.index(n) for n in {b["name"] for b in boxes} if n in names])
    )
    ids = ids[np.argsort(xyz[ids, 0])]
    x = xyz[ids, 0]
    count = np.zeros(len(ids), dtype=np.int16)
    candidates = []
    for box in boxes:
        center = np.asarray(box["center"])
        half = np.asarray(box["size"]) / 2
        radius = float(np.linalg.norm(half)) + 1.0e-6
        lo, hi = np.searchsorted(x, [center[0] - radius, center[0] + radius])
        if lo == hi:
            continue
        local = (xyz[ids[lo:hi]] - center) @ np.asarray(box["rotation"])
        in_box = np.flatnonzero(np.all(np.abs(local) <= half, axis=1)) + lo
        count[in_box] += 1
        if box["name"] in names:
            k = names.index(box["name"])
            ix = in_box[gt[ids[in_box]] == k]
            candidates.append((box["instance_token"], k, ix, center))
    for obj, k, ix, center in candidates:
        p = ids[ix[count[ix] == 1]]
        if len(p):
            yield obj, k, p, center, len(ix) - len(p)


class Objects:
    def __init__(self, dataset, db=None):
        self.dataset, self.db = dataset, db
        self.tracks = defaultdict(dict)
        self.next = defaultdict(lambda: 1)

    def groups(self, frame, xyz, gt, extra):
        names = TAXONOMY[self.dataset]
        if self.dataset == "nuscenes":
            from ..detection_data import frame_data
            from ..object_tracking import transform_xyz

            _, sensor, boxes = frame_data(self.db, frame.root, frame.token)
            yield from owned(transform_xyz(xyz, sensor), gt, names, boxes)
        elif self.dataset == "semantickitti":
            ids = np.flatnonzero((extra != 0) & (gt >= 0) & (gt < 8))
            if len(ids):
                key = extra[ids].astype(np.int64) * len(names) + gt[ids]
                order = np.argsort(key)
                for p in np.split(ids[order], np.flatnonzero(np.diff(key[order])) + 1):
                    yield (
                        str(int(extra[p[0]])),
                        int(gt[p[0]]),
                        p,
                        np.median(xyz[p], axis=0),
                        0,
                    )
        else:
            for name in sorted(wm.THINGS):
                k = names.index(name)
                cell = (
                    0.35
                    if name in ("pedestrian", "bicyclist", "motorcyclist")
                    else 0.65
                )
                groups = wm.clusters(xyz, np.flatnonzero(gt == k), cell)
                candidates, self.next[k] = wm.associate_groups(
                    xyz,
                    extra,
                    groups,
                    frame.time,
                    self.tracks[k],
                    self.next[k],
                    cell == 0.35,
                )
                for obj, p in candidates:
                    yield obj, k, p, np.median(xyz[p], axis=0), 0

    def measure(self, frame, xyz, gt, a, b, extra):
        for obj, k, p, center, amb in self.groups(frame, xyz, gt, extra):
            pa, pb = a[p].astype(int), b[p].astype(int)
            good_a, good_b = pa == k, pb == k
            added = good_a & ~good_b

            def major(labels):
                return dominant(np.bincount(labels))

            x, y = map(float, center[:2])
            # Delta-coded original rows allow exact replay, including estimated Waymo groups.
            indices = np.sort(p).astype("<i4")
            indices[1:] = np.diff(indices)
            yield (
                frame.scene,
                frame.n,
                k,
                obj,
                len(p),
                int(good_a.sum()),
                int(good_b.sum()),
                int((~good_a & good_b).sum()),
                int(added.sum()),
                float(np.hypot(x, y)),
                x,
                y,
                amb,
                major(pa),
                major(pb),
                major(pb[added]),
                zlib.compress(indices.tobytes(), 1),
            )
