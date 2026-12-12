"""Read a completed comparison snapshot, never an in-progress run."""

import json
import sqlite3
import zlib
from contextlib import contextmanager

import numpy as np

from .index import VERSION, path_for, unpack
from .metrics import bins, diff, evaluate, ratio, transitions
from .sources import DEFAULTS, MODELS, TAXONOMY


def _class_scores(labels, category, counts, positives, gt):
    predicted = labels == category
    hit = int(counts[positives & predicted].sum())
    fp = int(counts[~positives & predicted].sum())
    return ratio(hit, gt + fp), ratio(hit, gt)


def require_access(dataset):
    from ..public_site import public_site

    if dataset == "waymo" and public_site():
        import streamlit as st

        from ..waymo_device import COOKIE, device_view

        if device_view(st.context.cookies.get(COOKIE)) is None:
            raise PermissionError("Waymo requires a paired browser.")


def comparisons(dataset):
    require_access(dataset)
    choices = MODELS[dataset]
    pairs = [
        (a, b)
        for a in choices
        for b in choices
        if a != b and path_for(dataset, (a, b)).is_file()
    ]
    return list(dict.fromkeys(pairs + [(b, a) for a, b in pairs]))


@contextmanager
def study(dataset, models=None, *, path=None):
    require_access(dataset)
    models = tuple(models or DEFAULTS[dataset])
    normal = path_for(dataset, models)
    file = path or (normal if normal.is_file() else path_for(dataset, models[::-1]))
    if not file.is_file():
        raise ValueError("No completed evaluation for this pair.")
    db = sqlite3.connect(file.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    db.row_factory = sqlite3.Row
    try:
        yield Study(db, dataset, models)
    finally:
        db.close()


class Study:
    def __init__(self, db, dataset, models):
        self.db = db
        m = self.meta = json.loads(db.execute("SELECT data FROM meta").fetchone()[0])
        self.dataset = dataset
        self.names = TAXONOMY[dataset]
        if (
            m["version"] != VERSION
            or tuple(m["names"]) != self.names
            or m["dataset"] != dataset
            or set(m["models"]) != set(models)
        ):
            raise ValueError("Stale evaluation schema or model pair.")
        self.reverse = list(models) != m["models"]
        self.original_models = tuple(m["models"])
        m["models"] = list(models)
        self.k = len(self.names)
        self.ranges = bins(m["edges"])
        self.scenes = [
            r[0] for r in db.execute("SELECT scene FROM scenes ORDER BY scene")
        ]
        self.times = {}

    def scope(self, scene=None, start=None, end=None):
        if scene is None:
            if start is not None or end is not None:
                raise ValueError("Select a scene for a frame range.")
            return "", ()
        if scene not in self.scenes:
            raise ValueError("Unknown validation scene.")
        if start is None and end is None:
            return " WHERE scene=?", (scene,)
        if start is None or (end is not None and end < start):
            raise ValueError("Invalid frame interval.")
        return " WHERE scene=? AND n BETWEEN ? AND ?", (
            scene,
            start,
            start if end is None else end,
        )

    def counts(self, scene=None, start=None, end=None):
        where, args = self.scope(scene, start, end)
        if start is not None:
            sql = "SELECT hist,1,status='ok' FROM frames"
        else:
            sql = "SELECT hist,total,paired FROM scenes"
        size = len(self.ranges) * self.k**3
        totals = np.zeros(size, dtype=np.int64)
        total = ready = 0
        for buf, count, ok in self.db.execute(sql + where, args):
            total += count
            ready += ok
            if buf:
                ids, n = unpack(buf).T
                totals[ids] += n
        if not ready:
            raise ValueError("No paired frames in this selection.")
        if start is not None and end is not None and total != end - start + 1:
            raise ValueError("Frame interval extends beyond the indexed scans.")
        cube = totals.reshape(-1, self.k, self.k, self.k)
        if self.reverse:
            cube = cube.swapaxes(-1, -2)
        return cube, dict(
            scene=scene,
            first=start,
            last=end if end is not None else start,
            paired=ready,
            total=total,
        )

    def report(self, scene=None, start=None, end=None, band=None):
        hist, scope = self.counts(scene, start, end)
        if band is not None and not 0 <= band < len(hist):
            raise ValueError("Invalid distance band.")
        cube = hist[band] if band is not None else hist.sum(axis=0)
        return {
            **scope,
            **evaluate(cube, self.names),
            "band": self.ranges[band] if band is not None else None,
            "transitions": transitions(cube, self.names),
        }

    def distances(self, category=None, scene=None, start=None, end=None):
        hist, _ = self.counts(scene, start, end)
        result = []
        for band, cube in enumerate(hist):
            row = evaluate(cube, self.names)
            if category is not None:
                row = row["rows"][self.names.index(category)]
            else:
                del row["rows"]
            result.append(dict(band=self.ranges[band], **row))
        return result

    def ranking(
        self,
        category,
        scene=None,
        *,
        frames=False,
        band=None,
        opposite=False,
        limit=20,
        metric="iou",
        wrong=None,
    ):
        """Each score is calculated on that group's aggregate, including classes with FP only."""
        i = self.names.index(category)
        j = self.names.index(wrong) if wrong is not None else None
        if i == j:
            raise ValueError("Target and misclassification must differ.")
        if band is not None and band not in range(len(self.ranges)):
            raise ValueError("Invalid distance band.")
        where, args = self.scope(scene)
        table = "frames" if frames else "scenes"
        sql = "SELECT scene," + ("n" if frames else "NULL") + ",hist FROM " + table
        result = []
        for s, n, buf in self.db.execute(sql + where, args):
            if not buf:
                continue
            ids, c = unpack(buf).T
            if band is not None:
                ok = ids // self.k**3 == band
                ids, c = ids[ok], c[ok]
            b = ids % self.k
            a = ids // self.k % self.k
            if self.reverse:
                a, b = b, a
            t = ids // self.k**2 % self.k
            target = t == i
            gt = int(c[target].sum())
            if not gt and opposite:
                continue

            ia, ra = _class_scores(a, i, c, target, gt)
            ib, rb = _class_scores(b, i, c, target, gt)
            if ia is None or ib is None:
                continue
            if opposite and not (ib > ia and rb < ra):
                continue
            new = int(
                c[target & (a == i) & ((b != i) if j is None else (b == j))].sum()
            )
            if (j is not None or metric == "new") and not new:
                continue
            result.append(
                dict(
                    scene=s,
                    frame=n,
                    gt=gt,
                    iou_a=ia,
                    iou_b=ib,
                    recall_a=ra,
                    recall_b=rb,
                    delta_iou=ib - ia,
                    delta_recall=diff(ra, rb),
                    new=new,
                )
            )
        if metric not in ("iou", "recall", "new") or limit < 1:
            raise ValueError("Invalid metric or limit.")
        if metric == "recall" or opposite:
            result = [r for r in result if r["delta_recall"] is not None]
        key = "delta_recall" if opposite or metric == "recall" else "delta_iou"
        result.sort(
            key=lambda r: (
                -r["new"] if metric == "new" or j is not None else r[key],
                r["scene"],
                r["frame"] or 0,
            )
        )
        return result[:limit]

    def point_indices(self, scene, frame, category, obj):
        row = self.db.execute(
            "SELECT indices FROM objects WHERE scene=? AND n=? AND cls=? AND id=?",
            (scene, frame, self.names.index(category), str(obj)),
        ).fetchone()
        return (
            np.frombuffer(zlib.decompress(row[0]), dtype="<i4").cumsum()
            if row
            else np.empty(0, dtype=int)
        )

    def frame_times(self, scene):
        if scene not in self.times:
            self.times[scene] = {
                n: (time, status)
                for n, time, status in self.db.execute(
                    "SELECT n,stamp,status FROM frames WHERE scene=?", (scene,)
                )
            }
        return self.times[scene]

    def tracks(self, category, scene=None, instance=None):
        where, args = self.scope(scene)
        sql = (
            """SELECT scene,n,id,points,a,b,fixed,added,distance,x,y,ambiguous,major_a,major_b,dest
            FROM objects """
            + where
            + (" AND" if where else " WHERE")
            + " cls=?"
        )
        args += (self.names.index(category),)
        if instance is not None:
            sql += " AND id=?"
            args += (str(instance),)
        rows = []
        current = None
        for row in self.db.execute(sql + " ORDER BY scene,id,n", args):
            key = (row["scene"], row["id"])
            if current != key and rows:
                yield current, rows
                rows = []
            current = key
            r = dict(row)
            if self.reverse:
                for left, right in [
                    ("a", "b"),
                    ("major_a", "major_b"),
                    ("fixed", "added"),
                ]:
                    r[left], r[right] = r[right], r[left]
                r["dest"] = None
            for field in ("major_a", "major_b", "dest"):
                if r[field] is not None:
                    r[field] = self.names[r[field]]
            r.update(
                recall_a=ratio(r["a"], r["points"]),
                recall_b=ratio(r["b"], r["points"]),
                drop=ratio(r["a"] - r["b"], r["points"]),
                time=self.frame_times(key[0])[r["n"]][0],
            )
            rows.append(r)
        if rows:
            yield current, rows
