"""Read-only consistency audit. Run from the project root via python -m tools.check_archive."""

import argparse
import json
import zlib
from contextlib import closing

import numpy as np

from drive_agent_3d.seg_eval import index
from drive_agent_3d.seg_eval.audit import catalog, report
from drive_agent_3d.seg_eval.metrics import EDGES
from drive_agent_3d.seg_eval.study import comparisons, study


def require(ok, detail):
    if not ok:
        raise ValueError(detail)


def unpack(buf, *shape):
    return np.frombuffer(zlib.decompress(buf), "<i4").reshape(shape)


def raw_check(db, meta, model, scene, n, cube):
    key = (meta["dataset"], model, scene, n)
    _, xyz, t, p, ego, world = catalog.aligned(db, meta, model, scene, n)
    k = len(meta["names"])
    require(np.isfinite(xyz).all() and np.isfinite([ego, world]).all(), key)
    require(
        len(xyz) == len(t) == len(p)
        and t.min() >= -1
        and t.max() < k
        and p.min() >= 0
        and p.max() < k,
        key,
    )
    good = t >= 0
    q = xyz[good].astype("float64")
    a, b, h = (q @ ego[:3, :3].T + ego[:3, 3]).T
    r2 = np.einsum("ij,ij->i", q, q)
    dist = sum((r2 >= bound**2).astype(int) for bound in (10, 20, 30, 40, 50, 70))
    direction = np.select([a >= abs(b), -a >= abs(b), b > 0], [7, 9, 8], default=10)
    level = 11 + (h >= -1).astype(int) + (h >= 0) + (h >= 2)
    independent = np.zeros((15, k, k), dtype=np.int64)
    for group in (dist, direction, level):
        np.add.at(independent, (group, t[good], p[good]), 1)
    require(np.array_equal(independent, cube[:15]), ("point slices", key))
    seen = np.zeros(len(t), bool)
    count = overlapped = 0
    for r in db.execute("SELECT * FROM objects WHERE scene=? AND n=?", (scene, n)):
        ix = unpack(r["ix"], -1).cumsum()
        require(
            len(ix) == r["size"]
            and ix[0] >= 0
            and ix[-1] < len(t)
            and np.all(np.diff(ix) > 0)
            and np.all(t[ix] == r["cls"]),
            ("indices", key),
        )
        stored = unpack(r["hist"], -1, k)[meta["models"].index(model)]
        require(
            np.array_equal(np.bincount(p[ix], minlength=k), stored), ("object", key)
        )
        overlapped += int(seen[ix].sum())
        seen[ix] = True
        count += 1
    return len(t), count, overlapped


def audit(db, meta, model, samples):
    k = len(meta["names"])
    names = meta["names"]
    totals = np.zeros((k, k), np.int64)
    wanted = set(
        np.linspace(0, meta["total"] - 1, min(samples, meta["total"]), dtype=int)
    )
    frames = ready = raw = objects = overlap = checked = 0
    query = """SELECT f.scene, f.n, f.points, m.status, m.hist
        FROM metrics m JOIN frames f USING(scene,n) WHERE m.model=? ORDER BY m.scene,m.n"""
    for i, (scene, n, points, status, buf) in enumerate(db.execute(query, (model,))):
        frames += 1
        if status != "ok":
            continue
        ready += 1
        cube = unpack(buf, 16, k, k)
        m = cube[:7].sum(0)
        require(
            (cube >= 0).all()
            and m.sum() <= points
            and (cube[15] <= m).all()
            and cube[15].trace() == 0
            and np.array_equal(m, cube[7:11].sum(0))
            and np.array_equal(m, cube[11:15].sum(0)),
            ("histogram", model, scene, n),
        )
        totals += m
        if i in wanted:
            size, count, duplicates = raw_check(db, meta, model, scene, n, cube)
            raw += size
            checked += 1
            objects += count
            overlap += duplicates
    require(
        frames == meta["total"] and ready == meta["ready"].get(model, 0), "coverage"
    )
    result = report.summary(totals, names)
    ious = []
    for i, row in enumerate(result["rows"]):
        hit = int(totals[i, i])
        fn = sum(int(totals[i, j]) for j in range(k) if i != j)
        fp = sum(int(totals[j, i]) for j in range(k) if i != j)
        require([row[s] for s in ("tp", "fn", "fp")] == [hit, fn, fp], names[i])
        for name, den in (
            ("iou", hit + fn + fp),
            ("precision", hit + fp),
            ("recall", hit + fn),
            ("f1", 2 * hit + fn + fp),
        ):
            v = row[name]
            expected = (200 if name == "f1" else 100) * hit / den if den else None
            require(v == expected, (model, names[i], name))
        if hit + fn + fp:
            ious.append(hit / (hit + fn + fp))
    if ious:
        require(
            np.isclose(result["miou"], 100 * np.mean(ious), atol=1e-9, rtol=0)
            and np.isclose(
                result["accuracy"],
                100 * sum(totals.diagonal()) / totals.sum(),
                atol=1e-9,
                rtol=0,
            ),
            model,
        )
    return dict(
        dataset=meta["dataset"],
        revision=meta["revision"][:12],
        model=model,
        frames=frames,
        ready=ready,
        points=result["points"],
        miou=result["miou"],
        accuracy=result["accuracy"],
        checked_frames=checked,
        raw_points=raw,
        instances=objects,
        duplicate_points=overlap,
    )


def projections(hist, k):
    """Recover the two distance × truth × prediction matrices without a dense 4-D cube."""
    flat, counts = hist.T
    size = (len(EDGES) + 1) * k * k
    require(
        np.all((flat >= 0) & (flat < size * k))
        and np.all(counts > 0)
        and np.all(np.diff(flat) > 0),
        "bad sparse histogram",
    )
    left = np.zeros(size, dtype=np.int64)
    right = np.zeros_like(left)
    np.add.at(left, flat // k, counts)
    np.add.at(right, flat // (k * k) * k + flat % k, counts)
    return left.reshape(-1, k, k), right.reshape(-1, k, k)


def check_pair(db, meta, comparison):
    """Check each shared scan and reconcile frame histograms with the stored scene totals."""
    ds = meta["dataset"]
    names = meta["names"]
    models = comparison.meta["models"]
    require(tuple(comparison.meta["edges"]) == EDGES, "distance edges differ")
    require(all(m in meta["models"] for m in models), ("unknown model", models))
    k = len(names)
    cube, scope = comparison.counts()
    pooled = np.zeros_like(cube).reshape(-1)
    frames = 0
    sql = """SELECT f.token, f.points, m.status, m.hist
             FROM frames f JOIN metrics m USING(scene,n)
             WHERE m.model=? AND f.scene=? AND f.n=?"""
    for scene, n, token, points, buf in comparison.db.execute(
        "SELECT scene,n,token,points,hist FROM frames WHERE status='ok'"
    ):
        hist = index.unpack(buf)
        for model, expected in zip(models, projections(hist, k), strict=True):
            row = db.execute(sql, (model, scene, n)).fetchone()
            key = (ds, model, scene, n)
            require(
                row is not None and tuple(row[:3]) == (token, points, "ok"),
                ("scan", key),
            )
            require(
                np.array_equal(unpack(row[3], 16, k, k)[:7], expected),
                ("paired counts", key),
            )
        pooled[hist[:, 0]] += hist[:, 1]
        frames += 1
    require(
        frames == scope["paired"] and np.array_equal(pooled, cube.ravel()),
        ("pool", models),
    )
    return dict(dataset=ds, pair=models, checked_frames=frames, total=scope["total"])


def check_pairs(db, meta):
    ds = meta["dataset"]
    found = False
    for models in comparisons(ds):
        if not index.path_for(ds, models).is_file():
            continue  # A reversed view has no separate stored counts.
        with study(ds, models) as comparison:
            print(
                json.dumps(check_pair(db, meta, comparison), ensure_ascii=False),
                flush=True,
            )
        found = True
    require(found, ("no paired indexes", ds))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=5)
    parser.add_argument(
        "--dataset", choices=["semantickitti", "nuscenes", "waymo"], action="append"
    )
    parser.add_argument(
        "--pairs",
        action="store_true",
        help="Check every indexed pair against the main archive",
    )
    args = parser.parse_args()
    if args.samples < 1:
        parser.error("--samples must be positive")
    for ds in args.dataset or ("semantickitti", "nuscenes", "waymo"):
        with closing(catalog.db_open(catalog.path_for(ds))) as db:
            meta = catalog.meta_of(db, ds)
            for model in meta["models"]:
                print(
                    json.dumps(
                        audit(db, meta, model, args.samples), ensure_ascii=False
                    ),
                    flush=True,
                )
            if args.pairs:
                check_pairs(db, meta)


if __name__ == "__main__":
    main()
