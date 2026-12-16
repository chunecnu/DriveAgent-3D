"""A receipt pins an immutable run, filter and order. GUI paging never limits exports."""

import hashlib
import json
import os
import sqlite3
import tempfile
from collections import Counter, defaultdict
from contextlib import closing, contextmanager
from dataclasses import asdict
import numpy as np

from ..metrics import scores, ratio, DENSITY, EDGES
from ..temporal import max_gap
from .catalog import opened, db_open, CACHE, GROUPS, array
from .events import Rules, track_runs, instance_events, frame_events, persistence, temporal_row

VERSION = 3  # Unique dominant classes only; never reuse tie-biased event IDs.
DDL = """
CREATE TABLE meta(data TEXT);
CREATE TABLE cases(id INTEGER PRIMARY KEY,priority INT,score INT,tags TEXT,kind TEXT,scene TEXT,cls INT,uid TEXT,
 first INT,last INT,focus INT,span_s REAL,support INT,errors INT,major INT,x REAL,y REAL,distance REAL,cells INT);
CREATE TABLE temporal(data TEXT);
CREATE TABLE frame_stats(scene TEXT,n INT,status TEXT,points INT,valid INT,errors INT,miou REAL,accuracy REAL,PRIMARY KEY(scene,n));
CREATE TABLE totals(name TEXT PRIMARY KEY,hist BLOB);
CREATE TABLE grouped(cls INT,band INT,density INT,direction INT,tracks INT,samples INT,missed INT,gt INT,tp INT,mean REAL);
"""
ORDER = "priority,score DESC,errors DESC,scene,first,id"


def summary(m, names):
    rows = []
    for c, name in enumerate(names):
        gt = int(m[c].sum())
        predicted = int(m[:, c].sum())
        rows.append(
            dict(category=name, gt=gt, predicted=predicted, **scores(int(m[c, c]), gt, predicted))
        )
    iou = [row["iou"] for row in rows if row["iou"] is not None]
    return dict(
        points=int(m.sum()),
        miou=sum(iou) / len(iou) if iou else None,
        accuracy=ratio(m.trace(), m.sum()),
        classes=len(iou),
        rows=rows,
    )


def spec_for(ds, model, meta, rules=None, scene=None, start=None, end=None, *, clips=None):
    rules = rules or Rules()
    if not isinstance(rules, Rules):
        rules = Rules(**rules)
    if scene is not None and (not isinstance(scene, str) or not scene.strip()):
        raise ValueError("Choose a nonempty scene identifier.")
    if (start is None) != (end is None) or (
        start is not None
        and (not scene or type(start) is not int or type(end) is not int or start < 0 or end < start)
    ):
        raise ValueError("A frame interval needs a scene and both endpoints.")
    # Distinguish old inclusive-upper reports without invalidating unbounded archives.
    extra = {"range_policy": "upper_exclusive"} if rules.max_distance else {}
    if clips is not None:
        # Each recording occurs at most once. Native IDs never run across boundaries.
        if scene is not None or start is not None or not clips:
            raise ValueError("Expected one ordered list of clips.")
        if len({c[0] for c in clips}) != len(clips) or any(
            not isinstance(name, str) or type(a) is not int or type(b) is not int or a < 0 or a > b
            for name, a, b in clips
        ):
            raise ValueError("Invalid or repeated scene.")
        extra["clips"] = [list(c) for c in clips]
    return dict(
        **extra,
        dataset=ds,
        model=model,
        revision=meta["revision"],
        version=VERSION,
        rules={k: v for k, v in asdict(rules).items() if v is not None and v is not False},
        scene=scene,
        start=start,
        end=end,
    )


def scope(spec):
    if spec.get("clips"):
        # Bound parameters even for a long playlist. Reuse the same scope for
        # frame statistics, tracks, case mining and exported observations.
        return (
            """ AND (f.scene, f.n) IN (
            SELECT g.scene, g.n FROM json_each(?) AS c
            JOIN frames AS g ON g.scene = json_extract(c.value,'$[0]')
             AND g.n BETWEEN json_extract(c.value,'$[1]') AND json_extract(c.value,'$[2]')
        )""",
            [json.dumps(spec["clips"])],
        )
    where, args = "", []
    if spec["scene"]:
        where = " AND f.scene=?"
        args = [spec["scene"]]
        if spec["start"] is not None:
            where += " AND f.n BETWEEN ? AND ?"
            args.extend([spec["start"], spec["end"]])
    return where, args


def frame_source(db, spec):
    where, args = scope(spec)
    sql = (
        """SELECT f.scene,f.n,f.stamp,m.status,f.points,m.hist,m.area,m.fp FROM frames f JOIN metrics m USING(scene,n)
        WHERE m.model=?"""
        + where
        + " ORDER BY f.scene,f.n"
    )
    return db.execute(sql, (spec["model"], *args))


def frame_scores(h):
    m = h[:7].sum(0)
    diag = np.diag(m)
    union = m.sum(1) + m.sum(0) - diag
    keep = union > 0
    total = int(m.sum())
    right = int(diag.sum())
    return (
        total,
        total - right,
        float((100 * diag[keep] / union[keep]).mean()) if keep.any() else None,
        ratio(right, total),
    )


def materialize(db, meta, spec, path):
    """One scan or one track at a time. SQLite persists all matching rows before any Top-K."""
    names = meta["names"]
    k = len(names)
    ds = spec["dataset"]
    rules = Rules(**spec["rules"])
    hist = np.zeros((len(GROUPS), k, k), np.int64)
    active = {}
    counts = Counter()
    group = defaultdict(lambda: [0, 0, 0, 0, 0, 0.0])
    last_obj = None
    seen = set()
    with closing(sqlite3.connect(path)) as out:
        out.executescript(DDL)
        insert = out.cursor()

        def emit(rows):
            insert.executemany(
                "INSERT INTO cases VALUES(NULL," + ",".join("?" * 18) + ")",
                (r for r in rows if r is not None),
            )

        gap = max_gap(ds)
        for s, n, t, status, size, buf, area, fp in frame_source(db, spec):
            counts[status] += 1
            if status != "ok":
                out.execute(
                    "INSERT INTO frame_stats VALUES(?,?,?,?,?,?,?,?)",
                    (s, n, status, size, None, None, None, None),
                )
                continue
            h = array(buf, *hist.shape)
            hist += h
            out.execute(
                "INSERT INTO frame_stats VALUES(?,?,?,?,?,?,?,?)",
                (s, n, status, size, *frame_scores(h)),
            )
            emit(frame_events(s, n, h, array(area, k, 4), rules))
            emit(persistence(active, s, n, t, array(fp, -1, 4), rules, gap))
        emit(persistence(active, None, 0, 0, np.empty((0, 4)), rules, gap))
        if not counts["ok"]:
            raise ValueError("No valid scans in the requested range.")
        if spec["start"] is not None and sum(counts.values()) != spec["end"] - spec["start"] + 1:
            raise ValueError("Requested scans outside the validation range.")
        if spec.get("clips") and sum(counts.values()) != sum(
            b - a + 1 for _, a, b in spec["clips"]
        ):
            raise ValueError("Missing frames in playlist.")
        for run in track_runs(db, meta, spec["model"], *scope(spec), rules):
            emit(instance_events(run, rules))
            out.execute(
                "INSERT INTO temporal VALUES(?)", (json.dumps(temporal_row(run, ds, rules.low)),)
            )
            for r in run:
                obj = (r["scene"], r["cls"], r["uid"])
                if obj != last_obj:
                    seen.clear()
                    last_obj = obj
                x, y = r["x"], r["y"]
                direction = (0 if x >= 0 else 2) if abs(x) >= abs(y) else (1 if y >= 0 else 3)
                import bisect

                band = bisect.bisect_right(EDGES, r["distance"])
                density = bisect.bisect_left(DENSITY, r["points"])
                key = (r["cls"], band, density, direction)
                a = group[key]
                a[0] += int(key not in seen)
                seen.add(key)
                a[1] += 1
                a[2] += int(not r["hits"])
                a[3] += r["points"]
                a[4] += r["hits"]
                a[5] += r["recall"]
        out.executemany(
            "INSERT INTO grouped VALUES(?,?,?,?,?,?,?,?,?,?)",
            ((*key, *v[:5], v[5] / v[1]) for key, v in sorted(group.items())),
        )
        out.execute("INSERT INTO totals VALUES('cube',?)", (hist.astype("<i8").tobytes(),))
        out.executescript("""CREATE INDEX ordered ON cases(priority,score DESC,errors DESC,scene,first,id);
            CREATE INDEX byclass ON cases(cls,priority,score DESC,errors DESC);
            CREATE INDEX byscene ON cases(scene,focus,cls);""")
        info = dict(
            spec=spec,
            names=names,
            evidence=meta["evidence"],
            coverage=counts,
            expected=sum(counts.values()),
            cases=out.execute("SELECT count(*) FROM cases").fetchone()[0],
            scenes=out.execute("SELECT count(distinct scene) FROM frame_stats").fetchone()[0],
            order_proof="SHA256"
            if meta.get("folder")
            else "native archive order; signed at indexing",
        )
        out.execute("INSERT INTO meta VALUES(?)", (json.dumps(info),))
        out.commit()
    return info


def report_path(spec):
    ident = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    standard = CACHE / "reports" / (ident + ".db")
    from ...public_site import public_site

    if not public_site() or standard.exists():
        return standard
    # Custom reports stay inside the browser session and are released on disconnect.
    from pathlib import Path
    import streamlit as st

    if "_audit_reports" not in st.session_state:
        st.session_state["_audit_reports"] = tempfile.TemporaryDirectory(dir=CACHE)
    return Path(st.session_state["_audit_reports"].name) / (ident + ".db")


def prepare(ds, model, rules=None, scene=None, start=None, end=None, *, clips=None):
    """Reuse the default index and bound custom reports per remote session."""
    from ...public_site import public_site

    with opened(ds, model) as (db, meta):
        spec = spec_for(ds, model, meta, rules, scene, start, end, clips=clips)
        path = report_path(spec)
        if not path.exists():
            if public_site():
                reports = sorted(path.parent.glob("*.db"), key=lambda p: p.stat().st_mtime)
                for old in reports[:-5]:
                    old.unlink(missing_ok=True)
            path.parent.mkdir(exist_ok=True, parents=True)
            from pathlib import Path

            with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as f:
                temp = Path(f.name)
            try:
                materialize(db, meta, spec, temp)
                os.replace(temp, path)
            finally:
                temp.unlink(missing_ok=True)
        return spec


def conditions(filters=None):
    opts = filters or {}
    clauses = []
    args = []

    def add(sql, *params):
        clauses.append(sql)
        args.extend(params)

    for field in ("cls", "scene", "priority", "kind", "uid", "major", "focus", "id"):
        if opts.get(field) is not None:
            add(field + "=?", opts[field])
    for field in ("codes", "classes"):
        if opts.get(field):
            if field == "codes":
                vals = [int(v) for v in opts[field]]
                if any(not 1 <= v <= 16 for v in vals):
                    raise ValueError("Unknown case type.")
                add(
                    "(" + " OR ".join(["instr(','||tags||',',?)>0"] * len(vals)) + ")",
                    *(f",{v:02d}," for v in vals),
                )
            else:
                add("cls IN (" + ",".join("?" * len(opts[field])) + ")", *opts[field])
    for name, sql in [
        ("distance", "distance<=?"),
        ("min_distance", "distance>=?"),
        ("frames", "last-first+1>=?"),
        ("errors", "errors>=?"),
        ("start", "first>=?"),
        ("end", "last<=?"),
    ]:
        if opts.get(name) is not None:
            add(sql, opts[name])
    if opts.get("front"):
        add("x>0")
    if opts.get("half_width") is not None:
        add("abs(y)<=?", opts["half_width"])
    if opts.get("direction") is not None:
        add(("x>=abs(y)", "y>abs(x)", "x<0 AND -x>=abs(y)", "-y>abs(x)")[int(opts["direction"])])
    return (" WHERE " + " AND ".join(clauses) if clauses else ""), args


def case_sql(filters=None):
    where, args = conditions(filters)
    sql = "SELECT * FROM cases" + where
    if (filters or {}).get("unique"):
        # IDs are scoped to one scene and category. Frame errors do not have track IDs.
        sql = f"SELECT * FROM (SELECT *,row_number() OVER (PARTITION BY scene,cls,CASE WHEN kind='object' THEN uid ELSE id END ORDER BY {ORDER}) AS rn FROM cases{where}) WHERE rn=1"
    return sql, args


class Report:
    def __init__(self, db):
        self.db = db
        self.info = json.loads(db.execute("SELECT data FROM meta").fetchone()[0])
        self.spec = self.info["spec"]
        self.names = self.info["names"]
        k = len(self.names)
        self.cube = np.frombuffer(
            db.execute("SELECT hist FROM totals WHERE name='cube'").fetchone()[0], "<i8"
        ).reshape(-1, k, k)
        self.matrix = self.cube[:7].sum(0)
        self.summary = summary(self.matrix, self.names)

    def count(self, filters=None):
        sql, args = case_sql(filters)
        return self.db.execute("SELECT COUNT(*) FROM (" + sql + ")", args).fetchone()[0]

    def identities(self, filters=None):
        sql, args = case_sql(filters)
        return self.db.execute(
            "SELECT COUNT(*) FROM (SELECT 1 FROM ("
            + sql
            + ") WHERE kind='object' GROUP BY scene,cls,uid)",
            args,
        ).fetchone()[0]

    def cases(self, filters=None, limit=-1, offset=0):
        sql, args = case_sql(filters)
        order = {
            "priority": ORDER,
            "span": "last-first DESC,span_s DESC," + ORDER,
            "errors": "errors DESC," + ORDER,
            "distance": "distance IS NULL,distance," + ORDER,
            "time": "scene,first,id",
        }[(filters or {}).get("order", "priority")]
        for row in self.db.execute(
            sql + " ORDER BY " + order + " LIMIT ? OFFSET ?", (*args, limit, offset)
        ):
            yield dict(row)

    def get(self, cid):
        row = self.db.execute("SELECT * FROM cases WHERE id=?", (cid,)).fetchone()
        if not row:
            raise ValueError("Case not present.")
        return dict(row)

    def similar(self, case, limit=10):
        # Same category, exclusion of the original identity, nearest distance/support/duration.
        sql = """SELECT *, (CASE WHEN kind=? THEN 0 ELSE 3 END + CASE WHEN major IS ? THEN 0 ELSE 1 END
          + abs(coalesce(distance,0)-?)/10.0 + abs(support-?)*1.0/max(support,?)
          + abs(span_s-?)/2) AS dissimilarity FROM cases WHERE cls=? AND id!=?
          AND NOT (scene=? AND kind=? AND (CASE WHEN kind='object' THEN uid=? ELSE focus=? END))
          ORDER BY dissimilarity,id LIMIT ?"""
        params = (
            case["kind"],
            case["major"],
            case.get("distance") or 0,
            case["support"],
            case["support"],
            case["span_s"],
            case["cls"],
            case["id"],
            case["scene"],
            case["kind"],
            case["uid"],
            case["focus"],
            limit,
        )
        return [dict(row) for row in self.db.execute(sql, params)]

    def grouped(self):
        for row in self.db.execute("SELECT * FROM grouped"):
            c, b, t, d, tracks, samples, missed, gt, tp, mean = row
            yield dict(
                category=self.names[c],
                distance=GROUPS[b],
                density=("1-5", "6-10", "11-20", "21-50", "51-100", "101+")[t],
                direction=GROUPS[d + 7],
                instances=tracks,
                observations=samples,
                all_missed=missed,
                all_missed_pct=ratio(missed, samples),
                gt=gt,
                tp=tp,
                recall=ratio(tp, gt),
                mean_instance_recall=mean,
            )

    def assess(self, checks):
        for check in checks:
            metric = check["metric"]
            cat = check.get("category")
            band = check.get("band")
            if metric not in (
                "miou",
                "accuracy",
                "precision",
                "recall",
                "iou",
                "f1",
                "fn",
                "fp",
                "longest_miss_s",
            ):
                raise ValueError("Unknown metric")
            if band is not None and band not in GROUPS[:-1]:
                raise ValueError("Unknown slice")
            row = summary(self.cube[GROUPS.index(band)], self.names) if band else self.summary
            if metric not in ("miou", "accuracy") and cat not in self.names:
                raise ValueError("Choose one valid class for this metric.")
            if metric == "longest_miss_s":
                if not cat or band:
                    raise ValueError("Choose a trackable class and no point band.")
                c = self.names.index(cat)
                v = self.db.execute(
                    "SELECT MAX(span_s) FROM cases WHERE cls=? AND instr(','||tags||',',',01,')>0",
                    (c,),
                ).fetchone()[0]
                if (
                    v is None
                    and self.db.execute("SELECT 1 FROM grouped WHERE cls=?", (c,)).fetchone()
                ):
                    v = 0.0
            else:
                if metric in ("miou", "accuracy") and cat:
                    raise ValueError("Aggregate score cannot select one category.")
                sample = row["rows"][self.names.index(cat)] if cat else row
                v = sample[metric]
                # An FN requires a positive GT opportunity, an FP a negative one.
                # A zero count with no eligible points is not evidence of a pass.
                if (metric == "fn" and not sample["gt"]) or (
                    metric == "fp" and row["points"] == sample["gt"]
                ):
                    v = None
            threshold = float(check["threshold"])
            if (
                not np.isfinite(threshold)
                or threshold < 0
                or (metric not in ("fp", "fn", "longest_miss_s") and threshold > 100)
            ):
                raise ValueError("Invalid target")
            high = metric not in ("fp", "fn", "longest_miss_s")
            margin = (v - threshold if high else threshold - v) if v is not None else None
            status = (
                "insufficient"
                if v is None or self.info["coverage"].get("ok", 0) < self.info["expected"]
                else ("pass" if margin >= 0 else "fail")
            )
            evidence = {}
            if "min_samples" in check or "min_units" in check:
                from .reliability import assess_support

                evidence = assess_support(self, check)
                if evidence["evidence_status"] != "supported":
                    status = "insufficient"
            yield dict(
                **evidence,
                category=cat,
                band=band,
                metric=metric,
                operator=">=" if high else "<=",
                threshold=threshold,
                value=v,
                margin=margin,
                status=status,
            )


@contextmanager
def report(spec):
    with opened(spec["dataset"], spec["model"], spec["revision"]):
        if spec["version"] != VERSION:
            raise ValueError("Rerun evaluation for this version.")
        with closing(db_open(report_path(spec))) as db:
            r = Report(db)
            if r.spec != spec:
                raise ValueError("Receipt mismatch.")
            yield r


if __name__ == "__main__":
    from .catalog import registry
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("dataset")
    args = parser.parse_args()
    for m in registry(args.dataset):
        with report(prepare(args.dataset, m)) as r:
            print(
                args.dataset, m, r.info["coverage"], r.summary["miou"], r.info["cases"], flush=True
            )
