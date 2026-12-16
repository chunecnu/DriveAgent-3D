"""Regression fixtures use tiny synthetic point arrays, never the workstation data."""

import asyncio
from contextlib import ExitStack
import csv
import io
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np

from drive_agent_3d.seg_eval.sources import Scan, TAXONOMY
from drive_agent_3d.seg_eval.audit import (
    agent,
    build,
    catalog as cat,
    events,
    export,
    report as rp,
    review as rv,
)
from drive_agent_3d.seg_eval.audit.findings import class_evidence

DS = "semantickitti"


class AuditTests(unittest.TestCase):
    def setUp(self):
        self.stack = ExitStack()
        self.addCleanup(self.stack.close)
        self.root = Path(self.stack.enter_context(TemporaryDirectory()))

        def replace(obj, name, value):
            return self.stack.enter_context(patch.object(obj, name, value))

        for module in (rp, cat, build):
            replace(module, "CACHE", self.root)
        replace(cat, "INBOX", self.root)
        replace(rv, "SAVED", self.root / "private")
        replace(agent.st, "session_state", {})
        self.scans = [
            Scan("08", n, n * 0.1, str(n), self.root / "08" / "lidar" / str(n), self.root / "label")
            for n in range(7)
        ]
        replace(build, "inventory", lambda _: {"08": self.scans})
        replace(build.sk, "trajectory", lambda *args: ([np.eye(4)] * 7, None))
        replace(cat, "locate", lambda ds, scene, n, *args: self.scans[n])

        def truth(ds, frame):
            return (
                np.array([[2, 0, 0], [2, 0.04, 0], [2, 0.11, 0], [11, 0, 0], [-41, 0, 0]], dtype="f4"),
                np.array([5, 5, 8, 8, -1], "i1"),
                np.array([17, 17, 0, 0, 0], "i4"),
            )

        self.raw = truth

        def prediction(ds, f, model, *args):
            if model == "new":
                return np.array([5, 0, 8, 0, 5], "i1")
            if model == "missing" and f.n == 3:
                raise FileNotFoundError()
            return np.array([0, 0, 5, 8, 0], "i1")

        for module in (build, cat):
            replace(module, "read_truth", truth)
            replace(module, "prediction", prediction)
        build.build(DS, models=["old", "new", "missing"], target=self.root / (DS + ".sqlite"))
        self.spec = rp.prepare(DS, "old", dict(errors=1))

    def test_discovery_agent_and_no_valid_controls(self):
        from drive_agent_3d.seg_eval.audit import diagnostics

        page = {"数据源": "SemanticKITTI", "页面": "分割评测", "评测模型": "old"}
        reply = agent.local("对行人做无监督聚类", page)
        self.assertIn("1 个漏分片段", reply)
        s = agent.state(DS)
        self.assertEqual(s["cluster"]["unassigned"], 1)
        self.assertEqual(s["cluster"]["events"][0]["errors"], 14)
        self.assertEqual(agent.run(DS, "cluster_open")["frame"], 0)
        self.assertEqual(agent.run(DS, "inspect")["errors"], 2)
        self.assertIn("0 个成功对照", agent.local("给第1个失效事件找成功对照", page))
        self.assertEqual(s["attribute"]["status"], "insufficient")
        with self.assertRaises(ValueError):
            diagnostics.open_result(s, "cluster", 0)
        with self.assertRaises(ValueError):
            agent.run(DS, "cluster", category="road")
        self.assertEqual(
            agent.run(DS, "cluster", model="missing", category="person")["total_events"], 2
        )
        self.assertIsNone(s["attribute"])

    def test_census_replay_and_missing(self):
        from drive_agent_3d.seg_eval.audit import regression

        result = regression.compare(self.spec, "new")
        self.assertEqual(
            (
                result["points"],
                result["corrected"],
                result["new"],
                result["both_wrong"],
                result["changed_wrong"],
            ),
            (28, 14, 7, 7, 0),
        )
        self.assertEqual(result["event_counts"], {"resolved": 1})
        self.assertEqual(result["events"][0]["new_fn"], 7)
        self.assertIsNone(result["paired_ci95"])
        rev = regression.compare(rp.prepare(DS, "new"), "old")
        self.assertEqual(rev["event_counts"], {"new": 1})
        self.assertEqual(rev["new"], 14)
        incomplete = regression.compare(self.spec, "missing")
        self.assertFalse(incomplete["complete"])
        self.assertEqual((incomplete["matched"], incomplete["missing"][0]["n"]), (6, 3))
        self.assertEqual(incomplete["event_counts"], {"persistent": 2})
        partial = regression.compare(rp.prepare(DS, "old", clips=[("08", 1, 2)]), "new")
        self.assertEqual(partial["points"], 8)
        with self.assertRaises(ValueError):
            regression.compare(self.spec, "old")
        with (
            patch.object(cat, "prediction", return_value=np.zeros(5, "i1")),
            self.assertRaises(ValueError),
        ):
            regression.compare(self.spec, "new")
        a = agent.run(DS, "regression", model="old", candidate="new", whole=True)
        self.assertEqual(a["points"], 28)
        self.assertEqual(agent.run(DS, "regression_open")["frame"], 0)
        self.assertEqual(agent.run(DS, "inspect")["fixed"], 1)
        agent.run(DS, "regression_frame_open", rank=2)
        current = agent.run(DS, "inspect")
        self.assertEqual((current["fixed"], current["new"], current["remaining"]), (2, 1, 1))
        self.assertEqual(agent.run(DS, "regression_page", offset=1)["events"], [])
        with self.assertRaises(ValueError):
            agent.run(DS, "save")

    def test_object_event_union_and_missing_frame_break(self):
        from drive_agent_3d.seg_eval.audit import incidents
        with rp.report(self.spec) as r:
            result=incidents.analyze(r,{"classes":[5]})
            z=result["summary"]
            self.assertEqual((z["events"],z["targets"],z["missed"],z["event_frames"]), (1,1,14,7))
            event=result["events"][0]
            self.assertEqual(event["recovery"],None)
            self.assertEqual([v["frame"] for v in incidents.timeline(r,event)],list(range(7)))
            self.assertEqual(incidents.analyze(r,{"classes":[0]})["summary"]["evidence_status"],"no_data")
            self.assertEqual(incidents.analyze(r,{"min_frames":8})["events"],[])
            with self.assertRaises(ValueError):
                incidents.analyze(r,{"codes":[4]})
        with rp.report(rp.prepare(DS,"missing")) as r:
            result=incidents.analyze(r)
            self.assertEqual([(e["first"],e["last"]) for e in result["events"]],[(0,2),(4,6)])
            self.assertEqual(result["summary"]["evidence_status"],"incomplete")

    def test_overlap_not_adjacency_and_rate_support(self):
        from drive_agent_3d.seg_eval.audit import incidents,reliability
        spans=[dict(first=a,last=b) for a,b in [(7,9),(10,13),(3,7),(0,4)]]
        self.assertEqual([len(g) for g in incidents.merged(spans)],[3,1])
        blocks={i:(i,10) for i in range(8)}
        a=reliability.support(DS,blocks,28,80)
        self.assertEqual(a, reliability.support(DS,blocks,28,80))
        self.assertLess(a["ci_low"],35)
        self.assertGreater(a["ci_high"],35)
        with rp.report(self.spec) as r:
            check=dict(category="person",metric="recall",threshold=20,min_samples=20,min_units=5)
            outcome=next(r.assess([check]))
            self.assertEqual((outcome["value"],outcome["units"],outcome["sample_size"],outcome["status"]),(0,1,14,"insufficient"))
            check.update(min_samples=1,min_units=1)
            self.assertEqual(next(r.assess([check]))["status"],"fail")

    def test_ordered_clip_scope(self):
        import sqlite3

        from drive_agent_3d.seg_eval.audit.frame_curve import selected_clips, counts

        native = [("b", 28), ("b", 29), ("a", 0), ("a", 1)]
        clips = selected_clips(native)
        self.assertEqual(clips, [["b", 28, 29], ["a", 0, 1]])
        where, args = rp.scope(dict(clips=clips))
        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.execute("CREATE TABLE frames(scene TEXT, n INTEGER)")
        db.executemany("INSERT INTO frames VALUES (?,?)", native + [("a", 28), ("b", 0), ("c", 1)])
        rows = db.execute("SELECT f.scene, f.n FROM frames f WHERE 1" + where, args)
        self.assertCountEqual(rows, native)

        spec = rp.prepare(DS, "old", clips=[["08", 2, 4]])
        with rp.report(spec) as r:
            self.assertEqual(r.info["expected"], 3)
            self.assertEqual(r.summary["points"], 12)
            self.assertEqual([row[0] for row in counts(spec, "08", 5, len(r.names))], [2, 3, 4])
        for invalid in ([["08", 0, 2], ["08", 2, 5]], [["08", 3, 7]], [["08", 5, 3]]):
            with self.assertRaises(ValueError):
                rp.prepare(DS, "old", clips=invalid)

    def test_valid_count_and_no_union(self):
        with rp.report(self.spec) as r:
            self.assertEqual(r.summary["points"], 28)
            self.assertEqual(r.summary["classes"], 3)
            self.assertIsNone(r.summary["rows"][1]["iou"])
            self.assertAlmostEqual(r.summary["miou"], 100 / 6)
            np.testing.assert_array_equal(r.matrix, r.cube[7:11].sum(0))
            np.testing.assert_array_equal(r.matrix, r.cube[11:15].sum(0))
            self.assertEqual(r.cube[0].sum(), 21)
            self.assertEqual(r.cube[1].sum(), 7)
            v = class_evidence(r, [5])[0]
            self.assertEqual((v["missed_as"], v["fp_from"]), ("car", "road"))
            self.assertIsNone(v["worst_recall"])
            self.assertEqual(sum(t["points"] for t in export.rows(r, "range_pairs", {}, [], [])), 21)
            self.assertEqual(
                list(r.assess([dict(category="person", metric="recall", threshold=1)]))[0]["status"],
                "fail",
            )
            with self.assertRaises(ValueError):
                list(r.assess([dict(metric="fn", threshold=0)]))

    def test_native_frame_series_and_window(self):
        from drive_agent_3d.seg_eval.audit import frame_curve as curve

        self.assertEqual(curve.interval([100, 500], 0, 4070), (100, 500))
        self.assertEqual(curve.interval([0, 0], 0, 4070), (0, 0))
        for window in ([500, 100], [-1, 30], [0, 4071], [False, 8], [0.1, 1], None):
            self.assertEqual(curve.interval(window, 0, 4070), (0, 4070))
        scans = ([n, 20, 16, 10] for n in range(4071))
        selected = list(curve.rows(scans, 100, 500, "person"))
        self.assertEqual([v["n"] for v in selected], list(range(100, 501)))
        self.assertEqual(selected[0]["recall"], 50)
        self.assertEqual(selected[-1]["precision"], 62.5)

        spec = rp.prepare(DS, "missing", scene="08", start=2, end=4)
        with rp.report(spec) as r:
            data = list(curve.counts(spec, "08", 5, len(r.names)))
            self.assertEqual(data, [[2, 2, 1, 0], [3, None, None, None], [4, 2, 1, 0]])
            records = list(curve.rows(data, 2, 4, "person"))
            self.assertEqual(records[0]["recall"], 0)
            self.assertEqual(records[0]["fn"], 2)
            self.assertIsNone(records[1]["recall"])
            self.assertIsNone(records[1]["fn"])
            empty = curve.counts(spec, "08", 1, len(r.names))
            self.assertIsNone(next(curve.rows(empty, 2, 4, r.names[1]))["recall"])
            with self.assertRaises(ValueError):
                list(curve.counts(spec, "03", 5, len(r.names)))

    def test_heatmap_full_taxonomy_and_selection(self):
        from drive_agent_3d.seg_eval.audit import charts

        for dataset in ("nuscenes", "semantickitti", "waymo"):
            names = list(TAXONOMY[dataset])
            matrix = np.zeros((len(names), len(names)))
            np.fill_diagonal(matrix, np.nan)
            matrix[0, -1] = 1234567
            with patch.object(charts.st, "plotly_chart") as chart, patch.object(charts.st, "html"):
                chart.return_value.selection.points = [{"customdata": [0, len(names) - 1]}]
                result = charts.heat(matrix, names, names, "GT", dataset, confusion=True)
                self.assertEqual(result, [0, len(names) - 1])
                fig = chart.call_args.args[0]
                for axis in (fig.layout.xaxis, fig.layout.yaxis):
                    self.assertEqual(list(axis.ticktext), names)
                    self.assertTrue(axis.automargin)
                self.assertGreater(fig.layout.yaxis.range[0], fig.layout.yaxis.range[1])
                np.testing.assert_equal(fig.data[0].z, matrix)
                self.assertEqual(fig.data[0].zmax, 1234567)
        for dark in (True, False):
            scale, legend = charts.confusion_scale(1234567, dark)
            self.assertEqual([n for n, _ in legend], [0, 1, 10, 100, 1000, 10000, 100000, 1000000])
            self.assertEqual((scale[0][0], scale[-1][0]), (0, 1))

    def test_temporal_missing_and_scope(self):
        with rp.report(rp.prepare(DS, "missing")) as r:
            cases = list(r.cases(dict(codes=[11])))
            self.assertEqual([(x["first"], x["last"]) for x in cases], [(0, 2), (4, 6)])
            self.assertEqual(r.identities(), 1)
            self.assertEqual(r.count(dict(codes=[11], unique=True)), 1)
            self.assertEqual(r.info["coverage"]["missing"], 1)
            self.assertEqual(
                list(r.assess([dict(metric="miou", threshold=0)]))[0]["status"], "insufficient"
            )
        with rp.report(rp.prepare(DS, "old", dict(min_points=3))) as r:
            self.assertFalse(r.count(dict(kind="object")))
            self.assertEqual(r.summary["points"], 28)
        with rp.report(rp.prepare(DS, "old", scene="08", start=2, end=4)) as r:
            self.assertEqual(r.summary["points"], 12)
            self.assertEqual(r.count(dict(codes=[11])), 1)
        with self.assertRaises(ValueError):
            rp.prepare(DS, "old", scene="08", start=2, end=8)

    def test_whole_review_keeps_point_order_and_only_scores_labeled_returns(self):
        from base64 import b64decode
        from drive_agent_3d.seg_eval.audit import player

        with rp.report(self.spec) as r, cat.opened(DS, "old") as (db, meta):
            data = cat.aligned(db, meta, "old", "08", 0)
            frame = player.packet(data)
            packed = np.frombuffer(b64decode(frame["labels"]), dtype="u1").reshape(-1, 3)
            np.testing.assert_array_equal(packed[:, 0], [5, 5, 8, 8, 255])
            np.testing.assert_array_equal(packed[:, 1], [0, 0, 5, 8, 0])
            np.testing.assert_array_equal(packed[:, 2], [1, 1, 1, 3, 0])
            self.assertEqual(frame["hits"], 3)
            self.assertEqual(len(b64decode(frame["q"])), 5 * 6)
            stats = rv.point_summary(*data[2:4], r.names)
            self.assertEqual((stats["correct"], stats["errors"], stats["ignored"]), (1, 3, 1))
            self.assertEqual(stats["accuracy"], 25.0)
            self.assertAlmostEqual(stats["miou"], r.summary["miou"])
            self.assertEqual(stats["transitions"], [
                dict(truth="person", prediction="car", points=2),
                dict(truth="road", prediction="person", points=1),
            ])
            case = next(r.cases(dict(codes=[11])))
            _, area, bad = rv.view_data(db, meta, "old", case, 0)
            part = rv.point_summary(*data[2:4], r.names, bad)
            self.assertEqual(part["errors"], 2)
            self.assertEqual(part["transitions"], stats["transitions"][:1])
            self.assertEqual(player.packet(data, area, bad, case)["hits"], 2)

    def test_whole_navigation_respects_scope_and_skips_unavailable_scans(self):
        spec = rp.prepare(DS, "old", scene="08", start=1, end=5)
        with rp.report(spec) as r, cat.opened(DS, "old") as (db, _):
            self.assertEqual(rv.frame_addresses(r, db, "old"), [("08", n) for n in range(1, 6)])
            self.assertEqual(rv.frame_addresses(r, db, "missing"), [("08", n) for n in (1, 2, 4, 5)])
        spec = rp.prepare(DS, "missing", clips=[["08", 2, 4]])
        with rp.report(spec) as r, cat.opened(DS, "missing") as (db, _):
            self.assertEqual(rv.frame_addresses(r, db, "missing"), [("08", 2), ("08", 4)])
        for names in TAXONOMY.values():
            gt = np.array([0, len(names) - 1, -1], dtype="i1")
            pred = np.array([0, len(names) - 1, 0], dtype="i1")
            perfect = rv.point_summary(gt, pred, names)
            self.assertEqual((perfect["miou"], perfect["errors"], perfect["ignored"]), (100, 0, 1))
            self.assertEqual(perfect["transitions"], [])
            self.assertIsNone(rv.point_summary(gt[2:], pred[2:], names)["accuracy"])

    def test_agent_distinguishes_frame_and_case(self):
        page = {"数据源": "SemanticKITTI", "页面": "分割评测", "评测模型": "old"}
        with rp.report(self.spec) as r:
            agent.choose(DS, r)
            c = next(r.cases(dict(codes=[11])))
            agent.select(agent.state(DS), 0, c)
        self.assertEqual(agent.run(DS, "inspect")["errors"], 2)
        self.assertIn("正确 1", agent.local("打开第0帧整帧对比", page))
        text = agent.local("这一帧的错误点原来是什么，预测成了什么？", page)
        self.assertIn("person → car", text)
        self.assertIn("road → person", text)
        self.assertEqual(agent.run(DS, "inspect")["errors"], 3)
        with self.assertRaises(ValueError):
            agent.run(DS, "compare_frame", start=7)
        self.assertEqual(agent.state(DS)["frame_review"]["n"], 0)
        with self.assertRaises(ValueError):
            agent.run(DS, "save")
        agent.select(agent.state(DS), 0, c)
        self.assertNotIn("frame_review", agent.state(DS))
        self.assertEqual(agent.run(DS, "inspect")["errors"], 2)

    def test_empty_counts_are_not_an_acceptance_pass(self):
        with rp.report(self.spec) as r:
            checks = [
                dict(metric="fn", category="car", threshold=0),
                dict(metric="fp", category="car", threshold=0),
                dict(metric="fp", category="road", band="10-20", threshold=0),
                dict(metric="fn", category="road", band="10-20", threshold=0),
                dict(metric="fp", category="person", band="70+", threshold=0),
            ]
            got = [(v["status"], v["value"]) for v in r.assess(checks)]
        self.assertEqual(got, [("insufficient", None), ("fail", 14), ("insufficient", None),
                               ("pass", 0), ("insufficient", None)])

    def test_ties_do_not_pick_the_smallest_label(self):
        from drive_agent_3d.seg_eval.metrics import dominant
        from drive_agent_3d.seg_eval.temporal import stability

        self.assertIsNone(dominant(np.array([1, 0, 1])))
        self.assertIsNone(dominant(np.array([0, 0])))
        self.assertEqual(dominant(np.array([0, 2])), 1)
        run = [
            dict(n=i, time=i / 10, major_b=c, recall_b=r, distance=4)
            for i, (c, r) in enumerate([(1, 100), (None, 50), (0, 0), (1, 100)])
        ]
        stats = stability(run, "b", 0.18)
        self.assertEqual((stats["flips"], stats["transitions"]), (1, 1))
        self.assertEqual(stats["recovery_s"], [0.1])
        with rp.report(rp.prepare(DS, "new")) as r:
            self.assertFalse(r.count(dict(kind="object", codes=[3])))
            track = next(export.rows(r, "tracks", {}, [], []))
            self.assertEqual(track["transitions"], 0)
            self.assertIsNone(track["flip_percent"])
            self.assertIsNone(next(export.rows(r, "objects", {}, [], []))["major"])

    def test_retest_agent_reads_saved_region_instead_of_reselecting_pair(self):
        with rp.report(self.spec) as r:
            agent.choose(DS, r)
            case = next(r.cases(dict(kind="pair", cls=8)))
            item = rv.save(self.spec, case)
        s = agent.state(DS)
        agent.select(s, 0, case)
        s["changes"] = dict(key=item["key"], model="new")
        result = agent.run(DS, "inspect")
        self.assertEqual((result["region"], result["errors"], result["fixed"],
                          result["new"], result["remaining"]), (2, 1, 1, 1, 0))
        self.assertEqual(result["transitions"], [dict(truth="road", prediction="car", points=1)])
        with cat.opened(DS, "new") as (db, meta):
            data = cat.aligned(db, meta, "new", "08", case["focus"])
            _, masks = rv.saved_frame(s["changes"], case, data)
            self.assertEqual([int(x.sum()) for x in masks], [1, 1, 0])
            with self.assertRaises(ValueError):
                rv.saved_frame(s["changes"], {**case, "scene": "07"}, data)
        s["current"] = 1 if case["focus"] != 1 else 2
        with self.assertRaises(ValueError):
            agent.run(DS, "inspect")

    def test_invalid_scope_does_not_turn_into_the_whole_archive(self):
        for scene, lo, hi in (("", None, None), ("08", True, 3), ("08", 1.5, 3)):
            with self.assertRaises(ValueError):
                rp.prepare(DS, "old", scene=scene, start=lo, end=hi)

    def test_revision_covers_instance_ownership(self):
        target = self.root / "other.sqlite"
        with patch.object(build.Objects, "groups", return_value=()):
            build.build(DS, models=["old", "new", "missing"], target=target)
        from contextlib import closing

        with closing(cat.db_open(target)) as db:
            self.assertNotEqual(self.spec["revision"], cat.meta_of(db, DS)["revision"])

    def test_chart_selection_can_be_inspected_and_compared(self):
        from drive_agent_3d.seg_eval.audit.charts import point_case

        with rp.report(self.spec) as r:
            agent.choose(DS, r)
            case = point_case("08", 0, 5, 2, 2, group="0-10")
            agent.select(agent.state(DS), -1, case)
        result = agent.run(DS, "inspect")
        self.assertEqual(result["errors"], 2)
        self.assertIsNone(result["case"]["priority"])
        self.assertIsNone(result["case"]["case_id"])
        self.assertEqual(result["case"]["codes"], "")
        self.assertIsInstance(agent.run(DS, "similar")["results"], list)
        # Previously saved chart selections have no rank, score or geometry.
        for key in ("x", "y", "distance", "cells", "score"):
            case.pop(key)
        self.assertEqual(agent.run(DS, "inspect")["region"], 2)
        self.assertIsInstance(agent.run(DS, "similar")["results"], list)

    def test_saved_pair_and_fp_respect_point_group(self):
        from drive_agent_3d.seg_eval.audit.charts import point_case

        with cat.opened(DS, "old") as (db, meta):
            for opts in (dict(dest=5), dict(fp=True)):
                case = point_case("08", 0, 8, 0, 1, group="10-20", **opts)
                _, _, errors = rv.view_data(db, meta, "old", case, 0)
                self.assertFalse(errors.any())

    def test_no_silent_scope_expansion_or_stale_frame(self):
        agent.state(DS)["current"] = 6
        with rp.report(self.spec) as r:
            agent.choose(DS, r)
        self.assertNotIn("current", agent.state(DS))
        with self.assertRaises(ValueError):
            agent.run(DS, "summary", model="old", start=0, end=1, whole=True)
        with self.assertRaises(ValueError):
            events.Rules(front_only=1)

    def test_combined_conditions_break_gaps_and_respect_privacy(self):
        from drive_agent_3d.seg_eval.audit import conditions as cond, incidents

        with patch.object(cond, "MANUAL", self.root), rp.report(self.spec) as r:
            (self.root / "semantickitti.json").write_text(
                json.dumps(
                    [dict(scene="08", first=a, last=b, tags=["night"]) for a, b in [(0, 2), (4, 6)]]
                )
            )
            q = dict(tags=["night", "points_1-5", "front"], codes=[11], max_points=2)
            subset = incidents.analyze(r, q)
            self.assertEqual([(v["first"], v["last"]) for v in subset["events"]], [(0, 2), (4, 6)])
            self.assertEqual(subset["summary"]["sample_size"], 6)
            self.assertEqual(subset["provenance"]["environment_sources"], {"night": ["manual"]})
            with patch.object(cond, "public_site", return_value=True):
                self.assertEqual(incidents.analyze(r, q)["summary"]["sample_size"], 0)
            with self.assertRaises(ValueError):
                incidents.analyze(r, dict(tags=["left", "front"]))
            with self.assertRaises(ValueError):
                incidents.analyze(r, dict(tags=["invented"]))
            with patch.object(cond, "MANUAL", self.root):
                out = agent.run(
                    DS, "events", model="old", tags=["night"], category="person", max_points=2
                )
                self.assertEqual(out["summary"]["events"], 2)
            self.assertEqual(
                incidents.analyze(r, dict(tags=["moving"]))["summary"]["sample_size"], 0
            )
            self.assertGreater(
                incidents.analyze(r, dict(tags=["steady"]))["summary"]["sample_size"], 0
            )
            self.assertEqual(
                incidents.analyze(r, dict(tags=["front", "stopped"]))["summary"]["sample_size"], 6
            )

    def test_long_tail_validation_and_agent(self):
        from drive_agent_3d.seg_eval.audit import long_tail as lt, conditions

        self.assertAlmostEqual(lt.sign_p(5, 5), 1 / 32)
        self.assertEqual(
            lt._test(
                {1: (3, 6), 2: (0, 4), 3: (5, 5)}, {1: (3, 3), 2: (0, 2), 3: (5, 5)}, {1, 2, 3}
            ),
            (1, 0, 0.5),
        )
        page = {"页面": "分割评测", "数据源": "SemanticKITTI", "评测模型": "old"}
        data = agent.run(DS, "discover", model="old", category="person")
        self.assertEqual(data["summary"]["cohort_observations"], 7)
        self.assertEqual(data["summary"]["candidates"], 0)
        self.assertIn("0 个长尾组合", agent.local("发现行人长尾组合", page))
        from drive_agent_3d.seg_eval.commands import handle

        reply = handle("查找夜间行人连续全漏事件", page, [], "zh")
        self.assertIn("缺少「夜间」标注", reply["content"])
        self.assertNotIn("0 个事件", reply["content"])
        self.assertEqual(
            conditions.intrinsic(dict(x=-20, y=0, distance=20, points=10)),
            ("range_20-30", "points_6-10", "rear"),
        )
        with self.assertRaises(ValueError):
            agent.run(DS, "tail_open", rank=1)
        with self.assertRaises(ValueError):
            agent.run(DS, "discover", share=0)

    def test_merged_span_does_not_count_recovered_frames_as_sustained_misses(self):
        from drive_agent_3d.seg_eval.audit import incidents

        part = [
            dict(n=10 + i, time=i / 10, hits=hit) for i, hit in enumerate([0, 0, 4, 0, 0, 0, 1])
        ]
        stats = incidents._miss_streak(part)
        self.assertEqual(stats["fully_missed_frames"], 5)
        self.assertEqual(stats["longest_miss_frames"], 3)
        self.assertEqual(stats["longest_miss_first"], 13)
        self.assertEqual(stats["longest_miss_last"], 15)
        self.assertAlmostEqual(stats["longest_miss_span_s"], 0.2)
        self.assertIsNone(incidents._miss_streak(part[2:3])["longest_miss_first"])
        row = agent.run(DS, "events", model="old", category="person")["results"][0]
        self.assertEqual((row["fully_missed_frames"], row["longest_miss_frames"]), (7, 7))
        self.assertAlmostEqual(row["longest_miss_span_s"], 0.6)

    def test_scene_keywords_are_scoped_clues(self):
        from drive_agent_3d.seg_eval.audit import conditions as cond

        p = self.root / "scene.json"
        p.write_text(
            json.dumps(
                [
                    {"name": "08", "description": "Night, parked construction vehicles, training"},
                    {"name": "other", "description": "At intersection"},
                ]
            )
        )
        with patch.object(cond, "inputs", return_value=(p, None)):
            env = cond.Environment(self.spec)
            cat = env.catalog()
            self.assertEqual(cat["description_tags"], ["construction", "night"])
            self.assertNotIn("rain", cat["tags"])
            self.assertNotIn("intersection", cat["tags"])
            self.assertIn("描述含 construction", env.label("construction"))
            self.assertEqual(cat["environment_coverage"]["night"], dict(scenes=1, valid_scans=7))
            self.assertIsNone(env.problem(["night", "construction"]))

    def test_environment_catalog_matches_report_scope_and_observed_frames(self):
        from drive_agent_3d.seg_eval.audit import conditions as cond

        with patch.object(cond, "MANUAL", self.root):
            self.assertFalse(
                cond.ENV.keys() & agent.run(DS, "tag_catalog", model="old")["tags"].keys()
            )
            (self.root / "semantickitti.json").write_text(
                json.dumps(
                    [
                        dict(scene="08", first=0, last=2, tags=["night"]),
                        dict(scene="08", first=3, last=3, tags=["construction"]),
                        dict(scene="08", first=4, last=6, tags=["intersection"]),
                        dict(scene="other", tags=["fog"]),
                    ]
                )
            )
            catalog = agent.run(DS, "tag_catalog", model="missing")
            self.assertEqual(
                catalog["environment_coverage"]["night"], dict(scenes=1, valid_scans=3)
            )
            self.assertEqual(catalog["manual_tags"], ["intersection", "night"])
            self.assertNotIn("construction", catalog["tags"])
            self.assertIn("front", catalog["tags"])
            spec = rp.prepare(DS, "old", clips=[["08", 0, 2]])
            self.assertEqual(cond.Environment(spec).catalog()["manual_tags"], ["night"])
            with rp.report(spec) as r:
                agent.choose(DS, r)
            page = {"数据源": "SemanticKITTI", "评测模型": "old"}
            self.assertEqual(agent.run(DS, "tag_catalog", page=page)["manual_tags"], ["night"])
            self.assertEqual(
                agent.run(DS, "tag_catalog", page=page, whole=True)["manual_tags"],
                ["construction", "intersection", "night"],
            )
            with patch.object(cond, "public_site", return_value=True):
                self.assertFalse(cond.Environment(spec).catalog()["manual_tags"])

    def test_unavailable_environment_does_not_replace_valid_results(self):
        from drive_agent_3d.seg_eval.audit import conditions as cond, incidents

        with patch.object(cond, "MANUAL", self.root):
            result = agent.run(DS, "events", model="old", category="person", order="span")
            self.assertEqual(result["summary"]["events"], 1)
            state = agent.state(DS)
            previous = state["event_result"]
            tags = ["intersection", "night", "construction"]
            for action in ("events", "discover"):
                with self.assertRaisesRegex(ValueError, "缺少"):
                    agent.run(
                        DS, action, model="old", tags=tags, codes=list(incidents.OBJECT_CODES)
                    )
                self.assertIs(state["event_result"], previous)
                self.assertEqual(state["event_query"]["order"], "span")
                self.assertFalse(state["event_query"]["tags"])
            (self.root / "semantickitti.json").write_text(
                json.dumps(
                    [
                        dict(scene="08", first=0, last=2, tags=["night"]),
                        dict(scene="08", first=3, last=6, tags=["intersection"]),
                    ]
                )
            )
            with self.assertRaisesRegex(ValueError, "没有同时标注"):
                agent.run(DS, "events", model="old", tags=["night", "intersection"])
            valid = agent.run(
                DS, "events", model="old", category="person", tags=["night"], codes=[8]
            )
            self.assertEqual(valid["summary"]["sample_size"], 3)
            self.assertEqual(valid["summary"]["events"], 0)
            empty = agent.run(DS, "events", model="old", category="car", tags=["night"])
            self.assertEqual(empty["summary"]["sample_size"], 0)
            self.assertIn("Cannot assess", empty["scope"])
            self.assertNotIn("Cannot assess", valid["scope"])

    def test_event_or_filter_context_export_and_unknown(self):
        from drive_agent_3d.seg_eval.audit import conditions
        from drive_agent_3d.seg_eval.commands import handle

        page = {"页面": "分割评测", "数据源": "SemanticKITTI", "评测模型": "old"}
        tags = [
            dict(scene="08", first=0, last=2, tags=["night"]),
            dict(scene="08", first=2, last=4, tags=["rain"]),
        ]
        with patch.object(conditions, "MANUAL", self.root):
            (self.root / (DS + ".json")).write_text(json.dumps(tags))
            state = agent.state(DS)
            for op, expected in [("或", 5), ("和", 1)]:
                reply = handle("查找夜间" + op + "雨天行人失效事件", page, [], "zh")
                self.assertIn("个事件", reply["content"])
                z = state["event_result"]["summary"]
                self.assertEqual(z["sample_size"], expected)
                self.assertEqual(z["missed"], expected * 2)
                receipt = agent.run(DS, "export", fmt="json")
                self.assertEqual(receipt["matching"], z["events"])
                self.assertEqual(receipt["source_segments"], z["cases"])
                target = self.root / "filtered.json"
                counts = export.export(
                    state["spec"],
                    target,
                    "json",
                    ["cases", "events"],
                    filters=state["filters"],
                    event_query=state["event_query"],
                )
                manifest = json.loads(target.read_text())["manifest"]
                self.assertEqual(counts["events"], receipt["matching"])
                self.assertEqual(counts["cases"], receipt["raw_case_count"])
                self.assertEqual(manifest["event_counts"]["query_id"], receipt["query_id"])
                for field in ("matching", "matching_unit", "raw_case_count"):
                    self.assertEqual(manifest[field], receipt[field])
                reply = handle("发现行人长尾组合", page, [], "zh")
                self.assertIn(f"{expected} 个实例帧", reply["content"])
            previous = state["tail_result"]
            self.assertIn("缺少", handle("查找夜间或路口行人失效事件", page, [], "zh")["content"])
            self.assertIs(previous, state["tail_result"])
            self.assertIn("冲突", handle("查找左侧和右侧行人失效事件", page, [], "zh")["content"])
            z = agent.run(DS, "discover", whole=True, model="old")["summary"]
            self.assertEqual(z["cohort_observations"], 7)

    def test_any_missed_points_include_high_recall_and_sort_is_not_a_filter(self):
        page = {"页面": "分割评测", "数据源": "SemanticKITTI", "评测模型": "new"}
        state = agent.state(DS)
        for q, count in [("查找行人漏分事件", 7), ("查找行人完全漏分事件", 0)]:
            self.assertIn("个事件", agent.local(q, page))
            self.assertEqual(state["event_result"]["summary"]["missed"], count)
        agent.local("查找行人失效事件按漏分点数排序", page)
        self.assertEqual(state["event_query"]["codes"], [])
        self.assertEqual(state["event_query"]["order"], "errors")
        with self.assertRaises(ValueError):
            agent.run(DS, "events", model="old", whole=True, scene="08")

    def test_corrupt_archive_isolated_from_valid_retest(self):
        from drive_agent_3d.seg_eval.audit import batch

        agent.run(DS, "events", model="old", category="person")
        key = agent.run(DS, "event_save", rank=1)["saved"]
        bad = "f" * 20
        (rv.SAVED / (bad + ".zip")).write_bytes(b"broken index")
        data = agent.run(DS, "saved")
        self.assertEqual((data["total"], data["skipped_unreadable"]), (1, 1))
        for keys in [[key], [bad, key], None]:
            result = agent.run(DS, "retest", saved_ids=keys, candidate="new")
            self.assertEqual((result["complete"], result["skipped_unreadable"]), (1, 1))
        self.assertEqual(batch.measure(DS, "new", [bad, key])["complete"], 1)
        with self.assertRaises(ValueError):
            agent.run(DS, "retest", saved_ids=[bad], candidate="new")
        with self.assertRaises(ValueError):
            agent.run(DS, "retest_page")

    def test_receipt_and_track_identity_follow_different_inputs(self):
        from drive_agent_3d.seg_eval.audit import long_tail

        base = dict(model="old", whole=True, category="person")
        a = agent.run(DS, "events", **base)
        b = agent.run(DS, "events", **base, min_tracks=50000)
        c = agent.run(DS, "events", **base, min_tracks=5, min_units=5, min_samples=20)
        self.assertNotEqual(a["summary"]["query_id"], b["summary"]["query_id"])
        self.assertEqual(a["summary"]["query_id"], c["summary"]["query_id"])
        self.assertEqual(a["results"], b["results"])
        self.assertEqual(
            long_tail.options(
                dict(
                    min_units=5,
                    min_tracks=5,
                    min_samples=20,
                    split_by="default",
                    tags=["rear", "busy", "busy"],
                )
            ),
            {"tags": ["busy", "rear"]},
        )
        split = agent.run(DS, "discover", **base, split_by="instance")["summary"]
        self.assertEqual(split["overlap_tracks"], 0)
        self.assertEqual(split["unit"], "instance")
        self.assertEqual(split["discovery_tracks"] + split["validation_tracks"], 1)
        self.assertEqual(split["replicated"], 0)
        with self.assertRaises(ValueError):
            agent.run(DS, "discover", **base, split_by="invalid")

    def test_holdout_controls_exclude_selection_and_unmatched_bins(self):
        from drive_agent_3d.seg_eval.audit.long_tail import Controls

        groups = Controls()
        key = (5, ("near", "busy"))
        for density, busy, miss in [
            ("sparse", 1, 1),
            ("dense", 1, 0),
            ("dense", 1, 0),
            ("dense", 0, 1),
        ]:
            groups.add(5, "near", density, [key[1]] if busy else [], miss)
        groups.add(5, "far", "sparse", [], 0)
        groups.add(6, "near", "dense", [], 0)
        v = groups.compare(key, (1, 3), 20)
        self.assertAlmostEqual(v["range_gap_pp"], -200 / 3)
        self.assertEqual(v["range_reversal"], 1)
        self.assertEqual((v["density_matched_n"], v["density_control_n"]), (3, 2))
        self.assertAlmostEqual(v["density_gap_pp"], -100 / 3)
        self.assertEqual((v["joint_matched_n"], v["joint_gap_pp"]), (2, -100))
        empty = groups.compare((7, ("near", "busy")), (0, 0), None)
        for k in ("range_gap_pp", "range_reversal", "joint_gap_pp", "density_gap_pp"):
            self.assertIsNone(empty[k])

    def test_filter_denominators_and_edges(self):
        from drive_agent_3d.seg_eval.audit import conditions

        sample = dict(
            scene="08", cls=5, uid="1", n=1, time=0, points=20, distance=10.0, x=10.0, y=0.0
        )
        with patch.object(events, "observations", lambda *a: [sample]):
            counts = [
                sum(
                    len(part)
                    for part in events.track_runs(None, {"dataset": DS}, "old", "", [], rule)
                )
                for rule in (
                    events.Rules(max_distance=10),
                    events.Rules(min_distance=10, max_distance=20),
                )
            ]
            self.assertEqual(counts, [0, 1])
            self.assertEqual(conditions.intrinsic(sample)[0], "range_10-20")
        self.assertEqual(conditions.sector(1, 2), "left")
        for tags, codes, total, inside, non_event, outside in [
            ([], [], 14, 14, 0, 0),
            ([], [2], 14, 0, 14, 0),
            (["rear"], [], 14, 0, 0, 14),
        ]:
            z = agent.run(
                DS, "events", model="old", whole=True, category="person", tags=tags, codes=codes
            )["summary"]
            self.assertEqual(
                (z["scope_fn"], z["missed"], z["non_event_fn"], z["outside_cohort_fn"]),
                (total, inside, non_event, outside),
            )
        with self.assertRaises(ValueError):
            agent.run(DS, "events", whole=True, model="old", scene="08")

    def test_segmented_session_atomic_save_and_batch_lifecycle(self):
        store = {}
        opts = dict(model="old", category="person", whole=True)
        with (
            patch.object(agent, "private", return_value=store),
            patch.object(rv, "SEGMENT_SIZE", 2),
        ):
            lead = agent.run(DS, "events", **opts)["results"][0]
            key = agent.run(DS, "event_save", rank=1)["saved"]
            info = rv.manifest(key, store)
            self.assertEqual([p["frames"] for p in info["segments"]], [2, 2, 2, 1])
            self.assertTrue(all(p["parent"] == lead["event_id"] for p in info["segments"]))
            with patch.object(rv, "SESSION_CASES", 1):
                self.assertEqual(agent.run(DS, "event_save", rank=1)["saved"], key)
                with self.assertRaises(ValueError):
                    rv.save(info["spec"], dict(info["case"], last=0), private=store)
            prior = store.copy()
            with patch.object(rv, "SESSION_BYTES", 20), self.assertRaises(ValueError):
                agent.run(DS, "event_save", rank=1)
            self.assertEqual(store, prior)
            result = agent.run(DS, "retest", candidate="new", saved_ids=[key])
            self.assertEqual(
                (result["cases"], result["complete"], result["groups"][0]["fixed"]), (1, 1, 7)
            )
            agent.run(DS, "retest_open", saved_ids=[key])
            agent.run(DS, "events", **opts)
            self.assertEqual(agent.run(DS, "retest_page")["groups"], result["groups"])
            self.assertNotIn("changes", agent.state(DS))
            agent.run(DS, "events", model="new", whole=True)
            with self.assertRaises(ValueError):
                agent.run(DS, "retest_page")

    def test_local_events(self):
        page = {"页面": "分割评测", "数据源": "SemanticKITTI", "评测模型": "old"}
        for q in (
            "归并全验证集行人连续全漏事件",
            "查找前方30米内连续至少3帧全漏的行人事件，按持续时间排序",
        ):
            self.assertIn("1 个事件", agent.local(q, page))
            self.assertIn("定位第 0 帧", agent.local("打开第 1 个事件的最差帧", page))
            self.assertIn("真值点", agent.local("查看当前事件证据", page))
        self.assertIsNone(agent.local("归并我自定义条件事件", page))

    def test_retest_full_miss_intervals(self):
        from drive_agent_3d.seg_eval.audit import batch

        self.assertEqual(batch._miss_runs([0, 1, 2, 4, 7, 8]), [[0, 2], [4, 4], [7, 8]])
        with rp.report(self.spec) as r:
            example = next(r.cases(dict(codes=[11])))
            rv.save(self.spec, example)
        keys = [v["key"] for v in rv.saved(DS)]
        same = batch.measure(DS, "old", keys)["rows"][0]
        self.assertEqual((same["tested"], same["original_correct"]), (14, 0))
        self.assertEqual((same["full_miss_ranges"], same["longest_full_miss"]), ("0–6", 7))
        missing = batch.measure(DS, "missing", keys)["rows"][0]
        self.assertEqual((missing["tested"], missing["original_correct"]), (12, 0))
        self.assertIsNone(missing["longest_full_miss"])
        self.assertIsNone(missing["full_miss_ranges"])

    def test_full_event_retest_and_evidence(self):
        from drive_agent_3d.seg_eval.audit import batch

        res = agent.run(
            DS,
            "events",
            whole=True,
            model="old",
            category="person",
            codes=[11],
            minimum=3,
        )
        e = res["results"][0]
        self.assertEqual(res["summary"]["missed"], 14)
        self.assertEqual(agent.run(DS, "event_open", event_id=e["event_id"])["frame"], 0)
        self.assertEqual(agent.run(DS, "event_evidence", limit=3)["next_offset"], 3)
        with self.assertRaises(ValueError):
            agent.run(DS, "event_open", target="recovery")
        key = agent.run(DS, "event_save")["saved"]
        s = agent.state(DS)
        with rp.report(self.spec) as r:
            raw = next(r.cases(dict(codes=[11])))
            rv.save(self.spec, raw)
        with patch.object(rv, "aligned", wraps=rv.aligned) as read:
            out = agent.run(DS, "retest", candidate="new", limit=1)
            self.assertEqual(read.call_count, 7)
        self.assertEqual(out["cases"], 2)
        self.assertEqual(out["groups"][0]["fixed"], 7)
        self.assertEqual(out["groups"][0]["tested"], 14)
        self.assertEqual(out["groups"][0]["original_correct"], 0)
        self.assertEqual(out["rows"][0]["longest_full_miss"], 0)
        self.assertEqual(agent.run(DS, "retest_page", offset=1)["rows"][0]["remaining"], 7)
        self.assertEqual(agent.run(DS, "retest_open", saved_ids=[key])["frame"], 0)
        with self.assertRaises(ValueError):
            agent.run(DS, "retest", candidate="new", saved_ids=[])
        saved_keys = [v["key"] for v in rv.saved(DS)]
        partial = batch.measure(DS, "missing", saved_keys)
        self.assertEqual((partial["incomplete"], partial["groups"][0]["aligned_frames"]), (2, 6))
        for fmt in ("csv", "xlsx", "json", "parquet", "html"):
            target = self.root / ("out." + fmt)
            counts = export.export(
                s["spec"],
                target,
                fmt,
                ["events", "batch", "retest"],
                event_query=s["event_query"],
                event_id=e["event_id"],
                batch=s["batch"],
            )
            if fmt == "html":
                html = target.read_text()
                self.assertIn(e["event_id"], html)
                self.assertIn("tab-batch", html)
            else:
                self.assertEqual(counts["events"], 1)
                self.assertEqual(counts["batch"], 1)
                self.assertEqual(counts["retest"], 2)
        self.assertIn("event_id", agent.tools({})[0].params_json_schema["properties"])

    def test_bulk_retest_no_twenty_case_truncation(self):
        with rp.report(self.spec) as r:
            agent.choose(DS, r)
            raw = next(r.cases(dict(codes=[11])))
            stash = {}
            for i in range(23):
                rv.save(self.spec, dict(raw, id=i + 1), private=stash)
        with patch.object(agent, "private", return_value=stash):
            out = agent.run(DS, "retest", candidate="new", limit=20)
            self.assertEqual((out["complete"], out["next_offset"]), (23, 20))
            self.assertEqual(out["groups"][0]["remaining"], 7)
            self.assertEqual(len(agent.run(DS, "retest_page", offset=20)["rows"]), 3)

    def test_masks_and_retest(self):
        with rp.report(self.spec) as r, cat.opened(DS, "old") as (db, meta):
            case = next(r.cases(dict(codes=[11])))
            data, area, mask = rv.view_data(db, meta, "old", case, 0)
            self.assertEqual(mask.tolist(), [True, True, False, False, False])
            self.assertEqual(rv.exact_roi(data[2], data[3], r.names, [1, 0, 1, 0, 1])["points"], 2)
            for kind in ("edge", "fp", "pair"):
                c = next(r.cases(dict(kind=kind, cls=5)))
                self.assertEqual(rv.view_data(db, meta, "old", c, c["focus"])[2].sum(), c["errors"])
            rec = rv.save(self.spec, case)
            self.assertEqual(next(rv.saved(DS))["key"], rec["key"])
            new = next(rv.retest(DS, "new", [rec["key"]]))
            self.assertEqual((new["fixed"], new["new"], new["remaining"]), (7, 0, 7))
            partial = next(rv.retest(DS, "missing", [rec["key"]]))
            self.assertEqual(partial["status"], "incomplete")
            with rv.archive(rec["key"]) as z, self.assertRaises(ValueError):
                rv.changed(z, rec["records"][0], case, data[1][::-1], data[2], data[3])
            pair = next(r.cases(dict(kind="pair", cls=8)))
            pair_id = rv.save(self.spec, pair)["key"]
            pair_result = next(rv.retest(DS, "new", [pair_id]))
            self.assertEqual((pair_result["fixed"], pair_result["new"]), (1, 1))
            with rv.archive(pair_id) as z:
                record = json.loads(z.read("manifest.json"))["records"][0]
                changed = rv.changed(z, record, pair, data[1], data[2], np.zeros(5))
                self.assertEqual(tuple(int(m.sum()) for m in changed), (0, 1, 1))
        with self.assertRaises(ValueError):
            rv.archive("../abc")
        with (
            patch.object(cat, "prediction", return_value=np.zeros(5, "i1")),
            self.assertRaises(ValueError),
        ):
            with cat.opened(DS, "old") as (db, meta):
                cat.aligned(db, meta, "old", "08", 1)

    def test_all_six_formats_and_shards(self):
        from openpyxl import load_workbook
        import pyarrow.parquet as pq

        for fmt in export.FORMATS:
            path = self.root / ("result." + export.suffix(fmt))
            counts = export.export(self.spec, path, fmt, size=3, filters=dict(codes=[11]))
            self.assertEqual(counts["classes"], 19)
            self.assertEqual(counts["cases"], 1)
            self.assertEqual(counts["frames"], 7)
            if fmt in ("csv", "parquet"):
                with ZipFile(path) as z:
                    self.assertIsNone(z.testzip())
                    parts = [k for k in z.namelist() if k.startswith("frames-")]
                    self.assertEqual(len(parts), 3)
                    self.assertEqual(json.loads(z.read("manifest.json"))["row_counts"], counts)
                    if fmt == "csv":
                        self.assertEqual(
                            len(
                                list(
                                    csv.DictReader(io.StringIO(z.read(parts[-1]).decode("utf-8-sig")))
                                )
                            ),
                            1,
                        )
                    else:
                        self.assertEqual(
                            pq.read_table(io.BytesIO(z.read(parts[-1])))["n"].to_pylist(), [6]
                        )
            elif fmt == "json":
                self.assertEqual(len(json.loads(path.read_text())["tables"]["frame_classes"]), 7 * 19)
            elif fmt == "xlsx":
                wb = load_workbook(path, read_only=True)
                self.assertIn("frames_3", wb.sheetnames)
                wb.close()
            elif fmt == "html":
                self.assertIn("mIoU", path.read_text())
            elif fmt == "pdf":
                self.assertTrue(path.read_bytes().startswith(b"%PDF"))
        self.assertEqual(export.clean("=abc"), "'=abc")

    def test_diagnostic_publication(self):
        from drive_agent_3d.seg_eval.audit import diagnosis, plates

        with rp.report(self.spec) as r:
            f = diagnosis.point_facts(r, {"classes": [5]})
            self.assertEqual(f["errors"], 21)
            self.assertEqual(f["pairs"][0]["n"], 14)
            self.assertEqual(f["pairs"][0]["dest"], "car")
            a = diagnosis.select_examples(r, f, {"classes": [5], "codes": [11]})
            self.assertEqual(len(a), 1)
            plate = plates.plate(r, a[0], hero=True)
            self.assertEqual(plate["error"], 2)
            self.assertEqual(sum(x - y for n, x, y in plate["trace"]), 14)
            self.assertEqual(plate["details"], [("car", 2)])
            self.assertEqual(set(plate["images"]), {"plan", "detail", "hero"})
            fp = next(r.cases({"cls": 5, "kind": "fp"}))
            self.assertEqual(plates.plate(r, fp)["details"], [("road", 1)])
            self.assertEqual(diagnosis.select_examples(r, f, {"id": -1}, focus=a[0]["id"]), [])
        out = self.root / "review.html"
        export.export(self.spec, out, "html", filters={"codes": [11], "classes": [5]})
        contents = out.read_text()
        self.assertIn("行人连续 7 帧全漏", contents)
        from html.parser import HTMLParser

        class Links(HTMLParser):
            def __init__(self):
                super().__init__()
                self.targets = set()
                self.anchors = set()

            def handle_starttag(self, tag, attrs):
                values = dict(attrs)
                if tag == "a":
                    self.targets.add(values["href"].removeprefix("#"))
                if "id" in values:
                    self.anchors.add(values["id"])

        links = Links()
        links.feed(contents)
        self.assertIn("返回目录", contents)
        self.assertIn("case0", links.targets)
        self.assertNotIn("case1", links.targets)
        self.assertTrue(links.targets <= links.anchors)
        self.assertIn("tab-classes", links.anchors)
        # The original ten case views remain, with separate local evidence beside the plots.
        self.assertGreater(contents.count('src="data:image/png;base64,'), 10)
        for topic in ("classes","matrix","flow","range","density","space","frames",
                      "tab-classes","tab-slices","tab-objects","tab-tracks"):
            section = contents.split(f'id="{topic}"',1)[1].split("</section>",1)[0]
            self.assertIn(f'data-proof="{topic}"',section)
            self.assertIn('src="data:image/png;base64,',section)
            for hint in ("错在哪里","可能原因","如何验证"):
                self.assertIn(hint,section)
        self.assertIn('class="selected-bin"',contents)
        self.assertIn("study0", links.targets)
        self.assertIn("study0", links.anchors)
        for hint in ("错在哪里", "可能原因", "如何验证", "局部样本有限"):
            self.assertIn(hint, contents)
        self.assertEqual(contents.count('class="wordmark"'),contents.count("<section "))
        self.assertIn('viewBox="0 0 27 27"',contents)
        for target in ("matrix","flow","range","space","density","frames","sequence"):
            self.assertIn(target, links.targets)
        self.assertIn("整帧正误", contents)
        self.assertIn("双向误分", contents)
        self.assertNotIn(self.root.as_posix(), contents)
        export.export(self.spec, out, "html", filters={"id": -1}, en=True)
        self.assertIn("No cases match", out.read_text())
        self.assertNotIn('src="data:image', out.read_text())
        export.export(self.spec, out, "html", parts=["classes"])
        self.assertNotIn('id="case0"', out.read_text())
        with patch.object(cat, "prediction", return_value=np.zeros(5, "i1")):
            export.export(self.spec, out, "html", filters={"codes": [11]})
        self.assertIn("原始点云不可用", out.read_text())
        self.assertNotIn('id="study0"', out.read_text())
        self.assertNotIn('href="#study0"', out.read_text())
        self.assertNotIn('src="data:image', out.read_text())

    def test_chapter_examples_are_verified_in_mask_and_clip(self):
        from drive_agent_3d.seg_eval.audit import chapter_evidence as ce

        spec = rp.prepare(DS, "missing", clips=[["08",3,5]])
        goals = {"near":ce.Probe(5,0,0,"person to car"),
                 "far":ce.Probe(5,0,1,"empty band"),
                 "other":ce.Probe(8,5,0,"road to person"),
                 "rear":ce.Probe(5,0,9,"ignored GT only")}
        with rp.report(spec) as r, cat.opened(DS,spec["model"],spec["revision"]) as (db,meta):
            result = ce.point_evidence(r,db,meta,goals,{},False)
            self.assertEqual(set(result),{"near","other"})
            a = result["near"]
            self.assertEqual((a["scene"],a["n"],a["indices"],a["local"]),("08",4,(5,0),2))
            self.assertEqual(result["other"]["local"],1)
            self.assertIn("2 帧",a["reach"])
            # Neither a stale histogram nor another scope can donate an image.
            raw = cat.aligned(db,meta,spec["model"],"08",4)
            with self.assertRaises(ValueError):
                ce.point_note(r,raw,"matrix",ce.Probe(5,0,0,"",("08",4)),1,None,False)
            with patch.object(cat,"prediction",return_value=np.zeros(5,"i1")):
                self.assertFalse(ce.point_evidence(r,db,meta,goals,{},True))

    def test_chapter_density_is_an_instance_bin_not_a_point_range(self):
        from drive_agent_3d.seg_eval.audit import chapter_evidence as ce, diagnosis, publication

        with rp.report(self.spec) as r, cat.opened(DS,"old",self.spec["revision"]) as (db,meta):
            f = diagnosis.point_facts(r,{"classes":[5]})
            d = diagnosis.distance_profile(r,f)
            d["min_points"]=1
            publication._range_notes(d,False)
            _, rows = ce.object_samples(r,db,meta,f,d,{"density":True},{})
            self.assertEqual(len(rows),1)
            self.assertEqual((rows[0]["uid"],rows[0]["points"]),("17",2))
            v = ce.object_view(r,db,meta,rows[0],False)
            self.assertEqual((v["hits"],v["dest"]), (0,"汽车"))
            self.assertEqual(ce.density_note([v],d,False)["cells"],[("0–10","1–5")])
            with self.assertRaises(ValueError):
                ce.object_view(r,db,meta,dict(rows[0],uid="unknown"),False)

    def test_readable_density_and_weighted_margins(self):
        from drive_agent_3d.seg_eval.audit import figures, publication

        a = np.zeros((7, 6, 2), dtype=np.int64)
        a[0, 0] = (2, 2)
        a[1, 0] = (38, 0)
        a[1, 5] = (35, 35)
        grid = figures.density(dict(matrix=a, min_points=1, density_labels=publication.DENSITY_LABELS))
        self.assertEqual(len(grid["rows"]), 2)
        self.assertEqual(len(grid["empty"]), 5)
        self.assertEqual(grid["totals"][0]["rate"], 5)  # 2 / 40, not mean(100, 0)
        self.assertEqual(grid["rows"][1][1][0]["rate"], 0)
        self.assertIsNone(grid["rows"][0][1][1]["rate"])
        self.assertNotEqual(grid["rows"][0][1][0]["fill"], grid["rows"][1][1][5]["fill"])
        # Even the darkest labeled bin supports small dark numbers on paper.
        def luminance(color):
            channel = np.array(list(bytes.fromhex(color[1:]))) / 255
            linear = np.where(channel <= .04045, channel / 12.92, ((channel + .055) / 1.055) ** 2.4)
            return linear @ np.array([.2126, .7152, .0722])
        for col in figures.WASH:
            self.assertGreater((luminance(col) + .05) / (luminance("#294959") + .05), 4.5)

    def test_topic_counts_cover_all_scans_and_keep_missing_separate(self):
        import sqlite3
        from types import SimpleNamespace
        from drive_agent_3d.seg_eval.audit import topics

        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript(rp.DDL)
        scans = [("s", i, "ok", 100, 100, 0, 100., 100.) for i in range(100)]
        scans.extend([("s", 100, "ok", 100, 100, 10, 80., 90.),
                      ("s", 101, "ok", 100, 100, 100, 0., 0.),
                      ("s", 102, "missing", 100, None, None, None, None)])
        db.executemany("INSERT INTO frame_stats VALUES(?,?,?,?,?,?,?,?)", scans)
        db.executemany("INSERT INTO grouped VALUES(0,0,?,0,1,?,?,?,?,?)",
                       [(0, 2, 2, 10, 0, 0.), (5, 1, 0, 110, 110, 100.)])
        model = SimpleNamespace(names=["person"], db=db)
        reader = topics.Topics(model, {"expected": 103}, {"selected": []}, False)
        result = reader.frames()
        self.assertIn("2 帧的错点率", result.title)
        self.assertIn("1 帧未计入", result.lead)
        self.assertEqual([v[1] for v in result.chart["rows"]], [100, 0, 0, 1, 0, 0, 0, 1])
        _, n, points, objects, missed = topics.object_totals(model, [0])[0]
        self.assertEqual((n,missed), (3,2))
        self.assertAlmostEqual(points, 100*110/120)
        self.assertAlmostEqual(objects, 100/3)

    def test_topic_print_navigation_and_coverage(self):
        from weasyprint import HTML
        from drive_agent_3d.seg_eval.audit import topics

        spec = rp.prepare(DS, "old", clips=[["08", 2, 4]])
        with rp.report(spec) as r:
            self.assertEqual(topics.frame_failures(r, [5], minimum=2), [(5, 3, 0, 0, (2, "08", 2))])
            self.assertEqual(topics.frame_failures(r, [5], minimum=3), [])
        path = self.root / "full.html"
        export.export(spec, path, "html", filters={"classes": [5]}, checks=[dict(metric="miou",threshold=60)],
                      parts=[*export.DEFAULT, "checks"])
        text = path.read_text()
        self.assertNotIn("<header", text)
        self.assertNotIn("明细与复现条件", text)
        self.assertIn('href="#tab-cases"', text)
        self.assertIn('href="#tab-checks"', text)
        doc = HTML(string=text).render()
        index = next(i for i,page in enumerate(doc.pages) if "tables" in page.anchors)
        for i, page in enumerate(doc.pages):
            boxes = list(page._page_box.descendants())
            marks = [v for v in boxes if v.element is not None and v.element.get("class") == "wordmark"]
            self.assertEqual(len(marks), 1)
            mark = marks[0]
            self.assertEqual("".join(getattr(v, "text", "") for v in mark.descendants()), "DriveAgent-3D")
            logo = next(v for v in mark.descendants() if (v.element_tag or "").endswith("svg"))
            self.assertEqual(logo.width, logo.height)
            self.assertLess(mark.position_y + mark.height, next(
                v.position_y for v in boxes if v.element_tag == "h1" and getattr(v, "text", None)))
            footer = next(v for v in boxes if v.element_tag == "footer")
            words = "".join(getattr(v,"text","") for v in footer.descendants())
            self.assertEqual("".join(words.split()), f"返回目录↑{i+1:02}/{len(doc.pages):02}")
            self.assertFalse(any(b.element_tag in ("header","details") for b in boxes))
            links = {target for kind,target,*_ in page.links if kind == "internal"}
            self.assertIn("tables" if i>index else "overview", links)
            self.assertFalse(any(getattr(b,"text","") and b.position_y+b.height>footer.position_y
                                 for b in boxes if b.position_y < footer.position_y))
        self.assertLessEqual(len(doc.pages)-index, len(export.DEFAULT)+2)

    def test_publication_error_evidence_and_temporal_scope(self):
        from drive_agent_3d.seg_eval.audit import plates, diagnosis, figures, publication

        spec = rp.prepare(DS, "old", dict(errors=1), clips=[["08", 2, 3]])
        with rp.report(spec) as r:
            c = next(r.cases({"cls": 5, "kind": "pair", "focus": 2}))
            with patch.object(rv, "public_site", return_value=True):
                plate = plates.plate(r, c, comparison=True, photos=True)
            self.assertIsNone(plate["photo"])
            self.assertEqual([s["n"] for s in plate["strip"]], [2, 3])
            self.assertEqual([s["bad"] for s in plate["strip"]], [2, 2])
            stats = plate["whole"]["stats"]
            self.assertEqual((stats["valid"], stats["ignored"]), (4, 1))
            self.assertEqual((stats["correct"], stats["errors"]), (1, 3))
            self.assertEqual(stats["transitions"][0], dict(truth="person", prediction="car", points=2))
            publication._case_copy(plate, r.names, False)
            self.assertIn("占该类漏分的 100.0%", plate["note"])
            pair = diagnosis.point_facts(r, {})["pairs"][0]
            flow = figures.crossflow(r, pair, False)
            self.assertAlmostEqual(flow["fwd"], 100.0)
            self.assertIsNone(flow["rev"])  # No GT car in this fixture
            self.assertEqual(flow["most"]["ab"], 4)
            self.assertIsNone(flow["high"])  # Too few labeled points
            self.assertEqual(figures.spatial(r, False)["edge"], int(r.cube[-1].sum()))
            self.assertIsNone(figures.concentration(r, False))

    def test_pooled_error_bins_peaks_and_order(self):
        import sqlite3
        from types import SimpleNamespace
        from drive_agent_3d.seg_eval.audit import figures

        db = sqlite3.connect(":memory:")
        self.addCleanup(db.close)
        db.executescript(rp.DDL)
        rows = [("a", i, "ok", 100, 100, 0, 100, 100) for i in range(180)]
        rows.extend([("z", 0, "ok", 10, 10, 10, 0, 0), ("z", 1, "missing", 5, None, None, None, None)])
        db.executemany("INSERT INTO frame_stats VALUES(?,?,?,?,?,?,?,?)", rows)
        stats = figures.frames(db, dict(clips=[["z", 0, 1], ["a", 0, 179]]))
        self.assertEqual(stats["n"], 181)
        self.assertEqual(stats["size"], 2)
        self.assertAlmostEqual(stats["bins"][0][2], 100 * 10 / 110)
        self.assertEqual(stats["bins"][0][3], 100)
        self.assertEqual(stats["bins"][-1], (181, 181, 0, 0))
        self.assertEqual(stats["worst"][0][:2], ("z", 0))
        r = SimpleNamespace(db=db, info={"scenes": 2}, summary={"points": 18010})
        chart = figures.concentration(r, True)
        self.assertEqual(chart["scans"], 1)
        self.assertEqual(chart["share"], 100.0)
        self.assertAlmostEqual(chart["load"], 100 * 10 / 18010)
        self.assertTrue(chart["lift"] > 1)
        db.execute("UPDATE frame_stats SET errors=0 WHERE status='ok'")
        self.assertIsNone(figures.concentration(r, False))

    def test_illustrated_data_exports_and_checks(self):
        from openpyxl import load_workbook

        dest = self.root / "review.xlsx"
        export.export(self.spec, dest, "xlsx", illustrated=True, size=5)
        wb = load_workbook(dest)
        self.assertEqual(wb.sheetnames[0], "诊断摘要")
        self.assertEqual(wb.worksheets[0]["A3"].hyperlink.location, "'classes'!A1")
        self.assertEqual(len(wb.worksheets[0]._images), 2)
        cells = [str(cell.value) for cell in wb.worksheets[0]["A"]]
        self.assertTrue(any(v.startswith("可能原因") for v in cells))
        self.assertTrue(any(v.startswith("验证方法") for v in cells))
        self.assertIn("cases_2", wb.sheetnames)
        self.assertIn("SheetIndex", wb.defined_names)
        self.assertEqual(wb["classes"]["A1"].hyperlink.location, "SheetIndex")
        targets = {c.hyperlink.location for c in wb.worksheets[0]["A"] if c.hyperlink}
        for name in wb.sheetnames[1:]:
            self.assertIn(f"'{name}'!A1", targets)
        wb.close()
        artifact = self.root / "result.zip"
        for fmt in ("csv", "parquet"):
            counts = export.export(
                self.spec, artifact, fmt, illustrated=True, size=2, filters={"codes": [11]}
            )
            with ZipFile(artifact) as z:
                self.assertIn("返回目录", z.read("report.html").decode("utf-8"))
                self.assertEqual(json.loads(z.read("manifest.json"))["row_counts"], counts)
        html = self.root / "validation.html"
        export.export(
            rp.prepare(DS, "missing"),
            html,
            "html",
            parts=["checks", "cases"],
            checks=[dict(metric="miou", threshold=0)],
        )
        self.assertIn("覆盖不完整", html.read_text())
        self.assertIn("1 项证据不足", html.read_text())
        self.assertIn('href="#checks"', html.read_text())

    def test_report_request(self):
        page = {"数据源": "SemanticKITTI", "页面": "分割评测", "评测模型": "old"}
        agent.run(DS, "mine", model="old", category="行人", codes=[11])
        self.assertIn("PDF", agent.local("给我生成一份带目录的图文分析报告", page))
        self.assertEqual(agent.state(DS)["export"], "pdf")
        self.assertEqual(agent.state(DS)["filters"]["classes"], [5])
        self.assertIn("HTML", agent.local("导出 HTML", page))
        self.assertIn("CSV", agent.local("导出 CSV", page))
        self.assertEqual(agent.state(DS)["export"], "csv")
        self.assertIn("行人", agent.local("总结当前核心结论", page))
        self.assertIsNone(agent.local("请生成仅含自行车的报告", page))
        self.assertEqual(agent.state(DS)["export"], "csv")

    def test_agent_context_and_access(self):
        from agents.tool_context import ToolContext

        page = {"数据源": "SemanticKITTI", "页面": "分割评测", "评测模型": "old"}
        text = agent.local("批量评测 行人 连续至少3帧全漏 按时长排序", page)
        self.assertIn("**1**", text)
        self.assertEqual(agent.state(DS)["selected"]["uid"], "17")
        self.assertIn("2", agent.local("当前帧误分去向", page))
        tool = agent.tools(page)[0]
        args = dict(action="mine", dataset=DS, model="old", category="行人", codes=[11])
        receipt = asyncio.run(
            tool.on_invoke_tool(
                ToolContext(
                    None, tool_name=tool.name, tool_call_id="t1", tool_arguments=json.dumps(args)
                ),
                json.dumps(args),
            )
        )
        self.assertEqual(receipt["matches"], 1)
        self.assertEqual(receipt["distinct_instances"], 1)
        with (
            patch("drive_agent_3d.public_site.public_site", return_value=True),
            patch("drive_agent_3d.waymo_device.device_view", return_value=None),
            self.assertRaises(PermissionError),
        ):
            cat.registry("waymo")


class AuditInputs(unittest.TestCase):
    def test_import_contract_and_rules(self):
        for k, names in TAXONOMY.items():
            self.assertEqual(
                cat.checked_prediction(
                    np.array([101, 123]), 2, len(names), {"101": 0, "123": 1}
                ).tolist(),
                [0, 1],
            )
            with self.assertRaises(ValueError):
                cat.checked_prediction(np.array([len(names)]), 1, len(names))
            with self.assertRaises(ValueError):
                cat.checked_prediction(np.array([0]), 2, len(names))
            with self.assertRaises(ValueError):
                cat.manifest(k, "../foo")
            f = Scan("s", 0, 0, "token", Path("x"), Path("y"))
            with self.assertRaisesRegex(ValueError, "point_order"):
                cat.prediction(
                    k, f, "X", np.eye(3), dict(order={"s/token": cat.order_digest(np.eye(3)[::-1])})
                )
        with self.assertRaises(ValueError):
            events.Rules(minimum=1)
        with self.assertRaises(ValueError):
            events.Rules(far=3, near=10)
        with self.assertRaises(ValueError):
            events.Rules(min_distance=3, max_distance=2)
        with self.assertRaises(ValueError):
            rp.case_sql({"codes": [17]})
