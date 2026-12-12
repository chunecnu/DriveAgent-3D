import asyncio
import json
import os
import unittest
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
from zipfile import ZipFile

import numpy as np
from agents.tool_context import ToolContext
from openpyxl import load_workbook

from drive_agent_3d.seg_eval import index, regression
from drive_agent_3d.seg_eval.agent import agent_tools
from drive_agent_3d.seg_eval.evidence import (
    aligned,
    boundary_mask,
    frame_evidence,
    projection,
)
from drive_agent_3d.seg_eval.instances import owned
from drive_agent_3d.seg_eval.metrics import evaluate, sparse_counts
from drive_agent_3d.seg_eval.probes import calibration
from drive_agent_3d.seg_eval.queries import compare, search
from drive_agent_3d.seg_eval.receipts import attach, begin
from drive_agent_3d.seg_eval.report import render
from drive_agent_3d.seg_eval.sources import DEFAULTS, sk
from drive_agent_3d.seg_eval.study import study
from drive_agent_3d.seg_eval.temporal import density, stability, timeline


class PointTests(unittest.TestCase):
    def test_ignore_and_edges(self):
        xyz = np.array([[0, 0, 0], [6, 0, 8], [10, 0, 0], [0, 0, 20]], dtype=float)
        hist = sparse_counts(
            xyz,
            np.array([-1, 0, 1, 1]),
            np.array([0, 0, 0, 1]),
            np.array([1, 1, 1, 1]),
            2,
            (10, 20),
        )
        self.assertEqual(hist[:, 1].sum(), 3)
        self.assertEqual(list(hist[:, 0] // 8), [1, 1, 2])
        with self.assertRaises(ValueError):
            sparse_counts(xyz, np.ones(3, int), np.ones(4, int), np.ones(4, int), 2)

    def test_zero_union_and_common_set(self):
        a = np.zeros((3, 3, 3), int)
        a[0, 0, 1] = 2
        r = evaluate(a, ["A", "B", "C"])
        self.assertEqual(
            (r["a"]["classes"], r["b"]["classes"], r["common_classes"]), (1, 2, 1)
        )
        self.assertIsNone(r["rows"][1]["a"]["iou"])
        self.assertEqual(r["rows"][1]["b"]["iou"], 0)
        self.assertIsNone(r["rows"][1]["b"]["recall"])

    def test_unique_owners(self):
        box = dict(
            name="car",
            size=[2] * 3,
            rotation=np.eye(3),
            center=[0, 0, 0],
            instance_token="a",
        )
        boxes = [box, dict(box, instance_token="b", center=[1.5, 0, 0])]
        rows = list(
            owned(
                np.array([[0, 0, 0], [0.7, 0, 0], [2, 0, 0]]),
                np.zeros(3, int),
                ["car"],
                boxes,
            )
        )
        self.assertEqual([(r[2].tolist(), r[4]) for r in rows], [([0], 1), ([2], 1)])

    def test_boundary_matches_direct_euclidean(self):
        rng = np.random.default_rng(75)
        xyz = rng.uniform(-1, 1, (425, 3))
        gt = rng.integers(-1, 3, len(xyz))
        other = xyz[gt > 0]
        truth = (gt == 0) & (np.linalg.norm(xyz[:, None] - other, axis=2).min(1) <= 0.2)
        np.testing.assert_array_equal(boundary_mask(xyz, gt, 0, 0.2), truth)
        mat = np.column_stack((np.eye(3), np.zeros(3)))
        points = np.array([[1, 1, 1], [1, 1, 0], [0, 0, -1], [2, 0, 1], [0, 3, 1]])
        np.testing.assert_array_equal(projection(points, mat, 2, 3), [[1, 1]])

    def test_confidence_bins(self):
        ece, rows = calibration(
            np.array([0.0, 0.99, 1.0]), np.array([False, True, False])
        )
        self.assertEqual([r["count"] for r in rows], [1, 2])
        self.assertAlmostEqual(ece, 33.0)
        self.assertEqual(calibration(np.array([]), np.array([])), (None, []))

    def test_no_flips_over_gaps(self):
        rows = [
            dict(time=t, n=i, major_b=c, recall_b=r, distance=2.0)
            for i, (t, c, r) in enumerate(
                [(0, 0, 0), (0.1, 1, 100), (0.4, 0, 0), (0.5, 0, 0)]
            )
        ]
        v = stability(rows, "b", 0.18)
        self.assertEqual(
            (v["flips"], v["transitions"], v["recovery_s"], v["unresolved"]),
            (1, 2, [0.1], 1),
        )
        self.assertEqual(v["longest_below_frames"], 2)

    def test_public_gate(self):
        with (
            patch.dict(os.environ, DRIVEAGENT_PUBLIC="1"),
            patch("streamlit.context") as context,
        ):
            context.cookies = {}
            with self.assertRaises(PermissionError):
                with study("waymo"):
                    pass
            from drive_agent_3d.seg_eval.agent import evaluate_cases

            with self.assertRaises(PermissionError):
                evaluate_cases("nuscenes", ["baseline"], save=True)
            with self.assertRaises(PermissionError):
                evaluate_cases("waymo", ["baseline"])
            with self.assertRaises(PermissionError):
                regression.save_suite(b"f")
            with self.assertRaises(RuntimeError):
                index.build("waymo", DEFAULTS["waymo"])


class IndexedTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.ds = "semantickitti"
        self.models = DEFAULTS[self.ds]
        self.work = self.root / "08"
        self.state = {}
        for manager in [
            patch.dict(
                os.environ, DRIVEAGENT_PUBLIC="0", SEMANTICKITTI_ROOT=str(self.root)
            ),
            patch.object(index, "CACHE", self.root / "eval"),
            patch.object(sk, "PREDICTIONS", self.root / "pred"),
            patch.object(regression, "SUITES", self.root / "cases"),
            patch("streamlit.session_state", self.state),
        ]:
            manager.start()
            self.addCleanup(manager.stop)
        for sub in ["velodyne", "labels"]:
            (self.work / sub).mkdir(parents=True)
        np.savetxt(self.work / "times.txt", np.arange(6) * 0.1)
        self.xyz = np.array(
            [
                [1, 0, 0, 1],
                [2, 0, 0, 1],
                [3, 0, 0, 1],
                [3.1, 0, 0, 1],
                [8, 0, 0, 1],
                [1, 0, 0, 1],
            ],
            "<f4",
        )
        truth = np.array([10 | (40002 << 16)] * 3 + [40, 40, 0], "<u4")
        for n in range(6):
            self.xyz.tofile(self.work / "velodyne" / f"{n:06d}.bin")
            truth.tofile(self.work / "labels" / f"{n:06d}.label")
            for model, pred in zip(
                self.models, ([0, 0, 0, 0, 0, 0], [0, 0, 8, 8, 8, 8])
            ):
                if model == self.models[1] and n == 3:
                    continue
                folder = sk.PREDICTIONS / sk.MODELS[model]
                folder.mkdir(exist_ok=True, parents=True)
                np.save(folder / f"08_{n:06d}_pred.npy", np.array(pred, "u1"))
        self.meta = index.build(self.ds, self.models, progress=lambda x: None)

    def test_metrics_coverage_reversal(self):
        with study(self.ds) as s:
            r = s.report()
            self.assertEqual(
                (r["points"], r["paired"], r["total"], r["new"], r["corrected"]),
                (25, 5, 6, 5, 10),
            )
            self.assertAlmostEqual(r["rows"][0]["a"]["iou"], 60)
            self.assertEqual(compare(s, "opposite", "汽车")["matches"], 1)
            self.assertEqual(s.report("08", 1, 2)["points"], 10)
            self.assertEqual(
                compare(s, "new_frames", "汽车", wrong="road")["matches"], 5
            )
            self.assertEqual(density(s, "car")[0]["observations"], 5)
            with self.assertRaises(ValueError):
                s.report("08", 1, 7)
            with self.assertRaises(ValueError):
                s.report("08", 3)
        with study(self.ds, self.models[::-1]) as s:
            rev = s.report()
            self.assertEqual(r["a"], rev["b"])
            self.assertEqual(r["new"], rev["corrected"])
            self.assertEqual((next(s.tracks("car"))[1][0]["fixed"]), 1)

    def test_atomic_publish(self):
        bad = sk.PREDICTIONS / sk.MODELS[self.models[0]] / "08_000002_pred.npy"
        np.save(bad, np.zeros(5, "u1"))
        with self.assertRaises(ValueError):
            index.build(self.ds, self.models, progress=lambda x: None)
        with study(self.ds) as s:
            self.assertEqual(s.meta["revision"], self.meta["revision"])
            self.assertEqual(s.report()["paired"], 5)

    def test_mining_and_frame_evidence(self):
        with study(self.ds) as s:
            r = search(s, ["car"], minimum=2, front=True, radius=30)
            self.assertEqual((r["eligible"], r["segments"], r["matching"]), (1, 2, 1))
            c = r["cases"][0]
            self.assertEqual(
                (c["instance"], c["first"], c["last"], c["end_reason"]),
                ("40002", 0, 2, "missing_prediction"),
            )
            self.assertEqual(search(s, ["car"], minimum=4)["cases"], [])
            self.assertEqual(search(s, ["car"], minimum=1, mode="miss")["cases"], [])
            self.assertEqual(search(s, ["car"], minimum=1, min_points=4)["cases"], [])
            e = frame_evidence(s, "08", 0, "car", instance="40002")
            self.assertEqual(e["new_as"], {"road": 1})
            self.assertEqual(e["boundary"]["new"], 1)
            self.assertEqual(timeline(s, "08", "car", "40002")["b"]["transitions"], 3)

    def test_frozen_retest(self):
        with study(self.ds) as s:
            cases = search(s, ["car"])["cases"]
            blob = regression.freeze(s, cases * 2)
            uid = regression.save_suite(blob)
            self.assertEqual(blob, regression.load_suite(uid))
            r = regression.retest(blob, self.models[1], "a")
            self.assertEqual(
                (r["evaluated"], r["totals"]["points"], r["totals"]["new"]), (3, 9, 3)
            )
            self.assertEqual(r["case_count"], 1)
            self.assertIsNone(r["repair_percent"])
            self.assertEqual(
                regression.retest(blob, self.models[0])["repair_percent"], 100
            )
            r = regression.retest(blob, "custom", pred_root=self.root)
            self.assertEqual((r["evaluated"], r["requested"]), (0, 3))
            self.xyz[::-1].tofile(self.work / "velodyne" / "000000.bin")
            with self.assertRaises(ValueError):
                regression.retest(blob, self.models[0])
            with self.assertRaises(ValueError):
                aligned(s, "08", 0)

    def test_tool_chain_and_selective_reports(self):
        tools = agent_tools("save")

        def call(i, **kwargs):
            payload = json.dumps(dict(dataset=self.ds, **kwargs))
            ctx = ToolContext(
                None, tool_name=tools[i].name, tool_call_id="1", tool_arguments=payload
            )
            result = asyncio.run(tools[i].on_invoke_tool(ctx, payload))
            self.assertIsInstance(result, dict)
            self.assertNotIn("error", result)
            json.dumps(result, allow_nan=False)
            return result

        begin()
        self.assertEqual(call(0, view="opposite", category="car")["matches"], 1)
        self.assertEqual(call(1, categories=["汽车"])["matching"], 1)
        self.assertEqual(call(2, case_rank=1, kind="boundary")["total"]["new"], 1)
        self.assertEqual(
            call(3, candidates=["baseline"])["results"][0]["totals"]["fixed"], 3
        )
        response = {}
        attach(response, "export Excel")
        receipt = response["seg_eval"]
        self.assertEqual((receipt["direct"], receipt["format"]), (True, "xlsx"))
        sections = receipt["sections"]
        self.assertEqual(sections[-1]["name"], "observations")
        self.assertEqual(len(sections[-1]["rows"]), 3)
        ext, output = render(sections[-2:], "csv")
        self.assertEqual(ext, "zip")
        self.assertEqual(len(ZipFile(BytesIO(output)).namelist()), 2)
        self.assertEqual(render(sections[-1:], "csv")[0], "csv")
        wb = load_workbook(BytesIO(render(sections[-2:], "xlsx")[1]))
        self.assertEqual(len(wb.worksheets), 2)
        self.assertEqual(wb.worksheets[-1].max_row, 7)
        self.assertIn("复测明细", render(sections, "html")[1].decode())
        self.assertEqual(
            len(json.loads(render(sections[:1], "json")[1])["sections"]), 1
        )
        self.assertFalse(regression.SUITES.exists())

    def test_chat_path_offline(self):
        from drive_agent_3d.frame_chat import complete_chat_turn

        with patch(
            "drive_agent_3d.frame_chat.run_turn", side_effect=AssertionError("GPT")
        ):
            state = {"messages": []}
            for prompt in ("分割评测 SemanticKITTI 汽车 按距离", "导出上次的结果为CSV"):
                complete_chat_turn(
                    state, prompt, None, None, context={"数据源": "SemanticKITTI"}
                )
            first, last = state["messages"][1::2]
            self.assertFalse(first["seg_eval"]["direct"])
            self.assertEqual(last["seg_eval"]["format"], "csv")
            self.assertEqual(
                first["seg_eval"]["sections"], last["seg_eval"]["sections"]
            )
            self.assertNotEqual(first["seg_eval"]["id"], last["seg_eval"]["id"])

    def test_rank_identity_and_stale_results(self):
        from drive_agent_3d.seg_eval.agent import examine, remember
        from drive_agent_3d.seg_eval.queries import selected

        with study(self.ds) as s:
            first = search(s, ["car"])
        remember(first)
        r = examine(self.ds, "boundary", case_rank=1, category="汽车", scene="8")
        self.assertEqual(r["instance"], "40002")
        with self.assertRaises(ValueError):
            examine(self.ds, "boundary", case_rank=1, instance="4")
        with self.assertRaises(ValueError):
            examine(self.ds, "boundary", case_rank=1, models=self.models[::-1])
        first["run"]["revision"] = "changed"
        with self.assertRaises(ValueError):
            examine(self.ds, "boundary", case_rank=1)
        with self.assertRaises(ValueError):
            with study(self.ds, selected(self.ds, ["Baseline", "Baseline"])):
                pass

    def test_empty_report_and_non_executable_labels(self):
        from drive_agent_3d.seg_eval.report import tables

        with study(self.ds) as s:
            empty = tables("cases", search(s, ["car"], minimum=5))
            self.assertEqual(empty[0]["rows"], [])
            self.assertIn("没有匹配结果", render(empty, "html")[1].decode())
            self.assertEqual(
                load_workbook(BytesIO(render(empty, "xlsx")[1])).active["A4"].value,
                "没有匹配结果",
            )
            with self.assertRaises(ValueError):
                render([], "json")
            table = tables("distance", compare(s, "distance", "car"))
            html = render(table, "html", "en")[1].decode()
            self.assertIn('class="plot"', html)
            self.assertIn("—", html)
            self.assertNotIn("nan%", html)
            empty[0]["rows"] = [
                {"instance": "=1+2", "category": "<script>bad()</script>"}
            ]
            xlsx = load_workbook(BytesIO(render(empty, "xlsx")[1]))
            self.assertEqual(xlsx.active["A5"].data_type, "s")
            self.assertIn("'=1+2", render(empty, "csv")[1].decode())
            self.assertNotIn("<script>", render(empty, "html")[1].decode())

    def test_export_matches_visible_conversation(self):
        from drive_agent_3d.seg_eval.receipts import package, repeat_export
        from drive_agent_3d.seg_eval.report import tables

        with study(self.ds) as s:
            results = tables("summary", compare(s, "summary", "car"))
        self.assertNotIn("category", results[0]["scope"])
        self.assertEqual(results[1]["scope"]["category"], "car")
        history = [
            dict(role="user", page={"数据源": "nuScenes"}),
            dict(
                role="assistant",
                seg_eval=package(results, "分割评测 SemanticKITTI 总体"),
            ),
            dict(role="user", page={"数据源": "Waymo"}),
            dict(
                role="assistant",
                seg_eval=package([{"scope": {"dataset": "waymo"}}], "waymo"),
            ),
        ]
        self.assertIsNone(repeat_export("导出", history, "zh", self.ds))
        receipt = repeat_export("导出上次的结果为HTML", history, "zh", "nuscenes")[
            "seg_eval"
        ]
        self.assertEqual(receipt["format"], "html")
        self.assertEqual(receipt["sections"], results)
        with (
            patch.dict(os.environ, DRIVEAGENT_PUBLIC="1"),
            patch("streamlit.context") as st_ctx,
        ):
            st_ctx.cookies = {}
            with self.assertRaises(PermissionError):
                repeat_export("导出", history, "zh", "waymo")

    def test_tools_on_all_platform_adapters(self):
        from agents import Agent
        from drive_agent_3d.platform_agent import platform_agent

        adapter = Agent(name="context", instructions="test", model="test")
        expected = {t.name for t in agent_tools("")}
        for ds in ("nuScenes", "SemanticKITTI", "Waymo"):
            for public in ("0", "1"):
                with patch.dict(os.environ, DRIVEAGENT_PUBLIC=public):
                    p = platform_agent(
                        "test", {"数据源": ds, "页面": "语义分割"}, adapter
                    )
                    names = [t.name for t in p.tools]
                    self.assertTrue(expected.issubset(names))
                    self.assertEqual(len(names), len(set(names)))
