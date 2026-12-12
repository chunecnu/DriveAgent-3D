"""A single checkpoint with GT only. Adding or deleting other archives cannot change the cohort."""

import asyncio
from io import BytesIO
import json
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from agents import Agent
from agents.tool_context import ToolContext
import numpy as np
from openpyxl import load_workbook
import streamlit as st

from drive_agent_3d import semantickitti as sk
from drive_agent_3d.seg_eval import (
    single_index as idx,
    single_review,
    single_metrics as sm,
)
from drive_agent_3d.seg_eval import single_agent as agent
from drive_agent_3d.seg_eval.commands import handle
from drive_agent_3d.seg_eval.receipts import begin
from drive_agent_3d.seg_eval.report import render
from drive_agent_3d.platform_agent import platform_agent


class TestSolo(unittest.TestCase):
    def setUp(self):
        self.tmp = self.enterContext(TemporaryDirectory())
        self.root = Path(self.tmp)
        self.enterContext(patch.object(idx, "CACHE", self.root / "cache"))
        self.enterContext(patch.object(sk, "PREDICTIONS", self.root / "pred"))
        self.enterContext(
            patch.dict(os.environ, SEMANTICKITTI_ROOT=self.tmp, DRIVEAGENT_PUBLIC="0")
        )
        self.enterContext(patch.object(st, "session_state", {}))
        seq = self.root / "08"
        p = sk.PREDICTIONS / sk.MODELS[idx.MODEL]
        for d in (p, seq / "labels", seq / "velodyne"):
            d.mkdir(parents=True)
        # Only one model exists. Time gap 3→4, missing prediction 5, no spurious runs across either.
        np.savetxt(seq / "times.txt", [0, 0.1, 0.2, 0.3, 0.7, 0.8, 0.9, 1.0, 1.1])
        for n in range(9):
            size = 101 if n == 0 else 20
            labels = [(33 << 16) | 30] * size + [(77 << 16) | 254, 30, 70, 0]
            xyzi = np.zeros((len(labels), 4), dtype="<f4")
            xyzi[:, 0] = 10
            xyzi[-4:, 0] = [22, 25, 10.1, 2]
            xyzi.tofile(seq / "velodyne" / f"{n:06d}.bin")
            np.array(labels, dtype="<u4").tofile(seq / "labels" / f"{n:06d}.label")
            if n != 5:
                guessed = np.array([14] * size + [14, 5, 5, 5], dtype="i1")
                if n in (6, 8):
                    guessed[0] = 5
                np.save(p / f"08_{n:06d}_pred.npy", guessed)
        self.meta = idx.build(progress=lambda *_: None)
        self.page = {"数据源": "SemanticKITTI", "序列": "08"}
        begin()

    def test_joint_ignore_and_missing(self):
        self.assertEqual(self.meta["ready"], 8)
        with idx.single() as s:
            _, p = sm.points(s, 0, 0, 5)
            r = p["single_classes"][5]
            self.assertEqual((r["gt"], r["tp"], r["fn"], r["fp"]), (103, 1, 102, 1))
            self.assertEqual(p["single_distance"][1]["fn"], 101)
            self.assertEqual(p["single_distance"][0]["recall"], None)
            self.assertEqual(p["single_destinations"][0]["destination"], "vegetation")
            self.assertEqual(p["single_destinations"][0]["error_share"], 100)
            self.assertEqual(p["single_boundary"][0]["gt"], 101)
            t = sm.by_size(s, 5, 0, 0)
            self.assertEqual(len(t["single_joint"]), 35)
            self.assertEqual(sum(r["gt"] for r in t["single_joint"]), 102)
            self.assertEqual(sum(r["points"] for r in t["single_joint_errors"]), 102)
            self.assertEqual(t["single_density"][-1]["missed_frames"], 1)
            self.assertIsNone(t["single_density"][1]["miss_rate"])
            self.assertEqual(sum(r["observations"] for r in t["single_density"]), 2)
            cases, rows = sm.mine(s, 5, 0, 8)
            self.assertEqual(cases, dict(segments=1, instances=1))
            self.assertEqual(
                (rows[0]["first"], rows[0]["last"], rows[0]["fn"]), (0, 3, 161)
            )
            self.assertFalse(sm.mine(s, 5, 0, 1)[1])
            self.assertFalse(sm.mine(s, 5, 0, 8, radius=9)[1])
            self.assertEqual(sm.mine(s, 5, 0, 8, mode="flicker")[1][0]["flips"], 2)
            self.assertEqual(
                sm.timeline(s, 5, 0, 8, "33")["single_track"][0]["transitions"], 5
            )
            self.assertEqual(sm.region_detail(s, 5, 0, 0, "33")[0]["gt"], 101)
            with self.assertRaises(ValueError):
                sm.mine(s, 5, 0, 8, max_points=0)

    def test_replay_exact_and_stale(self):
        agent.analyze("miss")
        with self.assertRaises(ValueError):
            agent.inspect_rank(2, "timeline")
        with self.assertRaises(ValueError):
            agent.inspect_rank(1, "replay", destination="car")
        data = agent.inspect_rank(1, "replay", destination="vegetation")
        self.assertEqual(data["scope"]["highlighted"], 161)
        single_review.apply(st.session_state, "08", list(range(9)))
        selection = st.session_state[single_review.CURRENT]
        self.assertEqual(st.session_state["sk_source_08"], idx.MODEL)
        self.assertEqual(st.session_state["sk_window_length_08_9"], 4)
        with idx.single() as s:
            _, xyz, truth, ids, pred = s.aligned(0)
            hit = single_review.mask(selection, 0, xyz, truth, ids, pred)
            self.assertEqual(int(hit.sum()), 101)
            self.assertFalse(hit[-4:].any())
            pred[0] = 5
            with self.assertRaises(ValueError):
                single_review.mask(selection, 0, xyz, truth, ids, pred)
        st.session_state[agent.LAST]["scope"]["revision"] = "old"
        with self.assertRaises(ValueError):
            agent.inspect_rank(1, "timeline")
        agent.analyze("miss", first=1, last=2)
        with self.assertRaises(ValueError):
            agent.inspect_rank(1, "replay")

    def test_offline_and_reports(self):
        from drive_agent_3d.frame_chat import complete_chat_turn

        with patch(
            "drive_agent_3d.frame_chat.run_turn", side_effect=AssertionError("API")
        ):
            history = {"messages": []}
            for q in (
                "单模型分析 行人 联合分析 导出 HTML",
                "单模型分析 行人 连续漏分",
                "打开第1个案例",
                "seg solo #1 timeline",
                "导出 Excel",
            ):
                complete_chat_turn(history, q, None, None, context=self.page)
        answer = history["messages"][1]["seg_eval"]
        self.assertEqual(answer["format"], "html")
        sections = answer["sections"]
        self.assertEqual(len(sections), 3)
        self.assertIn('class="joint"', render(sections, "html")[1].decode())
        self.assertNotIn("B − A", render(sections, "json", "en")[1].decode())
        self.assertNotIn("Baseline", render(sections, "json")[1].decode())
        self.assertEqual(
            len(load_workbook(BytesIO(render(sections, "xlsx")[1])).sheetnames), 3
        )
        self.assertEqual(render(sections, "csv")[0], "zip")
        self.assertEqual(history["messages"][-1]["seg_eval"]["format"], "xlsx")
        self.assertNotIn(
            "seg_eval", handle("单模型分析 行人", {"数据源": "Waymo"}, [], "zh")
        )
        with patch.dict(os.environ, DRIVEAGENT_PUBLIC="1"):
            self.assertNotIn(
                "seg_eval", handle("单模型分析 行人 置信度", self.page, [], "zh")
            )
            begin()
            self.assertIn(
                "seg_eval", handle("单模型分析 行人 高密度漏分", self.page, [], "zh")
            )

    def test_sdk_single_selection_and_tools(self):
        a = platform_agent(
            "test",
            self.page,
            Agent(name="SK", model="test", instructions="adapter"),
            prompt="只分析当前LitePT-S RangeProto模型这一个的badcase，不需要对比基线",
        )
        tools = {t.name: t for t in a.tools}
        self.assertNotIn("compare_segmentation", tools)
        self.assertNotIn("mine_segmentation_cases", tools)

        def call(name, **kwargs):
            payload = json.dumps(kwargs)
            ctx = ToolContext(
                None, tool_name=name, tool_call_id="1", tool_arguments=payload
            )
            res = asyncio.run(tools[name].on_invoke_tool(ctx, payload))
            self.assertIsInstance(res, dict)
            self.assertNotIn("error", res)
            json.dumps(res, allow_nan=False)
            return res

        d = call(
            "analyze_rangeproto", view="miss", category="行人", minimum=3, min_points=20
        )
        self.assertEqual(d["single_cases"][0]["instance"], "33")
        res = call("inspect_rangeproto_case", rank=1, kind="replay")
        self.assertEqual(res["scope"]["highlighted"], 161)
        self.assertTrue(agent.intent("刚才那个人被分成了什么？"))
        self.assertFalse(agent.intent("对比 Baseline 和 RangeProto 的召回率"))

    def test_full_report_and_named_confusion(self):
        with (
            patch.dict(os.environ, DRIVEAGENT_PUBLIC="1"),
            patch.object(
                agent, "probe", side_effect=AssertionError("Private evidence")
            ),
        ):
            response = handle("单模型分析 行人 完整报告 导出 HTML", self.page, [], "zh")
            data = response["seg_eval"]
            self.assertEqual(data["format"], "html")
            panels = {t["name"]: t["rows"] for t in data["sections"]}
            self.assertNotIn("probe", panels)
            self.assertEqual(panels["single_search"][0]["segments"], 1)
            self.assertEqual(panels["single_overview"][0]["unknown_id"], 8)
            self.assertEqual(panels["single_flicker"][0]["hit_switches"], 2)
            begin()
            reply = handle("单模型分析 第1名 回放 只看植被", self.page, [], "zh")
            self.assertIn("161", reply["content"])
            self.assertEqual(
                st.session_state[single_review.PENDING]["destination"], "vegetation"
            )
            self.assertFalse(agent.intent("高亮逐帧最近的行人"))
            self.assertTrue(agent.intent("距离 × 密度 × 误分去向"))
            self.assertFalse(agent.intent("比较两个模型在不同距离下的召回率"))

    def test_probe_subset_and_background(self):
        from drive_agent_3d.seg_eval.person_probe import summarize

        f = np.array
        sample = dict(
            pred=f([5, 14, 12, 14]),
            archive=f([5, 5, 14, 5]),
            conf=f([0.99, 0.96, 0.7, 0.99]),
            true_prob=f([0.99, 0.01, 0.03, 0.01]),
            person_sim=f([0.9, 0.1, 0.3, 0.1]),
            global_sim=f([0.9, 0.1, 0.3, 0.1]),
            bg_sim=f([0.1, 0.7, 0.5, 0.7]),
            margin=f([0.3, -0.6, -0.2, -0.6]),
            predicted_sim=f([0.9, 0.7, 0.5, 0.7]),
            features=f([[1, 0], [0, 1], [0, 1], [0, 1]]),
            distance=f([9.0, 11.0, 21.0, 31.0]),
            n=f([1, 2, 2, 4]),
            bg=f([14, 14, 12, 14]),
            other=f([7, 14, 14, 14]),
        )
        take = f([True, True, True, False])
        result = summarize(sample, take, 0.95)
        head = result["probe"][0]
        self.assertEqual(
            (
                head["points"],
                head["misses"],
                head["confident_errors"],
                head["same_misses"],
            ),
            (3, 2, 1, 1),
        )
        self.assertEqual(
            result["confident_destinations"], [dict(wrong="vegetation", points=1)]
        )
        wrong = next(r for r in result["feature_groups"] if r["group"] == "wrong")
        self.assertEqual(wrong["rival_matches_prediction"], 50.0)
        self.assertEqual(wrong["centroid_norm"], 1.0)
        self.assertEqual(wrong["prototype_wins"], 0.0)
        json.dumps(result, allow_nan=False)
        with self.assertRaises(ValueError):
            summarize(sample, take, 1.01)
