import asyncio
from concurrent.futures import ThreadPoolExecutor
from dataclasses import make_dataclass
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from agents.tool_context import ToolContext
from agents.tool import FunctionToolResult
from streamlit.testing.v1 import AppTest

from drive_agent_3d.semantickitti import MODELS
from drive_agent_3d.semantickitti_cases import file_revision, list_cases, load_case, retest_checkpoints, save_case
from drive_agent_3d.platform_agent import platform_agent
from drive_agent_3d.semantickitti_review import DEFAULT_PAIR, build_review, resolve_model, review_layers
from drive_agent_3d.semantickitti_view import GT, kitti_agent


class LockedReplayTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name)
        self.enterContext(patch("drive_agent_3d.semantickitti_cases.CASE_DIR", root / "cases"))
        self.folder = root / "sequences/08"
        (self.folder / "velodyne").mkdir(parents=True)
        (self.folder / "labels").mkdir()
        self.scans = [8, 10, 12, 13, 15, 16]
        self.models = DEFAULT_PAIR
        self.archives = root / "archive"
        for model in self.models:
            (self.archives / MODELS[model]).mkdir(parents=True)
        self.enterContext(patch("drive_agent_3d.semantickitti_review.PREDICTIONS", self.archives))
        self.enterContext(patch("drive_agent_3d.semantickitti.PREDICTIONS", self.archives))
        self.enterContext(patch("drive_agent_3d.semantickitti_view.PREDICTIONS", self.archives))
        for n in self.scans:
            tag = 7 if n != 12 else 9
            labels = np.array([(tag << 16) | 10, (tag << 16) | 252, (9 << 16) | 10, (7 << 16) | 30], "<u4")
            labels.tofile(self.folder / f"labels/{n:06d}.label")
            # A second car becomes the nearest on every scan after the anchor.
            x = [2, 3, 5 if n == 8 else 1, 1]
            np.column_stack((x, np.zeros((4, 3)))).astype("<f4").tofile(self.folder / f"velodyne/{n:06d}.bin")
            a = [0, 1, 0, 0]
            b = [1, 0, 0, 0] if n == 8 else [1, 1, 0, 0]
            for model, pred in zip(self.models, [a, b]):
                if n != 13 or model != self.models[0]:
                    path = self.archives / MODELS[model] / f"08_{n:06d}_pred.npy"
                    np.save(path, np.array(pred, np.uint8))
        (self.folder / "labels/000016.label").unlink()
        poses = np.tile(np.eye(4)[:3].reshape(1, 12), (17, 1))
        np.savetxt(self.folder / "poses.txt", poses)
        np.savetxt(self.folder / "times.txt", np.arange(17) / 10)
        (self.folder / "calib.txt").write_text("Tr: " + " ".join(map(str, poses[0])))

    def test_frozen_predictions_same_filename_retest_and_missing_data(self):
        r = build_review(self.folder, self.scans, 8, "car", 7, 20, self.models)
        paths = {n: self.archives / MODELS[self.models[1]] / f"08_{n:06d}_pred.npy" for n in self.scans}
        np.save(paths[8], np.array([0, 2, 0, 0], np.uint8))
        paths[10].unlink()
        with ThreadPoolExecutor(max_workers=3) as pool:
            keys = list(pool.map(save_case, [r] * 3))
        self.assertEqual(len(set(keys)), 1)
        self.assertEqual(len(list_cases("08")), 1)
        reopened = load_case(self.folder.parent, keys[0])
        self.assertEqual(reopened.rows, r.rows)
        np.testing.assert_array_equal(reopened.changes[8][0], [1])
        new = load_case(self.folder.parent, keys[0], reference="B", candidate=self.models[1])
        measured = new.retest
        self.assertEqual([measured[k] for k in ("eligible_frames", "comparable_frames", "previous_missed",
                         "fixed", "still_missed", "newly_missed", "comparable_points")], [4, 3, 5, 1, 4, 1, 6])
        self.assertEqual(measured["newly_missed_as"], {"motorcycle": 1})
        self.assertEqual(new.rows[10]["status"], "缺少复测预测")
        self.assertIsNone(new.rows[12]["regressed"])
        self.assertIsNone(new.rows[16]["points"])
        np.testing.assert_array_equal(new.changes[8][0], [0])
        np.testing.assert_array_equal(new.changes[8][1], [1])
        switched = load_case(self.folder.parent, keys[0], reference="A", candidate=self.models[1])
        self.assertEqual(switched.retest["comparable_frames"], 2)
        self.assertIsNone(switched.rows[13]["corrected"])
        with self.assertRaises(ValueError):
            save_case(new)
        path = self.folder / "velodyne/000008.bin"
        pts = np.fromfile(path, "<f4").reshape(-1, 4)
        pts[::-1].tofile(path)
        with self.assertRaisesRegex(ValueError, "000008"):
            load_case(self.folder.parent, keys[0])

    def test_zero_old_misses_and_weight_discovery(self):
        path = self.archives / MODELS[self.models[0]] / "08_000008_pred.npy"
        np.save(path, np.zeros(4, np.uint8))
        key = save_case(build_review(self.folder, self.scans, 8, "car", 7, 0, self.models))
        report = load_case(self.folder.parent, key, candidate=self.models[1], reference="A").retest
        self.assertIsNone(report["repair_percent"])
        self.assertEqual((report["previous_missed"], report["newly_missed"]), (0, 1))
        weights = self.folder / "weights"
        template = "litept-s_rangeproto_epoch051"
        folder = weights / template
        folder.mkdir(parents=True)
        checkpoint = folder / "round2_epoch060.pth"
        checkpoint.write_bytes(b"old")
        with patch("drive_agent_3d.semantickitti_cases.WEIGHT_DIR", weights):
            cfg, weight, epoch = retest_checkpoints()[f"本机权重 · {template}/round2_epoch060"]
        self.assertEqual((cfg.stem, weight, epoch), (template, checkpoint, 60))
        old = file_revision(weight)
        weight.write_bytes(b"new")
        self.assertNotEqual(file_revision(weight), old)

    def test_agent_saves_and_opens_case_from_another_dataset(self):
        from drive_agent_3d.semantickitti_case_controls import route_saved_case
        case_page = {"数据源": "SemanticKITTI"}
        state, query = {}, {}
        with (patch("streamlit.session_state", state), patch("streamlit.query_params", query),
              patch("drive_agent_3d.semantickitti_case_controls.sequence_root", return_value=self.folder.parent)):
            state["sk_review"] = build_review(self.folder,self.scans,8,"car",7,20,self.models)
            adapter = kitti_agent({8: ()}, "test", folder=self.folder, source=GT, sequence_scans=self.scans)
            def invoke(page, name, prompt="", **kwargs):
                agent = platform_agent("test", page, adapter if page == case_page else None, prompt=prompt)
                tool = next(t for t in agent.tools if t.name == name)
                args = json.dumps(kwargs)
                ctx = ToolContext(None, tool_name=name, tool_call_id="test", tool_arguments=args)
                return asyncio.run(tool.on_invoke_tool(ctx, args))
            key = invoke(case_page, "save_semantickitti_case")["case_id"]
            state.clear()
            foreign = {"数据源": "nuScenes"}
            self.assertEqual(invoke(foreign, "list_semantickitti_cases")["cases"][0]["case_id"], key)
            opened = invoke(foreign, "open_semantickitti_case", action="retest", case_id=key,
                            new_model=self.models[0], reference="B", focus_scan=8)
            self.assertIn("retest", opened)
            agent = platform_agent("test", foreign)
            tool = next(t for t in agent.tools if t.name == "open_semantickitti_case")
            reply = agent.tool_use_behavior(None, [FunctionToolResult(tool, opened, None)])
            self.assertTrue(reply.is_final_output)
            self.assertIn("新增漏分", reply.final_output)
            self.assertIn("扫描 `000008`", reply.final_output)
            failure = agent.tool_use_behavior(None, [FunctionToolResult(tool, {"error":"缺少权重"}, None)])
            self.assertFalse(failure.is_final_output)
            archived = invoke(foreign, "open_semantickitti_case", prompt="用 LitePT-S Baseline 的归档预测复测",
                              action="retest", case_id=key, new_model="GPU 缓存 · LitePT-S · Baseline · epoch 33")
            self.assertEqual((archived["retest"]["candidate"], archived["retest"]["source"]),
                             (self.models[0], "已归档逐点预测"))
            route_saved_case()
            self.assertEqual((state["dataset_choice"],query["case"]), ("semantickitti",key))
            result = invoke(case_page, "inspect_semantickitti_instance_review", scan_id=8, point_kind="new_misses")
            self.assertEqual(result["native_point_indices"], [1])
            state.clear()
            route_saved_case()
            self.assertEqual(state["sk_pending_review"].case_id, key)
            self.assertIsNone(state["sk_pending_review"].retest)

    def test_identity_rank_missing_and_ordered_masks(self):
        r = build_review(self.folder, self.scans, 8, "car", None, 20, self.models)
        self.assertEqual((r.instance_id, r.peak, r.ties), (7, 10, 2))
        self.assertEqual(r.rows[10]["delta_pp"], -50)
        self.assertEqual(r.rows[8]["corrected"], r.rows[8]["regressed"])
        self.assertEqual(r.rows[8]["corrected"], 1)
        self.assertEqual(r.rows[12]["status"], "未见该实例")
        self.assertEqual(r.rows[13]["status"], "缺少 A 预测")
        self.assertIsNone(r.rows[13]["recall_a"])
        self.assertEqual(r.rows[13]["recall_b"], 0)
        self.assertIsNone(r.rows[16]["points"])
        self.assertEqual((r.receipt()["frames"], r.receipt()["paired_frames"]), (6, 3))
        order, layers = review_layers(r, 8, np.array([0, 0, 0, 5]), np.array([7, 7, 9, 7]), 4, 2)
        self.assertEqual([g["count"] for g in layers], [0, 0, 1, 1])
        np.testing.assert_array_equal(order, [1, 0])
        swapped = build_review(self.folder, self.scans, 8, "car", 7, 20, self.models[::-1])
        self.assertEqual(swapped.rows[10]["delta_pp"], 50)
        self.assertEqual((swapped.rows[10]["corrected"], swapped.rows[10]["regressed"]), (1, 0))
        with self.assertRaises(ValueError):
            build_review(self.folder, self.scans, 8, "car", 9, 20, (self.models[0],)*2)
        with self.assertRaises(ValueError):
            build_review(self.folder, self.scans, 12, "car", 7, 2, require_anchor_instance=True)
        self.assertEqual(resolve_model("PTv3 Baseline", self.models[0]), "PTv3 · Baseline · epoch 20")

    def test_agent_reuses_locked_object_and_queries_multiple_scans(self):
        state = {}
        with patch("streamlit.session_state", state):
            agent = kitti_agent({8: ()}, "test", folder=self.folder, source=GT, sequence_scans=self.scans)
            tools = {t.name: t for t in agent.tools}

            def invoke(name, **kwargs):
                args = json.dumps(kwargs)
                ctx = ToolContext(None, tool_name=name, tool_call_id="test", tool_arguments=args)
                return asyncio.run(tools[name].on_invoke_tool(ctx, args))

            follow = "follow_semantickitti_instance"
            inspect = "inspect_semantickitti_instance_review"
            answer = invoke(follow, category="汽车", window_position=1, following_frames=3)
            self.assertEqual((answer["first"], answer["last"], answer["focused"]["scan"]), (8, 13, 10))
            listed = invoke(inspect, list_frames="changed")
            self.assertEqual([row["scan"] for row in listed["measurements"]], [8, 10])
            receipt = invoke(follow, scan_id=10, compare=False, following_frames=2)
            self.assertEqual((receipt["instance_id"], receipt["focused"]["distance_m"]), (7, 2))
            self.assertEqual(invoke(inspect, scan_id=12, jump=True)["focused"]["status"], "未见该实例")

    def test_legacy_session_switch_and_pending_instance_replay(self):
        original = build_review(self.folder, self.scans, 8, "car", 7, 2, self.models)
        old_fields = {name: value for name, value in vars(original).items()
                      if name not in ("case_id", "retest", "evidence")}
        legacy = make_dataclass("InstanceReview", list(old_fields))(**old_fields)
        view = "drive_agent_3d.semantickitti_view"
        app = AppTest.from_string(
            "from drive_agent_3d.semantickitti_view import render_semantickitti\nrender_semantickitti()"
        )
        with (patch(f"{view}.sequence_root", return_value=self.folder.parent),
              patch(f"{view}.render_general_chat"), patch(f"{view}.streamed_scan", return_value={}),
              patch(f"{view}.replay") as player):
            # Returning to the dataset resets the toolbar to a single frame, but the
            # session still holds the multi-frame comparison from before the upgrade.
            app.session_state["sk_review"] = legacy
            app.run()
            self.assertFalse(app.exception)
            self.assertEqual(player.call_args.args[2], [8])

            app.session_state["sk_pending_review"] = legacy
            app.run()
            self.assertFalse(app.exception)
            review = app.session_state["sk_review"]
            self.assertEqual(review.receipt(), original.receipt())
            self.assertEqual(review.evidence, {})
            np.testing.assert_array_equal(review.changes[8][0], original.changes[8][0])
            self.assertEqual(player.call_args.args[2], [8, 10, 12])
            self.assertTrue(app.button(key="sk_save_case").disabled)
            app.button(key="sk_compare_review").click().run()
            app.button(key="sk_save_case").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(list_cases("08")[0]["instance_id"], 7)

    def test_page_opens_clip_from_single_frame_and_clears(self):
        view = "drive_agent_3d.semantickitti_view"
        app = AppTest.from_string(
            "from drive_agent_3d.semantickitti_view import render_semantickitti\nrender_semantickitti()"
        )
        with (patch(f"{view}.sequence_root", return_value=self.folder.parent),
              patch(f"{view}.render_general_chat"), patch(f"{view}.streamed_scan", return_value={}),
              patch(f"{view}.replay") as player):
            app.run()
            app.button(key="sk_compare_review").click().run()
            self.assertFalse(app.exception)
            frames, _, numbers, _ = player.call_args.args
            self.assertEqual(numbers, self.scans)
            self.assertEqual(numbers[player.call_args.kwargs["index"]], 10)
            self.assertEqual(frames[0]["inspection"]["models"], self.models)
            self.assertEqual(frames[1]["inspection"]["regressed"], 1)
            self.assertEqual(frames[2]["inspection"]["status"], "未见该实例")
            app.button(key="sk_save_case").click().run()
            self.assertFalse(app.exception)
            self.assertEqual(len(list_cases("08")), 1)
            app.selectbox(key="sk_retest_model").select(self.models[0]).run()
            app.button(key="sk_run_case").click().run()
            self.assertFalse(app.exception)
            self.assertTrue(player.call_args.args[0][0]["inspection"]["isRetest"])
            app.button(key="sk_open_case").click().run()
            self.assertFalse(app.exception)
            self.assertFalse(player.call_args.args[0][0]["inspection"]["isRetest"])
            app.selectbox(key="sk_review_a").select(self.models[1])
            app.selectbox(key="sk_review_b").select(self.models[0])
            app.button(key="sk_compare_review").click().run()
            self.assertFalse(app.exception)
            reversed_row = player.call_args.args[0][1]["inspection"]
            self.assertEqual(reversed_row["models"], self.models[::-1])
            self.assertEqual((reversed_row["corrected"], reversed_row["regressed"]), (1, 0))
            app.button(key="sk_clear_review").click().run()
            self.assertFalse(app.exception)
            self.assertFalse(any(f.get("inspection") for f in player.call_args.args[0]))
