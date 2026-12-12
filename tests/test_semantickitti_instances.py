import asyncio
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
from agents.tool_context import ToolContext
from streamlit.testing.v1 import AppTest

from drive_agent_3d.semantickitti import nearest_instance, read_panoptic_scan
from drive_agent_3d.semantickitti_view import GT, kitti_agent


class NearestInstanceTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name) / "08"
        (self.folder / "velodyne").mkdir(parents=True)
        (self.folder / "labels").mkdir()
        # Moving and parked car labels can belong to the same semantic class.
        # The third car point is closest horizontally despite its height.
        points = [[4, 0, 0, 1], [8, 0, 0, 1], [1, 2, 9, 1], [1, 1, 0, 1], [10, 0, 0, 1]]
        labels = [10 | (2 << 16), 10 | (40000 << 16), 252 | (40000 << 16),
                  30 | (40000 << 16), 10]
        for scan in (40, 42, 49):
            np.asarray(points, dtype="<f4").tofile(self.folder / f"velodyne/{scan:06d}.bin")
            np.asarray(labels, dtype="<u4").tofile(self.folder / f"labels/{scan:06d}.label")
        self.rows = {scan: (np.zeros(19, dtype=int), None, len(points)) for scan in (40, 42, 49)}
        self.state = {}

    def invoke(self, *, source=GT, **args):
        agent = kitti_agent(self.rows, "test", folder=self.folder, source=source)
        tool = next(tool for tool in agent.tools if tool.name == "locate_nearest_semantickitti_instance")
        arguments = json.dumps(dict(category="汽车", scan_id=None, window_position=None, highlight=True) | args)
        ctx = ToolContext(None, tool_name=tool.name, tool_call_id="test", tool_arguments=arguments)
        with patch("drive_agent_3d.semantickitti_view.st.session_state", self.state):
            return asyncio.run(tool.on_invoke_tool(ctx, arguments))

    def test_native_scan_or_window_position_targets_exactly_one_instance(self):
        self.state["sk_pending_classes"] = ["car"]
        hit = self.invoke(window_position=2)
        self.assertEqual((hit["scan_id"], hit["instance_id"], hit["points"]), (42, 40000, 2))
        self.assertAlmostEqual(hit["min_horizontal_distance_m"], np.sqrt(5))
        self.assertNotIn("sk_pending_classes", self.state)
        first = self.state["sk_pending_instance"]
        self.assertEqual(first["window"], ("08", GT, 40, 49, 3))
        self.assertEqual(self.invoke(scan_id=42), hit)
        self.assertNotEqual(self.state["sk_pending_instance"]["seek_token"], first["seek_token"])
        self.assertEqual(self.invoke(scan_id=49, highlight=False)["window_position"], 3)
        self.assertEqual(self.state["sk_pending_instance"]["scan_id"], 42)

    def test_invalid_and_unavailable_queries_do_not_highlight_a_class(self):
        for args in (
            {"window_position": 0}, {"window_position": 4}, {"scan_id": 41},
            {"window_position": 2, "scan_id": 42}, {}, {"scan_id": 42, "category": "卡车"},
            {"scan_id": 42, "category": "道路"}, {"scan_id": 42, "source": "模型预测"},
        ):
            with self.subTest(args=args):
                self.assertIn("error", self.invoke(**args))
                self.assertFalse(self.state)
        (self.folder / "labels/000042.label").unlink()
        self.assertIn("error", self.invoke(scan_id=42))
        self.assertFalse(self.state)

    def test_unassigned_closer_point_and_ties(self):
        points, truth, ids = read_panoptic_scan(self.folder, 42)
        points[-1, :2] = [1, 0]
        with self.assertRaisesRegex(ValueError, "未分配"):
            nearest_instance(points, truth, ids, "car")
        points[-1, :2] = [10, 0]
        points[0, :2] = points[2, :2]
        hit = nearest_instance(points, truth, ids, "car")
        self.assertEqual((hit["instance_id"], hit["tied_instances"]), (2, 2))

    def test_replay_seeks_and_only_colors_the_instance_in_its_own_frame(self):
        poses = np.tile(np.eye(4)[:3].reshape(1, 12), (50, 1))
        np.savetxt(self.folder / "poses.txt", poses)
        np.savetxt(self.folder / "times.txt", np.arange(50) * 0.1)
        (self.folder / "calib.txt").write_text("Tr: " + " ".join(map(str, poses[0])))
        self.invoke(window_position=2)
        app = AppTest.from_string(
            "from drive_agent_3d.semantickitti_view import render_semantickitti\nrender_semantickitti()"
        )
        app.session_state["sk_view"] = "连续多帧"
        app.session_state["sk_classes"] = ["car"]
        app.session_state["sk_pending_instance"] = self.state["sk_pending_instance"]

        def packet(xyz, colors, groups, raw_count, coordinates):
            return dict(xyz=xyz, colors=colors, groups=groups)

        view = "drive_agent_3d.semantickitti_view"
        with (
            patch(f"{view}.sequence_root", return_value=self.folder.parent),
            patch(f"{view}.streamed_scan", side_effect=packet),
            patch(f"{view}.render_general_chat"),
            patch(f"{view}.replay") as replay,
        ):
            app.run()
            self.assertFalse(app.exception)
            frames, _, numbers, _ = replay.call_args.args
            self.assertEqual(numbers, [40, 42, 49])
            self.assertEqual(replay.call_args.kwargs["index"], 1)
            self.assertTrue(replay.call_args.kwargs["seek_token"])
            self.assertEqual([i for i, f in enumerate(frames) if f.get("inspection")], [1])
            drawn = frames[1]["semanticScan"]
            self.assertEqual([(g["layer"], g["count"]) for g in drawn["groups"]], [("context", 3), ("target", 2)])
            np.testing.assert_array_equal(drawn["colors"], [[133, 144, 154]] * 3 + [[255, 209, 102]] * 2)
            np.testing.assert_array_equal(drawn["xyz"][-2:], [[8, 0, 0], [1, 2, 9]])
            app.button(key="sk_clear_instance").click().run()
            self.assertFalse(app.exception)
            self.assertFalse(any(frame.get("inspection") for frame in replay.call_args.args[0]))
