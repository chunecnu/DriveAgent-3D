from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import numpy as np

from drive_agent_3d.semantic_commands import SceneSegmentation, parse_command, restore_batch_page
from drive_agent_3d.semantic_filter import SemanticFilter


class SemanticCommandTests(unittest.TestCase):
    def test_shortcuts_and_requests_delegated_to_agent(self):
        for text in ("把植物分割出来", "提取植被", "高亮 vegetation"):
            self.assertEqual(parse_command(text), (["vegetation"], False, None, None))
        self.assertEqual(parse_command("从 scene-0003 开始，连续两个场景把植物和车分割出来"),
                         (["vegetation", "car"], False, "scene-0003", 2))
        self.assertEqual(parse_command("把整个场景的植物分割出来"), (["vegetation"], False, None, 1))
        self.assertEqual(parse_command("请连续分割3个场景的植物"), (["vegetation"], False, None, 3))
        self.assertEqual(parse_command("把整段回放里的植被分割出来"), (["vegetation"], True, None, None))
        for text in ("什么是植被分割？", "不要分割植物", "把前方20米内的植物分割出来", "把植物分割出来再算占比"):
            self.assertIsNone(parse_command(text))

    def test_scoped_prediction_computes_and_reuses_only_requested_frames(self):
        xyz = np.zeros((3, 3))
        frames = {i: (xyz, np.array([15, 15, 15]), None) for i in [2, 3]}
        view = SemanticFilter(frames, load_prediction=Mock(return_value=np.array([1, 15, 0])))
        for _ in range(2):
            result = view.apply(["植物"], "replace", "auto", None, None, frame_number=3)
            self.assertEqual((result["points"], result["source"]), (1, "prediction"))
        view.load_prediction.assert_called_once_with(3, 3)
        self.assertIsNone(frames[2][2])
        self.assertEqual(view.indices(2).size, 0)

    def test_batch_keeps_empty_scene_and_checks_bounds_before_navigation(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"scan").write_bytes(bytes(60))
            scenes = {}
            for name, raw in [("scene-0001", [30, 0, 30]), ("scene-0003", [0, 0, 0])]:
                np.array(raw, dtype="u1").tofile(root/name)
                scenes[name] = [SimpleNamespace(scan_path="scan", label_path=name)]
            commands = SceneSegmentation(root, scenes, tuple(scenes), None, None, False)
            with patch("drive_agent_3d.semantic_commands.st") as ui:
                ui.session_state = {}
                self.assertIn("error", commands.batch(["植物"], "scene-0001", 3))
                self.assertNotIn("semantic_batch_open", ui.session_state)
                result = commands.batch(["植物"], "scene-0001", 2)
                self.assertEqual((result["source"], result["points"], result["frames"]), ("truth", 2, 2))
                self.assertEqual(result["matched_scenes"], 1)
                self.assertEqual([row["vegetation"] for row in result["per_scene"]], [2, 0])
                restore_batch_page()
                self.assertEqual(ui.session_state["seg_playlist_next_scene-0001"], ["scene-0003"])
                self.assertEqual(ui.session_state["semantic_batch_filter"]["categories"], ["vegetation"])
