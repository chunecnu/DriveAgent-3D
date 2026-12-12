import unittest

import numpy as np

from types import SimpleNamespace

from drive_agent_3d.segmentation_diagnosis import apply_diagnosis, diagnose, error_masks
from drive_agent_3d.semantic_filter import SemanticFilter
from drive_agent_3d.semantic_commands import direct_reply, request_window
from drive_agent_3d.segmentation_errors import confusion_matrix


class SegmentationDiagnosisTests(unittest.TestCase):
    def test_class_masks_directions_ignore_and_scene_addresses(self):
        truth = np.array([15, 15, 15, 10, 4, -1])
        pred = np.array([15, 10, 10, 15, 4, 15])
        matrix = confusion_matrix(truth, pred)
        empty = np.zeros_like(matrix)
        frames = {8: matrix, 9: matrix.copy(), 10: empty}
        addresses = {8: ("a", 40), 9: ("b", 1), 10: ("b", 2)}
        result = diagnose(frames, addresses, "植物")
        self.assertEqual(result["ties"], [8, 9])
        self.assertEqual(result["total_frames"], 3)
        self.assertEqual(len(result["ranking"]), 2)
        row = result["focus"]
        self.assertEqual((row["scene"], row["frame"], row["class_iou_percent"]), ("a", 40, 25.0))
        self.assertEqual((row["tp"],row["fn"],row["fp"]), (1,2,1))
        self.assertEqual(result["missed_as"], {"driveable_surface": 2})
        self.assertEqual(result["false_from"], {"driveable_surface": 1})
        masks = error_masks(truth, pred, "vegetation")
        self.assertEqual(np.flatnonzero(masks["漏分"]).tolist(), [1,2])
        self.assertEqual(np.flatnonzero(masks["误检"]).tolist(), [3])
        self.assertEqual(diagnose(frames, addresses, frame_number=9)["focus"]["frame"], 1)
        self.assertIn("error", diagnose(frames, addresses, "bus"))

    def test_overall_and_class_rank_can_choose_different_frames(self):
        a = np.zeros((16,16),dtype=int)
        a[15,15], a[6,3] = 12, 2
        b = np.zeros_like(a)
        b[15,15], b[15,3], b[3,3], b[6,6] = 4, 4, 30, 2
        frames, addr = {1:a, 2:b}, {1:("s",1), 2:("s",2)}
        overall = diagnose(frames, addr)
        self.assertEqual(overall["focus"]["playback_frame"], 1)
        self.assertEqual(overall["focus"]["category"], "car")
        self.assertAlmostEqual(overall["focus"]["score_percent"], 100/3, places=4)
        self.assertEqual(diagnose(frames, addr, "vegetation")["focus"]["frame"], 2)


    def test_sequence_gpt_calls_accumulate_within_turn_in_playback_order(self):
        frames = {n: np.zeros((16,16), dtype=int) for n in range(3,8)}
        frames[4][15,3] = 3
        frames[6][3,15] = 5
        addresses = {n: ("a" if n < 6 else "b", n if n < 6 else n-5) for n in frames}
        view = SimpleNamespace(diagnosis=None)
        for n in (7, 4, 5, 6, 3):
            result = apply_diagnosis(view, frames, addresses, "植物", frame_number=n)
        self.assertEqual([r["playback_frame"] for r in result["display_frames"]], list(frames))
        self.assertEqual(result["seek_frame"], 3)
        self.assertEqual([(r["fn"], r["fp"]) for r in result["display_frames"]],
                         [(0,0),(3,0),(0,0),(0,5),(0,0)])
        self.assertIsNone(result["display_frames"][-1]["class_iou_percent"])
        self.assertEqual(result["display_frames"][-1]["frame"], 2)
        self.assertIn("error", apply_diagnosis(view,frames,addresses,"植物",scope="window",last_frame=8))
        self.assertIs(view.diagnosis, result)
        worst = apply_diagnosis(view,frames,addresses,"植物")
        self.assertNotIn("display_frames", worst)
        self.assertEqual(worst["focus"]["playback_frame"], 4)

    def test_five_frame_command_and_follow_up_reuse_the_actual_class(self):
        from unittest.mock import patch
        points = np.zeros((2,3)); labels = np.array([15,3]); pred = np.array([3,15])
        numbers = range(8,15)
        semantic = SemanticFilter({n: (points,labels,pred) for n in numbers})
        view = SimpleNamespace(commands=SimpleNamespace(model="m"), semantic=semantic, diagnosis=None,
                    context={"scene":"s", "frame":11, "playback_frame":11}, addresses={n:("s",n) for n in numbers},
                    matrices={n:confusion_matrix(labels,pred) for n in numbers})
        with patch("drive_agent_3d.semantic_commands.st"):
            text = direct_reply("把第8到12帧的植物分割出来", view)
            self.assertIn("共 5 帧", text)
            self.assertEqual([n for n in numbers if semantic.applies_to(n)], list(range(8,13)))
            text = direct_reply("前五帧里把漏分和误检分别高亮", view)
        self.assertIn("共 5 帧", text)
        self.assertEqual([r["category"] for r in view.diagnosis["display_frames"]], ["vegetation"]*5)
        self.assertTrue(all((r["fn"],r["fp"])==(1,1) for r in view.diagnosis["display_frames"]))
        self.assertIsNone(request_window("第5帧把车分割出来",numbers,11)[1])
        self.assertIsNotNone(request_window("这五帧里把车分割出来",numbers,11)[2])
        follow = direct_reply("这五帧里把漏分和误检分别高亮", view)
        self.assertIn("共 5 帧", follow)
        self.assertEqual(request_window("给我分割五帧的植被", list(range(1,6)), 3)[1], [1,2,3,4,5])
        self.assertIsNone(direct_reply("这五帧里把植物高亮，再比较两模型的 mIoU", SimpleNamespace(**{**vars(view),"addresses":dict(list(view.addresses.items())[:5])})))
