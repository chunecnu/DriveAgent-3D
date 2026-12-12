import unittest

import numpy as np

from drive_agent_3d.agent_models import agent_model_ids
from drive_agent_3d.paired_predictions import PairedFrame
from drive_agent_3d.segmentation_errors import confusion_matrix, iou_metrics
from drive_agent_3d.sequence_agent import SequenceAnalysis


class AgentMetricsTest(unittest.TestCase):
    def test_model_choices_and_snapshots(self):
        names = ["gpt-6.2-astra", "gpt-audio", "gpt-6.2-sol", "gpt-4o-mini-tts",
                 "gpt-5.4-2026-03-05", "gpt-5-search-api", "o3", "chat-latest"]
        choices = agent_model_ids(names)
        self.assertEqual(choices[:2], ["gpt-6.2-sol", "gpt-6.2-astra"])
        self.assertEqual(set(choices[2:]), {"gpt-5.4-2026-03-05", "o3", "chat-latest"})

    def test_prediction_only_class_ignored_points_and_empty_union(self):
        truth = np.array([-1, 0, 0, 0])
        pred = np.array([4, 0, 0, 1])
        metrics = iou_metrics(confusion_matrix(truth, pred))
        self.assertEqual((metrics["valid_points"], metrics["classes_in_mean"]), (3, 2))
        self.assertAlmostEqual(metrics["miou_percent"], 100 / 3)
        self.assertEqual(metrics["per_class"]["bicycle"]["iou_percent"], 0)
        self.assertIsNone(metrics["per_class"]["construction_vehicle"]["iou_percent"])
        empty = PairedFrame({}, truth[:1], pred[:1], pred[:1]).compare_frame_iou()
        self.assertIsNone(empty["miou_change_percentage_points"])

    def test_window_pools_points_and_pair_recomputes_both_models(self):
        truth = np.array([0, 0, 1, 1])
        baseline = np.array([1, 0, 1, 1])
        pair = PairedFrame({}, truth, baseline, truth)
        self.assertAlmostEqual(pair.compare_frame_iou()["miou_change_percentage_points"], 125 / 3)
        window = SequenceAnalysis({}, {5: confusion_matrix(truth[:1], baseline[:1]),
                                       6: confusion_matrix(truth[1:], baseline[1:])})
        result = window.get_window_iou()
        self.assertAlmostEqual(result["window"]["miou_percent"], 175 / 3)
        self.assertEqual([r["miou_percent"] for r in result["frames"]], [0., 100.])
        self.assertEqual(window.get_window_iou(5)["valid_points"], 1)
        self.assertIn("error", window.get_window_iou(4))
        self.assertIsNone(window.result)
        self.assertIsNone(pair.focus)
