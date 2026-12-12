import unittest
import numpy as np

from drive_agent_3d.paired_predictions import PairedFrame
from drive_agent_3d.paired_window import PairedWindow, contiguous_runs, correction_masks


def frame(truth, a, b):
    return PairedFrame({}, np.array(truth), np.array(a), np.array(b))


class PairedWindowTest(unittest.TestCase):
    def test_pooled_iou_and_valid_point_indices(self):
        one = frame([-1, 12, 12, 12, 13], [13, 13, 13, 12, 12], [12, 12, 0, 12, 13])
        two = frame([12] * 9, [12] * 9, [12] * 9)
        window = PairedWindow({}, {7: one, 8: two})
        report = window.window_iou()
        self.assertAlmostEqual(report["reference_metrics"]["miou_percent"], 100 * (10/13) / 2)
        self.assertAlmostEqual(report["candidate_metrics"]["miou_percent"], 100 * (11/12 + 1) / 3)
        rates = window.correction_rates("sidewalk", "terrain")
        self.assertEqual(rates["jump_to"], 7)
        self.assertEqual(rates["rows"][0]["percent"], 50)
        self.assertIsNone(rates["rows"][1]["percent"])
        self.assertEqual(np.flatnonzero(correction_masks(one, "sidewalk", "terrain")[1]).tolist(), [1])
        self.assertIsNone(window.correction_rates("bicycle", "terrain")["jump_to"])

    def test_ties_and_contiguous_ranges(self):
        f = frame([12], [13], [13])
        report = PairedWindow({}, {4: f, 3: f}).correction_rates("sidewalk", "terrain")
        self.assertEqual(report["highest_frames"], [3, 4])
        self.assertEqual(report["jump_to"], 3)
        self.assertEqual(report["rows"][0]["percent"], 0)
        self.assertEqual(contiguous_runs([1, 2, 4, 5, 6]), [[1, 2], [4, 5, 6]])
