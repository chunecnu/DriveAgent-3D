import unittest

import numpy as np

from drive_agent_3d.paired_predictions import PairedFrame


class PairedFrameTest(unittest.TestCase):
    def test_correctness_changes_at_original_indices(self):
        # Ignored, corrected, newly wrong, wrong to another wrong, unchanged wrong, correct.
        truth = np.array([-1, 12, 12, 4, 7, 15], dtype=np.int8)
        baseline = np.array([2, 13, 12, 2, 5, 15])
        rangeproto = np.array([4, 12, 13, 3, 5, 15])
        frame = PairedFrame({"sample_data_token": "a"}, truth, baseline, rangeproto)
        report = frame.compare("both")
        self.assertEqual(np.flatnonzero(frame.corrected).tolist(), [1])
        self.assertEqual(np.flatnonzero(frame.new_errors).tolist(), [2])
        self.assertEqual(report["valid_points"], 5)
        self.assertEqual(report["net_correct_points"], 0)
        self.assertEqual(report["corrected_transitions"], [
            {"truth": "sidewalk", "reference": "terrain", "candidate": "sidewalk", "points": 1}])
        self.assertEqual(report["new_errors_transitions"], [
            {"truth": "sidewalk", "reference": "sidewalk", "candidate": "terrain", "points": 1}])

    def test_two_tool_calls_in_one_turn_highlight_both(self):
        truth = np.array([12, 13])
        frame = PairedFrame({}, truth, np.array([13, 13]), np.array([12, 12]))
        self.assertEqual(frame.compare("corrected")["highlight"], "corrected")
        self.assertEqual(frame.compare("new_errors")["highlight"], "both")

    def test_no_changes(self):
        truth = np.array([15, -1], dtype=np.int8)
        prediction = np.array([14, 0])
        frame = PairedFrame({}, truth, prediction, prediction)
        summary = frame.compare("corrected")
        self.assertEqual((summary["corrected"], summary["new_errors"]), (0, 0))
        self.assertEqual(summary["corrected_transitions"], [])
