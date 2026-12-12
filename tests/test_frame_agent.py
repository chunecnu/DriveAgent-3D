import unittest

import numpy as np

from drive_agent_3d.frame_agent import FrameAnalysis


class FrameAnalysisTest(unittest.TestCase):
    def test_directed_pair_selects_table_row_and_logs_frame(self):
        matrix = np.zeros((16, 16), dtype=int)
        matrix[12, 12], matrix[12, 13], matrix[13, 12] = 10, 3, 1
        frame = FrameAnalysis({"sample_data_token": "frame_a"}, matrix)
        ranking = frame.get_error_ranking(2)
        self.assertEqual(ranking["valid_points"], 14)
        self.assertEqual(ranking["error_points"], 4)
        row = ranking["ranking"][1]
        result = frame.highlight_error_pair(row["truth_class"], row["predicted_class"])
        self.assertEqual((row["rank"], frame.selected_row, result["points"]), (2, 1, 1))
        self.assertEqual(frame.events[-1]["result"]["sample_data_token"], "frame_a")
        self.assertEqual(result["truth_class"], "terrain")

    def test_new_context_without_errors(self):
        frame = FrameAnalysis({"sample_data_token": "frame_b"}, np.eye(16, dtype=int))
        self.assertEqual(frame.get_error_ranking(1)["ranking"], [])
        self.assertFalse(frame.highlight_error_pair("terrain", "sidewalk")["highlighted"])
        self.assertIsNone(frame.selected_row)
