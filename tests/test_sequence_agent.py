import unittest

import numpy as np

from drive_agent_3d.sequence_agent import SequenceAnalysis


def matrix(correct, wrong):
    result = np.zeros((16, 16), dtype=np.int64)
    result[12, 12], result[12, 13] = correct, wrong
    result[13, 12] = 71
    return result


class SequenceAnalysisTest(unittest.TestCase):
    def test_rate_direction_ties_missing_denominator_and_absolute_frame(self):
        analysis = SequenceAnalysis({}, {7: matrix(90, 10), 8: matrix(0, 0),
                                         9: matrix(1, 2), 10: matrix(2, 4)})
        result = analysis.compare_pair_rates("sidewalk", "terrain")
        self.assertEqual(result["highest_frames"], [9, 10])
        self.assertIsNone(result["frames"][1]["percent"])
        self.assertEqual(result["highlight"], {"frame": 9, "truth_id": 12,
                                               "prediction_id": 13, "points": 2})
        self.assertEqual(analysis.compare_pair_rates("sidewalk", "terrain", 10)["highlight"]["points"], 4)

    def test_zero_errors_and_absent_class(self):
        analysis = SequenceAnalysis({}, {15: matrix(20, 0), 16: matrix(0, 0)})
        no_errors = analysis.compare_pair_rates("sidewalk", "terrain")
        self.assertEqual(no_errors["highest_frames"], [15])
        self.assertIsNone(no_errors["highlight"])
        absent = analysis.compare_pair_rates("bus", "car")
        self.assertFalse(absent["highest_frames"])
        self.assertIsNone(absent["highlight"])

    def test_frame_local_distance_uses_ego_points_and_scene_address(self):
        from drive_agent_3d.semantic_filter import SemanticFilter
        xyz = np.array([[3, 0, 4], [3.1, 0, 4], [8, 0, 0], [11, 0, 0], [-3, 0, 4]])
        pred = np.full(len(xyz), 6)
        truth = np.zeros(len(xyz), dtype=int)
        semantic = SemanticFilter({8: (xyz, truth, pred), 9: (xyz, truth, pred)})
        scoped = semantic.apply(["人"], "replace", "auto", "front", None, frame_number=9)
        self.assertEqual((scoped["frames"], scoped["points"]), (1, 4))
        self.assertEqual(semantic.indices(8).size, 0)
        semantic.apply([], "refine", "auto", None, None, "gray")
        self.assertEqual(semantic.selection["frame_number"], 9)
        boxes = [dict(id=i, instance_token=i, name="pedestrian", center=center,
                      size=[1, 1, 1], rotation=np.eye(3)) for i, center in
                 (("far", [8, 0, 0]), ("near", [3, 0, 4]))]
        calls = []
        def load(number):
            calls.append(number)
            return boxes
        view = SequenceAnalysis({"playback_frame": 9, "distance_label_source": "truth"}, {},
                                semantic=semantic, boxes_for=load, addresses={8: ("a", 40), 9: ("b", 1)})
        result = view.measure_distance()
        self.assertEqual((result["scene"], result["frame"], result["unmatched_points"]), ("b", 1, 1))
        self.assertEqual([(b["points_in_box"], b["center_3d_m"], b["center_horizontal_m"])
                          for b in result["instances"]], [(2, 5., 3.), (1, 8., 8.)])
        self.assertEqual(calls, [9])
        self.assertEqual(view.measure_distance(frame_number=8)["selected_points"], 0)
        self.assertIn("error", view.measure_distance(frame_number=0))
        self.assertEqual(calls, [9])
        view.boxes_for = lambda number: []
        missing = view.measure_distance()
        self.assertEqual((missing["instances"], missing["nearest_point_3d_m"]), ([], 5.0))
