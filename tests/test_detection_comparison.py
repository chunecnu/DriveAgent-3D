import unittest

from drive_agent_3d.detection_agent import DetectionQuery, build_detection_agent
from drive_agent_3d.detection_comparison import DetectionComparison


def box(key, x, name="car", score=None):
    row = dict(id=key, name=name, center=[x, 0., 0.], size=[4., 2., 1.5])
    if score is not None:
        row["score"] = score
    return row


class ComparisonTest(unittest.TestCase):
    def setUp(self):
        truth = [box("G1", 3.), box("G2", 10.), box("G3", 11., "pedestrian")]
        preds = {"A": [[box("A/3", 3.1, score=.7), box("A/1", 3.5, score=.9),
                         box("A/2", 12., score=.8)], None, []],
                 "B": [[box("B/1", 3.2, score=.8), box("B/2", 10.3, score=.7)],
                       [], []]}
        self.data = DetectionComparison([("s1", 25), ("s1", 26), ("s2", 25)],
                                        [truth, truth, []], preds, 2.)
        ctx = dict(scene="s1", frame=25, classes=["car","pedestrian"], score_threshold=.3)
        self.query = DetectionQuery(ctx, {}, comparison=self.data)

    def test_matching_duplicates_classes_boundary_and_empty(self):
        result = self.data.report(range(3))
        self.assertEqual(result["scored_frames"], 2)
        self.assertEqual(result["missing"], [dict(scene="s1", frame=26, models=["A"])])
        a, b = result["models"]
        self.assertEqual((a["matched"], a["false_positive"], a["missed"]), (1, 2, 2))
        self.assertEqual((b["matched"], b["false_positive"], b["missed"]), (2, 0, 1))
        self.assertIsNone(self.data.report([2])["models"][0]["recall"])
        self.assertEqual(self.data.report([1])["models"], [])

    def test_only_models_and_frame_scoped_highlight(self):
        hit = self.query.compare(False, None, 25, "car", "B", "unique_hit", True)
        self.assertEqual([row["id"] for row in hit["examples"]], ["B/2"])
        self.assertEqual(self.query.difference["positions"], [0])
        miss = self.query.compare(False, None, None, "car", "A", "unique_miss", False)
        self.assertEqual([row["id"] for row in miss["examples"]], ["G2"])
        all_frames = self.query.compare(True, None, None, None, None, None, False)
        self.assertEqual(len(all_frames["per_frame"]), 3)
        self.assertIn("error", self.query.compare(False, "s2", 12, None, None, None, False))
        self.assertIn("compare_detection_models", [t.name for t in build_detection_agent(self.query, "test").tools])
