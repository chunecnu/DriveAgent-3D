import unittest
import numpy as np
from drive_agent_3d.spatial_query import SpatialQuery


class SpatialQueryTest(unittest.TestCase):
    def test_ego_radius_source_and_empty_selection(self):
        xyz = np.array([[12, -16, 5], [12, 17, 0], [-3, -2, 0], [2, 3, 0]])
        truth = np.array([12, 12, 12, -1])
        query = SpatialQuery(xyz, truth, np.array([13, 12, 12, 12]), "truth")
        result = query.match("sidewalk", "front_right", 20, "current")
        self.assertEqual(result["points"], 1)
        self.assertEqual(query.selection["indices"].tolist(), [0])
        query.match("sidewalk", "front", 20, "prediction")
        self.assertEqual(query.selection["indices"].tolist(), [3])
        query.match("sidewalk", "front", 0, "truth")
        self.assertEqual(query.selection["indices"].tolist(), [])
        query.prediction = None
        self.assertIn("error", query.match("sidewalk", "all", None, "prediction"))

    def test_refine_previous_selection_by_model_then_truth(self):
        xyz = np.array([[1, 0, 0], [2, 0, 0], [3, 1, 0], [-2, 1, 0]])
        query = SpatialQuery(xyz, np.array([12, 13, 12, 12]), np.array([12] * 4),
                             "candidate", reference=np.array([13, 13, 12, 13]))
        query.match("sidewalk", "front", 20, "candidate")
        query.previous, query.selection = query.selection, None
        query.match("terrain", "all", None, "reference", within_previous=True)
        self.assertEqual(query.selection["indices"].tolist(), [0, 1])
        query.match("sidewalk", "all", None, "truth", within_previous=True)
        self.assertEqual(query.selection["indices"].tolist(), [0])
