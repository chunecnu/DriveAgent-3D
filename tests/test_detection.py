import unittest
from math import pi
import json
from pathlib import Path
import tempfile

import numpy as np

from drive_agent_3d.detection_agent import DetectionQuery
from drive_agent_3d.detection_inference import ego_predictions


class DetectionTest(unittest.TestCase):
    def test_nearest_visible_predicted_center_and_absent_layer(self):
        boxes = [dict(id="P001", name="car", center=[-1,0,0], score=.9),
                 dict(id="P002", name="car", center=[3,-4,8], score=.8),
                 dict(id="P003", name="car", center=[10,2,0], score=.7)]
        query = DetectionQuery({}, {"prediction": boxes})
        result = query.lookup("prediction","car","front",5,True)
        self.assertEqual(query.focus, "P002")
        self.assertEqual(result["highlight"]["distance_m"], 5)
        self.assertEqual(result["count"], 1)
        query.lookup("prediction","car","front_left",3,True)
        self.assertEqual(query.focus, "")
        self.assertIn("error",query.lookup("annotation",None,"all",None,False))

    def test_lidar_box_pose_to_ego_and_dimensions(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder)/"boxes.json"
            path.write_text(json.dumps([dict(center=[1,2,3],size=[4,2,1.5],yaw=pi/2,
                                             name="car",score=.75)]))
            sensor = np.array([[0,-1,0,1],[1,0,0,2],[0,0,1,3],[0,0,0,1]])
            result, = ego_predictions(path,sensor)
        np.testing.assert_allclose(result["center"],[-1,3,6])
        np.testing.assert_allclose(result["rotation"],np.diag([-1,-1,1]),atol=1e-12)
        self.assertEqual(result["size"],[4,2,1.5])
        self.assertEqual(result["id"],"P001")
