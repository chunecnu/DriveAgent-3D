import unittest

from drive_agent_3d.trackany_data import compare_track, scan_inputs


class TrackAnyTest(unittest.TestCase):
    def test_future_boxes_stay_out_of_inference_and_missing_labels_out_of_error(self):
        seed = {"center":[0,0,0]}
        frames = [dict(token=str(i), path="lidar", ego=[], sensor=[], timestamp=i*500000, boxes=boxes)
                  for i,boxes in enumerate([{"car":seed},{},{"car":{"center":[2,0,0]}}])]
        inputs = scan_inputs(frames)
        self.assertTrue(all("boxes" not in scan for scan in inputs))
        predicted = [{"center":[0,0,0]}, {"center":[1,0,0]}, {"center":[2,0,1]}]
        report = compare_track(frames,"car",predicted)
        self.assertEqual(report["predicted_frames"],2)
        self.assertEqual(report["evaluated_frames"],1)
        self.assertIsNone(report["frames"][0]["prediction_center_global_m"])
        self.assertEqual(report["mean_error_3d_m"],1)
        self.assertEqual(report["worst_frame"],3)
