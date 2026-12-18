"""Scope separation for nuScenes joint playback and detection class filters."""
import unittest

from drive_agent_3d.fusion_playlist import SceneSemanticFrames
from drive_agent_3d.fusion_view import filter_detection_classes, joint_box_legend


class FusionPlaylistTests(unittest.TestCase):
    def test_detection_filter_keeps_model_and_truth_on_same_classes(self):
        boxes = {
            "prediction": [{"name": "car"}, {"name": "truck"}, {"name": "pedestrian"}],
            "annotation": [{"name": "car"}, {"name": "bicycle"}, {"name": "trailer"}],
        }
        selection = {"car", "bicycle"}
        filtered = filter_detection_classes(boxes, selection)
        self.assertEqual(filtered["prediction"], [{"name": "car"}])
        self.assertEqual(filtered["annotation"], [{"name": "car"}, {"name": "bicycle"}])
        self.assertEqual(len(boxes["prediction"]), 3)
        self.assertEqual(filter_detection_classes(boxes, set()), boxes)
        self.assertEqual([item["name"] for item in joint_box_legend(selection, False, True)], ["car", "bicycle"])
        self.assertTrue(joint_box_legend(selection, True, False)[0]["dashed"])
        self.assertEqual(joint_box_legend(selection, False, False), [])

    def test_agent_scene_frames_load_on_demand_in_native_numbering(self):
        loaded = []

        def read(number):
            loaded.append(number)
            return ("xyz", "truth", "prediction")

        frames = SceneSemanticFrames(40, read)
        self.assertEqual(list(frames), list(range(1, 41)))
        self.assertEqual(loaded, [])
        self.assertEqual(frames[40], frames[40])
        self.assertEqual(loaded, [40])
        for outside in (0, 41):
            with self.assertRaises(KeyError):
                _ = frames[outside]
