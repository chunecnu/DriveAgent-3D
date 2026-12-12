import unittest
from base64 import b64decode

import numpy as np

from drive_agent_3d.object_tracking import associate_window
from drive_agent_3d.sequence_view import semantic_replay_frames


def detection(x, category="car"):
    return dict(center=[x, 0, 1], size=[4, 2, 1], name=category, score=.9)


class TrackingReplayTest(unittest.TestCase):
    def test_ego_motion_missing_observation_and_new_class(self):
        poses = np.repeat(np.eye(4)[None], 4, axis=0)
        poses[:, 0, 3] = [0, 2, 4, 6]
        frames = [[detection(8)], [], [detection(4), detection(4, "bus")], [detection(2)]]
        result = associate_window(frames, [0, .5, 1, 3], poses)
        first, recovered = result[0][0], result[2][0]
        self.assertEqual(first["id"], recovered["id"])
        self.assertNotEqual(recovered["id"], result[2][1]["id"])
        self.assertNotEqual(recovered["id"], result[3][0]["id"])
        self.assertEqual(len(first["history"]), 1)
        np.testing.assert_allclose(recovered["history"], [[8, 0, 1], [8, 0, 1]])
        self.assertEqual(recovered["center"], [4, 0, 1])

    def test_crossing_preserves_distinct_tracks(self):
        frames = [[detection(-3), detection(3)], [detection(1), detection(-1)],
                  [detection(-1), detection(1)]]
        a, b, c = associate_window(frames, [0, .5, 1], [np.eye(4)] * 3)
        self.assertEqual([a[0]["id"], a[1]["id"]], [b[1]["id"], b[0]["id"]])
        self.assertEqual([a[0]["id"], a[1]["id"]], [c[1]["id"], c[0]["id"]])

    def test_playback_shows_only_current_dynamic_points_and_highlight(self):
        cloud = np.array([[1., 0, 0], [0, 1., 0]])
        frames = semantic_replay_frames([cloud] * 3, [np.array([10, 3])] * 3, [4, 5, 6],
                                        "模型预测", [np.zeros(3)] * 3, (5, cloud[:1], "car"),
                                        static_masks=[np.array([True, False])] * 3)
        self.assertEqual([len(f["clouds"]) for f in frames], [1, 2, 1])
        self.assertEqual([f["clouds"][0]["persistent"] for f in frames], [1, 1, 1])
        packet = frames[1]["clouds"][0]
        xyz = np.frombuffer(b64decode(packet["xyz"]), dtype="<i2").reshape(-1, 3)
        np.testing.assert_allclose(xyz * packet["step"] + packet["origin"], cloud, atol=.005)
        self.assertEqual(frames[1]["clouds"][1]["persistent"], 0)
