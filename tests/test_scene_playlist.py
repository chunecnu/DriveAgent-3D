import unittest

import numpy as np

from drive_agent_3d.scene_playlist import Clip, frame_addresses, playback_times, relative_poses, scene_slices
from drive_agent_3d.tracking_view import number_segment


class ScenePlaylistTest(unittest.TestCase):
    def test_nonconsecutive_order_and_clock(self):
        clips = [Clip("three", 8, 9), Clip("one", 1, 2)]
        addresses = frame_addresses(clips)
        self.assertEqual(addresses, [("three", 8), ("three", 9), ("one", 1), ("one", 2)])
        names = [s for s, _ in addresses]
        np.testing.assert_allclose(playback_times([9000000, 9450000, 1000000, 1550000], names),
                         [0, .45, .95, 1.5])
        self.assertEqual(list(scene_slices(names, 4)), [slice(0, 2), slice(2, 4)])

    def test_reference_per_log_and_disjoint_track_ids(self):
        poses = np.repeat(np.eye(4)[None], 3, axis=0)
        poses[:, 0, 3] = [100, -300, 125]
        result = relative_poses(poses, ["A", "B", "A"])
        np.testing.assert_allclose(result[:, 0, 3], [0, 0, 25])
        a = [[{"id": "G001"}, {"id": "G002"}]]
        b = [[{"id": "G001"}], [{"id": "G001"}]]
        number_segment(b, number_segment(a, 0))
        self.assertEqual([frame[0]["id"] for frame in b], ["G003", "G003"])
