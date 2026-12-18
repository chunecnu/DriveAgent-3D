"""Long playback uses one bounded stream with independent sensor clocks."""

from base64 import b64decode
from pathlib import Path
from types import SimpleNamespace
import unittest

import numpy as np

from drive_agent_3d.scene_stream import Timeline, request_range, encode
from drive_agent_3d.waymo_device import view_state


class SceneStreamTests(unittest.TestCase):
    def test_native_ids_and_scene_cut(self):
        for waymo in (False, True):
            def frame(t, waymo=waymo):
                return Path(str(t)) if waymo else SimpleNamespace(timestamp=t)

            files = {"b": [frame(500000), frame(600000)], "a": [frame(5000), frame(155000)]}
            line = Timeline.build(files, ["b", "a"], waymo)
            first = 0 if waymo else 1
            self.assertEqual(line.address(2), ("a", first))
            self.assertEqual(line.address(1), ("b", first + 1))
            for i in range(len(line)):
                self.assertEqual(line.position(*line.address(i)), i)
            self.assertEqual(line.offsets, (0, 2, 4))
            self.assertAlmostEqual(line.duration_s, .75)
            timing = np.frombuffer(b64decode(line.delays), dtype="<u4")
            np.testing.assert_array_equal(timing, [0, 100000, 500000, 150000])
            for invalid in ([], ["a", "a"]):
                with self.assertRaises(ValueError):
                    Timeline.build(files, invalid, waymo)
            with self.assertRaises(IndexError):
                line.position("b", first + 2)
            with self.assertRaises(IndexError):
                line.address(len(line))

    def test_bounded_batches(self):
        self.assertEqual(list(request_range(None, "a", 10, 34149)), [10, 11, 12, 13])
        for start in (-1, False, 100, "/path", None):
            self.assertEqual(request_range(dict(scope="a", start=start), "a", 3, 100), range(3, 7))
        self.assertEqual(request_range(dict(scope="old", start=7), "a", 3, 100), range(3, 7))
        self.assertEqual(request_range(dict(scope="a", start=98), "a", 3, 100), range(98, 100))

    def test_density_and_shared_selection(self):
        cloud = np.arange(30, dtype="f4").reshape(10, 3)
        colors = np.zeros_like(cloud, dtype=np.uint8)
        full = encode(cloud, colors, None, None)
        self.assertEqual(len(b64decode(full["bytes"])), 9 * len(cloud))
        preview = encode(cloud, colors, np.arange(10) < 6, 3)
        self.assertEqual((preview["count"], preview["groups"][-1]["count"]), (6, 6))
        key = "waymo_stream_validation_pick"
        selection = {key: ["b", "a"], "waymo_view": "自选场景连播"}
        state = {**selection, key+"_append": True, key+"_replace": False, "general_chat": 1}
        self.assertEqual(view_state(state), selection)
