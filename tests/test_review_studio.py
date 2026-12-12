"""Regression coverage for the scan strip and instance result cards."""
from io import BytesIO
import unittest

import numpy as np
from PIL import Image

from drive_agent_3d.replay_view import scan_preview, streamed_scan
from drive_agent_3d.semantickitti_targets import NAMES, decorate_targets, ranked_cars, vehicle_count
from drive_agent_3d.waymo_device import read_packet, SCAN_PATH


class ReviewStudioTests(unittest.TestCase):
    def setUp(self):
        self.xyz = np.array([[10, 0, 0], [3, 4, 7], [0, 5, 2], [1, 0, 0]], np.float32)
        self.tint = np.zeros_like(self.xyz, dtype=np.uint8)
        self.ids = np.array([12, 12, 5, 42], np.uint32)
        self.truth = np.array([NAMES.index("car")] * 3 + [NAMES.index("road")])

    def test_only_direct_frame_prompts_are_shortcuts(self):
        self.assertEqual(vehicle_count("标出这帧离我最近的三辆车"), 3)
        self.assertEqual(vehicle_count("Show the 2 nearest cars in this scan."), 2)
        for prompt in ("高亮前方最近的三辆车", "高亮每一帧最近的一辆车", "找出最近的三辆车并计算召回率"):
            self.assertIsNone(vehicle_count(prompt))

    def test_nearest_labeled_point_and_stable_tie_break(self):
        ranked = ranked_cars(self.xyz, self.truth, self.ids, 2)
        self.assertEqual([x["instance_id"] for x in ranked], [5, 12])
        self.assertEqual(ranked[1]["min_horizontal_distance_m"], 5)
        self.assertEqual(ranked[1]["points"], 2)
        rows = decorate_targets(dict(instance_id=12, ranked=ranked), self.ids, self.xyz, self.tint)
        self.assertEqual([r["id"] for r in rows if r["selected"]], [12])
        self.assertTrue(np.array_equal(self.tint[0], self.tint[1]))
        self.assertFalse(np.array_equal(self.tint[0], self.tint[2]))
        self.assertFalse(self.tint[3].any())

    def test_nearby_points_without_identity_do_not_invent_a_car(self):
        self.ids[2] = 0
        self.assertEqual(ranked_cars(self.xyz, self.truth, self.ids, 3), [])
        self.assertEqual(ranked_cars(self.xyz, self.truth, None, 3), [])

    def test_thumbnail_is_independent_of_full_scan(self):
        before = self.xyz.copy()
        for n in (0, len(before)):
            with Image.open(BytesIO(scan_preview(self.xyz[:n], self.tint[:n]))) as preview:
                self.assertEqual((preview.format, preview.size), ("JPEG", (144, 78)))
        np.testing.assert_array_equal(self.xyz, before)

    def test_private_previews_use_protected_transport_and_scan_lifetime(self):
        window = []
        packet = streamed_scan(self.xyz, self.tint, [], 4, "test", private_packets=window)
        self.assertEqual(packet["count"], 4)
        for field in ("url", "preview"):
            self.assertTrue(packet[field].startswith(SCAN_PATH))
            self.assertIsNotNone(read_packet(packet[field].removeprefix(SCAN_PATH)))
        self.assertTrue(read_packet(packet["preview"].removeprefix(SCAN_PATH)).startswith(b"\xff\xd8"))
        window.clear()
        self.assertIsNone(read_packet(packet["preview"].removeprefix(SCAN_PATH)))
