"""Deterministic spatial evidence for exported single-model case studies."""

import unittest
import numpy as np

from drive_agent_3d.seg_eval.audit.case_study import (
    Sample,
    measure,
    read_patch,
    _behind,
)


class TestSpatialEvidence(unittest.TestCase):
    def test_fp_direction_unlabeled_and_disconnected_points(self):
        # One of the two nearby GT targets is across the 2 m window boundary.
        xyz = np.array(
            [
                [0.5, 0.5, 0],
                [0.5, 0.5, 0.1],
                [0.6, 0.5, 0.1],
                [2.45, 0.5, 0],
                [2.57, 0.5, 0],
                [7.0, 3.0, 1],
                [0.5, 0.5, 0.05],
                [0.7, 0.5, 0.05],
            ]
        )
        truth = np.array([0, 0, 0, 0, 1, 0, -1, 2])
        pred = np.array([1, 0, 1, 1, 0, 1, 1, 1])
        region = (truth >= 0) & (truth != 1)
        e = region & (pred == 1)
        names = ["road", "car", "bicycle"]
        p = measure(xyz, truth, pred, e, region, names, draw=True)
        self.assertEqual((p.src, p.dst, p.extent), (0, 1, 4))
        self.assertEqual(p.near, Sample(1, 1))
        self.assertEqual(p.away, Sample(2, 3))
        self.assertEqual(p.outside, Sample(1, 1))
        self.assertEqual(p.local_hits, 1)
        self.assertEqual(len(p.images), 3)
        note = read_patch(p, names, {"kind": "fp"}, en=True)
        self.assertEqual((note["src"], note["dst"]), ("road", "car"))
        self.assertIn("Too few", note["hypothesis"])
        self.assertIn("unresolved", note["hypothesis"])
        with self.assertRaises(ValueError):
            measure(xyz, truth, pred, ~e, region, names)

    def test_instance_gap_excludes_other_instances_and_frame_switches(self):
        # The second bike has returns in the height gap of the selected bike.
        z = np.r_[np.linspace(0, 0.4, 15), np.linspace(1, 1.4, 15), 0.6, 0.8]
        xyz = np.column_stack((np.full(len(z), 4.5), np.full(len(z), 0.5), z))
        truth = np.zeros(len(z), int)
        pred = np.ones(len(z), int)
        eligible = np.arange(len(z)) < 30
        names = ["bicycle", "pedestrian", "manmade"]
        p = measure(
            xyz, truth, pred, eligible, eligible, names, isolated=True, draw=True
        )
        self.assertAlmostEqual(p.height_gap[1] - p.height_gap[0], 0.6)
        self.assertEqual(p.local, Sample(30, 30))
        self.assertIsNone(p.outside.rate)
        self.assertIsNone(
            measure(xyz, truth, pred, eligible, eligible, names).height_gap
        )
        story = read_patch(
            p,
            names,
            {"kind": "object"},
            [dict(denom=13, n=11, leader=1), dict(denom=12, n=14, leader=2)],
        )
        self.assertIn("0.60 m", story["title"])
        self.assertIn("第 14 帧", story["history"])
        self.assertIn("人造物", story["history"])

    def test_patch_center_stays_in_selected_cell(self):
        # A different cell has an error closer to the selected cell's center.
        xyz = np.array([[0.01, 0.01, 0], [0.04, 0.05, 0], [1.001, 0.5, 0]])
        t = np.zeros(3, int)
        p = np.ones(3, int)
        patch = measure(xyz, t, p, t != p, t == 0, ["bicycle", "road"])
        self.assertEqual(patch.center, (0.04, 0.05))

    def test_upper_lower_and_slope_control(self):
        x, y = np.meshgrid(np.linspace(0, 1, 11), np.linspace(0, 1, 11))
        xyz = np.column_stack((x.ravel(), y.ravel(), (0.25 * x + 0.01 * y**2).ravel()))
        truth = np.zeros(len(xyz), int)
        pred = (xyz[:, 0] > 0.5).astype(int)
        names = ["terrain", "vegetation"]
        p = measure(xyz, truth, pred, pred != truth, truth == 0, names)
        self.assertGreater(p.high.rate - p.low.rate, 80)
        self.assertLess(abs(p.flattened_gap), 10)
        self.assertIn("坡度", read_patch(p, names, {"kind": "pair"})["title"])
        # A road scan line alone cannot determine a plane.
        xyz[:, 1] = 0
        p = measure(xyz, truth, pred, pred != truth, truth == 0, names)
        self.assertIsNone(p.flattened_gap)

    def test_rider_and_ego_bearing_counterexample(self):
        z = np.linspace(0, 2, 64)
        xyz = np.column_stack((np.ones(64), np.ones(64), z))
        truth = np.zeros(len(z), int)
        pred = np.where(z < 0.9, 2, 1)
        names = ["motorcyclist", "person", "motorcycle"]
        p = measure(xyz, truth, pred, truth != pred, truth == 0, names)
        note = read_patch(p, names, {"kind": "object"})
        self.assertIn("低处最常判为摩托车", note["observation"])
        self.assertIn("高处最常判为行人", note["observation"])
        self.assertIn("接触", note["check"])
        # Circular bearing wrap, with near and more distant returns outside the range gate.
        query = np.array([[-5.0, 0.01, 0], [5.0, 0, 0], [0, 2.0, 0]])
        background = np.array([[-6.0, -0.01, 1], [5.2, 0, 1], [0, 18.0, 1]])
        self.assertEqual(_behind(query, background), 1)
        p = measure(
            xyz,
            truth,
            pred,
            truth != pred,
            truth == 0,
            ["pedestrian", "building", "sidewalk"],
        )
        self.assertEqual(p.background, (0, 0))

    def test_selected_boundary_is_not_evidence_of_boundary_bias(self):
        x = np.r_[np.full(30, 0.5), np.full(30, 1.0), 0.4]
        xyz = np.column_stack((x, np.zeros((len(x), 2))))
        truth = np.r_[np.zeros(60, int), 1]
        pred = np.r_[np.ones(30, int), np.zeros(30, int), 1]
        names = ["road", "sidewalk"]
        p = measure(xyz, truth, pred, truth != pred, truth == 0, names)
        self.assertEqual(p.near, Sample(30, 30))
        self.assertEqual(p.away, Sample(0, 30))
        self.assertIn("交界", read_patch(p, names, {"kind": "pair"})["title"])
        self.assertIn("预选", read_patch(p, names, {"kind": "edge"})["caution"])
        self.assertNotIn("交界", read_patch(p, names, {"kind": "edge"})["title"])
