"""Independent checks for spatial bins, class ties and plot coordinates."""

import re
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np

from drive_agent_3d.seg_eval.audit import build, catalog, figures, review
from drive_agent_3d.seg_eval.evidence import boundary_mask
from drive_agent_3d.seg_eval.metrics import evaluate, sparse_counts


class MeasurementInvariants(unittest.TestCase):
    def test_sparse_projections_use_the_correct_prediction_axis(self):
        from tools.check_archive import projections

        hist = np.array([[1, 4], [2, 2], [3, 7], [55, 9]], dtype=np.int32)
        a, b = projections(hist, 2)
        self.assertEqual(a[0, 0].tolist(), [4, 9])
        self.assertEqual(b[0, 0].tolist(), [2, 11])
        self.assertEqual((a[6, 1, 1], b[6, 1, 1]), (9, 9))
        with self.assertRaises(ValueError):
            projections(hist[[0, 0]], 2)

    def test_geometry_agrees_with_naive_points_and_display(self):
        rng = np.random.default_rng(321)
        xyz = rng.normal(size=(100, 3)) * 0.25
        xyz[:6] = [[v, 0, 0] for v in (10, 20, 30, 40, 50, 70)]
        xyz[6:10] = [[-1, 1, -1], [1, 1, 0], [0, 0, 2], [0, 0, 0]]
        t = rng.integers(0, 3, len(xyz), dtype="i1")
        t[10:15] = -1
        p = rng.integers(0, 3, len(xyz), dtype="i1")
        ego = np.eye(4)
        ego[:2, :2] = [[0, -1], [1, 0]]
        ego[:2, 3] = [1.5, -1.5]
        with TemporaryDirectory() as root, patch.object(build, "CACHE", Path(root)):
            packets = list(
                build.spatial(
                    xyz, t, [p], 3, ego, np.eye(4), np.array([True, False, False])
                )
            )
        cube = catalog.array(packets[0][0], 16, 3, 3)
        valid = t >= 0
        for i, name in enumerate(catalog.GROUPS[:-1]):
            sel = review.point_slice(xyz, ego, name) & valid
            independent = np.zeros((3, 3), int)
            np.add.at(independent, (t[sel], p[sel]), 1)
            np.testing.assert_array_equal(cube[i], independent)
        for j in range(6):
            self.assertTrue(review.point_slice(xyz, ego, catalog.GROUPS[j + 1])[j])
        dist = np.linalg.norm(xyz[:, None, :] - xyz[None, :, :], axis=2)
        near = ((t[:, None] != t[None, :]) & valid[None, :] & (dist <= 0.2)).any(axis=1)
        for c in range(3):
            np.testing.assert_array_equal(
                boundary_mask(xyz, t, c, 0.2), near & (t == c)
            )
        errors = valid & near & (t != p)
        expected = np.zeros((3, 3), int)
        np.add.at(expected, (t[errors], p[errors]), 1)
        np.testing.assert_array_equal(cube[15], expected)

    def test_paired_histogram_and_reversal_have_conserved_counts(self):
        # A class ID above 15 catches narrow integer products in larger taxonomies.
        rng = np.random.default_rng(704)
        k = 22
        xyz = rng.normal(size=(2000, 3)) * 30
        t = rng.integers(-1, k, len(xyz), dtype="i1")
        a, b = rng.integers(0, k, (2, len(xyz)), dtype="i1")
        sparse = sparse_counts(xyz, t, a, b, k)
        cube = np.zeros((7, k, k, k), np.int64)
        cube.flat[sparse[:, 0]] = sparse[:, 1]
        expected = np.zeros_like(cube)
        for point, label, before, after in zip(xyz, t, a, b):
            if label >= 0:
                band = sum(
                    np.linalg.norm(point) >= edge for edge in (10, 20, 30, 40, 50, 70)
                )
                expected[band, label, before, after] += 1
        np.testing.assert_array_equal(cube, expected)
        full = cube.sum(axis=0)
        normal = evaluate(full, range(k))
        reverse = evaluate(full.swapaxes(1, 2), range(k))
        self.assertEqual(normal["corrected"], reverse["new"])
        self.assertEqual(normal["new"], reverse["corrected"])
        self.assertEqual(normal["corrected"], ((t >= 0) & (a != t) & (b == t)).sum())
        self.assertEqual(normal["new"], ((t >= 0) & (a == t) & (b != t)).sum())

    def test_last_partial_bin_is_centered_on_the_actual_scan(self):
        f = dict(
            n=181,
            median=1.0,
            bins=[(1, 180, 1, 4), (181, 181, 2, 2)],
            worst=[(0,) * 5 + (4,)],
        )
        svg = figures.variation(f, True)
        x, w = re.search(
            r'<rect x="([.0-9]+)" y="[.0-9]+" width="([.0-9]+)" [^>]+><title>181–181',
            svg,
        ).groups()
        self.assertAlmostEqual(
            float(x) + float(w) / 2, 56 + 180.5 * 948 / 181, delta=0.01
        )
