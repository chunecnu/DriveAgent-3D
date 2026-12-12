import tempfile
import unittest
from pathlib import Path

import numpy as np

from drive_agent_3d.semantickitti import ious, metrics, read_scan, trajectory


class SemanticKITTITest(unittest.TestCase):
    def test_instance_bits_and_moving_classes(self):
        with tempfile.TemporaryDirectory() as directory:
            seq = Path(directory)
            (seq / "velodyne").mkdir()
            (seq / "labels").mkdir()
            np.zeros((4, 4), dtype="<f4").tofile(seq / "velodyne/000012.bin")
            np.array([252 | (13 << 16), 70, 254, 1], dtype="<u4").tofile(
                seq / "labels/000012.label"
            )
            points, truth = read_scan(seq, 12)
            self.assertEqual(points.shape, (4, 4))
            np.testing.assert_array_equal(truth, [0, 14, 5, -1])
            matrix = metrics(truth, np.array([0, 18, 5, 12]))
            scores = ious(matrix)
            self.assertEqual(matrix.sum(), 3)
            self.assertTrue(np.isnan(scores[12]))
            self.assertEqual(np.nanmean(scores), 50.0)

    def test_motion_with_camera_lidar_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            seq = Path(directory)
            rot = np.array([[0, -1, 0, 2], [1, 0, 0, 0], [0, 0, 1, 0]])
            (seq / "calib.txt").write_text("Tr: " + " ".join(map(str, rot.flatten())))
            poses = np.tile(np.eye(4)[:3], (3, 1, 1))
            poses[:, 1, 3] = [0, 3, 8]
            np.savetxt(seq / "poses.txt", poses.reshape(3, 12))
            np.savetxt(seq / "times.txt", [0, 0.1, 0.2])
            poses, times = trajectory(seq, [1, 2])
            np.testing.assert_allclose(poses[0], np.eye(4))
            np.testing.assert_allclose(poses[1][:3, 3], [5, 0, 0])
            np.testing.assert_allclose(times, [0, 0.1])
