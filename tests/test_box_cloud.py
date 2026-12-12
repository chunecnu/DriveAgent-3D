import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from drive_agent_3d.box_cloud import _align, _pack_returns, box_returns, display_scans, SINGLE, HISTORY


class BoxCloudTest(unittest.TestCase):
    def test_full_cloud_uses_current_sensor_after_sweep_transform(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "scan.bin"
            np.array([[1, 0, 0, 0, 0], [0, 1, 0, 0, 0]], "<f4").tofile(path)
            sweep = np.eye(4)
            sweep[0, 3] = 2
            sensor = np.array([[0,-1,0,3],[1,0,0,2],[0,0,1,0],[0,0,0,1.]])
            files = [(str(path),0,40,m.tolist()) for m in (np.eye(4),sweep)]
            points, sizes = _align(files,sensor)
            np.testing.assert_allclose(points, [[3,3,0],[2,2,0],[3,5,0],[2,4,0]])
            self.assertEqual(sizes,[2,2])

    def test_counts_respect_rotated_box_height_and_overlaps(self):
        box = dict(id="a", center=[1,1,0], size=[4,1,2],rotation=[[0,-1,0],[1,0,0],[0,0,1]])
        points = np.array([[1,2,0],[2,1,0],[1,-1,1],[1,1,1.1]])
        mask, counts = box_returns(points,2,[box,dict(box,id="b")])
        np.testing.assert_array_equal(mask,[True,False,True,False])
        self.assertEqual(counts,{"a":(1,2),"b":(1,2)})

    def test_history_and_single_never_request_future_data(self):
        scans = [dict(lag=0),dict(lag=.05)]
        self.assertEqual(display_scans(None,None,None,scans,SINGLE), scans[:1])
        self.assertEqual(display_scans(None,None,None,scans,HISTORY), scans)

    def test_replay_packing_preserves_frame_alignment_and_semantic_indices(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / "scan.bin"
            np.array([[1, 0, 0, 0, 0], [0, 2, 0, 0, 0]], "<f4").tofile(path)
            sweep = np.eye(4)
            sweep[0, 3] = 3
            pose = np.eye(4)
            pose[1, 3] = 5
            files = [(str(path), 0, 40, m.tolist()) for m in (np.eye(4), sweep)]
            for skip, expected in [(False, [[1,5,0],[0,7,0],[4,5,0],[3,7,0]]),
                                   (True, [[4,5,0],[3,7,0]])]:
                binary, origin, step, sizes = _pack_returns(files, pose, skip)
                decoded = np.frombuffer(binary, "<i2").reshape(-1, 3) * step + origin
                np.testing.assert_allclose(decoded, expected, atol=step/2)
                self.assertEqual(sizes, [2, 2])
            binary, _, _, _ = _pack_returns(files[:1], pose, True)
            self.assertEqual(binary, b"")

    def test_display_window_caps_longer_model_manifests(self):
        scans = [dict(lag=i*.05) for i in range(11)]
        self.assertEqual(display_scans(None, None, None, scans, HISTORY), scans[:10])
        self.assertEqual(len(scans), 11)
