from contextlib import closing
import json
from pathlib import Path
import sqlite3
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from drive_agent_3d import joint_archive as archive


class JointArchiveTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.folder = Path(folder.name)
        self.labels_dir = self.folder / "lidarseg/val"
        self.labels_dir.mkdir(parents=True)
        self.first, self.second, self.lidar = "1" * 32, "2" * 32, "3" * 32
        self.box = dict(sample_token=self.first, translation=[12, 7, 1], size=[2, 5, 1],
                        rotation=[2 ** -.5, 0, 0, 2 ** -.5], detection_score=.8,
                        detection_name="car")
        self.report = dict(samples=2, detections=1, lidar_files=2)
        (self.folder / "results_nusc.json").write_text(json.dumps(
            {"results": {self.first: [self.box], self.second: []}}
        ))

    def test_token_join_empty_detection_and_ego_transform(self):
        index = archive.index_detection(self.folder, "test", self.report, cache=self.folder)
        ego = np.array([[0, -1, 0, 10], [1, 0, 0, 5], [0, 0, 1, 1], [0, 0, 0, 1]])
        with closing(archive.read_only(index)) as db:
            box, = archive.frame_boxes(db, self.first, ego, 7, .3)
            np.testing.assert_allclose(box["center"], [2, -2, 0])
            np.testing.assert_allclose(box["rotation"], np.eye(3), atol=1e-12)
            self.assertEqual(box["size"], [5, 2, 1])
            self.assertEqual(box["score"], .8)
            self.assertEqual(archive.frame_boxes(db, self.first, ego, 7, .9), [])
            self.assertEqual(archive.frame_boxes(db, self.second, ego, 8, .3), [])
            with self.assertRaisesRegex(ValueError, "缺少"):
                archive.frame_boxes(db, "wrong", ego, 7, .3)

        other_lidar = "4" * 32
        catalog = self.folder / "metadata.sqlite3"
        with closing(sqlite3.connect(catalog)) as db, db:
            db.execute("CREATE TABLE scans(token, sample, scene)")
            db.executemany("INSERT INTO scans VALUES (?,?,?)",
                           [(self.lidar, self.first, "s"), (other_lidar, self.second, "s")])
        for token in (self.lidar, other_lidar):
            (self.labels_dir / f"{token}_lidarseg.bin").write_bytes(bytes([1, 16]))
        frames = [SimpleNamespace(token=token) for token in (self.lidar, other_lidar)]
        scenes = {"s": frames, "training": [SimpleNamespace(token="training")]}
        self.assertEqual(archive.joint_scenes(self.folder, index, catalog, scenes, self.report),
                         {"s": frames})

    def test_segmentation_ids_and_frame_length_are_checked(self):
        label = self.labels_dir / f"{self.lidar}_lidarseg.bin"
        label.write_bytes(bytes([1, 16]))
        np.testing.assert_array_equal(archive.read_labels(self.folder, self.lidar, 2), [0, 15])
        with self.assertRaises(ValueError):
            archive.read_labels(self.folder, self.lidar, 3)
        label.write_bytes(bytes([0, 17]))
        with self.assertRaises(ValueError):
            archive.read_labels(self.folder, self.lidar, 2)

    def test_wrong_sample_or_incomplete_archive_is_not_published(self):
        with self.assertRaises(ValueError):
            archive.index_detection(self.folder, "missing", dict(self.report, samples=3), cache=self.folder)
        self.assertFalse((self.folder / "missing.sqlite3").exists())
        (self.folder / "results_nusc.json").write_text(json.dumps(
            {"results": {self.second: [self.box]}}
        ))
        with self.assertRaisesRegex(ValueError, "不一致"):
            archive.index_detection(self.folder, "mismatch", self.report, cache=self.folder)
        self.assertFalse((self.folder / "mismatch.sqlite3").exists())
