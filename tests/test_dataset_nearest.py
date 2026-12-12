import tempfile
import unittest
from pathlib import Path

import numpy as np

from drive_agent_3d.nearest_window import collect_window, inspection, simple_window_category, window_receipt
from drive_agent_3d.nuscenes_classes import NAMES as NUSC_NAMES
from drive_agent_3d.nuscenes_nearest import box_nearest
from drive_agent_3d.waymo_data import nearest_window, read_frame, scans


class DatasetNearestTest(unittest.TestCase):
    def test_nuscenes_semantics_oriented_boxes_and_token(self):
        # Local x is the box's long axis, turned 90 degrees about vertical.
        rotation = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
        boxes = [dict(name="car", instance_token=i, size=[4, 1, 2], center=[x, 0, 0], rotation=rotation)
                 for i, x in (("first", 5), ("other", 8))]
        pts = np.asarray([[5, -1.5, 0], [5, .5, 0], [5, -.1, 0], [4, 0, 0], [8, 0, 0]])
        labels = np.full(5, NUSC_NAMES.index("car"))
        labels[2] = NUSC_NAMES.index("driveable_surface")
        hit = box_nearest(pts, labels, boxes, "car")
        np.testing.assert_array_equal(hit["indices"], [0, 1])
        self.assertEqual(hit["instance_id"], "first")
        self.assertAlmostEqual(hit["distance"], np.hypot(5, .5))
        self.assertIsNone(box_nearest(pts, labels, boxes, "person")["instance_id"])
        plan = collect_window("scene", "car", [(3, hit)], dataset="nuScenes", evidence="boxes")
        self.assertEqual((window_receipt(plan)["first"], inspection(plan, 3)["estimated"]), (3, False))

    def test_waymo_world_association_and_test_split(self):
        with tempfile.TemporaryDirectory() as tmp:
            seg = Path(tmp) / "segment-test"
            relative = np.array([[0, 0, 0], [.10, .15, 0], [.1, 0, .2], [.15, .1, 0]])
            world = np.concatenate((relative + [5, 0, 0], relative + [10, 0, 0], relative + [0, 6, 0]))
            for i, x in enumerate([0, 1, 9]):
                frame = seg / str(1000000+i*500000)
                frame.mkdir(parents=True)
                pose = np.eye(4)
                pose[0, 3] = x
                np.save(frame/"pose.npy", pose)
                np.save(frame/"coord.npy", world - [x, 0, 0])
                np.save(frame/"segment.npy", [0]*8 + [6]*4)
            paths = scans(seg)
            cmd = "高亮一直离我最近的那个车，中间如果有切换给我切换颜色展示"
            plan = nearest_window(seg, paths, [7, 8, 9], simple_window_category(cmd))
            rows = plan["rows"]
            self.assertEqual(rows[7]["instance_id"], rows[8]["instance_id"])
            self.assertNotEqual(rows[8]["instance_id"], rows[9]["instance_id"])
            self.assertEqual(plan["switches"], [9])
            self.assertTrue(inspection(plan, 7)["estimated"])
            np.testing.assert_array_equal(rows[9]["indices"], np.arange(4, 8))
            (paths[1]/"segment.npy").unlink()
            self.assertIsNone(read_frame(paths[1])[1])
            with self.assertRaisesRegex(ValueError, "缺少语义标注"):
                nearest_window(seg, paths, [7, 8, 9], "车")
