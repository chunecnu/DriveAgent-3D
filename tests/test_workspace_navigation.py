import sqlite3
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from drive_agent_3d.workspace_navigation import apply_navigation, resolve_navigation


class NavigationTest(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        path = self.root / "meta.sqlite"
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("CREATE TABLE scans(scene, ts, token, sample)")
            db.executemany("INSERT INTO scans VALUES ('S', ?, ?, ?)",
                           [(n, str(n), f"sample{n}") for n in range(5)])
            db.execute("CREATE TABLE boxes(sample, instance_token, id)")
            db.execute("INSERT INTO boxes VALUES ('sample3','car123','annotation4')")
        mock = patch("drive_agent_3d.workspace_navigation.detection_index", return_value=path)
        mock.start()
        self.addCleanup(mock.stop)

    def route(self, workspace, frame=None, instance=None, worst=False, radius=None, remembered=None):
        return resolve_navigation(self.root, workspace, "S", frame, instance, worst,
                                  radius, True if workspace == "tracking" else False, remembered or {})

    def test_worst_and_neighbor_window_keep_identity(self):
        frames = [dict(timestamp=i*500000, boxes={"car123": {"center": [0,0,0]}}) for i in range(5)]
        predicted = [dict(center=[x,0,0]) for x in [100, 1, 2, 9, 3]]
        saved = dict(scene="S", instance="car123", frame=2)
        with patch("drive_agent_3d.trackany_data.load_scene", return_value=frames), \
             patch("drive_agent_3d.trackany_data.candidates", return_value=[{"instance": "car123"}]), \
             patch("drive_agent_3d.trackany_data.run_tracker", return_value=predicted) as run:
            result = self.route("tracking", worst=True, remembered=saved)
            self.assertEqual((result["frame"], result["center_error_3d_m"]), (4, 9.0))
            view = self.route("tracking", radius=2, remembered=result)
            self.assertEqual((view["instance"], view["first"], view["last"], view["frame"]), ("car123",2,5,4))
            self.assertEqual(run.call_count, 1)
            with self.assertRaises(ValueError):
                self.route("tracking", worst=True, remembered=dict(saved, scene="other"))
        state = {}
        apply_navigation(state, result)
        self.assertEqual(state["trackany_car_S"], "car123")
        self.assertEqual(state["trackany_layer"], "预测与标注")

    def test_target_is_resolved_in_requested_sample(self):
        route = self.route("detection", frame=4, instance="car1")
        self.assertEqual(route["annotation"], "annotation4")
        with self.assertRaises(ValueError):
            self.route("detection", frame=3, instance="car1")
        with self.assertRaises(ValueError):
            self.route("occupancy", frame=0)
