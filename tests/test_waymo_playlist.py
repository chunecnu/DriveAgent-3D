import tempfile
import unittest
from pathlib import Path

import numpy as np
from streamlit.testing.v1 import AppTest

from drive_agent_3d.chat_layout import dataset_messages
from drive_agent_3d.nearest_window import receipt_text, window_receipt
from drive_agent_3d.scene_playlist import Clip, playback_times
from drive_agent_3d.waymo_data import nearest_window
from drive_agent_3d.waymo_playlist import Window


class WaymoPlaylistTest(unittest.TestCase):
    def test_change_order_and_crop_each_scene_from_controls(self):
        with tempfile.TemporaryDirectory() as tmp:
            for name in ("A", "B", "C", "D"):
                for timestamp in range(4):
                    (Path(tmp) / ("segment-" + name) / str(timestamp)).mkdir(parents=True)
            app = AppTest.from_string("""
from pathlib import Path
import streamlit as st
from drive_agent_3d.waymo_playlist import choose_window
p = Path(st.session_state.root)
names = sorted(s.name for s in p.iterdir())
w = choose_window(p, names, names[0], "多场景连播", st.container(), False)
st.text(",".join(f"{f.scene[-1]}{f.local}" for f in w.frames))
""")
            app.session_state["root"] = tmp
            app.run()
            app.multiselect[0].set_value(["segment-D", "segment-B"]).run()
            app.slider[0].set_range(2, 3)
            app.slider[1].set_range(1, 1)
            app.slider[2].set_range(0, 1).run()
            self.assertEqual(app.text[0].value, "A2,A3,D1,B0,B1")
            app.multiselect[0].set_value(["segment-B", "segment-D"]).run()
            self.assertEqual(app.text[0].value, "A2,A3,B0,B1,D1")
            self.assertFalse(app.exception)

    def test_shared_history_keeps_answers_with_their_original_dataset(self):
        history = [{"role": "user", "page": {"数据源": source}} if source else {"role": "assistant"}
                   for source in ("SemanticKITTI", None, "Waymo", None, "nuScenes", None)]
        self.assertEqual(dataset_messages(history, "Waymo"), history[2:4])
        self.assertEqual(len(history), 6)

    def test_order_caps_and_unambiguous_scan_lookup(self):
        clips = [Clip("segment-C", 8, 9), Clip("segment-A", 0, 1100)]
        files = {c.name: [Path(c.name) / str(i) for i in range(c.last + 1)] for c in clips}
        w = Window(clips, files, 4, True)
        self.assertEqual([(f.scene, f.local) for f in w.frames], [
            ("segment-C", 8), ("segment-C", 9), ("segment-A", 0), ("segment-A", 1)])
        self.assertEqual(w.select(0, "2"), [3])
        self.assertEqual(w.select(1, "segment-A"), [4])
        self.assertEqual(w.select(1), [1])
        self.assertEqual(w.select(scene="A"), [3, 4])
        self.assertEqual(w.snapshot(3), {"提问时场景": "segment-A", "场景内帧号": 0})
        self.assertEqual(w.ranges(w.numbers)[1], dict(scene="segment-A", scan_first=0, scan_last=1,
                                                      playback_first=3, playback_last=4))
        with self.assertRaises(ValueError):
            w.select(2, "segment-A")
        self.assertEqual(Window(clips[:1], files, 100, False).numbers, [8, 9])
        self.assertEqual(len(Window(clips, files, 2000, True).numbers), 1000)

    def test_independent_recordings_reset_association_and_native_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            scenes = [Path(tmp) / f"segment-{name}" for name in ("B", "A")]
            files = {}
            for scene in scenes:
                files[scene.name] = []
                for stamp in (1000000, 1450000):
                    p = scene / str(stamp)
                    p.mkdir(parents=True)
                    np.save(p / "coord.npy", [[5., 1, 0], [5.1, 1, 0], [5.2, 1, 0]])
                    np.save(p / "segment.npy", np.zeros(3, dtype=int))
                    np.save(p / "pose.npy", np.eye(4))
                    files[scene.name].append(p)
            w = Window([Clip(s.name, 0, 1) for s in scenes], files, 4, True)
            times = playback_times([int(f.path.name) for f in w.frames], [f.scene for f in w.frames])
            np.testing.assert_allclose(times, [0, .45, .95, 1.4])
            plan = nearest_window(scenes[0], [f.path for f in w.frames], w.numbers, "car",
                                  local_numbers=[f.local for f in w.frames])
            rows = plan["rows"]
            self.assertEqual(rows[1]["instance_id"], rows[2]["instance_id"])
            self.assertNotEqual(rows[2]["instance_id"], rows[3]["instance_id"])
            self.assertEqual(rows[3]["instance_id"], rows[4]["instance_id"])
            self.assertEqual(plan["switches"], [])
            self.assertEqual([(s["scene"], s["local_first"], s["local_last"]) for s in plan["segments"]],
                             [(s.name, 0, 1) for s in scenes])
            self.assertIn("2 个场景", receipt_text(window_receipt(plan), "zh"))

    def test_frame_count_applies_value_and_tracks_selected_range(self):
        app = AppTest.from_string("""
import streamlit as st
from drive_agent_3d.waymo_playlist import _frame_count
remaining = st.selectbox("remaining", [30, 2, 80])
n = _frame_count(st.container(), remaining, False, False)
st.text(str(n))
""").run()
        self.assertEqual(app.number_input[0].value, 5)
        app.number_input[0].set_value(50).run()
        self.assertEqual(app.number_input[0].value, 30)
        self.assertEqual(app.text[0].value, "30")
        self.assertIn("实际播放 30 帧", app.caption[0].value)
        app.selectbox[0].select(2).run()
        self.assertEqual(app.number_input[0].value, 2)
        app.selectbox[0].select(80).run()
        self.assertEqual(app.number_input[0].value, 50)
        self.assertFalse(app.exception)
