import unittest
from contextlib import ExitStack
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from streamlit.testing.v1 import AppTest

from drive_agent_3d.sequence_view import HISTORY_PREVIEW_POINTS


class SceneReplayDensityTest(unittest.TestCase):
    def test_active_frame_does_not_share_its_budget_with_history(self):
        size = 5200
        points = np.zeros((size, 5), dtype=np.float32)
        points[:, 0] = np.arange(size) / 500
        labels = np.full(size, 24)  # driveable surface
        series = [SimpleNamespace(token=str(i), timestamp=i*500000, calibration_token="lidar") for i in range(40)]
        app = AppTest.from_string("""
import streamlit as st
from pathlib import Path
from drive_agent_3d.sequence_view import render_sequence
from drive_agent_3d.scene_playlist import Clip
frames = st.session_state.test_frames
render_sequence(Path("scene"), {"scene":frames}, {}, "scene", 1, None, None, False, None,
                clips=[Clip("scene",1,40)])
""")
        app.session_state["test_frames"] = series
        with ExitStack() as stack:
            def mock(name, **kw):
                return stack.enter_context(patch("drive_agent_3d.sequence_view." + name, **kw))
            mock("read_frame", return_value=(points, labels))
            mock("scene_logs", return_value={"scene":"log"})
            mock("global_transforms", return_value={f.token:np.eye(4) for f in series})
            mock("load_calibrations", return_value={"lidar":np.eye(4)})
            mock("segmentation_track_overlay", return_value=None)
            mock("attach_returns")
            mock("render_sequence_chat")
            mock("class_distribution")
            mock("selection_controls")
            render = mock("render_replay")
            def stream(xyz, color, groups, original, key):
                self.assertEqual(len(xyz), len(color))
                return dict(count=len(xyz), rawCount=original, groups=groups)
            stack.enter_context(patch("drive_agent_3d.replay_view.streamed_scan", side_effect=stream))
            app.run(timeout=20)
        self.assertFalse(list(app.exception))
        frames = render.call_args.args[0]
        self.assertEqual(len(frames), 40)
        self.assertEqual([f["semanticScan"]["count"] for f in frames], [size]*40)
        self.assertTrue(all(f["accumulateHistory"] for f in frames))
        historical = sum(len(p["rgb"])//4 for f in frames for p in f["clouds"])
        self.assertEqual(historical, HISTORY_PREVIEW_POINTS)
