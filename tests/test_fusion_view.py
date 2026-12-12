import asyncio
import json
import unittest
from unittest.mock import patch

import numpy as np
from agents.tool_context import ToolContext

from drive_agent_3d.fusion_cameras import projection_matrix
from drive_agent_3d.fusion_view import (
    ARCHIVE,
    FusionQuery,
    build_fusion_agent,
    semantic_cloud,
)
from drive_agent_3d.semantic_filter import SemanticFilter


class FusionWorkspaceTest(unittest.TestCase):
    def test_camera_projects_with_its_own_capture_pose(self):
        world_from_reference = np.eye(4)
        world_from_reference[:3, 3] = [20, -10, 1]
        world_from_camera_ego = world_from_reference.copy()
        world_from_camera_ego[1, 3] += 1
        ego_from_camera = np.array(
            [[0, 0, 1, 2], [-1, 0, 0, 0], [0, -1, 0, 1.5], [0, 0, 0, 1]]
        )
        intrinsic = np.array([[800, 0, 800], [0, 800, 450], [0, 0, 1]])
        projection = projection_matrix(
            world_from_reference, world_from_camera_ego, ego_from_camera, intrinsic
        )
        projected = projection @ [12, 1, 1.5, 1]
        np.testing.assert_allclose(projected / projected[2], [800, 450, 1])
        self.assertEqual(projected[2], 10)
        self.assertLess((projection @ [-10, 1, 1.5, 1])[2], 0)

    def test_agent_uses_visible_scan_and_rendered_sources(self):
        points = np.array([[5, 0, 0], [-8, 0, 0], [11, 2, 0]], dtype=float)
        truth = np.array([3, 3, 6], dtype=np.int8)
        prediction = np.array([3, 3, 3], dtype=np.int8)
        view = SemanticFilter(
            {2: (points, truth, prediction), 3: (points, truth, prediction)}
        )
        context = {
            "scene": "test",
            "frame": 3,
            "segmentation_source": ARCHIVE,
            "prediction_ready": True,
        }
        car = dict(name="car", center=[7.0, 1.0, 0.0], id="T002", score=0.8)
        layers = {"prediction": [car, dict(car, center=[-2.0, 0.0, 0.0], id="T001")]}
        query = FusionQuery(context, layers, semantic=view)
        tools = {t.name: t for t in build_fusion_agent(query, "test").tools}

        def call(name, **kwargs):
            arguments = json.dumps(kwargs)
            ctx = ToolContext(
                None, tool_name=name, tool_call_id="test", tool_arguments=arguments
            )
            return asyncio.run(tools[name].on_invoke_tool(ctx, arguments))

        hit = call(
            "query_boxes",
            layer="prediction",
            category="car",
            direction="front",
            highlight_nearest=True,
        )
        self.assertEqual(hit["highlight"]["id"], "T002")
        self.assertEqual(query.focus, "T002")
        call(
            "isolate_semantic_points",
            categories=["行人"],
            source="truth",
            scope="current",
        )
        np.testing.assert_equal(view.indices(3), [2])
        self.assertFalse(view.applies_to(2))
        packets = semantic_cloud(
            points, truth, prediction, np.eye(4), np.zeros(3), view, 3, True, ARCHIVE, 3
        )
        self.assertEqual(len(packets[1]["rgb"]) // 4, 1)
        self.assertEqual(
            call("inspect_segmentation", whole_window=True)["valid_points"], 6
        )
        with patch("drive_agent_3d.fusion_view.st.session_state", {}) as state:
            call("set_fusion_layers", annotations=True)
            self.assertEqual(state["fusion_pending_layers"], {"annotations": True})
