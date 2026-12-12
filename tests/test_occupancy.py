from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from drive_agent_3d.occupancy_metrics import summarize, voxel_confusion
from drive_agent_3d.occupancy_view import SHAPE, coarsen, exposed_faces, occupied_cells


class OccupancyTest(unittest.TestCase):
    def test_annotation_axes_and_model_class_ids_match(self):
        with TemporaryDirectory() as tmp:
            target = Path(tmp)
            np.save(target / "annotation.npy", np.array([[3, 8, 21, 13], [1, 2, 3, 0]]))
            grid = np.zeros(SHAPE, np.uint8)
            grid[21, 8, 3] = 13
            np.savez_compressed(target / "prediction.npz", grid=grid)
            for path, gt in [("annotation.npy", True), ("prediction.npz", False)]:
                xyz, labels = occupied_cells(target / path, gt)
                np.testing.assert_array_equal(xyz, [[21, 8, 3]])
                np.testing.assert_array_equal(labels, [13])

    def test_native_confusion_uses_positions_free_space_and_noise_votes(self):
        grid = np.array([2, 1, 1, 2, 1], dtype=np.uint8).reshape(5, 1, 1)
        xyz = np.array([[x, 0, 0] for x in (0, 1, 2, 2, 3)])
        # Indices 0 and 1 swap classes; at 2 a semantic vote ties a noise vote.
        hist = voxel_confusion(xyz, np.array([1, 2, 0, 1, 0], np.int8), grid)
        expected = np.zeros((17, 17), np.int64)
        expected[1, 2] = expected[2, 1] = expected[1, 1] = expected[0, 1] = 1
        np.testing.assert_array_equal(hist, expected)
        result = summarize(hist)
        self.assertIsNone(result["official_16_class_miou_percent"])
        self.assertEqual(result["classes_with_union"], 2)
        self.assertEqual(result["nonempty_union_miou_percent"], 12.5)

    def test_scene_scope_in_single_frame_view(self):
        import asyncio
        import json
        from unittest.mock import patch
        from agents.tool_context import ToolContext
        from drive_agent_3d.platform_agent import platform_agent

        page = {"scene": "scene-0001", "frame": 1}
        for prompt, start, end in [("idarbaseline的mious是多少对应这个场景来说", None, None),
                                   ("这个场景第 1 帧的 mIoU", 1, 1),
                                   ("这个场景前 5 帧整体的 mIoU", 1, 5)]:
            agent = platform_agent("test", page, prompt=prompt)
            tool = next(t for t in agent.tools if t.name == "query_occupancy_iou")
            args = json.dumps(dict(scene=page["scene"], model="LiDAR baseline", first_frame=1, last_frame=end or 1))
            ctx = ToolContext(None, tool_name=tool.name, tool_call_id="scope", tool_arguments=args)
            with patch("drive_agent_3d.occupancy_metrics.occupancy_iou", return_value={}) as evaluate:
                asyncio.run(tool.on_invoke_tool(ctx, args))
                self.assertEqual(evaluate.call_args.args[3:], (start, end))

    def test_exterior_faces_at_grid_boundary(self):
        faces = exposed_faces(np.array([[0, 0, 0], [1, 0, 0]]), 2)
        np.testing.assert_array_equal(faces, [62, 61])

    def test_preview_majority_and_tie(self):
        cells = np.array([[0, 0, 0], [1, 0, 0], [1, 1, 0], [2, 0, 0], [3, 1, 0]])
        xyz, labels = coarsen(cells, np.array([9, 13, 13, 9, 1], np.uint8), 2)
        np.testing.assert_array_equal(xyz, [[0, 0, 0], [1, 0, 0]])
        np.testing.assert_array_equal(labels, [13, 1])
