import unittest

import numpy as np

from drive_agent_3d.semantic_filter import SemanticFilter


class SemanticFilterTest(unittest.TestCase):
    def setUp(self):
        # Index 0 has ignored GT and still counts as a predicted car.
        xyz = np.array([[2, 0, 0], [-2, 0, 1], [3, 0, 1], [0, 4, 0]])
        truth = np.array([-1, 1, 3, 10])
        pred = np.array([3, 6, 6, 10])
        self.view = SemanticFilter({7: (xyz, truth, pred), 8: (xyz, truth, pred)})

    def test_car_then_multiple_classes_and_ego_refinement(self):
        run = self.view.apply
        car = run(["车"], "replace", "auto", None, None)
        self.assertEqual((car["source"], car["by_class"]), ("prediction", {"car": 2}))
        added = run(["行人", "自行车"], "add", "auto", None, None)
        self.assertEqual(added["by_class"], {"car": 2, "pedestrian": 4, "bicycle": 0})
        run([], "refine", "auto", "front", 3)
        run(["汽车"], "remove", "auto", None, None)
        self.assertEqual(self.view.indices(7).tolist(), [2])
        run([], "clear", "auto", None, None)
        self.assertIsNone(self.view.selection)

    def test_explicit_missing_source_and_zero_matches(self):
        xyz, truth, _ = self.view.frames[7]
        self.view.frames[8] = (xyz, truth, None)
        run = self.view.apply
        result = run(["自行车"], "replace", "auto", None, None)
        self.assertEqual((result["source"], result["points"]), ("truth", 2))
        previous = self.view.selection.copy()
        self.assertIn("error", run(["car"], "replace", "prediction", None, None))
        self.assertEqual(self.view.selection, previous)
        self.assertEqual(run(["bus"], "replace", "truth", None, None)["points"], 0)
        self.assertEqual(self.view.indices(8).size, 0)


    def test_background_only_edit_keeps_the_mask(self):
        run = self.view.apply
        base = run(["汽车"], "replace", "auto", None, None)
        self.assertEqual(base["background"], "gray")
        for style in ("hidden", "semantic", "gray"):
            result = run([], "refine", "auto", None, None, style)
            self.assertEqual((result["background"], result["by_class"]), (style, base["by_class"]))
            self.assertEqual(run(["行人"], "add", "auto", None, None)["background"], style)
            run(["行人"], "remove", "auto", None, None)

    def test_replay_sampling_keeps_context_and_small_targets(self):
        from drive_agent_3d.sequence_view import sample_selection
        for hits, style, expected in [([11], "gray", (7, 1)), ([], "gray", (8, 0)),
                                      ([0, 1], "hidden", (0, 2)), (list(range(12)), "gray", (0, 8))]:
            rest, selected = sample_selection(np.array(hits, dtype=int), 12, 8, style)
            self.assertEqual((len(rest), len(selected)), expected)
            self.assertTrue(set(hits).isdisjoint(rest))
            self.assertTrue(set(selected).issubset(hits))

    def test_tool_repeated_frames_accumulate_only_in_the_same_turn(self):
        import asyncio
        import json
        from agents.tool_context import ToolContext
        from drive_agent_3d.semantic_filter import filter_tool

        def call(tool, frame):
            args = json.dumps(dict(categories=["车"], action="replace", frame_number=frame))
            ctx = ToolContext(None, tool_name=tool.name, tool_call_id=str(frame), tool_arguments=args)
            return asyncio.run(tool.on_invoke_tool(ctx, args))

        tool = filter_tool(self.view, current_frame=7)
        call(tool, 8)
        call(tool, 7)
        self.assertTrue(all(self.view.applies_to(n) for n in [7,8]))
        call(filter_tool(self.view, current_frame=8), 8)
        self.assertEqual(self.view.selection["frame_number"], 8)
