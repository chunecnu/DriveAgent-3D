import asyncio
import json
import unittest
from unittest.mock import patch

import numpy as np
from agents.tool_context import ToolContext

from drive_agent_3d.semantickitti import metrics
from drive_agent_3d.semantickitti_errors import error_report, pair_filter, point_mask
from drive_agent_3d.semantickitti_view import kitti_agent


class SemanticKITTIErrorTest(unittest.TestCase):
    def setUp(self):
        self.truth = np.array([1, 1, 0, 1, -1, 2], dtype=np.int8)
        self.pred = np.array([0, 2, 1, 1, 1, 2], dtype=np.uint8)
        self.rows = {i: (None, metrics(self.truth, self.pred), 6) for i in range(100)}

    def test_union_and_directions_agree_with_drawn_points(self):
        for mode, names, dest, expected in [
            ("related", [], None, [0, 1, 2]),
            ("related", ["car", "自行车"], None, [0, 1, 2]),
            ("missed", ["自行车"], None, [0, 1]),
            ("spurious", ["自行车"], None, [2]),
            ("pair", ["自行车"], "汽车", [0]),
        ]:
            pairs = pair_filter(mode, names, dest)
            hits = point_mask(self.truth, self.pred, pairs)
            np.testing.assert_equal(np.flatnonzero(hits), expected)
            result = error_report(self.rows, pairs)
            self.assertEqual(result["matched_points"], len(expected) * 100)
            self.assertEqual(
                sum(r["points"] for r in result["pairs"]), result["matched_points"]
            )
            self.assertEqual(
                error_report(self.rows, pairs, 99)["matched_points"], len(expected)
            )

    def test_agent_sets_frame_and_filter_through_sdk(self):
        tool = next(
            t
            for t in kitti_agent(self.rows, "test").tools
            if t.name == "diagnose_semantickitti_errors"
        )
        args = dict(
            mode="missed",
            categories=["自行车"],
            predicted=None,
            frame=99,
            highlight=True,
        )
        with patch("drive_agent_3d.semantickitti_view.st.session_state", {}) as state:
            result = asyncio.run(
                tool.on_invoke_tool(
                    ToolContext(
                        None,
                        tool_name=tool.name,
                        tool_call_id="test",
                        tool_arguments=json.dumps(args),
                    ),
                    json.dumps(args),
                )
            )
            self.assertEqual(result["matched_points"], 2)
            self.assertEqual(state["sk_pending_errors"]["categories"], ["bicycle"])
            self.assertEqual(state["sk_pending_errors"]["frame"], 99)

    def test_missing_truth_does_not_enable_diagnosis(self):
        with self.assertRaises(ValueError):
            error_report({0: (None, None, 4)}, pair_filter("related"))
