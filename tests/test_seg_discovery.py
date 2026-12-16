import unittest
import numpy as np
from drive_agent_3d.seg_eval.audit import discovery, regression


class DiscoveryTests(unittest.TestCase):
    def test_density_outlier_stability_and_degenerate(self):
        x = np.array([[0.0, 0.0]] * 10 + [[1.0, 1.0]] * 10 + [[9.0, 9.0]])
        groups, _, _, repeat, _ = discovery.partition(x, 4)
        self.assertEqual(len(set(groups)), 3)
        self.assertEqual(groups[-1], -1)
        self.assertEqual(repeat[1], 1.0)
        self.assertTrue(np.array_equal(groups, discovery.partition(x, 4)[0]))
        self.assertEqual(list(discovery.partition(x[:1], 4)[0]), [0])
        with self.assertRaises(ValueError):
            discovery.partition(x, 0)

    def test_components(self):
        track = ("scene", 2, "same")
        for a, b, status in [
            ("111", "101", ["split"]),
            ("101", "111", ["merged"]),
            ("1011", "1110", ["merged"]),
            ("100", "011", ["resolved", "new"]),
            ("10111", "11101", ["restructured"]),
            ("000", "000", []),
        ]:
            rows = [(i, 1, 1 - int(v), 1 - int(w)) for i, (v, w) in enumerate(zip(a, b))]
            self.assertEqual([s["status"] for s in regression._components(track, rows, 50)], status)

    def test_paired_interval_and_wrong_label_changes(self):
        x = np.array([[[2, 5], [5, 5]], [[1, 5], [5, 5]]])
        self.assertTrue(np.allclose(regression._bootstrap(dict.fromkeys(range(8), x)), [-10, -10]))
        cube = np.zeros((3, 3, 3), int)
        cube[0, 1, 2] = 5
        cube[1, 0, 0] = 3
        cube[0, 0, 0] = 10
        self.assertEqual(regression._counts(cube)["changed_wrong"], 5)

    def test_general_agent_intent(self):
        from drive_agent_3d.platform_agent import platform_agent

        for ds in ("nuScenes", "Waymo", "SemanticKITTI"):
            for question in (
                "使用当前预测做无监督聚类",
                "做成功样本对照和自动归因",
                "做跨版本回归",
            ):
                a = platform_agent("test", {"数据源": ds, "页面": "语义分割"}, prompt=question)
                self.assertIn("segmentation_audit", [t.name for t in a.tools])

    def test_unknown_scope_and_restricted_access(self):
        from unittest.mock import patch
        from drive_agent_3d.seg_eval.audit import diagnostics, catalog

        with self.assertRaises(ValueError):
            diagnostics.open_result({}, "attribute", 1)
        with patch.object(catalog, "require_access", side_effect=PermissionError):
            for action in diagnostics.ACTIONS:
                with self.assertRaises(PermissionError):
                    diagnostics.compute({"dataset": "waymo"}, action)
            with self.assertRaises(PermissionError):
                diagnostics.open_result(
                    {"spec": {"dataset": "waymo"}, "regression": {"frames": []}},
                    "regression_frame",
                    1,
                )

    def test_bounded_assignment(self):
        from unittest.mock import patch

        x = np.vstack([np.zeros((50, 2)), np.ones((50, 2))])
        with patch.object(discovery, "FIT_LIMIT", 30):
            ids, _, _, _, details = discovery.partition(x, 3)
        self.assertEqual(details["fit"], 30)
        self.assertEqual(len(ids), 100)
        self.assertEqual(len(set(ids)), 2)
        self.assertNotIn(-1, ids)
