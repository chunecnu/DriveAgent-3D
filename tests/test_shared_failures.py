"""Exercise common pedestrian failures without loading any real scans."""
import unittest
from tools.check_shared_failures import summarize


def archives(points):
    def data():
        return {
            ("s", "p", n): dict(n=n, time=n / 2, distance=15.0, points=q, hits=0, environment=q)
            for n, q in enumerate(points)
        }
    return {"a": data(), "b": data()}


class SharedFailures(unittest.TestCase):
    def test_initial_scope_and_split_at_sparse_frame(self):
        data = archives([10, 10, 10, 1, 10, 10, 10])
        self.assertEqual(summarize(data, 30, 3)["shared_episodes"], 1)
        out = summarize(data, 30, 3, min_points=10)
        self.assertEqual(out["shared_episodes"], 2)
        self.assertEqual(out["affected_instances"], 1)
        self.assertEqual(out["episode_gt_points"], 60)
        self.assertEqual(summarize(data, 30, 5, min_points=10)["shared_episodes"], 0)

    def test_excluded_targets_and_strict_range(self):
        data = archives([1, 1, 1])
        for rows in data.values():
            rows["s", "p", 1]["distance"] = 30
        self.assertEqual(summarize(data, 30, 3)["shared_episodes"], 0)
        self.assertEqual(summarize(data, 30, 3, min_points=2)["eligible_instances"], 0)

    def test_one_model_can_break_the_run(self):
        for fields in (dict(hits=1, environment=9), dict(hits=0, environment=9)):
            data = archives([10, 10, 10])
            data["a"]["s", "p", 1].update(fields)
            self.assertEqual(summarize(data, 30, 3)["shared_episodes"], 0)

    def test_exclude_missing_key_and_break_time_gaps(self):
        data = archives([10, 10, 10])
        for rows in data.values():
            rows["s", "p", 2]["time"] = 2
        self.assertEqual(summarize(data, 30, 3)["shared_episodes"], 0)
        del data["b"]["s", "p", 2]
        self.assertEqual(summarize(data, 30, 3)["common_observations"], 2)

    def test_no_invalid_floor_or_silent_mismatch(self):
        data = archives([3, 3, 3])
        for bad in (0, -1, True, 1.2):
            with self.assertRaises(ValueError):
                summarize(data, 30, 3, min_points=bad)
        data["b"]["s", "p", 1]["points"] = 2
        with self.assertRaisesRegex(ValueError, "Observation mismatch"):
            summarize(data, 30, 3, min_points=10)
