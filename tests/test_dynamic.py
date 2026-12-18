import unittest
import numpy as np
from types import SimpleNamespace
from drive_agent_3d.seg_eval.audit import motion as mo


def fake(x, y=0, score=100, n=0, points=100):
    return dict(
        scene="08",
        uid="a",
        cls=5,
        n=n,
        x=x,
        y=y,
        z=0.0,
        time=n * 0.5,
        distance=float(np.hypot(x, y)),
        points=points,
        hits=round(points * score / 100),
        recall=score,
        major=5 if score >= 50 else 0,
    )


def context(run, ego_speed=0):
    frames = {}
    for v in run:
        m = np.eye(4)
        m[0, 3] = ego_speed * v["time"]
        frames[v["scene"], v["n"]] = dict(
            pose=m, tags={"driving" if ego_speed else "stopped"}, vehicles=[]
        )
    return SimpleNamespace(ds="semantickitti", frames=frames)


class MotionTests(unittest.TestCase):
    def test_compensation(self):
        rows = [fake(10 - i, n=i) for i in range(5)]
        mo.motion(rows, context(rows, 2), "person", mo.edges("person"))
        self.assertEqual(rows[0]["state"], "unknown")
        self.assertEqual(rows[1]["state"], "still")
        self.assertEqual(rows[1]["closing"], 2.0)
        self.assertEqual(rows[1]["speed"], 0)
        self.assertEqual(
            [mo.band(x, mo.edges("person")) for x in [0, 0.3, 1, 1.5, 2, 4, None]],
            ["still", "slow", "normal", "normal", "fast", "rapid", "unknown"],
        )

    def test_censor_and_recovery(self):
        rows = [
            fake(10, score=v, n=i)
            for i, v in enumerate([0, 0, 50, 90, 100, 10, 50, 50])
        ]
        r = mo.lifecycle(rows)
        self.assertEqual(r["full_miss"]["seconds"], 0.5)
        self.assertEqual(r["first_hit_delay_s"], 1)
        self.assertEqual(r["stable_delay_s"], 1)
        self.assertEqual(r["recovery_s"], [1.0])
        self.assertTrue(r["unresolved"])
        self.assertIsNone(mo.lifecycle(rows[:2])["stable_delay_s"])
        self.assertIsNone(mo.lifecycle(rows[:1])["flips_per_s"])
        self.assertEqual(r["flips"], 3)

    def test_invalids(self):
        rows = [fake(x, n=i) for i, x in enumerate([1, 100, 101, 102])]
        ctx = context(rows)
        ctx.frames["08", 2]["pose"] = None
        mo.motion(rows, ctx, "person", mo.edges("person"))
        self.assertEqual(
            [v["quality"] for v in rows], ["short", "jump", "invalid", "short"]
        )

    def test_pose_turn_and_current_frame_alignment(self):
        from drive_agent_3d.seg_eval.audit.motion_evidence import project

        rows = [fake(10, n=0), fake(0, -9, n=1)]
        ctx = context(rows)
        pose = ctx.frames["08", 1]["pose"]
        pose[:2, :2] = [[0, -1], [1, 0]]
        pose[0, 3] = 1
        mo.motion(rows, ctx, "person", mo.edges("person"))
        self.assertAlmostEqual(rows[1]["speed"], 0)
        self.assertEqual(project(rows, pose), [[0, -9], [0, -9]])
        self.assertEqual(project(rows, None), [None, None])

    def test_cross_and_turn(self):
        rows = [fake(10, y, n=i) for i, y in enumerate([3, 1, -1, -3])]
        ctx = context(rows)
        mo.behaviors(mo.motion(rows, ctx, "person", mo.edges("person")), ctx, "person")
        for i, tag in enumerate(["enter", "cross", "exit"], 1):
            self.assertIn(tag, rows[i]["tags"])
        ctx.frames["08", 2]["tags"] = {"turning"}
        mo.behaviors(mo.motion(rows, ctx, "person", mo.edges("person")), ctx, "person")
        self.assertNotIn("cross", rows[2]["tags"])

    def test_occlusion_and_reappearance(self):
        from drive_agent_3d.seg_eval.audit.motion_evidence import recovery

        rows = [
            fake(10, n=i, points=k, score=score)
            for i, (k, score) in enumerate(
                [(100, 100), (45, 0), (85, 20), (90, 70), (100, 80)]
            )
        ]
        ctx = context(rows)
        mo.behaviors(mo.motion(rows, ctx, "person", mo.edges("person")), ctx, "person")
        self.assertNotIn("occlusion", rows[1]["tags"])
        ctx.frames["08", 1]["vehicles"] = [(6, 0.5, 0, "b")]
        mo.behaviors(mo.motion(rows, ctx, "person", mo.edges("person")), ctx, "person")
        self.assertEqual(
            recovery(rows, 50, 2),
            [
                dict(
                    drop=1,
                    before=100,
                    after=45,
                    restored=2,
                    stable=3,
                    delay_after_restore_s=0.5,
                )
            ],
        )
        self.assertIsNone(recovery(rows, 50, 3)[0]["stable"])

    def test_masks_and_undefined(self):
        from drive_agent_3d.seg_eval.audit.motion_evidence import spatial

        points = np.array([[1.0, 1, 0], [2, 0, 1], [3, -1, 2]])
        for ok in [np.array([1, 0, 0], bool), np.zeros(3, bool)]:
            result = spatial(points, ok)
            for keys in [
                ("top", "middle", "bottom"),
                ("left", "right"),
                ("near", "far"),
            ]:
                self.assertEqual(sum(result["parts"][k]["gt"] for k in keys), 3)
                self.assertEqual(
                    sum(result["parts"][k]["hits"] for k in keys), ok.sum()
                )
        self.assertIsNone(result["centroid_shift_m"])
        self.assertIsNone(spatial(points[:1], ok[:1])["parts"]["top"]["recall"])

    def test_sensor_taxonomy_and_edges(self):
        with self.assertRaises(ValueError):
            mo.Query("bicyclist").validate("nuscenes")
        for ds in ("semantickitti", "nuscenes", "waymo"):
            mo.Query("car").validate(ds)
            with self.assertRaises(ValueError):
                mo.Query("car", bounds=(1, 3, 2, 4)).validate(ds)
            with self.assertRaises(ValueError):
                mo.Query("car", stable=0).validate(ds)
        row = dict(fake(10, points=6), state="unknown", tags=set())
        self.assertEqual(mo.bins(row), (1, "unknown", 1))
        self.assertFalse(mo.eligible(row, mo.Query("person", "moving"), mo.Rules()))
        self.assertFalse(mo.eligible(row, mo.Query("person", "still"), mo.Rules()))
        self.assertTrue(mo.eligible(row, mo.Query("person", "unknown"), mo.Rules()))
