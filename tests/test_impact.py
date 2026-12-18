import unittest as u

from drive_agent_3d.seg_eval.temporal import segments

import asyncio
import io
import json
from unittest.mock import patch
from zipfile import ZipFile
from agents.tool_context import ToolContext
import test_seg_audit as fixtures
from drive_agent_3d.seg_eval.sources import TAXONOMY
from drive_agent_3d.seg_eval.audit import (
    agent,
    impact,
    impact_report as pub,
    report as rp,
)

from drive_agent_3d.seg_eval.audit.impact import (
    ACT,
    ENV,
    ROAD,
    SOLID,
    direction,
    exposed,
    family,
    longest,
    rank,
)


def item(t=0, **x):
    return dict(
        dict(
            time=t,
            n=round(t * 10),
            lost=6,
            points=10,
            cross=0,
            x=30,
            y=-2,
            ego="driving",
            closing=0.5,
            quality="median",
        ),
        **x,
    )


class Rules(u.TestCase):
    def test_taxonomy(self):
        for a in TAXONOMY.values():
            self.assertTrue(set(a) <= ACT | ENV | SOLID | ROAD)

    def test_asymmetry(self):
        self.assertEqual(direction("pedestrian", "building"), "background")
        self.assertEqual(direction("building", "pedestrian"), "ghost")
        self.assertEqual(direction("barrier", "driveable_surface"), "clear")
        self.assertEqual(direction("road", "building"), "block")

    def test_actor(self):
        self.assertEqual(family("motorcyclist"), family("bicyclist"))
        self.assertNotEqual(family("bicycle"), family("bicyclist"))

    def test_short(self):
        self.assertEqual(rank([item()])[0], 1)

    def test_p0(self):
        self.assertEqual(rank([item(), item(0.5)])[0], 0)

    def test_unknown(self):
        self.assertEqual(rank([item(), item(0.5, closing=None)])[0], 1)

    def test_weak(self):
        for x in [
            dict(x=0),
            dict(ego="turning"),
            dict(quality="jump"),
            dict(points=9),
            dict(y=2.01),
            dict(lost=5),
        ]:
            self.assertFalse(exposed(item(**x)))

    def test_lower(self):
        self.assertEqual(rank([item(lost=5)])[0], 2)
        self.assertEqual(rank([item(lost=0, cross=1)])[0], 2)
        self.assertEqual(rank([item(lost=0)])[0], 3)

    def test_gaps(self):
        self.assertEqual(len(list(segments([item(), item(0.2), item(0.3)], 0.18))), 2)
        self.assertEqual(len(list(segments([item(), item(0.3, n=1)], 0.18))), 2)
        self.assertEqual(longest([item(), item(0.3, lost=0), item(0.6)], exposed), 0)


DS = "semantickitti"
PAGE = {
    "页面": "分割评测",
    "视图": "impact",
    "数据源": "SemanticKITTI",
    "评测模型": "old",
}


class ImpactTests(u.TestCase):
    setUp = fixtures.AuditTests.setUp

    def test_scoped_gap(self):
        spec = rp.prepare(DS, "missing", clips=[["08", 2, 5]])
        d = impact.analyze(spec)
        self.assertEqual((d["ok"], d["frames"], d["points"]), (3, 4, 12))
        self.assertEqual(d["sustained"]["events"], 0)
        self.assertTrue(all(not (x["first"] <= 3 <= x["last"]) for x in d["events"]))
        self.assertIn("missing", pub.export(d, "html").decode())
        self.assertFalse(d["topics"])

    def test_models_and_downloads(self):
        old = agent.run(DS, "impact", model="old")
        s = agent.state(DS)
        d = s["impact_result"]
        self.assertEqual(old["errors"], 21)
        self.assertEqual(json.loads(pub.export(d, "json"))["model"], "old")
        self.assertIn(
            "events.csv", ZipFile(io.BytesIO(pub.export(d, "csv"))).namelist()
        )
        before = pub.findings(d)
        s["impact_file"] = object()
        after = agent.run(DS, "impact", model="new")
        self.assertEqual(after["errors"], 14)
        self.assertNotEqual(before, pub.findings(s["impact_result"]))
        self.assertNotIn("impact_file", s)
        self.assertNotEqual(old["receipt"], after["receipt"])

    def test_cached_access(self):
        impact.analyze(self.spec)
        with patch.object(impact, "require_access", side_effect=PermissionError):
            with self.assertRaises(PermissionError):
                impact.analyze(self.spec)

    def test_sdk_and_multilingual_commands(self):
        agent.run(DS, "impact", model="old")
        tool = agent.tools(PAGE)[0]
        payload = json.dumps({"action": "impact_slices", "category": "person"})
        result = asyncio.run(
            tool.on_invoke_tool(
                ToolContext(
                    context=None,
                    tool_name=tool.name,
                    tool_call_id="test",
                    tool_arguments=payload,
                ),
                payload,
            )
        )
        self.assertIsInstance(result, dict, result)
        self.assertTrue(result["slices"])
        self.assertIn("old", agent.local("分析错分影响", PAGE))
        self.assertIn("old", agent.local("Impact analysis", PAGE, True))
        self.assertIn("HTML", agent.local("导出错分影响报告 HTML", PAGE))
        self.assertIn("PDF", agent.local("Export impact report PDF", PAGE, True))
        self.assertEqual(agent.state(DS)["impact_pending"], "pdf")

    def test_unseen_perfect_archive(self):
        def exact(ds, f, *args):
            return fixtures.np.array([5, 5, 8, 8, 0], "i1")

        model = "new-backbone-v19"
        with (
            patch.object(fixtures.build, "prediction", exact),
            patch.object(fixtures.cat, "prediction", exact),
        ):
            fixtures.build.build(
                DS, models=[model], target=self.root / (DS + ".sqlite")
            )
            result = impact.analyze(rp.prepare(DS, model))
            self.assertEqual(result["errors"], 0)
            self.assertFalse(result["topics"] or result["pins"])
            html = pub.export(result, "html").decode()
            self.assertIn(model, html)
            self.assertNotIn("data:image/png", html)
            self.assertNotIn("重点复核速度档", html)
