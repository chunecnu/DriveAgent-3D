"""Shortcuts must select the intended evidence without opening private data."""

import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from drive_agent_3d import quick_examples as quick


def as_row(ex):
    return {k: getattr(ex, k) for k in ("scene", "category", "uid", "focus")}


class QuickExamplesTest(unittest.TestCase):
    def test_exact_event_only_regardless_of_sort(self):
        ex = quick.EXAMPLES["rider"]
        valid = as_row(ex)
        wrong = [dict(valid, **{k: "different"}) for k in valid]
        self.assertEqual(quick.exact_rank(ex, [*wrong, valid]), len(wrong))
        self.assertEqual(quick.exact_rank(ex, [valid, *wrong]), 0)
        for rows in (wrong, [valid, valid], []):
            with self.assertRaises(ValueError):
                quick.exact_rank(ex, rows)

    def test_link_is_consumed_once_and_picker_takes_precedence(self):
        params = {"dataset": quick.SK, "example": "rider"}
        with patch.object(quick, "st", SimpleNamespace(query_params=params)), patch.object(quick, "_picker") as widget:
            widget.return_value.example = None
            self.assertEqual(quick.selection(), "rider")
            self.assertIsNone(quick.selection())
            params.update(example="impact")
            widget.return_value.example = "pedestrian"
            self.assertEqual(quick.selection(), "pedestrian")
            self.assertEqual(params, {"dataset": quick.SK})

    def test_unknown_example_is_not_executed(self):
        with patch.object(quick, "st") as streamlit, patch.object(quick, "_picker") as widget:
            streamlit.query_params = {}
            widget.return_value.example = "../../missing"
            self.assertIsNone(quick.selection())
            streamlit.warning.assert_called_once()

    def test_unpaired_waymo_rejected_before_archive_read(self):
        with (patch("drive_agent_3d.public_site.public_site", return_value=True),
              patch("drive_agent_3d.waymo_device.device_view", return_value=None),
              patch("drive_agent_3d.seg_eval.audit.report.prepare") as prepare,
              patch.object(quick.st, "context", SimpleNamespace(cookies={}))):
            menu = quick.menu(False)
            self.assertNotIn('data-drive-example="waymo-', menu)
            self.assertIn('data-drive-example="rider"', menu)
            for key in ("waymo-truck", "waymo-person"):
                with self.assertRaises(PermissionError):
                    quick.launch(key)
            prepare.assert_not_called()

    def test_case_questions_follow_evidence_not_just_tab(self):
        ex = quick.EXAMPLES["rider"]
        state = dict(quick_key="rider", quick_spec="one", spec="one", tab="motion",
                     motion_result={"events": [as_row(ex), dict(as_row(ex), uid="99")]}, motion_rank=0)
        self.assertEqual(quick.active_example(state), ex)
        for change in (dict(motion_rank=1), dict(motion_rank=9), dict(tab="summary"), dict(spec="two")):
            self.assertIsNone(quick.active_example({**state, **change}))
        state.update(quick_key="dedup", tab="events", quick_query={"classes": [4]}, event_query={"classes": [4]})
        self.assertEqual(quick.active_example(state), quick.EXAMPLES["dedup"])
        state.update(event_query={"classes": [1]})
        self.assertIsNone(quick.active_example(state))
        truck = quick.EXAMPLES["waymo-truck"]
        state.update(quick_key="waymo-truck", tab="impact", impact_panel="proof", impact_selection=as_row(truck))
        self.assertEqual(quick.active_example(state), truck)
        state.update(impact_panel="batch")
        self.assertIsNone(quick.active_example(state))

    def test_pages_catalog_uses_only_supported_links_and_public_previews(self):
        folder = Path(__file__).resolve().parents[1] / "docs/badcase/examples/quick"
        items = json.loads((folder / "catalog.json").read_text(encoding="utf-8"))
        self.assertEqual([r["key"] for r in items], list(quick.EXAMPLES))
        routes = {quick.SK: "audit", quick.NU: "nu", quick.WM: "waymoEval"}
        for row in items:
            ex = quick.EXAMPLES[row["key"]]
            self.assertEqual(row["route"], routes[ex.dataset])
            self.assertEqual(row["title"], ex.title[0])
            self.assertEqual(row["tab"], ex.tab)
            for en in (False, True):
                prompts = quick.suggested(ex, en)
                self.assertEqual(prompts[0], ex.question[en])
                self.assertEqual(len(set(prompts)), 3)
            if ex.dataset == quick.WM:
                self.assertEqual(set(row), {"key", "route", "dataset", "title", "tab"})
                self.assertFalse((folder / (row["key"] + ".webp")).exists())
            else:
                self.assertTrue(row["caption"])
                if ex.tab == "motion":
                    self.assertTrue((folder / (row["key"] + ".webp")).is_file())

    def test_export_prompt_survives_only_the_intended_drilldown(self):
        state = dict(quick_key="dedup", quick_spec="a", spec="a", tab="cases",
                     event_query={"classes": [5]}, quick_query={"classes": [5]},
                     selected={"event_id": "x"}, event_result={"events": [{"event_id":"x"}]})
        self.assertEqual(quick.active_example(state), quick.EXAMPLES["dedup"])
        state["selected"] = {"event_id":"other"}
        self.assertIsNone(quick.active_example(state))
        state.update(quick_key="impact", tab="impact", impact_panel="proof",
                     impact_result={"topics":[dict(sample_scene="s", sample_frame=29, sample_id="i", category="truck")]},
                     impact_selection=dict(scene="s", focus=29, uid="i", category="truck"))
        self.assertEqual(quick.active_example(state), quick.EXAMPLES["impact"])
        state["impact_selection"]["uid"] = "other"
        self.assertIsNone(quick.active_example(state))
