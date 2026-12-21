import asyncio
import json
import os
import unittest
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from datetime import datetime, timezone
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest.mock import AsyncMock, patch

from streamlit.testing.v1 import AppTest

from drive_agent_3d.public_site import require_gpu_run
from drive_agent_3d import public_gpt
from drive_agent_3d.scene_agent import run_turn


class PublicSiteTest(unittest.TestCase):
    def test_anonymous_waymo_route_reads_only_published_metrics(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
        app.query_params["dataset"] = "waymo"
        import numpy as np
        from deploy.export_waymo_evaluation import NAMES, summarize

        identity = np.eye(len(NAMES), dtype=np.int64)
        shifted = np.roll(identity, 1, axis=1)
        snapshots = {
            "all": summarize({"Baseline": identity, "RangeProto": shifted}, "全部", "All"),
            "2": summarize({"Baseline": identity + shifted, "RangeProto": 3 * identity + shifted},
                           "场景 2", "Scene 2"),
        }
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        snapshot = Path(tmp.name) / "published.json"
        snapshot.write_text(json.dumps(snapshots), encoding="utf-8")
        with patch("drive_agent_3d.public_site.WAYMO_EVALUATION", snapshot), \
                patch.dict(os.environ, DRIVEAGENT_PUBLIC="1", OPENAI_API_KEY="test-only"), \
                patch("dotenv.load_dotenv", side_effect=AssertionError("private configuration")), \
                patch("drive_agent_3d.waymo_data.read_frame", side_effect=AssertionError("original scan")):
            app.run(timeout=25)
            self.assertFalse(app.exception)
            self.assertNotIn("OPENAI_API_KEY", os.environ)
            self.assertEqual(app.selectbox(key="waymo_workspace").value, "replay")
            self.assertEqual(app.button(key="waymo_pair_main").label, "连接此浏览器")
            app.button(key="waymo_to_evaluation").click().run(timeout=25)
            self.assertEqual(app.query_params["waymo_page"], "evaluation")
            self.assertEqual([m.value for m in app.metric], ["100.00%", "0.00%"])
            app.selectbox[-1].select("2").run(timeout=25)
            self.assertEqual([m.value for m in app.metric], ["33.33%", "60.00%"])
            app.button(key="waymo_to_replay").click().run(timeout=25)
            self.assertEqual(app.selectbox(key="waymo_workspace").value, "replay")
            self.assertEqual(app.query_params["waymo_page"], "replay")
            self.assertFalse(app.exception)

    def test_missing_waymo_summary_does_not_read_private_data(self):
        app = AppTest.from_file(str(Path(__file__).resolve().parents[1] / "app.py"))
        app.query_params["dataset"] = "waymo"
        app.query_params["waymo_page"] = "evaluation"
        with TemporaryDirectory() as folder, \
                patch("drive_agent_3d.public_site.WAYMO_EVALUATION", Path(folder) / "missing.json"), \
                patch.dict(os.environ, DRIVEAGENT_PUBLIC="1"), \
                patch("drive_agent_3d.waymo_data.read_frame", side_effect=AssertionError("original scan")):
            app.run(timeout=25)
            self.assertFalse(app.exception)
            self.assertTrue(any("汇总暂不可用" in m.value for m in app.info))
            self.assertFalse(app.metric)
            app.button(key="waymo_to_replay").click().run(timeout=25)
            self.assertEqual(app.selectbox(key="waymo_workspace").value, "replay")

    def test_public_gpt_requires_site_switch_and_gpu_stays_local(self):
        with patch.dict(os.environ, DRIVEAGENT_PUBLIC="1", DRIVEAGENT_PUBLIC_GPT="0", OPENAI_API_KEY="test-only"), \
                patch("drive_agent_3d.scene_agent.AsyncOpenAI", side_effect=AssertionError("paid client")):
            self.assertIn("offline", asyncio.run(run_turn(None, [], reply_lang="en")))
            with self.assertRaisesRegex(RuntimeError, "公开站"):
                require_gpu_run()

    def test_model_switch_uses_selected_rate_and_preserves_existing_charges(self):
        import sqlite3
        with TemporaryDirectory() as folder, patch.object(public_gpt, "LEDGER", Path(folder) / "old.sqlite3"):
            with closing(sqlite3.connect(public_gpt.LEDGER)) as db, db:
                db.execute("CREATE TABLE requests(id INTEGER PRIMARY KEY, month TEXT, reserved INTEGER, charged INTEGER)")
                db.execute("INSERT INTO requests VALUES(1,?,50,40)", (public_gpt.month_key(),))
            key = public_gpt.reserve(12000, "gpt-6.2-sol")
            with closing(sqlite3.connect(public_gpt.LEDGER)) as db, db:
                models = dict(db.execute("SELECT id,model FROM requests"))
            self.assertEqual(models, {1:public_gpt.MODEL, key:"gpt-6.2-sol"})
            self.assertEqual(public_gpt.month_usage(), (40, 12256 * 5000 + 2048 * 10000))
            details = SimpleNamespace(cached_tokens=4000, cache_write_tokens=7000, cache_write_tokens_details=
                                      SimpleNamespace(ttl_30m_tokens=3000, ttl_12h_tokens=4000))
            usage = SimpleNamespace(input_tokens=12000, input_tokens_details=details, output_tokens=7)
            self.assertEqual(public_gpt.usage_cost(usage, "gpt-6.2-sol"),
                             1000*2000 + 4000*100 + 3000*2500 + 4000*5000 + 7*10000)
            usage.input_tokens = 300000
            self.assertEqual(public_gpt.usage_cost(usage, "gpt-6.2-sol"),
                             289000*4000 + 4000*200 + 3000*5000 + 4000*10000 + 7*15000)

    def test_global_cap_across_guests_restarts_and_shanghai_month_rollover(self):
        grant = (1000 + 256) * public_gpt.INPUT + public_gpt.MAX_OUTPUT * public_gpt.OUTPUT
        def attempt(_):
            try:
                return public_gpt.reserve(1000)
            except public_gpt.PublicGPTError:
                return None
        with TemporaryDirectory() as folder, patch.object(public_gpt, "LEDGER", Path(folder) / "ledger"), \
                patch.object(public_gpt, "MONTHLY_LIMIT", grant * 2):
            with patch.object(public_gpt, "month_key", return_value="2026-12"), ThreadPoolExecutor(6) as pool:
                ids = [i for i in pool.map(attempt, range(12)) if i is not None]
                self.assertEqual(len(ids), 2)
                public_gpt.settle(ids[0], 800)
                self.assertEqual(public_gpt.month_usage(), (800,grant))
                self.assertIsNone(attempt(0))
            with patch.object(public_gpt, "month_key", return_value="2027-01"):
                self.assertEqual(public_gpt.month_usage(), (0,0))
                self.assertIsNotNone(attempt(0))
                public_gpt.settle(ids[1], 10)
                self.assertEqual(public_gpt.month_usage(), (0,grant))
        instant = datetime(2026,12,31,16,tzinfo=timezone.utc)
        self.assertEqual(public_gpt.month_key(instant), "2027-01")

    def test_reasoning_budget_includes_full_answer_allowance(self):
        model = "gpt-6.3-astra"
        rates = public_gpt.MODEL_RATES[model].at(1256)
        required = 1256 * (rates.input * 5 // 2) + 4096 * rates.output
        with TemporaryDirectory() as folder, patch.object(public_gpt, "LEDGER", Path(folder) / "ledger"):
            with patch.object(public_gpt, "MONTHLY_LIMIT", required - 1), self.assertRaises(public_gpt.PublicGPTError):
                public_gpt.reserve(1000, model)
            with patch.object(public_gpt, "MONTHLY_LIMIT", required):
                public_gpt.reserve(1000, model)
                self.assertEqual(public_gpt.month_usage(), (0, required))

    def test_each_response_is_metered_with_cache_discount_and_uncertain_requests_held(self):
        async def exercise():
            async with public_gpt.MeteredClient(api_key="test", max_retries=0) as client:
                count = AsyncMock(return_value=SimpleNamespace(input_tokens=1200))
                usage = SimpleNamespace(input_tokens=1200, output_tokens=25,
                                        input_tokens_details=SimpleNamespace(cached_tokens=1000))
                paid = AsyncMock(return_value=SimpleNamespace(usage=usage))
                args = dict(model=public_gpt.MODEL, input="hi", instructions="context",
                            tools=[{"type":"function","name":"workspace","parameters":{}}])
                with patch.object(client.responses.input_tokens, "count", count), \
                        patch("openai.resources.responses.AsyncResponses.create", paid):
                    await client.responses.create(**args)
                    self.assertEqual(public_gpt.month_usage(), (220000,0))
                    self.assertEqual(paid.call_args.kwargs["store"], False)
                    self.assertEqual(paid.call_args.kwargs["max_output_tokens"], public_gpt.MAX_OUTPUT)
                    self.assertEqual(paid.call_args.kwargs["tools"], count.call_args.kwargs["tools"])
                    await client.responses.create(**(args | {"model":"gpt-6.2-sol"}))
                    self.assertEqual(count.call_args.kwargs["model"], "gpt-6.2-sol")
                    self.assertEqual(paid.call_args.kwargs["model"], "gpt-6.2-sol")
                    await client.responses.create(**(args | {"model": "gpt-6.3-astra"}))
                    self.assertEqual(count.call_args.kwargs["model"], "gpt-6.3-astra")
                    self.assertEqual(paid.call_args.kwargs["model"], "gpt-6.3-astra")
                    self.assertEqual(paid.call_args.kwargs["reasoning"], {"effort": "low"})
                    self.assertEqual(paid.call_args.kwargs["max_output_tokens"], 4096)
                    self.assertEqual(public_gpt.usage_cost(usage, "gpt-6.3-astra"), 3_000_000)
                    paid.side_effect = TimeoutError
                    with self.assertRaises(TimeoutError):
                        await client.responses.create(**args)
                    self.assertGreater(public_gpt.month_usage()[1], 0)
                    with patch.object(public_gpt, "MONTHLY_LIMIT", 1), self.assertRaises(public_gpt.PublicGPTError):
                        await client.responses.create(**args)
                    with self.assertRaises(public_gpt.PublicGPTError):
                        await client.responses.create(model=public_gpt.MODEL,input="hi",tools=[{"type":"web_search"}])
                    self.assertEqual(paid.await_count, 4)
        with TemporaryDirectory() as folder, patch.object(public_gpt, "LEDGER", Path(folder) / "ledger"):
            asyncio.run(exercise())
