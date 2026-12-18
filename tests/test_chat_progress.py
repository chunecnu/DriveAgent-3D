import unittest
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

from drive_agent_3d import scene_agent
from drive_agent_3d.seg_eval.audit import agent, motion_agent


class EvidenceScopeTests(unittest.TestCase):
    def test_exact_frame_and_range_only(self):
        case = {"scene": "example", "uid": "42", "run_start": 10, "run_end": 14}
        spec = {"model": "RangeProto"}
        page = {"数据源": "Waymo", "视图": "motion", "当前动态事件": case, "当前帧": 12,
                "动态案例排名": 1, "评测模型": "RangeProto"}
        result = {"spec": spec, "events": [case], "query": {"state": "all"}}
        session = {"spec": spec, "motion_result": result, "motion_rank": 0}
        with patch.object(agent, "state", return_value=session), patch.object(agent, "run") as run:
            self.assertEqual(set(motion_agent.ready_evidence(page)), {"motion_frame", "motion_speeds"})
            run.assert_any_call("waymo", "motion_frame", rank=1, frame=12, page=page)
            run.assert_any_call("waymo", "motion_speeds", page=page)

            run.reset_mock()
            result["query"]["state"] = "slow"
            self.assertEqual(set(motion_agent.ready_evidence(page)), {"motion_frame"})
            run.assert_called_once_with("waymo", "motion_frame", rank=1, frame=12, page=page)

            run.reset_mock()
            for stale in ({"当前帧": 20}, {"评测模型": "Baseline"},
                          {"动态案例排名": 2}, {"当前动态事件": {**case, "uid": "other"}}):
                self.assertEqual(motion_agent.ready_evidence({**page, **stale}), {})
            run.assert_not_called()


class ProgressTests(unittest.IsolatedAsyncioTestCase):
    async def test_stream_displays_only_text_and_keeps_the_final_answer(self):
        async def events():
            yield SimpleNamespace(type="raw_response_event", data=SimpleNamespace(type="response.created"))
            yield SimpleNamespace(type="raw_response_event", data=SimpleNamespace(
                type="response.output_text.delta", delta="Verified "))
            yield SimpleNamespace(type="raw_response_event", data=SimpleNamespace(
                type="response.function_call_arguments.delta", delta="private tool arguments"))
            yield SimpleNamespace(type="raw_response_event", data=SimpleNamespace(
                type="response.output_text.delta", delta="reply"))

        stream = SimpleNamespace(stream_events=events, final_output="Verified reply")
        progress = Mock()
        with patch.object(scene_agent.Runner, "run_streamed", return_value=stream):
            result = await scene_agent.run_with_progress(None, [], progress=progress, has_evidence=True, hosted=False)
        self.assertEqual(result, stream.final_output)
        self.assertEqual([x.args for x in progress.call_args_list], [("text", "Verified "), ("text", "reply")])

    async def test_hosted_calls_keep_metering_and_emit_actual_tool_stages(self):
        async def run(_, __, *, hooks, **options):
            await hooks.on_llm_start(None, None, "", [])
            tool = SimpleNamespace(name="segmentation_audit")
            ctx = SimpleNamespace(tool_arguments='{"action":"motion_speeds"}')
            await hooks.on_tool_start(ctx, None, tool)
            await hooks.on_tool_end(ctx, None, tool, {})
            await hooks.on_llm_start(None, None, "", [])
            return SimpleNamespace(final_output="Complete")

        progress = Mock()
        with patch.object(scene_agent.Runner, "run", new=AsyncMock(side_effect=run)),              patch.object(scene_agent.Runner, "run_streamed") as stream:
            result = await scene_agent.run_with_progress(None, [], progress=progress, has_evidence=False, hosted=True)
        stream.assert_not_called()
        self.assertEqual(result, "Complete")
        self.assertEqual([x.args for x in progress.call_args_list],
                         [("reading_question",), ("collecting", "motion_speeds"), ("replying",)])
