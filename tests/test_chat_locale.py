import unittest
from types import SimpleNamespace
from unittest.mock import Mock, patch

from drive_agent_3d import frame_chat
from drive_agent_3d.scene_agent import reply_preferences
from drive_agent_3d.semantic_commands import normalize_shortcut, parse_command, request_window


class ChatLocaleTests(unittest.TestCase):
    def test_empty_online_output_gets_visible_reply(self):
        for output in (None, "", "  "):
            state = {"messages": []}
            with (
                patch.object(frame_chat.st, "session_state", {"ui_language": "zh"}),
                patch.object(frame_chat, "ChatProgress"),
                patch.object(frame_chat, "run_turn", return_value=output),
            ):
                frame_chat.complete_chat_turn(state, "请解释这个结果", None, None)
            self.assertEqual([m["role"] for m in state["messages"]], ["user", "assistant"])
            self.assertIn("没有返回文字", state["messages"][-1]["content"])

    def test_offline_english_commands_use_the_existing_class_and_frame_scopes(self):
        self.assertEqual(parse_command("Highlight pedestrians and cars throughout this replay"),
                         (["pedestrian", "car"], True, None, None))
        self.assertEqual(parse_command("Segment vegetation in 2 consecutive scenes starting at scene-0003"),
                         (["vegetation"], False, "scene-0003", 2))
        text = normalize_shortcut("Highlight false negatives and false positives for vegetation in frames 2–4")
        self.assertEqual(request_window(text, range(1, 6), 1), ("高亮vegetation的漏分和误检", [2, 3, 4], None))
        self.assertIsNone(parse_command("Do not highlight the cars"))
        self.assertIsNone(parse_command("Highlight cars and explain their motion"))

    def test_reply_language_override_preserves_original_messages_and_counts(self):
        originals = [{"role": "user", "content": "上一帧"}, {"role": "assistant", "content": "上一轮回复"}]
        state = {"messages": list(originals)}
        analysis = SimpleNamespace(commands=Mock(model="LitePT"), semantic=Mock(),
                                   context={"scene": "scene-0003", "frame": 4})
        analysis.semantic.apply.return_value = {"points": 1234, "source": "prediction", "frames": 1}
        with patch.object(frame_chat.st, "session_state", {"ui_language": "en"}), patch.object(frame_chat.st, "spinner"):
            frame_chat.complete_chat_turn(state, "Segment the vegetation", analysis, None)
            self.assertIn("1,234 points for vegetation", state["messages"][-1]["content"])
            self.assertEqual(state["messages"][-1]["lang"], "en")
            raw = "请用中文回答，Segment the vegetation"
            frame_chat.complete_chat_turn(state, raw, analysis, None)
        self.assertEqual(state["messages"][:2], originals)
        self.assertEqual(state["messages"][-2]["content"], raw)
        self.assertEqual(state["messages"][-1]["lang"], "zh")
        self.assertIn("1,234 个植被点", state["messages"][-1]["content"])
        self.assertEqual(reply_preferences("把植被分割出来，please answer in English.", "zh"),
                         ("en", "把植被分割出来"))
