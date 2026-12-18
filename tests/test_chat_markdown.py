import unittest

from drive_agent_3d.chat_markdown import assistant_markdown


class AssistantMarkdownTests(unittest.TestCase):
    def test_math_delimiters_in_a_mixed_reply(self):
        text = (
            r"计算 \(d_t\) 并代入下式"
            "\n\n"
            r"\[v_{\text{接近}}=\frac{d_{t-1}-d_t}{\Delta t}\]"
            "\n\n"
            r"[=\frac{7.717402-7.173658}{0.500060}]"
            "\n\n"
            r"\[\boxed{v_{\text{接近}}=1.0874\,\text{m/s}}\]"
        )
        result = assistant_markdown(text)
        self.assertIn("计算 $d_t$ 并代入下式", result)
        self.assertEqual(result.count("\n$$\n"), 6)
        self.assertIn(r"\boxed{v_{\text{接近}}=1.0874\,\text{m/s}}", result)
        self.assertNotIn(r"\[", result)

    def test_literal_code_and_existing_markdown_are_preserved(self):
        text = (
            r"`\(x\)` and ``\[y\]`` plus $x$"
            "\n\n```latex\n"
            r"\[\frac{x}{y}\]"
            "\n```\n\n~~~latex\n"
            r"\(x\)"
            "\n~~~\n\n[Workstation](https://example.com) [12, 42](https://example.com)\n"
            r"\\[literal\\]"
        )
        self.assertEqual(assistant_markdown(text), text)

    def test_stream_does_not_display_an_unfinished_formula(self):
        partial = "代入已校验数据\n\n" + r"\[\frac{d_t"
        self.assertEqual(assistant_markdown(partial, streaming=True), "代入已校验数据\n\n")
        self.assertEqual(assistant_markdown(partial), partial)
        complete = partial + r"}{\Delta t}\]"
        self.assertIn("\n$$\n", assistant_markdown(complete, streaming=True))
