import re
import unittest

from streamlit.testing.v1 import AppTest

from drive_agent_3d.i18n import catalogue, tr
from drive_agent_3d.user_guide import GUIDE_FILE, read_topics


class WorkbenchLocaleTest(unittest.TestCase):
    def test_persists_canonical_widget_values_when_wire_labels_change(self):
        app = AppTest.from_string("""
import streamlit as st
from drive_agent_3d.i18n import ui_choice
st.radio("Language", ["zh","en"],key="ui_language")
ui_choice(st.selectbox, "Mode", ["单帧","连续多帧"],key="mode")
ui_choice(st.multiselect, "Layers", ["模型预测","原始标注"],key="layers")
""").run()
        app.selectbox[0].select("连续多帧").run()
        app.multiselect[0].select("模型预测").run()
        app.radio[0].set_value("en").run()
        self.assertFalse(app.exception)
        self.assertEqual(app.selectbox[0].value, "连续多帧")
        self.assertEqual(app.multiselect[0].value, ["模型预测"])
        self.assertNotIn("单帧", app.selectbox[0].options)
        app.radio[0].set_value("zh").run()
        self.assertEqual(app.selectbox[0].value, "连续多帧")

    def test_guide_links_and_dynamic_locales(self):
        topics = lambda p: [(t.slug, t.workspace) for t in read_topics(p.read_text())]
        self.assertEqual(topics(GUIDE_FILE), topics(GUIDE_FILE.with_name("user_guide.en.md")))
        for pattern, _ in catalogue()["patterns"]:
            re.compile(pattern)
        for text in ("第 5 帧 · 2 题", "scene-0001 · 第 1 / 40 帧 · 当前扫描 1 帧 + 历史扫描 0 帧",
                     "OccProphet · scene-0003 · 观测第 1–3 帧的六路相机，预测第 4–7 帧"):
            self.assertNotRegex(tr(text, "en"), "[一-鿿]")
            self.assertEqual(tr(text, "zh"), text)
