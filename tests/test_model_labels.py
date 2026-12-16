"""Short model labels must leave the precise prediction / checkpoint keys intact."""
import unittest

from streamlit.testing.v1 import AppTest

from drive_agent_3d.model_labels import model_label
from drive_agent_3d.seg_eval.sources import MODELS
from drive_agent_3d.local_inference import CHECKPOINTS
from drive_agent_3d.semantickitti_inference import GPU_MODELS
from drive_agent_3d.semantickitti_review import REVIEW_MODELS


class ModelLabelsTest(unittest.TestCase):
    def test_all_workbench_registries(self):
        for models in (*MODELS.values(), GPU_MODELS, CHECKPOINTS, REVIEW_MODELS):
            labels = list(map(model_label, models))
            self.assertEqual(len(set(labels)), len(models))
            for label in labels:
                self.assertNotIn("epoch", label)
                self.assertEqual(model_label(label), label)

    def test_combined_labels_without_renaming_paths(self):
        text = "GPU 预测 · PTv3 · Baseline · epoch 20 → PTv3 · RangeProto · epoch 54"
        self.assertEqual(model_label(text), "GPU 预测 · PTv3 Baseline → PTv3 RangeProto")
        for value in ("LitePT-S", "RangeProto", "ptv3_rangeproto_epoch054.pth", "epoch 51", "GPT-4.1-mini"):
            self.assertEqual(model_label(value), value)

    def test_archive_choice_survives_language_changes(self):
        app = AppTest.from_string("""
import streamlit as st
from drive_agent_3d.i18n import ui_choice
from drive_agent_3d.semantickitti import MODELS
st.radio("Language", ["zh", "en"], key="ui_language")
model = ui_choice(st.selectbox, "点云着色", list(MODELS), key="sample")
st.text(MODELS[model])
""").run()
        widget = app.selectbox[0]
        self.assertEqual(widget.options, [
            "LitePT-S Baseline", "LitePT-S RangeProto", "PTv3 Baseline", "PTv3 RangeProto"
        ])
        key = "PTv3 · RangeProto · epoch 54"
        widget.select(key).run()
        for lang in ("en", "zh"):
            app.radio[0].set_value(lang).run()
            self.assertFalse(app.exception)
            self.assertEqual(app.selectbox[0].value, key)
            self.assertEqual(app.text[0].value, "ptv3_rangeproto")
