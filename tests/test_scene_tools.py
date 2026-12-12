import asyncio
import unittest

from drive_agent_3d.scene_agent import build_agent
from drive_agent_3d.scene_plot import scene_figure
from drive_agent_3d.scene_tools import ViewState, highlight_nearest, select_layer
from agents import RunConfig, Runner
from agents.testing import ScriptedModel, assistant_message, function_call


class SceneTests(unittest.TestCase):
    def test_highlight_and_change_layer(self):
        view = ViewState()
        result = highlight_nearest(view, "pedestrian")
        self.assertEqual(result["object_id"], "pedestrian_01")
        self.assertEqual(result["xy_distance_m"], 8.54)
        self.assertEqual(view.events[-1]["result"], result)
        figure = scene_figure(view)
        box = next(trace for trace in figure.data if trace.name == view.selected_id)
        self.assertEqual(box.line.width, 8)
        for layer, trace_type in [("segmentation", "scatter3d"), ("occupancy", "mesh3d")]:
            select_layer(view, layer)
            self.assertIsNone(view.selected_id)
            self.assertEqual(scene_figure(view).data[0].type, trace_type)

    def test_sdk_dispatches_registered_function(self):
        view = ViewState()
        model = ScriptedModel([
            [function_call("highlight_nearest", {"category": "car"}, call_id="call_1")],
            [assistant_message("已高亮最近的车辆。")],
        ])
        result = asyncio.run(Runner.run(
            build_agent(view, model), "定位最近的车辆",
            run_config=RunConfig(tracing_disabled=True),
        ))
        self.assertEqual(result.final_output, "已高亮最近的车辆。")
        self.assertIn("car_01", str(model.calls[1].input))
        self.assertEqual(view.selected_id, "car_01")
        self.assertEqual(view.events[-1]["arguments"], {"category": "car"})


if __name__ == "__main__":
    unittest.main()
