import asyncio
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np
from agents.tool_context import ToolContext
from streamlit.testing.v1 import AppTest

from drive_agent_3d.semantickitti_nearest import measure_window, receipt_text, simple_window_category, window_receipt
from drive_agent_3d.semantickitti_view import GT, kitti_agent, local_nearest_reply

VIEW = "drive_agent_3d.semantickitti_view"
REQUEST = "高亮一直离我最近的那个车，中间如果有切换给我切换颜色展示"


class NearestWindowTest(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.seq = self.root / "08"
        for folder in ("velodyne", "labels"):
            (self.seq / folder).mkdir(parents=True, exist_ok=True)
        # Same ID can occur on other semantic classes. Each scan is in its own LiDAR frame.
        for n, a, b in [(40, 1, 6), (42, 7, 2), (43, 1, 2), (44, 1, 6), (47, 3, 3), (49, 6, 1)]:
            raw = [40, 40, 40, 30] if n == 43 else [252 | 9<<16, 10 | 8<<16, 10 | 9<<16, 30 | 9<<16]
            np.array([[a,0,2,1],[b,0,0,1],[10,0,0,1],[.2,0,0,1]], dtype="<f4").tofile(self.seq/f"velodyne/{n:06d}.bin")
            np.array(raw,dtype="<u4").tofile(self.seq/f"labels/{n:06d}.label")
        poses = np.tile(np.eye(4)[:3].reshape(1,12), (50,1))
        np.savetxt(self.seq/"poses.txt",poses)
        np.savetxt(self.seq/"times.txt",np.arange(50)*.1)
        (self.seq/"calib.txt").write_text("Tr: "+" ".join(map(str,poses[0])))

    def test_current_window_gaps_ties_reappearance_and_no_extrapolation(self):
        numbers = [40,42,43,44,47]
        result = measure_window(self.seq,numbers,"汽车")
        self.assertEqual(list(result["rows"]),numbers)
        self.assertEqual([row["instance_id"] for row in result["rows"].values()],[9,8,None,9,8])
        self.assertEqual([row["points"] for row in result["rows"].values()],[2,1,0,2,1])
        self.assertEqual(result["switches"],[42,47])
        self.assertEqual(result["rows"][47]["tied"],2)
        self.assertEqual(result["segments"][0]["color"],result["segments"][3]["color"])
        self.assertNotEqual(result["colors"][9],result["colors"][8])
        data=window_receipt(result)
        self.assertEqual((data["frames"],data["matched"],data["last"]),(5,4,47))
        self.assertIn("000047",receipt_text(data,"en"))
        self.assertNotIn("000049",receipt_text(data,"zh"))

    def test_agent_tool_and_local_command_choose_the_same_scans(self):
        numbers=[42,44]
        state={}
        args=json.dumps({"category":"car"})
        agent=kitti_agent(dict.fromkeys(numbers), "test", folder=self.seq, source=GT, sequence_scans=[40,42,43,44,47,49])
        tool=next(t for t in agent.tools if t.name=="highlight_semantickitti_nearest_each_scan")
        ctx=ToolContext(None,tool_name=tool.name,tool_call_id="t",tool_arguments=args)
        with patch(VIEW+".st.session_state",state):
            measured=asyncio.run(tool.on_invoke_tool(ctx,args))
            self.assertEqual(list(state["sk_pending_nearest"]["rows"]),numbers)
            answer=local_nearest_reply(REQUEST,"zh",folder=self.seq,numbers=numbers,source=GT)
            self.assertEqual(answer,receipt_text(measured,"zh"))
            old=state["sk_pending_nearest"]
            (self.seq/"labels/000044.label").unlink()
            self.assertIn("error",asyncio.run(tool.on_invoke_tool(ctx,args)))
            self.assertIs(old,state["sk_pending_nearest"])
        for prompt in ("最近的车", "逐帧高亮前方30米内最近的车", "高亮第50帧最近的车", "不要逐帧高亮最近的车"):
            self.assertIsNone(simple_window_category(prompt))
        self.assertEqual(simple_window_category("Highlight the nearest car in each frame"),"car")

    def test_replay_rgb_and_scope_reset(self):
        numbers=[40,42,43,44,47]
        plan=measure_window(self.seq,numbers,"car")
        app=AppTest.from_string("from drive_agent_3d.semantickitti_view import render_semantickitti\nrender_semantickitti()")
        app.session_state["sk_view"]="连续多帧"
        app.session_state["sk_pending_nearest"]=plan

        def packet(xyz,colors,groups,*_):
            return dict(colors=colors,groups=groups)

        with patch(VIEW+".sequence_root",return_value=self.root), patch(VIEW+".render_general_chat"), \
             patch(VIEW+".streamed_scan",side_effect=packet), patch(VIEW+".replay") as replay:
            app.run()
            self.assertFalse(app.exception)
            frames,_,ids,_=replay.call_args.args
            self.assertEqual(ids,numbers)
            for n,frame in zip(numbers,frames):
                identity=plan["rows"][n]["instance_id"]
                payload=frame["semanticScan"]
                bg,fg=payload["groups"]
                self.assertEqual(fg["count"],plan["rows"][n]["points"])
                np.testing.assert_array_equal(payload["colors"][:bg["count"]], [[133,144,154]]*bg["count"])
                if identity is not None:
                    color=list(bytes.fromhex(plan["colors"][identity][1:]))
                    np.testing.assert_array_equal(payload["colors"][fg["first"]:], [color]*fg["count"])
            app.number_input(key="sk_window_length_08_6").set_value(6).run()
            self.assertFalse(app.exception)
            self.assertNotIn("sk_nearest",app.session_state)
            self.assertFalse(any("inspection" in f for f in replay.call_args.args[0]))
