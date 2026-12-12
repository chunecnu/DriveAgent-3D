import unittest
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np

from drive_agent_3d.occupancy_errors import error_coordinates, rank_confusions
from drive_agent_3d.occupancy_metrics import voxel_confusion
from drive_agent_3d.workspace_navigation import apply_navigation


class OccupancyErrorsTest(unittest.TestCase):
    def test_every_pair_matches_histogram_including_free_and_ignored(self):
        grid = np.array([14,13,14,0,14,13,14], np.uint8).reshape(7,1,1)
        xyz = np.array([[x,0,0] for x in (0,0,1,2,3,4)])
        labels = np.array([0,13,14,0,13,13])
        hist = voxel_confusion(xyz, labels, grid)
        for src in (0,13,14):
            for dst in (0,13,14):
                if src != dst:
                    cells = error_coordinates(xyz, labels, grid, src, dst)
                    self.assertEqual(len(cells), hist[src,dst])
        np.testing.assert_array_equal(error_coordinates(xyz,labels,grid,13,14)[:,0], [0,4])

    def test_rate_count_ties_missing_and_zero_source(self):
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"grid"
            path.touch()
            files = [(path,path)]*3
            scope = dict(first_frame=3,last_frame=5)
            args = (Path(tmp),"S",3,5,["LiDAR baseline"],"sidewalk","terrain")
            def hist(n, d):
                h=np.zeros((17,17),np.int64)
                h[13,14], h[13,0] = n, d-n
                return h
            data=[hist(2,4),hist(3,10),hist(0,0)]
            with patch("drive_agent_3d.occupancy_errors.evaluation_files", return_value=(files,scope)), \
                 patch("drive_agent_3d.occupancy_errors.frame_histogram", side_effect=data+data+[hist(1,2),hist(2,4),hist(0,6)]):
                rate=rank_confusions(*args,"rate",1,2,False,False)
                count=rank_confusions(*args,"count",1,2,False,False)
                tied=rank_confusions(*args,"rate",2,1,False,False)
            self.assertEqual(rate["selected"]["frame"],3)
            self.assertEqual(count["selected"]["frame"],4)
            self.assertEqual(rate["undefined_source_frames"][0]["frame"],5)
            self.assertEqual((tied["selected"]["frame"],tied["tied_rows"]),(4,2))
            with patch("drive_agent_3d.occupancy_errors.evaluation_files", return_value=([],dict(scope,error="missing"))):
                self.assertNotIn("selected",rank_confusions(*args,"rate",1,1,False,False))

    def test_plain_navigation_clears_focus(self):
        row=dict(model="LiDAR CONet", count=2)
        state={}
        route=dict(workspace="occupancy",scene="scene-0001",frame=3)
        apply_navigation(state,dict(route,voxel_error=row))
        self.assertEqual((state["occ_source"],state["occ_start_scene-0001"],state["occ_error_focus"]),("LiDAR CONet",3,row))
        apply_navigation(state,route)
        self.assertNotIn("occ_error_focus",state)


    def test_second_navigation_in_same_turn_preserves_computed_mask(self):
        import asyncio
        import json
        from agents.tool_context import ToolContext
        from drive_agent_3d.platform_agent import navigation_tool

        hit = dict(scene="S", frame=2, model="LiDAR baseline", count=3, total=5, percent=60)
        route = dict(workspace="occupancy", scene="S", frame=2, voxel_error=hit)
        state = {"requested_workspace": route}
        with patch("drive_agent_3d.platform_agent.st.session_state", state):
            tool = navigation_tool({})
            args = json.dumps(dict(workspace="occupancy", scene="S", frame=2))
            ctx = ToolContext(None, tool_name=tool.name, tool_call_id="nav", tool_arguments=args)
            result = asyncio.run(tool.on_invoke_tool(ctx,args))
        self.assertTrue(result["highlight_scheduled"])
        self.assertEqual(state["requested_workspace"], route)
