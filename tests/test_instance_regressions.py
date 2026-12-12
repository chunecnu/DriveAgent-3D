import unittest
import numpy as np

from drive_agent_3d.instance_regressions import measure, rank_cases
from drive_agent_3d.nuscenes_classes import NAMES


class InstanceDropTest(unittest.TestCase):
    def test_geometry_dedup_and_new_misses_vs_net_loss(self):
        cls = NAMES.index("bicycle")
        points = np.array([[5,0,0],[5,.2,0],[5,-.2,0],[5,.4,0],[7,0,0],[5,.7,0]])
        base = dict(instance_token="bike", name="bicycle",center=[5,0,0],rotation=np.eye(3),size=[5,2,1])
        other = dict(base,instance_token="car",name="car",center=[7,0,0],size=[.5,.5,.5])
        row, = measure(points,np.array([cls]*5+[-1]),np.array([cls,cls,cls,0,cls,cls]),
                       np.array([0,0,cls,cls,0,0]),[base,other])
        self.assertEqual((row["valid"],row["a"],row["b"],row["added"],row["ambiguous"]), (4,3,2,2,1))

    def test_consecutive_frames_filter_boundaries_and_ranking(self):
        row = dict(instance="p",category="pedestrian",forward=1.,distance=30.,a=4,b=3,valid=5,added=1)
        obs = {("s",n):[row.copy()] for n in [1,2,3,5,6,7,8,9,10,11,12,13,14]}
        obs["s",6][0]["valid"]=0
        obs["s",8][0]["distance"]=30.1
        obs["s",9][0]["forward"]=-1
        obs["s",10][0]["b"]=4
        obs["s",12][0]["b"]=1
        obs["other",15]=[row]
        cases, seen = rank_cases(obs,["pedestrian"],30,3)
        self.assertEqual(seen,2)
        self.assertEqual([(c["first"],c["last"],c["worst"]) for c in cases], [(11,14,12),(1,3,1)])
        self.assertAlmostEqual(cases[0]["mean_pp"],30.)
