import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import numpy as np
import p2_runner as p
class Tests(unittest.TestCase):
 def test_plan(self):self.assertEqual(len(p.condition_plan()),35)
 def test_empty(self):self.assertTrue((p.direction_delta([False,False],[1,0],3)==0).all())
 def test_negative_norm(self):
  d=p.direction_delta([True,False],[3,4],2);self.assertAlmostEqual(np.linalg.norm(d[0]),2);self.assertLess(d[0,0],0)
 def test_masks(self):
  m=p.frozen_masks([[1,0],[2,3],[0,4]],[True,False]);self.assertEqual(m.tolist(),[[True,False],[True,False],[False,False]])
if __name__=='__main__':unittest.main()