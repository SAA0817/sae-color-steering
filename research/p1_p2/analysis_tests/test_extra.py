import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import analyze_extra as a
import numpy as np
class Tests(unittest.TestCase):
 def test_constant(self):self.assertEqual(a.variance_table(np.ones((3,4)))['V_total'],0)
 def test_missing(self):
  with self.assertRaises(ValueError):a.lookup_effects([{1:0},{1:0},{1:0}],[[1],[2],[1]])
 def test_interaction(self):self.assertGreater(a.variance_table([[0,2],[2,0],[0,2]])['V_interaction'],0)
 def test_pair(self):self.assertEqual(a.lookup_effects([{1:2,2:3}]*3,[[1,2]]*3).tolist(),[[2,3]]*3)
 def test_identity(self):
  v=a.variance_table([[0,2],[1,3],[2,4]]);self.assertAlmostEqual(v['V_pick']+v['V_dict'],v['V_total'])
if __name__=='__main__':unittest.main()