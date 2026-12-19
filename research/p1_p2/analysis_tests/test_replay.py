import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import replay_selection as r
import numpy as np
class ReplayTests(unittest.TestCase):
 def test_ties(self):self.assertEqual(r.auc_weighted([0,0],[1,0],[2,3]),.5)
 def test_copies(self):
  x=np.array([0,2,1,2]);p=np.array([1,1,0,0],bool);w=np.array([2,1,3,2]);xx=np.repeat(x,w);pp=np.repeat(p,w)
  naive=np.mean([float(a>b)+.5*float(a==b) for a in xx[pp] for b in xx[~pp]])
  self.assertEqual(r.auc_weighted(x,p,w),naive)
 def test_invalid(self):self.assertTrue(np.isnan(r.auc_weighted([1,2],[1,0],[1,0])))
 def test_tiebreak(self):
  chosen,status,_=r.choose(np.array([[1,1],[0,0]]),[1,0],[1,1],np.array([.1,.1]),np.array([2.,3.]),np.array([1,1]),[4,9],False)
  self.assertEqual(chosen,9)
 def test_filter(self):
  chosen,status,_=r.choose(np.array([[1],[0]]),[1,0],[1,1],np.array([.9]),np.array([1.]),np.array([1]),[4],True)
  self.assertEqual(status,'unmatched')
 def test_variance(self):
  d=r.decomposition([[0,2],[1,3],[2,4]]);self.assertAlmostEqual(d['V_pick'],1);self.assertAlmostEqual(d['interaction_variance'],0)
 def test_interaction(self):self.assertGreater(r.decomposition([[0,2],[2,0],[0,2]])['interaction_variance'],0)
 def test_weights(self):self.assertTrue(np.array_equal(r.resampling(4,10),r.resampling(4,10)));self.assertTrue((r.resampling(4,10).sum(1)==4).all())
if __name__=='__main__':unittest.main()