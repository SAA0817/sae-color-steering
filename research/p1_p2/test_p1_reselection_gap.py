import unittest,numpy as np
from p1_reselection_gap import absolute_metrics
class Tests(unittest.TestCase):
 def test_constant(self):self.assertEqual(absolute_metrics(np.ones((1,3,4)),np.ones((1,3)))['A'][0],0)
 def test_enumeration(self):
  x=np.array([[[0,1,3],[1,1,2],[0,2,2]]]);a=absolute_metrics(x,x[:,:,0])['A'][0];b=np.mean([np.mean(abs(v[:,None]-v[None,:])) for v in x[0]]);self.assertAlmostEqual(a,b)
 def test_shared(self):
  x=np.array([[[0,1],[0,1],[0,1]]]);m=absolute_metrics(x,x[:,:,0]);self.assertEqual(m['D'][0],0);self.assertGreater(m['A'][0],0)
 def test_iid(self):
  x=np.arange(12).reshape(1,3,4);m=absolute_metrics(x,x[:,:,0]);self.assertAlmostEqual(m['D_iid'][0],2*m['D'][0]/3)
 def test_strict_degenerate_zero(self):
  x=np.full((40,3,1000),.3705950838251729);a=absolute_metrics(x,x[:,:,0])['A'];self.assertTrue((a==0).all());self.assertTrue((a>=0).all())
if __name__=='__main__':unittest.main()