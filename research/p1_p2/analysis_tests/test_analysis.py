import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import analyze_p1 as a
import numpy as np
class Tests(unittest.TestCase):
 def test_equal(self):self.assertEqual(float(a.metrics(np.ones((3,2)))[2]),0)
 def test_known(self):
  w,b,g=a.metrics(np.array([[0,2],[1,3],[2,4]]));self.assertAlmostEqual(float(w),2);self.assertAlmostEqual(float(b),4/3)
 def test_sign(self):
  x=np.array([[0,2],[1,3],[2,4]]);self.assertTrue(np.allclose(a.metrics(x),a.metrics(-x)))
 def test_ci(self):self.assertEqual(a.boot([np.ones(4),np.ones(3)],100)['ci97_5'],[1.,1.])
 def test_seed(self):self.assertEqual(a.boot([np.arange(4)],100),a.boot([np.arange(4)],100))
 def test_margin(self):self.assertAlmostEqual(a.margin({'a':0.,'b':0.},'a'),0)
 def test_error(self):
  with self.assertRaises(ValueError):a.check(False,'bad')
 def test_conditions(self):self.assertEqual(len(a.expected_conditions()),24)
if __name__=='__main__':unittest.main()