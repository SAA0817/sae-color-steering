import unittest,numpy as np
from p1_controls import matrix,metrics
class Tests(unittest.TestCase):
 def rows(self):return [{'condition':f'main_s{s+1}_k{k+1}','target_effect':str(s+k)} for s in range(3) for k in range(2)]
 def test_complete(self):self.assertEqual(matrix(self.rows(),'main')[2,1],3)
 def test_missing(self):
  with self.assertRaises(ValueError):matrix(self.rows()[:-1],'main')
 def test_duplicate(self):
  with self.assertRaises(ValueError):matrix(self.rows()+self.rows()[:1],'main')
 def test_zero(self):self.assertEqual(float(metrics(np.zeros((3,2)))['G1']),0)
 def test_known(self):
  m=metrics(np.array([[0,2],[1,3],[2,4]]));self.assertAlmostEqual(m['W'],2);self.assertAlmostEqual(m['B'],4/3)
if __name__=='__main__':unittest.main()