import unittest,numpy as np
from p2_controls import matrix,summarize
class Tests(unittest.TestCase):
 def rows(self):return [{'condition':f'main_a{a+1}_b{b+1}','Y':float(3*a+b)} for a in range(3) for b in range(3)]
 def test_complete(self):self.assertEqual(matrix(self.rows(),'main')[2,1],7)
 def test_missing(self):
  with self.assertRaises(ValueError):matrix(self.rows()[:-1],'main')
 def test_duplicate(self):
  with self.assertRaises(ValueError):matrix(self.rows()+self.rows()[:1],'main')
 def test_transpose(self):
  m=matrix(self.rows(),'main');a=summarize(m);b=summarize(m.T);self.assertAlmostEqual(a['CM'],b['CD'])
 def test_zero(self):self.assertEqual(float(summarize(np.zeros((3,3)))['G2']),0)
 def test_paired(self):
  x=np.arange(18).reshape(2,3,3);a=summarize(x);self.assertTrue(all(np.all(v-v==0) for v in a.values()))
if __name__=='__main__':unittest.main()