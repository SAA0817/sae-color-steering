import unittest,copy
import numpy as np
import analyze_equal as a
import p2_equal_plan as p
class Tests(unittest.TestCase):
 def test_verify(self):a.verify_draw(p.plan_group('x',7,[[1,2],[1,2],[3]],'h'),7)
 def test_wrong_priority(self):
  q=p.plan_group('x',7,[[1,2],[1,2],[3]],'h');q['draws'][0]['row_positions'][0]=[255]
  with self.assertRaises(ValueError):a.verify_draw(q,7)
 def test_wrong_pointer(self):
  q=p.plan_group('x',7,[[1,2],[1,2],[3]],'h');q['draws'][0]['references'][0][0]={'kind':'full','row':2,'column':1}
  with self.assertRaises(ValueError):a.verify_draw(q,7)
 def test_empty(self):
  q=p.plan_group('x',0,[[],[1],[2]],'h');v=a.materialize(q,{'conditions':[]},{});self.assertEqual(float(v.sum()),0)
 def test_unchanged(self):
  q=p.plan_group('x',0,[[1],[1],[1]],'h');rows=[{'condition':{'name':f'main_a{x}_b{y}'},'Y':[float(y),0,0]} for x in (1,2,3) for y in (1,2,3)];v=a.materialize(q,{'conditions':rows},{});self.assertTrue(np.array_equal(v[0],v[1]))
 def test_nonlinear(self):
  x=np.stack([np.eye(3),-np.eye(3),np.zeros((3,3))]);self.assertEqual(float(a.P.metrics(x.mean(0))[2]),0);self.assertGreater(float(a.P.metrics(x)[3].mean()),0)
 def test_paired_ci(self):
  x=np.arange(54,dtype=float).reshape(6,3,3);s=a.paired_summary(x,x,['red']*6,100);self.assertEqual(s['full_minus_equal_G2']['ci97_5'],[0.,0.])
class TamperTests(unittest.TestCase):
 def base(self):return p.plan_group('x',7,[[1,2],[1,2],[3]],'h')
 def test_repeat_draw(self):
  q=self.base();q['draws'][1]['draw']=0
  with self.assertRaises(ValueError):a.verify_draw(q,7)
 def test_minimum(self):
  q=self.base();q['n_min']=2
  with self.assertRaises(ValueError):a.verify_draw(q,7)
 def test_row_count(self):
  q=self.base();q['draws'][0]['references'].pop()
  with self.assertRaises(ValueError):a.verify_draw(q,7)
 def test_anchor(self):
  q=self.base();q['anchor']={'row':2,'column':2}
  with self.assertRaises(ValueError):a.verify_draw(q,7)
 def test_column(self):
  q=self.base();q['draws'][0]['references'][2][0]['column']=2
  with self.assertRaises(ValueError):a.verify_draw(q,7)
 def test_source_set(self):
  with self.assertRaises(ValueError):a.validate_plan_sources({'group_plan':[]},{'groups':[]},{})

if __name__=='__main__':unittest.main()