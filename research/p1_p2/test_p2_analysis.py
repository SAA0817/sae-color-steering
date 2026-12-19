import unittest
import numpy as np
import analyze_p2 as p
class Tests(unittest.TestCase):
 def test_row(self):
  m=p.metrics(np.tile(np.arange(3)[:,None],(1,3)));self.assertGreater(m[0],0);self.assertEqual(m[1],0)
 def test_column(self):
  m=p.metrics(np.tile(np.arange(3),(3,1)));self.assertEqual(m[0],0);self.assertGreater(m[1],0)
 def test_additive(self):self.assertAlmostEqual(p.metrics(np.arange(3)[:,None]+np.arange(3))[3],0)
 def test_interaction(self):self.assertGreater(p.metrics(np.eye(3))[3],0)
 def test_empty(self):self.assertTrue(all(x==0 for x in p.metrics(np.zeros((3,3)))))
 def test_path(self):
  y=np.arange(9).reshape(3,3);v=p.paths(y,0,2);self.assertEqual(v['mask']+v['direction'],v['diagonal_difference'])
 def test_paired(self):
  y=np.arange(18).reshape(2,3,3);self.assertTrue(np.array_equal(p.metrics(y)[2],p.metrics(y[::-1])[2][::-1]))
 def test_conditions(self):self.assertEqual(len(p.names()),35)
 def test_error(self):
  with self.assertRaises(ValueError):p.check(False,'wrong binding')
 def test_normalize(self):self.assertAlmostEqual(p.normalized({'a':-100,'b':-101}).sum(),1)
 def test_js(self):self.assertAlmostEqual(p.js([.5,.5],[.5,.5]),0)
 def test_bootstrap(self):self.assertEqual(p.bootstrap([np.ones(4)],100)['ci97_5'],[1.,1.])
class MutationTests(unittest.TestCase):
 def setUp(self):
  import json,copy
  from pathlib import Path
  self.d=json.loads((Path(__file__).parent/'p2formal_first/formal_red_000.json').read_text())
  self.binding=copy.deepcopy(self.d['binding']);self.group=copy.deepcopy(self.d['group'])
 def test_valid_record(self):p.validate_record(self.d,self.binding,self.group)
 def test_missing_condition(self):
  self.d['conditions'].pop()
  with self.assertRaises(ValueError):p.validate_record(self.d,self.binding,self.group)
 def test_binding(self):
  self.d['binding']['code']='wrong'
  with self.assertRaises(ValueError):p.validate_record(self.d,self.binding,self.group)
 def test_metadata(self):
  r=next(r for r in self.d['conditions'] if r['condition']['name']=='main_a1_b2');r['condition']['row']=1
  with self.assertRaises(ValueError):p.validate_record(self.d,self.binding,self.group)
 def test_Y(self):
  self.d['conditions'][0]['Y'][0]=5
  with self.assertRaises(ValueError):p.validate_record(self.d,self.binding,self.group)
 def test_positions(self):
  self.d['frozen_positions'][0]=[255]
  with self.assertRaises(ValueError):p.validate_record(self.d,self.binding,self.group)
if __name__=='__main__':unittest.main()