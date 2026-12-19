import unittest
import p2_equal_plan as p
class Tests(unittest.TestCase):
 def test_empty(self):
  q=p.plan_group('x',0,[[],[1],[1,2]],'h');self.assertEqual(q['counts']['zero'],27);self.assertEqual(q['new_calculations'],[])
 def test_equal(self):
  q=p.plan_group('x',0,[[1,2]]*3,'h');self.assertEqual(q['counts']['full_reuse'],27)
 def test_identical_rows(self):
  q=p.plan_group('x',0,[[1,2,3],[1,2,3],[4]],'h')
  for d in q['draws']:self.assertEqual(d['row_positions'][0],d['row_positions'][1]);self.assertEqual(d['references'][0],d['references'][1])
 def test_containment(self):
  q=p.plan_group('x',0,[[1],[1,2],[1,2,3]],'h');self.assertEqual(q['n_min'],1);self.assertEqual(sum(q['counts'].values()),27)
 def test_order(self):
  a=p.plan_group('x',5,[[1,2],[3,4,5],[6]],'h');b=p.plan_group('x',5,[[2,1],[5,4,3],[6]],'h');self.assertEqual(a,b)
 def test_index(self):
  a=p.plan_group('x',0,[list(range(80)),list(range(100)),[5]],'h');b=p.plan_group('x',1,[list(range(80)),list(range(100)),[5]],'h');self.assertNotEqual(a['draws'],b['draws'])
 def test_no_cross_group_reuse(self):
  a=p.plan_group('a',0,[[1,2,3],[1,2,3],[4]],'h');b=p.plan_group('b',0,[[1,2,3],[1,2,3],[4]],'h');self.assertTrue(set(x['id'] for x in a['new_calculations']).isdisjoint(x['id'] for x in b['new_calculations']))
 def test_total(self):
  qs=[p.plan_group(str(i),i,[[1],[1,2],[3,4]],'h') for i in range(240)];self.assertEqual(p.aggregate(qs)['cells'],6480)
 def test_duplicate(self):
  with self.assertRaises(ValueError):p.plan_group('x',0,[[1,1],[1],[2]],'h')
if __name__=='__main__':unittest.main()