import sys,unittest
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import p1_checks as p
class Tests(unittest.TestCase):
 def test_histogram(self):self.assertEqual(p.histogram(['a','a','b']),{'a':2,'b':1})
 def test_summary(self):
  r={'condition':'main','target_effect':2.,'new_target_flip':1,'baseline_target':0,'other_color_abs':.1,'shape_abs':.2}
  s=p.summarize_rows([r])['main'];self.assertEqual(s['target_flip_count'],1);self.assertEqual(s['positive_rate'],1)
 def test_stratified(self):
  gs=[];ms=[]
  for c in p.A.COLORS:
   for i in range(40):
    gid=c+str(i);gs.append({'group_id':gid,'color':c,'G_i':1.});ms.append({'group_id':gid,'edited_side':i%2,'original_color':'x'})
  s=p.stratified_ci(gs,{'groups':ms},100);self.assertAlmostEqual(s['estimate'],1);self.assertAlmostEqual(s['ci97_5'][0],1)
if __name__=='__main__':unittest.main()