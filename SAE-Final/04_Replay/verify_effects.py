"""Recompute formal effects from packaged saved scores. No model inference."""
import json,pathlib,hashlib
import effects_replay as a
H=pathlib.Path(__file__).resolve().parent;lock=json.loads((H/'formal_lock.json').read_bytes()); manifest=json.loads((H/'formal_manifest.json').read_bytes());plan=json.loads((H/'formal_plan.json').read_bytes());expected=json.loads((H/'effects_expected.json').read_bytes());post=json.loads((H/'post_baselines.json').read_bytes())
for name,key in [('formal_manifest.json','manifest_sha256'),('formal_plan.json','plan_sha256')]:assert hashlib.sha256((H/name).read_bytes()).hexdigest()==lock[key]
assert len(post)==6 and len(list((H/'formal').glob('*.json')))==120
value=a.audit(manifest,plan,H/'formal',lock['record_sha256'],lock['conditions']);diff=[]
def compare(x,y):
 if isinstance(x,dict):
  assert set(x)==set(y)
  for k in x:compare(x[k],y[k])
 elif isinstance(x,list):
  assert len(x)==len(y)
  for i,j in zip(x,y):compare(i,j)
 elif isinstance(x,(float,int)) and not isinstance(x,bool):diff.append(abs(x-y))
 else:assert x==y
compare(value,expected);assert max(diff)<1e-10
counts={'conditions':0,'scores':0,'identity_exact':0,'post_baseline_exact':0,'recolor_target_changed':0,'recolor_other_changed':[0,0]}
for g in manifest['groups']:
 gid=g['group_id'];data=json.loads((H/'formal'/f'{gid}.json').read_bytes());r={x['condition']:x for x in data['conditions']};base=r['baseline']['scores'];identity=r['identity']['scores'];recolor=r['target_recolor']['scores'];counts['conditions']+=len(r);counts['scores']+=sum(len(x['scores']) for x in r.values());assert all(base[i]['log_probs']==identity[i]['log_probs'] for i in range(3));counts['identity_exact']+=1
 counts['recolor_target_changed']+=int(base[0]['prediction']!=recolor[0]['prediction'])
 for i in (1,2):counts['recolor_other_changed'][i-1]+=int(base[i]['prediction']!=recolor[i]['prediction'])
 if gid in post:assert all(base[i]['log_probs']==post[gid][i]['log_probs'] for i in range(3));counts['post_baseline_exact']+=1
assert counts=={'conditions':4160,'scores':12480,'identity_exact':120,'post_baseline_exact':6,'recolor_target_changed':120,'recolor_other_changed':[0,0]}
print(json.dumps({'status':'PASS','counts':counts,'max_difference_from_independent_reference':max(diff),'compared_numeric_values':len(diff),'main_edits':value['physical_main'],'role_scene_mappings':value['role_scene_mappings'],'stored_margin_max_error':value['readout_max_error'],'main_answer_flips':value['physical_main_flips_by_question'],'new_W_C_minus_A':value['cohorts']['new']['W']['C_minus_A'],'new_CI97_5':value['cohorts']['new']['W']['CI97_5']},indent=2))
