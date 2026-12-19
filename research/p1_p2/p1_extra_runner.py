"""P1 inference kernel for inspection. Pass the original output volume as a keyword argument."""
from pathlib import Path
import json,hashlib,time,io,os
HERE=Path(__file__).resolve().parent
REV='eed13092ef92e448dd6875b2a00151bd3f7db0ac'
OLD=Path('/source/qwen2vl7b_seed20261115_g200_L6');OUT=Path('/output')
def digest(b):return hashlib.sha256(b).hexdigest()
CODE_SHA=digest(Path(__file__).read_bytes())
def run(*,output):
 panel='formal';color=''
 import numpy as np,torch
 from PIL import Image
 from experiments.sae_analysis.sae import TopKSAE
 from experiments.visual_binding.model import Backend,visual_geometry
 from experiments.visual_binding.dataset import object_mask,COLORS,SHAPES
 from fpsae.intervene import EditSpec,build_edit,image_token_edit,color_margin
 assert panel in ('pilot','formal')
 assert not color or color in COLORS
 total_start=time.perf_counter()
 summary=json.loads((OUT/'summary.json').read_text())
 assert summary['status']=='prepared'
 plan_bytes=Path('/opt/src/extra_plan.json').read_bytes();plan=json.loads(plan_bytes)
 assert len(plan['items'])==16 and plan['total_conditions']==1640
 manifest_bytes=(OUT/panel/'manifest.json').read_bytes();manifest=json.loads(manifest_bytes)
 assert manifest['dataset_id']==summary['panels'][panel]['dataset_id']
 control_bytes=(OUT/'controls.json').read_bytes();controls=json.loads(control_bytes)
 matching_bytes=(OLD/'matching/matching.json').read_bytes();matching=json.loads(matching_bytes)
 assert digest(matching_bytes)==controls['matching_sha256']=='9f637df937e188e3c2d05e59c3fc8f9abc2a955eb432065f564891f4de9dee13'
 assert matching['dataset_id']==summary['source_dataset']
 checkpoint={};saes={}
 for s in (1,2,3):
  path=OLD/'saes'/f'sae_L6_w4096_k32_seed{s}'/'sae.pt'
  checkpoint[str(s)]=digest(path.read_bytes());assert checkpoint[str(s)]==matching['sae_sha256'][str(s)]
  saes[s]=TopKSAE.from_checkpoint(path).to('cuda').eval()
 binding={'extra_plan':digest(plan_bytes),'code':CODE_SHA,'panel':manifest['dataset_id'],'manifest_sha':digest(manifest_bytes),'controls':digest(control_bytes),'matching':digest(matching_bytes),'checkpoints':checkpoint}
 torch.manual_seed(20261217);torch.backends.cuda.matmul.allow_tf32=False
 backend=Backend.load(str(Path('/models/qwen2vl7b')/REV),REV,'cuda','bfloat16',[6],4,448)
 start=time.perf_counter();reports=[]
 for group in manifest['groups']:
  if panel=='pilot' and time.perf_counter()-total_start>1200:raise TimeoutError('Pilot 20 minute budget exceeded')
  items=[x for x in plan['items'] if x['color']==group['concept']]
  if not items:continue
  target=OUT/'p1_extra'/panel/(group['group_id']+'.json');target.parent.mkdir(parents=True,exist_ok=True)
  if target.exists():
   previous=json.loads(target.read_text());assert previous['binding']==binding and len(previous['conditions'])==2*len(items)+3
   reports.append({'group':group['group_id'],'resumed':True});continue
  scene=next(x for x in group['scenes'] if x['variant']=='base');p=OUT/scene['image'];assert digest(p.read_bytes())==scene['image_sha256']
  image=Image.open(io.BytesIO(p.read_bytes())).convert('RGB');side=group['edited_side'];c=group['concept'];r=matching['summary'][c]['matched_norm_r']['insert']
  inputs=[]
  for kind,ss in [('color',side),('color',1-side),('shape',side)]:
   question=(f'What color is the object on the {("left","right")[ss]}?' if kind=='color' else f'What shape is on the {("left","right")[ss]}?')+' Answer with one word.'
   inputs.append((kind,ss,backend.prepare(image,[question])))
  grid=inputs[0][2]['image_grid_thw'][0].detach().cpu().tolist()
  geometry=visual_geometry(grid,int(backend.model.config.vision_config.spatial_merge_size),448,scene['objects'],group['radius'])
  coverage=geometry['merged_coverage'];assert coverage.shape==(2,256)
  for _,_,inp in inputs:assert int((inp['input_ids']==backend.model.config.image_token_id).sum())==256
  mask=coverage[side]>=.5;assert mask.any()
  def score(edit=None):
   result=[]
   for kind,ss,inp in inputs:
    def call():return backend.score(inp,list(COLORS) if kind=='color' else list(SHAPES))
    if edit is None:sc=call()
    else:
     with image_token_edit(backend.model,6,edit,backend.model.config.image_token_id),torch.no_grad():sc=call()
    lp=dict(zip(sc['candidates'],sc['log_probs']));read=c if len(result)==0 else scene['objects'][ss][kind]
    assert all(np.isfinite(v) for v in lp.values())
    result.append({'log_probs':lp,'prediction':sc['prediction'],'token_ids':sc['token_ids'],'margin':color_margin(lp,read)})
   return result
  specs=[('baseline',None,None),('identity',EditSpec('identity',mask),None)]
  first=matching['per_seed']['1']['colors'][c]['feature']
  v=saes[1].W_dec[:,first].detach().float().cpu().numpy();v=v/np.linalg.norm(v)
  specs.append(('anchor_s1_k1',EditSpec('direction',mask,norm=r,direction=v),None))
  for item in items:
   for kind,key in [('extra','feature'),('nontarget','nontarget')]:
    feature=item[key];seed=item['seed'];v=saes[seed].W_dec[:,feature].detach().float().cpu().numpy();v=v/np.linalg.norm(v)
    specs.append((f'{kind}_s{seed}_f{item["feature"]}',EditSpec('direction',mask,norm=r,direction=v),None))
  assert len(specs)==2*len(items)+3 and len({x[0] for x in specs})==len(specs)
  records=[];baseline=None;torch.cuda.reset_peak_memory_stats()
  for label,spec,s in specs:
   detail={};edit=None
   if spec is not None:
    underlying=build_edit(spec,saes[s] if s else None)
    def edit(h):
     delta=underlying(h)
     assert tuple(h.shape)==(256,3584) and torch.isfinite(delta).all()
     mt=torch.as_tensor(mask,device=h.device);assert torch.count_nonzero(delta[~mt])==0
     if spec.kind=='direction':
      assert torch.allclose(delta[mt].norm(dim=-1),torch.full((int(mask.sum()),),r,device=h.device),atol=1e-4,rtol=1e-4)
      assert abs(float(delta.norm())-r*np.sqrt(mask.sum()))<1e-3
     if not detail:
      actual=(h.float()+delta).to(h.dtype).float()-h.float()
      detail.update(requested_norm=delta.norm(dim=-1).tolist(),bf16_norm=actual.norm(dim=-1).tolist(),positions=np.flatnonzero(mask).tolist())
      if label.startswith('bridge'):detail['projection_sign']=torch.sign((delta*saes[s].W_dec[:,spec.feature].float()).sum(-1)).tolist();detail['negative_tokens']=sum(v<0 for v,on in zip(detail['projection_sign'],mask) if on);detail['zero_tokens']=sum(v==0 for v,on in zip(detail['projection_sign'],mask) if on)
     return delta
   t=time.perf_counter();sc=score(edit)
   if label=='baseline':baseline=sc
   if label=='identity':assert sc==baseline
   records.append({'condition':label,'scores':sc,'effect':[a['margin']-b['margin'] for a,b in zip(sc,baseline)],'edit':detail,'seconds':time.perf_counter()-t})
  qa=True
  post=score() if qa else None
  if qa:assert post==baseline,'Hook leaked or baseline changed'
  old_result=json.loads((OUT/'p1/formal'/(group['group_id']+'.json')).read_text())
  assert old_result['image_sha']==scene['image_sha256'] and old_result['binding']['panel']==manifest['dataset_id']
  old_rows={q['condition']:q for q in old_result['conditions']}
  comparisons={}
  for new_name,old_name in [('baseline','baseline'),('anchor_s1_k1','main_s1_k1')]:
   new_scores=next(q['scores'] for q in records if q['condition']==new_name)
   diffs=[abs(new_scores[j]['log_probs'][k]-old_rows[old_name]['scores'][j]['log_probs'][k]) for j in range(3) for k in new_scores[j]['log_probs']]
   comparisons[new_name]={'max_logprob_difference':max(diffs),'margins':[new_scores[j]['margin']-old_rows[old_name]['scores'][j]['margin'] for j in range(3)]}
  assert max(q['max_logprob_difference'] for q in comparisons.values())<.01,'Cross-run anchor drift exceeds .01 logprob'
  payload={'cross_run':comparisons,'items':items,'old_record_sha':digest((OUT/'p1/formal'/(group['group_id']+'.json')).read_bytes()),'binding':binding,'group':group,'image_sha':scene['image_sha256'],'coverage':coverage.tolist(),'conditions':records,'post_baseline':post,'peak_gib':torch.cuda.max_memory_allocated()/2**30}
  text=json.dumps(payload,allow_nan=False);temporary=target.with_suffix('.pending')
  with temporary.open('x') as f:f.write(text);f.flush();os.fsync(f.fileno())
  assert not target.exists();temporary.rename(target)
  output.commit();reports.append({'group':group['group_id'],'concept':c,'seconds':sum(x['seconds'] for x in records)})
  if len(reports)%5==0:print(json.dumps({'completed':len(reports),'elapsed':time.perf_counter()-total_start}),flush=True)
 return {'panel':panel,'color':color,'groups':reports,'seconds':time.perf_counter()-total_start,'gpu':torch.cuda.get_device_name(),'binding':binding}
# Explicit SDK launcher only. Import never starts a task.
