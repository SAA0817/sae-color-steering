"""Conditional equal-count execution. No Modal imports or launch side effects."""
import hashlib,json,os,time
from pathlib import Path
import numpy as np
CODE_SHA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
P2_SHA='e79113623536990ad6c5f2c178cc015a7f000cbd57227c1a4265f9dcb528f7de'
def check(ok,msg):
    if not ok:raise ValueError(msg)
def sha(path):return hashlib.sha256(Path(path).read_bytes()).hexdigest()
def validate_group_plan(plan,source,manifest_group,index):
    check(plan['group_id']==manifest_group['group_id'] and plan['manifest_index']==index,'Manifest index')
    check(source['group']==manifest_group and source['frozen_positions']==plan['original_positions'],'Source group/masks')
    check(len({c['id'] for c in plan['new_calculations']})==len(plan['new_calculations']),'Duplicate calculations')
    for c in plan['new_calculations']:
        check(c['column'] in (0,1,2) and c['positions']==sorted(set(c['positions'])),'Calculation metadata')
        check(len(c['positions'])==plan['n_min'] and plan['n_min']>0,'Nonempty equal-count support')
        check(any(set(c['positions'])<=set(m) for m in source['frozen_positions']),'Subset support')
    check(plan['extra_check_conditions']==(2 if plan['new_calculations'] else 0),'QA count')
def maximum_score_difference(a,b):
    check(len(a)==len(b)==3,'Three questions')
    check(all(list(x['log_probs'])==list(y['log_probs']) for x,y in zip(a,b)),'Candidate order')
    values=[abs(x['log_probs'][k]-y['log_probs'][k]) for x,y in zip(a,b) for k in x['log_probs']]
    check(all(np.isfinite(v) for v in values),'Finite scores')
    return max(values)
def require_anchor(a,b):
    difference=maximum_score_difference(a,b);check(difference<=.01,'Cross-run anchor drift');return difference

def execute(output_volume,expected_plan_sha,plan_path='/opt/src/p2_equal_plan.json'):
    """Called only by separately authorized wrapper, passing its mounted output handle."""
    import torch
    from PIL import Image
    from experiments.sae_analysis.sae import TopKSAE
    from experiments.visual_binding.model import Backend,visual_geometry
    from experiments.visual_binding.dataset import COLORS,SHAPES
    from fpsae.intervene import image_token_edit,color_margin
    import p2_runner
    check(p2_runner.CODE_SHA==P2_SHA,'P2 implementation revision')
    path=Path(plan_path);check(sha(path)==expected_plan_sha,'Plan hash');plan=json.loads(path.read_text())
    out=Path('/output');old=Path('/source/qwen2vl7b_seed20261115_g200_L6')
    manifest_path=out/'formal/manifest.json';manifest=json.loads(manifest_path.read_text());check(sha(manifest_path)==plan['input_sha256']['formal_manifest.json'],'Manifest hash')
    matching_path=old/'matching/matching.json';matching=json.loads(matching_path.read_text());check(sha(matching_path)=='9f637df937e188e3c2d05e59c3fc8f9abc2a955eb432065f564891f4de9dee13','Matching hash')
    controls_path=out/'controls.json';check(sha(controls_path)=='30a02001616252e5fcb4e3203b9fb569d946152858c49a128223b5e044536b5c','Control hash')
    sources={};group_lookup={g['group_id']:(i,g) for i,g in enumerate(manifest['groups'])}
    for gp in plan['group_plan']:
        sp=out/'p2/formal'/(gp['group_id']+'.json');check(sha(sp)==gp['source_sha256'],'P2 source hash');source=json.loads(sp.read_text());index,g=group_lookup[gp['group_id']];validate_group_plan(gp,source,g,index);sources[gp['group_id']]=source
    start=time.perf_counter();saes={}
    for s in (1,2,3):
        p=old/'saes'/f'sae_L6_w4096_k32_seed{s}'/'sae.pt';check(sha(p)==matching['sae_sha256'][str(s)],'Checkpoint');saes[s]=TopKSAE.from_checkpoint(p).to('cuda').eval()
    torch.manual_seed(20261217);torch.backends.cuda.matmul.allow_tf32=False
    backend=Backend.load(str(Path('/models/qwen2vl7b')/p2_runner.REV),p2_runner.REV,'cuda','bfloat16',[6],4,448)
    model=backend.model;image_id=model.config.image_token_id;reports=[]
    for gp in plan['group_plan']:
        if not gp['new_calculations']:continue
        gid=gp['group_id'];source=sources[gid];g=source['group'];c=g['concept'];side=g['edited_side'];r=matching['summary'][c]['matched_norm_r']['remove'];features=source['candidate_features']
        binding={'code':CODE_SHA,'p2_code':P2_SHA,'plan':expected_plan_sha,'source_sha':gp['source_sha256'],'manifest':sha(manifest_path),'controls':sha(controls_path),'checkpoints':matching['sae_sha256']}
        target=out/'p2_equal/formal'/(gid+'.json');target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            prev=json.loads(target.read_text());check(prev['binding']==binding and len(prev['new_conditions'])==len(gp['new_calculations']),'Existing output binding');reports.append({'group':gid,'resumed':True});continue
        group_start=time.perf_counter();torch.cuda.reset_peak_memory_stats();scene=next(s for s in g['scenes'] if s['variant']=='target_recolor');image_path=out/scene['image'];check(sha(image_path)==scene['image_sha256'],'Image hash')
        with Image.open(image_path) as im:image=im.convert('RGB')
        inputs=[]
        for kind,ss in [('color',side),('color',1-side),('shape',side)]:
            position=('left','right')[ss];q=(f'What color is the object on the {position}?' if kind=='color' else f'What shape is on the {position}?')+' Answer with one word.';inputs.append((kind,ss,backend.prepare(image,[q])))
        grid=inputs[0][2]['image_grid_thw'][0].detach().cpu().tolist();geo=visual_geometry(grid,int(model.config.vision_config.spatial_merge_size),448,scene['objects'],g['radius']);O=geo['merged_coverage'][side]>=.5
        check(np.flatnonzero(O).tolist()==source['object_positions'],'Object geometry drift')
        captured={}
        def capture(h):
            if not captured:
                z=np.stack([saes[s].encode_raw(h.float())[:,features[s-1]].detach().cpu().numpy() for s in (1,2,3)])
                captured['M']=p2_runner.frozen_masks(z,O)
            return torch.zeros_like(h,dtype=torch.float32)
        with image_token_edit(model,6,capture,image_id),torch.no_grad():backend.score(inputs[0][2],list(COLORS))
        check([np.flatnonzero(m).tolist() for m in captured['M']]==source['frozen_positions'],'Activation support drift')
        directions=[]
        for s in (1,2,3):
            v=saes[s].W_dec[:,features[s-1]].detach().float().cpu().numpy();directions.append(v/np.linalg.norm(v))
        def score(edit=None):
            result=[]
            for j,(kind,ss,inp) in enumerate(inputs):
                if edit is None:sc=backend.score(inp,list(COLORS) if kind=='color' else list(SHAPES))
                else:
                    with image_token_edit(model,6,edit,image_id),torch.no_grad():sc=backend.score(inp,list(COLORS) if kind=='color' else list(SHAPES))
                lp=dict(zip(sc['candidates'],sc['log_probs']));answer=c if j==0 else scene['objects'][ss][kind];check(all(np.isfinite(v) for v in lp.values()),'Finite readout')
                result.append({'log_probs':lp,'prediction':sc['prediction'],'token_ids':sc['token_ids'],'margin':color_margin(lp,answer)})
            return result
        oldrows={q['condition']['name']:q for q in source['conditions']};baseline=score();baseline_difference=require_anchor(baseline,oldrows['baseline']['scores']);qa_start=time.perf_counter()
        anchor=gp['anchor'];anchor_mask=np.zeros(256,bool);anchor_mask[source['frozen_positions'][anchor['row']]]=True
        anchor_delta=torch.as_tensor(p2_runner.direction_delta(anchor_mask,directions[anchor['column']],r),dtype=torch.float32,device='cuda')
        anchor_scores=score(lambda h:anchor_delta);anchor_difference=require_anchor(anchor_scores,oldrows[f'main_a{anchor["row"]+1}_b{anchor["column"]+1}']['scores'])
        records=[]
        for calc in gp['new_calculations']:
            support=np.zeros(256,bool);support[calc['positions']]=True
            delta=torch.as_tensor(p2_runner.direction_delta(support,directions[calc['column']],r),dtype=torch.float32,device='cuda');detail={};mt=torch.as_tensor(support,device='cuda')
            def edit(h):
                check(tuple(h.shape)==(256,3584) and bool(torch.isfinite(delta).all()),'Edit shape/finite')
                check(bool(torch.count_nonzero(delta[~mt])==0),'Outside support')
                check(bool(torch.allclose(delta[mt].norm(dim=-1),torch.full((int(support.sum()),),r,device='cuda'),atol=1e-4,rtol=1e-4)),'Token norm')
                if not detail:
                    actual=(h.float()+delta).to(h.dtype).float()-h.float();detail.update(requested_norm=delta.norm(dim=-1).cpu().tolist(),bf16_norm=actual.norm(dim=-1).cpu().tolist())
                return delta
            t=time.perf_counter();scores=score(edit);records.append({'calculation':calc,'scores':scores,'Y':[a['margin']-b['margin'] for a,b in zip(oldrows['baseline']['scores'],scores)],'edit':detail,'seconds':time.perf_counter()-t})
        post=score();post_difference=require_anchor(post,baseline)
        payload={'binding':binding,'group_id':gid,'manifest_index':gp['manifest_index'],'new_conditions':records,'baseline':baseline,'anchor_scores':anchor_scores,'baseline_difference':baseline_difference,'anchor_difference':anchor_difference,'post_baseline':post,'post_difference':post_difference,'peak_gib':torch.cuda.max_memory_allocated()/2**30,'seconds':time.perf_counter()-group_start,'qa_note':'Two planned cross-run conditions plus separate activation capture and unhooked post-baseline QA.'}
        text=json.dumps(payload,allow_nan=False);json.loads(text);pending=target.with_suffix('.pending')
        with pending.open('x') as f:f.write(text);f.flush();os.fsync(f.fileno())
        check(not target.exists(),'Concurrent output');pending.rename(target);output_volume.commit();reports.append({'group':gid,'seconds':payload['seconds']});print(json.dumps(reports[-1]),flush=True)
    return {'groups':reports,'seconds':time.perf_counter()-start,'gpu':torch.cuda.get_device_name(),'plan_sha':expected_plan_sha}