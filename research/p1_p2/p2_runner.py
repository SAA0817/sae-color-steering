"""P2 fixed-rank mask x direction protocol. Import does not launch Modal."""
import hashlib,json,os,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
CODE_SHA=hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
MATCH_SHA='9f637df937e188e3c2d05e59c3fc8f9abc2a955eb432065f564891f4de9dee13'

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def condition_plan():
    plan=[{'name':'baseline','kind':'baseline'}, {'name':'identity','kind':'identity'}]
    plan += [{'name':f'recon_s{s}','kind':'recon','seed':s} for s in (1,2,3)]
    for a in range(3):
        for b in range(3):
            plan.append({'name':f'main_a{a+1}_b{b+1}','kind':'main','row':a,'column':b})
            plan.append({'name':f'random_a{a+1}_j{b}','kind':'random','row':a,'column':b})
            plan.append({'name':f'nontarget_a{a+1}_b{b+1}','kind':'nontarget','row':a,'column':b})
        plan.append({'name':f'raw_a{a+1}','kind':'raw','row':a})
    assert len(plan)==35 and len({p['name'] for p in plan})==35
    return plan

def frozen_masks(codes,object_support):
    masks=np.asarray(codes)>0
    assert masks.shape==(3,len(object_support))
    return masks & np.asarray(object_support,bool)[None,:]

def direction_delta(mask,direction,r):
    direction=np.asarray(direction,float);direction=direction/np.linalg.norm(direction)
    return -float(r)*np.asarray(mask,bool)[:,None]*direction[None,:]

REV='eed13092ef92e448dd6875b2a00151bd3f7db0ac'
def run_panel(panel='pilot'):
    import torch
    from PIL import Image
    from experiments.sae_analysis.sae import TopKSAE
    from experiments.visual_binding.model import Backend,visual_geometry
    from experiments.visual_binding.dataset import COLORS,SHAPES
    from fpsae.intervene import EditSpec,build_edit,image_token_edit,color_margin
    assert panel in ('pilot','formal')
    start=time.perf_counter();stages={}
    def mark(label):
        stages[label]=time.perf_counter()-start
        print(json.dumps({'stage':label,'elapsed':stages[label]}),flush=True)
    old=Path('/source/qwen2vl7b_seed20261115_g200_L6');out=Path('/output')
    manifest_path=out/panel/'manifest.json';manifest=json.loads(manifest_path.read_text())
    controls_path=out/'controls.json';controls=json.loads(controls_path.read_text())
    summary=json.loads((out/'summary.json').read_text())
    matching_path=old/'matching/matching.json';matching=json.loads(matching_path.read_text())
    assert sha(matching_path)==MATCH_SHA==controls['matching_sha256']
    assert manifest['dataset_id']==summary['panels'][panel]['dataset_id']
    assert len(manifest['groups'])==(12 if panel=='pilot' else 240)
    saes={};checkpoint_hashes={}
    for s in (1,2,3):
        path=old/'saes'/f'sae_L6_w4096_k32_seed{s}'/'sae.pt'
        checkpoint_hashes[str(s)]=sha(path)
        assert checkpoint_hashes[str(s)]==matching['sae_sha256'][str(s)]
        saes[s]=TopKSAE.from_checkpoint(path).to('cuda').eval()
    binding={'code':CODE_SHA,'panel':manifest['dataset_id'],'manifest_sha':sha(manifest_path),'controls':sha(controls_path),'matching':MATCH_SHA,'checkpoints':checkpoint_hashes}
    torch.manual_seed(20261217);torch.backends.cuda.matmul.allow_tf32=False
    backend=Backend.load(str(Path('/models/qwen2vl7b')/REV),REV,'cuda','bfloat16',[6],4,448)
    model=backend.model;image_id=model.config.image_token_id
    mark('model_ready');reports=[]
    for group in manifest['groups']:
        if panel=='pilot' and time.perf_counter()-start>1200:
            raise TimeoutError('Pilot 20 minute budget exceeded')
        target=out/'p2'/panel/(group['group_id']+'.json');target.parent.mkdir(parents=True,exist_ok=True)
        if target.exists():
            previous=json.loads(target.read_text());assert previous['binding']==binding and len(previous['conditions'])==35
            reports.append({'group':group['group_id'],'resumed':True});continue
        group_start=time.perf_counter();torch.cuda.reset_peak_memory_stats()
        scene=next(s for s in group['scenes'] if s['variant']=='target_recolor')
        path=out/scene['image'];assert sha(path)==scene['image_sha256']
        with Image.open(path) as im:image=im.convert('RGB')
        side=group['edited_side'];concept=group['concept'];r=matching['summary'][concept]['matched_norm_r']['remove']
        inputs=[]
        for kind,ss in [('color',side),('color',1-side),('shape',side)]:
            position=('left','right')[ss]
            question=(f'What color is the object on the {position}?' if kind=='color' else f'What shape is on the {position}?')+' Answer with one word.'
            inputs.append((kind,ss,backend.prepare(image,[question])))
        grid=inputs[0][2]['image_grid_thw'][0].detach().cpu().tolist()
        geometry=visual_geometry(grid,int(model.config.vision_config.spatial_merge_size),448,scene['objects'],group['radius'])
        coverage=geometry['merged_coverage'];assert coverage.shape==(2,256)
        O=coverage[side]>=.5;assert O.any()
        for _,_,inp in inputs:assert int((inp['input_ids']==image_id).sum())==256
        features=[matching['per_seed'][str(s)]['colors'][concept]['feature'] for s in (1,2,3)]
        nontargets=[]
        for s in (1,2,3):
            row=controls['controls'][str(s)][concept][0]
            assert row['feature']==features[s-1] and row['nontarget'] is not None
            nontargets.append(row['nontarget'])
        def encode_masks(h):
            with torch.no_grad():
                values=np.stack([saes[s].encode_raw(h.float())[:,features[s-1]].detach().cpu().numpy() for s in (1,2,3)])
            return frozen_masks(values,O)
        captured={}
        def capture(h):
            if not captured:captured['masks']=encode_masks(h)
            return torch.zeros_like(h,dtype=torch.float32)
        with image_token_edit(model,6,capture,image_id),torch.no_grad():
            backend.score(inputs[0][2],list(COLORS))
        M=captured['masks'];assert M.shape==(3,256)
        directions=[];nt_directions=[]
        for s in (1,2,3):
            for feature,destination in [(features[s-1],directions),(nontargets[s-1],nt_directions)]:
                v=saes[s].W_dec[:,feature].detach().float().cpu().numpy();destination.append(v/np.linalg.norm(v))
        random=[]
        for j in range(3):
            rng=np.random.default_rng([20261217,list(COLORS).index(concept),j]);v=rng.standard_normal(3584);random.append(v/np.linalg.norm(v))
        raw=np.asarray(controls['raw_unit_directions'][concept]);raw=raw/np.linalg.norm(raw)
        natural_mask_checks=[]
        def score(edit=None,label='baseline'):
            result=[]
            for question_index,(kind,ss,inp) in enumerate(inputs):
                forward_index=0
                def wrapped(h):
                    nonlocal forward_index
                    if panel=='pilot':
                        natural=encode_masks(h)
                        natural_mask_checks.append({'condition':label,'question':question_index,'forward':forward_index,'xor_counts':np.logical_xor(natural,M).sum(1).tolist(),'natural_counts':natural.sum(1).tolist()})
                    forward_index+=1
                    return edit(h) if edit is not None else torch.zeros_like(h,dtype=torch.float32)
                with image_token_edit(model,6,wrapped,image_id),torch.no_grad():
                    scored=backend.score(inp,list(COLORS) if kind=='color' else list(SHAPES))
                lp=dict(zip(scored['candidates'],scored['log_probs']));assert all(np.isfinite(v) for v in lp.values())
                answer=concept if question_index==0 else scene['objects'][ss][kind]
                result.append({'log_probs':lp,'prediction':scored['prediction'],'token_ids':scored['token_ids'],'margin':color_margin(lp,answer)})
            return result
        records=[];baseline=None
        for condition in condition_plan():
            name=condition['name'];kind=condition['kind'];detail={};support=O;underlying=None
            if kind=='identity':underlying=build_edit(EditSpec('identity',O))
            elif kind=='recon':underlying=build_edit(EditSpec('recon',O),saes[condition['seed']])
            elif kind in ('main','random','nontarget','raw'):
                support=M[condition['row']]
                direction={'main':directions,'random':random,'nontarget':nt_directions}.get(kind)
                vector=raw if kind=='raw' else direction[condition['column']]
                delta=direction_delta(support,vector,r)
                def underlying(h,delta=delta):return torch.as_tensor(delta,dtype=torch.float32,device=h.device)
            edit=None
            if underlying is not None:
                def edit(h):
                    delta=underlying(h);assert tuple(delta.shape)==(256,3584) and torch.isfinite(delta).all()
                    mask=torch.as_tensor(support,device=h.device);assert torch.count_nonzero(delta[~mask])==0
                    norms=delta.norm(dim=-1)
                    if kind in ('main','random','nontarget','raw'):
                        assert torch.allclose(norms[mask],torch.full((int(support.sum()),),r,device=h.device),atol=1e-4,rtol=1e-4)
                    if not detail:
                        actual=(h.float()+delta).to(h.dtype).float()-h.float()
                        detail.update(requested_norm=norms.detach().cpu().tolist(),bf16_norm=actual.norm(dim=-1).detach().cpu().tolist(),positions=np.flatnonzero(support).tolist(),empty=not support.any())
                    return delta
            before=time.perf_counter();scores=score(edit,name)
            if kind=='baseline':baseline=scores
            if kind=='identity':assert scores==baseline
            records.append({'condition':condition,'scores':scores,'Y':[b['margin']-s['margin'] for b,s in zip(baseline,scores)],'edit':detail,'seconds':time.perf_counter()-before})
        diagonal_qa=[]
        if panel=='pilot':
            for s in (1,2,3):
                old_edit=build_edit(EditSpec('remove',O,feature=features[s-1],norm=r),saes[s])
                scored=score(old_edit,f'diagonal_qa_s{s}')
                planned=next(x['scores'] for x in records if x['condition']['name']==f'main_a{s}_b{s}')
                differences=[abs(a['margin']-b['margin']) for a,b in zip(scored,planned)]
                diagonal_qa.append({'seed':s,'scores':scored,'max_margin_difference':max(differences)})
                # Frozen and natural masks must agree on every target-color scoring pass.
            assert all(max(x['xor_counts'])==0 for x in natural_mask_checks if x['question']==0),'Target scoring natural mask differs'
        # Truly unhooked baseline validates all hook handles were removed.
        unhooked=[]
        for j,(kind,ss,inp) in enumerate(inputs):
            sc=backend.score(inp,list(COLORS) if kind=='color' else list(SHAPES));lp=dict(zip(sc['candidates'],sc['log_probs']))
            answer=concept if j==0 else scene['objects'][ss][kind]
            unhooked.append({'log_probs':lp,'prediction':sc['prediction'],'token_ids':sc['token_ids'],'margin':color_margin(lp,answer)})
        assert unhooked==baseline
        payload={'binding':binding,'group':group,'image_sha':scene['image_sha256'],'input_grid':grid,'candidate_features':features,'nontarget_features':nontargets,'coverage':coverage.tolist(),'object_positions':np.flatnonzero(O).tolist(),'frozen_positions':[np.flatnonzero(m).tolist() for m in M],'conditions':records,'diagonal_qa':diagonal_qa,'natural_mask_checks':natural_mask_checks,'post_baseline':unhooked,'peak_gib':torch.cuda.max_memory_allocated()/2**30,'seconds':time.perf_counter()-group_start}
        pending=target.with_suffix('.pending');text=json.dumps(payload,allow_nan=False)
        with pending.open('x') as f:f.write(text);f.flush();os.fsync(f.fileno())
        assert not target.exists();pending.rename(target);output.commit()
        reports.append({'group':group['group_id'],'seconds':payload['seconds']});mark(group['group_id'])
    return {'panel':panel,'groups':reports,'seconds':time.perf_counter()-start,'gpu':torch.cuda.get_device_name(),'stages':stages,'binding':binding}
