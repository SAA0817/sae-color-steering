"""P2 analysis. Complete-data audit precedes any output creation."""
import argparse,collections,csv,hashlib,json,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
COLORS=['red','blue','green','yellow','purple','orange'];SHAPES=['circle','square','triangle','pentagon','hexagon','star']
BOOT_SEED=2026121701
EXPECTED={'P2_RUN_PLAN_zh.md':'e279818d827fd81cf1ed07f95aa9986e5f4f1c76e108314ed7f5939cde686130','p2_runner.py':'e79113623536990ad6c5f2c178cc015a7f000cbd57227c1a4265f9dcb528f7de','formal_manifest.json':'c731eee2aad7c97f21ce0d833c2518b6c213c8c9cd7407c7afbc9f717987002a','controls.json':'30a02001616252e5fcb4e3203b9fb569d946152858c49a128223b5e044536b5c','p1/groups.json':'d6ddd2d0482550916fa1acad2a0598203323c07d6caa3db4499c220488565e0d'}
def check(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'),parse_constant=lambda x:(_ for _ in ()).throw(ValueError(x)))
def margin(lp,c):
    a=np.array([v for k,v in lp.items() if k!=c]);m=a.max();return float(lp[c]-m-np.log(np.exp(a-m).sum()))
def normalized(lp):
    a=np.asarray(list(lp.values()),float);a=np.exp(a-a.max());return a/a.sum()
def js(p,q):
    p=np.asarray(p);q=np.asarray(q);m=(p+q)/2
    return float(.5*np.sum(p*np.log(p/m))+.5*np.sum(q*np.log(q/m)))
def metrics(y):
    y=np.asarray(y,float);check(y.shape[-2:]==(3,3),'Matrix shape')
    cm=np.mean(np.stack([abs(y[...,a,:]-y[...,b,:]) for a,b in [(0,1),(0,2),(1,2)]],axis=-2),axis=(-2,-1))
    cd=np.mean(np.stack([abs(y[...,:,a]-y[...,:,b]) for a,b in [(0,1),(0,2),(1,2)]],axis=-2),axis=(-2,-1))
    residual=y-y.mean(-1,keepdims=True)-y.mean(-2,keepdims=True)+y.mean(axis=(-2,-1),keepdims=True)
    return cm,cd,cm-cd,np.sqrt((residual**2).mean(axis=(-2,-1)))
def paths(y,a,b):
    mask=((y[a,a]-y[b,a])+(y[a,b]-y[b,b]))/2
    direction=((y[a,a]-y[a,b])+(y[b,a]-y[b,b]))/2
    check(abs(mask+direction-y[a,a]+y[b,b])<1e-9,'Path identity')
    return {'mask':float(mask),'direction':float(direction),'diagonal_difference':float(y[a,a]-y[b,b])}
def bootstrap(values,reps=10000,seed=BOOT_SEED):
    rng=np.random.default_rng(seed);draw=np.zeros(reps)
    for v in values:
        v=np.asarray(v,float);check(len(v)>0,'Empty bootstrap cell');draw+=v[rng.integers(len(v),size=(reps,len(v)))].mean(1)/len(values)
    return {'estimate':float(np.mean([np.mean(v) for v in values])),'ci97_5':np.quantile(draw,[.0125,.9875]).tolist(),'replicates':reps,'seed':seed}
def names():
    result={'baseline','identity',*[f'recon_s{s}' for s in (1,2,3)]}
    for a in (1,2,3):
        result.add(f'raw_a{a}')
        for b in (1,2,3):result.update([f'main_a{a}_b{b}',f'nontarget_a{a}_b{b}',f'random_a{a}_j{b-1}'])
    return result

def validate_record(d,expected_binding,expected_group):
    """Single-record technical validation, reusable by mutation tests."""
    check(d['binding']==expected_binding and d['group']==expected_group,'Binding/group')
    c=d['group']['concept'];side=d['group']['edited_side'];scene=next(s for s in d['group']['scenes'] if s['variant']=='target_recolor')
    check(d['input_grid']==[1,32,32],'Grid')
    O=d['object_positions'];check(len(O)>0 and len(set(O))==len(O),'Object support')
    check(len(d['frozen_positions'])==3,'Three masks')
    check(all(len(set(m))==len(m) and set(m)<=set(O) for m in d['frozen_positions']),'Frozen support')
    check(len(d['conditions'])==35 and {r['condition']['name'] for r in d['conditions']}==names(),'Condition completeness')
    rows={r['condition']['name']:r for r in d['conditions']};base=rows['baseline']['scores']
    for name,row in rows.items():
        con=row['condition'];expected={'name':name}
        if name in ('baseline','identity'):expected['kind']=name
        elif name.startswith('recon'):expected.update(kind='recon',seed=int(name[-1]))
        else:
            bits=name.split('_');expected.update(kind=bits[0],row=int(bits[1][1:])-1)
            if expected['kind']!='raw':expected['column']=int(bits[2][1:])-(0 if expected['kind']=='random' else 1)
        check(con==expected,'Condition metadata mismatch')
        check(len(row['scores'])==3 and len(row['Y'])==3,'Readouts')
        for j,score in enumerate(row['scores']):
            check(score['token_ids']==base[j]['token_ids'],'Token identity')
            lp=score['log_probs'];check(list(lp)==(COLORS if j<2 else SHAPES),'Candidate order')
            answer=c if j==0 else scene['objects'][1-side]['color'] if j==1 else scene['objects'][side]['shape']
            check(abs(margin(lp,answer)-score['margin'])<1e-7,'Margin independent check')
            check(abs(base[j]['margin']-score['margin']-row['Y'][j])<1e-7,'Y independent check')
        if name=='baseline':continue
        support=d['frozen_positions'][con['row']] if 'row' in con else O
        edit=row['edit'];check(edit['positions']==support,'Position mismatch')
        check(edit['empty']==(len(support)==0),'Empty marker')
        if name=='identity':check(not any(edit['requested_norm']) and not any(edit['bf16_norm']),'Zero identity')
    check(rows['identity']['scores']==base==d['post_baseline'],'Baseline path')

def audit(folder,root=ROOT):
    for p,h in EXPECTED.items():check(sha(root/p)==h,'Input hash '+p)
    frozen_path=root.parent/'sae-seed-consistency/frozen/matching.json';check(sha(frozen_path)=='9f637df937e188e3c2d05e59c3fc8f9abc2a955eb432065f564891f4de9dee13','Matching hash')
    frozen=load(frozen_path);manifest=load(root/'formal_manifest.json');controls=load(root/'controls.json');groups={g['group_id']:g for g in manifest['groups']}
    p1hash={g['group_id']:g['sha256'] for g in load(root/'p1/groups.json')};files=list(Path(folder).glob('*.json'));check(len(files)==240,'P2 group count')
    binding={'code':EXPECTED['p2_runner.py'],'panel':manifest['dataset_id'],'manifest_sha':EXPECTED['formal_manifest.json'],'controls':EXPECTED['controls.json'],'matching':sha(frozen_path),'checkpoints':frozen['sae_sha256']}
    seen=set();records=[]
    for file in sorted(files):
        d=load(file);gid=d['group']['group_id'];check(gid in groups and gid not in seen,'Group identity');seen.add(gid);check(d['group']==groups[gid] and d['binding']==binding,'Binding')
        validate_record(d,binding,groups[gid])
        g=d['group'];c=g['concept'];side=g['edited_side'];scene=next(s for s in g['scenes'] if s['variant']=='target_recolor');check(d['image_sha']==scene['image_sha256'],'Image hash')
        check(d['input_grid']==[1,32,32],'Input grid');cov=np.asarray(d['coverage']);check(cov.shape==(2,256) and np.isfinite(cov).all() and ((cov>=0)&(cov<=1)).all(),'Coverage')
        O=cov[side]>=.5;check(d['object_positions']==np.flatnonzero(O).tolist(),'Object mask');M=np.zeros((3,256),bool)
        for a,pos in enumerate(d['frozen_positions']):M[a,pos]=True;check(set(pos)<=set(d['object_positions']) and len(pos)==len(set(pos)),'Frozen positions')
        features=[frozen['per_seed'][str(s)]['colors'][c]['feature'] for s in (1,2,3)];check(d['candidate_features']==features,'Feature identity')
        check(d['nontarget_features']==[controls['controls'][str(s)][c][0]['nontarget'] for s in (1,2,3)],'Control identity')
        rows={r['condition']['name']:r for r in d['conditions']};check(len(d['conditions'])==35 and set(rows)==names(),'35 conditions')
        base=rows['baseline']['scores'];check(rows['identity']['scores']==base==d['post_baseline'],'Identity/post')
        r=frozen['summary'][c]['matched_norm_r']['remove'];comparisons={};ratios=[]
        for name,row in rows.items():
            condition=row['condition'];check(len(row['scores'])==3 and len(row['Y'])==3,'Readout count')
            for j,s in enumerate(row['scores']):
                lp=s['log_probs'];check(list(lp)==(COLORS if j<2 else SHAPES) and all(np.isfinite(v) for v in lp.values()),'Candidate values')
                answer=c if j==0 else scene['objects'][1-side]['color'] if j==1 else scene['objects'][side]['shape']
                check(abs(margin(lp,answer)-s['margin'])<1e-7 and s['prediction']==max(lp,key=lp.get),'Margin/prediction')
                check(abs(base[j]['margin']-s['margin']-row['Y'][j])<1e-7,'Y')
            if name=='baseline':continue
            support=M[condition['row']] if 'row' in condition else O;edit=row['edit'];n=np.asarray(edit['requested_norm']);actual=np.asarray(edit['bf16_norm'])
            check(edit['positions']==np.flatnonzero(support).tolist() and n.shape==(256,) and actual.shape==(256,) and np.isfinite(n).all() and np.isfinite(actual).all(),'Edit metadata')
            check((n[~support]==0).all() and (actual[~support]==0).all(),'Outside support')
            if 'row' in condition:
                check(np.allclose(n[support],r,atol=1e-4,rtol=1e-4),'Per-token norm');check(abs(np.linalg.norm(n)-r*np.sqrt(support.sum()))<1e-3,'Whole norm')
                if support.any():ratios.append(float(np.linalg.norm(actual)/np.linalg.norm(n)))
                else:check(row['scores']==base,'Empty edit not zero')
                # Same frozen support + same direction must give identical results.
                direction=(condition['kind'],condition.get('column'));key=(tuple(np.flatnonzero(support)),direction)
                if key in comparisons:check(comparisons[key]==row['scores'],'Same edit inconsistent')
                comparisons[key]=row['scores']
        p1path=root/'formal_json/formal'/f'{gid}.json';check(sha(p1path)==p1hash[gid],'Paired P1 SHA');p1=load(p1path);check(p1['group']==g,'Paired P1 group truth')
        records.append({'data':d,'rows':rows,'P1':p1,'mask':M,'r':r,'bf16_ratios':ratios,'sha256':sha(file)})
    check(seen==set(groups),'Complete manifest')
    return records

def analyze(records,reps=10000):
    cells={c:[] for c in COLORS};group_rows=[];condition_rows=[];semantic=[]
    for rec in records:
        d=rec['data'];g=d['group'];c=g['concept'];gid=g['group_id'];rows=rec['rows'];M=rec['mask'];n=M.sum(1)
        y=np.array([[rows[f'main_a{a}_b{b}']['Y'][0] for b in (1,2,3)] for a in (1,2,3)]);cm,cd,gg,rms=metrics(y);cells[c].append(y)
        overlaps=[]
        for a,b in [(0,1),(0,2),(1,2)]:
            union=(M[a]|M[b]).sum();overlaps.append(None if union==0 else float((M[a]&M[b]).sum()/union))
        group_rows.append({'group_id':gid,'color':c,'Y':y.tolist(),'CM':float(cm),'CD':float(cd),'G2':float(gg),'interaction_RMS':float(rms),'n':n.tolist(),'n_min':int(n.min()),'unequal_counts':bool(n.max()!=n.min()),'jaccard':overlaps,'r_sqrt_n':(rec['r']*np.sqrt(n)).tolist(),'paths':[paths(y,a,b) for a,b in [(0,1),(0,2),(1,2)]],'bf16_ratios':rec['bf16_ratios'],'sha256':rec['sha256']})
        scene=next(s for s in g['scenes'] if s['variant']=='target_recolor');side=g['edited_side'];base=rows['baseline']['scores']
        for name,row in rows.items():
            effects=row['Y'];scores=row['scores'];condition=row['condition'];kind=condition['kind']
            condition_rows.append({'group_id':gid,'color':c,'condition':name,'kind':kind,'diagonal':kind=='main' and condition['row']==condition['column'] if kind=='main' else None,'Y':effects[0],'other_abs':abs(effects[1]),'shape_abs':abs(effects[2]),'target_correct':int(scores[0]['prediction']==c),'target_changed':int(scores[0]['prediction']!=base[0]['prediction']),'other_changed':int(scores[1]['prediction']!=base[1]['prediction']),'shape_changed':int(scores[2]['prediction']!=base[2]['prediction']),'other_correct':int(scores[1]['prediction']==scene['objects'][1-side]['color']),'shape_correct':int(scores[2]['prediction']==scene['objects'][side]['shape']),'target_gap':max(v for k,v in scores[0]['log_probs'].items() if k!=c)-scores[0]['log_probs'][c],'seconds':row['seconds']})
        p1rows={q['condition']:q for q in rec['P1']['conditions']};minus=p1rows['baseline']['scores'];plus=base
        semantic.append({'group_id':gid,'color':c,'true_recolor_margin':plus[0]['margin']-minus[0]['margin'],'minus_original_correct':int(minus[0]['prediction']==g['original_color']),'plus_target_correct':int(plus[0]['prediction']==c),'other_margin_change':plus[1]['margin']-minus[1]['margin'],'other_abs_change':abs(plus[1]['margin']-minus[1]['margin']),'shape_abs_change':abs(plus[2]['margin']-minus[2]['margin']),'other_changed':int(plus[1]['prediction']!=minus[1]['prediction']),'shape_changed':int(plus[2]['prediction']!=minus[2]['prediction']),'shape_margin_change':plus[2]['margin']-minus[2]['margin'],'candidate_normalized_JS':js(normalized({k:minus[0]['log_probs'][k] for k in COLORS}),normalized({k:plus[0]['log_probs'][k] for k in COLORS})),'insert_mean':float(np.mean([p1rows[f'main_s{s}_k{k}']['effect'][0] for s in (1,2,3) for k in (1,2)])),'remove_diagonal_mean':float(np.trace(y)/3)})
    result={'overall_G2':bootstrap([metrics(np.stack(cells[c]))[2] for c in COLORS],reps),'colors':{}}
    for c in COLORS:
        a=np.stack(cells[c]);mean=a.mean(0);g=[x for x in group_rows if x['color']==c]
        result['colors'][c]={'G2_descriptive':bootstrap([metrics(a)[2]],reps),'mean_matrix':mean.tolist(),'mean_CM':float(metrics(a)[0].mean()),'mean_CD':float(metrics(a)[1].mean()),'mean_group_interaction_RMS':float(metrics(a)[3].mean()),'mean_matrix_interaction_RMS':float(metrics(mean)[3]),'n_by_seed':[[x['n'][s] for x in g] for s in range(3)],'empty_rate_by_seed':[float(np.mean([x['n'][s]==0 for x in g])) for s in range(3)],'zero_n_min':sum(x['n_min']==0 for x in g),'unequal_count_groups':sum(x['unequal_counts'] for x in g),'mean_paths':[paths(mean,a,b) for a,b in [(0,1),(0,2),(1,2)]]}
    result['overall_mean_matrix']=np.mean([result['colors'][c]['mean_matrix'] for c in COLORS],axis=0).tolist()
    summaries={}
    for color in ['overall']+COLORS:
        summaries[color]={}
        for name in sorted(names()):
            rs=[r for r in condition_rows if r['condition']==name and (color=='overall' or r['color']==color)];values=np.array([r['Y'] for r in rs]);summaries[color][name]={'n':len(rs),'mean_Y':float(values.mean()),'positive':int((values>0).sum()),'zero':int((values==0).sum()),'negative':int((values<0).sum()),**{key:float(np.mean([r[key] for r in rs])) for key in ['other_abs','shape_abs','target_correct','target_changed','other_changed','shape_changed','other_correct','shape_correct','target_gap']}}
    result['condition_summaries']=summaries
    result['semantic_reference']={c:{k:float(np.mean([x[k] for x in semantic if c=='overall' or x['color']==c])) for k in semantic[0] if k not in ('group_id','color')} for c in ['overall']+COLORS}
    result['semantic_probability_note']='JS uses six-candidate normalized likelihoods, not a generative probability over unrestricted outputs. Insert/remove compared by means, no unstable per-image ratios.'
    result['aggregate_diagnostics']={}
    for color in ['overall']+COLORS:
        gs=[g for g in group_rows if color=='overall' or g['color']==color]
        ratios=[v for g in gs for v in g['bf16_ratios']]
        overlap=[v for g in gs for v in g['jaccard'] if v is not None]
        entry={'CM':float(np.mean([g['CM'] for g in gs])),'CD':float(np.mean([g['CD'] for g in gs])),'n_by_seed':[[g['n'][s] for g in gs] for s in range(3)],'empty_by_seed':[sum(g['n'][s]==0 for g in gs) for s in range(3)],'all_masks_empty':sum(all(n==0 for n in g['n']) for g in gs),'n_min_zero':sum(g['n_min']==0 for g in gs),'unequal_count_groups':sum(g['unequal_counts'] for g in gs),'jaccard_mean_excluding_both_empty':float(np.mean(overlap)) if overlap else None,'jaccard_both_empty_pairs':sum(v is None for g in gs for v in g['jaccard']),'bf16_ratio_range':[min(ratios),max(ratios)] if ratios else None,'condition_families':{}}
        for family in ['diagonal','off_diagonal','random','nontarget','raw','recon']:
            rs=[r for r in condition_rows if (color=='overall' or r['color']==color) and ((r['kind']=='main' and r['diagonal']==(family=='diagonal')) if family in ('diagonal','off_diagonal') else r['kind']==family)]
            values=np.array([r['Y'] for r in rs])
            entry['condition_families'][family]={'n':len(rs),'mean_Y':float(values.mean()),'positive':int((values>0).sum()),'zero':int((values==0).sum()),'negative':int((values<0).sum()),**{k:float(np.mean([r[k] for r in rs])) for k in ['other_abs','shape_abs','target_correct','target_changed','other_changed','shape_changed','other_correct','shape_correct']},'changed_counts':{k:sum(r[k] for r in rs) for k in ['target_changed','other_changed','shape_changed']}}
        result['aggregate_diagnostics'][color]=entry
    return result,group_rows,condition_rows,semantic

def main():
    p=argparse.ArgumentParser();p.add_argument('--input',type=Path,default=ROOT/'p2formal_json/formal');p.add_argument('--output',type=Path,default=ROOT/'p2');args=p.parse_args();check(not args.output.exists(),'Output exists');start=time.time()
    records=audit(args.input);result,groups,conditions,semantic=analyze(records)
    result.update({'script_sha256':sha(__file__),'seconds':time.time()-start,'peak_gib':max(r['data']['peak_gib'] for r in records),'group_seconds_sum':sum(r['data']['seconds'] for r in records),'input_sha256':EXPECTED,'limitations':'Fixed three SAEs. Frozen target-color prefix masks are shared across all prompts; shape-path natural masks may differ. JSON cannot re-encode true activations or recover edit vector signs; implementation hash binds these properties. No pilot enters analysis.'})
    payload={'results.json':result,'groups.json':groups,'conditions.json':conditions,'semantic.json':semantic};serialized={name:json.dumps(obj,indent=1,allow_nan=False) for name,obj in payload.items()}
    for text in serialized.values():json.loads(text)
    args.output.mkdir()
    for name,text in serialized.items():
        with (args.output/name).open('x') as f:f.write(text)
    for name,rs in [('groups.csv',groups),('conditions.csv',conditions),('semantic.csv',semantic)]:
        flat=[{k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()} for row in rs]
        with (args.output/name).open('x',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=list(flat[0]));writer.writeheader();writer.writerows(flat)
    print(json.dumps(result['overall_G2']))
if __name__=='__main__':main()