"""Read-only validation precedes all analysis writes. Python 3.10 + numpy only."""
import argparse,csv,hashlib,itertools,json,math,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
COLORS=['red','blue','green','yellow','purple','orange']
SHAPES=['circle','square','triangle','pentagon','hexagon','star']
CODE='c32522d27247b2701fb67f72cc510f1ea2482d2a997df179bab6c9139082814d'
MATCH='9f637df937e188e3c2d05e59c3fc8f9abc2a955eb432065f564891f4de9dee13'
BOOT_SEED=2026121701

def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'),parse_constant=lambda x:(_ for _ in ()).throw(ValueError(x)))
def check(ok,message):
    if not ok:raise ValueError(message)
def margin(lp,color):
    a=np.array([v for k,v in lp.items() if k!=color]);m=a.max()
    return float(lp[color]-m-np.log(np.exp(a-m).sum()))
def metrics(x):
    """x has (...,3 dictionaries,2 ranks). Absolute difference precedes averaging."""
    x=np.asarray(x,float)
    w=np.abs(x[...,0]-x[...,1]).mean(-1)
    b=np.stack([np.abs(x[...,a,0]-x[...,b,0]) for a,b in [(0,1),(0,2),(1,2)]],-1).mean(-1)
    return w,b,w-b

def boot(values,reps=10000,seed=BOOT_SEED):
    """Color-stratified paired scene bootstrap, equal color weights."""
    rng=np.random.default_rng(seed);values=[np.asarray(v,float) for v in values]
    check(all(len(v)>0 for v in values),'Empty bootstrap cell')
    draws=np.zeros(reps)
    for v in values:draws+=v[rng.integers(len(v),size=(reps,len(v)))].mean(1)/len(values)
    return {'estimate':float(np.mean([v.mean() for v in values])),
            'ci97_5':np.quantile(draws,[.0125,.9875]).tolist(),'replicates':reps,'seed':seed}

def expected_conditions():
    return {'baseline','identity','raw',*[f'recon_s{s}' for s in (1,2,3)],
      *[f'bridge_s{s}' for s in (1,2,3)],*[f'random{j}' for j in range(3)],
      *[f'{kind}_s{s}_k{k}' for kind in ('main','nontarget') for s in (1,2,3) for k in (1,2)]}

def audit(folder,panel,root=ROOT):
    """Validate complete manifests and raw records, without creating output files."""
    mpath=root/(panel+'_manifest.json');manifest=load(mpath);summary=load(root/'summary.json')
    control=load(root/'controls.json');frozen_path=root.parent/'sae-seed-consistency/frozen/matching.json'
    frozen=load(frozen_path);check(sha(frozen_path)==MATCH,'Frozen matching hash')
    check(sha(root/'runner.py')==CODE,'Runner hash')
    check(manifest['dataset_id']==summary['panels'][panel]['dataset_id'],'Panel ID')
    other=load(root/(('formal' if panel=='pilot' else 'pilot')+'_manifest.json'))
    hashes={s['image_sha256'] for g in manifest['groups'] for s in g['scenes']}
    other_hashes={s['image_sha256'] for g in other['groups'] for s in g['scenes']}
    check(not hashes.intersection(other_hashes),'New panel collision')
    count=12 if panel=='pilot' else 240
    groups={g['group_id']:g for g in manifest['groups']};check(len(groups)==count,'Manifest count')
    files=list(Path(folder).glob('*.json'));check(len(files)==count,'Result file count')
    binding={'code':CODE,'panel':manifest['dataset_id'],'manifest_sha':sha(mpath),'controls':sha(root/'controls.json'),
             'matching':MATCH,'checkpoints':frozen['sae_sha256']}
    records=[];seen=set();warnings=[]
    for file in sorted(files):
        d=load(file);g=d['group'];gid=g['group_id'];check(gid in groups and gid not in seen,'Unexpected/duplicate group');seen.add(gid)
        check(g==groups[gid] and d['binding']==binding,'Group or binding mismatch')
        scene=next(s for s in g['scenes'] if s['variant']=='base');side=g['edited_side'];c=g['concept']
        check(d['image_sha']==scene['image_sha256'],'Image hash metadata')
        cov=np.asarray(d['coverage']);check(cov.shape==(2,256) and np.isfinite(cov).all() and ((cov>=0)&(cov<=1)).all(),'Coverage')
        mask=cov[side]>=.5;check(mask.any(),'Empty geometry support')
        conditions=d['conditions'];check(len(conditions)==24 and {r['condition'] for r in conditions}==expected_conditions(),'Conditions')
        rows={r['condition']:r for r in conditions};base=rows['baseline']['scores']
        check(rows['identity']['scores']==base,'Identity score mismatch')
        check(d['post_baseline'] is None or d['post_baseline']==base,'Post hook baseline')
        check(panel!='pilot' or d['post_baseline']==base,'Pilot post baseline missing')
        max_bf=0.
        for name,row in rows.items():
            check(len(row['scores'])==3 and len(row['effect'])==3,'Readout count')
            for j,score in enumerate(row['scores']):
                lp=score['log_probs'];keys=COLORS if j<2 else SHAPES
                check(list(lp)==keys and all(math.isfinite(v) for v in lp.values()),'Candidate scores')
                check(score['prediction']==max(lp,key=lp.get),'Prediction')
                check(len(score['token_ids'])==6 and len({tuple(t) for t in score['token_ids']})==6,'Token sequences')
                target=c if j==0 else scene['objects'][1-side]['color'] if j==1 else scene['objects'][side]['shape']
                check(abs(margin(lp,target)-score['margin'])<1e-7,'Margin recomputation')
                check(abs(score['margin']-base[j]['margin']-row['effect'][j])<1e-7,'Effect recomputation')
            if name=='baseline':continue
            detail=row['edit'];norm=np.asarray(detail['requested_norm']);actual=np.asarray(detail['bf16_norm'])
            check(norm.shape==(256,) and actual.shape==(256,) and np.isfinite(norm).all() and np.isfinite(actual).all(),'Edit norms')
            check(detail['positions']==np.flatnonzero(mask).tolist() and (norm[~mask]==0).all() and (actual[~mask]==0).all(),'Edit support')
            if name.startswith(('main','nontarget','random')) or name=='raw':
                r=frozen['summary'][c]['matched_norm_r']['insert'];check(np.allclose(norm[mask],r,atol=1e-4,rtol=1e-4),'Matched norm')
                check(abs(np.linalg.norm(norm)-r*np.sqrt(mask.sum()))<1e-3,'Whole edit norm')
            if name=='identity':check((norm==0).all() and (actual==0).all(),'Identity edit')
            if name.startswith('bridge'):
                signs=np.asarray(detail['projection_sign']);check(signs.shape==(256,) and np.isin(signs,[-1,0,1]).all(),'Bridge signs')
                check(detail['negative_tokens']==int((signs[mask]<0).sum()) and detail['zero_tokens']==int((signs[mask]==0).sum()),'Bridge counts')
            max_bf=max(max_bf,float(np.max(abs(actual-norm))))
        check(math.isfinite(d['peak_gib']),'Peak memory')
        # Raw format binds candidate IDs through frozen rank and source hash, not explicit per-row IDs.
        for s in ('1','2','3'):
            rr=frozen['per_seed'][s]['colors'][c]
            check([q['feature'] for q in control['controls'][s][c]]==[rr['feature'],rr['runner_up']],'Candidate IDs')
        records.append({'raw':d,'rows':rows,'file':str(file),'sha256':sha(file),'bf16_max_norm_deviation':max_bf})
    check(seen==set(groups),'Incomplete groups')
    warnings.append('Candidate IDs and geometry provenance are bound by code/control hashes. Raw records omit per-condition IDs and original input grid, so these cannot be independently reconstructed from JSON alone.')
    return records,frozen,warnings

def analyze(records,frozen,reps=10000):
    bycolor={c:[] for c in COLORS};groups=[];details=[]
    for rec in records:
        g=rec['raw']['group'];rows=rec['rows'];c=g['concept'];scene=next(s for s in g['scenes'] if s['variant']=='base');side=g['edited_side']
        x=np.array([[rows[f'main_s{s}_k{k}']['effect'][0] for k in (1,2)] for s in (1,2,3)])
        w,b,delta=metrics(x);bycolor[c].append(x)
        groups.append({'group_id':g['group_id'],'color':c,'X':x.tolist(),'W_i':float(w),'B_i':float(b),'G_i':float(delta),'sha256':rec['sha256'],'bf16_max_norm_deviation':rec['bf16_max_norm_deviation']})
        baseline=rows['baseline']['scores'][0]['prediction']
        for name,row in rows.items():
            pred=row['scores'][0]['prediction'];detail=row['edit']
            details.append({'group_id':g['group_id'],'color':c,'condition':name,'target_effect':row['effect'][0],
             'other_color_abs':abs(row['effect'][1]),'shape_abs':abs(row['effect'][2]),'flipped':int(pred!=baseline),
             'target_selected':int(pred==c),'new_target_flip':int(baseline!=c and pred==c),'baseline_target':int(baseline==c),
             'original_color_correct':int(pred==scene['objects'][side]['color']),
             'bridge_negative_fraction':detail.get('negative_tokens',0)/max(len(detail.get('positions',[])),1),
             'bridge_nonpositive_fraction':(detail.get('negative_tokens',0)+detail.get('zero_tokens',0))/max(len(detail.get('positions',[])),1) if name.startswith('bridge') else 0,
             'seconds':row['seconds']})
    arrays={c:np.stack(v) for c,v in bycolor.items()};out={'overall_G1':boot([metrics(arrays[c])[2] for c in COLORS],reps),'colors':{}}
    for c,a in arrays.items():
        means=a.mean(0);w,b,_=metrics(means);avg=means.mean(1)
        b2=np.mean([abs(means[s,1]-means[t,1]) for s,t in [(0,1),(0,2),(1,2)]])
        bav=np.mean([abs(avg[s]-avg[t]) for s,t in [(0,1),(0,2),(1,2)]])
        combos=[]
        for choice in itertools.product((0,1),repeat=3):
            vals=np.array([means[s,choice[s]] for s in range(3)])
            combos.append({'ranks':[v+1 for v in choice],'B':float(np.mean([abs(vals[s]-vals[t]) for s,t in [(0,1),(0,2),(1,2)]])),'seed2_strict_max':bool(vals[1]>max(vals[0],vals[2]))})
        summary={}
        for name in expected_conditions():
            ds=[d for d in details if d['color']==c and d['condition']==name]
            summary[name]={key:float(np.mean([d[key] for d in ds])) for key in ds[0] if key not in ('color','condition','group_id')}
        bridge={str(s):float(np.mean([r['rows'][f'bridge_s{s}']['effect'][0]-r['rows'][f'main_s{s}_k1']['effect'][0] for r in records if r['raw']['group']['concept']==c])) for s in (1,2,3)}
        out['colors'][c]={'G1_descriptive':boot([metrics(a)[2]],reps),'means_seed_rank':means.tolist(),'W':float(w),'B1':float(b),'B2':float(b2),'Bavg':float(bav),'combinations':combos,'B_range':[min(v['B'] for v in combos),max(v['B'] for v in combos)],'bridge_minus_positive_first':bridge,'conditions':summary}
    out['exact_tie_subset_G1']=boot([metrics(arrays[c])[2] for c in ['red','blue','green','purple']],reps)
    out['orange_partial_tie_note']='Only seeds 1 and 2 tie. Orange is separately described, not included in all-seed tie subset.'
    return out,groups,details

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--input',type=Path,default=ROOT/'formal_json/formal');parser.add_argument('--output',type=Path,default=ROOT/'p1');parser.add_argument('--panel',choices=['pilot','formal'],default='formal');parser.add_argument('--audit-only',action='store_true');args=parser.parse_args()
    start=time.time();records,frozen,warnings=audit(args.input,args.panel)
    if args.audit_only:
        print(json.dumps({'groups':len(records),'audit':'passed','warnings':warnings},indent=1));return
    check(args.panel=='formal','Pilot effects must not enter analysis')
    results,groups,details=analyze(records,frozen)
    results.update({'created_unix':time.time(),'elapsed_seconds':time.time()-start,'script_sha256':sha(__file__),'bootstrap_seed':BOOT_SEED,'warnings':warnings,'interpretation':'Fixed three dictionaries, six equally weighted colors. Pilot excluded. 0.10 margin is a project judgment reference, not an established equivalence bound.'})
    check(not args.output.exists(),'Output already exists; refuse overwrite');args.output.mkdir(parents=True)
    for name,obj in [('results.json',results),('groups.json',groups),('condition_details.json',details)]:
        with (args.output/name).open('x',encoding='utf-8') as f:json.dump(obj,f,indent=1,allow_nan=False)
    for name,rows in [('groups.csv',[{**g,'X':json.dumps(g['X'])} for g in groups]),('condition_details.csv',details)]:
        with (args.output/name).open('x',newline='',encoding='utf-8') as f:
            writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
    print(json.dumps(results['overall_G1'],indent=1))
if __name__=='__main__':main()