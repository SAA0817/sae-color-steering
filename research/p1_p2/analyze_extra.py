"""Post-hoc full-selection effect lookup. Run only after explicit completion authorization."""
import argparse,csv,hashlib,json,time
from pathlib import Path
import numpy as np
import analyze_p1 as A
ROOT=Path(__file__).resolve().parent
EXTRA_CODE='035d55a18a9ef0808341dfeb438bb7d17ca4e6449711f047b18fab804f8d118f'
PLAN_SHA='72a997b48069933308f992bafb07e031b8045996f14bcca3bf3272eaafd3e076'
FULL_SHA='83d8528681d9f06c008e9fa6af49197487a9df00584cc48509691dbf8bb9d88f'

def variance_table(y):
    y=np.asarray(y,float);A.check(y.shape[0]==3 and np.isfinite(y).all(),'Y table')
    vp=float(y.var(1).mean());vd=float(y.mean(1).var());sample=float(y.mean(0).var())
    residual=y-y.mean(1,keepdims=True)-y.mean(0,keepdims=True)+y.mean()
    interaction=float((residual**2).mean());total=float(y.var())
    A.check(abs(vp+vd-total)<1e-9 and abs(sample+interaction-vp)<1e-9,'Variance identities')
    return {'V_pick':vp,'V_dict':vd,'V_sampling_mean':sample,'V_interaction':interaction,'V_total':total,'sqrt_V_pick':vp**.5,'sqrt_V_dict':vd**.5,'expected_per_dictionary':y.mean(1).tolist()}

def lookup_effects(feature_means,selected):
    y=[]
    for s in range(3):
        A.check(all(int(f) in feature_means[s] for f in selected[s]),'Unmeasured selected feature')
        y.append([feature_means[s][int(f)] for f in selected[s]])
    return np.asarray(y)

def audit(root=ROOT):
    plan=A.load(root/'extra_plan.json');full=A.load(root/'selection_full/replay.json')
    A.check(A.sha(root/'extra_plan.json')==PLAN_SHA and A.sha(root/'selection_full/replay.json')==FULL_SHA,'Plan/trajectory SHA')
    A.check(A.sha(root/'p1_extra_runner.py')==EXTRA_CODE,'Extra code')
    originals,frozen,warnings=A.audit(root/'formal_json/formal','formal',root)
    old={r['raw']['group']['group_id']:r for r in originals}
    items=plan['items'];expected={gid for gid,r in old.items() if any(i['color']==r['raw']['group']['concept'] for i in items)}
    files=list((root/'extra_json/formal').glob('*.json'));A.check(len(files)==120,'Extra count')
    output=[];seen=set()
    for file in sorted(files):
        d=A.load(file);gid=d['group']['group_id'];A.check(gid in expected and gid not in seen,'Extra group');seen.add(gid)
        base=old[gid]['raw'];c=d['group']['concept'];local=[i for i in items if i['color']==c]
        A.check(d['group']==base['group'] and d['items']==local,'Extra group/feature plan')
        binding={**base['binding'],'code':EXTRA_CODE,'extra_plan':PLAN_SHA}
        A.check(d['binding']==binding and d['old_record_sha']==old[gid]['sha256'],'Extra binding or old SHA')
        rows={r['condition']:r for r in d['conditions']};names={'baseline','identity','anchor_s1_k1'}|{f'{kind}_s{i["seed"]}_f{i["feature"]}' for i in local for kind in ('extra','nontarget')}
        A.check(len(d['conditions'])==2*len(local)+3 and set(rows)==names,'Extra conditions')
        baseline=rows['baseline']['scores'];A.check(rows['identity']['scores']==baseline and d['post_baseline']==baseline,'Identity/post')
        cov=np.asarray(d['coverage']);A.check(np.array_equal(cov,np.asarray(base['coverage'])),'Coverage changed')
        side=d['group']['edited_side'];mask=cov[side]>=.5;r=frozen['summary'][c]['matched_norm_r']['insert']
        scene=next(s for s in d['group']['scenes'] if s['variant']=='base')
        for name,row in rows.items():
            A.check(len(row['scores'])==3,'Readouts')
            for j,sc in enumerate(row['scores']):
                lp=sc['log_probs'];keys=A.COLORS if j<2 else A.SHAPES
                A.check(list(lp)==keys and all(np.isfinite(v) for v in lp.values()),'Scores')
                answer=c if j==0 else scene['objects'][1-side]['color'] if j==1 else scene['objects'][side]['shape']
                A.check(abs(A.margin(lp,answer)-sc['margin'])<1e-7,'Margin')
                A.check(sc['prediction']==max(lp,key=lp.get),'Prediction')
                A.check(abs(sc['margin']-baseline[j]['margin']-row['effect'][j])<1e-7,'Effect')
            if name=='baseline':continue
            edit=row['edit'];norm=np.asarray(edit['requested_norm']);actual=np.asarray(edit['bf16_norm'])
            A.check(norm.shape==(256,) and actual.shape==(256,) and np.isfinite(actual).all(),'Norms')
            A.check(edit['positions']==np.flatnonzero(mask).tolist() and (norm[~mask]==0).all() and (actual[~mask]==0).all(),'Support')
            if name=='identity':A.check((norm==0).all(),'Identity norms')
            else:A.check(np.allclose(norm[mask],r,atol=1e-4,rtol=1e-4),'Direction norm')
        oldrows=old[gid]['rows']
        for new,previous in [('baseline','baseline'),('anchor_s1_k1','main_s1_k1')]:
            diffs=[abs(rows[new]['scores'][j]['log_probs'][k]-oldrows[previous]['scores'][j]['log_probs'][k]) for j in range(3) for k in rows[new]['scores'][j]['log_probs']]
            A.check(max(diffs)<.01 and abs(d['cross_run'][new]['max_logprob_difference']-max(diffs))<1e-8,'Cross-run drift')
        output.append({'raw':d,'rows':rows,'sha':A.sha(file),'path':str(file)})
    A.check(seen==expected,'Missing extra groups')
    return originals,output,plan,full,frozen,warnings

def construct(originals,extra,plan,frozen):
    """One group ordering per color is shared by every candidate and dictionary."""
    extra_by={r['raw']['group']['group_id']:r for r in extra};tables={};detail=[]
    for c in A.COLORS:
        rs=[r for r in originals if r['raw']['group']['concept']==c];tables[c]=[{} for _ in range(3)]
        for s in (1,2,3):
            row=frozen['per_seed'][str(s)]['colors'][c]
            for k in (1,2):tables[c][s-1][row['feature'] if k==1 else row['runner_up']]=np.array([r['rows'][f'main_s{s}_k{k}']['effect'][0] for r in rs])
        for item in [i for i in plan['items'] if i['color']==c]:
            s=item['seed'];feature=item['feature'];name=f'extra_s{s}_f{feature}';control=f'nontarget_s{s}_f{feature}'
            values=[];controls=[];other=[];shape=[];flips=0;seconds=0
            for r in rs:
                er=extra_by[r['raw']['group']['group_id']]['rows'];v=er[name];values.append(v['effect'][0]);controls.append(er[control]['effect'][0]);other.append(abs(v['effect'][1]));shape.append(abs(v['effect'][2]));seconds+=v['seconds']
                flips+=int(er['baseline']['scores'][0]['prediction']!=c and v['scores'][0]['prediction']==c)
            tables[c][s-1][feature]=np.array(values)
            detail.append({**item,'mean_effect':float(np.mean(values)),'positive_rate':float(np.mean(np.array(values)>0)),'control_mean':float(np.mean(controls)),'paired_target_minus_control':float(np.mean(np.array(values)-controls)),'other_color_abs':float(np.mean(other)),'shape_abs':float(np.mean(shape)),'target_flip_count':flips,'n':len(rs),'score_seconds':seconds})
    return tables,detail

def analyze_tables(tables,full,frozen,reps=10000):
    results={};bootstrap_values=[];rng=np.random.default_rng(2026121704)
    for c in A.COLORS:
        selected=[full['raw'][str(s)][c]['selected'] for s in (1,2,3)]
        means=[{f:float(v.mean()) for f,v in t.items()} for t in tables[c]];y=lookup_effects(means,selected);v=variance_table(y)
        bdist=np.mean(np.stack([abs(y[a]-y[b]) for a,b in [(0,1),(0,2),(1,2)]]),axis=0)
        changes=[float(np.mean(np.asarray(selected[s-1])!=frozen['per_seed'][str(s)]['colors'][c]['feature'])) for s in (1,2,3)]
        n=len(next(iter(tables[c][0].values())));weights=np.stack([np.bincount(r,minlength=n)/n for r in rng.integers(n,size=(reps,n))])
        booty=[]
        for s in range(3):
            ids=sorted(tables[c][s]);matrix=np.stack([tables[c][s][f] for f in ids])
            index=np.array([ids.index(f) for f in selected[s]])
            booty.append((weights@matrix.T)[:,index])
        # 3 x reps x 1000 uses about 240MB, below 1GB. Same image weights across all features.
        by=np.stack(booty);vp=by.var(2).mean(0);vd=by.mean(2).var(0);bootstrap_values.append((vp,vd))
        results[c]={'variance':v,'Y_sb':y.tolist(),'change_from_original_first_probability':changes,'seed2_strict_max_probability':float(np.mean((y[1]>y[0])&(y[1]>y[2]))),'B_b':bdist.tolist(),'B_quantiles':np.quantile(bdist,[0,.025,.5,.975,1]).tolist(),'image_only_ci97_5':{'sqrt_V_pick':np.quantile(np.sqrt(vp),[.0125,.9875]).tolist(),'sqrt_V_dict':np.quantile(np.sqrt(vd),[.0125,.9875]).tolist()}}
    average={k:float(np.mean([results[c]['variance'][k] for c in A.COLORS])) for k in ['V_pick','V_dict','V_sampling_mean','V_interaction','V_total']}
    average['sqrt_V_pick']=average['V_pick']**.5;average['sqrt_V_dict']=average['V_dict']**.5
    average['image_only_ci97_5']={name:np.quantile(np.sqrt(np.mean([b[i] for b in bootstrap_values],axis=0)),[.0125,.9875]).tolist() for i,name in enumerate(['sqrt_V_pick','sqrt_V_dict'])}
    return {'colors':results,'equal_color_variance_average':average,'image_bootstrap_replicates':reps,'image_bootstrap_seed':2026121704}

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=ROOT/'p1_full');args=parser.parse_args();A.check(not args.output.exists(),'Output exists')
    start=time.time();originals,extra,plan,full,frozen,warnings=audit();tables,details=construct(originals,extra,plan,frozen);result=analyze_tables(tables,full,frozen)
    previous=A.load(ROOT/'selection_replay/replay.json')
    for c in A.COLORS:result['colors'][c]['prior_pair_variance']=previous['summary'][c]['variance']
    result.update({'elapsed_seconds':time.time()-start,'script_sha256':A.sha(__file__),'extra_hashes':{x['path']:x['sha'] for x in extra},'extra_peak_gib':max(x['raw']['peak_gib'] for x in extra),'extra_condition_seconds':sum(r['seconds'] for x in extra for r in x['rows'].values()),'warnings':warnings,'uncertainty':'Fixed three SAEs and fixed 1000 validation resampling draws. Image-only intervals condition on selection frequencies; no seed-population inference. Variances decomposed per color then equally averaged, never pooled across color means.'})
    args.output.mkdir()
    for name,obj in [('results.json',result),('extra_features.json',details)]:
        with (args.output/name).open('x') as f:json.dump(obj,f,indent=1,allow_nan=False)
    with (args.output/'extra_features.csv').open('x',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(details[0]));writer.writeheader();writer.writerows(details)
if __name__=='__main__':main()