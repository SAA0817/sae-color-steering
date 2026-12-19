"""Supplementary manifest audit and formal report checks. No cloud operations."""
import argparse,collections,hashlib,json
from pathlib import Path
import numpy as np
import analyze_p1 as A
ROOT=Path(__file__).resolve().parent

def histogram(values):return dict(sorted(collections.Counter(map(str,values)).items()))
def manifest_audit(root=ROOT):
    reports={};seen=set();seen_hash=set()
    for panel,count in [('pilot',12),('formal',240)]:
        path=root/(panel+'_manifest.json');m=A.load(path);A.check(len(m['groups'])==count,'Panel count')
        if panel=='formal':A.check(A.sha(path)=='c731eee2aad7c97f21ce0d833c2518b6c213c8c9cd7407c7afbc9f717987002a','Formal manifest SHA')
        percolor={}
        for color in A.COLORS:
            gs=[g for g in m['groups'] if g['concept']==color]
            if panel=='formal':
                A.check(len(gs)==40 and sum(g['edited_side']==0 for g in gs)==20,'Side quota')
                A.check(all(sum(g['original_color']==c for g in gs)==8 for c in A.COLORS if c!=color),'Original color quota')
            stats=collections.defaultdict(list);heldout=0
            for g in gs:
                scenes={s['variant']:s for s in g['scenes']};A.check(len(scenes)==6,'Variants')
                base=scenes['base']['objects'];plus=scenes['target_recolor']['objects'];side=g['edited_side']
                A.check(all(o['color']!=color for o in base),'Base target absence')
                A.check(plus[side]['color']==color and base[side]['shape']==plus[side]['shape'] and plus[1-side]==base[1-side],'Recolor isolation')
                A.check(base[side]['color']==g['original_color'],'Original label')
                for scene in scenes.values():
                    key=(g['radius'],g['background'],tuple((o['color'],o['shape']) for o in scene['objects']))
                    A.check(key not in seen,'New group scene collision');seen.add(key)
                    A.check(scene['image_sha256'] not in seen_hash,'New image hash collision');seen_hash.add(scene['image_sha256'])
                heldout+=int(any((o['color'],o['shape']) in [('red','triangle'),('blue','pentagon')] for sc in scenes.values() for o in sc['objects']))
                for name,val in [('target_shape',base[side]['shape']),('other_shape',base[1-side]['shape']),('radius',g['radius']),('background',g['background']),('distractor_color',base[1-side]['color']),('side',side),('original_color',g['original_color'])]:stats[name].append(val)
            percolor[color]={'groups':len(gs),'heldout_combination_groups':heldout,'distributions':{k:histogram(v) for k,v in stats.items()}}
        reports[panel]={'sha256':A.sha(path),'dataset_id':m['dataset_id'],'colors':percolor}
    frozen=A.load(root.parent/'sae-seed-consistency/frozen/matching.json');validation={}
    for seed in (1,2,3):
        p=root/'validation'/f'seed{seed}.npz'
        if not p.exists():continue
        with np.load(p,allow_pickle=False) as z:
            codes=z['codes'];labels=z['colors'];groups=z['groups']
            A.check(codes.shape==(480,4096) and len(labels)==480 and len(groups)==480,'Validation shape')
            A.check(np.isfinite(codes).all() and (codes>=0).all(),'Validation nonnegative finite')
            A.check(set(groups)==set(frozen['group_ids']),'Validation group IDs')
            validation[str(seed)]={'sha256':A.sha(p),'objects':480,'groups':40,'labels':histogram(labels)}
    return {'panels':reports,'validation':validation,'new_scene_overlap':0,'limitations':'Image content is not re-rendered here. Pixel identity relies on prep-rendered image hashes. Attribute distributions can be imbalanced and are not used to alter samples.'}

def summarize_rows(rows):
    out={}
    for name in sorted({r['condition'] for r in rows}):
        rs=[r for r in rows if r['condition']==name]
        out[name]={'n':len(rs),'mean_target_effect':float(np.mean([r['target_effect'] for r in rs])),
            'positive_rate':float(np.mean([r['target_effect']>0 for r in rs])),
            'target_flip_count':sum(r['new_target_flip'] for r in rs),'baseline_target_count':sum(r['baseline_target'] for r in rs),
            'other_color_abs':float(np.mean([r['other_color_abs'] for r in rs])),
            'shape_abs':float(np.mean([r['shape_abs'] for r in rs]))}
    return out

def stratified_ci(groups,manifest,reps=10000):
    """Resample within each color x side x original-color cell, descriptive only."""
    lookup={g['group_id']:g for g in manifest['groups']};strata=collections.defaultdict(list)
    for g in groups:
        meta=lookup[g['group_id']];strata[(g['color'],meta['edited_side'],meta['original_color'])].append(g['G_i'])
    rng=np.random.default_rng(2026121703);draws=np.zeros(reps)
    for key,v in sorted(strata.items()):
        v=np.asarray(v);draws+=v[rng.integers(len(v),size=(reps,len(v)))].mean(1)*len(v)/240
    return {'estimate':float(np.mean([g['G_i'] for g in groups])),'ci97_5':np.quantile(draws,[.0125,.9875]).tolist(),'strata':len(strata),'descriptive_only':True}

def formal_checks(root=ROOT):
    records,frozen,warnings=A.audit(root/'formal_json/formal','formal',root)
    groups=A.load(root/'p1/groups.json');details=A.load(root/'p1/condition_details.json');result=A.load(root/'p1/results.json')
    A.check(len(groups)==240 and len(details)==5760,'Analysis table sizes')
    lookup={g['group_id']:g for g in groups};derived=[];norms=[];bridge=[];post=collections.Counter();times=[];peaks=[]
    for rec in records:
        raw=rec['raw'];gid=raw['group']['group_id'];c=raw['group']['concept'];rows=rec['rows']
        A.check(lookup[gid]['sha256']==rec['sha256'],'Raw hash disagreement')
        x=np.array([[rows[f'main_s{s}_k{k}']['effect'][0] for k in (1,2)] for s in (1,2,3)])
        w,b,g=A.metrics(x)
        A.check(np.allclose([w,b,g],[lookup[gid]['W_i'],lookup[gid]['B_i'],lookup[gid]['G_i']]),'Group metric disagreement')
        derived.append({'color':c,'W':float(w),'B':float(b),'G':float(g)})
        if raw['post_baseline'] is not None:post[c]+=1
        peaks.append(raw['peak_gib'])
        for name,row in rows.items():
            times.append(row['seconds'])
            table=next(d for d in details if d['group_id']==gid and d['condition']==name)
            A.check(abs(table['target_effect']-row['effect'][0])<1e-8,'Detail disagreement')
            if name.startswith('main'):
                edit=row['edit'];requested=np.linalg.norm(edit['requested_norm']);actual=np.linalg.norm(edit['bf16_norm'])
                norms.append({'color':c,'ratio':float(actual/requested)})
            if name.startswith('bridge'):
                edit=row['edit'];s=int(name[-1]);bridge.append({'color':c,'nonpositive':edit['negative_tokens']+edit['zero_tokens'],'tokens':len(edit['positions']),'abs_delta':abs(row['effect'][0]-rows[f'main_s{s}_k1']['effect'][0])})
    A.check(all(post[c]>=1 for c in A.COLORS),'Missing per-color post baseline')
    summary={}
    for color in [None]+A.COLORS:
        ds=[d for d in derived if color is None or d['color']==color];rows=[d for d in details if color is None or d['color']==color]
        bs=[b for b in bridge if color is None or b['color']==color];ns=[n['ratio'] for n in norms if color is None or n['color']==color]
        gmean=float(np.mean([d['G'] for d in ds]));expected=result['overall_G1']['estimate'] if color is None else result['colors'][color]['G1_descriptive']['estimate']
        A.check(abs(gmean-expected)<1e-8,'G1 summary disagreement')
        summary[color or 'overall']={'mean_W_i':float(np.mean([d['W'] for d in ds])),'mean_B_i':float(np.mean([d['B'] for d in ds])),'G1':gmean,'conditions':summarize_rows(rows),'bridge_nonpositive':sum(b['nonpositive'] for b in bs),'bridge_tokens':sum(b['tokens'] for b in bs),'bridge_mean_abs_difference':float(np.mean([b['abs_delta'] for b in bs])),'bf16_whole_norm_ratio_range':[min(ns),max(ns)],'bf16_whole_norm_ratio_mean':float(np.mean(ns))}
    return {'summary':summary,'stratified_G1':stratified_ci(groups,A.load(root/'formal_manifest.json')),'post_baseline_by_color':dict(post),'score_seconds':sum(times),'peak_gib':max(peaks),'warnings':warnings,'analysis_sha256':A.sha(root/'p1/results.json'),'script_sha256':A.sha(__file__)}

def main():
    p=argparse.ArgumentParser();p.add_argument('--manifest-only',action='store_true');args=p.parse_args()
    if args.manifest_only:print(json.dumps(manifest_audit(),indent=1));return
    target=ROOT/'p1/checks.json';A.check(not target.exists(),'Checks already exist')
    report=formal_checks()
    with target.open('x',encoding='utf-8') as f:json.dump(report,f,indent=1,allow_nan=False)
if __name__=='__main__':main()