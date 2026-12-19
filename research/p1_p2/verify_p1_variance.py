"""Independent frequency-weighted P1 variance and paired image intervals."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
COLORS=['red','blue','green','yellow','purple','orange']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def weighted_variance(means,probabilities):
    center=np.sum(means*probabilities,axis=-1)
    pick=np.sum(probabilities*(means-center[...,None])**2,axis=-1).mean(axis=-1)
    dictionary=np.var(center,axis=-1)
    return pick,dictionary

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args();assert not args.output.exists();start=time.time()
    expected={'p1/groups.json':'d6ddd2d0482550916fa1acad2a0598203323c07d6caa3db4499c220488565e0d','p1_full/results.json':'c0c11778a67b7c0eb47ec6014d146d24a0fcb108bde856dd15e76be4176e6ad6','selection_full/replay.json':'83d8528681d9f06c008e9fa6af49197487a9df00584cc48509691dbf8bb9d88f'}
    for name,h in expected.items():assert sha(ROOT/name)==h,name
    fp=ROOT.parent/'sae-seed-consistency/frozen/matching.json';assert sha(fp)=='9f637df937e188e3c2d05e59c3fc8f9abc2a955eb432065f564891f4de9dee13'
    frozen=load(fp);groups=load(ROOT/'p1/groups.json');stored=load(ROOT/'p1_full/results.json');replay=load(ROOT/'selection_full/replay.json')
    expected_extra={Path(p).name:h for p,h in stored['extra_hashes'].items()};extra={}
    files=list((ROOT/'extra_json/formal').glob('*.json'));assert len(files)==120
    for path in files:assert sha(path)==expected_extra[path.name];extra[path.stem]=load(path)
    rng=np.random.default_rng(2026121704);rows={};boot_pick=[];boot_dict=[];point_pick=[];point_dict=[];max_error=0.
    for color in COLORS:
        gs=sorted([g for g in groups if g['color']==color],key=lambda g:g['group_id']);assert len(gs)==40
        ids=[sorted(set(replay['raw'][str(s)][color]['selected'])) for s in (1,2,3)]
        # Zero-probability padding creates a rectangular independent calculation.
        width=max(map(len,ids));values=np.zeros((40,3,width));prob=np.zeros((3,width))
        for s in range(3):
            row=frozen['per_seed'][str(s+1)]['colors'][color];pair=[row['feature'],row['runner_up']];chosen=replay['raw'][str(s+1)][color]['selected']
            for k,feature in enumerate(ids[s]):
                prob[s,k]=chosen.count(feature)/1000
                for i,g in enumerate(gs):
                    if feature in pair:values[i,s,k]=g['X'][s][pair.index(feature)]
                    else:
                        er=extra[g['group_id']];name=f'extra_s{s+1}_f{feature}';values[i,s,k]=next(q['effect'][0] for q in er['conditions'] if q['condition']==name)
        vp,vd=weighted_variance(values.mean(0),prob);point_pick.append(float(vp));point_dict.append(float(vd))
        indices=rng.integers(40,size=(10000,40));weights=np.stack([np.bincount(x,minlength=40)/40 for x in indices])
        means=np.einsum('bi,isk->bsk',weights,values);bp,bd=weighted_variance(means,prob);boot_pick.append(bp);boot_dict.append(bd)
        interval_pick=np.quantile(np.sqrt(bp),[.0125,.9875]);interval_dict=np.quantile(np.sqrt(bd),[.0125,.9875]);old=stored['colors'][color]
        assert np.allclose([vp,vd],[old['variance']['V_pick'],old['variance']['V_dict']],atol=1e-12)
        assert np.allclose(interval_pick,old['image_only_ci97_5']['sqrt_V_pick'],atol=1e-11)
        assert np.allclose(interval_dict,old['image_only_ci97_5']['sqrt_V_dict'],atol=1e-11)
        max_error=max(max_error,float(np.max(abs(interval_pick-old['image_only_ci97_5']['sqrt_V_pick']))),float(np.max(abs(interval_dict-old['image_only_ci97_5']['sqrt_V_dict']))))
        rows[color]={'sqrt_V_pick':float(np.sqrt(vp)),'sqrt_V_dict':float(np.sqrt(vd)),'pick_ci97_5':interval_pick.tolist(),'dict_ci97_5':interval_dict.tolist(),'difference':float(np.sqrt(vd)-np.sqrt(vp)),'difference_ci97_5':np.quantile(np.sqrt(bd)-np.sqrt(bp),[.0125,.9875]).tolist()}
    bp=np.mean(boot_pick,axis=0);bd=np.mean(boot_dict,axis=0);vp=np.mean(point_pick);vd=np.mean(point_dict)
    overall={'sqrt_V_pick':float(np.sqrt(vp)),'sqrt_V_dict':float(np.sqrt(vd)),'pick_ci97_5':np.quantile(np.sqrt(bp),[.0125,.9875]).tolist(),'dict_ci97_5':np.quantile(np.sqrt(bd),[.0125,.9875]).tolist(),'difference':float(np.sqrt(vd)-np.sqrt(vp)),'difference_ci97_5':np.quantile(np.sqrt(bd)-np.sqrt(bp),[.0125,.9875]).tolist()}
    old=stored['equal_color_variance_average'];assert np.allclose(overall['pick_ci97_5'],old['image_only_ci97_5']['sqrt_V_pick'],atol=1e-11);assert np.allclose(overall['dict_ci97_5'],old['image_only_ci97_5']['sqrt_V_dict'],atol=1e-11)
    assert np.allclose([overall['difference'],*overall['difference_ci97_5']],[.09010250,.06976694,.11220660],atol=1e-8)
    result={'colors':rows,'overall':overall,'max_interval_discrepancy':max_error,'seconds':time.time()-start,'input_sha256':expected,'script_sha256':sha(Path(__file__)),'seed':2026121704,'replicates':10000,'interpretation':'Post-hoc paired difference. Fixed 1000 validation weight draws, fixed feature-effect estimates and three dictionaries. Intervals reflect scene resampling only. Variances averaged across colors before square roots.'}
    text=json.dumps(result,indent=1,allow_nan=False);json.loads(text);args.output.mkdir(parents=True)
    with (args.output/'verification.json').open('x') as f:f.write(text)
    lines=['# Independent frequency-weighted variance check','','| Color | sqrt V_pick | sqrt V_dict | Difference [97.5% CI] |','| --- | --- | --- | --- |']
    for c,v in list(rows.items())+[('overall',overall)]:lines.append(f'| {c} | {v["sqrt_V_pick"]:.6f} | {v["sqrt_V_dict"]:.6f} | {v["difference"]:.6f} [{v["difference_ci97_5"][0]:.6f}, {v["difference_ci97_5"][1]:.6f}] |')
    lines+=['',result['interpretation']]
    with (args.output/'summary.md').open('x') as f:f.write('\n'.join(lines)+'\n')
    print(json.dumps({'overall':overall,'max_interval_discrepancy':max_error,'seconds':result['seconds']},indent=1))
if __name__=='__main__':main()