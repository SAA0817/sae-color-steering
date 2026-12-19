"""Post-hoc absolute effect differences under empirical validation selection."""
import argparse,csv,hashlib,json,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
COLORS=['red','blue','green','yellow','purple','orange']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def absolute_metrics(x,first):
    # x is image x dictionary x shared replay. Independent within-dictionary
    # draws use empirical feature values, whereas between dictionaries shares b.
    n,s,b=x.shape;assert s==3;within=[]
    for seed in range(3):
        independent=[]
        for image in range(n):
            values,counts=np.unique(x[image,seed,:],return_counts=True)
            probability=counts/b
            independent.append(float(np.sum(abs(values[:,None]-values[None,:])*probability[:,None]*probability[None,:])))
        within.append(np.asarray(independent))
    A=np.mean(within,axis=0)
    D=np.mean([abs(x[:,a,:]-x[:,bb,:]).mean(1) for a,bb in [(0,1),(0,2),(1,2)]],axis=0)
    original=abs(x-np.asarray(first)[:,:,None]).mean((1,2))
    return {'A':A,'D':D,'D_iid':2*D/3,'original_to_reselection':original,'A_minus_D':A-D,'A_minus_D_iid':A-2*D/3}
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--output',type=Path,default=ROOT/'p1_reselection_verified');args=parser.parse_args();assert not args.output.exists();start=time.time()
    inputs={'p1/groups.json':'d6ddd2d0482550916fa1acad2a0598203323c07d6caa3db4499c220488565e0d','p1_full/results.json':'c0c11778a67b7c0eb47ec6014d146d24a0fcb108bde856dd15e76be4176e6ad6','selection_full/replay.json':'83d8528681d9f06c008e9fa6af49197487a9df00584cc48509691dbf8bb9d88f'}
    for name,h in inputs.items():assert sha(ROOT/name)==h
    frozenpath=ROOT.parent/'sae-seed-consistency/frozen/matching.json';assert sha(frozenpath)=='9f637df937e188e3c2d05e59c3fc8f9abc2a955eb432065f564891f4de9dee13'
    frozen=load(frozenpath);full=load(ROOT/'p1_full/results.json');selection=load(ROOT/'selection_full/replay.json');groupdata=load(ROOT/'p1/groups.json');extra={}
    expected={Path(p).name:h for p,h in full['extra_hashes'].items()};files=list((ROOT/'extra_json/formal').glob('*.json'));assert len(files)==120
    for p in files:assert sha(p)==expected[p.name];extra[p.stem]=load(p)
    rng=np.random.default_rng(2026121705);summary={};rows=[];all_draws={}
    for c in COLORS:
        gs=sorted([g for g in groupdata if g['color']==c],key=lambda g:g['group_id']);x=np.zeros((40,3,1000));first=np.array([g['X'] for g in gs])[:,:,0]
        for s in range(3):
            fr=frozen['per_seed'][str(s+1)]['colors'][c];pair=[fr['feature'],fr['runner_up']];chosen=selection['raw'][str(s+1)][c]['selected'];lookup={}
            for feature in set(chosen):
                values=[]
                for g in gs:
                    if feature in pair:v=g['X'][s][pair.index(feature)]
                    else:v=next(q['effect'][0] for q in extra[g['group_id']]['conditions'] if q['condition']==f'extra_s{s+1}_f{feature}')
                    values.append(v)
                lookup[feature]=values
            x[:,s,:]=np.stack([lookup[f] for f in chosen],axis=1)
        assert np.allclose(x.mean(0),np.asarray(full['colors'][c]['Y_sb']),rtol=0,atol=1e-12)
        metrics=absolute_metrics(x,first);indices=rng.integers(40,size=(10000,40));draws={k:v[indices].mean(1) for k,v in metrics.items()}
        summary[c]={k:{'estimate':float(v.mean()),'ci97_5':np.quantile(draws[k],[.0125,.9875]).tolist()} for k,v in metrics.items()}
        for k,v in draws.items():all_draws.setdefault(k,[]).append(v)
        for i,g in enumerate(gs):rows.append({'group_id':g['group_id'],'color':c,**{k:float(v[i]) for k,v in metrics.items()}})
    overall={k:{'estimate':float(np.mean([summary[c][k]['estimate'] for c in COLORS])),'ci97_5':np.quantile(np.mean(v,axis=0),[.0125,.9875]).tolist()} for k,v in all_draws.items()}
    result={'colors':summary,'overall':overall,'seed':2026121705,'replicates':10000,'input_sha256':inputs,'script_sha256':sha(Path(__file__)),'seconds':time.time()-start,'interpretation':'Post-hoc fixed-dictionary analysis. A uses independent empirical replay draws within a dictionary. D uses shared validation resample b across different dictionaries. D_iid includes same-dictionary zero pairs. Image-only paired intervals, fixed 1000 validation draws. Does not replace G1.'}
    text=json.dumps(result,indent=1,allow_nan=False);json.loads(text);args.output.mkdir()
    with (args.output/'results.json').open('x') as f:f.write(text)
    with (args.output/'groups.csv').open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
    lines=['# Empirical reselection absolute differences','','| Color | A | D | D_iid | Original to reselection | A-D [97.5% CI] | A-D_iid [97.5% CI] |','| --- | --- | --- | --- | --- | --- | --- |']
    for c,values in list(summary.items())+[('overall',overall)]:
        cells=[f'{values[k]["estimate"]:.4f}' for k in ['A','D','D_iid','original_to_reselection']]
        cells += [f'{values[k]["estimate"]:.4f} [{values[k]["ci97_5"][0]:.4f}, {values[k]["ci97_5"][1]:.4f}]' for k in ['A_minus_D','A_minus_D_iid']]
        lines.append('| '+c+' | '+' | '.join(cells)+' |')
    lines+=['',result['interpretation'],'','A averages the exact product-probability absolute difference of two independent empirical selections, first within each dictionary and image, then equally over dictionaries, images within color, and colors. D first compares dictionary pairs under the same validation draw b, then averages draws, pairs, images, and colors.','', '## Overall intervals','']
    for name,v in overall.items():lines.append(f'- {name} = {v["estimate"]:.6f} [{v["ci97_5"][0]:.6f}, {v["ci97_5"][1]:.6f}] (97.5% conditional scene interval).')
    with (args.output/'summary.md').open('x') as f:f.write('\n'.join(lines)+'\n')
    print(json.dumps(overall,indent=1))
if __name__=='__main__':main()