"""Post-hoc paired P1 main/non-target candidate sensitivity."""
import argparse,csv,hashlib,json,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
COLORS=['red','blue','green','yellow','purple','orange']
def matrix(rows,prefix):
    x=np.zeros((3,2));seen=set()
    for row in rows:
        name=row['condition']
        if not name.startswith(prefix+'_'):continue
        _,seed,rank=name.split('_');s=int(seed[1:])-1;k=int(rank[1:])-1
        if s not in range(3) or k not in range(2) or (s,k) in seen:raise ValueError('Duplicate/invalid cell')
        x[s,k]=float(row['target_effect']);seen.add((s,k))
    if len(seen)!=6:raise ValueError('Incomplete 3x2 cell')
    return x
def metrics(x):
    w=abs(x[...,0]-x[...,1]).mean(-1);b=np.mean([abs(x[...,a,0]-x[...,bb,0]) for a,bb in [(0,1),(0,2),(1,2)]],axis=0)
    return {'mean_effect':x.mean(axis=(-2,-1)),'W':w,'B':b,'G1':w-b}
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);args=p.parse_args();assert not args.output.exists();start=time.time()
    inputs={'p1/condition_details.csv':'81d8898fb8eaf39135da4ffdb82145fb3591c41ad5cd196707cfebee5cd15e6f','controls.json':'30a02001616252e5fcb4e3203b9fb569d946152858c49a128223b5e044536b5c','p1/groups.json':'d6ddd2d0482550916fa1acad2a0598203323c07d6caa3db4499c220488565e0d'}
    for n,h in inputs.items():assert sha(ROOT/n)==h
    with (ROOT/'p1/condition_details.csv').open(newline='') as f:rows=list(csv.DictReader(f))
    controls=json.loads((ROOT/'controls.json').read_text());groups=json.loads((ROOT/'p1/groups.json').read_text());rng=np.random.default_rng(2026121707);result={};draws={};details=[]
    for c in COLORS:
        for seed in ('1','2','3'):assert len({q['nontarget'] for q in controls['controls'][seed][c]})==2
        gs=sorted([g for g in groups if g['color']==c],key=lambda g:g['group_id']);values={}
        for kind in ['main','nontarget']:
            xs=np.stack([matrix([r for r in rows if r['group_id']==g['group_id']],kind) for g in gs]);values[kind]=metrics(xs)
        assert np.allclose(values['main']['G1'],[g['G_i'] for g in gs],rtol=0,atol=1e-12)
        values['main_minus_nontarget']={k:values['main'][k]-values['nontarget'][k] for k in values['main']}
        idx=rng.integers(40,size=(10000,40));result[c]={}
        for family,mm in values.items():
            result[c][family]={}
            for k,v in mm.items():
                b=v[idx].mean(1);draws.setdefault((family,k),[]).append(b);result[c][family][k]={'estimate':float(v.mean()),'ci97_5':np.quantile(b,[.0125,.9875]).tolist()}
                for i,g in enumerate(gs):details.append({'group_id':g['group_id'],'color':c,'family':family,'metric':k,'value':float(v[i])})
    overall={}
    for (family,k),v in draws.items():overall.setdefault(family,{})[k]={'estimate':float(np.mean([result[c][family][k]['estimate'] for c in COLORS])),'ci97_5':np.quantile(np.mean(v,axis=0),[.0125,.9875]).tolist()}
    output={'colors':result,'overall':overall,'seed':2026121707,'replicates':10000,'input_sha256':inputs,'seconds':time.time()-start,'note':'Post-hoc fixed control comparison. Non-target rank labels inherit paired main-candidate labels and are not true rankings. No population inference.'};text=json.dumps(output,indent=1,allow_nan=False);json.loads(text);args.output.mkdir()
    with (args.output/'results.json').open('x') as f:f.write(text)
    with (args.output/'groups.csv').open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(details[0]));w.writeheader();w.writerows(details)
    print(json.dumps(overall,indent=1))
if __name__=='__main__':main()