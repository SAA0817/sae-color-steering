"""Post-hoc paired control contrasts for fixed P2 directions."""
import argparse,csv,hashlib,json,time
from pathlib import Path
import numpy as np
from analyze_p2 import metrics,COLORS
ROOT=Path(__file__).resolve().parent

def matrix(rows,kind):
    result=np.zeros((3,3));seen=set()
    for row in rows:
        name=row['condition']
        if not name.startswith(kind+'_'):continue
        parts=name.split('_');a=int(parts[1][1:])-1;b=int(parts[2][1:])-(0 if kind=='random' else 1)
        if (a,b) in seen:raise ValueError('Duplicate matrix cell')
        if a not in range(3) or b not in range(3):raise ValueError('Invalid row/column')
        seen.add((a,b));result[a,b]=row['Y']
    if len(seen)!=9:raise ValueError('Incomplete matrix')
    return result

def summarize(x):
    cm,cd,g,_=metrics(x);return {'mean_Y':x.mean(axis=(-2,-1)),'CM':cm,'CD':cd,'G2':g}
def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,default=ROOT/'p2_controls');args=p.parse_args();assert not args.output.exists();start=time.time()
    expected={'p2/results.json':'9b407850bd2c9cad0ee56bf30a1be212fbb83e3bca8c9ed20d6903c015460ed1','p2/groups.json':'343e46f813fd26801b0c0907ffbe7f159f69f9ec81446012533f98a4e94fe02c','p2/conditions.json':'71f42715d73690c301901680495b5db9d107d2eb2d5ff3b74ba4f049885a0852','p2/semantic.json':'24463862f81905102857536bf1274eeabeb65c8299ffa9f609c89b04fbf69846'}
    for name,h in expected.items():assert hashlib.sha256((ROOT/name).read_bytes()).hexdigest()==h,name
    conditions=json.loads((ROOT/'p2/conditions.json').read_text());groups=json.loads((ROOT/'p2/groups.json').read_text());stored=json.loads((ROOT/'p2/results.json').read_text());grouped={g['group_id']:[r for r in conditions if r['group_id']==g['group_id']] for g in groups};rng=np.random.default_rng(2026121706);summaries={};draws={};detail=[]
    for color in COLORS:
        gs=sorted([g for g in groups if g['color']==color],key=lambda g:g['group_id']);values={k:summarize(np.stack([matrix(grouped[g['group_id']],k) for g in gs])) for k in ['main','random','nontarget']}
        assert np.allclose(values['main']['G2'],[g['G2'] for g in gs],rtol=0,atol=1e-12)
        for control in ['random','nontarget']:values['main_minus_'+control]={key:values['main'][key]-values[control][key] for key in values['main']}
        index=rng.integers(40,size=(10000,40));summaries[color]={}
        for family,metrics_by_name in values.items():
            summaries[color][family]={}
            for name,v in metrics_by_name.items():
                b=v[index].mean(1);draws.setdefault((family,name),[]).append(b);summaries[color][family][name]={'estimate':float(v.mean()),'ci97_5':np.quantile(b,[.0125,.9875]).tolist()}
                for i,g in enumerate(gs):detail.append({'group_id':g['group_id'],'color':color,'family':family,'metric':name,'value':float(v[i])})
    overall={}
    for (family,name),v in draws.items():overall.setdefault(family,{})[name]={'estimate':float(np.mean([summaries[c][family][name]['estimate'] for c in COLORS])),'ci97_5':np.quantile(np.mean(v,axis=0),[.0125,.9875]).tolist()}
    assert abs(overall['main']['G2']['estimate']-stored['overall_G2']['estimate'])<1e-12
    result={'colors':summaries,'overall':overall,'seed':2026121706,'replicates':10000,'input_sha256':expected,'seconds':time.time()-start,'note':'Post-hoc paired control contrasts. Three fixed random and three fixed non-target directions per color, not a population of directions or a new confirmatory hypothesis.'}
    text=json.dumps(result,indent=1,allow_nan=False);json.loads(text);args.output.mkdir()
    with (args.output/'results.json').open('x') as f:f.write(text)
    with (args.output/'groups.csv').open('x',newline='') as f:w=csv.DictWriter(f,fieldnames=list(detail[0]));w.writeheader();w.writerows(detail)
    print(json.dumps(overall,indent=1))
if __name__=='__main__':main()