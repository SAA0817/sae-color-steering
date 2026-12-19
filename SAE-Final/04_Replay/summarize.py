"""Recompute validation recognition and split summaries from cached arrays only."""
import hashlib,itertools,json,pathlib
import numpy as np
ROOT=pathlib.Path(__file__).resolve().parent;colors=['red','blue','green','yellow','purple','orange'];methods='ABCDE'
roles=json.loads((ROOT/'roles.json').read_bytes())['roles'];lock=json.loads((ROOT/'lock.json').read_bytes())['files'];assert len(roles)==720
data={}
for panel in ['V1','V2','V3','V4']:
    for seed in range(1,7):
        key=f'{panel}/seed{seed}.npz';path=ROOT/'validation'/key;assert hashlib.sha256(path.read_bytes()).hexdigest()==lock[key];z=np.load(path,allow_pickle=False);data[panel,seed]=(z['codes'],z['colors'])
cross={cohort:{m:[] for m in methods} for cohort in ('old','new','all')}
for role in roles:
    for panel in ['V1','V2','V3','V4']:
        if panel==role['panel']:continue
        x,labels=data[panel,role['seed']];pos=labels==role['color'];v=x[:,role['feature']];p=v[pos];n=np.sort(v[~pos]);assert len(p) and len(n);lo=np.searchsorted(n,p,'left');hi=np.searchsorted(n,p,'right');value=float((lo.sum()+.5*(hi-lo).sum())/(len(p)*len(n)));cross['old' if role['seed']<=3 else 'new'][role['method']].append(value);cross['all'][role['method']].append(value)
out={'other_panel_AUROC':{group:{m:{'n':len(v),'mean':float(np.mean(v))} for m,v in values.items()} for group,values in cross.items()},'splits':{},'case_studies':{}}
for cohort in ['old','new']:
    with np.load(ROOT/f'{cohort}_selections.npz',allow_pickle=False) as z:perms=z['permutations'];selected=z['selected']
    with np.load(ROOT/f'{cohort}_heldout.npz',allow_pickle=False) as z:auc=z['auc']
    assert perms.shape==(200,160) and selected.shape==auc.shape==(200,2,3,3,6,5)
    rng=np.random.default_rng(2026121801);assert np.array_equal(perms,np.array([rng.permutation(160) for _ in range(200)]));assert all(len(set(row.tolist()))==160 for row in perms)
    out['splits'][cohort]={}
    for k,size in enumerate((20,40,80)):
        out['splits'][cohort][str(size)]={}
        for j,m in enumerate(methods):
            left=selected[:,0,k,:,:,j];right=selected[:,1,k,:,:,j];valid=(left>=0)&(right>=0);v=auc[:,:,k,:,:,j];ok=np.isfinite(v);out['splits'][cohort][str(size)][m]={'same_count':int((valid&(left==right)).sum()),'pair_denominator':int(valid.size),'both_valid':int(valid.sum()),'AUROC_mean':float(v[ok].mean()) if ok.any() else None,'AUROC_n':int(ok.sum())}
    same=(selected[:,0]>=0)&(selected[:,1]>=0)&(selected[:,0]==selected[:,1]);out['splits'][cohort]['C40_minus_A80_same_ID']=float(same[:,1,:,:,2].mean()-same[:,2,:,:,0].mean())
    if cohort=='new':
        for name,si,ci in [('S4_yellow',0,3),('S5_orange',1,5)]:out['case_studies'][name]={m:{'n':int(np.isfinite(auc[:,:,1,si,ci,j]).sum()),'mean':float(np.nanmean(auc[:,:,1,si,ci,j]))} for j,m in enumerate(methods)}
print(json.dumps(out,indent=2))
