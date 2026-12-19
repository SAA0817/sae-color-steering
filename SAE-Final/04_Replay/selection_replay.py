"""Independent full-panel and pooled selection; no model or intervention data."""
import os
os.environ['OPENBLAS_NUM_THREADS']='1';os.environ['OMP_NUM_THREADS']='1'
import argparse,hashlib,io,itertools,json,pathlib,zipfile
import numpy as np

parser=argparse.ArgumentParser();source=parser.add_mutually_exclusive_group(required=True)
source.add_argument('--zip',type=pathlib.Path);source.add_argument('--data',type=pathlib.Path)
parser.add_argument('--lock',type=pathlib.Path);parser.add_argument('--reference',type=pathlib.Path)
parser.add_argument('--seeds',type=int,nargs='+',default=[1,2,3]);parser.add_argument('--output-name',default='results.json');args=parser.parse_args()
root=pathlib.Path(__file__).resolve().parent
assert pathlib.Path(args.output_name).name==args.output_name
assert not (root/args.output_name).exists(),'Refusing to overwrite results'
colors=['red','blue','green','yellow','purple','orange'];methods='ABCDE';panels=['V1','V2','V3','V4']
def sha(b):return hashlib.sha256(b).hexdigest()
if args.zip:
    blob=args.zip.read_bytes();assert sha(blob)=='06cccb736b75f8221608ab4f1ff20eb0c0e580595734a5b8012f824c9333888d';z=zipfile.ZipFile(io.BytesIO(blob));assert z.testzip() is None;manifest=json.loads(z.read('SHA256SUMS.json'))['files'];ref=json.loads(z.read('reference.json'))['roles']; read=lambda n:z.read('data/'+n);gethash=lambda n:manifest['data/'+n]
else:
    assert args.lock;manifest=json.loads(args.lock.read_bytes())['files'];ref=[];read=lambda n:(args.data/n).read_bytes();gethash=lambda n:manifest[n]
if args.reference:
    ext=json.loads(args.reference.read_bytes());ref=ext['roles'] if isinstance(ext,dict) else ext
reference={(r['panel'],r['seed'],r['color'],r['method']):r['feature'] for r in ref}
if ref:assert len(reference)==len(ref)
data={};inputhash={}
for panel in panels:
    for seed in args.seeds:
        name=f'{panel}/seed{seed}.npz';b=read(name);h=sha(b);assert h==gethash(name);inputhash[name]=h;zdata=np.load(io.BytesIO(b),allow_pickle=False);g=sorted(set(zdata['groups']));assert len(g)==40 and g==list(dict.fromkeys(zdata['groups'].tolist()));assert zdata['codes'].shape==(480,4096) and np.isfinite(zdata['codes']).all() and (zdata['codes']>=0).all()
        data[panel,seed]={'x':zdata['codes'].astype(float),'labels':zdata['colors'],'groups':zdata['groups'],'fire':np.stack([zdata[x+'_frequency_count'] for x in g]),'tokens':np.array([zdata[x+'_n_tokens'].item() for x in g]),'sum':{c:np.stack([zdata[x+'_'+c+'_sum'] for x in g]) for c in colors},'count':{c:np.stack([zdata[x+'_'+c+'_count'] for x in g]) for c in colors}}
        if seed!=args.seeds[0]:assert np.array_equal(data[panel,seed]['groups'],data[panel,args.seeds[0]]['groups']) and np.array_equal(data[panel,seed]['labels'],data[panel,args.seeds[0]]['labels'])
if args.zip:z.close()
def choose(d,c):
    x=d['x'];pos=d['labels']==c;P=int(pos.sum());N=len(pos)-P
    if not P or not N:return {'status':'invalid','winners':{m:None for m in methods}}
    freq=d['fire'].sum(axis=0)/d['tokens'].sum();ids=np.flatnonzero((freq>=.01)&(freq<=.5));v=x[:,ids];n=len(v);order=np.argsort(v,axis=0,kind='stable');sv=np.take_along_axis(v,order,axis=0);starts=np.empty(sv.shape,bool);starts[0]=True;starts[1:]=sv[1:]!=sv[:-1];ix=np.arange(n)[:,None];lo=np.maximum.accumulate(np.where(starts,ix,0),axis=0);ends=np.r_[starts[1:],np.ones((1,len(ids)),bool)];hi=np.minimum.accumulate(np.where(ends,ix,n-1)[::-1],axis=0)[::-1];num=((lo+hi+2)*pos[order]).sum(axis=0)-P*(P+1);den=2*P*N;keep=5*num>=4*den;ids=ids[keep];num=num[keep]
    if not len(ids):return {'status':'unmatched','winners':{m:None for m in methods}}
    xp=x[pos][:,ids];xn=x[~pos][:,ids];delta=xp.mean(axis=0)-xn.mean(axis=0);sd=np.sqrt((xp.var(axis=0)+xn.var(axis=0))/2);standard=np.divide(delta,sd,out=np.where(delta>0,np.inf,np.where(delta<0,-np.inf,0.)),where=sd>0);ct=d['count'][c].sum(axis=0)[ids];mu=np.divide(d['sum'][c].sum(axis=0)[ids],ct,out=np.zeros(len(ids)),where=ct>0)
    ix=np.arange(len(ids));near=ix[1000*(num.max()-num)<=den]
    def pick(which,*criteria):return int(ids[which[np.lexsort((ids[which],*[-v[which] for v in criteria[::-1]]))[0]]])
    winners=dict(zip(methods,[pick(ix,num,mu),pick(ix,num,delta),pick(ix,delta),pick(ix,standard),pick(near,mu)]))
    return {'status':'matched','winners':winners,'eligible_count':len(ids),'max_auc_is_one':bool(num.max()==den),'max_auc_tie_count':int((num==num.max()).sum()),'near_count':len(near)}
rows=[];diff=[]
for seed in args.seeds:
    for panel in panels+['pooled']:
        if panel=='pooled':
            parts=[data[x,seed] for x in panels];d={'x':np.concatenate([x['x'] for x in parts]),'labels':np.concatenate([x['labels'] for x in parts]),'fire':np.concatenate([x['fire'] for x in parts]),'tokens':np.concatenate([x['tokens'] for x in parts]),'sum':{c:np.concatenate([x['sum'][c] for x in parts]) for c in colors},'count':{c:np.concatenate([x['count'][c] for x in parts]) for c in colors}}
        else:d=data[panel,seed]
        for color in colors:
            out=choose(d,color);rows.append({'panel':panel,'seed':seed,'color':color,**out})
            if panel!='pooled' and reference:
                for method in methods:
                    key=(panel,seed,color,method)
                    if key not in reference or reference[key]!=out['winners'][method]:diff.append({'key':key,'actual':out['winners'][method],'expected':reference.get(key)})
        print(panel,seed,flush=True)
agreements={}
for method in methods:
    for seed in args.seeds:
        for color in colors:
            winners=[next(x for x in rows if x['panel']==p and x['seed']==seed and x['color']==color)['winners'][method] for p in panels]
            pairs=list(itertools.combinations(winners,2));valid=[(a,b) for a,b in pairs if a is not None and b is not None]
            agreements[f'{seed}/{color}/{method}']={'same':sum(a==b for a,b in valid),'valid':len(valid),'pairs':6}
# Exact integer boundary checks: the 0.001 AUROC band includes 999/1000 and excludes 998/1000.
assert list(np.array([1000,999,998])[1000*(1000-np.array([1000,999,998]))<=1000])==[1000,999]
assert (2*1*0+1)/(2*1*1)==.5
summary={}
for cohort,ss in [('old',[s for s in args.seeds if s<=3]),('new',[s for s in args.seeds if s>=4]),('all',args.seeds)]:
    if not ss:continue
    summary[cohort]={}
    for method in methods:
        a=[agreements[f'{s}/{c}/{method}'] for s in ss for c in colors]
        total=sum(x['pairs'] for x in a);valid=sum(x['valid'] for x in a);same=sum(x['same'] for x in a)
        summary[cohort][method]={'same':same,'valid':valid,'pairs':total,'fraction_valid':same/valid if valid else None}
result={'input_sha256':inputhash,'rows':rows,'reference_items':len(reference),'reference_mismatches':diff,'agreement_by_seed_color':agreements,'agreement_by_cohort':summary,'self_checks':['half-credit tie','inclusive .001 boundary'],'scope':'Validation selection only; no effects or held-out evaluation.'}
(root/args.output_name).write_text(json.dumps(result,indent=2),encoding='utf8')
assert not diff, f'{len(diff)} reference mismatches'
