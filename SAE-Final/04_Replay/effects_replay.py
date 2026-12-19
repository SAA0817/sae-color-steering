"""Independent P4 readout audit; synthetic test or explicitly locked formal inputs."""
import argparse, hashlib, itertools, json, math, pathlib
import numpy as np

COLORS=['red','blue','green','yellow','purple','orange'];METHODS='ABCDE';PANELS=['V1','V2','V3','V4']
def require(ok,msg):
    if not ok:raise ValueError(msg)
def margin(score,target):
    lp=score['log_probs'] if 'log_probs' in score else score['logits'];candidates=score['candidates'];require(len(candidates)==6 and len(set(candidates))==6 and set(lp)==set(candidates),'six candidates required');v=np.array([lp[c] for c in candidates],dtype=float);require(np.isfinite(v).all() and target in lp,'invalid score');others=[lp[c] for c in candidates if c!=target];q=max(others);m=lp[target]-q-math.log(sum(math.exp(x-q) for x in others));best=max(candidates,key=lambda c:lp[c]);require(score['prediction']==best,'prediction mismatch or ambiguous tie policy');return m,best
def metrics(x,ids,seeds):
    # x and ids: image, method, panel, dictionary
    ii=[s-1 for s in seeds];w=np.zeros((len(x),5));b=np.zeros_like(w);same=np.zeros_like(w);different_sum=np.zeros_like(w)
    for j in range(5):
        diffs=[];id_diff=[];between=[]
        for s in ii:
            for a,c in itertools.combinations(range(4),2):
                gap=np.abs(x[:,j,a,s]-x[:,j,c,s]);unequal=ids[j,a,s]!=ids[j,c,s];require(unequal or np.all(gap<1e-12),'same ID has unequal effects');diffs.append(gap);id_diff.append(unequal)
        for panel in range(4):
            for s,t in itertools.combinations(ii,2):between.append(np.abs(x[:,j,panel,s]-x[:,j,panel,t]))
        w[:,j]=np.mean(diffs,axis=0);b[:,j]=np.mean(between,axis=0);same[:,j]=1-np.mean(id_diff)
        if any(id_diff):different_sum[:,j]=np.mean([gap for gap,d in zip(diffs,id_diff) if d],axis=0)
        require(np.allclose(w[:,j],(1-same[:,j])*different_sum[:,j],atol=1e-12),'ID decomposition failed')
    return {'W':w,'B':b,'same_id_fraction':same,'different_id_mean_gap':different_sum,'mean_effect':x[:,:,:,ii].mean(axis=(2,3))}
def pooled_gap(w,same):
    """Mean gap over all different-ID pairs; caller supplies equally weighted pair means."""
    denominator=1-same
    return np.divide(w,denominator,out=np.full(np.shape(w),np.nan,dtype=float),where=denominator>0)
def audit(manifest,plan,records,record_hashes,conditions):
    groups=manifest['groups'];bycolor={c:[] for c in COLORS};ids=np.empty((6,5,4,6),int)
    roles=plan['roles'];require(len(roles)==720,'expected 720 roles');mapping={(r['color'],r['method'],r['panel'],r['seed']):r['feature'] for r in roles};require(len(mapping)==720,'duplicate role')
    for ci,c in enumerate(COLORS):
        for j,m in enumerate(METHODS):
            for k,p in enumerate(PANELS):
                for s in range(1,7):ids[ci,j,k,s-1]=mapping[c,m,p,s]
    seen=set();readout_error=0.;flips=np.zeros(3,int);physical=0
    for g in groups:
        gid=g['group_id'];c=g['concept'];require(gid not in seen and c in bycolor,'duplicate or unknown group');seen.add(gid);path=records/(gid+'.json');raw=path.read_bytes();require(hashlib.sha256(raw).hexdigest()==record_hashes[gid],'record hash mismatch');a=json.loads(raw);require(a['group']==g,'group metadata mismatch');recs={v['condition']:v for v in a['conditions']};require(len(recs)==len(a['conditions']) and set(recs)==set(conditions[gid]),'condition inventory mismatch')
        scenes={v['variant']:v for v in g['scenes']}
        if 'image_sha256' in a:require(a['image_sha256']==scenes['base']['image_sha256'],'base image binding mismatch')
        if 'target_recolor_sha256' in a:require(a['target_recolor_sha256']==scenes['target_recolor']['image_sha256'],'target image binding mismatch')
        base=recs['baseline']['scores'];side=g['edited_side'];scene=next(v for v in g['scenes'] if v['variant']=='base');targets=[c,scene['objects'][1-side]['color'],scene['objects'][side]['shape']];bm=[];bp=[]
        for s,t in zip(base,targets):v,best=margin(s,t);bm.append(v);bp.append(best)
        effects={};effect_flips={}
        for r in a['conditions']:
            require(len(r['scores'])==3 and len(r['effect'])==3,'three readouts required');delta=[];row_flips=[]
            for j,(score,t) in enumerate(zip(r['scores'],targets)):
                val,pred=margin(score,t);readout_error=max(readout_error,abs(val-score['margin']),abs((val-bm[j])-r['effect'][j]));delta.append(val-bm[j])
                row_flips.append(pred!=bp[j])
                if r['kind']=='main':flips[j]+=pred!=bp[j]
            if r['kind']=='main':
                key=(r['seed'],r['feature']);require(key not in effects,'duplicate physical edit');effects[key]=delta;effect_flips[key]=row_flips;physical+=1
        ci=COLORS.index(c);expected={(s,int(ids[ci,j,k,s-1])) for s in range(1,7) for j in range(5) for k in range(4)};require(set(effects)==expected,'deduplicated main edit inventory mismatch');x=np.empty((5,4,6));sideeffects=np.empty((5,4,6,2));role_flips=np.empty((5,4,6,3))
        for j in range(5):
            for k in range(4):
                for s in range(6):
                    key=(s+1,int(ids[ci,j,k,s]));value=effects[key];x[j,k,s]=value[0];sideeffects[j,k,s]=np.abs(value[1:]);role_flips[j,k,s]=effect_flips[key]
        bycolor[c].append((x,sideeffects,role_flips))
    ns=[len(bycolor[c]) for c in COLORS];require(len(set(ns))==1 and ns[0]>0,'unequal color group counts');require(set(record_hashes)==seen and set(conditions)==seen,'record inventory mismatch');n=ns[0];require(readout_error<1e-6,'stored score/effect disagreement')
    results={};rng=np.random.default_rng(2026121804);indices=rng.integers(n,size=(10000,6,n),dtype=np.int64)
    for name,seeds in [('old',[1,2,3]),('new',[4,5,6]),('all',[1,2,3,4,5,6])]:
        per=[]
        for ci,c in enumerate(COLORS):
            x=np.stack([v[0] for v in bycolor[c]]);item=metrics(x,ids[ci],seeds);ii=[s-1 for s in seeds];side=np.stack([v[1] for v in bycolor[c]]);flip=np.stack([v[2] for v in bycolor[c]]);item['other_abs']=side[:,:,:,ii,0].mean(axis=(2,3));item['shape_abs']=side[:,:,:,ii,1].mean(axis=(2,3))
            for q in range(3):item[f'flip_q{q}']=flip[:,:,:,ii,q].mean(axis=(2,3))
            per.append(item)
        entry={}
        for measure in ['W','B','mean_effect','same_id_fraction','other_abs','shape_abs','flip_q0','flip_q1','flip_q2']:
            a=np.stack([v[measure] for v in per]);point=a.mean(axis=(0,1));boot=np.stack([a[k][indices[:,k]].mean(axis=1) for k in range(6)],axis=1).mean(axis=1);delta=boot[:,2]-boot[:,0];entry[measure]={'methods':point.tolist(),'C_minus_A':float(point[2]-point[0]),'CI97_5':np.quantile(delta,[.0125,.9875],method='linear').tolist()}
        # Pool numerator and number of differing pairs across colors, not conditional means.
        w=np.stack([v['W'] for v in per]);same=np.stack([v['same_id_fraction'] for v in per]);wp=w.mean(axis=(0,1));sp=same.mean(axis=(0,1));wg=np.stack([w[k][indices[:,k]].mean(axis=1) for k in range(6)],axis=1).mean(axis=1);sg=np.stack([same[k][indices[:,k]].mean(axis=1) for k in range(6)],axis=1).mean(axis=1);pg=pooled_gap(wp,sp);bg=pooled_gap(wg,sg);delta=bg[:,2]-bg[:,0];entry['different_id_mean_gap']={'methods':[None if np.isnan(v) else float(v) for v in pg],'pooled_numerator_W':wp.tolist(),'pooled_denominator_different_fraction':(1-sp).tolist(),'C_minus_A':None if np.isnan(pg[2]) or np.isnan(pg[0]) else float(pg[2]-pg[0]),'CI97_5':None if np.isnan(delta).any() else np.quantile(delta,[.0125,.9875],method='linear').tolist()}
        single={}
        for s in seeds:
            percolor=[]
            for c in COLORS:
                arr=np.stack([v[0] for v in bycolor[c]]);percolor.append(np.stack([np.mean([abs(arr[:,j,u,s-1]-arr[:,j,v,s-1]) for u,v in itertools.combinations(range(4),2)],axis=0) for j in range(5)],axis=1))
            one=np.stack(percolor);single[str(s)]={'W_methods':one.mean(axis=(0,1)).tolist(),'W_C_minus_A':float(one[:,:,2].mean()-one[:,:,0].mean())}
        entry['single_seed_W']=single
        results[name]=entry
    return {'groups':len(groups),'physical_main':physical,'role_scene_mappings':len(groups)*len(METHODS)*len(PANELS)*6,'readout_max_error':readout_error,'physical_main_flips_by_question':flips.tolist(),'cohorts':results,'note':'Conditional scene bootstrap; fixed dictionaries and panels.'}
def selftest():
    x=np.zeros((2,5,4,6));ids=np.zeros((5,4,6),int);r=metrics(x,ids,[4,5,6]);require(np.all(r['W']==0),'same ID synthetic');ids[:,1,:]=1;x[:,:,1,:]=2;r=metrics(x,ids,[4,5,6]);require(np.allclose(r['W'],1),'different ID synthetic');order=[2,0,1];d={'b':2,'a':1,'c':3};require([d[k] for k in sorted(d)]==[1,2,3] and sorted(order)==[0,1,2],'reordering synthetic');
    try:margin({'log_probs':{'a':0},'candidates':['a'],'prediction':'a'},'a')
    except ValueError:pass
    else:raise AssertionError('missing candidates accepted')
    from unittest.mock import patch
    roles=[{'color':c,'method':m,'panel':p,'seed':s,'feature':s+(6 if m=='C' and ((c=='red' and p in ('V2','V3')) or (c=='blue' and p=='V2')) else 0)} for c in COLORS for m in METHODS for p in PANELS for s in range(1,7)]
    groups=[];blobs={};hashes={};inventory={};shapes=['circle','square','triangle','pentagon','hexagon','star']
    def score(candidates,target,strength):
        lp={k:(strength if k==target else 0.) for k in candidates};return {'candidates':candidates,'log_probs':lp,'prediction':target,'margin':margin({'candidates':candidates,'log_probs':lp,'prediction':target},target)[0]}
    for c in COLORS:
        other=next(k for k in COLORS if k!=c)
        for i in range(2):
            gid=c+str(i);group={'group_id':gid,'concept':c,'edited_side':0,'scenes':[{'variant':'base','objects':[{'color':other,'shape':'circle'},{'color':other,'shape':'square'}]}]};groups.append(group);targets=[c,other,'circle'];base=[score(COLORS,c,1),score(COLORS,other,1),score(shapes,'circle',1)];recs=[{'condition':'baseline','kind':'baseline','scores':base,'effect':[0,0,0]}]
            for seed in range(1,7):
                for feat in ((seed,seed+6) if c in ('red','blue') else (seed,)):
                    sc=[score(COLORS,c,1+feat/10),base[1],base[2]];recs.append({'condition':f'main_s{seed}_f{feat}','kind':'main','seed':seed,'feature':feat,'scores':sc,'effect':[sc[0]['margin']-base[0]['margin'],0,0]})
            raw=json.dumps({'group':group,'conditions':recs}).encode();blobs[gid+'.json']=raw;hashes[gid]=hashlib.sha256(raw).hexdigest();inventory[gid]=[r['condition'] for r in recs]
    with patch.object(pathlib.Path,'read_bytes',lambda self:blobs[self.name]):
        first=audit({'groups':groups},{'roles':roles},pathlib.Path('synthetic'),hashes,inventory)
        second=audit({'groups':list(reversed(groups))},{'roles':list(reversed(roles))},pathlib.Path('synthetic'),hashes,inventory)
        require(first['groups']==12 and first['physical_main']==96 and first['role_scene_mappings']==12*120 and np.allclose(first['cohorts']['new']['W']['methods'],second['cohorts']['new']['W']['methods']),'full synthetic reorder')
        cg=first['cohorts']['new']['different_id_mean_gap'];require(abs(cg['methods'][2]-.6)<1e-12 and abs(cg['pooled_denominator_different_fraction'][2]-7/36)<1e-12 and abs(cg['pooled_numerator_W'][2]-(7/36)*.6)<1e-12,'synthetic unequal-color pooled audit')
        bad={k:list(v) for k,v in inventory.items()};bad[groups[0]['group_id']].pop()
        try:audit({'groups':groups},{'roles':roles},pathlib.Path('synthetic'),hashes,bad)
        except ValueError:pass
        else:raise AssertionError('missing condition accepted')
    # Hand calculation: two colors with 1/6 and 3/6 changing pairs, one zero-change color;
    # pooled numerator=(2+12+0)/18, denominator=(1+3+0)/18, conditional mean=3.5.
    manual=pooled_gap(np.mean([2/6,12/6,0]),np.mean([5/6,3/6,1]));require(abs(manual-3.5)<1e-12,'unequal-color pooled gap')
    require(np.isnan(pooled_gap(np.array(0.),np.array(1.))),'all-identical conditional gap must be NA')
    require(first['cohorts']['new']['different_id_mean_gap']['methods'][0] is None and first['cohorts']['new']['different_id_mean_gap']['C_minus_A'] is None,'NA difference propagation')
    print('PASS synthetic pooled unequal/zero ID, all-zero NA, 120 roles/group, reorder and missing')
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--self-test',action='store_true');parser.add_argument('--manifest',type=pathlib.Path);parser.add_argument('--plan',type=pathlib.Path);parser.add_argument('--records',type=pathlib.Path);parser.add_argument('--lock',type=pathlib.Path);args=parser.parse_args()
    if args.self_test:selftest();return
    require(all([args.manifest,args.plan,args.records,args.lock]),'formal input paths and lock required');lock=json.loads(args.lock.read_bytes());require({p.stem for p in args.records.glob('*.json')}==set(lock['record_sha256']),'record directory inventory mismatch')
    for k,path in [('manifest',args.manifest),('plan',args.plan)]:require(hashlib.sha256(path.read_bytes()).hexdigest()==lock[k+'_sha256'],k+' hash mismatch')
    print(json.dumps(audit(json.loads(args.manifest.read_bytes()),json.loads(args.plan.read_bytes()),args.records,lock['record_sha256'],lock['conditions']),indent=2,allow_nan=False))
if __name__=='__main__':main()
