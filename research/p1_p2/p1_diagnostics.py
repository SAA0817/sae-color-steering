"""Post-hoc rank mechanism and independent behavioral diagnosis, CPU only."""
import argparse,collections,hashlib,json,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
COLORS=['red','blue','green','yellow','purple','orange']
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def load(p):return json.loads(p.read_text(encoding='utf-8'))
def stats(z,c,feature,weights,groups):
    scores=z['codes'][:,feature];positive=z['colors']==c;gidx=np.array([groups.index(g) for g in z['groups']])
    pp=np.flatnonzero(positive);nn=np.flatnonzero(~positive)
    comparison=2*(scores[pp,None]>scores[nn])+ (scores[pp,None]==scores[nn])
    matrix=np.zeros((40,40),dtype=np.int64)
    np.add.at(matrix,(gidx[pp,None],gidx[nn][None,:]),comparison)
    pos=np.bincount(gidx[pp],minlength=40);neg=np.bincount(gidx[nn],minlength=40)
    u=np.einsum('bi,ij,bj->b',weights,matrix,weights,optimize=True)
    denom=2*(weights@pos)*(weights@neg)
    auc=u/denom
    fire=np.array([z[g+'_frequency_count'][feature] for g in groups]);nt=np.array([int(z[g+'_n_tokens']) for g in groups])
    sums=np.array([z[g+'_'+c+'_sum'][feature] for g in groups]);counts=np.array([z[g+'_'+c+'_count'][feature] for g in groups])
    count=weights@counts;total=weights@sums
    mean=np.divide(total,count,out=np.zeros_like(total),where=count>0)
    return {'frequency':weights@fire/(weights@nt),'auc':auc,'mean':mean,'u':u,'denom':denom,'zero_active':int((count==0).sum())}
def main():
    parser=argparse.ArgumentParser();parser.add_argument("--output",type=Path,required=True);args=parser.parse_args();assert not args.output.exists(),"Output exists"
    start=time.time();fp=ROOT/'selection_full/replay.json';assert sha(fp)=='83d8528681d9f06c008e9fa6af49197487a9df00584cc48509691dbf8bb9d88f'
    full=load(fp);frozen=load(ROOT.parent/'sae-seed-consistency/frozen/matching.json');groups=full['group_order'];w=np.asarray(full['weights'],dtype=np.int64)
    classification={};all_counts=collections.Counter();outside_counts=collections.Counter();red={};input_hashes={}
    for seed in (1,2,3):
        path=ROOT/'validation'/f'seed{seed}.npz';input_hashes[str(seed)]=sha(path);assert sha(path)==full['input_sha256'][str(seed)]
        with np.load(path,allow_pickle=False) as z:
            for c in COLORS:
                row=frozen['per_seed'][str(seed)]['colors'][c];first=row['feature'];pair={first,row['runner_up']}
                selected=full['raw'][str(seed)][c]['selected'];assert all(x is not None for x in selected)
                cache={f:stats(z,c,f,w,groups) for f in set(selected)|{first}};counts=collections.Counter();out=collections.Counter()
                for b,f in enumerate(selected):
                    original=cache[first];chosen=cache[f]
                    assert .01<=chosen['frequency'][b]<=.5 and chosen['auc'][b]>=.8
                    if f==first:reason='unchanged'
                    elif not .01<=original['frequency'][b]<=.5:reason='original_ineligible'
                    elif chosen['u'][b]>original['u'][b]:reason='higher_auc'
                    elif chosen['u'][b]==original['u'][b] and chosen['mean'][b]>original['mean'][b]:reason='auc_tie_active_mean'
                    elif chosen['u'][b]==original['u'][b] and chosen['mean'][b]==original['mean'][b] and f<first:reason='full_tie_index'
                    else:raise AssertionError((seed,c,b,f,'Rule contradiction'))
                    counts[reason]+=1;all_counts[reason]+=1
                    if f not in pair:out[reason]+=1;outside_counts[reason]+=1
                classification[f'{c}_s{seed}']={'all':dict(counts),'outside_pair':dict(out)}
                if seed==2 and c=='red':
                    scores=z['codes'];pos=np.flatnonzero(z['colors']==c);neg=np.flatnonzero(z['colors']!=c)
                    inversions=np.argwhere(scores[pos,3364,None]<scores[neg,3364][None,:])
                    pairs=[{'positive_group':str(z['groups'][pos[a]]),'negative_group':str(z['groups'][neg[b]])} for a,b in inversions]
                    idx=[groups.index(g) for g in ['g0006','g0173']];missing=(w[:,idx[0]]==0)|(w[:,idx[1]]==0)
                    selected_array=np.asarray(selected)
                    red={'positive_objects':len(pos),'negative_objects':len(neg),'inversions_3364':pairs,'missing_either_count':int(missing.sum()),'missing_either_winners':dict(collections.Counter(map(str,selected_array[missing]))),'both_present_winners':dict(collections.Counter(map(str,selected_array[~missing]))),'theory_missing_either':2*(39/40)**40-(38/40)**40,'delete_group':{}}
                    for g in ['g0006','g0173']:
                        ww=np.ones((1,40),dtype=np.int64);ww[0,groups.index(g)]=0
                        red['delete_group'][g]={str(f):{k:float(v[0]) for k,v in stats(z,c,f,ww,groups).items() if k in ('frequency','auc','mean')} for f in [719,3364]}
    assert sha(ROOT/'p1/groups.json')=='d6ddd2d0482550916fa1acad2a0598203323c07d6caa3db4499c220488565e0d'
    assert sha(ROOT/'p1/results.json')=='972e592a192c312b4f8dec1637916053cde7b59ccbee8a0b9b9d357f49cd5821'
    assert sha(ROOT/'p1_full/results.json')=='c0c11778a67b7c0eb47ec6014d146d24a0fcb108bde856dd15e76be4176e6ad6'
    assert sha(ROOT.parent/'sae-seed-consistency/frozen/matching.json')=='9f637df937e188e3c2d05e59c3fc8f9abc2a955eb432065f564891f4de9dee13'
    primary_hashes=load(ROOT/'p1/results.json') # hashes are stored in groups table
    primary_hashes={g['group_id']:g['sha256'] for g in load(ROOT/'p1/groups.json')}
    extra_hashes={Path(p).name:h for p,h in load(ROOT/'p1_full/results.json')['extra_hashes'].items()}
    behavior={};all_group_min=[]
    for kind,folder,prefix in [('main','formal_json/formal','main_'),('extra','extra_json/formal','extra_')]:
        effects=[];gaps=[];flips=0;original_correct=0;baseline_correct=0;percolor=collections.defaultdict(list);source_hashes={}
        for p in sorted((ROOT/folder).glob('*.json')):
            expected=primary_hashes[p.stem] if kind=='main' else extra_hashes[p.name];assert sha(p)==expected;source_hashes[p.name]=expected
            d=load(p);g=d['group'];c=g['concept'];side=g['edited_side'];objs=next(s['objects'] for s in g['scenes'] if s['variant']=='base');rows={q['condition']:q for q in d['conditions']};base=rows['baseline']['scores'][0]['log_probs'];basepred=max(base,key=base.get);localgaps=[]
            for name,row in rows.items():
                if not name.startswith(prefix):continue
                lp=row['scores'][0]['log_probs'];other=[v for k,v in lp.items() if k!=c];gap=max(other)-lp[c]
                def margin(v):
                    a=np.array([x for k,x in v.items() if k!=c]);m=a.max();return v[c]-m-np.log(np.exp(a-m).sum())
                effect=margin(lp)-margin(base);assert abs(effect-row['effect'][0])<1e-7
                pred=max(lp,key=lp.get);effects.append(effect);gaps.append(gap);localgaps.append(gap);flips+=int(pred!=basepred);original_correct+=int(pred==objs[side]['color']);baseline_correct+=int(basepred==objs[side]['color']);percolor[c].append({'effect':effect,'gap':gap,'changed':pred!=basepred,'original_correct':pred==objs[side]['color']})
            if kind=='main':all_group_min.append(min(localgaps))
        behavior[kind]={'n':len(effects),'positive':int((np.array(effects)>0).sum()),'changed_answer':flips,'original_color_correct':original_correct,'baseline_original_correct_repeated_conditions':baseline_correct,'gap_min':float(np.min(gaps)),'gap_median':float(np.median(gaps)),'gap_mean':float(np.mean(gaps)),'bycolor':{c:{'n':len(v),'positive':sum(x['effect']>0 for x in v),'changed':sum(x['changed'] for x in v),'original_correct':sum(x['original_correct'] for x in v),'gap_median':float(np.median([x['gap'] for x in v]))} for c,v in percolor.items()},'input_hashes':source_hashes}
    behavior['main']['median_group_min_gap']=float(np.median(all_group_min))
    assert behavior['main']['positive']==1427 and behavior['extra']['positive']==639
    result={'classification':classification,'all_counts':dict(all_counts),'outside_counts':dict(outside_counts),'red_seed2':red,'behavior':behavior,'validation_sha':input_hashes,'script_sha':sha(Path(__file__)),'seconds':time.time()-start,'posthoc':True}
    xx=np.array([g['X'] for g in load(ROOT/'p1/groups.json')])
    W=np.abs(xx[:,:,0]-xx[:,:,1]).mean(1)
    B1=np.mean([abs(xx[:,a,0]-xx[:,b,0]) for a,b in [(0,1),(0,2),(1,2)]],axis=0)
    B2=np.mean([abs(xx[:,a,1]-xx[:,b,1]) for a,b in [(0,1),(0,2),(1,2)]],axis=0)
    Bmix=np.mean([abs(xx[:,a,k]-xx[:,b,l]) for a,b in [(0,1),(0,2),(1,2)] for k in (0,1) for l in (0,1)],axis=0)
    result['forced_rank_sensitivity']={'W':float(W.mean()),'B1':float(B1.mean()),'B2':float(B2.mean()),'B_rank':float(((B1+B2)/2).mean()),'B_mix':float(Bmix.mean()),'W_minus_B_rank':float((W-(B1+B2)/2).mean()),'W_minus_B_mix':float((W-Bmix).mean()),'iid_rank_within_expected_difference':float(W.mean()/2)}
    serialized=json.dumps(result,indent=1,allow_nan=False,default=lambda x:x.item() if isinstance(x,np.generic) else (_ for _ in ()).throw(TypeError(type(x).__name__)))
    restored=json.loads(serialized);assert sum(restored['all_counts'].values())==18000
    assert restored['behavior']['main']['positive']==1427 and restored['behavior']['extra']['positive']==639
    output=args.output;assert not output.exists();output.mkdir(parents=True)
    with (output/'diagnostics.json').open('x') as f:f.write(serialized)
    text=['# P1离线诊断','',f'规则分类合计 {dict(all_counts)}。',f'红色S2缺任一受影响组共{red["missing_either_count"]}次，胜者为{red["missing_either_winners"]}。','', '| 主格 | n | 正向 | 改答 | 原色正确 | gap最小/中位数/均值 |','| --- | --- | --- | --- | --- | --- |']
    for k in ['main','extra']:
        b=behavior[k];text.append(f'| {k} | {b["n"]} | {b["positive"]} | {b["changed_answer"]} | {b["original_color_correct"]} | {b["gap_min"]:.3f}/{b["gap_median"]:.3f}/{b["gap_mean"]:.3f} |')
    with (output/'summary.md').open('x',encoding='utf-8') as f:f.write('\n'.join(text)+'\n')
    print('Diagnostic export complete')
if __name__=='__main__':main()