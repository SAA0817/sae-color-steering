"""Optional CPU selection replay. Never run on pilot or before formal analysis."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
COLORS=['red','blue','green','yellow','purple','orange']
SEED=2026121702

def check(x,msg):
 if not x:raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def resampling(n=40,b=1000,seed=SEED):
 rng=np.random.default_rng(seed);draw=rng.integers(n,size=(b,n))
 return np.stack([np.bincount(row,minlength=n) for row in draw])
def auc_weighted(scores,positive,weights):
 """Exact weighted Mann-Whitney, tie half credit. Memory O(objects)."""
 pos=np.asarray(positive,bool);w=np.asarray(weights,np.int64)
 npos=w[pos].sum();nneg=w[~pos].sum()
 if npos==0 or nneg==0:return np.nan
 order=np.argsort(scores,kind='stable');v=np.asarray(scores)[order];p=pos[order];ww=w[order]
 starts=np.flatnonzero(np.r_[True,v[1:]!=v[:-1]]);ends=np.r_[starts[1:],len(v)]
 prior=0;twice=0
 for a,b in zip(starts,ends):
  pw=int(ww[a:b][p[a:b]].sum());nw=int(ww[a:b][~p[a:b]].sum())
  twice+=pw*(2*prior+nw);prior+=nw
 return twice/(2*int(npos)*int(nneg))
def choose(scores,positive,object_weights,frequency,active_sum,active_count,ids,eligibility=True):
 valid=(frequency>=.01)&(frequency<=.5) if eligibility else np.ones(len(ids),bool)
 candidates=[];zero=0
 for j,feature in enumerate(ids):
  if not valid[j]:continue
  auc=auc_weighted(scores[:,j],positive,object_weights)
  if not np.isfinite(auc):return None,'invalid',0
  mu=active_sum[j]/active_count[j] if active_count[j]>0 else 0.
  zero+=int(active_count[j]==0)
  candidates.append((-auc,-mu,int(feature)))
 if not candidates:return None,'unmatched',zero
 best=min(candidates)
 if eligibility and -best[0]<.8:return None,'unmatched',zero
 return best[2],'matched',zero

def decomposition(y):
 """Population denominators B and 3, valid shared finite table."""
 y=np.asarray(y,float);check(y.ndim==2 and y.shape[0]==3 and np.isfinite(y).all(),'Y shape')
 vp=float(y.var(1).mean());vd=float(y.mean(1).var());total=float(y.var())
 check(abs(total-vp-vd)<1e-10,'Variance identity')
 residual=y-y.mean(1,keepdims=True)-y.mean(0,keepdims=True)+y.mean()
 return {'V_pick':vp,'V_dict':vd,'sqrt_V_pick':vp**.5,'sqrt_V_dict':vd**.5,'total_variance':total,'identity_error':total-vp-vd,'interaction_variance':float((residual**2).mean())}

def replay_seed(path,frozen_seed,weights,full=False):
 with np.load(path,allow_pickle=False) as z:
  scores=z['codes'];labels=z['colors'];object_groups=z['groups'];groups=sorted(set(object_groups))
  check(len(groups)==weights.shape[1],'Group count')
  group_index=np.array([groups.index(g) for g in object_groups]);ow=weights[:,group_index]
  fires=np.stack([z[g+'_frequency_count'] for g in groups]);nt=np.array([int(z[g+'_n_tokens']) for g in groups])
  output={}
  for c in COLORS:
   positive=labels==c;psum=np.stack([z[g+'_'+c+'_sum'] for g in groups]);pcount=np.stack([z[g+'_'+c+'_count'] for g in groups])
   ids=np.arange(scores.shape[1]) if full else np.array([frozen_seed[c]['feature'],frozen_seed[c]['runner_up']])
   ss=scores[:,ids];fs=fires[:,ids];sums=psum[:,ids];counts=pcount[:,ids]
   selected=[];statuses=[];zero=0
   # Original sample is always verified before bootstrap. Rank2 is fixed-eligibility only.
   original_frequency=fs.sum(0)/nt.sum()
   original,status,_=choose(ss,positive,np.ones(len(labels),dtype=int),original_frequency,sums.sum(0),counts.sum(0),ids,eligibility=full)
   check(original==frozen_seed[c]['feature'],'Original rank mismatch '+c)
   for b,w in enumerate(weights):
    freq=w@fs/max(int(w@nt),1);active_sum=w@sums;active_count=w@counts
    if full:
     # Nonnegative scores imply AUC <= (1 + positive-active-rate)/2.
     # Only prune columns strictly unable to reach .8, using exact integer counts.
     np_total=int(ow[b,positive].sum());nn_total=int(ow[b,~positive].sum())
     if not np_total or not nn_total:
      selected.append(None);statuses.append('invalid');continue
     active=(ss[positive]>0).T@ow[b,positive]
     possible=5*active>=3*np_total
     eligible=(freq>=.01)&(freq<=.5)&possible
     idx=np.flatnonzero(eligible)
     chosen,status,zz=choose(ss[:,idx],positive,ow[b],freq[idx],active_sum[idx],active_count[idx],ids[idx],True)
    else:chosen,status,zz=choose(ss,positive,ow[b],freq,active_sum,active_count,ids,False)
    selected.append(chosen);statuses.append(status);zero+=zz
   output[c]={'selected':selected,'status':statuses,'zero_positive_active_count_evaluations':zero}
 return output,groups

def main():
 p=argparse.ArgumentParser();p.add_argument('--results',type=Path,default=ROOT/'p1/results.json');p.add_argument('--output',type=Path,default=ROOT/'selection_replay');p.add_argument('--full-dictionary',action='store_true');args=p.parse_args()
 check(args.results==ROOT/'p1/results.json','Only formal analysis result path accepted')
 check(not args.output.exists(),'Output exists')
 results=load(args.results);check(results['interpretation'].startswith('Fixed three dictionaries'),'Formal analysis marker missing')
 group_rows=load(args.results.parent/'groups.json');check(len(group_rows)==240 and all(r['group_id'].startswith('formal_') for r in group_rows),'Pilot or incomplete result')
 check(sha(ROOT/'runner.py')=='c32522d27247b2701fb67f72cc510f1ea2482d2a997df179bab6c9139082814d','Runner revision')
 frozen_path=ROOT.parent/'sae-seed-consistency/frozen/matching.json';check(sha(frozen_path)=='9f637df937e188e3c2d05e59c3fc8f9abc2a955eb432065f564891f4de9dee13','Matching revision');frozen=load(frozen_path)
 started=time.time();weights=resampling();all_results={};group_order=None;hashes={}
 for s in (1,2,3):
  path=ROOT/'validation'/f'seed{s}.npz';hashes[str(s)]=sha(path)
  rr,gg=replay_seed(path,frozen['per_seed'][str(s)]['colors'],weights,args.full_dictionary)
  check(group_order is None or gg==group_order,'Seed group order differs');group_order=gg;all_results[str(s)]=rr
 summaries={}
 for c in COLORS:
  valid=np.array([all(all_results[str(s)][c]['status'][b]!='invalid' for s in (1,2,3)) for b in range(1000)])
  entry={'common_valid':int(valid.sum()),'invalid':int((~valid).sum()),'seeds':{}}
  for s in (1,2,3):
   rr=all_results[str(s)][c];seq=[rr['selected'][b] for b in np.flatnonzero(valid)];pair=[frozen['per_seed'][str(s)]['colors'][c][k] for k in ('feature','runner_up')]
   counts={str(i):seq.count(i) for i in set(seq)}
   entry['seeds'][str(s)]={'second_probability':seq.count(pair[1])/len(seq) if seq else None,'unmatched_rate':seq.count(None)/len(seq) if seq else None,'outside_pair_rate':sum(i is not None and i not in pair for i in seq)/len(seq) if seq else None,'top10':sorted(counts.items(),key=lambda x:-x[1])[:10]}
  if not args.full_dictionary and valid.any():
   y=[]
   for s in (1,2,3):
    pair=[frozen['per_seed'][str(s)]['colors'][c][k] for k in ('feature','runner_up')];mu=results['colors'][c]['means_seed_rank'][s-1]
    y.append([mu[pair.index(all_results[str(s)][c]['selected'][b])] for b in np.flatnonzero(valid)])
   entry['Y_sb']=y;entry['variance']=decomposition(y)
  summaries[c]=entry
 output={'mode':'full_dictionary_no_unmeasured_effects' if args.full_dictionary else 'frozen_pair','weights':weights.tolist(),'group_order':group_order,'seed':SEED,'replicates':1000,'raw':all_results,'summary':summaries,'input_sha256':hashes,'results_sha256':sha(args.results),'script_sha256':sha(__file__),'elapsed_seconds':time.time()-started,'limitations':'Fixed dictionaries and specified validation resampling. V_pick includes interaction. Full dictionary out-of-pair features have no measured new-panel effect.'}
 args.output.mkdir(parents=True)
 with (args.output/'replay.json').open('x',encoding='utf-8') as f:json.dump(output,f,indent=1,allow_nan=False)
if __name__=='__main__':main()