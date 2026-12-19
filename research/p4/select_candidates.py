"""Prepared full-panel P4 ranking and candidate plan. No effects or cloud access."""
import argparse
from collections import Counter
import hashlib
import itertools
import json
from pathlib import Path
import time
import numpy as np
from selection import frozen_rules,weighted_auc_numerators
from selection_tools import rank_color,matched_nontarget
HERE=Path(__file__).resolve().parent
P3=HERE.parents[1]/'sae-p3-20261217'
COLORS=['red','blue','green','yellow','purple','orange']
METHODS=list('ABCDE')
PANELS=['V1','V2','V3','V4']


def require(ok,message):
    if not ok:raise ValueError(message)


def sha(path):return hashlib.sha256(path.read_bytes()).hexdigest()


def role_key(role):return role['panel'],role['color'],role['seed'],role['method']


def budget_cases(roles,controls):
    S={}
    for color in COLORS:
        main={(r['seed'],r['feature']) for r in roles if r['color']==color and r['feature'] is not None}
        nt={(r['seed'],r['nontarget']) for r in controls if r['color']==color and r['nontarget'] is not None}
        S[color]={'unique_main':len(main),'unique_nontarget':len(nt),'S':len(main)+len(nt)}
    out={'by_color':S,'baseline_conditions_per_group':6,'rate':.00032944,'seconds_per_condition_reference':.88}
    for n in [60,120]:
        conditions=sum((n//6)*(6+S[c]['S']) for c in COLORS)+6
        seconds=conditions*.88+60
        out[str(n)]={'conditions_including_six_unhook_checks':conditions,'three_question_readouts':conditions*3,
                     'seconds_reference_with_startup':seconds,'usd_reference':seconds*.00032944,
                     'usd_with_30pct_margin':seconds*.00032944*1.3}
    pilot=sum(2*(6+S[c]['S']) for c in COLORS)+12
    out['pilot']={'conditions_including_twelve_unhook_checks':pilot,'seconds_reference_with_startup':pilot*.88+60,
                  'usd_reference':(pilot*.88+60)*.00032944}
    out['limits']='Forecast only. No sample-size decision or GPU authorization is made here. Include actual prior stage costs and metering lag.'
    return out


def agreement(roles,seeds):
    out={}
    for method in METHODS:
        pairs=[]
        for color in COLORS:
            for seed in seeds:
                rs=[r for r in roles if r['method']==method and r['color']==color and r['seed']==seed]
                require(len(rs)==4,'Role panel count')
                for a,b in itertools.combinations(rs,2):
                    pairs.append(None if a['feature'] is None or b['feature'] is None else a['feature']==b['feature'])
        valid=[p for p in pairs if p is not None]
        out[method]={'pairs':len(pairs),'valid_pairs':len(valid),'same_ID':int(sum(valid)),
                     'fraction':float(np.mean(valid)) if valid else None}
    return out


def run(input_root,completion):
    require(completion['status']=='complete' and completion['groups']==160 and completion['images']==960,'Incomplete extraction')
    require(completion['binding']['freeze_sha256']=='a776a9253af4ee8402e4007db9af18699de34296d1a247e5046e2ce254877ed5','Freeze binding')
    require(completion['binding']['implementation_sha256']==sha(HERE/'extract_validation.py'),'Extraction implementation changed')
    entries=completion['statistics']
    require(len(entries)==24 and {(r['panel'],r['seed']) for r in entries}=={(p,s) for p in PANELS for s in range(1,7)},'Statistics inventory')
    required={(r['panel'],r['seed']):r['sha256'] for r in entries}
    old_path=P3/'selection_out/summary/candidate_plan.json'
    require(sha(old_path)=='dd3834c9b29b747fdc0387ac5fbbc5cdf167e0d20be3a61df1050fb59c7cbc08','P3 role plan changed')
    old=json.loads(old_path.read_text(encoding='utf-8'))
    old_roles={role_key(r):r['feature'] for r in old['roles']}
    arrays={}
    roles=[]
    full=np.ones((1,40),dtype=np.int64)
    for panel in PANELS:
        mpath=P3/'data'/panel/'manifest.json'
        require(sha(mpath)==completion['binding']['manifests'][panel],'Manifest SHA')
        manifest=json.loads(mpath.read_text(encoding='utf-8'))
        manifest_groups={g['group_id'] for g in manifest['groups']}
        for seed in range(1,7):
            path=input_root/panel/f'seed{seed}.npz'
            require(sha(path)==required[panel,seed],'NPZ SHA')
            with np.load(path,allow_pickle=False) as z:data={k:z[k] for k in z.files}
            require(data['codes'].shape==(480,4096) and np.isfinite(data['codes']).all() and np.all(data['codes']>=0),'Object codes')
            groups=sorted(set(data['groups'].tolist()))
            require(len(groups)==40 and set(groups)==manifest_groups,'Panel/group namespace')
            index=np.array([groups.index(g) for g in data['groups']],dtype=np.int64)
            arrays[panel,seed]=data
            for color in COLORS:
                choice=rank_color(data['codes'].astype(float),data['colors']==color,index,groups,data,full,color)
                for method in METHODS:
                    role={'panel':panel,'manifest_sha256':completion['binding']['manifests'][panel],
                          'dataset_id':manifest['dataset_id'],'seed':seed,'color':color,'method':method,
                          'feature':choice['selected'][method][0],'status':choice['statuses'][0]}
                    if seed<=3:require(role['feature']==old_roles[role_key(role)],'Old three-SAE full-panel anchor mismatch '+str(role_key(role)))
                    roles.append(role)
    require(len(roles)==720,'Role inventory')
    unique={}
    for i,r in enumerate(roles):
        if r['feature'] is not None:unique.setdefault((r['color'],r['seed'],r['feature']),[]).append(i)
    controls=[]
    old_nt={(r['color'],r['seed'],r['feature']):r['nontarget'] for r in old['controls']}
    for seed in range(1,7):
        scores=np.concatenate([arrays[p,seed]['codes'].astype(float) for p in PANELS])
        labels=np.concatenate([arrays[p,seed]['colors'] for p in PANELS])
        fire=np.zeros(4096,dtype=np.int64)
        for p in PANELS:
            for gid in sorted(set(arrays[p,seed]['groups'].tolist())):fire+=arrays[p,seed][gid+'_frequency_count']
        safe=np.ones(4096,dtype=bool)
        for color in COLORS:
            pos=labels==color
            num=weighted_auc_numerators(scores,pos,np.ones(len(scores),dtype=np.int64))
            den=2*int(pos.sum())*int((~pos).sum())
            safe &= 5*num<3*den
        for (color,ss,feature),indices in sorted(unique.items()):
            if ss!=seed:continue
            nt=matched_nontarget(feature,fire,safe)
            if seed<=3:require(nt==old_nt[color,seed,feature],'Old non-target anchor mismatch')
            controls.append({'color':color,'seed':seed,'feature':feature,'nontarget':nt,'role_indices':indices})
    return {'schema':'p4b-full-panel-selection-v1','status':'selected_before_intervention','roles':roles,'controls':controls,
            'old_role_anchors_passed':360,'old_nontarget_anchors_passed':40,
            'unmatched_roles':sum(r['feature'] is None for r in roles),'missing_nontarget':sum(r['nontarget'] is None for r in controls),
            'unique_primary_candidates':len(unique),'agreement':{'old3':agreement(roles,[1,2,3]),'new3':agreement(roles,[4,5,6]),'all6':agreement(roles,list(range(1,7)))},
            'completion_binding':completion['binding'],'source_statistics_sha256':{f'{p}/seed{s}.npz':h for (p,s),h in required.items()},
            'budget_cases':budget_cases(roles,controls),'effects_read':False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=HERE/'validation')
    parser.add_argument('--completion',type=Path,default=HERE/'validation_completion.json')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    require(not args.output.exists() and args.output.resolve().is_relative_to(HERE),'Output must be a new owned directory')
    started=time.perf_counter()
    result=run(args.input,json.loads(args.completion.read_text(encoding='utf-8')))
    result['seconds']=time.perf_counter()-started
    result['script_sha256']=sha(Path(__file__))
    raw=json.dumps(result,indent=2,allow_nan=False).encode('utf-8')
    json.loads(raw)
    digest=hashlib.sha256(raw).hexdigest()
    plan={'schema':'p4b-candidate-plan-v1','selection_sha256':digest,'freeze_sha256':sha(HERE/'FREEZE.json'),
          'checkpoints':result['completion_binding']['checkpoints'],'manifests':result['completion_binding']['manifests'],
          'roles':result['roles'],'controls':result['controls'],'budget_cases':result['budget_cases'],
          'effects_read':False,'requires_budget_decision_before_formal':True}
    text=json.dumps(plan,indent=2,allow_nan=False)
    json.loads(text)
    args.output.mkdir(parents=True)
    with (args.output/'selection.json').open('xb') as stream:stream.write(raw)
    with (args.output/'candidate_plan.json').open('x',encoding='utf-8') as stream:stream.write(text)
    print(json.dumps({'selection_sha256':digest,'candidate_plan_sha256':sha(args.output/'candidate_plan.json'),
                      'unique_main':result['unique_primary_candidates'],'unmatched':result['unmatched_roles'],
                      'missing_nontarget':result['missing_nontarget']}),flush=True)


if __name__=='__main__':main()
