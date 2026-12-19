"""Pure offline equal-count diagnostic planner. No effect values or cloud imports."""
import argparse,hashlib,json,time
from pathlib import Path
import numpy as np
ROOT=Path(__file__).resolve().parent
SEED=20261217

def check(ok,msg):
    if not ok:raise ValueError(msg)
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def load(p):return json.loads(Path(p).read_text(encoding='utf-8'))
def plan_group(group_id,index,positions,source_sha):
    check(len(positions)==3,'Three masks required')
    masks=[tuple(sorted(map(int,m))) for m in positions]
    check(all(len(m)==len(set(m)) and all(0<=t<256 for t in m) for m in masks),'Invalid mask')
    minimum=min(map(len,masks));counts=dict(zero=0,full_reuse=0,new_unique=0,new_reuse=0)
    full={}
    # A calculation is keyed by support and direction column, only within one image.
    for row,mask in enumerate(masks):
        for column in range(3):full.setdefault((mask,column),{'kind':'full','row':row,'column':column})
    new={};required=[];draws=[]
    for draw in range(3):
        order=np.random.Generator(np.random.PCG64(np.random.SeedSequence([SEED,2,index,draw]))).permutation(256)
        row_supports=[];references=[]
        for row,mask in enumerate(masks):
            members=set(mask);subset=tuple(sorted(int(t) for t in order if int(t) in members)[:0]) if minimum==0 else tuple(sorted([int(t) for t in order if int(t) in members][:minimum]))
            row_supports.append(list(subset));cols=[]
            for column in range(3):
                key=(subset,column)
                if minimum==0:ref={'kind':'zero'};counts['zero']+=1
                elif key in full:ref=full[key];counts['full_reuse']+=1
                elif key in new:ref={'kind':'new','id':new[key]};counts['new_reuse']+=1
                else:
                    identifier=f'{group_id}_subset{len(required):03d}_column{column}'
                    new[key]=identifier;required.append({'id':identifier,'positions':list(subset),'column':column});ref={'kind':'new','id':identifier};counts['new_unique']+=1
                cols.append(ref)
            references.append(cols)
        draws.append({'draw':draw,'row_positions':row_supports,'references':references})
    check(sum(counts.values())==27,'27 cells per image')
    anchor_row=min(range(3),key=lambda a:(-len(masks[a]),a))
    return {'group_id':group_id,'manifest_index':index,'source_sha256':source_sha,'original_positions':[list(m) for m in masks],'n_min':minimum,'draws':draws,'new_calculations':required,'counts':counts,'extra_check_conditions':2 if required else 0,'anchor':{'row':anchor_row,'column':anchor_row} if required else None}

def aggregate(plans):
    counts={k:sum(p['counts'][k] for p in plans) for k in ['zero','full_reuse','new_unique','new_reuse']}
    extra=sum(p['extra_check_conditions'] for p in plans);conditions=counts['new_unique']+extra
    check(sum(counts.values())==len(plans)*27,'Plan totals')
    return {'cells':len(plans)*27,'counts':counts,'new_compute_groups':sum(bool(p['new_calculations']) for p in plans),'check_conditions':extra,'total_new_conditions':conditions,'score_questions':conditions*3,'estimated_condition_seconds':.9,'estimated_work_seconds':conditions*.9,'startup_seconds_reference':30,'estimated_hours_including_one_startup':(conditions*.9+30)/3600,'estimated_usd_including_one_startup':(conditions*.9+30)*.00032944,'estimate_note':'0.9 seconds per three-question condition plus an illustrative 30-second startup. Does not guarantee wall time or pricing.'}

def main():
    p=argparse.ArgumentParser();p.add_argument('--output',type=Path,required=True);p.add_argument('--audited-groups',type=Path,default=ROOT/'p2/groups.json');p.add_argument('--groups-sha256',required=True);p.add_argument('--raw',type=Path,default=ROOT/'p2formal_json/formal');args=p.parse_args()
    check(not args.output.exists(),'Output exists')
    expected={'P2_RUN_PLAN_zh.md':'e279818d827fd81cf1ed07f95aa9986e5f4f1c76e108314ed7f5939cde686130','p2_runner.py':'e79113623536990ad6c5f2c178cc015a7f000cbd57227c1a4265f9dcb528f7de','analyze_p2.py':'b96c789dcce8de30413632527cae6b28b8d9e30efedd3b5adaa60e38c12ed583','formal_manifest.json':'c731eee2aad7c97f21ce0d833c2518b6c213c8c9cd7407c7afbc9f717987002a'}
    for name,h in expected.items():check(sha(ROOT/name)==h,'Input hash '+name)
    check(sha(args.audited_groups)==args.groups_sha256,'Audited group hash')
    audited=load(args.audited_groups);byid={g['group_id']:g for g in audited};manifest=load(ROOT/'formal_manifest.json')
    check(len(byid)==240 and len(audited)==240,'Complete audited groups')
    plans=[];start=time.time()
    # The index is the original manifest position, independent of filenames or audit order.
    for index,g in enumerate(manifest['groups']):
        gid=g['group_id'];check(gid in byid,'Missing audited group')
        path=args.raw/(gid+'.json');check(sha(path)==byid[gid]['sha256'],'Raw input hash')
        raw=load(path);check(raw['group']==g,'Raw group identity')
        plans.append(plan_group(gid,index,raw['frozen_positions'],sha(path)))
    result={'status':'Conditional diagnostic plan only. GPU execution requires separate authorization.','seed_spec':'PCG64 SeedSequence [20261217, 2, original_manifest_index, draw]','sets':'permutation is a priority list. Filter each mask, take n_min, then sort token IDs.','group_plan':plans,'summary':aggregate(plans),'input_sha256':expected,'audited_groups_sha256':args.groups_sha256,'script_sha256':sha(__file__),'seconds':time.time()-start,'analysis':'Average the three same-cell Y values within each image before CM/CD/G2. Supplement with mean of per-draw G2. Zero n_min cells remain zero. Describe all-positive subset separately. No reuse across images or direction columns.'}
    text=json.dumps(result,indent=1,allow_nan=False);json.loads(text)
    args.output.parent.mkdir(parents=True,exist_ok=True)
    with args.output.open('x') as f:f.write(text)
if __name__=='__main__':main()