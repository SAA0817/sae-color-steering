"""Conditional offline analysis of equal-count edits. No launch or cloud APIs."""
import argparse,csv,json,time
from pathlib import Path
import numpy as np
import analyze_p2 as P
ROOT=Path(__file__).resolve().parent

def verify_draw(plan,index):
    P.check(len(plan['original_positions'])==3,'Three masks');P.check(plan['manifest_index']==index,'Original index')
    masks=[set(m) for m in plan['original_positions']];minimum=min(map(len,masks));P.check(plan['n_min']==minimum,'Minimum count');P.check([d['draw'] for d in plan['draws']]==[0,1,2],'Three ordered draws')
    anchor=min(range(3),key=lambda a:(-len(masks[a]),a));P.check(plan['anchor']==({'row':anchor,'column':anchor} if plan['new_calculations'] else None),'Anchor')
    seen={};needed={c['id']:c for c in plan['new_calculations']};counts=dict(zero=0,full_reuse=0,new_unique=0,new_reuse=0)
    full={(tuple(sorted(m)),b) for m in masks for b in range(3)}
    for draw in plan['draws']:
        P.check(len(draw['row_positions'])==3 and len(draw['references'])==3 and all(len(x)==3 for x in draw['references']),'Three by three references')
        permutation=np.random.Generator(np.random.PCG64(np.random.SeedSequence([20261217,2,index,draw['draw']]))).permutation(256)
        inverse=np.empty(256,int);inverse[permutation]=np.arange(256)
        for a,mask in enumerate(masks):
            chosen=sorted(sorted(mask,key=lambda t:inverse[t])[:minimum]);P.check(draw['row_positions'][a]==chosen,'Priority sampling mismatch')
            for b,ref in enumerate(draw['references'][a]):
                key=(tuple(chosen),b)
                if minimum==0:P.check(ref=={'kind':'zero'},'Empty reference');counts['zero']+=1
                elif key in full:
                    P.check(ref['kind']=='full' and ref['column']==b and set(plan['original_positions'][ref['row']])==set(chosen),'Full source mismatch');counts['full_reuse']+=1
                else:
                    P.check(ref['kind']=='new' and ref['id'] in needed,'Missing new source');calc=needed[ref['id']]
                    P.check(calc['column']==b and calc['positions']==chosen,'New source column/positions')
                    if key in seen:P.check(seen[key]==ref['id'],'Duplicate computation pointer');counts['new_reuse']+=1
                    else:seen[key]=ref['id'];counts['new_unique']+=1
    P.check(set(seen.values())==set(needed),'Unused new calculations');P.check(counts==plan['counts'],'Reuse counts')
    return counts

def materialize(plan,source,new):
    old={r['condition']['name']:r for r in source['conditions']};calcs={r['calculation']['id']:r for r in new.get('new_conditions',[])};matrix=np.zeros((3,3,3,3))
    for draw in plan['draws']:
        P.check(len(draw['row_positions'])==3 and len(draw['references'])==3 and all(len(x)==3 for x in draw['references']),'Three by three references')
        for a in range(3):
            for b,ref in enumerate(draw['references'][a]):
                if ref['kind']=='zero':value=np.zeros(3)
                elif ref['kind']=='full':value=old[f'main_a{ref["row"]+1}_b{b+1}']['Y']
                else:
                    P.check(ref['id'] in calcs,'Unmeasured new condition');value=calcs[ref['id']]['Y']
                P.check(len(value)==3,'Three Y readouts');matrix[draw['draw'],a,b]=value
    return matrix

def paired_summary(full,equal,colors,reps=10000):
    output={}
    for name,x in [('full',full),('equal',equal)]:
        cm,cd,g,rms=P.metrics(x);output[name]={'CM':float(cm.mean()),'CD':float(cd.mean()),'G2':float(g.mean()),'matrix':x.mean(0).tolist(),'mean_group_interaction_RMS':float(rms.mean()),'mean_matrix_interaction_RMS':float(P.metrics(x.mean(0))[3])}
    fm=P.metrics(full);em=P.metrics(equal)
    for name,value in [('equal_G2',em[2]),('full_minus_equal_G2',fm[2]-em[2]),('full_minus_equal_CM',fm[0]-em[0]),('full_minus_equal_CD',fm[1]-em[1])]:
        output[name]=P.bootstrap([value[np.asarray(colors)==c] for c in P.COLORS if np.any(np.asarray(colors)==c)],reps)
    return output

def audit_new(plan,new,source,expected_binding,r):
    P.check(new['binding']==expected_binding,'New result binding')
    P.check(new['group_id']==plan['group_id'] and new['manifest_index']==plan['manifest_index'],'New result group/index')
    source_rows={q['condition']['name']:q for q in source['conditions']};baseline=source_rows['baseline']['scores'];anchor=plan['anchor'];old_anchor=source_rows[f'main_a{anchor["row"]+1}_b{anchor["column"]+1}']['scores']
    for actual,expected in [(new['baseline'],baseline),(new['anchor_scores'],old_anchor),(new['post_baseline'],new['baseline'])]:
        P.check(len(actual)==3,'Three QA readouts');difference=max(abs(a['log_probs'][k]-b['log_probs'][k]) for a,b in zip(actual,expected) for k in b['log_probs']);P.check(difference<=.01,'Cross-run QA drift')
    needed={c['id']:c for c in plan['new_calculations']};P.check(len(new['new_conditions'])==len(needed),'New result count')
    seen=set();g=source['group'];side=g['edited_side'];c=g['concept'];scene=next(s for s in g['scenes'] if s['variant']=='target_recolor')
    for row in new['new_conditions']:
        calc=row['calculation'];key=calc['id'];P.check(key not in seen and calc==needed[key],'New calculation pointer');seen.add(key);mask=np.zeros(256,bool);mask[calc['positions']]=True
        norms=np.asarray(row['edit']['requested_norm']);actual=np.asarray(row['edit']['bf16_norm']);P.check(norms.shape==(256,) and actual.shape==(256,) and np.isfinite(actual).all(),'Norm metadata');P.check((norms[~mask]==0).all() and (actual[~mask]==0).all() and np.allclose(norms[mask],r,atol=1e-4,rtol=1e-4),'Support/norm')
        P.check(len(row['scores'])==3 and len(row['Y'])==3,'New readouts')
        for j,sc in enumerate(row['scores']):
            lp=sc['log_probs'];P.check(list(lp)==(P.COLORS if j<2 else P.SHAPES) and all(np.isfinite(v) for v in lp.values()),'Scores');answer=c if j==0 else scene['objects'][1-side]['color'] if j==1 else scene['objects'][side]['shape']
            P.check(sc['token_ids']==baseline[j]['token_ids'] and sc['prediction']==max(lp,key=lp.get),'Tokens/prediction')
            P.check(abs(P.margin(lp,answer)-sc['margin'])<1e-7 and abs(baseline[j]['margin']-sc['margin']-row['Y'][j])<1e-7,'Independent margin/Y')

def validate_plan_sources(plan,manifest,sources):
    groups=plan['group_plan'];P.check(len(groups)==240 and len({g['group_id'] for g in groups})==240,'240 independent groups')
    P.check({g['group_id'] for g in groups}=={g['group_id'] for g in manifest['groups']},'Manifest group set')
    total=0
    for index,g in enumerate(manifest['groups']):
        gp=next(x for x in groups if x['group_id']==g['group_id']);source=sources[g['group_id']]
        P.check(gp['manifest_index']==index and source['data']['group']==g,'Manifest identity')
        P.check(source['sha256']==gp['source_sha256'],'Source SHA')
        P.check(gp['original_positions']==source['data']['frozen_positions'],'Original M')
        total+=sum(verify_draw(gp,index).values())
    P.check(total==6480,'6480 complete cells')
    return True

def weighted_subset_summary(full,equal,colors,reps=10000):
    result=paired_summary(full,equal,colors,reps)
    for label,array in [('full',full),('equal',equal)]:
        m=P.metrics(array)
        for key,j in [('CM',0),('CD',1),('G2',2)]:result[label][key]=float(np.mean([m[j][np.asarray(colors)==c].mean() for c in P.COLORS]))
        result[label]['matrix']=np.mean([array[np.asarray(colors)==c].mean(0) for c in P.COLORS],axis=0).tolist()
    result['denominators']={c:int(np.sum(np.asarray(colors)==c)) for c in P.COLORS}
    return result

def main():
    parser=argparse.ArgumentParser();parser.add_argument('--plan',type=Path,default=ROOT/'p2_equal_plan.json');parser.add_argument('--plan-sha256',required=True);parser.add_argument('--input',type=Path,default=ROOT/'p2equal_json/formal');parser.add_argument('--output',type=Path,required=True);args=parser.parse_args();P.check(not args.output.exists(),'Output exists');P.check(P.sha(args.plan)==args.plan_sha256,'Plan SHA')
    start=time.time();plan=P.load(args.plan);manifest=P.load(ROOT/'formal_manifest.json');lookup={g['group_id']:(i,g) for i,g in enumerate(manifest['groups'])};source=P.audit(ROOT/'p2formal_json/formal');byid={r['data']['group']['group_id']:r for r in source};groups=[];allfull=[];allequal=[];colors=[];drawmetric=[];diagonal=[]
    validate_plan_sources(plan,manifest,byid)
    expected_groups={g['group_id'] for g in plan['group_plan'] if g['new_calculations']};files=list(args.input.glob('*.json'));P.check({p.stem for p in files}==expected_groups,'Required new groups only')
    for gp in sorted(plan['group_plan'],key=lambda x:(P.COLORS.index(lookup[x['group_id']][1]['concept']),x['group_id'])):
        gid=gp['group_id'];i,g=lookup[gid];P.check(gp['manifest_index']==i,'Manifest ordering');rec=byid[gid];P.check(rec['sha256']==gp['source_sha256'],'Original result SHA');counts=verify_draw(gp,i);new={}
        if gp['new_calculations']:
            new=P.load(args.input/(gid+'.json'));binding={'code':P.sha(ROOT/'p2_equal_runner.py'),'p2_code':P.EXPECTED['p2_runner.py'],'plan':args.plan_sha256,'source_sha':gp['source_sha256'],'manifest':P.EXPECTED['formal_manifest.json'],'controls':P.EXPECTED['controls.json'],'checkpoints':rec['data']['binding']['checkpoints']};audit_new(gp,new,rec['data'],binding,rec['r'])
        all_readouts=materialize(gp,rec['data'],new);draws=all_readouts[:,:,:,0];equal=draws.mean(0);rows=rec['rows'];full=np.array([[rows[f'main_a{a}_b{b}']['Y'][0] for b in (1,2,3)] for a in (1,2,3)])
        groups.append({'group_id':gid,'color':g['concept'],'manifest_index':i,'full':full.tolist(),'draws':draws.tolist(),'all_readout_Y':all_readouts.tolist(),'auxiliary_mean_draw_CM':float(P.metrics(draws)[0].mean()),'auxiliary_mean_draw_CD':float(P.metrics(draws)[1].mean()),'source_sha256':gp['source_sha256'],'new_result_sha256':P.sha(args.input/(gid+'.json')) if new else None,'cross_run_max_difference':max(new.get('baseline_difference',0),new.get('anchor_difference',0),new.get('post_difference',0)),'peak_gib':new.get('peak_gib'),'new_seconds':new.get('seconds',0),'equal':equal.tolist(),'n_min':gp['n_min'],'primary_G2':float(P.metrics(equal)[2]),'mean_draw_G2':float(P.metrics(draws)[2].mean()),'counts':counts,'diagonal_full_minus_equal':(np.diag(full)-np.diag(equal)).tolist()});allfull.append(full);allequal.append(equal);colors.append(g['concept'])
    P.check(len(groups)==240 and sum(sum(g['counts'].values()) for g in groups)==6480,'Complete 6480 cells');full=np.stack(allfull);equal=np.stack(allequal);result={'overall':paired_summary(full,equal,colors),'colors':{},'positive_n_min_subset':{},'zero_n_min':sum(g['n_min']==0 for g in groups),'mean_draw_G2':float(np.mean([g['mean_draw_G2'] for g in groups])),'primary_order':'Average three draws within each image and cell, then compute CM/CD/G2. Draws are not independent observations.'}
    for c in P.COLORS:
        idx=np.array(colors)==c;result['colors'][c]=paired_summary(full[idx],equal[idx],[c]*int(idx.sum()));result['colors'][c]['auxiliary_mean_draw_metrics']={k:float(np.mean([g[field] for g in groups if g['color']==c])) for k,field in [('CM','auxiliary_mean_draw_CM'),('CD','auxiliary_mean_draw_CD'),('G2','mean_draw_G2')]}
    positive=np.array([g['n_min']>0 for g in groups]);present=[c for c in P.COLORS if np.any(positive&(np.array(colors)==c))]
    if len(present)==6:
        # Each color retains equal aggregate weight even when subset sizes differ.
        result['positive_n_min_subset']=weighted_subset_summary(full[positive],equal[positive],np.asarray(colors)[positive]);result['positive_n_min_subset']['n']=int(positive.sum())
    else:result['positive_n_min_subset']={'unavailable_colors':[c for c in P.COLORS if c not in present]}
    result['overall_auxiliary_mean_draw_metrics']={k:float(np.mean([g[field] for g in groups])) for k,field in [('CM','auxiliary_mean_draw_CM'),('CD','auxiliary_mean_draw_CD'),('G2','mean_draw_G2')]}
    result.update({'plan_sha256':args.plan_sha256,'script_sha256':P.sha(__file__),'seconds':time.time()-start,'limitations':'Fixed three SAEs and paired image uncertainty. Zero n_min groups retained in primary analysis. Conditional diagnostic, separate from original full-mask experiment.'})
    output={'results.json':result,'groups.json':groups};texts={n:json.dumps(v,indent=1,allow_nan=False) for n,v in output.items()}
    for text in texts.values():json.loads(text)
    args.output.mkdir(parents=True)
    for name,text in texts.items():
        with (args.output/name).open('x') as f:f.write(text)
    with (args.output/'groups.csv').open('x',newline='') as f:
        rows=[{k:json.dumps(v) if isinstance(v,(list,dict)) else v for k,v in row.items()} for row in groups];writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)
if __name__=='__main__':main()