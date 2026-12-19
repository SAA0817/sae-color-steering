"""Frozen P4b analysis from complete audited local scores. No model or cloud imports.

Effects use color, scene (manifest order), validation panel, SAE, rule, question.
Every role retains its weight even when several roles share a physical edit.
"""
import argparse
from collections import Counter
import csv
import hashlib
import io
import itertools
import json
from pathlib import Path
import platform
import time
import numpy as np
from check_insert_record import validate_record
from insert_runner import validate_plan
from effect_metrics import panel_gap_per_scene, sae_gap_per_scene, id_gap_decomposition, scene_indices, masked_color_balanced_point

HERE = Path(__file__).resolve().parent
COLORS = ['red', 'blue', 'green', 'yellow', 'purple', 'orange']
METHODS = list('ABCDE')
PANELS = ['V1', 'V2', 'V3', 'V4']
INPUT_SHA = '759fb5be3b1c41e41475fee15e9d5b94b49ca55dace3625618aa41bd383b74d0'
PLAN_SHA = '6303d3ede7f26869e2188527f6a409adc2695742b51ea66f8313091a4aabac3d'
MANIFEST_SHA = 'cf2fa538dc71f3ce9e73f47877f97865394c98d9d0174e8cd8ce283082cd9a93'
METRICS_SHA = '852100df4a4a08c09bf8bc54dd0574c563b63dc8d8a9c28325bfd0c0e7fdbf9d'
SPEC_SHA = 'dcf705f67540928df11bbe49830ee35325d5c09fa14d5742e2761632b6016f77'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def flags(base, predictions, target):
    eligible = int(base[0] != target)
    return [int(a != b) for a, b in zip(base, predictions)] + [int(eligible and predictions[0] == target), eligible]


def verify_inventory(group_ids, file_ids, completion, qa):
    require(len(group_ids) == len(set(group_ids)) == 120, 'Expected120 unique formal groups')
    require(len(file_ids) == len(set(file_ids)) == 120 and set(file_ids) == set(group_ids), 'Raw group inventory')
    require(completion['status'] == 'complete' and completion['groups'] == 120, 'Incomplete completion')
    require(completion['binding']['panel'] == 'formal' and completion['binding']['group_ids'] == group_ids, 'Stage/order binding')
    rows = completion['progress']
    hashes = {r['group_id']: r['sha256'] for r in rows}
    require(len(rows) == len(hashes) == 120 and set(hashes) == set(group_ids), 'Progress inventory')
    require(qa['status'] == 'engineering_passed' and qa['panel'] == 'formal' and qa['groups'] == 120, 'Formal engineering QA required')
    require(qa['stored_conditions'] == 4160 and qa['extra_unhook_conditions'] == 6 and qa['question_readouts_including_unhook'] == 12498, 'Formal condition counts')
    require(qa['group_sha256'] == hashes, 'QA/group SHA mismatch')
    return hashes


def summary(values, indices):
    """A paired scene bootstrap, retaining equal color weights."""
    values = np.asarray(values, dtype=np.float64)
    require(values.shape[:2] == (6, indices.shape[2]) and values.shape[-1] == 5, 'Summary axes')
    require(np.isfinite(values).all(), 'Nonfinite summary')
    sampled = values[np.arange(6)[None, :, None], indices].mean(axis=2)
    overall = sampled.mean(axis=1)
    delta = overall - overall[:, :1]
    color_delta = sampled - sampled[:, :, :1]
    return {'point': values.mean(axis=(0, 1)).tolist(),
            'ci97_5': np.percentile(overall, [1.25, 98.75], axis=0, method='linear').tolist(),
            'color_points': values.mean(axis=1).tolist(),
            'color_ci97_5': np.percentile(sampled, [1.25, 98.75], axis=0, method='linear').tolist(),
            'method_minus_A': {'point': (values.mean(axis=(0, 1)) - values.mean(axis=(0, 1))[0]).tolist(),
                               'ci97_5': np.percentile(delta, [1.25, 98.75], axis=0, method='linear').tolist(),
                               'color_points': (values.mean(axis=1) - values.mean(axis=1)[:, :1]).tolist(),
                               'color_ci97_5': np.percentile(color_delta, [1.25, 98.75], axis=0, method='linear').tolist()}}


def cohort_metrics(effects, ids, seeds, indices):
    target = effects[..., 0]
    used = np.take(effects, seeds, axis=3)
    result = {'seeds': [s + 1 for s in seeds],
              'panel_gap': summary(panel_gap_per_scene(target, ids, seeds), indices),
              'mean_target_effect': summary(used[..., 0].mean(axis=(2, 3)), indices),
              'other_color_abs_effect': summary(np.abs(used[..., 1]).mean(axis=(2, 3)), indices),
              'own_shape_abs_effect': summary(np.abs(used[..., 2]).mean(axis=(2, 3)), indices),
              'ID_gap_decomposition': id_gap_decomposition(target, ids, seeds)}
    if len(seeds) >= 2:
        result['SAE_gap'] = summary(sae_gap_per_scene(target, ids, seeds), indices)
    return result


def materialize(input_root, completion, qa, plan, manifest):
    validate_plan(plan)
    groups = manifest['groups']
    hashes = verify_inventory([g['group_id'] for g in groups], [p.stem for p in input_root.glob('*.json')], completion, qa)
    binding = completion['binding']
    require(binding['inputs_sha256'] == INPUT_SHA and binding['manifest_sha256'] == MANIFEST_SHA and binding['plan_sha256'] == PLAN_SHA, 'Locked formal bindings')
    locked = json.loads((HERE / 'INSERT_FORMAL_INPUTS.json').read_text(encoding='utf-8'))
    require(binding['implementation_sha256'] == locked['implementation_sha256'] and binding['audit_sha256'] == locked['audit_sha256'], 'Implementation binding')
    require(binding['checkpoints'] == locked['checkpoints'] == plan['checkpoints'], 'Six checkpoint bindings')
    roles = {(r['panel'], r['color'], r['seed'], r['method']): r for r in plan['roles']}
    control = {(r['color'], r['seed'], r['feature']): r['nontarget'] for r in plan['controls']}
    ids = np.empty((6, 4, 6, 5), dtype=np.int64)
    effects = np.empty((6, 20, 4, 6, 5, 3))
    nontarget = np.empty_like(effects)
    transitions = np.empty((6, 20, 4, 6, 5, 5), dtype=np.int64)
    nt_transitions = np.empty_like(transitions)
    random = np.empty((6, 20, 3, 3))
    semantic = np.empty((6, 20, 3))
    semantic_flags = np.empty((6, 20, 5), dtype=np.int64)
    baseline_correct = np.empty((6, 20, 3), dtype=np.int64)
    semantic_correct = np.empty_like(baseline_correct)
    physical, role_rows, candidates, ordered_ids = [], [], {}, []
    for ci, color in enumerate(COLORS):
        chosen = [g for g in groups if g['concept'] == color]
        require(len(chosen) == 20, 'Color count')
        ordered_ids.append([g['group_id'] for g in chosen])
        for gi, group in enumerate(chosen):
            path = input_root / (group['group_id'] + '.json')
            require(sha(path) == hashes[group['group_id']], 'Raw group SHA')
            record = json.loads(path.read_text(encoding='utf-8'))
            validate_record(record, plan, group, binding)
            lookup = {r['condition']: r for r in record['conditions']}
            base = [r['prediction'] for r in lookup['baseline']['scores']]
            scene = next(s for s in group['scenes'] if s['variant'] == 'base')
            side = group['edited_side']
            truth = [scene['objects'][side]['color'], scene['objects'][1-side]['color'], scene['objects'][side]['shape']]
            baseline_correct[ci, gi] = [int(a == b) for a, b in zip(base, truth)]
            semantic_pred = [r['prediction'] for r in lookup['target_recolor']['scores']]
            semantic_correct[ci, gi] = [int(a == b) for a, b in zip(semantic_pred, [color, *truth[1:]])]
            semantic[ci, gi] = lookup['target_recolor']['effect']
            semantic_flags[ci, gi] = flags(base, semantic_pred, color)
            for j in range(3):
                random[ci, gi, j] = lookup[f'random{j}']['effect']
            for name, row in lookup.items():
                pred = [r['prediction'] for r in row['scores']]
                row_flags = flags(base, pred, color)
                item = {'dataset_id': manifest['dataset_id'], 'manifest_sha256': MANIFEST_SHA,
                        'group_id': group['group_id'], 'color': color, 'manifest_index': group['manifest_index'],
                        'condition': name, 'kind': row['kind'], 'seed': row.get('seed'), 'feature': row.get('feature'),
                        'r_insert': record['r_insert'], 'support_count': len(record['positions']), 'source_sha256': hashes[group['group_id']]}
                for qi in range(3):
                    item[f'X_q{qi}'] = row['effect'][qi]
                    item[f'prediction_q{qi}'] = pred[qi]
                    item[f'baseline_prediction_q{qi}'] = base[qi]
                    item[f'prediction_changed_q{qi}'] = row_flags[qi]
                item['toward_target'] = row_flags[3]
                item['baseline_can_transition'] = row_flags[4]
                physical.append(item)
                if row['kind'] == 'main':
                    key = color, row['seed'], row['feature']
                    nt = control[key]
                    ntrow = lookup[f'nontarget_s{row["seed"]}_f{nt}']
                    entry = candidates.setdefault(key, {'effects': [], 'nontarget_effects': [], 'flags': [], 'dose': record['r_insert'], 'nontarget': nt})
                    entry['effects'].append(row['effect'])
                    entry['nontarget_effects'].append(ntrow['effect'])
                    entry['flags'].append(row_flags)
            for pi, panel in enumerate(PANELS):
                for si in range(6):
                    for mi, method in enumerate(METHODS):
                        feature = roles[panel, color, si + 1, method]['feature']
                        nt = control[color, si + 1, feature]
                        row = lookup[f'main_s{si+1}_f{feature}']
                        ntrow = lookup[f'nontarget_s{si+1}_f{nt}']
                        ids[ci, pi, si, mi] = feature
                        effects[ci, gi, pi, si, mi] = row['effect']
                        nontarget[ci, gi, pi, si, mi] = ntrow['effect']
                        f = flags(base, [s['prediction'] for s in row['scores']], color)
                        nf = flags(base, [s['prediction'] for s in ntrow['scores']], color)
                        transitions[ci, gi, pi, si, mi] = f
                        nt_transitions[ci, gi, pi, si, mi] = nf
                        role_rows.append({'dataset_id': manifest['dataset_id'], 'group_id': group['group_id'],
                                          'color': color, 'panel': panel, 'seed': si+1, 'rule': method, 'feature': feature,
                                          'nontarget': nt, 'X': row['effect'][0], 'NT_X': ntrow['effect'][0],
                                          'other_color_abs_X': abs(row['effect'][1]), 'own_shape_abs_X': abs(row['effect'][2]),
                                          'target_prediction_changed': f[0], 'toward_target': f[3], 'baseline_can_transition': f[4]})
    require(len(physical) == 4160 and len(role_rows) == 14400 and len(candidates) == 86, 'Physical/role/candidate counts')
    require(sum(len(v['effects']) for v in candidates.values()) == 1720 and all(len(v['effects']) == 20 for v in candidates.values()), 'Every candidate measured on20 same-color scenes')
    return {'effects': effects, 'ids': ids, 'nontarget': nontarget, 'flags': transitions, 'nt_flags': nt_transitions,
            'random': random, 'semantic': semantic, 'semantic_flags': semantic_flags,
            'baseline_correct': baseline_correct, 'semantic_correct': semantic_correct,
            'candidates': candidates, 'physical': physical, 'roles': role_rows, 'ordered_ids': ordered_ids}


def flag_summary(values, seeds):
    used = np.take(values, seeds, axis=3)
    # Each role is counted once. These repeated roles are not independent trials.
    counts = used.sum(axis=(0, 1, 2, 3))
    denominator = int(np.prod(used.shape[:4]))
    return {'counts_by_rule': counts.tolist(), 'role_denominator_per_rule': denominator,
            'fields': ['target_answer_changed', 'other_color_answer_changed', 'shape_answer_changed', 'non_target_to_target', 'baseline_not_target'],
            'target_change_rate': (counts[:, 0] / denominator).tolist(),
            'toward_target_rate_all_roles': (counts[:, 3] / denominator).tolist(),
            'toward_target_rate_among_eligible': [float(r[3]/r[4]) if r[4] else None for r in counts]}


def analyze(data, indices):
    X, ids = data['effects'], data['ids']
    cohorts = {'old3': [0, 1, 2], 'new3': [3, 4, 5], 'all6': list(range(6))}
    result = {'cohorts': {}, 'per_seed': {}}
    for name, seeds in cohorts.items():
        main = cohort_metrics(X, ids, seeds, indices)
        nt = cohort_metrics(data['nontarget'], ids, seeds, indices)
        # NT reuses the primary role map. A shared primary ID has the same fixed NT.
        main['nontarget'] = nt
        main_W = panel_gap_per_scene(X[...,0], ids, seeds)
        nt_W = panel_gap_per_scene(data['nontarget'][...,0], ids, seeds)
        main_B = sae_gap_per_scene(X[...,0], ids, seeds)
        nt_B = sae_gap_per_scene(data['nontarget'][...,0], ids, seeds)
        main['main_minus_nontarget_panel_gap'] = summary(main_W - nt_W, indices)
        main['main_minus_nontarget_SAE_gap'] = summary(main_B - nt_B, indices)
        main['main_minus_nontarget_mean_effect'] = summary(np.take(X[...,0] - data['nontarget'][...,0], seeds, axis=3).mean(axis=(2,3)), indices)
        main['behavior'] = flag_summary(data['flags'], seeds)
        main['nontarget_behavior'] = flag_summary(data['nt_flags'], seeds)
        result['cohorts'][name] = main
    for seed in range(6):
        per_seed = cohort_metrics(X, ids, [seed], indices)
        per_seed['behavior'] = flag_summary(data['flags'], [seed])
        per_seed['nontarget_behavior'] = flag_summary(data['nt_flags'], [seed])
        per_seed['nontarget'] = cohort_metrics(data['nontarget'], ids, [seed], indices)
        result['per_seed'][str(seed+1)] = per_seed
    target = X[...,0]
    leave_panel = {}
    for omitted in range(4):
        pairs = list(itertools.combinations([p for p in range(4) if p != omitted], 2))
        gaps = np.stack([np.abs(target[:,:,a,3:6,:] - target[:,:,b,3:6,:]) for a,b in pairs],axis=2).mean(axis=(2,3))
        leave_panel[PANELS[omitted]] = summary(gaps, indices)
    result['leave_one_panel_new3'] = leave_panel
    result['leave_one_seed_new3'] = {str(s+1): cohort_metrics(X, ids, [i for i in [3,4,5] if i != s], indices)['panel_gap'] for s in [3,4,5]}
    W = panel_gap_per_scene(target, ids, [3,4,5])
    omit_color = {}
    for c in range(6):
        use = [i for i in range(6) if i != c]
        delta = W[...,2] - W[...,0]
        draw = delta[np.arange(6)[None,:,None], indices].mean(axis=2)[:,use].mean(axis=1)
        omit_color[COLORS[c]] = {'C_minus_A_point':float(delta[use].mean()), 'ci97_5':np.percentile(draw,[1.25,98.75],method='linear').tolist()}
    result['leave_one_color_new3'] = omit_color
    keep = np.array([[gid != 'p4_formal_yellow_012' for gid in ids_] for ids_ in data['ordered_ids']])
    require(int((~keep).sum()) == 1, 'Expected exactly one amended group')
    result['delete_single_amended_group_new3'] = masked_color_balanced_point(W, keep)
    result['random_controls'] = [{'random_index':j, 'mean_target_effect':float(data['random'][:,:,j,0].mean()),
                                  'other_color_abs_effect':float(np.abs(data['random'][:,:,j,1]).mean()),
                                  'own_shape_abs_effect':float(np.abs(data['random'][:,:,j,2]).mean())} for j in range(3)]
    result['semantic_reference'] = {'mean_effect_three_questions':data['semantic'].mean(axis=(0,1)).tolist(),
                                    'mean_abs_other_color':float(np.abs(data['semantic'][...,1]).mean()),
                                    'mean_abs_own_shape':float(np.abs(data['semantic'][...,2]).mean()),
                                    'flags':data['semantic_flags'].sum(axis=(0,1)).tolist(),
                                    'groups':120, 'baseline_correct_three_questions':data['baseline_correct'].sum(axis=(0,1)).tolist(),
                                    'semantic_correct_three_questions':data['semantic_correct'].sum(axis=(0,1)).tolist()}
    result['primary_C_minus_A'] = {
        'point': result['cohorts']['new3']['panel_gap']['method_minus_A']['point'][2],
        'ci97_5': [result['cohorts']['new3']['panel_gap']['method_minus_A']['ci97_5'][0][2],
                   result['cohorts']['new3']['panel_gap']['method_minus_A']['ci97_5'][1][2]]}
    actual = [r for r in data['physical'] if r['kind'] == 'main']
    result['physical_primary_edits'] = {'count':len(actual), 'answer_changes_three_questions':[sum(r[f'prediction_changed_q{q}'] for r in actual) for q in range(3)],
                                       'toward_target':sum(r['toward_target'] for r in actual), 'baseline_can_transition':sum(r['baseline_can_transition'] for r in actual)}
    return result


def csv_text(rows):
    require(len(rows)>0, 'Empty CSV')
    buffer = io.StringIO(newline='')
    writer = csv.DictWriter(buffer, fieldnames=list(rows[0]))
    writer.writeheader()
    writer.writerows(rows)
    return buffer.getvalue()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input',type=Path,default=HERE/'formal_retrieved/formal')
    parser.add_argument('--completion',type=Path,default=HERE/'insert_formal_completion.json')
    parser.add_argument('--completion-sha',required=True)
    parser.add_argument('--qa',type=Path,default=HERE/'formal_engineering_qa.json')
    parser.add_argument('--qa-sha',required=True)
    parser.add_argument('--output',type=Path,required=True)
    args = parser.parse_args()
    require(not args.output.exists() and args.output.resolve().is_relative_to(HERE), 'New owned output required')
    for path, digest in [(args.completion,args.completion_sha),(args.qa,args.qa_sha),(HERE/'INSERT_FORMAL_INPUTS.json',INPUT_SHA),
                         (HERE/'selection_out/candidate_plan.json',PLAN_SHA),(HERE/'data/formal/manifest.json',MANIFEST_SHA),
                         (HERE/'effect_metrics.py',METRICS_SHA),(HERE/'EFFECTS_SPEC_zh.md',SPEC_SHA)]:
        require(sha(path)==digest, 'Input SHA '+path.name)
    started = time.perf_counter()
    completion = json.loads(args.completion.read_text(encoding='utf-8'))
    qa = json.loads(args.qa.read_text(encoding='utf-8'))
    plan = json.loads((HERE/'selection_out/candidate_plan.json').read_text(encoding='utf-8'))
    manifest = json.loads((HERE/'data/formal/manifest.json').read_text(encoding='utf-8'))
    data = materialize(args.input,completion,qa,plan,manifest)
    indices = scene_indices(20)
    result = analyze(data,indices)
    candidate_rows = []
    for (color,seed,feature), entry in sorted(data['candidates'].items()):
        e = np.asarray(entry['effects'])
        nt = np.asarray(entry['nontarget_effects'])
        f = np.asarray(entry['flags'])
        uses = Counter(r['method'] for r in plan['roles'] if r['color']==color and r['seed']==seed and r['feature']==feature)
        candidate_rows.append({'color':color,'seed':seed,'feature':feature,'nontarget':entry['nontarget'],'r_insert':entry['dose'],
                               'groups':20,'mean_target_X':float(e[:,0].mean()),'mean_nontarget_X':float(nt[:,0].mean()),
                               'mean_abs_other_color_X':float(np.abs(e[:,1]).mean()),'mean_abs_own_shape_X':float(np.abs(e[:,2]).mean()),
                               'target_answer_changed':int(f[:,0].sum()),'toward_target':int(f[:,3].sum()),
                               **{f'roles_{m}':uses[m] for m in METHODS}})
    result.update(schema='p4b-formal-effect-analysis-v1', methods=METHODS, colors=COLORS,
                  primary='new3 panel_gap C-minus-A', bootstrap_seed=2026121804,
                  bootstrap_indices_sha256=hashlib.sha256(np.asarray(indices,dtype='<i8').tobytes()).hexdigest(),
                  bootstrap_repetitions=10000, interval_percentiles=[1.25,98.75],
                  scene_order=data['ordered_ids'], completion_sha256=args.completion_sha, qa_sha256=args.qa_sha,
                  formal_inputs_sha256=INPUT_SHA, candidate_plan_sha256=PLAN_SHA, manifest_sha256=MANIFEST_SHA,
                  script_sha256=sha(Path(__file__)), python=platform.python_version(), numpy=np.__version__,
                  condition_rows=4160, role_rows=14400, physical_main_edits=1720, seconds=time.perf_counter()-started,
                  limitations='Conditional scene intervals for fixed panels, choices and trained dictionaries. Initialization and batch stream both vary with seed. Constrained scenes share historical exclusions. No seed-population or isolated initialization inference.')
    groups = {'schema':'p4b-materialized-effects-v1','manifest_sha256':MANIFEST_SHA,'dataset_id':manifest['dataset_id'],
              'group_ids':data['ordered_ids'],'source_sha256':qa['group_sha256'],
              **{k:data[k].tolist() for k in ['effects','ids','nontarget','flags','nt_flags','random','semantic','semantic_flags']}}
    table = ['# P4b formal analysis', '', 'Intervals use10000 paired scene resamples and fixed color weights.', '',
             '| Cohort | Rule | Panel gap | SAE gap | Mean target effect |', '|---|---|---:|---:|---:|']
    for cohort in ['new3','old3','all6']:
        d=result['cohorts'][cohort]
        for mi, method in enumerate(METHODS):
            table.append(f"| {cohort} | {method} | {d['panel_gap']['point'][mi]:.6f} | {d['SAE_gap']['point'][mi]:.6f} | {d['mean_target_effect']['point'][mi]:.6f} |")
    primary=result['cohorts']['new3']['panel_gap']['method_minus_A']
    table += ['',f"Primary C-minus-A {primary['point'][2]:.6f},97.5% interval [{primary['ci97_5'][0][2]:.6f},{primary['ci97_5'][1][2]:.6f}].",'',result['limitations']]
    outputs = {'results.json':json.dumps(result,indent=2,allow_nan=False), 'groups.json':json.dumps(groups,allow_nan=False),
               'conditions.csv':csv_text(data['physical']), 'roles.csv':csv_text(data['roles']),
               'candidates.csv':csv_text(candidate_rows), 'summary.md':'\n'.join(table)+'\n'}
    for name in ['results.json','groups.json']:
        json.loads(outputs[name])
    args.output.mkdir(parents=True)
    for name,text in outputs.items():
        with (args.output/name).open('x',encoding='utf-8',newline='') as stream:
            stream.write(text)
    print(json.dumps({'result_sha256':sha(args.output/'results.json'),'primary':{'point':primary['point'][2],
                     'ci97_5':[primary['ci97_5'][0][2],primary['ci97_5'][1][2]]},'seconds':result['seconds']}))


if __name__ == '__main__':
    main()