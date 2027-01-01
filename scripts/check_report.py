"""Check the revised paper against saved measurements. Use Python 3.10+ and NumPy.

The P4 calculation uses stored answer scores. The P1 comparison combines
published pairs and effects with four aggregate response summaries exported
from the original 40 selection scenes. This does not run Qwen2-VL.
"""
import argparse
import csv
import hashlib
import json
import math
from collections import Counter
from itertools import combinations
from pathlib import Path
from statistics import mean, median, quantiles

ROOT = Path(__file__).resolve().parents[1]

def read(path):
    return json.loads(path.read_bytes())


def describe(x):
    q1, q2, q3 = quantiles(x, n=4, method='inclusive')
    return [min(x), q1, q2, q3, max(x)]


def compute(root):
    if not __debug__:
        raise RuntimeError('Run without -O to keep consistency checks enabled.')
    hashes = read(root/'formal_lock.json')['record_sha256']
    rows = []
    changes = [0,0,0]
    pix_changes = 0
    inputs, pixels = [], []
    selection = read(root/'roles.json')['roles']
    lookup = {}
    for r in selection:
        lookup.setdefault((r['color'], r['seed']), set()).add(r['feature'])
    for path in sorted((root/'formal').glob('*.json')):
        assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[path.stem]
        rec = read(path)
        g = rec['group']
        t = g['concept']
        o = g['scenes'][0]['objects'][g['edited_side']]['color']
        assert path.stem == g['group_id'] and o != t
        objs = g['scenes'][0]['objects']
        side = g['edited_side']

        def summary(z):
            scores = z['scores']
            lp = scores[0]['log_probs']
            assert len(lp) == 6 and len(scores) == 3
            for score in scores:
                probs = score['log_probs']
                assert probs[score['prediction']] == max(probs.values())
            p = {k: math.exp(v) for k, v in lp.items()}
            total = sum(p.values())
            share = p[t] / total
            others = sum(v for k, v in p.items() if k not in (o, t)) / total
            assert math.isclose(p[o] / total + share + others, 1.0, abs_tol=1e-12)
            margin = math.log(p[t]/sum(v for k,v in p.items() if k != t))
            assert abs(margin-scores[0]['margin']) < 1e-7
            return {'scene': path.stem, 'target': t, 'original': o, 'share':share,
                    'target_probability': p[t], 'six_color_probability': total,
                    'original_color_share': p[o] / total, 'other_four_share': others,
                    'margin':margin, 'old_over_target':p[o]/p[t],
                    'lead_over_best_other': lp[t] - max(v for k,v in lp.items() if k != t),
                    'answers':[s['prediction'] for s in scores]}
        def unique(kind):
            z, = [c for c in rec['conditions'] if c['kind']==kind]
            return summary(z)
        before = unique('baseline')
        after = unique('semantic_reference')
        assert before['answers'][0] == o and after['answers'][0] == t
        assert before['answers'][1:] == after['answers'][1:] == [
            objs[1-side]['color'], objs[side]['shape']
        ]
        after['effect'] = after['margin'] - before['margin']
        pix_changes += int(after['answers'][0] != before['answers'][0])
        inputs.append(before)
        pixels.append(after)
        seen = set()
        for c in rec['conditions']:
            if c['kind'] != 'main':
                continue
            key = c['seed'], c['feature']
            assert key not in seen
            seen.add(key)
            u = summary(c)
            u['effect'] = u['margin'] - before['margin']
            u['higher'] = u['share'] > before['share']
            u['seed'], u['feature'] = key
            assert abs(u['effect'] - c['effect'][0]) < 1e-7
            for j, (a, b) in enumerate(zip(u['answers'], before['answers'], strict=True)):
                changes[j] += int(a != b)
            assert u['answers'] == before['answers']
            rows.append(u)
        assert seen == {(s, f) for s in range(1,7) for f in lookup[t, s]}
    assert len(inputs) == len(pixels) == len(hashes) == 120
    assert Counter(x['target'] for x in inputs) == {k:20 for k in set(x['target'] for x in inputs)}
    assert len(selection) == 720 and sum(map(len, lookup.values())) == 86
    assert len(rows) == 1720
    assert len({(x['scene'],x['seed'],x['feature']) for x in rows}) == 1720
    assert sum(r['higher'] for r in rows)==1703
    assert all(r['effect'] != 0 for r in rows)
    example = max(rows,key=lambda x:x['share'])
    assert example == max(rows,key=lambda x:x['lead_over_best_other'])
    assert (example['scene'],example['seed'],example['feature']) == ('p4_formal_yellow_009',5,1613)
    original, = [q for q in inputs if q['scene']==example['scene']]
    pixel, = [q for q in pixels if q['scene']==example['scene']]
    # Figure 1. Each row is a separate prediction on the same picture.
    # Normalize within the six candidate answers, before rounding any entries.
    assert original['original'] == 'orange' and original['target'] == 'yellow'
    for row, displayed in [(original, [99.23, 0.67, 0.10]), (example, [97.33, 2.59, 0.08])]:
        shares = [row[k] for k in ('original_color_share', 'share', 'other_four_share')]
        assert [round(100 * v, 2) for v in shares] == displayed
        assert math.isclose(sum(displayed), 100.0, abs_tol=1e-12)
        assert row['answers'][0] == 'orange'
    assert round(100 * (example['share'] - original['share']), 3) == 1.925
    assert round(example['target_probability'], 5) == 0.00431
    assert round(example['six_color_probability'], 5) == 0.16620
    assert round(100 * pixel['share'], 2) == 99.91
    assert round(example['effect'], 2) == 1.38 and round(pixel['effect'], 2) == 12.03
    assert round(min(q['share'] for q in pixels)*100,2)==97.60
    # The first two sets of example pictures led the same rule to different
    # features. Roles can repeat, so compare each distinct edit only once.
    roles = {(r['method'], r['panel']): r['feature'] for r in selection
             if r['color'] == 'yellow' and r['seed'] == 5}
    assert [roles['A', f'V{i}'] for i in range(1, 5)] == [1613, 752, 1613, 1613]
    assert [roles['C', f'V{i}'] for i in range(1, 5)] == [1613] * 4
    yellow = {(r['scene'], r['feature']): r for r in rows
              if r['target'] == 'yellow' and r['seed'] == 5}
    other = yellow[example['scene'], 752]
    assert [round(100 * other[k], 2) for k in
            ('original_color_share', 'share', 'other_four_share')] == [98.49, 1.40, 0.10]
    assert other['answers'][0] == 'orange' and round(other['effect'], 2) == 0.75
    assert round(example['effect'] - other['effect'], 2) == 0.63
    scenes = {key[0] for key in yellow}
    assert len(scenes) == 20
    assert all(yellow[scene, 1613]['effect'] > yellow[scene, 752]['effect'] > 0
               for scene in scenes)
    ratios = [math.exp(-q['lead_over_best_other']) for q in rows]
    assert round(min(ratios)) == 38 and round(median(ratios), -2) == 13400
    assert [round(x, 2) for x in describe([r['effect'] for r in rows])] == [
        -0.19, 0.31, 0.56, 1.00, 4.38
    ]
    assert [round(x, 2) for x in describe([r['effect'] for r in pixels])] == [
        11.80, 16.30, 17.28, 18.69, 20.77
    ]
    return {'scene_count':len(inputs), 'distinct_feature_edits':len(rows),
            'higher_target_share':sum(q['higher'] for q in rows),
            'answers_changed_by_internal_edit':changes,
            'target_answers_changed_by_recolor':pix_changes,
            'highest_edited_share_pct':100*example['share'],
            'lowest_recolored_share_pct':100*min(x['share'] for x in pixels),
            'leader_over_target_after_edit_min':min(ratios),
            'leader_over_target_after_edit_median':median(ratios),
            'internal_five_number':describe([x['effect'] for x in rows]),
            'recolor_five_number':describe([x['effect'] for x in pixels]),
            'example':[original, example, pixel], 'second_selection': other,
            'larger_gain_with_first_feature_out_of_20': len(scenes)}


def check_yellow_ranking():
    """Recount the comparisons behind the worked example using the P4 cache."""
    import numpy as np
    root = ROOT / 'SAE-Final/04_Replay'
    hashes = read(root / 'lock.json')['files']
    out = {}
    for panel in ('V1', 'V2'):
        name = f'{panel}/seed5.npz'
        path = root / 'validation' / name
        assert hashlib.sha256(path.read_bytes()).hexdigest() == hashes[name]
        with np.load(path, allow_pickle=False) as arr:
            yellow = arr['colors'] == 'yellow'
            codes = arr['codes'].astype(float)
            groups = sorted(set(arr['groups']))
            n = sum(int(arr[g + '_n_tokens'].item()) for g in groups)
            count = sum(arr[g + '_frequency_count'].astype('int64') for g in groups)
        assert len(groups) == 40 and codes.shape == (480, 4096)
        results = {}
        for feature in (1613, 752):
            assert 0.01 <= count[feature] / n <= 0.50
            yes, no = codes[yellow, feature], codes[~yellow, feature]
            differences = yes[:, None] - no[None, :]
            misses = int((differences < 0).sum())
            ties = int((differences == 0).sum())
            assert 1 - (misses + 0.5 * ties) / differences.size >= 0.80
            results[feature] = dict(misses=misses, ties=ties,
                                    contrast=float(yes.mean() - no.mean()))
        assert results[1613]['contrast'] > results[752]['contrast']
        out[panel] = dict(yellow=len(yes), other=len(no), pairs=differences.size,
                          features=results)
    v2 = out['V2']
    assert (v2['yellow'], v2['other'], v2['pairs']) == (72, 408, 29376)
    assert [(v2['features'][f]['misses'], v2['features'][f]['ties'])
            for f in (1613, 752)] == [(1, 0), (0, 0)]
    assert out['V1']['features'][1613]['misses'] == out['V1']['features'][1613]['ties'] == 0
    return out


def check_candidates():
    """Check the two red features and count changes under actual resampling."""
    match = read(ROOT / 'research/baseline/frozen/matching.json')['per_seed']
    data = read(ROOT / 'replay/p1_p2/data.json')
    pair = match['2']['colors']['red']
    ids = [pair['feature'], pair['runner_up']]
    assert ids == [719, 2380] and pair['auroc'] == pair['runner_up_auroc'] == 1
    with (ROOT / 'docs/report/red_responses.csv').open(encoding='utf-8') as stream:
        groups = {(int(r['feature']), r['group']): r for r in csv.DictReader(stream)}
    assert len(groups) == 4

    trials = [g for g in data['P1'] if g['color'] == 'red']
    assert len(trials) == 40 and all(g['rank_features'][1] == ids for g in trials)
    comparison = []
    for i, feature in enumerate(ids):
        red, other = groups[feature, 'red'], groups[feature, 'other']
        assert (int(red['count']), int(other['count'])) == (50, 430)
        assert float(red['minimum']) > float(other['maximum'])
        contrast = float(red['sum']) / 50 - float(other['sum']) / 430
        increase = mean(g['first_two'][1][i] for g in trials)
        assert round(contrast, 2) == [4.74, 2.06][i]
        assert round(increase, 2) == [1.54, 0.27][i]
        comparison.append(dict(feature=feature, contrast=contrast, score_change=increase))

    switches = selections = 0
    for color, draws in data['selection'].items():
        for seed, choices in enumerate(draws, 1):
            top = match[str(seed)]['colors'][color]['feature']
            switches += sum(choice != top for choice in choices)
            selections += len(choices)
    assert (switches, selections) == (3516, 18000)

    # Take absolute differences on each image before averaging across colors.
    assert set(Counter(g['color'] for g in data['P1']).values()) == {40}
    candidates, runs = [], []
    for scene in data['P1']:
        scores = scene['first_two']
        candidates.append(mean(abs(x-y) for x,y in scores))
        runs.append(mean(abs(x[0]-y[0]) for x,y in combinations(scores, 2)))
    assert round(mean(candidates), 3) == 0.744
    assert round(mean(runs), 3) == 0.561
    return dict(red_example=comparison, switches=switches, selections=selections,
                forced_replacement=mean(candidates), across_runs=mean(runs))


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="Print a concise PASS summary instead of the full JSON report.")
    args = parser.parse_args(argv)
    result = {'P4': compute(ROOT / 'SAE-Final/04_Replay'),
              'yellow_ranking': check_yellow_ranking(), 'P1': check_candidates()}
    if args.quiet:
        p4 = result['P4']
        v2 = result['yellow_ranking']['V2']
        p1 = result['P1']
        print(
            f"PASS revised report: {p4['scene_count']} scenes, "
            f"{p4['distinct_feature_edits']:,} edits ({p4['higher_target_share']:,} positive, "
            f"0 answer flips), {v2['pairs']:,} V2 yellow pairs, {p1['selections']:,} P1 selections",
            flush=True,
        )
    else:
        print(json.dumps(result, indent=2))
    return result


if __name__ == '__main__':
    main()
