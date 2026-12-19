"""Portable measured-effect statistical verification. Python and NumPy only."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

COLORS = ['red', 'blue', 'green', 'yellow', 'purple', 'orange']
ALLOWED = {'data.json', 'recalculate.py', 'effects.csv', 'p2_effects.csv', 'README.md'}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def close(actual, expected, label):
    require(np.allclose(actual, expected, rtol=0, atol=1e-12), 'Numerical mismatch ' + label)

def array(value, shape):
    result = np.asarray(value, dtype=float)
    require(result.shape == shape and np.isfinite(result).all(), 'Invalid matrix shape or values')
    return result

def p1_metric(x):
    within = np.abs(x[:, :, 0] - x[:, :, 1]).mean(axis=1)
    between = np.mean([np.abs(x[:, a, 0] - x[:, b, 0]) for a, b in [(0, 1), (0, 2), (1, 2)]], axis=0)
    return within - between

def p2_metrics(x):
    coverage = np.mean([np.abs(x[:, a, :] - x[:, b, :]).mean(axis=1) for a, b in [(0, 1), (0, 2), (1, 2)]], axis=0)
    direction = np.mean([np.abs(x[:, :, a] - x[:, :, b]).mean(axis=1) for a, b in [(0, 1), (0, 2), (1, 2)]], axis=0)
    return coverage, direction, coverage - direction

def bootstrap(cells):
    rng = np.random.default_rng(2026121701)
    draws = np.zeros(10000)
    for color in COLORS:
        values = np.asarray(cells[color], dtype=float)
        require(len(values) == 40, 'Expected forty groups per color')
        indices = rng.integers(40, size=(10000, 40))
        draws += values[indices].mean(axis=1) / 6
    return {'estimate': float(np.mean([np.mean(cells[c]) for c in COLORS])), 'ci97_5': np.quantile(draws, [.0125, .9875]).tolist()}

def ordered(records, color):
    return sorted([g for g in records if g['color'] == color], key=lambda g: g['id'])

def validate_equal(equal, full):
    require(len(equal) == len(full) == 240, 'Equal/full group count')
    sources = {g['id']: g for g in full}
    require(len({g['id'] for g in equal}) == 240 and {g['id'] for g in equal} == set(sources), 'Equal group identities')
    for group in equal:
        source = sources[group['id']]
        require(group['color'] == source['color'], 'Equal color mismatch')
        require(group['source_sha256'] == source['source_sha256'], 'Equal source hash mismatch')
        draws = array(group['draws'], (3, 3, 3))
        mean = array(group['matrix'], (3, 3))
        close(draws.mean(axis=0), mean, 'Three-draw mean')
        require(group['n_min'] == min(source['n']), 'Minimum count mismatch')
        if group['n_min'] == 0:
            require((draws == 0).all(), 'Empty supports must stay zero')

def verify(folder):
    require(__debug__, 'Optimized mode is unsupported. Use python -B without -O.')
    folder = Path(folder)
    checksums = json.loads((folder / 'SHA256SUMS.json').read_text(encoding='utf-8'))
    require(set(checksums) == ALLOWED, 'Unexpected checksum whitelist')
    for name, expected in checksums.items():
        require(Path(name).name == name and len(expected) == 64, 'Invalid checksum path')
        target = folder / name
        require(target.is_file() and sha(target) == expected, 'Damaged file ' + name)
    data = json.loads((folder / 'data.json').read_text(encoding='utf-8'))
    require(len(data['P1']) == len(data['P2']) == 240, 'Complete P1/P2 group count')
    p1_by_id = {g['id']: g for g in data['P1']}
    p2_by_id = {g['id']: g for g in data['P2']}
    require(len(p1_by_id) == len(p2_by_id) == 240 and set(p1_by_id) == set(p2_by_id), 'Scene pairing')
    for gid, group in p1_by_id.items():
        require(group['color'] == p2_by_id[gid]['color'], 'Color pairing')
        array(group['first_two'], (3, 2))
        require(len(group['rank_features']) == 3, 'Rank dictionaries')
        for seed in range(3):
            features = group['rank_features'][seed]
            require(len(features) == len(set(features)) == 2, 'Rank IDs')
            for rank, feature in enumerate(features):
                close(group['first_two'][seed][rank], group['features'][str(seed)][str(feature)], 'Rank effect mapping')
        array(p2_by_id[gid]['matrix'], (3, 3))
        counts = p2_by_id[gid]['n']
        require(len(counts) == 3 and min(counts) >= 0, 'Token counts')
    p1_cells = {}
    p2_cells = {}
    per_color = {}
    pick_variances = []
    dictionary_variances = []
    absolute_within = []
    absolute_between = []
    for color in COLORS:
        groups = ordered(data['P1'], color)
        require(len(groups) == 40, 'P1 color count')
        p1_cells[color] = p1_metric(np.asarray([g['first_two'] for g in groups]))
        p2_cells[color] = p2_metrics(np.asarray([g['matrix'] for g in ordered(data['P2'], color)]))[2]
        selected = data['selection'][color]
        require(len(selected) == 3 and all(len(v) == 1000 for v in selected), 'Three by thousand selections')
        effects = np.empty((40, 3, 1000))
        for image, group in enumerate(groups):
            for seed in range(3):
                lookup = group['features'][str(seed)]
                require(all(str(f) in lookup for f in selected[seed]), 'Unmeasured selected feature')
                effects[image, seed] = [lookup[str(f)] for f in selected[seed]]
        require(np.isfinite(effects).all(), 'Finite selected effects')
        means = effects.mean(axis=0)
        vp = float(means.var(axis=1).mean())
        vd = float(means.mean(axis=1).var())
        within = []
        for image in range(40):
            for seed in range(3):
                values, counts = np.unique(effects[image, seed], return_counts=True)
                probabilities = counts / 1000
                within.append(float(np.sum(np.abs(values[:, None] - values[None, :]) * probabilities[:, None] * probabilities[None, :])))
        aa = float(np.mean(within))
        dd = float(np.mean([np.abs(effects[:, a] - effects[:, b]).mean() for a, b in [(0, 1), (0, 2), (1, 2)]]))
        absolute_within.append(aa)
        absolute_between.append(dd)
        pick_variances.append(vp)
        dictionary_variances.append(vd)
        per_color[color] = {'A': aa, 'D': dd, 'sqrt_V_pick': vp ** .5, 'sqrt_V_dict': vd ** .5}
    result = {'G1': bootstrap(p1_cells), 'G2': bootstrap(p2_cells), 'reselection': per_color, 'overall_reselection': {'A': float(np.mean(absolute_within)), 'D': float(np.mean(absolute_between)), 'sqrt_V_pick': float(np.sqrt(np.mean(pick_variances))), 'sqrt_V_dict': float(np.sqrt(np.mean(dictionary_variances)))}}
    for name in ['G1', 'G2']:
        close(result[name]['estimate'], data['expected'][name]['estimate'], name)
        close(result[name]['ci97_5'], data['expected'][name]['ci97_5'], name + ' interval')
    for name, value in result['overall_reselection'].items():
        close(value, data['expected']['reselection'][name], name)
    if data.get('equal'):
        validate_equal(data['equal'], data['P2'])
        require(set(data['source_sha256']) >= {'p2_equal/groups.json', 'p2_equal/results.json', 'p2_equal_plan.json'}, 'Equal source hashes missing')
        equal_cells = {c: p2_metrics(np.asarray([g['matrix'] for g in ordered(data['equal'], c)]))[2] for c in COLORS}
        result['equal_G2'] = bootstrap(equal_cells)
        result['full_minus_equal_G2'] = bootstrap({c: p2_cells[c] - equal_cells[c] for c in COLORS})
        for name in ['equal_G2', 'full_minus_equal_G2']:
            close(result[name]['estimate'], data['equal_expected'][name]['estimate'], name)
            close(result[name]['ci97_5'], data['equal_expected'][name]['ci97_5'], name + ' interval')
        for label, records in [('full', data['P2']), ('equal', data['equal'])]:
            matrices = np.asarray([g['matrix'] for g in sorted(records, key=lambda g: (COLORS.index(g['color']), g['id']))])
            cm, cd, _ = p2_metrics(matrices)
            result[label + '_CM'] = float(cm.mean())
            result[label + '_CD'] = float(cd.mean())
            close(result[label + '_CM'], data['equal_expected'][label]['CM'], label + ' CM')
            close(result[label + '_CD'], data['equal_expected'][label]['CD'], label + ' CD')
    return result

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', type=Path, default=Path(__file__).resolve().parent)
    arguments = parser.parse_args()
    print(json.dumps(verify(arguments.input), indent=1))