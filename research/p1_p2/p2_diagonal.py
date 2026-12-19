"""Post-hoc paired diagonal and column contrasts at full/equal support."""
import argparse
import hashlib
import json
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parent
COLORS = ['red', 'blue', 'green', 'yellow', 'purple', 'orange']
PAIRS = [(0, 1), (0, 2), (1, 2)]
NAMES = ['diagonal_s1', 'diagonal_s2', 'diagonal_s3', 'column_s1', 'column_s2', 'column_s3', 'diagonal_s1_minus_s2', 'diagonal_s1_minus_s3', 'diagonal_s2_minus_s3', 'column_s1_minus_s2', 'column_s1_minus_s3', 'column_s2_minus_s3']
LOCKS = {
    'p2/groups.json': '343e46f813fd26801b0c0907ffbe7f159f69f9ec81446012533f98a4e94fe02c',
    'p2_equal/groups.json': 'd565a1c4add47f1c87b15a602a1b16048275146542cda36e533ae2a909d871c4',
    'p2_equal/results.json': 'd1b8ba243f9902d6fb0c57fc6d83a88b6322348eb543f532e7c8593f18f650ed',
    'p2_equal_plan.json': '5a7404be515fcdb1be5618e0e536e51369dbf053d18f21249029802375140675',
}


def require(value, message):
    if not value:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def measurements(matrix):
    matrix = np.asarray(matrix, dtype=float)
    require(matrix.ndim == 3 and matrix.shape[1:] == (3, 3), 'Expected image by row by direction matrix')
    require(np.isfinite(matrix).all(), 'Nonfinite effects')
    diagonal = np.diagonal(matrix, axis1=1, axis2=2)
    columns = matrix.mean(axis=1)
    diagonal_pairs = np.stack([diagonal[:, a] - diagonal[:, b] for a, b in PAIRS], axis=1)
    column_pairs = np.stack([columns[:, a] - columns[:, b] for a, b in PAIRS], axis=1)
    return np.concatenate([diagonal, columns, diagonal_pairs, column_pairs], axis=1)


def paired_measurements(full, equal):
    full = np.asarray(full, dtype=float)
    equal = np.asarray(equal, dtype=float)
    require(full.shape == equal.shape, 'Paired matrix shape mismatch')
    left = measurements(full)
    right = measurements(equal)
    return np.stack([left, right, left - right], axis=1)


def summarize(point, bootstrap):
    require(point.shape == (3, len(NAMES)), 'Point summary shape')
    return {name: {label: {'estimate': float(point[j, k]), 'ci97_5': np.quantile(bootstrap[:, j, k], [.0125, .9875]).tolist()} for j, label in enumerate(['full', 'equal', 'full_minus_equal'])} for k, name in enumerate(NAMES)}


def paired_input(full_rows, equal_rows):
    full = {row['group_id']: row for row in full_rows}
    equal = {row['group_id']: row for row in equal_rows}
    require(len(full) == len(full_rows) == 240 and len(equal) == len(equal_rows) == 240, '240 unique paired groups required')
    require(full.keys() == equal.keys(), 'Unpaired image identifiers')
    for gid, row in equal.items():
        source = full[gid]
        require(row['color'] == source['color'] and row['color'] in COLORS, 'Color mismatch')
        require(row['source_sha256'] == source['sha256'], 'Source hash mismatch')
        require(np.allclose(row['full'], source['Y'], atol=1e-12, rtol=0), 'Source effect mismatch')
        draws = np.asarray(row['draws'], dtype=float)
        require(draws.shape == (3, 3, 3) and np.isfinite(draws).all(), 'Three finite draws required')
        require(np.allclose(draws.mean(0), row['equal'], atol=1e-12, rtol=0), 'Draw mean mismatch')
        require(row['n_min'] == source['n_min'] == min(source['n']), 'Minimum support mismatch')
        if row['n_min'] == 0:
            require(np.all(draws == 0), 'Empty supports must remain zero')
    return full, equal


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), 'Output exists')
    for name, expected in LOCKS.items():
        require(sha(ROOT / name) == expected, 'Hash mismatch ' + name)
    require(load(ROOT / 'p2_equal/results.json')['plan_sha256'] == LOCKS['p2_equal_plan.json'], 'Plan binding')
    full, equal = paired_input(load(ROOT / 'p2/groups.json'), load(ROOT / 'p2_equal/groups.json'))
    rng = np.random.default_rng(2026121701)
    points = []
    bootstraps = []
    by_color = {}
    for color in COLORS:
        ids = sorted(gid for gid in full if full[gid]['color'] == color)
        require(len(ids) == 40, '40 paired groups per color required')
        values = paired_measurements([full[gid]['Y'] for gid in ids], [equal[gid]['equal'] for gid in ids])
        # One common group-index matrix preserves all paired contrasts.
        indices = rng.integers(40, size=(10000, 40))
        boot = values[indices].mean(axis=1)
        point = values.mean(axis=0)
        by_color[color] = summarize(point, boot)
        points.append(point)
        bootstraps.append(boot)
    result = {'overall': summarize(np.mean(points, axis=0), np.mean(bootstraps, axis=0)), 'colors': by_color, 'replicates': 10000, 'seed': 2026121701, 'zero_n_min_retained': sum(row['n_min'] == 0 for row in equal.values()), 'input_sha256': LOCKS, 'script_sha256': sha(__file__), 'interpretation': 'Post-hoc description, fixed three dictionaries. Positive Y denotes weakening. Diagonal cells change mask and direction together. Column means average over the same three mask rows. Intervals resample paired scenes, retain empty support, and weight colors equally. Descriptive rank reversal is not a significance claim or a causal fraction attributed to token count.'}
    text = json.dumps(result, indent=2, allow_nan=False)
    json.loads(text)
    lines = ['# P2对角与方向列平均的等数敏感性', '', '本项为事后描述，保留全部240图及6个最小支持为空的组。Y正值表示削弱。对角同时随mask与方向改变，列平均则固定方向并跨三行平均，两者不能混同。所有差为有符号的前者减后者。', '', '总体按六色等权，色内同图配对重抽10000次，区间为97.5%场景区间。排名变化不作为显著推断，不解释为数量的因果比例。', '', '| 指标 | 完整 [97.5% CI] | 等数 [97.5% CI] | 完整减等数 [97.5% CI] |', '| --- | --- | --- | --- |']
    def cell(value):
        lo, hi = value['ci97_5']
        return f"{value['estimate']:.5f} [{lo:.5f}, {hi:.5f}]"
    for name, values in result['overall'].items():
        lines.append('| ' + name + ' | ' + ' | '.join(cell(values[label]) for label in ['full', 'equal', 'full_minus_equal']) + ' |')
    lines.extend(['', '分色的所有对角、列平均及三对有符号差的点和区间均保存在results.json。完整与等数使用相同重抽索引，三次token抽样先在同图同格平均，不作为独立样本。'])
    args.output.mkdir(parents=True)
    (args.output / 'results.json').write_text(text, encoding='utf-8')
    (args.output / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    print('\n'.join(lines))


if __name__ == '__main__':
    main()