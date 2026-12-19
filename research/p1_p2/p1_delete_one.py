"""Post-hoc leave-one-validation-group-out sensitivity. CPU only."""
import argparse
import csv
import hashlib
import json
import time
from pathlib import Path
import numpy as np
import replay_selection as replay

ROOT = Path(__file__).resolve().parent
COLORS = replay.COLORS
EXPECTED = {
    'replay_selection.py': 'bf1708a378dc657af318bb0ebc4adde5f52ba3024cf7ee05e34f6478c466c950',
    'selection_full/replay.json': '83d8528681d9f06c008e9fa6af49197487a9df00584cc48509691dbf8bb9d88f',
    'p1_full/results.json': 'c0c11778a67b7c0eb47ec6014d146d24a0fcb108bde856dd15e76be4176e6ad6',
}

def require(condition, message):
    if not condition:
        raise ValueError(message)

def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))

def deletion_weights(n):
    require(n > 1, 'At least two validation groups required')
    return np.ones((n, n), dtype=np.int64) - np.eye(n, dtype=np.int64)

def effect_lookup(selected, effects):
    require(len(selected) == len(effects), 'Effect trajectory length mismatch')
    table = {}
    for feature, value in zip(selected, effects):
        if feature is None:
            continue
        require(np.isfinite(value), 'Nonfinite measured effect')
        if feature in table:
            require(abs(table[feature] - value) <= 1e-12, 'Inconsistent frozen effect')
        table[feature] = float(value)
    return table

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), 'Output already exists')
    start = time.time()
    for name, expected in EXPECTED.items():
        require(sha(ROOT / name) == expected, 'Input hash mismatch ' + name)
    frozen_path = ROOT.parent / 'sae-seed-consistency/frozen/matching.json'
    require(sha(frozen_path) == '9f637df937e188e3c2d05e59c3fc8f9abc2a955eb432065f564891f4de9dee13', 'Matching hash')
    frozen = load(frozen_path)
    original = load(ROOT / 'selection_full/replay.json')
    measured = load(ROOT / 'p1_full/results.json')
    extra_hashes = {Path(name).name: value for name, value in measured['extra_hashes'].items()}
    paths = list((ROOT / 'extra_json/formal').glob('*.json'))
    require(len(paths) == 120 and set(p.name for p in paths) == set(extra_hashes), 'Extra manifest mismatch')
    for path in paths:
        require(sha(path) == extra_hashes[path.name], 'Extra hash ' + path.name)
    weights = deletion_weights(40)
    raw = {}
    for seed in (1, 2, 3):
        path = ROOT / 'validation' / f'seed{seed}.npz'
        require(sha(path) == original['input_sha256'][str(seed)], 'Validation hash')
        result, groups = replay.replay_seed(path, frozen['per_seed'][str(seed)]['colors'], weights, full=True)
        require(groups == original['group_order'], 'Validation group order mismatch')
        raw[str(seed)] = result
    rows = []
    summaries = {}
    for color in COLORS:
        summaries[color] = {}
        for seed in (1, 2, 3):
            key = str(seed)
            first = frozen['per_seed'][key]['colors'][color]['feature']
            second = frozen['per_seed'][key]['colors'][color]['runner_up']
            table = effect_lookup(original['raw'][key][color]['selected'], measured['colors'][color]['Y_sb'][seed - 1])
            counts = {}
            changed = outside = unmatched = unmeasured = 0
            for index, (feature, status) in enumerate(zip(raw[key][color]['selected'], raw[key][color]['status'])):
                require(status != 'invalid', 'Invalid delete-one positive/negative classes')
                counts[str(feature)] = counts.get(str(feature), 0) + 1
                changed += int(feature != first)
                outside += int(feature is not None and feature not in (first, second))
                unmatched += int(feature is None)
                unmeasured += int(feature is not None and feature not in table)
                rows.append({'color': color, 'seed': seed, 'deleted_group': groups[index], 'original_feature': first, 'selected_feature': feature, 'status': status, 'outside_pair': feature is not None and feature not in (first, second), 'measured_mean_effect': table.get(feature)})
            summaries[color][key] = {'changed': changed, 'total': 40, 'outside_pair': outside, 'unmatched': unmatched, 'unmeasured': unmeasured, 'selected_counts': counts}
    require(len(rows) == 720, 'Incomplete deletion table')
    red = [row for row in rows if row['color'] == 'red']
    strongest = 0
    complete = 0
    for index in range(40):
        values = [red[seed * 40 + index]['measured_mean_effect'] for seed in range(3)]
        if all(value is not None for value in values):
            complete += 1
            strongest += int(values[1] > max(values[0], values[2]))
    distinct = np.count_nonzero(np.asarray(original['weights']), axis=1)
    output = {'analysis': 'Post-hoc delete-one-validation-group sensitivity, not a future selection probability or a new primary test.', 'input_sha256': EXPECTED, 'validation_sha256': original['input_sha256'], 'script_sha256': sha(__file__), 'group_order': groups, 'weights': weights.tolist(), 'summary': summaries, 'red_seed2_strictly_strongest': strongest, 'red_complete_effect_replicates': complete, 'original_bootstrap_distinct_groups': {'mean': float(distinct.mean()), 'min': int(distinct.min()), 'max': int(distinct.max())}, 'rows': rows, 'seconds': time.time() - start}
    text = json.dumps(output, indent=2, allow_nan=False)
    json.loads(text)
    lines = ['# 逐组删除验证敏感性分析', '', '本项为后验分析。每次从40个原验证场景组中删除一整组，所有颜色和字典共用删除索引。保留39个不同组，与有放回重抽40次的扰动不同。', '', '| 颜色 | S1更换 | S2更换 | S3更换 | 出前二 | 未匹配 | 未测量 |', '| --- | --- | --- | --- | --- | --- | --- |']
    for color in COLORS:
        v = summaries[color]
        lines.append('| ' + color + ' | ' + ' | '.join(str(v[str(s)]['changed']) + '/40' for s in (1, 2, 3)) + ' | ' + ' | '.join(str(sum(v[str(s)][name] for s in (1, 2, 3))) for name in ('outside_pair', 'unmatched', 'unmeasured')) + ' |')
    lines.extend(['', f'原1000次有放回重抽的不同组数均值为 {distinct.mean():.3f}。红色S2在可完整恢复效果的 {complete} 次中严格最强 {strongest} 次。', '', '红色S2发生更换的删除组如下。'])
    for row in red[40:80]:
        if row['selected_feature'] != row['original_feature']:
            lines.append(f"- {row['deleted_group']}，选中 {row['selected_feature']}，冻结平均效应 {row['measured_mean_effect']}")
    lines.extend(['', '效果只从已有1000次选择轨迹和已实测效应查表。未覆盖的特征保持缺失，不补填。固定三个SAE和当前验证集，本项不能外推训练总体。'])
    args.output.mkdir(parents=True)
    (args.output / 'results.json').write_text(text, encoding='utf-8')
    (args.output / 'summary.md').write_text('\n'.join(lines) + '\n', encoding='utf-8')
    with (args.output / 'deletions.csv').open('x', encoding='utf-8', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps({key: output[key] for key in ('summary', 'red_seed2_strictly_strongest', 'original_bootstrap_distinct_groups', 'seconds')}, indent=2))

if __name__ == '__main__':
    main()