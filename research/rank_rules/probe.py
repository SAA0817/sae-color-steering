"""Validation-only rank probe. No intervention effects, test data or network imports."""
import hashlib
import json
import time
from collections import Counter
from pathlib import Path
import numpy as np

ROOT = Path(__file__).resolve().parents[1] / "p1_p2"
COLORS = ['red', 'blue', 'green', 'yellow', 'purple', 'orange']
METHODS = ['A', 'B', 'C', 'D', 'E']
MANIFEST_SHA = 'ec856e1adb32aee241227ea50ae71c5f047dba5784063e476eef49bb5cfe8876'
MATCH_SHA = '9f637df937e188e3c2d05e59c3fc8f9abc2a955eb432065f564891f4de9dee13'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_json(path):
    return json.loads(path.read_text(encoding='utf-8'))


def group_sums(values, indices):
    output = np.zeros((40, values.shape[1]), dtype=np.float64)
    np.add.at(output, indices, values)
    return output


def pair_counts(scores, positive, group_index):
    """Integer twice-Mann-Whitney wins for each feature and positive/negative group pair."""
    pos_groups = group_index[positive]
    neg_groups = group_index[~positive]
    pair_index = (pos_groups[:, None] * 40 + neg_groups[None, :]).ravel()
    output = np.empty((scores.shape[1], 1600), dtype=np.int64)
    for feature in range(scores.shape[1]):
        left = scores[positive, feature][:, None]
        right = scores[~positive, feature][None, :]
        wins = 2 * (left > right).astype(np.int64) + (left == right)
        counts = np.bincount(pair_index, weights=wins.ravel(), minlength=1600)
        require(np.all(counts == counts.astype(np.int64)), 'Noninteger group-pair count')
        output[feature] = counts.astype(np.int64)
    return output


def quadratic_counts(weights, counts):
    pairs = (weights[:, :, None] * weights[:, None, :]).reshape(len(weights), 1600)
    # All operands and sums are small integers exactly representable as float64.
    raw = pairs.astype(np.float64) @ counts.T.astype(np.float64)
    integer = raw.astype(np.int64)
    require(np.array_equal(raw, integer), 'Loss of exact integer AUC numerator')
    return integer


def standardized_delta(delta, pos_second, neg_second, pos_mean, neg_mean):
    vp = pos_second - pos_mean ** 2
    vn = neg_second - neg_mean ** 2
    require(np.min(vp) >= -1e-9 and np.min(vn) >= -1e-9, 'Negative population variance')
    variance = (np.maximum(vp, 0) + np.maximum(vn, 0)) / 2
    denominator = np.sqrt(variance)
    score = np.divide(delta, denominator, out=np.zeros_like(delta), where=denominator > 0)
    zero = denominator == 0
    score[zero & (delta > 0)] = np.inf
    score[zero & (delta < 0)] = -np.inf
    return score, zero


def pick(ids, numerators, denominator, mu, delta, standardized, eligible):
    chosen = {}
    indices = np.flatnonzero(eligible)
    if denominator == 0:
        return {method: None for method in METHODS}, 'invalid'
    indices = indices[5 * numerators[indices] >= 4 * denominator]
    if not len(indices):
        return {method: None for method in METHODS}, 'unmatched'
    def winner(primary, secondary=None, subset=indices):
        if secondary is None:
            order = np.lexsort((ids[subset], -primary[subset]))
        else:
            order = np.lexsort((ids[subset], -secondary[subset], -primary[subset]))
        return int(ids[subset[order[0]]])
    chosen['A'] = winner(numerators, mu)
    chosen['B'] = winner(numerators, delta)
    chosen['C'] = winner(delta)
    chosen['D'] = winner(standardized)
    highest = numerators[indices].max()
    near = indices[1000 * (highest - numerators[indices]) <= denominator]
    chosen['E'] = winner(mu, subset=near)
    return chosen, 'matched'


def naive_auc(values, positive, weights):
    left = values[positive][:, None]
    right = values[~positive][None, :]
    pairs = weights[positive][:, None] * weights[~positive][None, :]
    denominator = int(weights[positive].sum()) * int(weights[~positive].sum())
    return float(np.sum(pairs * ((left > right) + .5 * (left == right))) / denominator) if denominator else None


def self_tests():
    values = np.array([[0., 1.], [1., 2.], [1., 1.], [2., 0.]])
    positive = np.array([True, True, False, False])
    groups = np.array([0, 1, 2, 3])
    w = np.zeros((1, 40), dtype=np.int64)
    w[0, :4] = [2, 1, 3, 1]
    counts = pair_counts(values, positive, groups)
    number = quadratic_counts(w, counts)[0]
    for f in range(2):
        require(number[f] / (2 * 3 * 4) == naive_auc(values[:, f], positive, w[0, groups]), 'Weighted ties self-test')
    ids = np.array([4, 7])
    chosen, status = pick(ids, np.array([1000, 999]), 1000, np.array([1., 2.]), np.array([3., 4.]), np.array([1., 2.]), np.ones(2, bool))
    require(status == 'matched' and chosen['A'] == 4 and chosen['E'] == 7, 'Near tie self-test')
    chosen, _ = pick(ids, np.array([1000, 1000]), 1000, np.array([2., 1.]), np.array([1., 3.]), np.array([1., 2.]), np.ones(2, bool))
    require(chosen['A'] == 4 and chosen['B'] == 7, 'Tie-break self-test')
    score, zero = standardized_delta(np.array([1., 0.]), np.array([1., 0.]), np.array([0., 0.]), np.array([1., 0.]), np.array([0., 0.]))
    require(zero.all() and np.isposinf(score[0]) and score[1] == 0, 'Zero variance self-test')
    _, status = pick(ids, np.array([799, 700]), 1000, np.ones(2), np.ones(2), np.ones(2), np.ones(2, bool))
    require(status == 'unmatched', 'Cutoff self-test')
    _, status = pick(ids, np.array([0, 0]), 0, np.ones(2), np.ones(2), np.ones(2), np.ones(2, bool))
    require(status == 'invalid', 'Missing class self-test')
    return 7


def main():
    start = time.perf_counter()
    output = Path(__file__).with_name('summary.json')
    require(not output.exists(), 'Output exists')
    tests = self_tests()
    manifest = ROOT / 'SHA256SUMS.json'
    require(sha(manifest) == MANIFEST_SHA, 'Manifest SHA mismatch')
    sums = read_json(manifest)['files']
    inputs = ['validation/seed1.npz', 'validation/seed2.npz', 'validation/seed3.npz', 'selection_full/replay.json', 'replay_selection.py']
    for name in inputs:
        require(sha(ROOT / name) == sums[name], 'Input SHA mismatch ' + name)
    matching_path = ROOT.parent / 'sae-seed-consistency/frozen/matching.json'
    require(sha(matching_path) == MATCH_SHA, 'Matching SHA mismatch')
    matching = read_json(matching_path)
    original = read_json(ROOT / 'selection_full/replay.json')
    rng = np.random.default_rng(2026121702)
    draw = rng.integers(40, size=(1000, 40))
    bootstrap = np.stack([np.bincount(row, minlength=40) for row in draw])
    require(np.array_equal(bootstrap, original['weights']), 'Original shared bootstrap matrix mismatch')
    weights = np.vstack([np.ones(40, dtype=np.int64), bootstrap])
    oob = (bootstrap == 0).astype(np.int64)
    cells = []
    baseline_original = 0
    baseline_replay = 0
    for seed in (1, 2, 3):
        with np.load(ROOT / f'validation/seed{seed}.npz', allow_pickle=False) as z:
            scores = z['codes'].astype(np.float64)
            labels = z['colors']
            groups = sorted(set(z['groups']))
            require(groups == original['group_order'] == matching['group_ids'], 'Group ordering mismatch')
            index = np.array([groups.index(g) for g in z['groups']])
            require(scores.shape == (480, 4096) and np.isfinite(scores).all() and np.min(scores) >= 0, 'Score schema')
            fires = np.stack([z[g + '_frequency_count'] for g in groups])
            tokens = np.array([int(z[g + '_n_tokens']) for g in groups])
            frequencies = (weights @ fires) / (weights @ tokens)[:, None]
            frequency_gate = (frequencies >= .01) & (frequencies <= .5)
            for color in COLORS:
                pos = labels == color
                npg = np.bincount(index[pos], minlength=40)
                nng = np.bincount(index[~pos], minlength=40)
                npos = weights @ npg
                nneg = weights @ nng
                active = group_sums((scores[pos] > 0).astype(float), index[pos])
                positive_active = weights @ active
                possible = 5 * positive_active >= 3 * npos[:, None]
                # This upper bound is applied per replicate to all 4096 candidates.
                union = np.any(frequency_gate & possible, axis=0)
                ids = np.flatnonzero(union)
                require(len(ids) > 0, 'No potentially qualified feature')
                ss = scores[:, ids]
                u = pair_counts(ss, pos, index)
                numerator = quadratic_counts(weights, u)
                denominator = 2 * npos * nneg
                p_sum = group_sums(ss[pos], index[pos])
                n_sum = group_sums(ss[~pos], index[~pos])
                p_sq = group_sums(ss[pos] ** 2, index[pos])
                n_sq = group_sums(ss[~pos] ** 2, index[~pos])
                pm = (weights @ p_sum) / npos[:, None]
                nm = (weights @ n_sum) / nneg[:, None]
                delta = pm - nm
                standardized, zero = standardized_delta(delta, (weights @ p_sq) / npos[:, None], (weights @ n_sq) / nneg[:, None], pm, nm)
                active_sum = weights @ np.stack([z[g + '_' + color + '_sum'][ids] for g in groups])
                active_count = weights @ np.stack([z[g + '_' + color + '_count'][ids] for g in groups])
                mu = np.divide(active_sum, active_count, out=np.zeros_like(active_sum), where=active_count > 0)
                sequences = {m: [] for m in METHODS}
                full_winners = {}
                statuses = []
                for b in range(1001):
                    gate = frequency_gate[b, ids] & possible[b, ids]
                    chosen, status = pick(ids, numerator[b], int(denominator[b]), mu[b], delta[b], standardized[b], gate)
                    if b == 0:
                        full_winners = chosen
                    else:
                        statuses.append(status)
                        for method in METHODS:
                            sequences[method].append(chosen[method])
                require(full_winners['A'] == matching['per_seed'][str(seed)]['colors'][color]['feature'], 'Original A winner mismatch')
                require(sequences['A'] == original['raw'][str(seed)][color]['selected'], 'A bootstrap trajectory mismatch')
                baseline_original += 1
                baseline_replay += 1000
                oob_npos = oob @ npg
                oob_nneg = oob @ nng
                oob_num = quadratic_counts(oob, u)
                oob_den = 2 * oob_npos * oob_nneg
                lookup = {int(feature): j for j, feature in enumerate(ids)}
                record = {'seed': seed, 'color': color, 'possible_union_count': len(ids), 'invalid': statuses.count('invalid'), 'unmatched': statuses.count('unmatched'), 'methods': {}}
                for method in METHODS:
                    sequence = sequences[method]
                    counts = Counter(feature for feature in sequence if feature is not None)
                    matched = sum(counts.values())
                    winner = full_winners[method]
                    auc = float(numerator[0, lookup[winner]] / denominator[0]) if winner is not None else None
                    evaluations = [float(oob_num[b, lookup[feature]] / oob_den[b]) for b, feature in enumerate(sequence) if feature is not None and oob_den[b] > 0]
                    # Independent pairwise check of a few OOB and resampled AUCs.
                    for b in (0, 17, 501):
                        feature = sequence[b]
                        if feature is not None and oob_den[b] > 0:
                            check_auc = naive_auc(scores[:, feature], pos, oob[b, index])
                            require(abs(check_auc - oob_num[b, lookup[feature]] / oob_den[b]) <= 1e-15, 'Independent OOB AUC mismatch')
                    record['methods'][method] = {'full_sample_feature': winner, 'full_sample_AUROC': auc, 'top1_retention': counts[winner] / 1000 if winner is not None else None, 'same_feature_probability_conditional_matched': float(sum((n / matched) ** 2 for n in counts.values())) if matched else None, 'matched_replicates': matched, 'fully_stable': winner is not None and counts[winner] == 1000, 'OOB_AUROC_mean': float(np.mean(evaluations)) if evaluations else None, 'OOB_valid': len(evaluations), 'counts': {str(k): int(v) for k, v in sorted(counts.items(), key=lambda item: (-item[1], item[0]))}, 'selected_zero_standard_deviation_count': sum(zero[b + 1, lookup[f]] for b, f in enumerate(sequence) if f is not None) if method == 'D' else None}
                cells.append(record)
                print(json.dumps({'seed': seed, 'color': color, 'potential_features': len(ids), 'A_retention': record['methods']['A']['top1_retention']}), flush=True)
    summaries = {}
    for method in METHODS:
        entries = [cell['methods'][method] for cell in cells]
        retention_change = [entry['top1_retention'] - cell['methods']['A']['top1_retention'] for cell, entry in zip(cells, entries)]
        agreement_change = [entry['same_feature_probability_conditional_matched'] - cell['methods']['A']['same_feature_probability_conditional_matched'] for cell, entry in zip(cells, entries)]
        worst = min(cells, key=lambda cell: cell['methods'][method]['OOB_AUROC_mean'])
        summaries[method] = {'mean_top1_retention': float(np.mean([entry['top1_retention'] for entry in entries])), 'mean_same_feature_probability': float(np.mean([entry['same_feature_probability_conditional_matched'] for entry in entries])), 'fully_stable_cells': sum(entry['fully_stable'] for entry in entries), 'retention_vs_A': {'improved': sum(v > 1e-12 for v in retention_change), 'worse': sum(v < -1e-12 for v in retention_change), 'same': sum(abs(v) <= 1e-12 for v in retention_change)}, 'agreement_vs_A': {'improved': sum(v > 1e-12 for v in agreement_change), 'worse': sum(v < -1e-12 for v in agreement_change), 'same': sum(abs(v) <= 1e-12 for v in agreement_change)}, 'full_sample_AUROC_mean': float(np.mean([entry['full_sample_AUROC'] for entry in entries])), 'full_sample_AUROC_min': min(entry['full_sample_AUROC'] for entry in entries), 'OOB_AUROC_equal_cell_mean': float(np.mean([entry['OOB_AUROC_mean'] for entry in entries])), 'OOB_valid_total': sum(entry['OOB_valid'] for entry in entries), 'OOB_worst_cell': {'color': worst['color'], 'seed': worst['seed'], 'mean': worst['methods'][method]['OOB_AUROC_mean']}}
    result = {'method_definitions': {'A': 'AUROC, active positive-token mean mu, lower ID', 'B': 'AUROC, mean code delta across all positive/negative objects including zero, lower ID', 'C': 'AUROC eligibility only, then delta, lower ID', 'D': 'AUROC eligibility only, then delta divided by pooled population SD, lower ID', 'E': 'Within 0.001 of highest eligible AUROC, then mu, lower ID'}, 'common_gate': 'Each resample: token frequency 1%-50% and AUROC >=0.80, all 4096 features before exact per-replicate nonnegative upper-bound pruning. No full-sample prefilter.', 'zero_denominator_policy': 'Standardized delta is +infinity/-infinity for positive/negative delta at zero SD, zero if delta is zero. No epsilon added. Zero active-token count gives mu zero.', 'baseline_original_verified': baseline_original, 'baseline_replay_verified': baseline_replay, 'self_tests': tests, 'summary': summaries, 'cells': cells, 'invalid_total': sum(cell['invalid'] for cell in cells), 'unmatched_total': sum(cell['unmatched'] for cell in cells), 'denominators': 'Retention uses all 1000 draws per cell relative to each method own full-sample winner. Agreement is sum p^2 conditional on matched draws. Aggregate means weight the 18 color/seed cells equally. OOB excludes groups with positive bootstrap multiplicity and uses remaining groups once, requires both object classes. It is internal validation, not independent testing.', 'bootstrap_seed': 2026121702, 'input_sha256': {name: sums[name] for name in inputs}, 'manifest_sha256': MANIFEST_SHA, 'matching_sha256': MATCH_SHA, 'script_sha256': sha(Path(__file__)), 'seconds': time.perf_counter() - start, 'limitations': 'Post-hoc validation-only exploration of five fixed ranking rules. No intervention effects or test data read. Stability is conditional on three frozen dictionaries and the empirical 40-group validation distribution. OOB selection and evaluation share the same original validation pool; no held-out causal or steering claim. No delete-one extension performed.'}
    text = json.dumps(result, indent=2, allow_nan=False, default=lambda value: value.item() if isinstance(value, np.generic) else str(value))
    json.loads(text)
    with output.open('x', encoding='utf-8') as stream:
        stream.write(text)
    print(json.dumps({'summary': summaries, 'baseline': [baseline_original, baseline_replay], 'seconds': result['seconds'], 'output': str(output), 'sha256': sha(output)}, indent=2), flush=True)


if __name__ == '__main__':
    main()