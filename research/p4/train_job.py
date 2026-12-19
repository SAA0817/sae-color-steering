"""Single bounded sequential training job. No submission at import."""
from pathlib import Path
import hashlib
import json
import time

SOURCE = Path('/source/qwen2vl7b_seed20261115_g200_L6')
HERE = Path('/opt/p4')
ROOT = Path('/output/training')


def require(ok, message):
    if not ok:
        raise ValueError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def atomic_json(path, value):
    data = json.dumps(value, indent=2, allow_nan=False).encode('utf-8')
    pending = path.with_suffix(path.suffix + '.pending')
    with pending.open('xb') as stream:
        stream.write(data)
    pending.replace(path)


def execute(output, expected_freeze):
    import numpy as np
    import torch
    from experiments.sae_analysis.activations import collect_tokens, load_manifest, check_collection_matches
    from experiments.sae_analysis.sae import TopKSAE, save_checkpoint
    from experiments.sae_analysis.train import train_sae, evaluate, _finite_or_none
    from fpsae.acceptance import verdict

    require(sha(HERE / 'FREEZE.json') == expected_freeze, 'Freeze SHA mismatch')
    freeze = json.loads((HERE / 'FREEZE.json').read_text(encoding='utf-8'))
    for name, digest in freeze['source_code_sha256'].items():
        name = name.replace(chr(92), '/')
        path = Path('/opt/shared') / name[7:] if name.startswith('shared/') else Path('/opt/src/fpsae') / name
        require(sha(path) == digest, 'Source code changed ' + name)
    require(not ROOT.exists(), 'Existing training marker/output. Never resubmit or restart.')
    ROOT.mkdir(parents=True)
    started = time.time()
    deadline = started + 9600
    binding = {'freeze_sha256': expected_freeze, 'runner_sha256': sha(HERE / 'train_job.py'),
               'started_unix': started, 'absolute_deadline_unix': deadline,
               'training_seeds': [4, 5, 6], 'no_retry': True}
    atomic_json(ROOT / 'first_start.json', binding)
    output.commit()

    manifest = load_manifest(SOURCE / 'data')
    dataset = check_collection_matches(SOURCE / 'collection', manifest)
    matching = json.loads((HERE / 'matching.json').read_text(encoding='utf-8'))
    require(dataset == manifest['dataset_id'] == matching['dataset_id'], 'Dataset binding')
    require(sha(SOURCE / 'saes/acceptance.json') == '82156e975a314c2f031bd7eb66550e6ac29e56f79e1d8f619bfc6fa91e394524', 'Old acceptance changed')
    old_acceptance = json.loads((SOURCE / 'saes/acceptance.json').read_text(encoding='utf-8'))
    old_rows = {}
    old_hashes = {}
    for seed in (1, 2, 3):
        name = f'sae_L6_w4096_k32_seed{seed}'
        checkpoint = SOURCE / 'saes' / name / 'sae.pt'
        digest = sha(checkpoint)
        require(digest == matching['sae_sha256'][str(seed)], 'Old checkpoint mismatch')
        old_hashes[str(seed)] = digest
        old_rows[name] = old_acceptance['saes'][name]
        require(old_rows[name]['sae_sha256'] == digest, 'Old acceptance checkpoint mismatch')
    train_h, train_provenance = collect_tokens(SOURCE / 'collection', manifest, 6, ['train'])
    val_h, val_provenance = collect_tokens(SOURCE / 'collection', manifest, 6, ['validation'])
    require(train_h.shape == (184320, 3584) and val_h.shape == (61440, 3584), 'Pool shapes')
    require(len(train_provenance['group_ids']) == 120 and len(val_provenance['group_ids']) == 40, 'Group counts')
    require(not train_provenance['missing_group_ids'] and not val_provenance['missing_group_ids'], 'Missing cache')
    require(set(train_provenance['group_ids']).isdisjoint(val_provenance['group_ids']), 'Split overlap')
    require(np.isfinite(train_h).all() and np.isfinite(val_h).all(), 'Nonfinite pool')
    pool = {'dataset_id': dataset, 'manifest_sha256': sha(SOURCE / 'data/manifest.json'),
            'collection_run_sha256': sha(SOURCE / 'collection/run.json'), 'old_checkpoint_sha256': old_hashes,
            'train': train_provenance, 'validation': val_provenance,
            'train_array_sha256': hashlib.sha256(memoryview(np.ascontiguousarray(train_h))).hexdigest(),
            'validation_array_sha256': hashlib.sha256(memoryview(np.ascontiguousarray(val_h))).hexdigest(),
            'seconds': time.time() - started}
    atomic_json(ROOT / 'pool_qa.json', pool)
    output.commit()
    print(json.dumps({'stage': 'pool_verified', 'train_tokens': len(train_h), 'val_tokens': len(val_h),
                      'seconds': pool['seconds'], 'gpu': torch.cuda.get_device_name()}), flush=True)
    rows = {}
    reports = []
    for seed in (4, 5, 6):
        remaining = deadline - time.time()
        require(remaining > 3000, 'Insufficient bounded time for next seed. Stop with saved outputs.')
        name = f'sae_L6_w4096_k32_seed{seed}'
        folder = ROOT / name
        require(not folder.exists(), 'Seed directory exists')
        folder.mkdir()
        seed_start = time.time()
        print(json.dumps({'stage': 'training_start', 'seed': seed, 'remaining_seconds': remaining}), flush=True)
        # All numerical training defaults match the original train.main invocation.
        model, metrics = train_sae(train_h, val_h, width=4096, k=32, steps=10000,
                                   batch_size=4096, lr=5e-4, seed=seed, device='cuda',
                                   state_path=folder / 'train_state.pt', checkpoint_every=1000,
                                   time_budget_s=min(2850, deadline - time.time() - 180),
                                   resample_every=0, data_on_device=True)
        atomic_json(folder / 'metrics.json', _finite_or_none(metrics))
        output.commit()
        if not metrics['completed']:
            result = {'status': 'bounded_early_stop', 'seed': seed, 'step': metrics['step'],
                      'seconds': time.time() - started, 'binding': binding, 'completed_seeds': reports}
            atomic_json(ROOT / 'completion.json', result)
            output.commit()
            print(json.dumps(result), flush=True)
            return result
        config = {'seed': seed, 'freeze_sha256': expected_freeze, 'pool_qa_sha256': sha(ROOT / 'pool_qa.json'),
                  'original_training_configuration': freeze['training'], 'model_source': 'Original TopKSAE train_sae unchanged',
                  'versions': {'torch': str(torch.__version__), 'numpy': np.__version__}}
        model.cpu()
        save_checkpoint(model, folder / 'sae.pt', config)
        del model
        torch.cuda.empty_cache()
        reloaded = TopKSAE.from_checkpoint(folder / 'sae.pt').eval()
        again = evaluate(reloaded, val_h, 'cpu')
        row = {'seed': seed, 'scale': float(reloaded.scale), 'k': reloaded.k,
               'sae_sha256': sha(folder / 'sae.pt'), 'val': again,
               'train_reported': metrics['train'], 'val_reported': metrics['val'],
               'params_finite': all(torch.isfinite(p).all().item() for p in reloaded.parameters())}
        require(metrics['history'][-1]['step'] == 10000, 'Final training step mismatch')
        rows[name] = row
        report = {'seed': seed, 'seconds': time.time() - seed_start,
                  'sae_sha256': row['sae_sha256'], 'val': again,
                  'step': metrics['history'][-1]['step'], 'peak_gib': torch.cuda.max_memory_allocated() / 2**30,
                  'provisional_all_completed_verdict': verdict({**old_rows, **rows})[name]}
        atomic_json(folder / 'reload_acceptance.json', row)
        atomic_json(folder / 'report.json', report)
        output.commit()
        reports.append(report)
        print(json.dumps({'stage': 'seed_complete', **report}), flush=True)
        del reloaded
        torch.cuda.empty_cache()
    acceptance = {'new_three': verdict(rows), 'all_six': verdict({**old_rows, **rows}), 'rows': rows}
    atomic_json(ROOT / 'acceptance.json', acceptance)
    result = {'status': 'complete', 'binding': binding, 'completed_seeds': reports,
              'seconds': time.time() - started, 'gpu': torch.cuda.get_device_name(),
              'acceptance_sha256': sha(ROOT / 'acceptance.json'),
              'pool_qa_sha256': sha(ROOT / 'pool_qa.json')}
    atomic_json(ROOT / 'completion.json', result)
    output.commit()
    print(json.dumps(result), flush=True)
    return result
