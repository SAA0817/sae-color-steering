# Research modules

This directory retains the CPU-tested study code and unit tests across the initial evaluation (`baseline`) and stages P1–P4. Heavy evaluation caches and 14 non-active historical GPU/reference scripts are preserved byte-for-byte in the [`v1.0-archive`](https://github.com/SAA0817/sae-color-steering/tree/8047329751785c05fe4d1e475d22128cb58266db) snapshot.

## Directory map

| Directory | Contents | Verification |
|---|---|---|
| `baseline/` | Core E4–E6 package (`src/fpsae/`), frozen validation matching (`frozen/matching.json`), E5 summary/results (`reports/e5_results/`), `scripts/analyze_e5.py`, and 6 unit-test modules (`tests/`). | 36+ CPU tests (`test_intervene.py` runs 2 pure-NumPy tests on CPU and 13 additional edit/hook tests when `torch` is installed); E5 full 21-shard replay runs via `scripts/verify.py --archive`. |
| `p1_p2/` | Reselection, equal-count mask/direction analysis, controls, synthetic fixture `p2formal_first/formal_red_000.json`, and 13 unit-test modules (`test_*.py`, `analysis_tests/`). | 95 CPU unit tests (67 + 28 across 2 isolated suites). |
| `p3/` | Five-rule selection adapter (`selection.py`), panel selection/summarization, insertion record checker, analysis module, and 5 test modules. | 38 CPU unit tests. |
| `p4/` | P4 effect metrics, record checker, insertion analysis, and synthetic analysis tests. | 6 CPU unit tests. |
| `rank_rules/` | Hash-locked five-rule ranking implementation (`probe.py`, SHA-256 `b5ed4d7b...`) loaded dynamically by `p3/selection.py`. | Verified on every `scripts/verify.py` run via `archive_manifest.json` and `p3/test_selection.py`. |

> **Test isolation note**: `p3/test_analyze_insert.py` and `p4/test_analyze_insert.py` both import a top-level `analyze_insert` module from their own directory. Run tests via `python -B scripts/verify.py --only tests`, which executes each research directory in an isolated subprocess.

## Digest-locked files (do not edit or auto-format)

The following retained files are verified by SHA-256 in `archive_manifest.json` or by sibling research scripts and are excluded from `ruff` in `pyproject.toml`:

- `research/rank_rules/probe.py` (locked by `p3/selection.py:7` and `archive_manifest.json`)
- `research/baseline/frozen/matching.json` (locked by `archive_manifest.json`, `verify.py`, and P1–P4 scripts)
- `research/baseline/reports/e5_results/results.json` (locked by `archive_manifest.json` and checked by `verify.py --archive`)
- `research/p1_p2/analyze_p2.py` (locked by `p1_p2/p2_equal_plan.py:52`)
- `research/p1_p2/p2_runner.py` (locked by `p1_p2/analyze_p2.py:8` and `p1_p2/p2_equal_plan.py:52`)
- `research/p1_p2/replay_selection.py` (locked by `p1_p2/p1_delete_one.py:14`)
- `research/p3/check_insert_record.py` and `research/p3/insert_runner.py` (locked by `p3/analyze_insert.py:105-106,318`)
- `research/p4/effect_metrics.py` (locked by `p4/analyze_insert.py:28`)

## GPU reference scripts and historical provenance notes

- **Archived GPU/Modal & unreferenced scripts**: 14 non-active historical scripts (`p1_p2/{runner,p1_extra_runner,p2_equal_runner,p1_diagnostics,verify_p1_variance}.py`, `p3/{extract_validation,check_insert_panel,tie_diagnostic}.py`, `p4/{extract_validation,train_job,selection,select_candidates,selection_tools,check_insert_panel}.py`) depended on Modal container mounts (`/source`, `/models`, `/output`, `/opt`) and external shared CV modules (`experiments.{sae_analysis,visual_binding}`) outside this repository. Their exact original bytes are preserved in `v1.0-archive`.
- **Mixed CPU/GPU modules**: `p1_p2/p2_runner.py`, `p3/insert_runner.py`, and `p4/insert_runner.py` remain in Git because their pure-Python helpers and constants are exercised by the CPU unit tests; their GPU forward-pass functions lazily import PyTorch and the external CV modules (see `requirements-gpu.txt` and `docs/provenance.md`).
- **Pre-existing historical runner SHA discrepancy**: In the original `v1.0-archive` snapshot (`8047329`), the archived copies of `research/p1_p2/runner.py` (`31909af1e040...`) and `research/p1_p2/p1_extra_runner.py` (`260bb308c288...`) already differed from the pre-packaging hashes recorded in `research/p1_p2/analyze_p1.py:8` (`c32522d27247...`) and `research/p1_p2/analyze_extra.py:7` (`035d55a18a9e...`) because those runners were adapted to accept an explicit output volume parameter when packaged for public inspection. Those historical hash constants are preserved honestly rather than rewritten.
