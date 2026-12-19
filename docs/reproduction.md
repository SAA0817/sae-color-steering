# Reproducing the published numbers

Run verification from the repository root using Python 3.10+ and NumPy (with Python assertions enabled, i.e., standard mode without `-O`). All checks execute locally on CPU against saved measurements and clean up their temporary directory on exit, printing `All requested checks passed.` when complete.

```sh
python -m pip install -r requirements.txt
python -B scripts/verify.py
```

## Running individual stages

Pass `--only <stage>` to `python -B scripts/verify.py` to check a single component:

| Option | Scope |
|---|---|
| `--only hashes` | Validates all 176 files listed in [SAE-Final/SHA256SUMS.txt](../SAE-Final/SHA256SUMS.txt). |
| `--only tests` | Runs 173 unit tests across the baseline and P1–P4 modules (tie handling, matching, synthetic edits, mask contrasts, controls, aggregation, and schema checks). |
| `--only e5` | Verifies the frozen matching digest and reconstructs [results.json](../research/baseline/reports/e5_results/results.json) from all [21 shards](../research/baseline/shards/), including scene bootstrapping and Holm corrections. |
| `--only early` | Recomputes P1/P2 contrasts and verifies P3 feature selection, recognition, and five-rule effect summaries. |
| `--only p4` | Checks P4 hashes, replays full-panel selection and score analysis, and verifies published tables, three-seed subsets, and post-hoc diagnostics. |

## Stage details

### P1 and P2

The [P1/P2 bundle](../replay/p1_p2/) holds measured effects, bootstrap selections, support sizes, and equal-count token draws. `recalculate.py` recomputes image-level contrasts before averaging across the six colors and checks both full-mask and equal-count estimates (with paired intervals) against the published report values.

### P3

The [P3 selection replay](../replay/p3_selection/replay.py) resolves AUROC ties from cached object codes, reproduces all 360 panel winners, checks 1,080 transfer AUROCs, and verifies 40 non-target controls. The root launcher stages the byte-identical S1–S3 validation caches from [SAE-Final/04_Replay/validation/](../SAE-Final/04_Replay/validation/) into a temporary directory before running the original hash-checked replay.

The [P3 effects replay](../replay/p3_effects/recalculate.py) reconstructs all five rules' summaries from 1,600 distinct edits across 240 evaluation scenes, using the saved selection trajectories for bootstrap and split summaries.

### P4

The [P4 audit](../SAE-Final/04_Replay/) covers 4 panels × 6 colors × 6 dictionaries × 5 rules (720 selections mapping to 86 unique color–dictionary–feature candidates, each measured on 20 scenes for 1,720 distinct edits and 14,400 role–scene entries). It reads 12,480 six-candidate score vectors, checks identity edits, post-hook baselines, and pixel recoloring, and matches 349 reference values.

[scripts/check_tables.py](../scripts/check_tables.py) reproduces per-seed intervals using the same 10,000 paired, color-stratified scene resamples and verifies the 20 descriptive three-seed subsets in [replay/p4_subsets/subsets.csv](../replay/p4_subsets/subsets.csv). [scripts/check_diagnostics.py](../scripts/check_diagnostics.py) checks all 2,880 panel-specific AUROCs, 90 held-out score summaries, 315 position-pair rows from [objects.json](../replay/p4_diagnostics/objects.json), and the 200 saved split trajectories.

## Verification scope

These scripts verify numerical integrity, selection logic, and statistical aggregation directly from the released evaluation records, conditional on the six trained dictionaries and four validation panels. Training and GPU forward-pass routines are archived in [research/](../research/) for reference (running them end-to-end requires external `Qwen2-VL` weights and the shared CV modules noted in [provenance.md](provenance.md)).
