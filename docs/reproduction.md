# Reproducing the results

The [revised report](report/) uses the original experiment and additional summaries of the saved scores. Use Python 3.10+ without `-O` and run these commands from the repository root. Both checks run offline on a CPU once NumPy is installed.

```sh
python -m pip install -r requirements.txt
python -B scripts/check_report.py
python -B scripts/verify.py
```

## Checking the revised report

[The report checker](../scripts/check_report.py) needs only the Python standard library. It checks the 120 saved scene records against the original P4 hashes, reads all six color scores and recomputes the shares, answer counts, winning margins and ranges in Figures 1 and 2. For the [orange circle](../SAE-Final/04_Replay/formal/p4_formal_yellow_009.json), use training run 5 and feature 1613. The example was selected after testing as the closest any edit came to changing the answer.

For Tables 2 and 3, the script reads the [original feature ranking](../research/baseline/frozen/matching.json) and [saved effects and selections](../replay/p1_p2/data.json). It checks the two red features, counts how often resampling changed the winner, and compares forced replacement with the differences across runs.

[Four aggregate rows](report/red_responses.csv) give the counts, sums, minima and maxima of object responses for red and other colors in run 2. They were calculated for this revision from the original P1 selection cache. They let readers check the mean differences and the separation of the two groups. The per-object cache for that calculation is outside this release, so these four aggregates cannot be regenerated from this checkout. The intervention effects come from the separate, public test records.

The full replay below checks the archived tables, including the data behind Figure 3 and the five-rule comparison. Its final message is `All requested checks passed.`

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
