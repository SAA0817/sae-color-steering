# Reproducing the results

The [revised report](report/) uses the original experiment and additional summaries of the saved scores. Use Python 3.10+ without `-O` and run these commands from the repository root. Both checks run offline on a CPU once NumPy is installed.

```sh
python -m pip install -r requirements.txt
python -B scripts/check_report.py
python -B scripts/verify.py
```

Typical CPU runtimes: `scripts/check_report.py` takes ~1 s (pass `--quiet` for a one-line summary), the fast `verify.py` stages (`hashes`, `report`, `tests`, `early`, `p4`) take ~45 s combined, and a full `scripts/verify.py` run takes ~3.5 min (~2.8 min in `e5` for 10,000-replicate scene bootstrapping across 24 baseline cells). `scripts/verify.py` prints per-stage elapsed times and includes `check_report.py` in the default run.

## Checking the revised report

[The report checker](../scripts/check_report.py) uses Python and NumPy. It verifies the hashes of the 120 saved P4 scene records, reconstructs the color shares, answer counts and winning margins, and checks the distributions in Figure 2. The worked example below was chosen after testing. It is the closest any tested edit came to changing the answer.

### How to read the orange circle

1. **Keep the test picture fixed.** Open the [saved scores](../SAE-Final/04_Replay/formal/p4_formal_yellow_009.json) for the right-hand circle. Read the first question under each condition. Use the unedited baseline, then `main_s5_f1613` and `main_s5_f752`. The rows in Figure 1 are separate predictions.
2. **Calculate one row at a time.** Exponentiate each of the six log probabilities. Divide the result for yellow by their sum. For feature 1613, yellow gets about 0.00431 out of 0.16620, or 2.59%. The same calculation gives 0.67% before editing and 1.40% with feature 752. The displayed shares are rounded only after division.
3. **Trace each choice.** The [selection records](../SAE-Final/04_Replay/roles.json) identify the winners for yellow in SAE 5. Rule A chose feature 1613 with V1 and feature 752 with V2. Rule C chose 1613 on both. When two choices refer to the same feature, they use the same stored test outcome. They do not count as independent observations.
4. **Count the pairs.** The checker reads the saved responses for [V1](../SAE-Final/04_Replay/validation/V1/seed5.npz) and [V2](../SAE-Final/04_Replay/validation/V2/seed5.npz). V2 has 72 yellow and 408 other objects. Among their 29,376 pairs, feature 1613 reversed one pair and feature 752 reversed none. Neither tied on a pair. Both passed the original eligibility checks.
5. **Compare the edits.** In every one of the [20 scenes with yellow as the target](../SAE-Final/04_Replay/formal/), feature 1613 raised the yellow score more than 752. On the orange circle, subtracting the original log odds from each edited value gives gains of 1.38 and 0.75. The absolute gap is 0.63 log-odds points. Under Rule C both sets selected the same feature, giving a gap of zero. These are descriptive checks within one SAE. The full study compares all six colors and all six SAEs.

### Other tables and figures

For Tables 2 and 3, the script reads the [original feature ranking](../research/baseline/frozen/matching.json) and [saved effects and selections](../replay/p1_p2/data.json). It checks the two red features, counts how often resampling changed the winner, and compares forced replacement with the differences across runs.

[Four aggregate rows](report/red_responses.csv) give the counts, sums, minima and maxima of object responses for red and other colors in run 2. They were calculated for this revision from the original P1 selection cache. They let readers check the mean differences and the separation of the two groups. The per-object cache for that calculation is outside this release, so these four aggregates cannot be regenerated from this checkout. The intervention effects come from the separate, public test records.

The full replay below checks the archived tables, including the data behind Figure 3 and the five-rule comparison. Its final message is `All requested checks passed.`

## Running individual stages

Pass `--only <stage>` to `python -B scripts/verify.py` to check a single component:

| Option | Typical CPU time | Scope |
|---|---|---|
| `--only hashes` | <1 s | Validates all 176 files listed in [SAE-Final/SHA256SUMS.txt](../SAE-Final/SHA256SUMS.txt). |
| `--only report` | ~1 s | Runs [scripts/check_report.py](../scripts/check_report.py) to reconstruct the revised report's worked example, distributions, and P1/P4 comparison checks. |
| `--only tests` | ~4 s | Runs 173 unit tests across the baseline and P1–P4 modules (tie handling, matching, synthetic edits, mask contrasts, controls, aggregation, and schema checks). |
| `--only e5` | ~2.8 min | Verifies the frozen matching digest and reconstructs [results.json](../research/baseline/reports/e5_results/results.json) from all [21 shards](../research/baseline/shards/), including 10,000-replicate scene bootstrapping and Holm corrections. |
| `--only early` | ~15 s | Recomputes P1/P2 contrasts and verifies P3 feature selection, recognition, and five-rule effect summaries. |
| `--only p4` | ~30 s | Checks P4 hashes, replays full-panel selection and score analysis, and verifies published tables, three-seed subsets, and post-hoc diagnostics. |

## Stage details

### P1 and P2

The [P1/P2 bundle](../replay/p1_p2/) holds measured effects, bootstrap selections, support sizes, and equal-count token draws. `recalculate.py` recomputes image-level contrasts before averaging across the six colors and checks both full-mask and equal-count estimates (with paired intervals) against the published report values.

### P3

The [P3 selection replay](../replay/p3_selection/replay.py) resolves AUROC ties from cached object codes, reproduces all 360 panel winners, checks 1,080 transfer AUROCs, and verifies 40 non-target controls. The root launcher stages the byte-identical S1–S3 validation caches from [SAE-Final/04_Replay/validation/](../SAE-Final/04_Replay/validation/) into a temporary directory before running the original hash-checked replay.

The [P3 effects replay](../replay/p3_effects/recalculate.py) reconstructs all five rules' summaries from 1,600 distinct edits across 240 evaluation scenes, using the saved selection trajectories for bootstrap and split summaries.

### P4

The [P4 audit](../SAE-Final/04_Replay/) covers 4 panels × 6 colors × 6 dictionaries × 5 rules (720 selections mapping to 86 unique color–dictionary–feature candidates, each measured on 20 scenes for 1,720 distinct edits and 14,400 role–scene entries). It reads 12,480 six-candidate score vectors, checks identity edits, post-hook baselines, and pixel recoloring, and matches 349 reference values.

[scripts/check_tables.py](../scripts/check_tables.py) reproduces per-seed intervals using the same 10,000 paired, color-stratified scene resamples and verifies the 20 descriptive three-seed subsets in [replay/p4_subsets/subsets.csv](../replay/p4_subsets/subsets.csv). [scripts/check_diagnostics.py](../scripts/check_diagnostics.py) (also runnable via `python -B -m scripts.check_diagnostics`) checks all 2,880 panel-specific AUROCs, 90 held-out score summaries, 315 position-pair rows from [objects.json](../replay/p4_diagnostics/objects.json), and the 200 saved split trajectories.

## Verification scope

These scripts verify numerical integrity, selection logic, and statistical aggregation directly from the released evaluation records, conditional on the six trained dictionaries and four validation panels. Training and GPU forward-pass routines are archived in [research/](../research/) for reference (running them end-to-end requires external `Qwen2-VL` weights and the shared CV modules noted in [provenance.md](provenance.md)).
