# Reproducing the published numbers

Use the repository root as the working directory. The offline checks require Python 3.10+ and NumPy. Install the dependency once if needed. No Modal account, API key, GPU, model weights or network access is required by the verification script.

```sh
python -m pip install -r requirements.txt
python -B scripts/verify.py
```

Leave Python assertions enabled. The launcher rejects optimized mode. It exits with a nonzero status on failure. A complete run ends with `All requested checks passed.` Temporary output is removed on exit, so the same command can run repeatedly in one clone.

## Run one part at a time

Append one of these options to `python -B scripts/verify.py`.

| Option | Inputs and checks |
|---|---|
| `--only hashes` | Check the 176 files in the [release manifest](../SAE-Final/SHA256SUMS.txt) against their SHA-256 digests. |
| `--only tests` | Run 173 tests across the baseline and four study stages. They cover ties, matching, synthetic edits, mask contrasts, controls, aggregation and malformed records. |
| `--only e5` | Use the frozen matching digest and [21 shards](../research/baseline/shards/) to reconstruct the [initial evaluation](../research/baseline/reports/e5_results/results.json), including the original scene bootstrap and multiplicity corrections. |
| `--only early` | Recalculate P1 and P2, then verify P3 selection, recognition and intervention results. |
| `--only p4` | Verify the P4 package hashes, repeat full-panel selection and score analysis, then check the tables, overlapping three-seed subsets and post-hoc diagnostics. |

### P1 and P2

The [P1/P2 package](../replay/p1_p2/) stores measured effects, bootstrap choices, support sizes and equal-count draws. The analysis recomputes image-level contrasts before averaging over the six colors. It compares the full-mask and equal-count estimates and their paired intervals with the report data. Forced replacement, empirical reselection and training-seed differences answer distinct questions.

### P3

The [P3 selection script](../replay/p3_selection/replay.py) resolves AUROC ties from cached object codes, reproduces 360 complete-panel winners, checks 1,080 transfer AUROCs and matches 40 non-target controls. Its original manifest points to 12 validation files. The wrapper copies these byte-identical inputs from [the shared validation cache](../SAE-Final/04_Replay/validation/) into a temporary P3 directory and validates them against the P3 hashes. Use the wrapper instead of invoking the archived selection script in place.

The [P3 effects script](../replay/p3_effects/recalculate.py) reconstructs the five rules' statistics from 1,600 distinct edits on 240 evaluation scenes. The saved resampling trajectories supply the selected IDs for the bootstrap and split analyses. The script does not rerank all resamples.

### P4

The [P4 audit](../SAE-Final/04_Replay/) uses 4 panels × 6 colors × 6 dictionaries × 5 rules. All 720 selections are checked against the frozen map. Duplicate winners share an intervention. The 86 distinct color–dictionary–feature combinations, each tested on 20 scenes, yield 1,720 distinct edits. The 14,400 role–scene entries reuse those edits.

The audit reads 12,480 six-candidate score vectors, checks identity edits, post-hook baselines and actual recoloring, and compares 349 values against an independent reference. [Table checks](../scripts/check_tables.py) reconstruct per-seed intervals using the same 10,000 paired, color-stratified scene draws. The [20 overlapping subsets](../replay/p4_subsets/subsets.csv) are descriptive and share dictionaries.

[Diagnostic checks](../scripts/check_diagnostics.py) compare all 2,880 panel-specific AUROCs with direct positive/negative comparisons, check 90 summaries of saved held-out scores and reconstruct 315 position-pair summary rows from cached codes and [minimal scene metadata](../replay/p4_diagnostics/objects.json). The 200 split trajectories are summarized from saved arrays. This audit does not independently reselect each split.

## What the checks establish

These comparisons verify calculations from the released records. They cannot authenticate how the model produced the records, reproduce training or forward passes, or independently verify the rendered images, hook placement and edit dose. All intervals condition on the fitted dictionaries and validation panels. Generalization to future training seeds would require additional independent fits.

The archived guides refer to their original stand-alone packages. The root launcher handles the different layouts and supplements the original P4 replay with table and diagnostic checks. The [provenance record](provenance.md) identifies changes made for this repository.
