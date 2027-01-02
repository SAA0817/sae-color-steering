# Published results and archive index

This directory contains eight P1–P4 files copied directly from the [`v1.0-archive` snapshot](https://github.com/SAA0817/sae-color-steering/tree/8047329751785c05fe4d1e475d22128cb58266db). You can inspect the tables, chart and worked example without downloading the archive.

`python -B scripts/verify.py` checks the SHA-256 digests of these eight files against the [archive index](archive_member_manifest.json). It also checks three frozen files, including the E5 [numerical results](../research/baseline/reports/e5_results/results.json) and `matching.json`. The E5 `summary.md` listed below is a reading aid and is excluded from this check.

## Retained lightweight summaries (in Git)

| Stage | Local file | Archived source path (`v1.0-archive`) | Contents |
|---|---|---|---|
| E5 | [`../research/baseline/reports/e5_results/summary.md`](../research/baseline/reports/e5_results/summary.md) | `research/baseline/reports/e5_results/summary.md` | Initial 3-seed baseline evaluation summary (21 shards) |
| E5 | [`../research/baseline/frozen/matching.json`](../research/baseline/frozen/matching.json) | `research/baseline/frozen/matching.json` | Frozen E4 validation feature matching (`S1`–`S3`) |
| P1 | [`p1_reselection_verified.json`](p1_reselection_verified.json) | `SAE-Final/03_Results/P1/p1_reselection_verified.json` | Empirical reselection gap estimates (`A = 0.1014`, `D = 0.4845`) |
| P2 | [`p2_equal_results.json`](p2_equal_results.json) | `SAE-Final/03_Results/P2/p2_equal_results.json` | Full-mask vs equal-count mask/direction contrasts |
| P3 | [`p3_summary_en.md`](p3_summary_en.md) · [`p3_overview.svg`](p3_overview.svg) | `replay/p3_effects/summary_en.md` · `replay/p3_effects/overview.svg` | Five-rule comparison across 4 panels and 240 scenes (`S1`–`S3`) |
| P4 | [`p4_five_rules.csv`](p4_five_rules.csv) | `SAE-Final/03_Results/P4/five_rules.csv` | Five selection rules on new seeds `S4`–`S6` (`W`, `B`, gain, cross-panel AUROC) |
| P4 | [`p4_six_seeds.csv`](p4_six_seeds.csv) | `SAE-Final/03_Results/P4/six_seeds.csv` | Per-seed `W_C − W_A` paired 97.5% scene intervals (`S1`–`S6`) |
| P4 | [`p4_subsets.csv`](p4_subsets.csv) | `replay/p4_subsets/subsets.csv` | All 20 descriptive three-dictionary subsets |
| P4 | [`p4_formal_yellow_009.json`](p4_formal_yellow_009.json) | `SAE-Final/04_Replay/formal/p4_formal_yellow_009.json` | Saved scores for the README / Figure 1 orange-circle worked example |

## Full results and replay files (`v1.0-archive`)

GitHub generates the [source ZIP](https://github.com/SAA0817/sae-color-steering/archive/8047329751785c05fe4d1e475d22128cb58266db.zip) from the commit marked by `v1.0-archive`. It contains the full JSON results, 120 P4 records, 24 validation caches (29.5 MiB uncompressed), 21 E5 shards (13.3 MiB uncompressed) and the P1–P4 replay files. The links below use that same commit.

- **Full P4 results (`results.json`, 799 KiB)**: [`SAE-Final/03_Results/P4/results.json`](https://github.com/SAA0817/sae-color-steering/blob/8047329751785c05fe4d1e475d22128cb58266db/SAE-Final/03_Results/P4/results.json)
- **Full P1–P3 results**: [`SAE-Final/03_Results/P1/`](https://github.com/SAA0817/sae-color-steering/tree/8047329751785c05fe4d1e475d22128cb58266db/SAE-Final/03_Results/P1) · [`P2/`](https://github.com/SAA0817/sae-color-steering/tree/8047329751785c05fe4d1e475d22128cb58266db/SAE-Final/03_Results/P2) · [`P3/`](https://github.com/SAA0817/sae-color-steering/tree/8047329751785c05fe4d1e475d22128cb58266db/SAE-Final/03_Results/P3)
- **Full P4 formal records & `.npz` caches**: [`SAE-Final/04_Replay/`](https://github.com/SAA0817/sae-color-steering/tree/8047329751785c05fe4d1e475d22128cb58266db/SAE-Final/04_Replay)
- **Full P1–P3 & P4 diagnostic replay bundles**: [`replay/`](https://github.com/SAA0817/sae-color-steering/tree/8047329751785c05fe4d1e475d22128cb58266db/replay)
- **Original E5 shards**: [`research/baseline/shards/`](https://github.com/SAA0817/sae-color-steering/tree/8047329751785c05fe4d1e475d22128cb58266db/research/baseline/shards)

Run the complete CPU replay with a verified cache or download the ZIP on first use.

```sh
python -B scripts/verify.py --fetch-archive
```
