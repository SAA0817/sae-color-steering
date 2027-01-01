# Published results and archive index

This directory holds lightweight, byte-exact summaries copied from the immutable [`v1.0-archive`](https://github.com/SAA0817/sae-color-steering/releases/tag/v1.0-archive) snapshot so readers can inspect tables, charts, and the worked orange-circle example directly in Git, while heavy validation caches (`.npz`), raw E5 shards, and full replay bundles live in the Release archive.

Every summary file below is SHA-256 verified against [`archive_member_manifest.json`](archive_member_manifest.json) during `python -B scripts/verify.py`.

## Retained lightweight summaries (in Git)

| Stage | Local file | Archived source path (`v1.0-archive`) | Contents |
|---|---|---|---|
| E5 | [`../research/baseline/reports/e5_results/summary.md`](../research/baseline/reports/e5_results/summary.md) | `research/baseline/reports/e5_results/summary.md` | Initial 3-seed baseline evaluation summary (21 shards) |
| E5 | [`../research/baseline/frozen/matching.json`](../research/baseline/frozen/matching.json) | `research/baseline/frozen/matching.json` | Frozen E4 validation feature matching (`S1`–`S3`) |
| P1 | [`p1_reselection_verified.json`](p1_reselection_verified.json) | `SAE-Final/03_Results/P1/p1_reselection_verified.json` | Empirical reselection gap estimates (`A = 0.1014`, `D = 0.4845`) |
| P2 | [`p2_equal_results.json`](p2_equal_results.json) | `SAE-Final/03_Results/P2/p2_equal_results.json` | Full-mask vs equal-count mask/direction contrasts |
| P3 | [`p3_summary_en.md`](p3_summary_en.md) · [`p3_overview.svg`](p3_overview.svg) | `replay/p3_effects/summary_en.md` · `overview.svg` | Five-rule comparison across 4 panels and 240 scenes (`S1`–`S3`) |
| P4 | [`p4_five_rules.csv`](p4_five_rules.csv) | `SAE-Final/03_Results/P4/five_rules.csv` | Five selection rules on new seeds `S4`–`S6` (`W`, `B`, gain, cross-panel AUROC) |
| P4 | [`p4_six_seeds.csv`](p4_six_seeds.csv) | `SAE-Final/03_Results/P4/six_seeds.csv` | Per-seed `W_C − W_A` paired 97.5% scene intervals (`S1`–`S6`) |
| P4 | [`p4_subsets.csv`](p4_subsets.csv) | `replay/p4_subsets/subsets.csv` | All 20 descriptive three-dictionary subsets |
| P4 | [`p4_formal_yellow_009.json`](p4_formal_yellow_009.json) | `SAE-Final/04_Replay/formal/p4_formal_yellow_009.json` | Saved scores for the README / Figure 1 orange-circle worked example |

## Full heavy outputs (`v1.0-archive`)

All full-resolution JSON results, 120 formal P4 scene records, 24 `.npz` validation caches (29.5 MB), 21 E5 shards (13.3 MB), and P1–P4 replay bundles are archived byte-for-byte in the [`v1.0-archive`](https://github.com/SAA0817/sae-color-steering/releases/tag/v1.0-archive) Release (`sae-color-steering-snapshot-v1.0.zip`, 31.9 MB) and browsable at the immutable `v1.0-archive` Git tag:

- **Full P4 results (`results.json`, 799 KB)**: [`SAE-Final/03_Results/P4/results.json`](https://github.com/SAA0817/sae-color-steering/blob/v1.0-archive/SAE-Final/03_Results/P4/results.json)
- **Full P1–P3 results**: [`SAE-Final/03_Results/P1/`](https://github.com/SAA0817/sae-color-steering/tree/v1.0-archive/SAE-Final/03_Results/P1) · [`P2/`](https://github.com/SAA0817/sae-color-steering/tree/v1.0-archive/SAE-Final/03_Results/P2) · [`P3/`](https://github.com/SAA0817/sae-color-steering/tree/v1.0-archive/SAE-Final/03_Results/P3)
- **Full P4 formal records & `.npz` caches**: [`SAE-Final/04_Replay/`](https://github.com/SAA0817/sae-color-steering/tree/v1.0-archive/SAE-Final/04_Replay)
- **Full P1–P3 & P4 diagnostic replay bundles**: [`replay/`](https://github.com/SAA0817/sae-color-steering/tree/v1.0-archive/replay)
- **Original E5 shards**: [`research/baseline/shards/`](https://github.com/SAA0817/sae-color-steering/tree/v1.0-archive/research/baseline/shards)

To download, SHA-256 verify, and run the complete original replay offline on CPU:

```sh
python -B scripts/verify.py --fetch-archive
```
