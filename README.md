# Do color features steer consistently across SAE training seeds?

**Junqi Mao · NYU Honors Machine Learning · Fall 2026**

[Read the report](SAE-Final/01_Submission/Junqi_Mao_SAE_Seed_Consistency_P4.pdf) · [Editable Word copy](SAE-Final/02_Reading/Junqi_Mao_SAE_Seed_Consistency_P4.docx) · [中文解读](SAE-Final/README.md) · [Reproduction guide](docs/reproduction.md) · [Code provenance](docs/provenance.md)

Sparse autoencoder (SAE) features that recognize a visual concept almost perfectly on input activations can still differ substantially in causal effect when used to steer a model. This project examines how feature-selection rules, validation sampling, and SAE training seeds affect localized color steering across six TopK SAEs trained on layer 6 of `Qwen2-VL-7B-Instruct`, holding each evaluation image and per-token intervention dose fixed.

## Main findings

**Ranking eligible features by activation contrast sharply reduced within-SAE sensitivity to validation resampling, while its impact on cross-seed dispersion depended on which dictionary cohort was compared.**

Rule A ranks eligible features by color-recognition AUROC (breaking ties by active-token mean), whereas Rule C ranks them directly by target-minus-other mean object activation. Evaluated on the same 120 held-out scenes in P4, each value below reports the change in mean absolute effect difference on identical images (negative values favor Rule C):

| Trained dictionaries | Across panels within an SAE (ΔW_panel) | Across SAEs on a fixed panel (ΔB_seed) |
|---|---:|---:|
| Original S1–S3 | −0.0467 | +0.0473 |
| New S4–S6 | −0.1521 | −0.1693 |

![Per-seed panel gaps and cohort comparisons for Rules C and A on 120 new scenes](docs/figures/p4_seed.png)

On the newly trained cohort (S4–S6), Rule C cut the within-SAE panel gap from **0.1693 to 0.0173** (−89.8%; 97.5% paired scene interval `[−0.1763, −0.1309]`, conditional on the fixed dictionaries and validation panels). Two practical trade-offs accompany this gain:

- **Recognition trade-off.** In a post-hoc check across the other three validation panels on S4–S6, mean recognition AUROC slipped from `0.9986` (Rule A) to `0.9849` (Rule C).
- **Behavioral scale boundary.** Matched-norm edits shifted six-choice target margins reliably in the expected direction, yet none of the **1,720** P4 insertions changed any of the three answers—compared with **120/120** target flips for true pixel recoloring.

[Five-rule comparison](SAE-Final/03_Results/P4/five_rules.csv) · [Six individual seeds](SAE-Final/03_Results/P4/six_seeds.csv) · [Full P4 results](SAE-Final/03_Results/P4/results.json) · [Exploratory three-seed subsets](replay/p4_subsets/subsets.csv)

## Study progression

| Stage | Research question | Evidence |
|---|---|---|
| E5 | Do matched color features produce expected directional shifts on held-out scenes? | [Baseline results](research/baseline/reports/e5_results/summary.md) |
| P1 | How does forced runner-up replacement compare against empirical validation reselection? | [Replacement & reselection](SAE-Final/03_Results/P1/) |
| P2 | How much cross-seed dispersion comes from active-token support versus decoder direction? | [Full & equal-count masks](SAE-Final/03_Results/P2/) |
| P3 | How do five explicit ranking rules perform across four fresh panels and 240 new scenes? | [Five-rule results](replay/p3_effects/summary_en.md) |
| P4 | Do selection gains replicate across three fresh training seeds (S4–S6) on 120 new scenes? | [Six-seed replication](SAE-Final/03_Results/P4/) |

## Offline verification

Verification from the repository root runs entirely offline on CPU with Python 3.10+ and NumPy:

```sh
python -m pip install -r requirements.txt
python -B scripts/verify.py
```

The script checks all 176 release hashes, runs 173 unit tests, reconstructs E5 and P1–P4 statistics from saved measurements in a temporary directory, and verifies every published table. See [docs/reproduction.md](docs/reproduction.md) for individual verification stages, [research/](research/) for ranking and analysis code, and [docs/provenance.md](docs/provenance.md) for code provenance and disclosure.

---

I established the overall project framework, led the iterative experimental design, and made all final scientific decisions; AI tools assisted within that loop with drafting candidate plans, implementing and running code, analyzing results, generating figures, and editing prose (see Section 8.1 of the report).
