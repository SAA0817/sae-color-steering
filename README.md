# Do color features steer consistently across SAE training seeds?

**Junqi Mao · NYU Honors Machine Learning · Fall 2026**

[Read the report](SAE-Final/01_Submission/Junqi_Mao_SAE_Seed_Consistency_P4.pdf) · [Editable Word copy](SAE-Final/02_Reading/Junqi_Mao_SAE_Seed_Consistency_P4.docx) · [中文解读](SAE-Final/README.md) · [Reproduction guide](docs/reproduction.md) · [Code provenance](docs/provenance.md)

A feature can identify red objects almost perfectly. If we pick that feature on a different set of validation images, will editing it still move the model's answer scores by the same amount? What happens when we train the sparse autoencoder (SAE) again?

We studied six TopK SAEs trained on the same layer of Qwen2-VL-7B-Instruct. The experiment holds the image and intervention dose fixed while varying the feature selection rule, the validation panel and the SAE training seed.

## Main finding

**Ranking by activation contrast made the size of an edit more consistent across validation panels. Its effect on consistency across training seeds depended on which dictionaries we compared.**

Rule A ranks eligible features by color recognition AUROC. Rule C ranks them by the difference in mean activation between target-color and other-color objects. We compared both rules on the same 120 new scenes in P4. Each number below is a change in the mean absolute gap between two edits on the same image. Negative values favor Rule C.

| Trained dictionaries | Across panels within an SAE, ΔW | Across SAEs on a fixed panel, ΔB |
|---|---:|---:|
| Original S1–S3 | −0.0467 | +0.0473 |
| New S4–S6 | −0.1521 | −0.1693 |

![Per-seed panel gaps and cohort comparisons for Rules C and A on 120 new scenes](docs/figures/p4_seed.png)

On S4–S6, the within-SAE gap fell from **0.1693 to 0.0173**. The paired 97.5% scene interval for the difference was [−0.1763, −0.1309]. Resampling holds the six dictionaries and four panels fixed. The intervals do not measure uncertainty over future training seeds.

Two limits matter when interpreting this result.

- **Recognition.** The mean AUROC on the other three panels fell from 0.9986 to 0.9849 in a post-hoc check of S4–S6.
- **Behavior.** None of the 1,720 distinct main edits changed the top answer on any of the three questions. Changing the object's actual color changed the target answer on all 120 scenes. The evidence concerns shifts in relative answer scores at the tested dose.

[Five-rule comparison](SAE-Final/03_Results/P4/five_rules.csv) · [Six individual seeds](SAE-Final/03_Results/P4/six_seeds.csv) · [Full P4 results](SAE-Final/03_Results/P4/results.json) · [Exploratory three-seed subsets](replay/p4_subsets/subsets.csv)

## How the experiments fit together

| Study | Question | Evidence |
|---|---|---|
| E5 | Do matched features have the expected effect on the original held-out images? | [Baseline results](research/baseline/reports/e5_results/summary.md) |
| P1 | How does forcing a switch to the runner-up compare with selecting again on resampled validation data? | [Replacement and reselection](SAE-Final/03_Results/P1/) |
| P2 | How much does the effect change when we vary edited token positions or decoder direction? | [Full and equal-count masks](SAE-Final/03_Results/P2/) |
| P3 | How do five fixed ranking rules perform on four fresh panels and 240 independent evaluation scenes? | [Five-rule results](replay/p3_effects/summary_en.md) |
| P4 | Do the differences persist on three new training seeds, with all six dictionaries tested on the same new scenes? | [Replication](SAE-Final/03_Results/P4/) |

## Reproduce the checks

From the root of a clone, use Python 3.10 or later with NumPy installed.

```sh
python -m pip install -r requirements.txt
python -B scripts/verify.py
```

The second command runs entirely offline on CPU. It runs the included unit tests, reconstructs statistics from saved measurements, checks feature selection against the original references, and verifies the published tables. All generated outputs go to a temporary directory.

The [reproduction guide](docs/reproduction.md) explains what each check covers. The [research code](research/) includes the ranking, analysis and intervention logic. The original training infrastructure, shared CV code, checkpoints and cloud entry points are outside this release. See [provenance and disclosure](docs/provenance.md).
