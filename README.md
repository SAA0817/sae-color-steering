# Can we reproduce the effect of a color feature?

Junqi Mao · NYU Honors Machine Learning · Fall 2026

**[Read the revised report](docs/report/)** · [PDF](docs/report/Junqi_Mao_Color_Features_Revised.pdf) · [Word](docs/report/Junqi_Mao_Color_Features_Revised.docx) · [Related papers](docs/related-work.md) · [Reproduce the results](docs/reproduction.md)

Two researchers use different pictures to find a signal for yellow inside the same model. They strengthen the signals they find by the same amount. **Will the two edits have the same effect on a picture neither researcher used to choose a signal?**

## One test picture, two searches

<img src="docs/report/orange.png" width="154" alt="The test picture for every row. A red square on the left and an orange circle on the right.">

I asked Qwen2-VL, “What color is the object on the right?” For each prediction I added up the probabilities of six possible answers and called their sum **100%**. The percentage for yellow is its share of that total. The answer is the word with the largest share.

I kept this picture fixed. I used two separate sets of other pictures to look for an internal pattern, or **feature**, that responds to yellow. The same rule picked different features. I strengthened each in a separate test.

| Feature used | Yellow | Orange | Other four | Answer |
|---|---:|---:|---:|---|
| None | **0.67%** | 99.23% | 0.10% | Orange |
| From set 1 | **2.59%** | 97.33% | 0.08% | Orange |
| From set 2 | **1.40%** | 98.49% | 0.10% | Orange |

“Other four” includes red, blue, green and purple. Values are rounded. I picked [this example](SAE-Final/04_Replay/formal/p4_formal_yellow_009.json) after testing because the first edit came closest to changing the answer.

Orange won every time, yet the increase for yellow depended on which pictures I used to find a feature. Across 120 test scenes, **1,703 of 1,720** edits increased the intended color’s share. None changed the winning answer at the strengths tested. [Recoloring the object](docs/report/yellow.png) changed the answer in all 120 scenes.

## Why did the choice change?

A sparse autoencoder (SAE) learns patterns in the numbers the model computes for a picture. I compared five ways to choose a feature from those patterns. Two of the rules explain the result above.

- **Recognition first (A)** asks how often a yellow object gets a stronger response than an object of another color. On the second set, the first feature got one of 29,376 pairs wrong. The other got them all right and won. Yet it raised yellow’s share less on all 20 test pictures for yellow.
- **Contrast first (C)** asks how much higher the average response is to yellow objects. This rule picked the first feature on both sets. Both choices therefore give the same result on the orange circle, **2.59%** for yellow.

These comparisons describe two features in one trained SAE. I used all six colors and six training runs to check how far the result extended.

## Did the effect repeat across pictures and training runs?

I measured how far apart two edits moved the target score on the same picture. A smaller gap means more similar effects. The unit is a change in log odds, explained in Section 3 of the [report](docs/report/).

| What changed? | Training runs | Recognition first | Contrast first |
|---|---|---:|---:|
| Pictures used to choose the feature | Original three | 0.071 | 0.024 |
| Pictures used to choose the feature | New three | 0.169 | 0.017 |
| Which SAE I used | Original three | 0.377 | 0.424 |
| Which SAE I used | New three | 0.433 | 0.263 |

When I changed the selection pictures, contrast gave more consistent effects on average in both groups. **After retraining, the groups disagreed.** The gap grew in the original three runs and shrank in the new three. All six runs used the same 120 test scenes.

![Effect gaps for the two selection rules by training group and source of variation](docs/report/agreement.png)

[Five rules on the new runs](SAE-Final/03_Results/P4/five_rules.csv) · [Each training run](SAE-Final/03_Results/P4/six_seeds.csv) · [Full results](SAE-Final/03_Results/P4/results.json) · [Exploratory groups of three](replay/p4_subsets/subsets.csv)

## Follow the experiments

| Stage | Question | Evidence |
|---|---|---|
| E5 | Does strengthening a feature raise its color’s score? | [Baseline](research/baseline/reports/e5_results/summary.md) |
| P1 | How often does a different feature win when I resample the pictures? | [Top two features and repeated selection](SAE-Final/03_Results/P1/) |
| P2 | How much does it matter where I apply an edit? | [Changing locations and directions](SAE-Final/03_Results/P2/) |
| P3 | How do five selection rules compare on new pictures? | [240 scenes](replay/p3_effects/summary_en.md) |
| P4 | Do the results hold with three additional SAEs? | [All six runs on 120 fresh scenes](SAE-Final/03_Results/P4/) |

## Check the numbers on a CPU

From the repository root, use Python 3.10+ and the pinned dependencies.

```sh
python -m pip install -r requirements.txt
python -B scripts/check_report.py
python -B scripts/verify.py
```

The first check reconstructs this example, the yellow ranking on the two sets of pictures, the 20 paired edits and the red-feature comparison. The full replay checks 176 archived files, runs 173 tests and recomputes the original experiment summaries. The [reproduction guide](docs/reproduction.md) explains which measurements are available. No GPU is needed for these checks.

## Earlier version and credits

[Original course PDF](SAE-Final/01_Submission/Junqi_Mao_SAE_Seed_Consistency_P4.pdf) · [Original Word file](SAE-Final/02_Reading/Junqi_Mao_SAE_Seed_Consistency_P4.docx) · [原版中文解读](SAE-Final/README.md) · [Code origins and AI assistance](docs/provenance.md)

I chose the questions and made the final experimental decisions. AI tools assisted with the research, code, analysis, figures and writing, including this revision. The original course archive is unchanged.
