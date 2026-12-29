# Can a color feature change a model’s answer?

Junqi Mao · NYU Honors Machine Learning · Fall 2026

**[Read the revised report](docs/report/)** · [PDF](docs/report/Junqi_Mao_Color_Features_Revised.pdf) · [Word](docs/report/Junqi_Mao_Color_Features_Revised.docx) · [Related papers](docs/related-work.md) · [Reproduce the results](docs/reproduction.md)

Qwen2-VL called the circle on the right **orange**. I kept the picture fixed and strengthened a pattern inside the model that responded to yellow objects. Yellow’s share of the probability assigned to the six color choices nearly quadrupled. Orange still led by 38 to 1.

| Original picture | Stronger yellow feature | Circle recolored |
| :---: | :---: | :---: |
| <img src="docs/report/orange.png" alt="Red square and orange circle" width="150"> | <img src="docs/report/orange.png" alt="The same red square and orange circle" width="150"> | <img src="docs/report/yellow.png" alt="Red square and yellow circle" width="150"> |
| Orange · 0.67% for yellow | Orange · 2.59% for yellow | Yellow · 99.91% for yellow |

I picked [this example](SAE-Final/04_Replay/formal/p4_formal_yellow_009.json) because it came closest to changing the answer. In **1,703 of 1,720** internal edits, the intended color gained ground. It won **zero** times at the strengths tested. Recoloring the object changed the answer in **120 of 120** scenes. Several edits used the same picture.

## Would the same feature win next time?

A sparse autoencoder (SAE) learns features from the model’s internal representations. I trained six SAEs on the same data and used separate pictures to choose a feature for each color. Two rules ask slightly different questions.

- **Recognition first (A).** How often does a yellow object elicit a stronger response than another color?
- **Contrast first (C).** How much stronger is the response to yellow, on average?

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

The first check reproduces the opening example, the counts above and the red-feature comparison. The full replay checks 176 archived files, runs 173 tests and recomputes the original experiment summaries. The [reproduction guide](docs/reproduction.md) explains which measurements are available. No GPU is needed for these checks.

## Earlier version and credits

[Original course PDF](SAE-Final/01_Submission/Junqi_Mao_SAE_Seed_Consistency_P4.pdf) · [Original Word file](SAE-Final/02_Reading/Junqi_Mao_SAE_Seed_Consistency_P4.docx) · [原版中文解读](SAE-Final/README.md) · [Code origins and AI assistance](docs/provenance.md)

I chose the questions and made the final experimental decisions. AI tools assisted with the research, code, analysis, figures and writing, including this revision. The original course archive is unchanged.
