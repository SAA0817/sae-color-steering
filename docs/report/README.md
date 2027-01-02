# Can we reproduce the effect of a color feature?

Junqi Mao, NYU, CSCI-GA 3033, Fall 2026

**Revised report** · [PDF](Junqi_Mao_Color_Features_Revised.pdf) · [Editable Word copy (`v1.0-archive`)](https://raw.githubusercontent.com/SAA0817/sae-color-steering/8047329751785c05fe4d1e475d22128cb58266db/docs/report/Junqi_Mao_Color_Features_Revised.docx) · [Related papers](../related-work.md) · [Original course report (`v1.0-archive`)](https://raw.githubusercontent.com/SAA0817/sae-color-steering/8047329751785c05fe4d1e475d22128cb58266db/SAE-Final/01_Submission/Junqi_Mao_SAE_Seed_Consistency_P4.pdf)

## Abstract

Two researchers use different pictures to find a signal for yellow inside the same model. If they strengthen the signals they find, will the model favor “yellow” by the same amount on the same test picture?

I compared five ways to find a signal in Qwen2-VL. One asks **how often** it responds more to yellow objects than to other colors. Another asks **how much more**. The second rule gave more consistent effects on average across sets of pictures. When I retrained the tool that finds these signals, the second rule improved agreement in one group of three runs and reduced it in the other.

## 1. Two searches for yellow, one orange circle

Why test a signal for yellow on an orange circle? If the signal influences the answer, strengthening it should make “yellow” more likely even when the picture stays the same.

I looked for patterns inside the model that responded to yellow objects. Using the same rule on two sets of example pictures, I found a different pattern, or **feature**, each time. On a separate test picture, I strengthened one feature at a time by the same amount.

### What do the percentages mean?

I asked, “What color is the object on the right?” I added the probabilities the model gave six possible answers and called that total **100%**. The yellow column shows how much of that total went to “yellow.” The word with the largest share wins.

<img src="orange.png" alt="The single test picture shared by all three rows. A red square on the left and an orange circle on the right." width="158">

| Feature used | Yellow | Orange | Other four | Answer |
| --- | ---: | ---: | ---: | --- |
| None | **0.67%** | 99.23% | 0.10% | Orange |
| From set 1 | **2.59%** | 97.33% | 0.08% | Orange |
| From set 2 | **1.40%** | 98.49% | 0.10% | Orange |

**Figure 1.** Each row is one prediction on the same picture. “Other four” combines red, blue, green and purple. Totals reflect rounding. I chose this example after testing because the first edit came closest to changing the answer.

Yellow started at **0.67%**. The feature from set 1 raised it to **2.59%**. The feature from set 2 raised it to **1.40%**. Orange still received more than 97% each time.

Across 120 pictures, 1,703 of 1,720 edits raised the intended color’s share. None changed the winning answer. **Could a different search rule make the size of that increase more predictable?**

## 2. Why did the two searches disagree?

I kept the vision-language model, Qwen2-VL-7B-Instruct <sup>[1](https://arxiv.org/abs/2409.12191)</sup>, fixed. As it processes a picture, it represents each image region with a list of numbers. A **sparse autoencoder** (SAE) <sup>[2](https://proceedings.iclr.cc/paper_files/paper/2025/hash/42ef3308c230942d223c411adf182c88-Abstract-Conference.html)</sup> learns patterns in those lists. Mine learned 4,096 features and kept the 32 strongest responses per region. To strengthen a feature, I added a small amount of its pattern to the numbers representing the circle.

### A single pair decided the comparison

To find a yellow feature, I paired each yellow object in the example pictures with every object of another color. For each feature I asked how often the yellow object produced the stronger response. I call this rule **recognition first**.

The second set had 72 yellow objects and 408 others. That made 29,376 pairs. On this set, the feature from set 1 ranked another color above yellow **just once**. The feature from set 2 ranked every pair correctly. That one pair decided which feature won.

On the orange circle, the feature from set 1 raised yellow’s share more. The same held on the other 19 test pictures. The better detector on set 2 produced the smaller effect **all 20 times**.

An alternative, **contrast first**, compares the average response to yellow with the average for other colors. It picked the first feature on both sets. Both searches would then give yellow the same 2.59% share on the circle. Section 5 tests whether this advantage holds more widely.

### Two ways to repeat the experiment

Studies of language models distinguish what activates a feature from what it makes the model say <sup>[3](https://aclanthology.org/2025.emnlp-main.519/), [4](https://arxiv.org/abs/2610.15850)</sup>. Öztürk et al. tried five candidates and chose the one that most encouraged a concept mention <sup>[5](https://arxiv.org/abs/2612.17128)</sup>. I wanted to know how well I could choose **before seeing the effects**.

SAEs trained on the same data can differ <sup>[6](https://proceedings.iclr.cc/paper_files/paper/2026/hash/3c1fe56b043848b211030c202764c6a7-Abstract-Conference.html), [7](https://aclanthology.org/2026.acl-long.99/)</sup>. Li paired features across SAEs and compared the effects of removing them <sup>[8](https://arxiv.org/abs/2611.34637)</sup>. I searched each SAE independently.

| Comparison | What changes | What stays fixed |
| --- | --- | --- |
| New examples | The pictures used to select the color feature | The trained SAE and the selection rule |
| New training run | The SAE that learns the features | The selection pictures and the rule |

**Table 1.** I kept the test picture, question, object region and size of each step fixed in both comparisons.

I trained six SAEs. Each random seed changed the starting weights and training batches. I developed the study with three runs and tested the findings with three new ones. All runs shared four sets of example pictures, each with six variants of 40 scenes. No set shared scenes with another set or with the final test.

## 3. How far did the scores move?

The **target color** is the answer I tried to encourage. In Figure 1 it was yellow. The final test used 20 new scenes for each of six targets. I asked about the selected object’s color, the other object’s color and the selected object’s shape. The model answered all three questions correctly on every original image.

I applied five rules to six colors, six training runs and four sets of example pictures. Many of the resulting 720 choices pointed to the same feature. I tested 86 distinct combinations of run, color and feature on 20 scenes each. That gave **1,720 edits on 120 scenes**.

### From percentages to a score

In Figure 1, yellow received 2.59% of the total after the first edit. The other five answers shared the remaining 97.41%. Dividing 2.59 by 97.41 gives the odds for yellow, about 1 to 38.

Some shares round to 0.00%. To keep those changes visible, I took the natural logarithm of the odds, using unrounded values. I call this the **score**. A one-point gain multiplies the odds by about 2.7.

The two features in Figure 1 raised the score by 1.38 and 0.75 points. For comparison, I changed the circle itself from orange to yellow. Yellow’s share reached 99.91%. The score rose by 12.03 points.

![The largest score increase from a feature edit was 4.38. The smallest from recoloring was 11.80.](scale.png)

**Figure 2.** Changes in the target score. Thin lines span the full range, thick bars show the middle half, and white marks show medians. The largest gain from a feature edit fell below the smallest gain from recoloring.

The score rose in 1,703 edits and fell in 17. None changed any of the three answers. After an edit, the median ratio of the winning color’s probability to the target’s was about **13,400 to 1**. Recoloring changed the target answer in all 120 scenes and left the other two answers intact.

### Would any edit have done as much?

In the three new runs, the five rules produced average gains of 0.87 to 1.13 points. I tried equally large edits in random directions and used features that responded about as often but recognized no color well. Both controls averaged within 0.03 points of zero. Random directions can vary <sup>[9](https://aclanthology.org/2026.blackboxnlp-1.73/)</sup>, so these averages describe the controls I tested.

## 4. Which feature should represent a color?

I first noticed the problem with red. In an early test on 40 scenes, strengthening a red feature raised the red score by 0.53 points on average in the first run, 1.34 in the second and 0.32 in the third. The largest gain was over four times the smallest. How much of that spread came from the choice of feature?

### Two features tied at recognizing red

In the second run, I ranked 50 red objects and 430 other objects by each feature’s response. Two features put all 50 red objects at the top. Which one should I edit?

| Measure | Feature 719 | Feature 2380 |
| --- | ---: | ---: |
| Red vs. other color pairs ranked correctly | 100% | 100% |
| Mean response to red minus other colors | 4.74 | 2.06 |
| Mean increase in the red score (points) | 1.54 | 0.27 |

**Table 2.** The first two rows use the 480 objects I ranked. The last row uses 40 separate test scenes. Although the features tied at recognizing red, one raised the red score more than five times as much as the other.

The two red features illustrate a problem with ranking by recognition. Once a feature ranks every pair correctly, improving the separation between the two groups earns it no extra credit.

The top two features tied on recognition in 14 of 18 cases (six colors across three runs). The original rule broke ties by the mean response where the feature was active on target objects. Here, both rules favored feature 719 over 2380.

### How often would a different feature win?

On 240 new scenes, including the 40 test scenes in Table 2, I compared the winner with the runner-up within each run, then compared winners across runs. Next I drew 1,000 samples of 40 scenes each from the original 40 selection scenes, allowing repeats. Across six colors and three runs, a different feature won in 3,516 of 18,000 selections, about one in five.

| How I chose a feature | Same SAE | Different SAEs |
| --- | ---: | ---: |
| Force a switch within each run | 0.744 | 0.561 |
| Select again on resampled pictures | 0.101 | 0.485 |

**Table 3.** Average absolute difference between two score changes on the same picture, in log-odds points. In the exploratory second row, I drew separate samples within a run and used the same sample across runs. Smaller gaps mean closer agreement.

Forcing a switch made feature choice look more important than retraining. Reselecting on new samples reversed the comparison. Could a different rule make that choice more stable?

## 5. Does the same rule work after retraining?

I measured repeatability by the **gap between two score changes** on the same picture. With recognition first, the gains for the orange circle were 1.38 and 0.75 points, a gap of 0.63. With contrast first, both searches chose the same feature, so the gap was zero. A smaller gap means closer agreement, even if both effects are weak.

I fixed all five rules before generating the four sets of selection pictures. I tested the original three runs on another 240 scenes. Choosing by contrast reduced the average gap across selection sets from 0.073 to 0.021 points. Using contrast only to break ties did slightly better (0.018). I kept those rules and selection sets fixed for the final test. I evaluated all six runs on the same 120 fresh scenes.

![Changing the selection pictures produced smaller average gaps with contrast in both groups. Changing the SAE produced a smaller gap only in the new group.](agreement.png)

**Figure 3.** Each pair of marks compares two rules on identical test images. In the upper half, contrast produced closer agreement in both groups of runs. In the lower half, the ordering reversed between groups.

### When I changed the selection pictures

In the original group, only the first run improved. The second was unchanged and the third got slightly worse. In the new group, contrast reduced the gap in all three runs. The average fell from 0.169 to 0.017 points, a **90% reduction**. Resampling the test scenes gave a 97.5% interval of 0.131 to 0.176 points for the drop.

With the three new SAEs, the choice of feature changed in 36 of 108 comparisons under recognition first and only 12 under contrast first. Even among switches, the average gap fell from 0.508 to 0.155 points.

### When I retrained the SAE

Among the three new runs, the gap fell from 0.433 to 0.263. Among the original three, it rose from 0.377 to 0.424. Testing only the three new runs would have missed this reversal.

## 6. What a stable choice can miss

### The same yellow feature won 400 times

I repeated the search with a different SAE from the one in Figure 1. For this fourth SAE I drew 400 overlapping samples of pictures. Contrast picked the same yellow feature every time. How well did it recognize yellow on other pictures?

I compared a yellow object with an object of another color. How often did the feature respond more strongly to yellow? The average over all such pairs, counting ties as half, is a recognition measure called **AUROC**. The average AUROC was 0.8740 for contrast and 0.9996 for recognition first. That is about 87 versus nearly 100 correct rankings per 100 pairs. The difference was smaller when averaged over all colors in the three new runs.

| Selection rule | Average gap | Recognition | Mean gain |
| --- | ---: | ---: | ---: |
| Recognition first | 0.169 | 0.9986 | 0.89 |
| Break exact ties by contrast | 0.066 | 0.9992 | 1.06 |
| Contrast first | 0.017 | 0.9849 | 1.13 |
| Standardized contrast | 0.064 | 0.9996 | 1.06 |
| Break near ties by activity | 0.102 | 0.9990 | 0.87 |

**Table 4.** Results for the three new runs. The gap and gain are in log-odds points on the 120 test scenes. The gap compares selection sets within a run. Recognition is the average AUROC on the three sets excluded from each choice, an exploratory check.

Using contrast only to break ties cut the gap from 0.169 to 0.066. Recognition stayed close to perfect. This option may suit researchers who also need a good detector.

### Does it matter where I apply the edit?

So far, I had applied the edit throughout the object. Would the results also depend on which parts of the object I changed? I went back to the 240 scenes in Table 3, took the recolored pictures and tried to weaken the color now present. Each of the three original SAEs suggested both where to edit and what pattern to subtract. I tried all nine combinations, changing one ingredient at a time.

In 236 of 240 scenes, the SAEs disagreed on how many locations to edit. Changing only the locations produced a gap of 0.077 points. Changing only the pattern produced a gap of 0.105. When I matched the number of locations, those gaps narrowed to 0.060 and 0.067. That check also changed which locations I used and the total strength of the edit, so it cannot isolate the contribution of location count alone.

## 7. Conclusion and limits

Two searches for a yellow feature led to different edits on the same orange circle. Both times the model chose orange. Looking only at that answer would have hidden the difference between the two effects. **Report how far the target moved and how far it still trailed.**

I would start with contrast when choosing a feature from a trained SAE, then check recognition on separate pictures. After retraining the SAE, I would measure the effect again. Contrast improved agreement among the three new runs and reduced it among the original three.

### Could a different edit change the answer?

Kravets et al. trained a model to align visual features with language, then changed which objects it reported by editing specific image regions internally <sup>[10](https://proceedings.mlr.press/v306/kravets26a.html)</sup>. I kept Qwen2-VL fixed and changed one feature at one layer in synthetic images of two shapes. Every candidate I tried left the answer intact. Even picking the best one after seeing the scores would have produced zero changes at these strengths.

The model answered every question correctly on the 120 original pictures. Would a smaller initial lead, perhaps in a photograph with uneven lighting, make an answer easier to change? I would vary the strength of the edit and check when the model starts choosing yellow, whether it still recognizes the circle’s shape and whether the square stays red.

### How much can six runs tell us?

Both groups saw the same test scenes, so different pictures cannot explain the reversal in Figure 3. The interval in Section 5 measures uncertainty from resampling scenes. It tells us little about what would happen with six new SAEs or four new sets of selection pictures.

Repeated training can reveal effects specific to one run <sup>[11](https://arxiv.org/abs/2106.16163)</sup>. My seeds changed two things at once. Varying the initial weights and the order of the training data separately would help distinguish their contributions <sup>[12](https://arxiv.org/abs/2002.06305)</sup>.

### Code and AI assistance

I reused code from my computer vision group project (snapshot 8776c11). I wrote the SAE trainer. My teammates wrote the image evaluation code. I did not obtain prior permission from either instructor. The research questions and experiments were specific to CSCI-GA 3033.

I chose the questions and made the final experimental decisions. AI tools assisted with literature review, design, coding, execution, analysis, verification, figures and writing, including this revision and the additional calculations from saved scores.

## Methods and checks

### Model and training data

I used block 7 (index 6) of Qwen2-VL-7B-Instruct (revision eed13092, BF16). At its output, each 448 × 448 image has 256 tokens of 3,584 numbers each. I summed each answer’s token log probabilities and exponentiated the sum. In Figure 1’s first edit, the probability of “yellow” was 0.00431. The six probabilities totaled 0.16620. Yellow’s share was 0.00431 ÷ 0.16620 ≈ 2.59%.

I split the original 200 scenes into 120 for training, 40 for selection and 40 for testing. Each had six image variants that stayed together. I trained each TopK SAE on the same 184,320 tokens for 10,000 Adam steps, with 4,096 tokens per step, learning rate 0.0005 and auxiliary loss weight 1/32. Each SAE left 3.71% to 3.76% of the validation variance unexplained.

### How I chose and applied a feature

I averaged responses across each object, weighting tokens by how much of the object they covered. Eligible features responded on 1% to 50% of object tokens and had AUROC of at least 0.80. Contrast includes zero responses. Recognition ties normally favor the larger mean over active tokens on target objects. The alternative tie rule uses contrast. The standardized rule divides contrast by the square root of the average of the two group variances. The near-tie rule uses the active-token mean among candidates within 0.001 of the best AUROC. The lowest feature ID settles remaining ties.

For a positive edit, I added the selected feature’s direction at each token at least half covered by the object. To weaken a color, I subtracted its direction only where the feature responded. I applied the edit directly to the original representation. Equal steps per token can give different total changes <sup>[13](https://arxiv.org/abs/2610.26489)</sup>.

I first measured the step needed to reach the mean active response for that color, or zero for weakening. For each color and edit type, I took the median nonzero size per original run and then the median of those three values. I fixed that size before testing.

### How I calculated uncertainty

I compared six pairs of selection sets within each run and three pairs of runs within each set. The 108 comparisons of sets (6 pairs × 6 colors × 3 runs) share data. I took absolute differences on each image before averaging, with equal weight for each color. For the planned comparison on the new runs, I drew 10,000 samples of whole scenes within each color, keeping rules paired, for the 97.5% interval.

I used saved data for the later analyses in Figures 1 and 2, Section 2’s yellow example, probability ratios, counts of score increases and Table 2’s response differences. Figure 1 uses SAE 5 and features 1613 and 752 from sets 1 and 2.

The archive labels the candidate, location, rule and replication tests P1 through P4. Table 4 follows the archived rule order A through E.

[Project repository](../../) · [Reproduction guide](../reproduction.md) · [Checks for this edition](../../scripts/check_report.py)

## References

1. Peng Wang et al. (Preprint, 2024). [Qwen2-VL: Enhancing Vision-Language Model's Perception of the World at Any Resolution](https://arxiv.org/abs/2409.12191).
2. Leo Gao et al. (ICLR 2025). [Scaling and Evaluating Sparse Autoencoders](https://proceedings.iclr.cc/paper_files/paper/2025/hash/42ef3308c230942d223c411adf182c88-Abstract-Conference.html).
3. Dana Arad, Aaron Mueller and Yonatan Belinkov (EMNLP 2025). [SAEs Are Good for Steering - If You Select the Right Features](https://aclanthology.org/2025.emnlp-main.519/).
4. Yifeng Guo et al. (Preprint, 2026). [What Do Sparse Autoencoder Feature Discovery Scores Identify? From Activations to Interventions](https://arxiv.org/abs/2610.15850).
5. Z. Ç. T. Öztürk et al. (Preprint, 2026). [Natural Emergence of Cross-Modal Features in VLM Residual Streams](https://arxiv.org/abs/2612.17128).
6. Gonçalo Paulo and Nora Belrose (ICLR 2026). [Sparse Autoencoders Trained on the Same Data Learn Different Features](https://proceedings.iclr.cc/paper_files/paper/2026/hash/3c1fe56b043848b211030c202764c6a7-Abstract-Conference.html).
7. Xiangchen Song et al. (ACL 2026). [Mechanistic Interpretability Should Prioritize Feature Consistency in Sparse Autoencoders](https://aclanthology.org/2026.acl-long.99/).
8. Karl Li (Preprint, 2026). [Carrying Feature Ablations Across Sparse Autoencoder Seeds](https://arxiv.org/abs/2611.34637).
9. Behnood Mashayekhi et al. (BlackboxNLP 2026). [Stress-Testing Random-Vector Controls for Activation Steering](https://aclanthology.org/2026.blackboxnlp-1.73/).
10. Alexey Kravets et al. (ICML 2026). [Interpretability Transfer from Language to Vision via Sparse Autoencoders](https://proceedings.mlr.press/v306/kravets26a.html).
11. Thibault Sellam et al. (ICLR 2022). [The MultiBERTs: BERT Reproductions for Robustness Analysis](https://arxiv.org/abs/2106.16163).
12. Jesse Dodge et al. (Preprint, 2020). [Fine-Tuning Pretrained Language Models: Weight Initializations, Data Orders, and Early Stopping](https://arxiv.org/abs/2002.06305).
13. Jinchen Zhang et al. (Preprint, 2026). [Strength Controls Change How Interventions Compare Across Sparse Autoencoder Codes](https://arxiv.org/abs/2610.26489).
