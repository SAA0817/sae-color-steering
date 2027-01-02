# Which part of a feature edit should repeat?

[Read the report](report/) · [Check the numbers](reproduction.md)

Imagine that two researchers try to make a model call an orange circle yellow. They might agree about which pictures look yellow, which internal pattern to change, how far the yellow score moves, or which answer wins. A paper can measure any one of those outcomes. Here is how the distinction affects the comparison with this study.

## Does a good detector make a good control?

[Arad, Mueller and Belinkov (EMNLP 2025)](https://aclanthology.org/2025.emnlp-main.519/) distinguish what activates a feature from what it makes a language model say. They use the effect on output to help select features. [Guo et al. (2026 preprint)](https://arxiv.org/abs/2610.15850) ask when a score based on observed activity identifies the effect of a specified intervention.

In [Table 2](report/#4-which-feature-should-represent-a-color), two features ranked all 50 red objects ahead of all 430 other objects. On 40 separate scenes, equal steps per edited location raised the red score by 1.54 points for one and 0.27 for the other. Perfect recognition left a tie. **Both selection rules favored feature 719 in this example**, so this pair alone cannot tell us which rule to use. The comparison across rules uses fresh scenes in Section 5.

## When is the winner chosen?

[Öztürk et al. (2026 preprint, Section 4.4)](https://arxiv.org/html/2612.17128v1#S4.SS4) keep five candidates for each concept, try each direction and choose the one that most increases mentions by their text-matching measure. This estimates how well their shortlist can work once the effects are available.

Here the five alternatives are **selection rules**. Each chooses a feature from pictures set aside for that purpose, before the test edits. Several rules can choose the same feature. The final test contains 720 choices, 86 distinct combinations of training run, color and feature, and 20 test scenes per combination. I scored a fixed set of six answers. A change in the score of one color cannot be compared numerically with a change in how often a word appears in generated text.

## What does retraining change?

[Paulo and Belrose (ICLR 2026)](https://proceedings.iclr.cc/paper_files/paper/2026/hash/3c1fe56b043848b211030c202764c6a7-Abstract-Conference.html) vary the initial weights and measure how many features recur. [Song et al. (ACL 2026)](https://aclanthology.org/2026.acl-long.99/) pair features across trained SAEs to quantify how closely the sets match. In this study each run changed both the initial weights and the sampling of training batches. Their individual contributions remain open.

[Li (2026 preprint)](https://arxiv.org/abs/2611.34637) asks a closer question. After pairing features, does removing either member of a pair have a similar effect on a vision encoder’s output for the same image? Here each researcher searches for a color feature independently. I compare how far the two choices move the same color score. The researchers could choose different directions and still obtain similar score changes.

The [six-run result](report/#5-does-the-same-rule-work-after-retraining) shows why the distinction matters. Ranking features by average response difference improved agreement when I varied the selection pictures in both groups of runs. After retraining, the average gap increased in the original group and fell in the new group. These data do not establish a universally more reproducible ranking.

## Why did the answer stay orange?

[Kravets et al. (ICML 2026)](https://proceedings.mlr.press/v306/kravets26a.html) trained a projector to align vision with language features and used localized edits to change which objects the model reported. I kept Qwen2-VL fixed and changed a single feature at one layer. Even the closest attempt left the original color about 38 times as likely as the target among the six choices.

[Zhang et al. (2026 preprint)](https://arxiv.org/abs/2610.26489) show that the way researchers equalize edit strength can affect comparisons. I fixed the step at each edited location for a given color and type of edit. The total change can grow with the number of locations. Testing several strengths on the same pictures, while monitoring the other object and shape, would help distinguish a weak edit from a large initial lead.

[Saved scores (`v1.0-archive`)](https://github.com/SAA0817/sae-color-steering/tree/8047329751785c05fe4d1e475d22128cb58266db/SAE-Final/04_Replay/formal) · [Results for all five rules](../results/p4_five_rules.csv) · [All summaries](../results/) · [Revised report](report/)
