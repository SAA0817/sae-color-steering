# P3 numerical review

Four fixed validation panels and three fixed dictionaries. Intervals describe scenes only. Shared roles are dependent.

|Rule|Same ID across panels|W and 97.5% interval|B|Mean target effect|
|---|---:|---:|---:|---:|
|A|86/108|0.072693 [0.064796, 0.080997]|0.366691|0.953247|
|B|96/108|0.017695 [0.015568, 0.019778]|0.376535|1.105365|
|C|101/108|0.021248 [0.018295, 0.024318]|0.408900|1.093892|
|D|91/108|0.073603 [0.065267, 0.082207]|0.350525|1.119872|
|E|75/108|0.129102 [0.117279, 0.141444]|0.444059|0.870766|
W measures same-dictionary effect gaps across validation panels. B measures cross-dictionary gaps within a panel. Rule A uses AUROC then active mean, B breaks ties by mean difference, C ranks eligible features by mean difference, D standardizes that difference, and E allows AUROC near-ties within 0.001 before active-mean ranking.

The primary paired C-minus-A contrast is -0.051444, with a 97.5% interval of [-0.059765, -0.043481]. A negative value means smaller across-panel effect variation for C, conditional on these dictionaries.
