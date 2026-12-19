# Provenance and scope

This repository packages the final English report, its supporting tables, the study's analysis code and offline checks for the original evaluation and P1–P4. It starts a separate history so that development logs, personal workspace files and earlier report drafts stay outside the release.

## Research and reuse

The study used infrastructure from CV group project snapshot `8776c11`. Junqi Mao wrote the TopK SAE trainer. Teammates wrote the visual-binding harness. Prior permission from either instructor was not obtained. The English report identifies the reused components and authorship in section 8.1. The CV group repository and its shared source files are excluded here.

AI tools assisted with the literature review, research planning, implementation, experiment execution, analysis, checks, visualization and writing. The [report](../SAE-Final/01_Submission/Junqi_Mao_SAE_Seed_Consistency_P4.pdf) contains the author's disclosure. The English PDF and Word file have been copied byte for byte from the final local package.

| File | SHA-256 |
|---|---|
| English PDF | `d4cc8318208f075975f18f4d803b51431537742aff9c457f00aec3e6f58d7c09` |
| Editable Word file | `6d893c088d51adbcf621fc883e933ab20d539ffe8d0195fd03bfcb7aac9fb9d3` |

The release includes a new Chinese guide and the original Chinese chart. A personal reading copy containing account usage was omitted. The [release manifest](../SAE-Final/SHA256SUMS.txt) reflects this inventory. The original P4 package manifest remains unchanged.

## Source map

| Directory | Contents and boundary |
|---|---|
| [Baseline](../research/baseline/) | Project-specific code from the initial seed-consistency study, frozen matching, E5 shards and their analysis. The E5 example command now uses the included files. PyTorch loads inside the tensor-edit builder so offline tests need only NumPy. |
| [P1 and P2](../research/p1_p2/) | Selection and effect analysis, crossed masks and decoder directions, checks and test inputs. The P1 inference functions keep their computation bodies and take the output volume explicitly. The Modal decorators, mounts and launch commands are omitted. |
| [Common ranking code](../research/rank_rules/probe.py) | The five ranking functions shared by P3 and P4. A machine-specific input path became a relative path. The adapters check the new digest. The original and portable implementations have identical function bodies. |
| [P3](../research/p3/) and [P4](../research/p4/) | Selection, extraction, intervention and analysis routines. The training and inference routines document how the original measurements were made. They depend on the external CV modules, weights, data mounts and run-specific inputs. |
| [Offline checks](../scripts/) | A local launcher and independent checks of report tables, subset contrasts, validation recognition and position pairs. The launcher preserves the original replay files. |

The original ranking file's SHA-256 was `49abe07e00fb6b9424a429259f6af48a3b2d21642daae39f38dde0b1431b6665`. The portable copy is `b5ed4d7b6f0024ef72dcb10eb1633d60a49679555ab7562507f563716980260d`. Historical hashes in the evidence describe the files used at the time, including some inputs outside the release.

This is a saved-data reproduction package. Model checkpoints, training activations, cloud configuration, billing records and full development histories remain outside the repository. Use the [verification guide](reproduction.md) for supported entry points.
