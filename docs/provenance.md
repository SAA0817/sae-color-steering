# Provenance and scope

This repository packages the final English report, published tables, analysis code, and offline verification bundles for E5 and P1–P4 as a clean standalone release.

## Code reuse and AI assistance

**Code reuse.** This project reuses two supporting engineering modules from my CV course group project (snapshot `8776c11`): the TopK SAE trainer (written by Junqi Mao) and the visual-binding harness (written by teammates). All research questions, experiments, analyses, and writing were developed independently for CSCI-GA 3033 (see Section 8.1 of the [report](../SAE-Final/01_Submission/Junqi_Mao_SAE_Seed_Consistency_P4.pdf)). Shared CV group files are kept outside this release.

**AI assistance.** I established the overall project framework and led the iterative research workflow—defining the core questions, proposing new follow-up ideas and optimization angles, evaluating and revising every experimental design, and making all final scientific decisions. Within this loop, AI tools assisted with drafting candidate plans, implementing and running code, analyzing results, generating figures, and editing prose. I take full responsibility for all submitted material.

## Release artifacts

The English PDF and editable Word manuscript match the final submission package byte for byte:

| File | SHA-256 |
|---|---|
| English PDF | `cf80221906cb6b734cd1581125de5d7234b96188bf0602ab0ee59b611998b695` |
| Editable Word file | `0546466fb34492ebb5ec3ccc229bb8e6f626fdba7266244657ca2b1e74068f53` |

All release files inside `SAE-Final/` are checksummed in [SAE-Final/SHA256SUMS.txt](../SAE-Final/SHA256SUMS.txt).

## Source map

| Directory | Contents |
|---|---|
| [Baseline](../research/baseline/) | Code from the initial E5 study, frozen matching, all 21 evaluation shards, and analysis scripts (PyTorch is imported lazily inside the tensor-edit builder so offline tests need only NumPy). |
| [P1 and P2](../research/p1_p2/) | Reselection analysis, crossed support/direction contrasts, unit tests, and portable inference functions taking output paths explicitly. |
| [Common ranking code](../research/rank_rules/probe.py) | The five ranking rules shared by P3 and P4, adapted to relative paths with identical ranking logic (original SHA-256 `49abe07e00fb6b9424a429259f6af48a3b2d21642daae39f38dde0b1431b6665`; portable copy `b5ed4d7b6f0024ef72dcb10eb1633d60a49679555ab7562507f563716980260d`). |
| [P3](../research/p3/) and [P4](../research/p4/) | Feature selection, activation extraction, intervention, and statistical analysis routines documenting how the GPU runs were executed. |
| [Offline checks](../scripts/) | Top-level verification launcher (`verify.py`) and independent checks for report tables, subset contrasts, validation recognition, and position-pair diagnostics. |

This repository is structured as a lightweight offline verification package using saved measurements; full model checkpoints and raw training activation caches remain outside the repo. See [reproduction.md](reproduction.md) for verification entry points.
