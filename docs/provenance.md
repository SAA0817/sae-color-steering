# Provenance and scope

The [revised report](report/) uses the original experiment. It adds comparisons with related papers, a worked example and calculations from saved measurements. The [reproduction guide](reproduction.md) describes the inputs to each check.

## Code reuse and AI assistance

I reused two components of my computer vision group project at snapshot `8776c11`. I wrote the TopK SAE trainer. My teammates wrote the image evaluation code. I did not obtain prior permission from either instructor. The research questions and experiments were specific to CSCI-GA 3033. The shared course code is outside this repository.

I chose the research questions and made the final experimental decisions. AI tools assisted with literature review, design, coding, execution, analysis, verification, figures and writing. This includes the additional calculations, comparisons and text in the revised report.

## Original release artifacts

The [course PDF](../SAE-Final/01_Submission/Junqi_Mao_SAE_Seed_Consistency_P4.pdf) and [original Word manuscript](../SAE-Final/02_Reading/Junqi_Mao_SAE_Seed_Consistency_P4.docx) retain the following checksums.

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
| [Common ranking code](../research/rank_rules/probe.py) | Hash-locked five-rule ranking logic (`pick`, `standardized_delta`) imported by P3 and P4 selection adapters (original SHA-256 `49abe07e00fb6b9424a429259f6af48a3b2d21642daae39f38dde0b1431b6665`; archived copy `b5ed4d7b6f0024ef72dcb10eb1633d60a49679555ab7562507f563716980260d`). Its standalone `main()` entry point still references the original multi-repo workspace layout and is preserved unmodified to keep the P3/P4 hash lock intact. |
| [P3](../research/p3/) and [P4](../research/p4/) | Feature selection, activation extraction, intervention, and statistical analysis routines documenting how the GPU runs were executed. |
| [Offline checks](../scripts/) | Top-level verification launcher (`verify.py`) and independent checks for report tables, subset contrasts, validation recognition, and position-pair diagnostics. |

The offline checks use saved measurements. Model checkpoints and raw training activation caches remain outside the repository.
