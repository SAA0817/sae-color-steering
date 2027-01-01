# Provenance and scope

The [revised report](report/) uses the original experiment. It adds comparisons with related papers, a worked example and calculations from saved measurements. The [reproduction guide](reproduction.md) describes the inputs to each check.

## Code reuse and AI assistance

I reused two components of my computer vision group project at snapshot `8776c11`. I wrote the TopK SAE trainer. My teammates wrote the image evaluation code. I did not obtain prior permission from either instructor. The research questions and experiments were specific to CSCI-GA 3033. The shared course code is outside this repository.

I chose the research questions and made the final experimental decisions. AI tools assisted with literature review, design, coding, execution, analysis, verification, figures and writing. This includes the additional calculations, comparisons and text in the revised report.

## Original release artifacts

The [course PDF](https://github.com/SAA0817/sae-color-steering/releases/download/v1.0-archive/Junqi_Mao_SAE_Seed_Consistency_P4.pdf) and [original Word manuscript](https://github.com/SAA0817/sae-color-steering/blob/v1.0-archive/SAE-Final/02_Reading/Junqi_Mao_SAE_Seed_Consistency_P4.docx) are preserved byte-for-byte in the immutable [`v1.0-archive`](https://github.com/SAA0817/sae-color-steering/releases/tag/v1.0-archive) Release and retain the following checksums.

| File | SHA-256 |
|---|---|
| English PDF | `cf80221906cb6b734cd1581125de5d7234b96188bf0602ab0ee59b611998b695` |
| Editable Word file | `05466fb34492ebb5ec3ccc229bb8e6f626fdba7266244657ca2b1e74068f53` |

All 176 original `SAE-Final/` files are checksummed in [`SAE-Final/SHA256SUMS.txt`](https://github.com/SAA0817/sae-color-steering/blob/v1.0-archive/SAE-Final/SHA256SUMS.txt), and all 321 files of the pre-slim `8047329` snapshot are indexed in [`archive_manifest.json`](../archive_manifest.json) and [`results/archive_member_manifest.json`](../results/archive_member_manifest.json).

## Source map

| Directory | Contents |
|---|---|
| [Published summaries](../results/) | Byte-exact copies of lightweight P1–P4 summary tables, the orange-circle worked example (`p4_formal_yellow_009.json`), and the 321-file `v1.0-archive` member manifest. |
| [Baseline](../research/baseline/) | Core E4–E6 code (`src/fpsae/`), frozen matching, E5 summary/results, `analyze_e5.py`, and unit tests (including `test_intervene.py` with optional PyTorch hook/edit coverage; raw 21 E5 shards live in `v1.0-archive`). |
| [P1 and P2](../research/p1_p2/) | Reselection analysis, crossed support/direction contrasts, and unit tests. |
| [Common ranking code](../research/rank_rules/probe.py) | Hash-locked five-rule ranking logic (`pick`, `standardized_delta`) imported by P3 selection adapters (original SHA-256 `49abe07e00fb6b9424a429259f6af48a3b2d21642daae39f38dde0b1431b6665`; archived copy `b5ed4d7b6f0024ef72dcb10eb1633d60a49679555ab7562507f563716980260d`). Its standalone `main()` entry point still references the original multi-repo workspace layout and is preserved unmodified to keep the hash lock intact. |
| [P3](../research/p3/) and [P4](../research/p4/) | CPU-tested feature selection, record validation, and statistical analysis modules (see [research/README.md](../research/README.md) for archived Modal/GPU runners and historical runner SHA notes). |
| [Offline checks](../scripts/) | Archive fetcher (`fetch_archive.py`), unified verification launcher (`verify.py`), and report/table/diagnostic checkers (`check_report.py`, `check_tables.py`, `check_diagnostics.py`), backed by [tests/test_scripts.py](../tests/test_scripts.py). |

The offline checks use saved measurements. Model checkpoints, raw training activation caches, and external shared CV modules remain outside the repository; exact GPU training package pins are recorded in [`requirements-gpu.txt`](../requirements-gpu.txt).
