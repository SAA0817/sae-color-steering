# Reproducing the results

The [revised report](report/) uses the original experiment and additional summaries of the saved scores. All offline checks run on a CPU with Python 3.10+ and NumPy (`requirements.txt`).

## Quickstart: shallow clone and two verification tiers

To keep your local checkout lean (~1.3 MB working tree), clone the default branch without historical archive objects:

```sh
git clone --depth 1 --single-branch --no-tags https://github.com/SAA0817/sae-color-steering.git
cd sae-color-steering
python -m pip install -r requirements.txt
```

Verification is split cleanly into two explicit modes (with **no silent downgrade** between them):

### 1. Fast 0-download verification (~5 s, default)

```sh
python -B scripts/verify.py
```

Runs strictly offline without downloading anything:
- Validates [`archive_manifest.json`](../archive_manifest.json), [`results/archive_member_manifest.json`](../results/archive_member_manifest.json), retained frozen file digests (`probe.py`, `matching.json`, `e5_results/results.json`), and byte-exact SHA-256 locks for all 8 summary files in [`results/`](../results/).
- Runs `python -B scripts/check_report.py --summary-only` (~0.3 s) to reconstruct the orange-circle worked example (`results/p4_formal_yellow_009.json`), the red-feature pair (`docs/report/red_responses.csv` + `matching.json`), and published P1–P4 summary tables.
- Runs all isolated unit-test suites across `research/` (175+ executed tests; 13 additional PyTorch edit/hook tests run automatically when `torch` is installed) plus `tests/test_scripts.py`.

### 2. Full byte-exact archive replay (~3.5 min, on-demand)

Heavy archived bundles (`SAE-Final/` 37.5 MB, `replay/` 8.8 MB, `research/baseline/shards/` 13.3 MB, and 14 archived GPU/reference scripts) are preserved byte-for-byte in the immutable [`v1.0-archive`](https://github.com/SAA0817/sae-color-steering/releases/tag/v1.0-archive) Release (`sae-color-steering-snapshot-v1.0.zip`, 31.9 MB).

```sh
# Download, SHA-256 verify, cache in .archive/<sha256[:16]>/, and run the complete original replay
python -B scripts/verify.py --fetch-archive

# Or verify strictly offline against a local snapshot ZIP (zero network calls)
python -B scripts/fetch_archive.py --local-asset /path/to/sae-color-steering-snapshot-v1.0.zip
python -B scripts/verify.py --archive
```

In `--archive` / `--fetch-archive` mode, `scripts/verify.py`:
1. Verifies the archive ZIP digest, safe member paths, all 321 member SHA-256s, and all 6 internal manifests (`SAE-Final/SHA256SUMS.txt`, `04_Replay/SHA256SUMS.json`, `replay/p1_p2`, `replay/p3_effects`, `replay/p3_selection` with `V1`–`V4`/`seed1`–`3.npz` mapping, and `formal_lock.json`).
2. Cross-checks retained frozen files in Git byte-for-byte against the cached archive snapshot.
3. Reconstructs an **isolated temporary execution workspace** (real binary copies, leaving your Git working tree completely untouched) and runs every original verification stage: all 176 archived hashes, `scripts/check_report.py --full` (120 scenes + `V1`/`V2` `seed5.npz` + P1), all unit tests, E5 (21 shards), P1/P2, P3, and P4 (including `check_tables.py` and `check_diagnostics.py`).

## Checking the revised report

[The report checker](../scripts/check_report.py) supports two explicit flags:
- `--summary-only` (default): 0-download check on `results/p4_formal_yellow_009.json`, `docs/report/red_responses.csv`, `research/baseline/frozen/matching.json`, and `results/p4_*.csv`.
- `--full --root <snapshot_dir>`: full 120-scene P4, `V1`/`V2` `seed5.npz` (29,376 pairs), and P1 (18,000 selections) check. Refuses to run if the full snapshot is absent.

### How to read the orange circle

1. **Keep the test picture fixed.** Open the saved scores in [results/p4_formal_yellow_009.json](../results/p4_formal_yellow_009.json) (byte-identical to [`SAE-Final/04_Replay/formal/p4_formal_yellow_009.json`](https://github.com/SAA0817/sae-color-steering/blob/v1.0-archive/SAE-Final/04_Replay/formal/p4_formal_yellow_009.json)) for the right-hand circle. Read the first question under each condition: `baseline`, `main_s5_f1613`, and `main_s5_f752`.
2. **Calculate one row at a time.** Exponentiate each of the six log probabilities and divide yellow by their sum. For feature 1613, yellow gets about 0.00431 out of 0.16620, or 2.59% (0.67% before editing, 1.40% with feature 752). Displayed shares are rounded only after division.
3. **Trace each choice.** The selection records in [`SAE-Final/04_Replay/roles.json`](https://github.com/SAA0817/sae-color-steering/blob/v1.0-archive/SAE-Final/04_Replay/roles.json) (`v1.0-archive`) show the winners for yellow in SAE 5: Rule A chose feature 1613 with V1 and feature 752 with V2; Rule C chose 1613 on both.
4. **Count the pairs.** Under `--full`, the checker reads [`V1/seed5.npz`](https://github.com/SAA0817/sae-color-steering/blob/v1.0-archive/SAE-Final/04_Replay/validation/V1/seed5.npz) and [`V2/seed5.npz`](https://github.com/SAA0817/sae-color-steering/blob/v1.0-archive/SAE-Final/04_Replay/validation/V2/seed5.npz). V2 has 72 yellow and 408 other objects (29,376 pairs): feature 1613 reversed 1 pair and feature 752 reversed 0.
5. **Compare the edits.** Across all 20 yellow test scenes in `v1.0-archive`, feature 1613 raised the yellow score more than 752. On the orange circle, subtracting the original log odds gives gains of 1.38 and 0.75 (gap 0.63). Under Rule C both sets selected the same feature (gap 0).

### Other tables and figures

For Tables 2 and 3, `check_report.py --full` reads [matching.json](../research/baseline/frozen/matching.json) and `replay/p1_p2/data.json` from the verified archive. [Four aggregate rows](report/red_responses.csv) give the counts, sums, minima, and maxima of object responses for red and other colors in run 2 (exported from the original P1 selection cache; the per-object cache itself is outside this release).

## Running individual stages

Pass `--only <stage>` to `python -B scripts/verify.py`:

| Option | Requires archive? | Typical CPU time | Scope |
|---|:---:|---|---|
| `--only manifest` | No | <1 s | Validates `archive_manifest.json`, `results/archive_member_manifest.json`, retained frozen files, and all 8 summary SHA-256 locks in `results/`. |
| `--only report` | Optional | ~0.3 s (summary) / ~1 s (full) | Runs `scripts/check_report.py --summary-only` by default, or `--full` when combined with `--archive` / `--fetch-archive`. |
| `--only tests` | No | ~4 s | Runs all 5 isolated `research/` unit-test suites (175+ tests) plus `tests/test_scripts.py`. |
| `--only hashes` | Yes | <1 s | Validates all 176 files listed in `SAE-Final/SHA256SUMS.txt` inside the isolated workspace. |
| `--only e5` | Yes | ~2.8 min | Reconstructs `research/baseline/reports/e5_results/results.json` from all 21 archived shards, including 10,000-replicate scene bootstrapping and Holm corrections. |
| `--only early` | Yes | ~15 s | Recomputes P1/P2 contrasts and verifies P3 feature selection (360 choices, 1,080 transfer AUROCs, 40 controls) and five-rule effect summaries (1,600 edits across 240 scenes). |
| `--only p4` | Yes | ~30 s | Checks all 161 P4 hashes, replays 720 choices and 12,480 score vectors across 1,720 edits (349 reference values), and runs `check_tables.py` (5 rules, 6 seed intervals, 20 subsets) and `check_diagnostics.py` (2,880 panel AUROCs, 90 split summaries, 315 position pairs; also runnable directly via `python -B -m scripts.check_diagnostics --root <snapshot_dir>`). |

## Verification scope

These scripts verify numerical integrity, selection logic, and statistical aggregation directly from the released evaluation records, conditional on the six trained dictionaries and four validation panels. Exact GPU training/inference dependency pins are recorded in [`requirements-gpu.txt`](../requirements-gpu.txt); end-to-end GPU runs require external `Qwen2-VL` weights and the shared CV modules noted in [provenance.md](provenance.md).
