# Reproducing the results

The [revised report](report/) uses the original experiment and additional summaries of the saved scores. All offline checks run on a CPU with Python 3.10+ and NumPy (`requirements.txt`).

## Quickstart: shallow clone and two verification tiers

The tracked files total about 1.51 MiB, excluding `.git/` and the optional archive cache. Use a shallow clone to skip historical versions of the large files.

```sh
git clone --depth 1 --single-branch --no-tags https://github.com/SAA0817/sae-color-steering.git
cd sae-color-steering
python -m pip install -r requirements.txt
```

The default check runs offline. Full replay requires a verified snapshot and stops if it cannot load one.

### 1. Quick offline check (default)

```sh
python -B scripts/verify.py
```

The quick check runs offline after dependency installation.

- It validates [`archive_manifest.json`](../archive_manifest.json) and the [archive index](../results/archive_member_manifest.json). It checks the SHA-256 digests of all 8 P1–P4 summaries in [`results/`](../results/) and 3 frozen files (`probe.py`, `matching.json`, `e5_results/results.json`). The [E5 overview](../research/baseline/reports/e5_results/summary.md) is excluded from this check.
- It runs `python -B scripts/check_report.py --summary-only` (~0.3 s) to reconstruct the orange-circle worked example (`results/p4_formal_yellow_009.json`), the red-feature pair (`docs/report/red_responses.csv` + `matching.json`), and published P1–P4 summary tables.
- It runs the five test suites under `research/` and the tests in `tests/test_scripts.py`. Installing PyTorch enables 13 additional tests.

### 2. Full replay from the original commit

The `v1.0-archive` tag marks [commit `8047329`](https://github.com/SAA0817/sae-color-steering/tree/8047329751785c05fe4d1e475d22128cb58266db). The [manifest](../archive_manifest.json) pins the full commit ID and the SHA-256 of the [file index](../results/archive_member_manifest.json). The fetcher downloads GitHub’s [source ZIP](https://github.com/SAA0817/sae-color-steering/archive/8047329751785c05fe4d1e475d22128cb58266db.zip) for that commit (about 32 MiB). No release attachments are required.

```sh
# Use the cached files or fetch the source ZIP from GitHub and verify it.
python -B scripts/verify.py --fetch-archive

# To work offline with a local ZIP, populate the cache first.
python -B scripts/fetch_archive.py --local-asset /path/to/source.zip
python -B scripts/verify.py --archive
```

GitHub may [change how it compresses a ZIP](https://docs.github.com/en/repositories/working-with-files/using-files/downloading-source-code-archives). Verification uses the extracted contents. The fetcher accepts a single top-level directory, as in a GitHub download, or a flat ZIP with the same files. It rejects unsafe paths, duplicates, missing or extra files, and any size or hash mismatch.

The cache directory name uses the first 16 hex digits of the file index SHA-256 (`.archive/b225e7e8fad591cf/` for this snapshot). The marker stores the full digest and commit ID. Older caches used the ZIP digest. To reuse a previous ZIP without downloading it again, pass it to `--local-asset` as shown above.

`--fetch-archive` downloads only on a cache miss. `--archive` works offline with an existing cache. Both modes verify the cached contents before replay.

1. Verify the size and SHA-256 digest of each of the 321 extracted files and check all six internal manifests, including `formal_lock.json` for the 120 P4 records.
2. Check the three frozen files and eight summaries against the archive index. Compare the three frozen files byte for byte with the extracted copies.
3. Run the replay in a temporary workspace with the tracked files unchanged. The full run verifies 176 files, checks the report against 120 P4 scenes, 29,376 yellow pairs and 18,000 P1 selections, runs the unit tests and recomputes E5 and P1–P4, including the tables and diagnostics.

## Checking the revised report

[The report checker](../scripts/check_report.py) supports two explicit flags:
- `--summary-only` (default): 0-download check on `results/p4_formal_yellow_009.json`, `docs/report/red_responses.csv`, `research/baseline/frozen/matching.json`, and `results/p4_*.csv`.
- `--full --root <snapshot_dir>`: full 120-scene P4, `V1`/`V2` `seed5.npz` (29,376 pairs), and P1 (18,000 selections) check. Refuses to run if the full snapshot is absent.

### How to read the orange circle

1. **Keep the test picture fixed.** Open the saved scores in [results/p4_formal_yellow_009.json](../results/p4_formal_yellow_009.json) (byte-identical to [`SAE-Final/04_Replay/formal/p4_formal_yellow_009.json`](https://github.com/SAA0817/sae-color-steering/blob/8047329751785c05fe4d1e475d22128cb58266db/SAE-Final/04_Replay/formal/p4_formal_yellow_009.json)) for the right-hand circle. Read the first question under each condition: `baseline`, `main_s5_f1613`, and `main_s5_f752`.
2. **Calculate one row at a time.** Exponentiate each of the six log probabilities and divide yellow by their sum. For feature 1613, yellow gets about 0.00431 out of 0.16620, or 2.59% (0.67% before editing, 1.40% with feature 752). Displayed shares are rounded only after division.
3. **Trace each choice.** The selection records in [`SAE-Final/04_Replay/roles.json`](https://github.com/SAA0817/sae-color-steering/blob/8047329751785c05fe4d1e475d22128cb58266db/SAE-Final/04_Replay/roles.json) (`v1.0-archive`) show the winners for yellow in SAE 5: Rule A chose feature 1613 with V1 and feature 752 with V2; Rule C chose 1613 on both.
4. **Count the pairs.** Under `--full`, the checker reads [`V1/seed5.npz`](https://github.com/SAA0817/sae-color-steering/blob/8047329751785c05fe4d1e475d22128cb58266db/SAE-Final/04_Replay/validation/V1/seed5.npz) and [`V2/seed5.npz`](https://github.com/SAA0817/sae-color-steering/blob/8047329751785c05fe4d1e475d22128cb58266db/SAE-Final/04_Replay/validation/V2/seed5.npz). V2 has 72 yellow and 408 other objects (29,376 pairs): feature 1613 reversed 1 pair and feature 752 reversed 0.
5. **Compare the edits.** Across all 20 yellow test scenes in `v1.0-archive`, feature 1613 raised the yellow score more than 752. On the orange circle, subtracting the original log odds gives gains of 1.38 and 0.75 (gap 0.63). Under Rule C both sets selected the same feature (gap 0).

### Other tables and figures

For Tables 2 and 3, `check_report.py --full` reads [matching.json](../research/baseline/frozen/matching.json) and `replay/p1_p2/data.json` from the verified archive. [Four aggregate rows](report/red_responses.csv) give the counts, sums, minima, and maxima of object responses for red and other colors in run 2 (exported from the original P1 selection cache; the original per-object cache is outside this snapshot).

## Running individual stages

Pass `--only <stage>` to `python -B scripts/verify.py`:

| Option | Requires archive? | Typical CPU time | Scope |
|---|:---:|---|---|
| `--only manifest` | No | <1 s | Validates `archive_manifest.json`, `results/archive_member_manifest.json`, retained frozen files, and all 8 summary SHA-256 locks in `results/`. |
| `--only report` | Optional | ~0.3 s (summary) / ~1 s (full) | Runs `scripts/check_report.py --summary-only` by default, or `--full` when combined with `--archive` / `--fetch-archive`. |
| `--only tests` | No | Varies by environment | Runs the five suites under `research/` and `tests/test_scripts.py`. |
| `--only hashes` | Yes | <1 s | Validates all 176 files listed in `SAE-Final/SHA256SUMS.txt` inside the isolated workspace. |
| `--only e5` | Yes | ~2.8 min | Reconstructs `research/baseline/reports/e5_results/results.json` from all 21 archived shards, including 10,000-replicate scene bootstrapping and Holm corrections. |
| `--only early` | Yes | ~15 s | Recomputes P1/P2 contrasts and verifies P3 feature selection (360 choices, 1,080 transfer AUROCs, 40 controls) and five-rule effect summaries (1,600 edits across 240 scenes). |
| `--only p4` | Yes | ~30 s | Checks all 161 P4 hashes, replays 720 choices and 12,480 score vectors across 1,720 edits (349 reference values), and runs `check_tables.py` (5 rules, 6 seed intervals, 20 subsets) and `check_diagnostics.py` (2,880 panel AUROCs, 90 split summaries, 315 position pairs; also runnable directly via `python -B -m scripts.check_diagnostics --root <snapshot_dir>`). |

## Verification scope

These scripts verify numerical integrity, selection logic, and statistical aggregation directly from the released evaluation records, conditional on the six trained dictionaries and four validation panels. Exact GPU training/inference dependency pins are recorded in [`requirements-gpu.txt`](../requirements-gpu.txt); end-to-end GPU runs require external `Qwen2-VL` weights and the shared CV modules noted in [provenance.md](provenance.md).
