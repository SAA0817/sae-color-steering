"""Run saved-data checks: fast 0-download mode by default, or full replay via verified archive."""
import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

try:
    from scripts import fetch_archive
except ModuleNotFoundError:
    import fetch_archive

ROOT = Path(__file__).resolve().parents[1]
ENV = dict(
    os.environ,
    PYTHONUTF8="1",
    PYTHONDONTWRITEBYTECODE="1",
    OPENBLAS_NUM_THREADS="1",
    OMP_NUM_THREADS="1",
    CUDA_VISIBLE_DEVICES="-1",
)
ARCHIVE_ONLY_STAGES = ("hashes", "e5", "early", "p4")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(path):
    return json.loads(Path(path).read_bytes())


def sha256_file(path):
    return fetch_archive.sha256_file(path)


def invoke(cwd, *args):
    result = subprocess.run(
        [sys.executable, "-B", *args],
        cwd=cwd,
        env=ENV,
        stdout=subprocess.PIPE,
        encoding="utf-8",
        check=True,
    )
    return result.stdout


def check_manifest_and_frozen(repo_root=ROOT):
    manifest = fetch_archive.load_archive_manifest(repo_root / "archive_manifest.json")
    member_manifest = fetch_archive.load_member_manifest(manifest, repo_root=repo_root)
    member_hashes = {m["path"]: m["sha256"] for m in member_manifest["members"]}

    retained = manifest.get("retained_frozen_hashes", {})
    require(len(retained) >= 3, "Missing retained_frozen_hashes in archive_manifest.json")
    for rel, expected in retained.items():
        path = repo_root / rel
        require(path.is_file(), f"Missing retained frozen file: {rel}")
        actual = sha256_file(path)
        require(
            actual == expected,
            f"Retained frozen digest mismatch for {rel}: {actual} != {expected}",
        )
        require(member_hashes.get(rel) == expected,
                f"Retained frozen digest disagrees with member manifest for {rel}")

    summaries = manifest.get("summary_sources", {})
    require(len(summaries) >= 8, "Missing summary_sources in archive_manifest.json")
    for local_rel, archived_rel in summaries.items():
        local_path = repo_root / local_rel
        require(local_path.is_file(), f"Missing published summary file: {local_rel}")
        expected = member_hashes.get(archived_rel)
        require(expected is not None, f"Unknown archived source for {local_rel}: {archived_rel}")
        actual = sha256_file(local_path)
        require(actual == expected,
                f"Summary file {local_rel} differs from archived {archived_rel}")

    print(
        f"PASS manifest & retained frozen files: {len(retained)} frozen, "
        f"{len(summaries)} summaries, {len(member_hashes)} archive members indexed",
        flush=True,
    )
    return manifest, member_manifest


def report_summary(repo_root=ROOT):
    out = invoke(repo_root, str(repo_root / "scripts/check_report.py"),
                 "--summary-only", "--root", str(repo_root), "--quiet")
    print(out.strip(), flush=True)


def report_full(workspace_root):
    out = invoke(ROOT, str(ROOT / "scripts/check_report.py"),
                 "--full", "--root", str(workspace_root), "--quiet")
    print(out.strip(), flush=True)


def tests(repo_root=ROOT):
    total = 0
    # Preserve 5-suite isolation for research/ (p3 & p4 share top-level module basenames)
    # plus the top-level scripts/archive test suite under tests/.
    suites = [
        (repo_root / "research/baseline/tests", 36),
        (repo_root / "research/p1_p2", 67),
        (repo_root / "research/p1_p2/analysis_tests", 28),
        (repo_root / "research/p3", 38),
        (repo_root / "research/p4", 6),
        (repo_root / "tests", 6),
    ]
    runner_code = (
        "import unittest, sys; "
        "suite = unittest.defaultTestLoader.discover('.'); "
        "res = unittest.TextTestRunner(verbosity=0).run(suite); "
        "bad_skips = [t for t, reason in res.skipped if 'optional torch' not in reason.lower()]; "
        "ran = res.testsRun - len(res.skipped); "
        "print(f'{ran} {len(res.skipped)}'); "
        "sys.exit(0 if res.wasSuccessful() and not bad_skips else 1)"
    )
    skipped_torch = 0
    for path, minimum in suites:
        require(path.is_dir(), f"Missing test directory: {path}")
        line = invoke(path, "-c", runner_code).strip().splitlines()[-1]
        ran_str, skip_str = line.split()
        ran, skipped = int(ran_str), int(skip_str)
        require(ran >= minimum, f"Missing tests in {path}: executed {ran} < {minimum}")
        total += ran
        skipped_torch += skipped
    suffix = f" ({skipped_torch} optional torch tests skipped)" if skipped_torch else ""
    print(f"PASS unit tests: {total} executed{suffix}", flush=True)


def build_isolated_workspace(cached_snapshot, workspace_root, manifest, repo_root=ROOT):
    """Copy verified cached snapshot into an isolated temp workspace using real binary copies."""
    cached_snapshot = Path(cached_snapshot).resolve()
    workspace_root = Path(workspace_root).resolve()

    # Cross-check retained Git frozen files against the verified archive snapshot byte-for-byte.
    for rel, expected in manifest["retained_frozen_hashes"].items():
        git_path = repo_root / rel
        arch_path = cached_snapshot / rel
        require(git_path.is_file() and arch_path.is_file(), f"Missing frozen file {rel}")
        git_bytes = git_path.read_bytes()
        arch_bytes = arch_path.read_bytes()
        require(git_bytes == arch_bytes, f"Git {rel} differs byte-for-byte from archived snapshot")
        require(hashlib.sha256(git_bytes).hexdigest() == expected,
                f"Frozen digest mismatch for {rel}")

    def binary_copy(src, dst):
        with fetch_archive.win_path(src).open("rb") as fin:
            with fetch_archive.win_path(dst).open("wb") as fout:
                shutil.copyfileobj(fin, fout, length=1024 * 1024)

    shutil.copytree(
        fetch_archive.win_path(cached_snapshot),
        fetch_archive.win_path(workspace_root),
        symlinks=False,
        ignore=shutil.ignore_patterns(fetch_archive.VERIFIED_MARKER),
        copy_function=binary_copy,
    )

    # Pre-stage the shared S1-S3 validation caches for P3 selection replay inside the workspace.
    p3_data = workspace_root / "replay/p3_selection/data"
    p4_val = workspace_root / "SAE-Final/04_Replay/validation"
    for panel in ("V1", "V2", "V3", "V4"):
        (p3_data / panel).mkdir(parents=True, exist_ok=True)
        for seed in range(1, 4):
            rel = Path(panel) / f"seed{seed}.npz"
            shutil.copyfile(p4_val / rel, p3_data / rel)


def hashes(workspace_root):
    final = Path(workspace_root) / "SAE-Final"
    seen = set()
    for line in (final / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        digest, rel = line.split("  ", 1)
        path = final / rel
        if rel in seen or path.is_symlink() or final.resolve() not in path.resolve().parents:
            raise ValueError(f"Unexpected manifest path: {rel}")
        if sha256_file(path) != digest:
            raise ValueError(f"Hash mismatch: {rel}")
        seen.add(rel)
    require(len(seen) == 176, f"Expected 176 final package files, got {len(seen)}")
    print(f"PASS final package: {len(seen)} files", flush=True)


def baseline(workspace_root, scratch_dir):
    """Reproduce the pre-P1 E5 tables from all 21 original shards."""
    folder = Path(workspace_root) / "research/baseline"
    matching = folder / "frozen/matching.json"
    digest = sha256_file(matching)
    require(digest == "9f637df937e188e3c2d05e59c3fc8f9abc2a955eb432065f564891f4de9dee13",
            "Frozen matching digest mismatch")
    files = list((folder / "shards").rglob("*.json"))
    require(len(files) == 21 and all(read(p)["matching_sha256"] == digest for p in files),
            "Baseline E5 shard inventory or matching digest mismatch")
    out_dir = Path(scratch_dir) / "e5"
    invoke(folder, "scripts/analyze_e5.py", "shards", "--out", str(out_dir))
    expected = read(folder / "reports/e5_results/results.json")
    actual = read(out_dir / "results.json")

    def compare(a, b):
        if isinstance(b, dict):
            require(a.keys() == b.keys(), "E5 dict keys mismatch")
            for key in b:
                compare(a[key], b[key])
        elif isinstance(b, list):
            require(len(a) == len(b), "E5 list length mismatch")
            for x, y in zip(a, b, strict=True):
                compare(x, y)
        elif isinstance(b, float):
            require(
                math.isclose(a, b, abs_tol=1e-10, rel_tol=1e-10),
                f"E5 float mismatch: {a} vs {b}",
            )
        else:
            require(a == b, f"E5 value mismatch: {a} != {b}")

    compare(actual, expected)
    print("PASS initial evaluation: 21 E5 shards and 24 color/edit/magnitude cells", flush=True)


def stages_1_to_3(workspace_root, scratch_dir):
    import numpy as np

    def equal(x, y):
        np.testing.assert_allclose(x, y, rtol=0, atol=1e-10)

    ws = Path(workspace_root)
    results_dir = ws / "SAE-Final/03_Results"
    replay_dir = ws / "replay"
    values = json.loads(invoke(replay_dir / "p1_p2", "recalculate.py"))
    p1 = read(results_dir / "P1/p1_results.json")
    res = read(results_dir / "P1/p1_reselection_verified.json")["overall"]
    var = read(results_dir / "P1/p1_full_results.json")["equal_color_variance_average"]
    p2 = read(results_dir / "P2/p2_results.json")
    ctl = read(results_dir / "P2/p2_equal_results.json")["overall"]
    for name, target in (
        ("G1", p1["overall_G1"]),
        ("G2", p2["overall_G2"]),
        ("equal_G2", ctl["equal_G2"]),
        ("full_minus_equal_G2", ctl["full_minus_equal_G2"]),
    ):
        for key in ("estimate", "ci97_5"):
            equal(values[name][key], target[key])
    for key in ("A", "D"):
        equal(values["overall_reselection"][key], res[key]["estimate"])
    for key in ("sqrt_V_pick", "sqrt_V_dict"):
        equal(values["overall_reselection"][key], var[key])
    print("PASS P1/P2: forced replacement, empirical reselection, full and equal-count masks",
          flush=True)

    ranking_out = Path(scratch_dir) / "ranking"
    invoke(replay_dir / "p3_selection", "replay.py", "--output", str(ranking_out))
    ranking = read(ranking_out / "replayed.json")
    require(ranking["choices"] == 360 and ranking["transfer_comparisons"] == 1080,
            "P3 selection replay counts mismatch")

    effects_out = Path(scratch_dir) / "effects"
    invoke(replay_dir / "p3_effects", "recalculate.py", "--output", str(effects_out))
    stats = read(effects_out / "recalculated.json")
    reference = read(results_dir / "P3/P3_results.json")
    for metric in ("W", "B", "mean_effect"):
        for key in ("point", "interval_97_5"):
            equal(stats["main"][metric][key], reference["main"][metric][key])
    print("PASS P3: 360 choices, 1,080 transfer AUROCs and five-rule effect summaries", flush=True)


def stage_4(workspace_root, scratch_dir):
    try:
        from scripts.check_diagnostics import verify as verify_diagnostics
        from scripts.check_tables import verify as verify_tables
    except ModuleNotFoundError:
        from check_diagnostics import verify as verify_diagnostics
        from check_tables import verify as verify_tables

    ws = Path(workspace_root)
    p4_dir = ws / "SAE-Final/04_Replay"
    print(invoke(p4_dir, "check_hashes.py").strip(), flush=True)

    sel_scratch = Path(scratch_dir) / "p4_sel"
    sel_scratch.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(p4_dir / "selection_replay.py", sel_scratch / "selection_replay.py")
    invoke(
        sel_scratch,
        "selection_replay.py",
        "--data", str(p4_dir / "validation"),
        "--lock", str(p4_dir / "lock.json"),
        "--reference", str(p4_dir / "roles.json"),
        "--seeds", "1", "2", "3", "4", "5", "6",
        "--output-name", "selected.json",
    )
    selected = read(sel_scratch / "selected.json")
    require(selected["reference_items"] == 720 and not selected["reference_mismatches"],
            "P4 selection replay mismatches")

    recognition = json.loads(invoke(p4_dir, "summarize.py"))
    invoke(p4_dir, "effects_replay.py", "--self-test")
    effects = json.loads(invoke(p4_dir, "verify_effects.py"))
    require(effects["status"] == "PASS" and effects["compared_numeric_values"] == 349,
            "P4 effects verification failed")
    require(effects["main_edits"] == 1720 and effects["counts"]["scores"] == 12480,
            "P4 edit/score counts mismatch")
    require(effects["main_answer_flips"] == [0, 0, 0], "Unexpected P4 answer flips")
    print("PASS P4: 720 choices, 12,480 score vectors, 1,720 edits, 349 reference values",
          flush=True)
    verify_tables(selected, recognition, root=ws)
    verify_diagnostics(root=ws)


def run_stage(name, fn, *args):
    start = time.perf_counter()
    result = fn(*args)
    print(f"  [{name}] {time.perf_counter() - start:.2f}s", flush=True)
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--archive",
        action="store_true",
        help="Run the full replay offline from a verified local cache.",
    )
    mode.add_argument(
        "--fetch-archive",
        action="store_true",
        help="Verify the pinned GitHub source ZIP (or --local-asset) and run the full replay.",
    )
    parser.add_argument(
        "--local-asset",
        type=Path,
        help="Local snapshot ZIP path for --fetch-archive (no network download).",
    )
    parser.add_argument(
        "--url",
        help="Override the GitHub ZIP URL for --fetch-archive. File checks still apply.",
    )
    parser.add_argument(
        "--cache-dir",
        "--cache-root",
        dest="cache_dir",
        type=Path,
        default=fetch_archive.DEFAULT_CACHE_DIR,
        help="Cache root. Entries use the first 16 digits of the member manifest SHA-256.",
    )
    parser.add_argument(
        "--only",
        choices=("manifest", "report", "tests", "hashes", "e5", "early", "p4"),
        help="Run only one verification stage.",
    )
    args = parser.parse_args(argv)

    if args.local_asset and not args.fetch_archive:
        parser.error("--local-asset requires --fetch-archive")
    if args.url and not args.fetch_archive:
        parser.error("--url requires --fetch-archive")

    archive_mode = args.archive or args.fetch_archive
    if args.only in ARCHIVE_ONLY_STAGES and not archive_mode:
        raise SystemExit(
            f"Stage '--only {args.only}' requires the archived snapshot. "
            f"Re-run with '--archive' (offline cache) or '--fetch-archive'."
        )

    started = time.perf_counter()

    if not archive_mode:
        if args.only in (None, "manifest"):
            run_stage("manifest", check_manifest_and_frozen, ROOT)
        if args.only in (None, "report"):
            run_stage("report", report_summary, ROOT)
        if args.only in (None, "tests"):
            run_stage("tests", tests, ROOT)
        print(f"Total elapsed: {time.perf_counter() - started:.2f}s", flush=True)
        print("All requested checks passed.")
        return

    # Full archive replay mode (strictly offline for --archive; fetch+verify for --fetch-archive).
    if args.fetch_archive:
        cached = run_stage(
            "fetch",
            fetch_archive.ensure_archive,
            args.local_asset,
            args.url,
            ROOT / "archive_manifest.json",
            args.cache_dir,
            ROOT,
            False,
            False,
        )
        manifest = fetch_archive.load_archive_manifest(ROOT / "archive_manifest.json")
    else:
        cached, manifest, _ = run_stage(
            "cache",
            fetch_archive.resolve_cached_archive,
            ROOT / "archive_manifest.json",
            args.cache_dir,
            ROOT,
        )

    if args.only in (None, "manifest"):
        run_stage("manifest", check_manifest_and_frozen, ROOT)

    with tempfile.TemporaryDirectory(prefix="sae-audit-ws-") as tmp:
        tmp_path = Path(tmp)
        workspace = tmp_path / "snapshot"
        scratch = tmp_path / "scratch"
        scratch.mkdir()
        run_stage("workspace", build_isolated_workspace, cached, workspace, manifest, ROOT)
        if args.only in (None, "hashes", "early", "p4"):
            run_stage("hashes", hashes, workspace)
        if args.only in (None, "report"):
            run_stage("report", report_full, workspace)
        if args.only in (None, "tests"):
            run_stage("tests", tests, ROOT)
        if args.only in (None, "e5"):
            run_stage("e5", baseline, workspace, scratch)
        if args.only in (None, "early"):
            run_stage("early", stages_1_to_3, workspace, scratch)
        if args.only in (None, "p4"):
            run_stage("p4", stage_4, workspace, scratch)

    print(f"Total elapsed: {time.perf_counter() - started:.2f}s", flush=True)
    print("All requested checks passed.")


if __name__ == "__main__":
    main()
