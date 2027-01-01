"""Run the saved-data checks without cloud services or model weights."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time

if not __debug__ or os.environ.get("PYTHONOPTIMIZE", "") not in ("", "0"):
    raise SystemExit("Use regular Python without -O or PYTHONOPTIMIZE.")

ROOT = Path(__file__).resolve().parents[1]
FINAL = ROOT / "SAE-Final"
P4 = FINAL / "04_Replay"
RESULTS = FINAL / "03_Results"
ENV = dict(os.environ, PYTHONUTF8="1", PYTHONDONTWRITEBYTECODE="1",
           OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1")


def read(path):
    return json.loads(path.read_bytes())


def hashes():
    seen = set()
    for line in (FINAL / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines():
        digest, rel = line.split("  ", 1)
        path = FINAL / rel
        if rel in seen or path.is_symlink() or FINAL not in path.resolve().parents:
            raise ValueError(f"Unexpected manifest path: {rel}")
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"Hash mismatch: {rel}")
        seen.add(rel)
    assert len(seen) == 176
    print(f"PASS final package: {len(seen)} files", flush=True)


def invoke(cwd, *args):
    result = subprocess.run([sys.executable, "-B", *args], cwd=cwd, env=ENV,
                            stdout=subprocess.PIPE, encoding="utf-8", check=True)
    return result.stdout


def report():
    print(invoke(ROOT, "scripts/check_report.py", "--quiet").strip(), flush=True)


def tests():
    total = 0
    for folder, minimum in [("baseline/tests", 34), ("p1_p2", 67),
                            ("p1_p2/analysis_tests", 28), ("p3", 38), ("p4", 6)]:
        path = ROOT / "research" / folder
        code = ("import unittest,sys; suite=unittest.defaultTestLoader.discover('.'); "
                "res=unittest.TextTestRunner(verbosity=0).run(suite); "
                "print(res.testsRun); sys.exit(0 if res.wasSuccessful() and not res.skipped else 1)")
        count = int(invoke(path, "-c", code).strip().splitlines()[-1])
        if count < minimum:
            raise ValueError(f"Missing tests in {folder}")
        total += count
    print(f"PASS research tests: {total}", flush=True)


def baseline(temp):
    """Reproduce the pre-P1 E5 tables from all 21 original shards."""
    import math

    folder = ROOT / "research/baseline"
    matching = folder / "frozen/matching.json"
    digest = hashlib.sha256(matching.read_bytes()).hexdigest()
    assert digest == "9f637df937e188e3c2d05e59c3fc8f9abc2a955eb432065f564891f4de9dee13"
    files = list((folder / "shards").rglob("*.json"))
    assert len(files) == 21 and all(read(path)["matching_sha256"] == digest for path in files)
    invoke(folder, "scripts/analyze_e5.py", "shards", "--out", temp / "e5")
    expected = read(folder / "reports/e5_results/results.json")
    actual = read(temp / "e5/results.json")

    def compare(a, b):
        if isinstance(b, dict):
            assert a.keys() == b.keys()
            for k in b:
                compare(a[k], b[k])
        elif isinstance(b, list):
            assert len(a) == len(b)
            for x, y in zip(a, b):
                compare(x, y)
        elif isinstance(b, float):
            assert math.isclose(a, b, abs_tol=1e-10, rel_tol=1e-10), (a, b)
        else:
            assert a == b, (a, b)

    compare(actual, expected)
    print("PASS initial evaluation: 21 E5 shards and 24 color/edit/magnitude cells", flush=True)


def stages_1_to_3(temp):
    import numpy as np

    def equal(x, y):
        np.testing.assert_allclose(x, y, rtol=0, atol=1e-10)

    replay = ROOT / "replay"
    values = json.loads(invoke(replay / "p1_p2", "recalculate.py"))
    p1 = read(RESULTS / "P1/p1_results.json")
    res = read(RESULTS / "P1/p1_reselection_verified.json")["overall"]
    var = read(RESULTS / "P1/p1_full_results.json")["equal_color_variance_average"]
    p2 = read(RESULTS / "P2/p2_results.json")
    ctl = read(RESULTS / "P2/p2_equal_results.json")["overall"]
    for name, target in (("G1", p1["overall_G1"]), ("G2", p2["overall_G2"]),
                         ("equal_G2", ctl["equal_G2"]), ("full_minus_equal_G2", ctl["full_minus_equal_G2"])):
        for key in ("estimate", "ci97_5"):
            equal(values[name][key], target[key])
    for key in ("A", "D"):
        equal(values["overall_reselection"][key], res[key]["estimate"])
    for key in ("sqrt_V_pick", "sqrt_V_dict"):
        equal(values["overall_reselection"][key], var[key])
    print("PASS P1/P2: forced replacement, empirical reselection, full and equal-count masks", flush=True)

    # Reuse the byte-identical S1-S3 inputs in P4 without storing a second copy.
    stage = temp / "p3_selection"
    shutil.copytree(replay / "p3_selection", stage)
    for panel in ("V1", "V2", "V3", "V4"):
        (stage / "data" / panel).mkdir(parents=True)
        for seed in range(1, 4):
            rel = Path(panel) / f"seed{seed}.npz"
            shutil.copyfile(P4 / "validation" / rel, stage / "data" / rel)
    invoke(stage, "replay.py", "--output", temp / "ranking")
    ranking = read(temp / "ranking/replayed.json")
    assert ranking["choices"] == 360 and ranking["transfer_comparisons"] == 1080
    invoke(replay / "p3_effects", "recalculate.py", "--output", temp / "effects")
    stats = read(temp / "effects/recalculated.json")
    reference = read(RESULTS / "P3/P3_results.json")
    for metric in ("W", "B", "mean_effect"):
        for key in ("point", "interval_97_5"):
            equal(stats["main"][metric][key], reference["main"][metric][key])
    print("PASS P3: 360 choices, 1,080 transfer AUROCs and five-rule effect summaries", flush=True)


def stage_4(temp):
    try:
        from scripts.check_tables import verify
        from scripts.check_diagnostics import verify as verify_diagnostics
    except ModuleNotFoundError:
        from check_tables import verify
        from check_diagnostics import verify as verify_diagnostics
    print(invoke(P4, "check_hashes.py").strip(), flush=True)
    # The original program writes next to its script and refuses to overwrite.
    shutil.copyfile(P4 / "selection_replay.py", temp / "selection_replay.py")
    invoke(temp, "selection_replay.py", "--data", P4 / "validation", "--lock", P4 / "lock.json",
           "--reference", P4 / "roles.json", "--seeds", "1", "2", "3", "4", "5", "6",
           "--output-name", "selected.json")
    selected = read(temp / "selected.json")
    assert selected["reference_items"] == 720 and not selected["reference_mismatches"]
    recognition = json.loads(invoke(P4, "summarize.py"))
    invoke(P4, "effects_replay.py", "--self-test")
    effects = json.loads(invoke(P4, "verify_effects.py"))
    assert effects["status"] == "PASS" and effects["compared_numeric_values"] == 349
    assert effects["main_edits"] == 1720 and effects["counts"]["scores"] == 12480
    assert effects["main_answer_flips"] == [0, 0, 0]
    print("PASS P4: 720 choices, 12,480 score vectors, 1,720 edits, 349 reference values", flush=True)
    verify(selected, recognition)
    verify_diagnostics()


def run_stage(name, fn, *args):
    start = time.perf_counter()
    fn(*args)
    print(f"  [{name}] {time.perf_counter() - start:.2f}s", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--only", choices=("hashes", "report", "tests", "e5", "early", "p4"))
    args = parser.parse_args()
    started = time.perf_counter()
    if args.only in (None, "hashes", "early", "p4"):
        run_stage("hashes", hashes)
    if args.only in (None, "report"):
        run_stage("report", report)
    if args.only in (None, "tests"):
        run_stage("tests", tests)
    with tempfile.TemporaryDirectory(prefix="sae-audit-") as tmp:
        if args.only in (None, "e5"):
            run_stage("e5", baseline, Path(tmp))
        if args.only in (None, "early"):
            run_stage("early", stages_1_to_3, Path(tmp))
        if args.only in (None, "p4"):
            run_stage("p4", stage_4, Path(tmp))
    print(f"Total elapsed: {time.perf_counter() - started:.2f}s", flush=True)
    print("All requested checks passed.")


if __name__ == "__main__":
    main()
