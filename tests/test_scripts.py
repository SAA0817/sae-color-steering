"""Unit tests for archive fetching, security checks, and verification scripts."""
import hashlib
import json
from pathlib import Path
import shutil
import stat
import subprocess
import sys
import tempfile
import unittest
import warnings
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import check_report, fetch_archive  # noqa: E402


def make_zip(path, entries):
    """Create a zip from list of (filename, data_bytes, external_attr_or_None)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            for name, data, attr in entries:
                info = zipfile.ZipInfo(filename=name, date_time=(2026, 12, 30, 0, 0, 0))
                if attr is not None:
                    info.external_attr = attr
                zf.writestr(info, data)


class FetchArchiveSecurityTests(unittest.TestCase):
    def test_validate_member_name_rejects_unsafe_paths(self):
        bad_names = [
            "",
            "/etc/passwd",
            "../escape.txt",
            "a/../../escape.txt",
            "a/./b.txt",
            "C:/windows/win.ini",
            "C:relative.txt",
            "dir\\file.txt",
            "null\x00byte.txt",
            "trailing/slash/",
        ]
        for bad in bad_names:
            with self.subTest(name=bad):
                with self.assertRaises(ValueError):
                    fetch_archive.validate_member_name(bad)

    def test_inspect_zip_rejects_symlink_duplicate_case_collision_and_excess_limits(self):
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)

            # Symlink mode
            sym_zip = tmp_dir / "sym.zip"
            make_zip(sym_zip, [("link.txt", b"target", (stat.S_IFLNK | 0o777) << 16)])
            with zipfile.ZipFile(sym_zip, "r") as zf:
                with self.assertRaises(ValueError):
                    fetch_archive.inspect_zip_members(zf, expected_count=1, max_total_bytes=1024)

            # Duplicate entry
            dup_zip = tmp_dir / "dup.zip"
            make_zip(dup_zip, [("a.txt", b"1", None), ("a.txt", b"2", None)])
            with zipfile.ZipFile(dup_zip, "r") as zf:
                with self.assertRaises(ValueError):
                    fetch_archive.inspect_zip_members(zf, expected_count=2, max_total_bytes=1024)

            # Windows case-insensitive collision
            case_zip = tmp_dir / "case.zip"
            make_zip(case_zip, [("File.txt", b"1", None), ("file.txt", b"2", None)])
            with zipfile.ZipFile(case_zip, "r") as zf:
                with self.assertRaises(ValueError):
                    fetch_archive.inspect_zip_members(zf, expected_count=2, max_total_bytes=1024)

            # Excess uncompressed size
            big_zip = tmp_dir / "big.zip"
            make_zip(big_zip, [("a.txt", b"x" * 100, None)])
            with zipfile.ZipFile(big_zip, "r") as zf:
                with self.assertRaises(ValueError):
                    fetch_archive.inspect_zip_members(zf, expected_count=1, max_total_bytes=50)

            # Member count mismatch
            with zipfile.ZipFile(big_zip, "r") as zf:
                with self.assertRaises(ValueError):
                    fetch_archive.inspect_zip_members(zf, expected_count=2, max_total_bytes=1024)

    def test_corrupted_archive_zip_rejected_before_extraction(self):
        manifest = fetch_archive.load_archive_manifest(ROOT / "archive_manifest.json")
        members = fetch_archive.load_member_manifest(manifest, repo_root=ROOT)
        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            bad_zip = tmp_dir / "corrupt.zip"
            make_zip(bad_zip, [("hello.txt", b"not the real archive", None)])
            staging = tmp_dir / "staging"
            with self.assertRaises(ValueError):
                fetch_archive.extract_verified_zip(bad_zip, staging, manifest, members)
            self.assertFalse(staging.exists())

    def test_cache_dir_uses_16_char_prefix_and_verifies_full_64_char_marker(self):
        manifest = fetch_archive.load_archive_manifest(ROOT / "archive_manifest.json")
        full_sha = manifest["assets"]["snapshot_zip"]["sha256"]
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / ".archive"
            target = fetch_archive.cache_target_dir(cache_dir, full_sha)
            self.assertEqual(target.name, full_sha[:16])
            target.mkdir(parents=True)
            fetch_archive.write_verified_marker(target, manifest)
            fetch_archive.verify_marker(target, manifest)

            marker_path = target / fetch_archive.VERIFIED_MARKER
            tampered = json.loads(marker_path.read_text(encoding="utf-8"))
            tampered["archive_sha256"] = "0" * 64
            marker_path.write_text(json.dumps(tampered), encoding="utf-8")
            with self.assertRaises(ValueError):
                fetch_archive.verify_marker(target, manifest)

    def test_cli_accepts_cache_root_alias_and_url_flag(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty_cache = Path(tmp) / "empty-archive"
            proc = subprocess.run(
                [sys.executable, "-B", str(ROOT / "scripts/verify.py"),
                 "--archive", "--cache-root", str(empty_cache)],
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8",
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("Verified archive cache not found", proc.stderr + proc.stdout)

            proc_url = subprocess.run(
                [sys.executable, "-B", str(ROOT / "scripts/verify.py"), "--url", "https://example"],
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8",
            )
            self.assertNotEqual(proc_url.returncode, 0)
            self.assertIn("--url requires --fetch-archive", proc_url.stderr)


class VerifyAndReportScriptTests(unittest.TestCase):
    def test_verify_archive_refuses_missing_cache_without_downloading(self):
        with tempfile.TemporaryDirectory() as tmp:
            empty_cache = Path(tmp) / "empty-archive"
            proc = subprocess.run(
                [sys.executable, "-B", str(ROOT / "scripts/verify.py"),
                 "--archive", "--cache-dir", str(empty_cache)],
                cwd=ROOT,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                encoding="utf-8",
            )
            self.assertNotEqual(proc.returncode, 0)
            self.assertIn("Verified archive cache not found", proc.stderr + proc.stdout)
            self.assertFalse(empty_cache.exists())

    def test_check_report_full_does_not_silently_downgrade(self):
        with tempfile.TemporaryDirectory() as tmp:
            with self.assertRaises(ValueError):
                check_report.check_full(Path(tmp))

    def test_summary_tamper_detection_fails_cleanly(self):
        with tempfile.TemporaryDirectory() as tmp:
            fake_root = Path(tmp)
            shutil.copytree(ROOT / "results", fake_root / "results")
            shutil.copytree(ROOT / "docs/report", fake_root / "docs/report")
            (fake_root / "research/baseline/frozen").mkdir(parents=True)
            shutil.copyfile(
                ROOT / "research/baseline/frozen/matching.json",
                fake_root / "research/baseline/frozen/matching.json",
            )
            # Passing copy first
            check_report.check_summary_only(fake_root)

            # Tamper worked example
            rec_path = fake_root / "results/p4_formal_yellow_009.json"
            data = json.loads(rec_path.read_bytes())
            data["conditions"][0]["scores"][0]["margin"] += 1.0
            rec_path.write_text(json.dumps(data), encoding="utf-8")
            with self.assertRaises(ValueError):
                check_report.check_summary_only(fake_root)

    def test_summary_only_writes_no_files(self):
        before = {
            p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT / "results").rglob("*")
            if p.is_file()
        }
        proc = subprocess.run(
            [sys.executable, "-B", str(ROOT / "scripts/check_report.py"),
             "--summary-only", "--quiet"],
            cwd=ROOT,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            encoding="utf-8",
            check=True,
        )
        self.assertIn("PASS revised report (summary-only)", proc.stdout)
        after = {
            p.relative_to(ROOT).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (ROOT / "results").rglob("*")
            if p.is_file()
        }
        self.assertEqual(before, after)


if __name__ == "__main__":
    unittest.main()
