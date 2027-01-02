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
from unittest import mock
import warnings
import zipfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts import check_report, fetch_archive  # noqa: E402


def make_zip(path, entries, compression=zipfile.ZIP_DEFLATED):
    """Create a zip from list of (filename, data_bytes, external_attr_or_None)."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(path, "w") as zf:
            for name, data, attr in entries:
                info = zipfile.ZipInfo(filename=name, date_time=(2026, 12, 30, 0, 0, 0))
                if attr is not None:
                    info.external_attr = attr
                zf.writestr(info, data, compress_type=compression)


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

    def test_download_uses_full_commit_even_if_tag_changes(self):
        manifest = fetch_archive.load_archive_manifest()
        manifest["archive_tag"] = "other-tag"
        expected = f"https://github.com/{manifest['repository']}/archive"
        self.assertEqual(fetch_archive.archive_url(manifest),
                         f"{expected}/{manifest['source_commit']}.zip")

    def test_zip_layout_and_compression_do_not_change_verified_files(self):
        manifest = fetch_archive.load_archive_manifest()
        payload = b"file contents" * 10
        digest = hashlib.sha256(payload).hexdigest()
        member = {"path": "dir/a", "bytes": len(payload), "sha256": digest}
        index = {"members": [member], "total_bytes": len(payload)}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "source.zip"
            for i, (prefix, method) in enumerate([
                ("", zipfile.ZIP_STORED),
                ("repo-commit/", zipfile.ZIP_DEFLATED),
                ("repo-1.0-archive/", zipfile.ZIP_STORED),
            ]):
                entries = [(prefix + "dir/a", payload, None)]
                if prefix:
                    entries += [(prefix, b"", None), (prefix + "dir/", b"", None)]
                make_zip(src, entries, method)
                out = root / str(i)
                # The small fixture omits the six study-specific manifests.
                with mock.patch.object(fetch_archive, "verify_internal_manifests") as check:
                    fetch_archive.extract_verified_zip(src, out, manifest, index)
                    check.assert_called_once_with(out.resolve())
                self.assertEqual((out / "dir/a").read_bytes(), payload)
                fetch_archive.verify_marker(out, manifest)

    def test_zip_inventory_rejects_unsafe_and_unexpected_entries(self):
        regular = ("root/a", b"a", None)
        other = ("root/b", b"b", None)
        symlink = (stat.S_IFLNK | 0o777) << 16
        cases = {
            "symlink": [("root/a", b"a", symlink), other],
            "linked directory": [("root/", b"", symlink), regular, other],
            "duplicate": [regular, other, regular],
            "case collision": [regular, ("root/A", b"a", None)],
            "missing": [regular],
            "extra": [regular, other, ("root/c", b"c", None)],
            "wrong size": [regular, ("root/b", b"bb", None)],
            "split roots": [regular, ("else/b", b"b", None)],
            "traversal": [("../a", b"a", None), ("../b", b"b", None)],
            "unexpected directory": [regular, other, ("root/extra/", b"", None)],
            "directory traversal": [regular, other, ("../", b"", None)],
        }
        expected = {"a": {"bytes": 1}, "b": {"bytes": 1}}
        with tempfile.TemporaryDirectory() as tmp:
            src = Path(tmp) / "source.zip"
            for label, entries in cases.items():
                with self.subTest(label=label):
                    make_zip(src, entries)
                    with zipfile.ZipFile(src) as zf, self.assertRaises(ValueError):
                        fetch_archive.inspect_zip_members(zf, expected)

    def test_same_size_tamper_cannot_replace_cached_snapshot(self):
        manifest = fetch_archive.load_archive_manifest()
        member = {"path": "f", "bytes": 1, "sha256": hashlib.sha256(b"a").hexdigest()}
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            target = fetch_archive.cache_target_dir(root, manifest)
            target.mkdir()
            (target / "keep").write_bytes(b"original")
            src = root / "source.zip"
            make_zip(src, [("root/f", b"b", None)])
            index = {"members": [member], "total_bytes": 1}
            with mock.patch.object(fetch_archive, "load_member_manifest", return_value=index):
                with self.assertRaisesRegex(ValueError, "SHA-256 mismatch"):
                    fetch_archive.ensure_archive(local_asset=src, cache_dir=root, force=True)
            self.assertEqual((target / "keep").read_bytes(), b"original")
            self.assertFalse(list(root.glob(".s-*")))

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
        full_sha = manifest["member_manifest_sha256"]
        with tempfile.TemporaryDirectory() as tmp:
            cache_dir = Path(tmp) / ".archive"
            target = fetch_archive.cache_target_dir(cache_dir, manifest)
            self.assertEqual(target.name, full_sha[:16])
            target.mkdir(parents=True)
            marker_path = target / fetch_archive.VERIFIED_MARKER
            marker = fetch_archive.cache_marker(manifest)
            marker_path.write_text(json.dumps(marker), encoding="utf-8")
            fetch_archive.verify_marker(target, manifest)

            tampered = dict(marker, member_manifest_sha256=full_sha[:16] + "0" * 48)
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
