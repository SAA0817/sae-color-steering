"""Verify and cache the GitHub source ZIP for the pinned commit using only the stdlib."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import re
import shutil
import stat
import tempfile
import urllib.request
import zipfile

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = ROOT / "archive_manifest.json"
DEFAULT_CACHE_DIR = ROOT / ".archive"
VERIFIED_MARKER = ".verified.json"
CACHE_KEY_LEN = 16
ZIP_OVERHEAD = 1024 * 1024  # Allow for ZIP headers even when files are stored uncompressed.


def require(condition, message):
    if not condition:
        raise ValueError(message)


def win_path(path):
    """Return a Windows extended-length (\\\\?\\) Path on nt to avoid MAX_PATH (260) failures."""
    resolved = Path(path).resolve()
    if os.name != "nt":
        return resolved
    raw = str(resolved)
    if raw.startswith("\\\\?\\"):
        return resolved
    if raw.startswith("\\\\"):
        return Path("\\\\?\\UNC\\" + raw.lstrip("\\"))
    return Path("\\\\?\\" + raw)


def cache_target_dir(cache_dir, manifest):
    return Path(cache_dir) / manifest["member_manifest_sha256"][:CACHE_KEY_LEN]


def archive_url(manifest):
    return f"https://github.com/{manifest['repository']}/archive/{manifest['source_commit']}.zip"


def sha256_file(path):
    digest = hashlib.sha256()
    with win_path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_sha256(value):
    return isinstance(value, str) and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def load_archive_manifest(manifest_path=DEFAULT_MANIFEST):
    manifest_path = Path(manifest_path)
    require(win_path(manifest_path).is_file(), f"Missing archive manifest: {manifest_path}")
    manifest = json.loads(win_path(manifest_path).read_bytes().decode("utf-8"))
    require(manifest.get("schema_version") == 2, "Unsupported archive_manifest schema_version")
    repo = manifest.get("repository")
    commit = manifest.get("source_commit")
    require(isinstance(repo, str) and re.fullmatch(r"[\w-]+/[\w.-]+", repo, re.ASCII),
            "Invalid GitHub repository")
    require(isinstance(commit, str) and re.fullmatch(r"[0-9a-f]{40}", commit),
            "Invalid source_commit in archive_manifest.json")
    require(is_sha256(manifest.get("member_manifest_sha256")), "Invalid member_manifest_sha256")
    return manifest


def load_member_manifest(manifest, repo_root=ROOT):
    rel = manifest.get("member_manifest_path")
    path = Path(repo_root).joinpath(*validate_member_name(rel))
    raw = win_path(path).read_bytes()
    require(hashlib.sha256(raw).hexdigest() == manifest["member_manifest_sha256"],
            "Member manifest SHA-256 mismatch")
    data = json.loads(raw)
    require(data.get("schema_version") == 1, "Unsupported member_manifest schema_version")
    require(data.get("source_commit") == manifest["source_commit"],
            "member_manifest source_commit mismatch")
    members = data.get("members")
    require(isinstance(members, list) and members and len(members) == data.get("member_count"),
            "member_manifest count mismatch")
    seen = set()
    for entry in members:
        name = entry["path"]
        validate_member_name(name)
        require(name.casefold() not in seen, f"Duplicate indexed path: {name}")
        seen.add(name.casefold())
        require(is_sha256(entry["sha256"]) and type(entry["bytes"]) is int and entry["bytes"] >= 0,
                f"Invalid file metadata: {name}")
    require(sum(m["bytes"] for m in members) == data.get("total_bytes"),
            "member_manifest total_bytes mismatch")
    return data


def validate_member_name(name):
    require(isinstance(name, str) and bool(name), "Empty archive member name")
    require("\x00" not in name, f"Null byte in archive member name: {name!r}")
    require("\\" not in name, f"Backslash in archive member name: {name!r}")
    require(not name.startswith("/"), f"Absolute path in archive: {name!r}")
    require(not name.endswith("/"), f"Unexpected directory entry: {name!r}")
    win = PureWindowsPath(name)
    require(not win.drive and not win.is_absolute(), f"Drive or absolute path in archive: {name!r}")
    raw_parts = name.split("/")
    require(bool(raw_parts), f"Invalid empty path parts: {name!r}")
    for part in raw_parts:
        require(part not in ("", ".", ".."), f"Unsafe path component in archive: {name!r}")
        require(":" not in part, f"Drive-relative or colon component in archive: {name!r}")
    posix = PurePosixPath(name)
    require(not posix.is_absolute(), f"Absolute POSIX path in archive: {name!r}")
    parts = posix.parts
    require(tuple(raw_parts) == parts, f"Non-canonical path in archive: {name!r}")
    require(name != VERIFIED_MARKER, f"Reserved marker filename in archive: {name!r}")
    return parts


def inspect_zip_members(zf, expected):
    """Match the indexed files directly or beneath one common GitHub directory."""
    files, directories, seen = {}, set(), set()
    for info in zf.infolist():
        require(info.orig_filename == info.filename, "Non-canonical ZIP filename")
        name = info.filename.removesuffix("/")
        validate_member_name(name)
        require(name.casefold() not in seen, f"Duplicate or case-colliding ZIP path: {name}")
        seen.add(name.casefold())
        mode = stat.S_IFMT(info.external_attr >> 16)
        if info.is_dir():
            require(mode in (0, stat.S_IFDIR) and info.file_size == 0,
                    f"Invalid ZIP directory: {name}")
            directories.add(name)
        else:
            require(mode in (0, stat.S_IFREG), f"Non-regular ZIP member: {name}")
            files[name] = info

    require(0 < len(files) == len(expected), "Archive member count mismatch")
    prefix = ""
    if files.keys() != expected.keys():
        prefix = next(iter(files)).split("/", 1)[0] + "/"
    require(files.keys() == {prefix + name for name in expected}, "Archive member set mismatch")
    parents = {str(p) for name in files for p in PurePosixPath(name).parents}
    require(directories <= parents, "Unexpected archive directory")

    by_path = {name: files[prefix + name] for name in expected}
    for name, info in by_path.items():
        require(info.file_size == expected[name]["bytes"], f"Archive member size mismatch: {name}")
    return by_path


def verify_internal_manifests(snapshot_root):
    root = Path(snapshot_root).resolve()

    def checked_path(base, rel):
        target = (base / rel).resolve()
        require(base.resolve() in target.parents or target == base.resolve(),
                f"Manifest path escapes root: {rel}")
        wt = win_path(target)
        require(wt.is_file() and not wt.is_symlink(), f"Missing manifest file: {rel}")
        return target

    # 1. SAE-Final/SHA256SUMS.txt (176 files)
    sae_root = root / "SAE-Final"
    sae_lines = win_path(sae_root / "SHA256SUMS.txt").read_text(encoding="utf-8").splitlines()
    require(
        len(sae_lines) == 176,
        f"Expected 176 entries in SAE-Final/SHA256SUMS.txt, got {len(sae_lines)}",
    )
    for line in sae_lines:
        digest, rel = line.split("  ", 1)
        require(sha256_file(checked_path(sae_root, rel)) == digest,
                f"SAE-Final hash mismatch: {rel}")

    # 2. SAE-Final/04_Replay/SHA256SUMS.json (161 files)
    p4_root = sae_root / "04_Replay"
    p4_sums = json.loads(win_path(p4_root / "SHA256SUMS.json").read_bytes().decode("utf-8"))
    require(
        len(p4_sums) == 161,
        f"Expected 161 entries in 04_Replay/SHA256SUMS.json, got {len(p4_sums)}",
    )
    for rel, digest in p4_sums.items():
        require(sha256_file(checked_path(p4_root, rel)) == digest,
                f"04_Replay hash mismatch: {rel}")

    # 3. replay/p1_p2/SHA256SUMS.json
    r12 = root / "replay/p1_p2"
    r12_sums = json.loads(win_path(r12 / "SHA256SUMS.json").read_bytes().decode("utf-8"))
    for rel, digest in r12_sums.items():
        require(sha256_file(checked_path(r12, rel)) == digest,
                f"replay/p1_p2 hash mismatch: {rel}")

    # 4. replay/p3_effects/SHA256SUMS.json
    r3e = root / "replay/p3_effects"
    r3e_sums = json.loads(win_path(r3e / "SHA256SUMS.json").read_bytes().decode("utf-8"))["files"]
    for rel, digest in r3e_sums.items():
        require(sha256_file(checked_path(r3e, rel)) == digest,
                f"replay/p3_effects hash mismatch: {rel}")

    # 5. replay/p3_selection/SHA256SUMS.json (with V1..V4/seed1..3.npz mapping)
    r3s = root / "replay/p3_selection"
    r3s_sums = json.loads(win_path(r3s / "SHA256SUMS.json").read_bytes().decode("utf-8"))["files"]
    for rel, digest in r3s_sums.items():
        if rel.startswith("data/"):
            target = checked_path(p4_root / "validation", rel[len("data/"):])
        else:
            target = checked_path(r3s, rel)
        require(sha256_file(target) == digest, f"replay/p3_selection hash mismatch: {rel}")

    # 6. SAE-Final/04_Replay/formal_lock.json
    formal_lock = json.loads(win_path(p4_root / "formal_lock.json").read_bytes().decode("utf-8"))
    formal_manifest_sha = sha256_file(checked_path(p4_root, "formal_manifest.json"))
    require(
        formal_manifest_sha == formal_lock["manifest_sha256"],
        "formal_lock manifest_sha256 mismatch",
    )
    require(sha256_file(checked_path(p4_root, "formal_plan.json")) == formal_lock["plan_sha256"],
            "formal_lock plan_sha256 mismatch")
    record_hashes = formal_lock["record_sha256"]
    require(len(record_hashes) == 120, f"Expected 120 formal records, got {len(record_hashes)}")
    for gid, digest in record_hashes.items():
        require(sha256_file(checked_path(p4_root / "formal", f"{gid}.json")) == digest,
                f"formal_lock record hash mismatch: {gid}")


def cache_marker(manifest):
    return {
        "schema_version": 2,
        "source_commit": manifest["source_commit"],
        "member_manifest_sha256": manifest["member_manifest_sha256"],
    }


def verify_marker(snapshot_root, manifest):
    marker_path = win_path(Path(snapshot_root) / VERIFIED_MARKER)
    require(marker_path.is_file(), f"Missing cache verification marker: {VERIFIED_MARKER}")
    require(json.loads(marker_path.read_bytes()) == cache_marker(manifest),
            "Cache marker does not match the pinned commit and member manifest")


def verify_extracted_tree(snapshot_root, member_manifest, manifest=None):
    root = Path(snapshot_root).resolve()
    wroot = win_path(root)
    require(wroot.is_dir(), f"Archive cache directory missing: {root}")
    if manifest is not None:
        verify_marker(root, manifest)
    expected_by_path = {m["path"]: (m["bytes"], m["sha256"]) for m in member_manifest["members"]}
    actual_files = sorted(
        p.relative_to(wroot).as_posix()
        for p in wroot.rglob("*")
        if p.is_file() and p.relative_to(wroot).as_posix() != VERIFIED_MARKER
    )
    require(
        len(actual_files) == len(expected_by_path) and set(actual_files) == set(expected_by_path),
        f"Archive file inventory mismatch: found {len(actual_files)}, "
        f"expected {len(expected_by_path)}",
    )
    for rel, (expected_size, expected_sha) in expected_by_path.items():
        target = wroot / rel
        require(target.is_file() and not target.is_symlink(), f"Invalid cached member: {rel}")
        require(target.stat().st_size == expected_size, f"Cached size mismatch: {rel}")
        require(sha256_file(root / rel) == expected_sha, f"Cached SHA-256 mismatch: {rel}")
    verify_internal_manifests(root)


def extract_verified_zip(zip_path, staging_root, manifest, member_manifest):
    expected = {m["path"]: m for m in member_manifest["members"]}
    wzip = win_path(zip_path)
    require(wzip.is_file(), f"Archive ZIP not found: {zip_path}")
    require(wzip.stat().st_size <= member_manifest["total_bytes"] + ZIP_OVERHEAD,
            "Archive ZIP exceeds size limit")
    root = Path(staging_root).resolve()
    with zipfile.ZipFile(wzip) as zf:
        files = inspect_zip_members(zf, expected)
        win_path(root).mkdir(parents=True, exist_ok=True)
        require(not any(win_path(root).iterdir()), "Staging directory must be empty")
        for name, info in files.items():
            # Only the pinned index supplies destination paths. Read to EOF for the ZIP CRC.
            dest = root.joinpath(*validate_member_name(name))
            require(root in dest.resolve().parents, f"Extracted path escapes staging root: {name}")
            wdest = win_path(dest)
            wdest.parent.mkdir(parents=True, exist_ok=True)
            digest = hashlib.sha256()
            written = 0
            with zf.open(info) as src, wdest.open("xb") as dst:
                for chunk in iter(lambda: src.read(1024 * 1024), b""):
                    written += len(chunk)
                    require(written <= info.file_size, f"Decompressed size exceeded for {name}")
                    digest.update(chunk)
                    dst.write(chunk)
            require(written == expected[name]["bytes"], f"Extracted size mismatch: {name}")
            require(digest.hexdigest() == expected[name]["sha256"],
                    f"Extracted SHA-256 mismatch: {name}")

    verify_internal_manifests(root)
    win_path(root / VERIFIED_MARKER).write_text(
        json.dumps(cache_marker(manifest), indent=2) + "\n", encoding="utf-8"
    )


def download_to_file(url, dest_path, max_bytes):
    req = urllib.request.Request(url, headers={"User-Agent": "sae-color-steering-fetch/1.0"})
    written = 0
    with urllib.request.urlopen(req, timeout=120) as resp, win_path(dest_path).open("xb") as out:
        for chunk in iter(lambda: resp.read(1024 * 1024), b""):
            written += len(chunk)
            require(written <= max_bytes, f"Download exceeds {max_bytes} bytes")
            out.write(chunk)


def resolve_cached_archive(manifest_path=DEFAULT_MANIFEST, cache_dir=DEFAULT_CACHE_DIR,
                           repo_root=ROOT):
    manifest = load_archive_manifest(manifest_path)
    member_manifest = load_member_manifest(manifest, repo_root=repo_root)
    target = cache_target_dir(cache_dir, manifest)
    require(win_path(target).is_dir(),
            f"Verified archive cache not found at {target}. "
            f"Run `python -B scripts/fetch_archive.py` (or pass `--local-asset <zip>`).")
    verify_extracted_tree(target, member_manifest, manifest=manifest)
    return target, manifest, member_manifest


def ensure_archive(local_asset=None, url=None, manifest_path=DEFAULT_MANIFEST,
                   cache_dir=DEFAULT_CACHE_DIR, repo_root=ROOT, force=False, quiet=False):
    manifest = load_archive_manifest(manifest_path)
    member_manifest = load_member_manifest(manifest, repo_root=repo_root)
    cache_root = Path(cache_dir)
    win_path(cache_root).mkdir(parents=True, exist_ok=True)
    target = cache_target_dir(cache_root, manifest)

    if win_path(target).is_dir() and not force:
        verify_extracted_tree(target, member_manifest, manifest=manifest)
        if not quiet:
            print(f"PASS archive cache already verified: {target}", flush=True)
        return target

    staging_parent = Path(tempfile.mkdtemp(prefix=".s-", dir=cache_root))
    try:
        if local_asset is not None:
            zip_source = Path(local_asset)
        else:
            zip_source = staging_parent / "source.zip"
            download_to_file(url or archive_url(manifest), zip_source,
                             member_manifest["total_bytes"] + ZIP_OVERHEAD)
        extracted = staging_parent / "snap"
        extract_verified_zip(zip_source, extracted, manifest, member_manifest)
        if win_path(target).exists():
            backup = staging_parent / "old"
            os.replace(win_path(target), win_path(backup))
        os.replace(win_path(extracted), win_path(target))
    finally:
        shutil.rmtree(win_path(staging_parent), ignore_errors=True)

    if not quiet:
        count = member_manifest["member_count"]
        print(f"PASS archive verified and cached: {target} ({count} files)", flush=True)
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-asset", type=Path,
                        help="Path to a local snapshot ZIP (offline verification, no download).")
    parser.add_argument("--url", help="Override the GitHub ZIP URL with a mirror.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST,
                        help="Path to archive_manifest.json.")
    parser.add_argument(
        "--cache-dir",
        "--cache-root",
        dest="cache_dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Cache root. Entries use the first 16 digits of the member manifest SHA-256.",
    )
    parser.add_argument("--force", action="store_true",
                        help="Re-extract and replace an existing cached archive.")
    parser.add_argument("-q", "--quiet", action="store_true",
                        help="Suppress the PASS summary line on success.")
    args = parser.parse_args(argv)
    ensure_archive(
        local_asset=args.local_asset,
        url=args.url,
        manifest_path=args.manifest,
        cache_dir=args.cache_dir,
        force=args.force,
        quiet=args.quiet,
    )


if __name__ == "__main__":
    main()
