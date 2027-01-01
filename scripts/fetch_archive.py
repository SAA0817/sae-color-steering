"""Download, verify, and cache the full v1.0-archive snapshot using Python stdlib only."""
import argparse
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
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
HEX_CHARS = set("0123456789abcdef")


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


def cache_target_dir(cache_dir, archive_sha256):
    return Path(cache_dir) / archive_sha256[:CACHE_KEY_LEN]


def sha256_file(path):
    digest = hashlib.sha256()
    with win_path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def is_sha256(value):
    return isinstance(value, str) and len(value) == 64 and set(value) <= HEX_CHARS


def load_archive_manifest(manifest_path=DEFAULT_MANIFEST):
    manifest_path = Path(manifest_path)
    require(win_path(manifest_path).is_file(), f"Missing archive manifest: {manifest_path}")
    manifest = json.loads(win_path(manifest_path).read_bytes().decode("utf-8"))
    require(manifest.get("schema_version") == 1, "Unsupported archive_manifest schema_version")
    commit = manifest.get("source_commit")
    require(
        isinstance(commit, str) and len(commit) == 40 and set(commit) <= HEX_CHARS,
        "Invalid source_commit in archive_manifest.json",
    )
    snap = manifest.get("assets", {}).get("snapshot_zip")
    require(isinstance(snap, dict), "Missing assets.snapshot_zip in archive_manifest.json")
    require(is_sha256(snap.get("sha256")), "Invalid snapshot_zip sha256")
    require(isinstance(snap.get("bytes"), int) and snap["bytes"] > 0, "Invalid snapshot_zip bytes")
    require(isinstance(snap.get("member_count"), int) and snap["member_count"] > 0,
            "Invalid snapshot_zip member_count")
    require(isinstance(snap.get("total_uncompressed_bytes"), int)
            and snap["total_uncompressed_bytes"] > 0,
            "Invalid snapshot_zip total_uncompressed_bytes")
    require(is_sha256(snap.get("member_manifest_sha256")), "Invalid member_manifest_sha256")
    return manifest


def load_member_manifest(manifest, repo_root=ROOT):
    rel = manifest.get("member_manifest_path")
    require(isinstance(rel, str) and rel, "Missing member_manifest_path in archive_manifest.json")
    path = Path(repo_root) / rel
    require(win_path(path).is_file(), f"Missing member manifest: {path}")
    expected = manifest["assets"]["snapshot_zip"]["member_manifest_sha256"]
    actual = sha256_file(path)
    require(actual == expected, f"Member manifest SHA-256 mismatch: {actual} != {expected}")
    data = json.loads(win_path(path).read_bytes().decode("utf-8"))
    snap = manifest["assets"]["snapshot_zip"]
    require(data.get("schema_version") == 1, "Unsupported member_manifest schema_version")
    require(data.get("source_commit") == manifest["source_commit"],
            "member_manifest source_commit mismatch")
    members = data.get("members")
    require(isinstance(members, list) and len(members) == snap["member_count"],
            "member_manifest count mismatch")
    require(data.get("total_bytes") == snap["total_uncompressed_bytes"],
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


def inspect_zip_members(zf, expected_count, max_total_bytes):
    infos = zf.infolist()
    file_infos = []
    seen_exact = set()
    seen_lower = set()
    total_size = 0
    for info in infos:
        mode = info.external_attr >> 16
        file_type = stat.S_IFMT(mode)
        require(not stat.S_ISLNK(mode), f"Symlink rejected in archive: {info.filename!r}")
        if info.is_dir():
            require(False, f"Directory entry rejected in archive: {info.filename!r}")
        require(file_type in (0, stat.S_IFREG),
                f"Non-regular file mode {oct(mode)} in archive: {info.filename!r}")
        validate_member_name(info.filename)
        require(info.filename not in seen_exact, f"Duplicate archive entry: {info.filename!r}")
        lowered = info.filename.lower()
        require(lowered not in seen_lower,
                f"Case-insensitive collision in archive: {info.filename!r}")
        seen_exact.add(info.filename)
        seen_lower.add(lowered)
        require(info.file_size >= 0, f"Negative member size: {info.filename!r}")
        total_size += info.file_size
        require(total_size <= max_total_bytes,
                f"Archive uncompressed size exceeds limit ({total_size} > {max_total_bytes})")
        file_infos.append(info)
    require(len(file_infos) == expected_count,
            f"Archive member count mismatch: {len(file_infos)} != {expected_count}")
    return file_infos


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


def write_verified_marker(snapshot_root, manifest):
    snap = manifest["assets"]["snapshot_zip"]
    marker = {
        "schema_version": 1,
        "archive_sha256": snap["sha256"],
        "source_commit": manifest["source_commit"],
        "member_count": snap["member_count"],
        "member_manifest_sha256": snap["member_manifest_sha256"],
    }
    win_path(Path(snapshot_root) / VERIFIED_MARKER).write_text(
        json.dumps(marker, indent=2) + "\n", encoding="utf-8"
    )


def verify_marker(snapshot_root, manifest):
    marker_path = win_path(Path(snapshot_root) / VERIFIED_MARKER)
    require(marker_path.is_file(), f"Missing cache verification marker: {VERIFIED_MARKER}")
    marker = json.loads(marker_path.read_bytes().decode("utf-8"))
    snap = manifest["assets"]["snapshot_zip"]
    require(marker.get("archive_sha256") == snap["sha256"],
            "Cache .verified.json full archive_sha256 mismatch")
    require(marker.get("source_commit") == manifest["source_commit"],
            "Cache .verified.json source_commit mismatch")
    require(marker.get("member_count") == snap["member_count"],
            "Cache .verified.json member_count mismatch")
    require(marker.get("member_manifest_sha256") == snap["member_manifest_sha256"],
            "Cache .verified.json member_manifest_sha256 mismatch")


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
        target = win_path(root / rel)
        require(target.is_file() and not target.is_symlink(), f"Invalid cached member: {rel}")
        require(target.stat().st_size == expected_size, f"Cached size mismatch: {rel}")
        require(sha256_file(root / rel) == expected_sha, f"Cached SHA-256 mismatch: {rel}")
    verify_internal_manifests(root)


def extract_verified_zip(zip_path, staging_root, manifest, member_manifest):
    snap = manifest["assets"]["snapshot_zip"]
    zip_path = Path(zip_path)
    wzip = win_path(zip_path)
    require(wzip.is_file(), f"Archive ZIP not found: {zip_path}")
    actual_size = wzip.stat().st_size
    require(actual_size == snap["bytes"],
            f"Archive ZIP size mismatch: {actual_size} != {snap['bytes']}")
    actual_sha = sha256_file(zip_path)
    require(actual_sha == snap["sha256"],
            f"Archive ZIP SHA-256 mismatch: {actual_sha} != {snap['sha256']}")

    expected_by_path = {m["path"]: (m["bytes"], m["sha256"]) for m in member_manifest["members"]}
    staging_resolved = Path(staging_root).resolve()
    wstaging = win_path(staging_resolved)
    wstaging.mkdir(parents=True, exist_ok=True)
    require(not any(wstaging.iterdir()), "Staging directory must be empty")

    with zipfile.ZipFile(wzip, "r") as zf:
        require(zf.testzip() is None, "Archive ZIP CRC check failed")
        infos = inspect_zip_members(zf, snap["member_count"], snap["total_uncompressed_bytes"])
        require({info.filename for info in infos} == set(expected_by_path),
                "Archive member set does not match member_manifest.json")
        for info in infos:
            parts = validate_member_name(info.filename)
            dest = staging_resolved.joinpath(*parts)
            require(staging_resolved in dest.resolve().parents,
                    f"Extracted path escapes staging root: {info.filename}")
            wdest = win_path(dest)
            wdest.parent.mkdir(parents=True, exist_ok=True)
            expected_size, expected_sha = expected_by_path[info.filename]
            hasher = hashlib.sha256()
            written = 0
            with zf.open(info, "r") as src, wdest.open("wb") as dst:
                for chunk in iter(lambda: src.read(1024 * 1024), b""):
                    written += len(chunk)
                    require(written <= expected_size,
                            f"Decompressed size exceeded manifest for {info.filename}")
                    hasher.update(chunk)
                    dst.write(chunk)
            require(written == expected_size, f"Extracted size mismatch: {info.filename}")
            require(
                hasher.hexdigest() == expected_sha,
                f"Extracted SHA-256 mismatch: {info.filename}",
            )

    verify_internal_manifests(staging_resolved)
    write_verified_marker(staging_resolved, manifest)


def download_to_file(url, dest_path, expected_bytes):
    req = urllib.request.Request(url, headers={"User-Agent": "sae-color-steering-fetch/1.0"})
    written = 0
    with urllib.request.urlopen(req, timeout=120) as resp, win_path(dest_path).open("wb") as out:
        for chunk in iter(lambda: resp.read(1024 * 1024), b""):
            written += len(chunk)
            require(written <= expected_bytes,
                    f"Downloaded payload exceeds expected size ({written} > {expected_bytes})")
            out.write(chunk)
    require(written == expected_bytes,
            f"Downloaded size mismatch: {written} != {expected_bytes}")


def resolve_cached_archive(manifest_path=DEFAULT_MANIFEST, cache_dir=DEFAULT_CACHE_DIR,
                           repo_root=ROOT):
    manifest = load_archive_manifest(manifest_path)
    member_manifest = load_member_manifest(manifest, repo_root=repo_root)
    target = cache_target_dir(cache_dir, manifest["assets"]["snapshot_zip"]["sha256"])
    require(win_path(target).is_dir(),
            f"Verified archive cache not found at {target}. "
            f"Run `python -B scripts/fetch_archive.py` (or pass `--local-asset <zip>`).")
    verify_extracted_tree(target, member_manifest, manifest=manifest)
    return target, manifest, member_manifest


def ensure_archive(local_asset=None, url=None, manifest_path=DEFAULT_MANIFEST,
                   cache_dir=DEFAULT_CACHE_DIR, repo_root=ROOT, force=False, quiet=False):
    manifest = load_archive_manifest(manifest_path)
    member_manifest = load_member_manifest(manifest, repo_root=repo_root)
    snap = manifest["assets"]["snapshot_zip"]
    cache_root = Path(cache_dir)
    win_path(cache_root).mkdir(parents=True, exist_ok=True)
    target = cache_target_dir(cache_root, snap["sha256"])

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
            zip_source = staging_parent / snap["filename"]
            download_to_file(url or snap["url"], zip_source, snap["bytes"])
        extracted = staging_parent / "snap"
        extract_verified_zip(zip_source, extracted, manifest, member_manifest)
        if win_path(target).exists():
            backup = staging_parent / "old"
            os.replace(win_path(target), win_path(backup))
        os.replace(win_path(extracted), win_path(target))
    finally:
        shutil.rmtree(win_path(staging_parent), ignore_errors=True)

    if not quiet:
        print(f"PASS archive verified and cached: {target} ({snap['member_count']} files)",
              flush=True)
    return target


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-asset", type=Path,
                        help="Path to a local snapshot ZIP (offline verification, no download).")
    parser.add_argument("--url", help="Override Release asset download URL.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST,
                        help="Path to archive_manifest.json.")
    parser.add_argument(
        "--cache-dir",
        "--cache-root",
        dest="cache_dir",
        type=Path,
        default=DEFAULT_CACHE_DIR,
        help="Directory for verified .archive/<sha256[:16]>/ cache.",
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
