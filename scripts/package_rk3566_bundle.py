"""Package and verify a deterministic, SHA-256-manifested RK3566 ARM64 deploy bundle.

Zero third-party runtime dependencies (Python standard library only).

Usage:
    # Full production bundle (requires cross-compiled ARM64 robotd + bt_bridge_node):
    python3 scripts/package_rk3566_bundle.py \\
        --bin-dir build-rk3566 \\
        --out dist/microduck-rk3566-bundle.tar.gz

    # Dry-run / asset-only bundle without compiled binaries (e.g., on Windows):
    python3 scripts/package_rk3566_bundle.py \\
        --allow-missing-binaries \\
        --out dist/microduck-rk3566-bundle.tar.gz

    # Verify an existing bundle in memory (SHA-256 + byte lengths + manifest):
    python3 scripts/package_rk3566_bundle.py \\
        --verify-bundle dist/microduck-rk3566-bundle.tar.gz
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import gzip
import hashlib
import io
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

SCHEMA_VERSION = "microduck-rk3566-bundle-v1"
TARGET_ARCH = "rk3566"
CPU_ARCH = "aarch64"
MANIFEST_NAME = "bundle_manifest.json"
REQUIRED_BINARIES: tuple[str, ...] = ("robotd", "bt_bridge_node")

FROZEN_MODEL_FILES: tuple[str, ...] = (
    "models/universal_duckmotion/v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx",
    "models/universal_duckmotion/v7_pi_fast/universal_duckmotion_v7_r39_slew_safe.onnx",
    "models/universal_duckmotion/v7_pi_fast/universal_mocap_5k_held_out_v7_filtered.npz",
    "models/colab_distilled/dagger_act_soccer_v5/headcam_act_soccer_policy_v5.onnx",
    "models/official_pollen_v2026_12/velocity_mouth_v1.onnx",
    "models/official_pollen_v2026_12/ball_kick_left_mouth_v1.onnx",
    "models/rk3566_detector_v2/head_camera_detector_v2_rk3566_int8.rknn",
    "models/rk3566_detector_v2/head_camera_detector_v2_320_int8.onnx",
    "models/rk3566_detector_v2/rk3566_detector_manifest.json",
)

DAY1_KIT_AND_DEPLOY_FILES: tuple[str, ...] = (
    "scripts/day1_hardware_sysid.py",
    "scripts/day1_real_camera_finetune.py",
    "scripts/day1_bringup_cli.py",
    "scripts/check_physical_duck.py",
    "scripts/deploy_to_rk3566.sh",
    "docs/DAY1_HARDWARE_BRINGUP.md",
)

SYSTEMD_UNIT_SUFFIXES: tuple[str, ...] = (
    ".service",
    ".slice",
    ".socket",
    ".timer",
    ".target",
    ".path",
    ".conf",
)


class BundleVerificationError(ValueError):
    """Raised when an RK3566 bundle fails integrity or manifest checks."""


def _sha256_file(path: Path) -> tuple[str, int]:
    """Return (hex_sha256, byte_length) for a file on disk."""
    digest = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            digest.update(chunk)
            total += len(chunk)
    return digest.hexdigest(), total


def _sha256_stream(stream: Any) -> tuple[str, int]:
    """Return (hex_sha256, byte_length) for a binary stream."""
    digest = hashlib.sha256()
    total = 0
    for chunk in iter(lambda: stream.read(65536), b""):
        digest.update(chunk)
        total += len(chunk)
    return digest.hexdigest(), total


def _normalize_arcname(rel_path: str) -> str:
    arcname = rel_path.replace("\\", "/").lstrip("/")
    parts = [part for part in arcname.split("/") if part not in ("", ".")]
    if not parts or any(part == ".." for part in parts):
        raise ValueError(f"Unsafe archive path: {rel_path!r}")
    return "/".join(parts)


def _normalized_mode(arcname: str) -> int:
    if arcname.startswith("bin/") or arcname.endswith(".sh"):
        return 0o755
    if arcname.startswith("lib/") and ".so" in Path(arcname).name:
        return 0o755
    return 0o644


def _discover_systemd_files(repo_root: Path) -> list[tuple[Path, str]]:
    """Collect systemd unit/config files under systemd/ and deploy/ (if present)."""
    discovered: list[tuple[Path, str]] = []
    seen: set[str] = set()

    systemd_dir = repo_root / "systemd"
    if systemd_dir.is_dir():
        for path in sorted(systemd_dir.rglob("*")):
            if path.is_file():
                rel = _normalize_arcname(path.relative_to(repo_root).as_posix())
                if rel not in seen:
                    discovered.append((path, rel))
                    seen.add(rel)

    deploy_dir = repo_root / "deploy"
    if deploy_dir.is_dir():
        for path in sorted(deploy_dir.rglob("*")):
            if path.is_file() and path.suffix in SYSTEMD_UNIT_SUFFIXES:
                rel = _normalize_arcname(path.relative_to(repo_root).as_posix())
                if rel not in seen:
                    discovered.append((path, rel))
                    seen.add(rel)

    return discovered


def collect_rk3566_bundle_entries(
    *,
    repo_root: Path = ROOT,
    bin_dir: Path | None = None,
    ort_lib: Path | None = None,
    allow_missing_binaries: bool = False,
) -> tuple[list[tuple[Path, str]], bool, bool]:
    """Collect sorted (source_path, arcname) entries for the RK3566 deploy bundle.

    Returns ``(entries, binaries_included, ort_lib_included)``.
    """
    entries_by_arcname: dict[str, Path] = {}

    # 1. Required frozen verified models and Day-1 transfer / deploy files.
    missing_required: list[str] = []
    for rel in (*FROZEN_MODEL_FILES, *DAY1_KIT_AND_DEPLOY_FILES):
        src = repo_root / rel
        if not src.is_file():
            missing_required.append(rel)
            continue
        entries_by_arcname[_normalize_arcname(rel)] = src

    if missing_required:
        joined = ", ".join(missing_required)
        raise FileNotFoundError(f"Missing required RK3566 bundle assets: {joined}")

    # 2. Systemd service / unit files under systemd/ and deploy/ (if present).
    for src, arcname in _discover_systemd_files(repo_root):
        entries_by_arcname[arcname] = src

    # 3. Cross-compiled ARM64 binaries (robotd + bt_bridge_node).
    binaries_included = False
    if bin_dir is not None:
        resolved_bin_dir = Path(bin_dir)
        present_bins: list[tuple[str, Path]] = []
        missing_bins: list[str] = []
        for name in REQUIRED_BINARIES:
            candidate = resolved_bin_dir / name
            if candidate.is_file():
                present_bins.append((name, candidate))
            else:
                missing_bins.append(name)

        if missing_bins and not allow_missing_binaries:
            raise FileNotFoundError(
                f"Missing required RK3566 binaries in '{resolved_bin_dir}': "
                f"{', '.join(missing_bins)} (pass --allow-missing-binaries to skip)"
            )

        for name, candidate in present_bins:
            entries_by_arcname[_normalize_arcname(f"bin/{name}")] = candidate
        binaries_included = len(present_bins) == len(REQUIRED_BINARIES)
    elif not allow_missing_binaries:
        raise FileNotFoundError(
            "No --bin-dir provided for ARM64 robotd/bt_bridge_node binaries "
            "(pass --bin-dir <dir> or --allow-missing-binaries)"
        )

    # 4. Optional ARM64 libonnxruntime.so shared library.
    ort_lib_included = False
    if ort_lib is not None:
        ort_path = Path(ort_lib)
        if not ort_path.is_file():
            raise FileNotFoundError(f"Requested --ort-lib does not exist: {ort_path}")
        entries_by_arcname[_normalize_arcname(f"lib/{ort_path.name}")] = ort_path
        ort_lib_included = True

    sorted_entries = [(entries_by_arcname[k], k) for k in sorted(entries_by_arcname)]
    return sorted_entries, binaries_included, ort_lib_included


def _make_tarinfo(arcname: str, size: int, *, mode: int, mtime: int = 0) -> tarfile.TarInfo:
    info = tarfile.TarInfo(name=arcname)
    info.size = size
    info.mode = mode
    info.mtime = mtime
    info.uid = 0
    info.gid = 0
    info.uname = "root"
    info.gname = "root"
    info.type = tarfile.REGTYPE
    return info


def build_rk3566_bundle(
    out_path: Path | str,
    *,
    bin_dir: Path | str | None = None,
    ort_lib: Path | str | None = None,
    allow_missing_binaries: bool = False,
    repo_root: Path | str | None = None,
    timestamp: float | None = None,
) -> dict[str, Any]:
    """Build a deterministic SHA-256-verified RK3566 deploy tarball and return its manifest."""
    root = Path(repo_root) if repo_root is not None else ROOT
    output_file = Path(out_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)

    entries, binaries_included, ort_lib_included = collect_rk3566_bundle_entries(
        repo_root=root,
        bin_dir=Path(bin_dir) if bin_dir is not None else None,
        ort_lib=Path(ort_lib) if ort_lib is not None else None,
        allow_missing_binaries=allow_missing_binaries,
    )

    manifest_files: list[dict[str, Any]] = []
    total_bytes = 0
    for src, arcname in entries:
        digest, size = _sha256_file(src)
        total_bytes += size
        manifest_files.append(
            {
                "path": arcname,
                "bytes": size,
                "sha256": digest,
            }
        )

    ts = float(time.time() if timestamp is None else timestamp)
    generated_utc = datetime.fromtimestamp(ts, tz=timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    manifest: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "target_arch": TARGET_ARCH,
        "cpu_arch": CPU_ARCH,
        "generated_utc": generated_utc,
        "generated_unix_s": round(ts, 3),
        "binaries_included": binaries_included,
        "ort_lib_included": ort_lib_included,
        "file_count": len(manifest_files),
        "total_bytes": total_bytes,
        "files": manifest_files,
    }
    manifest_bytes = (json.dumps(manifest, indent=2, sort_keys=False) + "\n").encode("utf-8")

    # Write atomically via a temp file in the destination directory with deterministic
    # gzip/tar headers (mtime=0, normalized uid/gid/uname/gname, sorted archive order).
    fd, tmp_name = tempfile.mkstemp(
        prefix=".rk3566_bundle_",
        suffix=".tar.gz.tmp",
        dir=str(output_file.parent),
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        with tmp_path.open("wb") as raw_fh:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz_fh:
                with tarfile.open(fileobj=gz_fh, mode="w", format=tarfile.PAX_FORMAT) as tf:
                    # Insert manifest + payload entries in strictly sorted POSIX path order.
                    all_arcnames = sorted([*(arc for _, arc in entries), MANIFEST_NAME])
                    src_by_arcname = {arc: src for src, arc in entries}
                    size_by_arcname = {item["path"]: item["bytes"] for item in manifest_files}

                    for arcname in all_arcnames:
                        if arcname == MANIFEST_NAME:
                            info = _make_tarinfo(
                                MANIFEST_NAME,
                                len(manifest_bytes),
                                mode=0o644,
                                mtime=0,
                            )
                            tf.addfile(info, io.BytesIO(manifest_bytes))
                            continue

                        src = src_by_arcname[arcname]
                        info = _make_tarinfo(
                            arcname,
                            size_by_arcname[arcname],
                            mode=_normalized_mode(arcname),
                            mtime=0,
                        )
                        with src.open("rb") as payload_fh:
                            tf.addfile(info, payload_fh)

        os.replace(tmp_path, output_file)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise

    return manifest


def verify_rk3566_bundle(
    bundle_path: Path | str,
    *,
    require_binaries: bool = False,
) -> dict[str, Any]:
    """Stream and verify every entry of an RK3566 bundle against bundle_manifest.json.

    Raises ``BundleVerificationError`` (a ``ValueError`` subclass) on any missing,
    extra, malformed, truncated, or tampered file.
    """
    archive = Path(bundle_path)
    if not archive.is_file():
        raise BundleVerificationError(f"Bundle archive not found: {archive}")

    manifest: dict[str, Any] | None = None
    actual_entries: dict[str, tuple[str, int]] = {}

    try:
        with tarfile.open(archive, mode="r:gz") as tf:
            for member in tf.getmembers():
                raw_name = member.name
                if raw_name.startswith("/") or "\\" in raw_name:
                    raise BundleVerificationError(f"Unsafe archive entry path: {raw_name!r}")
                parts = raw_name.split("/")
                if any(part == ".." for part in parts):
                    raise BundleVerificationError(f"Path traversal in archive entry: {raw_name!r}")
                if not member.isfile():
                    continue
                if raw_name in actual_entries or (raw_name == MANIFEST_NAME and manifest is not None):
                    raise BundleVerificationError(f"Duplicate archive entry: {raw_name}")

                extracted = tf.extractfile(member)
                if extracted is None:
                    raise BundleVerificationError(f"Unable to read archive entry: {raw_name}")
                with extracted:
                    if raw_name == MANIFEST_NAME:
                        raw_manifest = extracted.read()
                        try:
                            parsed = json.loads(raw_manifest.decode("utf-8"))
                        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
                            raise BundleVerificationError(f"Invalid {MANIFEST_NAME}: {exc}") from exc
                        if not isinstance(parsed, dict):
                            raise BundleVerificationError(f"{MANIFEST_NAME} must be a JSON object")
                        manifest = parsed
                    else:
                        actual_entries[raw_name] = _sha256_stream(extracted)
    except BundleVerificationError:
        raise
    except (tarfile.TarError, OSError, EOFError, zlib_error_types()) as exc:
        raise BundleVerificationError(f"Corrupt bundle archive '{archive}': {exc}") from exc

    if manifest is None:
        raise BundleVerificationError(f"Missing required {MANIFEST_NAME} inside '{archive}'")

    required_keys = (
        "schema_version",
        "target_arch",
        "binaries_included",
        "file_count",
        "total_bytes",
        "files",
    )
    for key in required_keys:
        if key not in manifest:
            raise BundleVerificationError(f"{MANIFEST_NAME} missing required key: {key!r}")

    files_list = manifest["files"]
    if not isinstance(files_list, list):
        raise BundleVerificationError(f"{MANIFEST_NAME} 'files' must be a list")

    if manifest["file_count"] != len(files_list):
        raise BundleVerificationError(
            f"Manifest file_count mismatch: header={manifest['file_count']} actual={len(files_list)}"
        )

    expected_paths: set[str] = set()
    summed_bytes = 0
    for entry in files_list:
        if not isinstance(entry, dict):
            raise BundleVerificationError(f"Malformed manifest entry: {entry!r}")
        rel = entry.get("path")
        expected_bytes = entry.get("bytes")
        expected_sha = entry.get("sha256")
        if not isinstance(rel, str) or not isinstance(expected_bytes, int) or not isinstance(expected_sha, str):
            raise BundleVerificationError(f"Incomplete manifest entry: {entry!r}")
        if rel in expected_paths:
            raise BundleVerificationError(f"Duplicate manifest entry: {rel}")
        expected_paths.add(rel)
        summed_bytes += expected_bytes

        if rel not in actual_entries:
            raise BundleVerificationError(f"Missing file in bundle archive: {rel}")

        got_sha, got_bytes = actual_entries[rel]
        if got_bytes != expected_bytes:
            raise BundleVerificationError(
                f"Byte length mismatch for {rel}: expected {expected_bytes}, got {got_bytes}"
            )
        if got_sha != expected_sha:
            raise BundleVerificationError(
                f"SHA-256 mismatch for {rel}: expected {expected_sha}, got {got_sha}"
            )

    if manifest["total_bytes"] != summed_bytes:
        raise BundleVerificationError(
            f"Manifest total_bytes mismatch: header={manifest['total_bytes']} sum={summed_bytes}"
        )

    extra_files = sorted(set(actual_entries) - expected_paths)
    if extra_files:
        raise BundleVerificationError(
            f"Unexpected unmanifested files in bundle archive: {', '.join(extra_files)}"
        )

    if require_binaries:
        if not manifest.get("binaries_included"):
            raise BundleVerificationError("Bundle does not include compiled RK3566 binaries")
        for name in REQUIRED_BINARIES:
            bin_arc = f"bin/{name}"
            if bin_arc not in expected_paths:
                raise BundleVerificationError(f"Required binary missing from bundle: {bin_arc}")

    return manifest


def zlib_error_types() -> tuple[type[BaseException], ...]:
    import zlib

    return (zlib.error,)


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description="Package or verify a deterministic RK3566 ARM64 Microduck deploy bundle."
    )
    parser.add_argument(
        "--bin-dir",
        type=Path,
        default=None,
        help="Directory containing cross-compiled ARM64 robotd and bt_bridge_node binaries.",
    )
    parser.add_argument(
        "--ort-lib",
        type=Path,
        default=None,
        help="Optional path to ARM64 libonnxruntime.so to bundle under lib/.",
    )
    parser.add_argument(
        "--allow-missing-binaries",
        action="store_true",
        help="Allow packaging without robotd/bt_bridge_node (records binaries_included=false).",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "dist" / "microduck-rk3566-bundle.tar.gz",
        help="Output .tar.gz path (default: dist/microduck-rk3566-bundle.tar.gz).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=ROOT,
        help="Repository root containing frozen models and Day-1 scripts.",
    )
    parser.add_argument(
        "--verify-bundle",
        type=Path,
        default=None,
        help="Verify an existing .tar.gz bundle in memory against bundle_manifest.json.",
    )
    parser.add_argument(
        "--require-binaries",
        action="store_true",
        help="With --verify-bundle, also fail if ARM64 robotd/bt_bridge_node are absent.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)

    if args.verify_bundle is not None:
        try:
            manifest = verify_rk3566_bundle(
                args.verify_bundle,
                require_binaries=args.require_binaries,
            )
        except BundleVerificationError as exc:
            print(f"[verify-bundle] FAILED: {exc}", file=sys.stderr)
            return 1
        archive_sha, archive_bytes = _sha256_file(args.verify_bundle)
        print(
            f"[verify-bundle] OK: {args.verify_bundle} "
            f"({manifest['file_count']} files, {manifest['total_bytes']:,} payload B, "
            f"{archive_bytes:,} archive B, binaries_included={manifest['binaries_included']}, "
            f"sha256={archive_sha[:16]}...)"
        )
        return 0

    try:
        manifest = build_rk3566_bundle(
            args.out,
            bin_dir=args.bin_dir,
            ort_lib=args.ort_lib,
            allow_missing_binaries=args.allow_missing_binaries,
            repo_root=args.repo_root,
        )
    except (FileNotFoundError, ValueError, OSError) as exc:
        print(f"[package-rk3566] ERROR: {exc}", file=sys.stderr)
        return 1

    archive_sha, archive_bytes = _sha256_file(args.out)
    print(
        f"[package-rk3566] Wrote {args.out} "
        f"({manifest['file_count']} files, {manifest['total_bytes'] / (1024 * 1024):.2f} MiB payload, "
        f"{archive_bytes / (1024 * 1024):.2f} MiB gzip, "
        f"binaries_included={manifest['binaries_included']}, sha256={archive_sha[:16]}...)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
