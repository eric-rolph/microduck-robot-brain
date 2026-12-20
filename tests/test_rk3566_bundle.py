"""Tests for RK3566 ARM64 cross-compile CI workflow, deploy bundle packager, and deploy script."""

from __future__ import annotations

import gzip
import hashlib
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import package_rk3566_bundle as pkg  # noqa: E402

# Pinned SHA-256 prefixes for frozen RK3566 deployment models.
PINNED_MODEL_SHA256_PREFIXES: dict[str, str] = {
    "models/universal_duckmotion/v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx": "8c468dc0f65e4a6e",
    "models/universal_duckmotion/v7_pi_fast/universal_duckmotion_v7_r39_slew_safe.onnx": "705309450aa55637",
    "models/colab_distilled/dagger_act_soccer_v5/headcam_act_soccer_policy_v5.onnx": "aa22491647ac4d66",
    "models/rk3566_detector_v2/head_camera_detector_v2_rk3566_int8.rknn": "1ec5e5c129707eaf",
}


def _make_fake_arm64_bin_dir(base_dir: Path) -> Path:
    """Create minimal fake ELF64 aarch64 header binaries for robotd and bt_bridge_node."""
    bin_dir = base_dir / "build-rk3566"
    bin_dir.mkdir(parents=True, exist_ok=True)
    # Minimal ELF64 little-endian header with e_machine = EM_AARCH64 (0x00B7 = 183)
    elf_aarch64_prefix = (
        b"\x7fELF"
        b"\x02\x01\x01\x00"
        + b"\x00" * 8
        + b"\x03\x00"  # ET_DYN (PIE)
        + b"\xb7\x00"  # EM_AARCH64
        + b"\x01\x00\x00\x00"
    )
    (bin_dir / "robotd").write_bytes(elf_aarch64_prefix + b"FAKE_ROBOTD_ARM64_PAYLOAD")
    (bin_dir / "bt_bridge_node").write_bytes(elf_aarch64_prefix + b"FAKE_BT_BRIDGE_ARM64_PAYLOAD")
    return bin_dir


def _find_usable_bash() -> str | None:
    """Locate a usable bash executable (prefer Git Bash over WSL shim on Windows)."""
    if sys.platform == "win32":
        for candidate in (
            r"C:\Program Files\Git\bin\bash.exe",
            r"C:\Program Files\Git\usr\bin\bash.exe",
        ):
            if Path(candidate).is_file():
                return candidate
        return None
    return shutil.which("bash")


def test_build_and_verify_rk3566_bundle_with_fake_arm64_binaries(tmp_path: Path) -> None:
    bin_dir = _make_fake_arm64_bin_dir(tmp_path)
    ort_lib = tmp_path / "libonnxruntime.so"
    ort_lib.write_bytes(b"\x7fELF\x02\x01\x01" + b"FAKE_ARM64_ORT_SO")

    out_bundle = tmp_path / "microduck-rk3566-bundle.tar.gz"
    manifest = pkg.build_rk3566_bundle(
        out_bundle,
        bin_dir=bin_dir,
        ort_lib=ort_lib,
        timestamp=1_700_000_000.0,
    )

    assert out_bundle.is_file()
    assert manifest["schema_version"] == pkg.SCHEMA_VERSION
    assert manifest["target_arch"] == "rk3566"
    assert manifest["cpu_arch"] == "aarch64"
    assert manifest["binaries_included"] is True
    assert manifest["ort_lib_included"] is True

    verified = pkg.verify_rk3566_bundle(out_bundle, require_binaries=True)
    assert verified["file_count"] == len(verified["files"])
    assert verified["total_bytes"] == sum(item["bytes"] for item in verified["files"])

    paths = [item["path"] for item in verified["files"]]
    assert paths == sorted(paths), "Manifest file entries must be sorted by POSIX path"
    assert all("\\" not in p for p in paths)
    assert "bin/robotd" in paths
    assert "bin/bt_bridge_node" in paths
    assert "lib/libonnxruntime.so" in paths
    assert "systemd/robotd.service" in paths
    assert "scripts/deploy_to_rk3566.sh" in paths
    assert "docs/DAY1_HARDWARE_BRINGUP.md" in paths

    sha_by_path = {item["path"]: item["sha256"] for item in verified["files"]}
    for rel_path, expected_prefix in PINNED_MODEL_SHA256_PREFIXES.items():
        assert rel_path in sha_by_path, f"Missing frozen model {rel_path} from bundle"
        assert sha_by_path[rel_path].startswith(expected_prefix), (
            f"Pinned SHA-256 mismatch for {rel_path}: "
            f"got {sha_by_path[rel_path][:16]}, expected prefix {expected_prefix}"
        )

    # Check normalized archive permissions and deterministic tarball output.
    with tarfile.open(out_bundle, "r:gz") as tf:
        modes = {m.name: m.mode for m in tf.getmembers()}
        assert modes["bin/robotd"] == 0o755
        assert modes["bin/bt_bridge_node"] == 0o755
        assert modes["scripts/deploy_to_rk3566.sh"] == 0o755
        assert modes["bundle_manifest.json"] == 0o644

    out_bundle_2 = tmp_path / "microduck-rk3566-bundle-repeat.tar.gz"
    pkg.build_rk3566_bundle(
        out_bundle_2,
        bin_dir=bin_dir,
        ort_lib=ort_lib,
        timestamp=1_700_000_000.0,
    )
    assert hashlib.sha256(out_bundle.read_bytes()).hexdigest() == hashlib.sha256(
        out_bundle_2.read_bytes()
    ).hexdigest(), "Bundle build must be byte-for-byte deterministic for identical inputs/timestamp"


def test_allow_missing_binaries_mode_and_strict_bin_dir_check(tmp_path: Path) -> None:
    empty_bin_dir = tmp_path / "empty-bin"
    empty_bin_dir.mkdir()

    # Without --allow-missing-binaries, missing binaries must fail loudly.
    with pytest.raises(FileNotFoundError, match="robotd"):
        pkg.build_rk3566_bundle(tmp_path / "fail.tar.gz", bin_dir=empty_bin_dir)

    with pytest.raises(FileNotFoundError, match="--bin-dir"):
        pkg.build_rk3566_bundle(tmp_path / "fail2.tar.gz")

    # With --allow-missing-binaries via CLI, dry-run bundle succeeds cleanly on Windows.
    out_bundle = tmp_path / "dryrun-rk3566-bundle.tar.gz"
    build_proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "package_rk3566_bundle.py"),
            "--allow-missing-binaries",
            "--out",
            str(out_bundle),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert build_proc.returncode == 0, build_proc.stderr
    assert out_bundle.is_file()

    verify_proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "package_rk3566_bundle.py"),
            "--verify-bundle",
            str(out_bundle),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert verify_proc.returncode == 0, verify_proc.stderr
    assert "binaries_included=False" in verify_proc.stdout

    manifest = pkg.verify_rk3566_bundle(out_bundle)
    assert manifest["binaries_included"] is False
    archived_paths = {item["path"] for item in manifest["files"]}
    assert "bin/robotd" not in archived_paths
    assert "bin/bt_bridge_node" not in archived_paths

    # Requiring binaries on a dry-run bundle must fail verification.
    with pytest.raises(pkg.BundleVerificationError, match="binaries"):
        pkg.verify_rk3566_bundle(out_bundle, require_binaries=True)


def test_verify_detects_single_byte_tamper_and_missing_member(tmp_path: Path) -> None:
    bin_dir = _make_fake_arm64_bin_dir(tmp_path)
    clean_bundle = tmp_path / "clean.tar.gz"
    pkg.build_rk3566_bundle(clean_bundle, bin_dir=bin_dir)

    tampered_bundle = tmp_path / "tampered.tar.gz"
    target_arc = "docs/DAY1_HARDWARE_BRINGUP.md"
    with tarfile.open(clean_bundle, "r:gz") as src_tf:
        with tampered_bundle.open("wb") as raw_fh:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz_fh:
                with tarfile.open(fileobj=gz_fh, mode="w", format=tarfile.PAX_FORMAT) as dst_tf:
                    for member in src_tf.getmembers():
                        extracted = src_tf.extractfile(member)
                        assert extracted is not None
                        data = bytearray(extracted.read())
                        if member.name == target_arc:
                            data[0] ^= 0xFF
                        info = tarfile.TarInfo(name=member.name)
                        info.size = len(data)
                        info.mode = member.mode
                        info.mtime = 0
                        dst_tf.addfile(info, io.BytesIO(bytes(data)))

    with pytest.raises(pkg.BundleVerificationError, match=r"SHA-256 mismatch.*DAY1_HARDWARE_BRINGUP\.md"):
        pkg.verify_rk3566_bundle(tampered_bundle)

    cli_proc = subprocess.run(
        [
            sys.executable,
            str(ROOT / "scripts" / "package_rk3566_bundle.py"),
            "--verify-bundle",
            str(tampered_bundle),
        ],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=60,
    )
    assert cli_proc.returncode != 0
    assert "SHA-256 mismatch" in cli_proc.stderr

    # Removing a manifested file must also fail verification clearly.
    missing_bundle = tmp_path / "missing_member.tar.gz"
    with tarfile.open(clean_bundle, "r:gz") as src_tf:
        with missing_bundle.open("wb") as raw_fh:
            with gzip.GzipFile(filename="", mode="wb", fileobj=raw_fh, mtime=0) as gz_fh:
                with tarfile.open(fileobj=gz_fh, mode="w", format=tarfile.PAX_FORMAT) as dst_tf:
                    for member in src_tf.getmembers():
                        if member.name == "bin/bt_bridge_node":
                            continue
                        extracted = src_tf.extractfile(member)
                        assert extracted is not None
                        payload = extracted.read()
                        info = tarfile.TarInfo(name=member.name)
                        info.size = len(payload)
                        info.mode = member.mode
                        info.mtime = 0
                        dst_tf.addfile(info, io.BytesIO(payload))

    with pytest.raises(pkg.BundleVerificationError, match=r"Missing file.*bin/bt_bridge_node"):
        pkg.verify_rk3566_bundle(missing_bundle)


def test_ci_workflow_rk3566_arm64_cross_and_10_of_10_golden_parity() -> None:
    ci_path = ROOT / ".github" / "workflows" / "ci.yml"
    raw = ci_path.read_text(encoding="utf-8")
    data = yaml.safe_load(raw)

    assert isinstance(data, dict)
    assert "jobs" in data
    jobs = data["jobs"]
    assert "cpp-build" in jobs
    assert "rk3566-arm64-cross" in jobs

    # Confirm 10/10 golden parity labels and zero stale 9/9 strings anywhere in ci.yml.
    assert "10/10 golden parity" in raw
    assert "9/9" not in raw

    cross_job = jobs["rk3566-arm64-cross"]
    assert cross_job["runs-on"] == "ubuntu-latest"
    assert cross_job["timeout-minutes"] == 15

    steps_blob = "\n".join(str(step.get("run", "")) + "\n" + str(step.get("uses", "")) for step in cross_job["steps"])
    assert "g++-aarch64-linux-gnu" in steps_blob
    assert "aarch64-linux-gnu-g++" in steps_blob
    assert "MICRODUCK_TARGET_ARCH=rk3566" in steps_blob
    assert "MICRODUCK_WARNINGS_AS_ERRORS=ON" in steps_blob
    assert "file " in steps_blob and "ARM aarch64" in steps_blob
    assert "package_rk3566_bundle.py" in steps_blob
    assert "--verify-bundle dist/microduck-rk3566-bundle.tar.gz" in steps_blob
    assert "actions/upload-artifact@v4" in steps_blob

    upload_steps = [s for s in cross_job["steps"] if s.get("uses") == "actions/upload-artifact@v4"]
    assert len(upload_steps) == 1
    assert upload_steps[0]["with"]["path"] == "dist/microduck-rk3566-bundle.tar.gz"
    assert upload_steps[0]["with"]["retention-days"] == 14


def test_deploy_to_rk3566_sh_syntax_and_bundle_fast_path(tmp_path: Path) -> None:
    script = ROOT / "scripts" / "deploy_to_rk3566.sh"
    raw_bytes = script.read_bytes()
    assert b"\r\n" not in raw_bytes, "deploy_to_rk3566.sh must use LF line endings for Linux/RK3566"

    txt = raw_bytes.decode("utf-8")
    assert txt.startswith("#!/usr/bin/env bash\n")
    assert "set -euo pipefail" in txt
    assert "--bundle" in txt
    assert "package_rk3566_bundle.py" in txt
    # Preserve existing legacy workflow and default target.
    assert 'TARGET="duck@microduck.local"' in txt
    assert "build_cm4_bundle.py" in txt

    bash_bin = _find_usable_bash()
    if bash_bin is not None:
        syntax_proc = subprocess.run(
            [bash_bin, "-n", str(script)],
            cwd=str(ROOT),
            capture_output=True,
            text=True,
            check=False,
            timeout=15,
        )
        assert syntax_proc.returncode == 0, f"bash -n failed: {syntax_proc.stderr}"

        # End-to-end --dry-run --bundle verification check via bash.
        bundle_path = tmp_path / "fastpath-bundle.tar.gz"
        pkg.build_rk3566_bundle(bundle_path, allow_missing_binaries=True)
        env = dict(os.environ)
        env["PYTHON_BIN"] = sys.executable
        dry_proc = subprocess.run(
            [bash_bin, str(script), "--dry-run", "--bundle", str(bundle_path), "duck@microduck.local"],
            cwd=str(ROOT),
            env=env,
            capture_output=True,
            text=True,
            check=False,
            timeout=60,
        )
        assert dry_proc.returncode == 0, f"deploy --dry-run --bundle failed:\n{dry_proc.stdout}\n{dry_proc.stderr}"
        assert "[dry-run] Prebuilt RK3566 bundle verified locally" in dry_proc.stdout
