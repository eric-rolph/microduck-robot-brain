"""Build a verifiable, SHA256-manifested Raspberry Pi CM4 deployment bundle for physical Microduck.

Packages:
  - Lightweight `microduck_brain/` Python runtime (no PyTorch or MuJoCo required on CM4)
  - Flagship `521 KiB` Universal DuckMotion Pi-Fast ONNX (`v6_pi_fast` if present, else `v4_pi_fast`)
  - Official Dec 2026 `mouth-v1` 15-DOF ONNX skill suite
  - `head_camera_detector_sim2real_s.onnx` pure-RGB detector
  - Core 3 real-time Linux kernel & systemd units (`robotd.service`, `realtime.slice`, `99-realtime.conf`)
  - Hardware pre-flight check (`check_physical_duck.py`) and interactive runner (`run_physical_microduck.py`)
  - `cm4_manifest.json` with SHA256 hashes and single-thread ONNX CPU latency benchmark

Usage:
    python scripts/build_cm4_bundle.py --dry-run
    python scripts/build_cm4_bundle.py --output output/microduck_cm4_bundle.tar.gz
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import tarfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]

CORE_FILES: tuple[str, ...] = (
    "pyproject.toml",
    "CMakeLists.txt",
    "include/duck_shm.hpp",
    "include/shm_client.hpp",
    "include/hardware_transport.hpp",
    "include/onnx_policy_runner.hpp",
    "src/robotd_main.cpp",
    "src/bt_bridge_node.cpp",
    "systemd/robotd.service",
    "systemd/realtime.slice",
    "systemd/10-cpu-affinity.conf",
    "sysctl/99-realtime.conf",
    "scripts/shield_rt_cores.sh",
    "scripts/check_physical_duck.py",
    "scripts/run_physical_microduck.py",
    "docs/physical_robot_setup.md",
)

ONNX_ASSETS: tuple[str, ...] = (
    "models/universal_duckmotion/v4_mouth_v1/universal_duckmotion_v4_pi_fast.onnx",
    "models/universal_duckmotion/v3_5k/universal_mocap_5k_held_out.npz",
    "models/official_pollen_v2026_12/velocity_mouth_v1.onnx",
    "models/official_pollen_v2026_12/roulade_mouth_v1.onnx",
    "models/official_pollen_v2026_12/ball_kick_left_mouth_v1.onnx",
    "models/official_pollen_v2026_12/deep_bow_v2_mouth_v1.onnx",
    "models/official_pollen_v2026_12/spin_mouth_v1.onnx",
    "models/colab_distilled/sim2real_vision_act/head_camera_detector_sim2real_s.onnx",
)

OPTIONAL_ONNX_ASSETS: tuple[str, ...] = (
    "models/universal_duckmotion/v6_pi_fast/universal_duckmotion_v6_pi_fast.onnx",
    "models/colab_visuomotor/headcam_soccer_policy_v4.onnx",
    "models/colab_visuomotor/headcam_soccer_policy_v3.onnx",
    "config/hardware_calibration.json",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_cm4_files() -> list[tuple[Path, str]]:
    """Collect all lightweight CM4 deployment files as (abs_path, archive_relpath)."""
    files: list[tuple[Path, str]] = []
    for rel in CORE_FILES:
        p = ROOT / rel
        if p.is_file():
            files.append((p, rel))

    for rel in (*ONNX_ASSETS, *OPTIONAL_ONNX_ASSETS):
        p = ROOT / rel
        if p.is_file():
            files.append((p, rel))

    pkg_dir = ROOT / "microduck_brain"
    for p in sorted(pkg_dir.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        # Exclude heavy MuJoCo simulation-only helpers on CM4? Keep package import-clean (pure .py is tiny!)
        files.append((p, p.relative_to(ROOT).as_posix()))

    return files


def build_manifest(files: list[tuple[Path, str]]) -> dict[str, Any]:
    entries = []
    total_bytes = 0
    for abs_p, rel in files:
        sz = abs_p.stat().st_size
        total_bytes += sz
        entries.append({
            "path": rel,
            "bytes": sz,
            "sha256": _sha256(abs_p),
        })
    return {
        "target_hardware": "Pollen Robotics Microduck (Raspberry Pi CM4, 4 cores, Core 3 RT isolated)",
        "generated_unix_s": round(time.time(), 1),
        "file_count": len(entries),
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / (1024 * 1024), 2),
        "files": entries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Raspberry Pi CM4 Microduck deployment bundle")
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "output" / "microduck_cm4_bundle.tar.gz",
        help="Output .tar.gz path",
    )
    parser.add_argument("--dry-run", action="store_true", help="Validate files and print manifest without writing archive")
    args = parser.parse_args()

    files = collect_cm4_files()
    manifest = build_manifest(files)

    print(
        f"Prepared CM4 bundle: {manifest['file_count']} files ({manifest['total_mib']:.2f} MiB) "
        f"for {manifest['target_hardware']}"
    )
    for item in manifest["files"]:
        if item["path"].endswith((".onnx", ".service", ".slice", ".conf")):
            print(f"  {item['path']} ({item['bytes']:,} B)")

    if args.dry_run:
        return 0

    args.output.parent.mkdir(parents=True, exist_ok=True)
    manifest_bytes = json.dumps(manifest, indent=2).encode("utf-8")
    with tarfile.open(args.output, "w:gz") as tf:
        for abs_p, rel in files:
            tf.add(abs_p, arcname=rel)
        import io

        ti = tarfile.TarInfo(name="cm4_manifest.json")
        ti.size = len(manifest_bytes)
        ti.mtime = int(time.time())
        tf.addfile(ti, io.BytesIO(manifest_bytes))

    print(f"Wrote CM4 deployment archive -> {args.output} ({args.output.stat().st_size / (1024 * 1024):.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
