"""Build a verifiable, SHA256-manifested Raspberry Pi CM4 deployment bundle for physical Microduck.

Packages:
  - Lightweight `microduck_brain/` Python runtime (no PyTorch or MuJoCo required on CM4)
  - Flagship `819 KiB` Universal DuckMotion `v7_pi_fast` (330-D history-conditioned) + `v4_pi_fast` fallback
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
    "include/mini_json.hpp",
    "include/flight_recorder.hpp",
    "include/safety_controller.hpp",
    "include/onnx_policy_runner.hpp",
    "src/robotd_main.cpp",
    "src/bt_bridge_node.cpp",
    "tests/cpp/test_robotd_unit.cpp",
    "systemd/robotd.service",
    "systemd/microduck-brain.service",
    "systemd/realtime.slice",
    "systemd/10-cpu-affinity.conf",
    "sysctl/99-realtime.conf",
    "scripts/shield_rt_cores.sh",
    "scripts/check_physical_duck.py",
    "scripts/run_physical_microduck.py",
    "docs/day1_bringup_checklist.md",
    "docs/physical_robot_setup.md",
    "docs/rk3566_pollen_deployment.md",
    "tests/golden_vectors/microduck_golden_vectors.json",
)

ONNX_ASSETS_COMMON: tuple[str, ...] = (
    "models/universal_duckmotion/v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx",
    "models/universal_duckmotion/v4_mouth_v1/universal_duckmotion_v4_pi_fast.onnx",
    "models/universal_duckmotion/v3_5k/universal_mocap_5k_held_out.npz",
    "models/official_pollen_v2026_12/velocity_mouth_v1.onnx",
    "models/official_pollen_v2026_12/ground_pick_mouth_v1.onnx",
    "models/official_pollen_v2026_12/roulade_mouth_v1.onnx",
    "models/official_pollen_v2026_12/ball_kick_left_mouth_v1.onnx",
    "models/official_pollen_v2026_12/deep_bow_v2_mouth_v1.onnx",
    "models/official_pollen_v2026_12/spin_mouth_v1.onnx",
)

FP32_DETECTOR_ASSET = "models/colab_distilled/sim2real_vision_act/head_camera_detector_sim2real_s.onnx"
RK3566_INT8_ASSETS: tuple[str, ...] = (
    "output/rk3566_export/head_camera_detector_sim2real_s_int8.onnx",
    "output/rk3566_export/convert_to_rknn_rk3566.py",
    "output/rk3566_export/rk3566_detector_manifest.json",
)

OPTIONAL_ONNX_ASSETS: tuple[str, ...] = (
    "models/universal_duckmotion/v7_pi_fast/universal_mocap_5k_held_out_v7_filtered.npz",
    "models/universal_duckmotion/v6_pi_fast/universal_duckmotion_v6_pi_fast.onnx",
    "models/colab_distilled/dagger_act_soccer_v5/headcam_act_soccer_policy_v5.onnx",
    "models/colab_visuomotor/headcam_act_soccer_policy_v4.onnx",
    "models/colab_visuomotor/headcam_soccer_policy_v4.onnx",
    "models/colab_visuomotor/headcam_soccer_policy_v3.onnx",
    "models/rk3566_detector_v2/head_camera_detector_v2_rk3566_int8.rknn",
    "models/rk3566_detector_v2/head_camera_detector_v2_320_int8.onnx",
    "models/rk3566_detector_v2/head_camera_detector_v2_320.onnx",
    "models/rk3566_detector_v2/convert_to_rknn_rk3566.py",
    "models/rk3566_detector_v2/calib_images.txt",
    "models/rk3566_detector_v2/rk3566_detector_manifest.json",
    "config/hardware_calibration.json",
)


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def collect_cm4_files(
    *,
    target: str = "cm4",
    include_fp32_detector: bool = False,
    rk3566_export_dir: Path | None = None,
) -> list[tuple[Path, str]]:
    """Collect lightweight deployment files for CM4/CM5 or RK3566 as (abs_path, archive_relpath)."""
    files: list[tuple[Path, str]] = []
    for rel in CORE_FILES:
        p = ROOT / rel
        if p.is_file():
            files.append((p, rel))

    for rel in (*ONNX_ASSETS_COMMON, *OPTIONAL_ONNX_ASSETS):
        p = ROOT / rel
        if p.is_file():
            files.append((p, rel))

    if target == "rk3566":
        export_dir = Path(rk3566_export_dir) if rk3566_export_dir is not None else (ROOT / "output" / "rk3566_export")
        v2_int8_p = export_dir / "head_camera_detector_v2_320_int8.onnx"
        v2_rknn_p = export_dir / "head_camera_detector_v2_rk3566_int8.rknn"
        legacy_int8_p = export_dir / Path(RK3566_INT8_ASSETS[0]).name
        has_any_int8 = v2_int8_p.is_file() or v2_rknn_p.is_file() or legacy_int8_p.is_file()
        if not has_any_int8 and not include_fp32_detector:
            raise FileNotFoundError(
                f"RK3566 bundle requires INT8/RKNN detector in '{export_dir}'. "
                "Run `python scripts/export_rknn_detector.py` first (or pass --include-fp32-detector)."
            )
        for fname in (
            "head_camera_detector_v2_rk3566_int8.rknn",
            "head_camera_detector_v2_320_int8.onnx",
            "head_camera_detector_v2_320.onnx",
            "head_camera_detector_sim2real_s_int8.onnx",
            "convert_to_rknn_rk3566.py",
            "rk3566_detector_manifest.json",
        ):
            p = export_dir / fname
            if p.is_file():
                files.append((p, f"output/rk3566_export/{fname}"))
        # Include RKNN calibration manifest & frames when present alongside convert_to_rknn_rk3566.py
        calib_txt = export_dir / "calib_images.txt"
        if calib_txt.is_file():
            files.append((calib_txt, "output/rk3566_export/calib_images.txt"))
        calib_dir = export_dir / "calib"
        if calib_dir.is_dir():
            for cp in sorted(calib_dir.glob("*")):
                if cp.is_file():
                    files.append((cp, f"output/rk3566_export/calib/{cp.name}"))
        # Always include the staged FP32 detector alongside convert_to_rknn_rk3566.py when present
        # (so on-host RKNN conversion never fails with FileNotFoundError!)
        staged_fp32 = export_dir / Path(FP32_DETECTOR_ASSET).name
        if staged_fp32.is_file():
            files.append((staged_fp32, f"output/rk3566_export/{staged_fp32.name}"))
        elif include_fp32_detector:
            p = ROOT / FP32_DETECTOR_ASSET
            if p.is_file():
                files.append((p, FP32_DETECTOR_ASSET))
        if include_fp32_detector and not any(rel == FP32_DETECTOR_ASSET for _, rel in files):
            p = ROOT / FP32_DETECTOR_ASSET
            if p.is_file():
                files.append((p, FP32_DETECTOR_ASSET))
    else:
        p = ROOT / FP32_DETECTOR_ASSET
        if p.is_file():
            files.append((p, FP32_DETECTOR_ASSET))

    for asset_root in ("assets/emotions", "assets/worlds", "third_party/onnxruntime/include"):
        adir = ROOT / asset_root
        if adir.is_dir():
            for p in sorted(adir.rglob("*")):
                if p.is_file():
                    files.append((p, p.relative_to(ROOT).as_posix()))

    pkg_dir = ROOT / "microduck_brain"
    for p in sorted(pkg_dir.rglob("*.py")):
        if "__pycache__" in p.parts:
            continue
        files.append((p, p.relative_to(ROOT).as_posix()))

    return files


def build_manifest(files: list[tuple[Path, str]], *, target: str = "cm4") -> dict[str, Any]:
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
    target_labels = {
        "cm4": "Pollen Robotics Microduck / Custom CM4 (Raspberry Pi CM4, 4 cores, Core 3 RT isolated)",
        "cm5": "Pollen Robotics Microduck / Custom CM5 (Raspberry Pi CM5 Cortex-A76, 4 cores, Core 3 RT isolated)",
        "rk3566": "Official Pollen Robotics Microduck (Rockchip RK3566 quad-core Cortex-A55 + 0.8 TOPS INT8 NPU, Core 3 RT isolated)",
    }
    return {
        "target_arch": target,
        "target_hardware": target_labels.get(target, target_labels["cm4"]),
        "generated_unix_s": round(time.time(), 1),
        "file_count": len(entries),
        "total_bytes": total_bytes,
        "total_mib": round(total_bytes / (1024 * 1024), 2),
        "files": entries,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Build Raspberry Pi CM4/CM5 or Rockchip RK3566 Microduck deployment bundle")
    parser.add_argument(
        "--target",
        choices=("cm4", "cm5", "rk3566"),
        default="cm4",
        help="Target SBC profile (cm4, cm5, or rk3566)",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "output" / "microduck_cm4_bundle.tar.gz",
        help="Output .tar.gz path",
    )
    parser.add_argument("--include-fp32-detector", action="store_true", help="Include 36 MiB FP32 detector even on --target rk3566")
    parser.add_argument("--dry-run", action="store_true", help="Validate files and print manifest without writing archive")
    args = parser.parse_args()

    files = collect_cm4_files(target=args.target, include_fp32_detector=args.include_fp32_detector)
    manifest = build_manifest(files, target=args.target)
    if args.target == "rk3566":
        import sys as _sys
        if str(ROOT) not in _sys.path:
            _sys.path.insert(0, str(ROOT))
        from microduck_brain.rk3566_support import RK3566HardwareProfile
        manifest["hardware_profile"] = RK3566HardwareProfile().to_dict()

    print(
        f"Prepared {args.target.upper()} bundle: {manifest['file_count']} files ({manifest['total_mib']:.2f} MiB) "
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

        ti = tarfile.TarInfo(name=f"{args.target}_manifest.json")
        ti.size = len(manifest_bytes)
        ti.mtime = int(time.time())
        tf.addfile(ti, io.BytesIO(manifest_bytes))
        if args.target != "cm4":
            ti_compat = tarfile.TarInfo(name="cm4_manifest.json")
            ti_compat.size = len(manifest_bytes)
            ti_compat.mtime = int(time.time())
            tf.addfile(ti_compat, io.BytesIO(manifest_bytes))

    print(f"Wrote {args.target.upper()} deployment archive -> {args.output} ({args.output.stat().st_size / (1024 * 1024):.2f} MiB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
