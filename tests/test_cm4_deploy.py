"""Tests for Raspberry Pi CM4 deployment bundle and Colab v6 / Headcam v4 scripts."""

from __future__ import annotations

import py_compile
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def test_colab_v6_and_visuomotor_v4_compile_cleanly() -> None:
    for rel in (
        "duckmotion_factory/universal_duckmotion_v6_task.py",
        "scripts/colab_universal_duckmotion_v6_pi_fast.py",
        "scripts/colab_visuomotor_headcam_v4.py",
        "scripts/build_cm4_bundle.py",
        "scripts/run_live_sandbox.py",
    ):
        p = ROOT / rel
        assert p.is_file(), f"Missing {rel}"
        py_compile.compile(str(p), doraise=True)


def test_cm4_bundle_dry_run_includes_pi_fast_and_core3_units() -> None:
    proc = subprocess.run(
        [sys.executable, str(ROOT / "scripts" / "build_cm4_bundle.py"), "--dry-run"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    out = proc.stdout
    assert "Prepared CM4 bundle:" in out
    assert "universal_duckmotion_v7_pi_fast.onnx" in out
    assert "universal_duckmotion_v4_pi_fast.onnx" in out
    if (ROOT / "models" / "colab_distilled" / "sim2real_vision_act" / "head_camera_detector_sim2real_s.onnx").is_file():
        assert "head_camera_detector_sim2real_s.onnx" in out
    assert "systemd/robotd.service" in out
    assert "systemd/realtime.slice" in out

    # Verify Core 3 consistency across systemd units and deploy script
    robotd_txt = (ROOT / "systemd" / "robotd.service").read_text(encoding="utf-8")
    slice_txt = (ROOT / "systemd" / "realtime.slice").read_text(encoding="utf-8")
    assert "CPUAffinity=3" in robotd_txt
    assert "AllowedCPUs=3" in slice_txt
    assert (ROOT / "scripts" / "deploy_to_cm4.sh").is_file()
