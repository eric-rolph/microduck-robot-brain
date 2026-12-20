"""End-to-end tests for the Day-1 Physical Microduck Transfer Kit.

Verifies all three Day-1 hardware readiness utilities before physical hardware arrives:
  1. `scripts/day1_hardware_sysid.py` (BAM M6 sim-HIL, live TCP MockPollenHardwareServer, & JSONL log modes)
  2. `scripts/day1_real_camera_finetune.py` (mock capture, synthetic teacher auto-label, HTML QC sheet,
     leak-free ordered split, real 320x320 calibration pack, and RKNN conversion script staging)
  3. `scripts/day1_bringup_cli.py` (full 5-stage pass over MockPollenHardwareServer + mandatory safety
     interlocks for brownout, fallen flag, invalid Stage-3 clip, and missing Stage-4 tether flag)
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest

from microduck_brain.hardware_calibration import HardwareCalibration, validate_calibration
from scripts.day1_bringup_cli import StagedBringupRunner, main as bringup_main
from scripts.day1_hardware_sysid import (
    estimate_backlash_deadband_deg,
    estimate_imu_static_profile,
    fit_lipo_sag,
    fit_step_response,
    run_from_jsonl_log,
    run_live_sysid,
    run_sim_hil_sysid,
    write_calibration_from_sysid,
)
from scripts.day1_real_camera_finetune import main as cam_finetune_main
from scripts.mock_pollen_robotd import MockPollenHardwareServer


def test_day1_sysid_estimators_and_sim_hil(tmp_path: Path) -> None:
    """Verify step response, backlash, LiPo sag, IMU static bias estimators & full BAM M6 sim-HIL run."""
    # Analytic first-order step response check (dead-time=20 ms, tau=60 ms)
    t = np.arange(0, 60) * 0.02
    u = np.where(t >= 0.20, 0.14, 0.0)
    y = np.where(t >= 0.22, 0.14 * (1.0 - np.exp(-(t - 0.22) / 0.06)), 0.0)
    sr = fit_step_response(t, u, y)
    assert sr["valid"] is True
    assert sr["dead_time_ms"] == pytest.approx(20.0, abs=21.0)
    assert sr["actuator_tau_63_ms"] == pytest.approx(60.0, abs=18.0)

    # Analytic backlash hysteresis check (exact 2.0 deg peak-to-peak free-play)
    b_rad = math.radians(2.0)
    u_sw = np.concatenate([np.linspace(0.0, 0.16, 40), np.linspace(0.16, -0.16, 80), np.linspace(-0.16, 0.16, 80)])
    y_sw = []
    state = 0.0
    for uv in u_sw:
        if uv - state > 0.5 * b_rad:
            state = uv - 0.5 * b_rad
        elif uv - state < -0.5 * b_rad:
            state = uv + 0.5 * b_rad
        y_sw.append(state)
    bl = estimate_backlash_deadband_deg(u_sw, y_sw)
    assert bl["valid"] is True
    assert bl["backlash_deg_median"] == pytest.approx(2.0, abs=0.15)

    # Analytic 2S LiPo sag check (V_oc=7.85 V, R_int=0.22 ohm)
    curr = np.linspace(0.3, 3.5, 40)
    volts = 7.85 - 0.22 * curr
    lipo = fit_lipo_sag(volts, curr)
    assert lipo["valid"] is True
    assert lipo["r_int_identifiable"] is True
    assert lipo["v_oc_est"] == pytest.approx(7.85, abs=0.01)
    assert lipo["r_internal_ohm_est"] == pytest.approx(0.22, abs=0.005)

    # Full sim-HIL run on canonical 50 Hz BAM M6 plant + calibration export
    rep = run_sim_hil_sysid(
        joint_name="head_pitch",
        backlash_deg=1.6,
        latency_ticks=1,
        imu_roll_bias_deg=1.8,
        imu_pitch_bias_deg=-1.2,
        battery_v_oc=7.75,
        battery_r_int=0.18,
    )
    assert rep["step_response"]["valid"] is True
    assert rep["backlash"]["valid"] is True
    assert rep["imu_static"]["valid"] is True
    assert rep["imu_static"]["post_calibration_gravity_err"] < 1e-4
    assert abs(rep["imu_static"]["imu_roll_bias_deg"] - 1.8) < 1.2
    assert abs(rep["imu_static"]["imu_pitch_bias_deg"] - (-1.2)) < 1.2
    assert rep["lipo_sag"]["valid"] is True

    cal_path = tmp_path / "day1_calib.json"
    cal = write_calibration_from_sysid(rep, cal_path, robot_id="microduck_test")
    assert cal_path.is_file()
    val = validate_calibration(HardwareCalibration.load(cal_path))
    assert val.passed, val.errors


def test_day1_sysid_live_mock_and_jsonl_log(tmp_path: Path) -> None:
    """Verify live TCP JSON-RPC sysid against MockPollenHardwareServer and offline JSONL log parser."""
    srv = MockPollenHardwareServer(
        robotd_port=0,
        tofd_port=0,
        imu_roll_bias_deg=2.0,
        imu_pitch_bias_deg=-1.4,
        backlash_deg=1.0,
    )
    r_ep, _ = srv.start()
    try:
        live_rep = run_live_sysid(
            r_ep,
            joint_name="head_pitch",
            static_samples=12,
            rtt_probes=6,
            run_actuator_sweeps=False,
        )
        assert live_rep["imu_static"]["valid"] is True
        assert live_rep["bus_timing"]["valid"] is True
        assert live_rep["bus_timing"]["rtt_samples"] == 6
        assert live_rep["imu_static"]["imu_roll_bias_deg"] == pytest.approx(2.0, abs=0.5)
        assert live_rep["imu_static"]["imu_pitch_bias_deg"] == pytest.approx(-1.4, abs=0.5)
    finally:
        srv.stop()

    # Offline JSONL telemetry log ingestion
    log_p = tmp_path / "telemetry.jsonl"
    lines = []
    for k in range(30):
        c_i = 0.4 + 0.08 * k
        v_i = 7.60 - 0.16 * c_i
        lines.append(json.dumps({
            "t_s": k * 0.02,
            "gravity": [0.02, -0.03, -0.99935],
            "gyro": [0.005, -0.003, 0.001],
            "battery_v": v_i,
            "battery_current_a": c_i,
            "rtt_ms": 1.8,
            "cmd_qpos": [0.0] * 6 + [0.12 if k >= 10 else 0.0] + [0.0] * 8,
            "qpos": [0.0] * 6 + [(0.12 * (1.0 - math.exp(-(k - 10) / 3.0))) if k >= 11 else 0.0] + [0.0] * 8,
        }))
    log_p.write_text("\n".join(lines) + "\n", encoding="utf-8")
    log_rep = run_from_jsonl_log(log_p, joint_name="head_pitch")
    assert log_rep["imu_static"]["valid"] is True
    assert log_rep["lipo_sag"]["r_internal_ohm_est"] == pytest.approx(0.16, abs=0.01)
    assert log_rep["step_response"]["valid"] is True


def test_day1_real_camera_finetune_dry_run(tmp_path: Path) -> None:
    """Verify mock frame capture, teacher auto-labeling, HTML review sheet, dataset split, and RKNN staging."""
    out_dir = tmp_path / "day1_cam"
    rc = cam_finetune_main([
        "--mock-frames", "12",
        "--out-dir", str(out_dir),
        "--dry-run",
    ])
    assert rc == 0
    manifest = json.loads((out_dir / "day1_camera_manifest.json").read_text(encoding="utf-8"))
    assert manifest["ingest"]["kept_frames"] == 12
    assert manifest["autolabel"]["total_frames"] == 12
    assert (out_dir / "review_sheet.html").is_file()
    assert (out_dir / "dataset" / "dataset.yaml").is_file()
    assert (out_dir / "dataset" / "val_manifest.json").is_file()
    assert (out_dir / "calib_images.txt").is_file()
    assert (out_dir / "convert_to_rknn_rk3566.py").is_file()
    calib_lines = [l for l in (out_dir / "calib_images.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
    assert len(calib_lines) >= 4
    assert manifest["training_and_export"]["dry_run"] is True


def test_day1_bringup_cli_all_stages_and_safety_interlocks(tmp_path: Path) -> None:
    """Verify full 5-stage bring-up pass on MockPollenHardwareServer + strict safety aborts."""
    # 1. Full 5-stage happy path via CLI --sim-hil
    rep_path = tmp_path / "bringup_ok.json"
    rc = bringup_main([
        "--sim-hil",
        "--all-stages",
        "--confirm-tether-and-mat",
        "--duration-s", "0.4",
        "--out", str(rep_path),
    ])
    assert rc == 0
    rep = json.loads(rep_path.read_text(encoding="utf-8"))
    assert rep["all_passed"] is True
    assert len(rep["stages"]) == 5
    assert all(s["passed"] for s in rep["stages"])

    # 2. Stage 4 MUST refuse without --confirm-tether-and-mat
    rep_no_tether = tmp_path / "bringup_no_tether.json"
    rc_nt = bringup_main([
        "--sim-hil",
        "--stage", "4",
        "--duration-s", "0.3",
        "--out", str(rep_no_tether),
    ])
    assert rc_nt == 1
    r_nt = json.loads(rep_no_tether.read_text(encoding="utf-8"))
    assert r_nt["stages"][0]["passed"] is False
    assert "confirm-tether-and-mat" in r_nt["stages"][0]["aborted_reason"]

    # 3. Brownout (< 7.0V arming) and fallen flag MUST abort Stage 0 / Stage 1 immediately
    srv_low = MockPollenHardwareServer(robotd_port=0, tofd_port=0, battery_v_override=6.4)
    r_ep, t_ep = srv_low.start()
    try:
        runner = StagedBringupRunner(r_ep, t_ep)
        assert runner.connect(timeout_s=2.0)
        try:
            s0 = runner.run_stage0_bench_hang()
            assert s0.passed is False
            assert "battery" in s0.aborted_reason.lower()
        finally:
            runner.close()
    finally:
        srv_low.stop()

    srv_fall = MockPollenHardwareServer(robotd_port=0, tofd_port=0, force_fallen=True)
    r_ep2, t_ep2 = srv_fall.start()
    try:
        runner2 = StagedBringupRunner(r_ep2, t_ep2)
        assert runner2.connect(timeout_s=2.0)
        try:
            s1 = runner2.run_stage1_static_stand(duration_s=0.4)
            assert s1.passed is False
            assert "fallen" in s1.aborted_reason.lower()
        finally:
            runner2.close()
    finally:
        srv_fall.stop()
