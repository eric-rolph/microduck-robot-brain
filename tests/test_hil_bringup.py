"""Pre-arrival Hardware-in-the-Loop (HIL) bring-up verification suite.

Tests the exact physical Microduck Day-1 commands end-to-end against real 50 Hz BAM M6 MuJoCo
physics BEFORE hardware arrives:
  1. Live Pollen RK3566 JSON-RPC bring-up (`check_physical_duck` + `microduck-calibrate --live`)
     over TCP sockets backed by `MockPollenHardwareServer`.
  2. Hardware safety lockouts (brownout < 6.5 V and fallen safety flag) strictly fail pre-flight.
  3. True closed-loop C++20 `robotd` (`--transport stdio`) driving `MicroduckPlant` for 150 ticks
     (3.0 s) with non-zero IMU mounting bias, ±1 deg gear backlash, lateral impulse push, and
     brownout arrest injection.
"""

from __future__ import annotations

import math
from pathlib import Path
import subprocess

import numpy as np
import onnxruntime
import pytest

from microduck_brain.hardware_calibration import (
    HardwareCalibration,
    run_live_calibration,
    validate_calibration,
)
from microduck_brain.production_suite import MOUTH_V1_SUITE_PATHS
from microduck_brain.sim.plant import DomainRandomizationConfig, MicroduckPlant
from scripts.check_physical_duck import run_checks, run_rk3566_contract_check
from scripts.mock_pollen_robotd import MockPollenHardwareServer

ROOT = Path(__file__).resolve().parents[1]


def test_mock_pollen_day1_preflight_and_live_calibration(tmp_path: Path) -> None:
    """Rehearse Day-1 RK3566 pre-flight + live calibration over real TCP JSON-RPC sockets."""
    srv = MockPollenHardwareServer(
        robotd_port=0,
        tofd_port=0,
        imu_roll_bias_deg=2.2,
        imu_pitch_bias_deg=-1.5,
        backlash_deg=0.8,
    )
    r_ep, t_ep = srv.start()
    try:
        # 1. RK3566 robot.health + robot.stop contract check over real TCP
        assert run_rk3566_contract_check(r_ep, dry_run=False) is True

        # 2. Full 5-gate physical pre-flight check (including ToF 8x8 & non-locomotive actuation!)
        assert run_checks(r_ep, t_ep, dry_run=False, run_actuation=True) is True
        assert "quack" in srv.played_sounds
        assert "robot.subscribe" in srv.received_methods

        # 3. Place robot in level bench calibration hold (`robot.enable(False)`) so IMU mounting
        #    bias is measured statically (not counter-tilted by an uncalibrated RL balance loop!)
        from microduck_brain.pollen_bridge import PollenRobotdClient
        import time as _time
        cal_cli = PollenRobotdClient(r_ep)
        assert cal_cli.connect(timeout=2.0)
        try:
            cal_cli.enable(False)
        finally:
            cal_cli.close()
        _time.sleep(0.15)

        cal = run_live_calibration(endpoint=r_ep, robot_id="microduck_hil_day1", num_samples=25)
        rep = validate_calibration(cal)
        assert rep.passed, f"Live calibration failed validation: {rep.errors}"
        assert math.degrees(cal.imu_roll_bias_rad) == pytest.approx(2.2, abs=0.35)
        assert math.degrees(cal.imu_pitch_bias_rad) == pytest.approx(-1.5, abs=0.35)
        # Verify calibrated gravity nulls residual tilt to < 0.35 deg!
        corr_g = cal.apply_to_gravity(srv.sensor.grav)
        res_tilt_deg = math.degrees(math.acos(max(-1.0, min(1.0, float(-corr_g[2] / np.linalg.norm(corr_g))))))
        assert res_tilt_deg < 0.35
        saved = cal.save(tmp_path / "day1_calib.json")
        assert saved.is_file()
    finally:
        srv.stop()


def test_mock_pollen_brownout_and_fallen_safety_lockouts() -> None:
    """Verify physical pre-flight strictly blocks operation on < 6.5V brownout or fallen flag."""
    srv_low = MockPollenHardwareServer(robotd_port=0, tofd_port=0, battery_v_override=6.2)
    r_ep, t_ep = srv_low.start()
    try:
        assert run_checks(r_ep, t_ep, dry_run=False, run_actuation=False) is False
    finally:
        srv_low.stop()

    srv_fall = MockPollenHardwareServer(robotd_port=0, tofd_port=0, force_fallen=True)
    r_ep2, t_ep2 = srv_fall.start()
    try:
        assert run_checks(r_ep2, t_ep2, dry_run=False, run_actuation=False) is False
    finally:
        srv_fall.stop()


def test_cpp20_robotd_closed_loop_mujoco_hil(tmp_path: Path) -> None:
    """Drive canonical 50 Hz MuJoCo BAM M6 physics closed-loop with native C++20 `robotd` ONNX."""
    exe = ROOT / "output" / "robotd_verify.exe"
    if not exe.is_file():
        pytest.skip("Native C++20 robotd_verify.exe not built in this environment")

    ort_dll = Path(onnxruntime.__file__).parent / "capi" / "onnxruntime.dll"
    vel_onnx = MOUTH_V1_SUITE_PATHS["velocity"]
    roll_bias_deg, pitch_bias_deg = 1.8, -1.4
    cal = HardwareCalibration(
        robot_id="hil_cpp_test",
        imu_roll_bias_rad=math.radians(roll_bias_deg),
        imu_pitch_bias_rad=math.radians(pitch_bias_deg),
        brownout_cutoff_v=6.5,
    )
    cal_path = cal.save(tmp_path / "hil_calib.json")

    dr = DomainRandomizationConfig(
        backlash_deg=1.0,
        imu_roll_bias_rad=math.radians(roll_bias_deg),
        imu_pitch_bias_rad=math.radians(pitch_bias_deg),
        sensor_noise_scale=0.15,
    )
    plant = MicroduckPlant(robot_variant="mouth_v1", dr_config=dr, seed=7)
    proc = subprocess.Popen(
        [
            str(exe),
            "--transport",
            "stdio",
            "--onnx",
            str(vel_onnx),
            "--calib",
            str(cal_path),
            "--ort-lib",
            str(ort_dll),
            "--require-onnx",
            "--max-slew",
            "0.24",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    try:
        assert proc.stdin is not None and proc.stdout is not None
        sensor = plant.reset(seed=7, dr_config=dr)
        p0_x = float(plant.get_ground_truth_base_state()["pos_xyz"][0])
        inf_us_samples: list[float] = []

        # 150 closed-loop 50 Hz ticks (3.0 s) with forward velocity command + mid-walk lateral push
        for tick in range(150):
            if tick == 60:
                plant.apply_impulse_dv(np.array([0.0, 0.15, 0.0]))
            vx_cmd = 0.22 if tick >= 10 else 0.0
            vals = [
                *sensor.gyro.tolist(),
                *sensor.grav.tolist(),
                *sensor.qpos.tolist(),
                *sensor.qvel.tolist(),
                float(sensor.battery_v),
                vx_cmd,
                0.0,
                0.0,
                0.0,
            ]
            proc.stdin.write(" ".join(f"{v:.6f}" for v in vals) + "\n")
            proc.stdin.flush()

            out_line = proc.stdout.readline().strip()
            assert out_line, f"C++20 robotd exited prematurely at tick {tick}: {proc.stderr.read() if proc.stderr else ''}"
            parts = out_line.split()
            assert len(parts) == 18
            tgt15 = np.array([float(x) for x in parts[:15]], dtype=np.float64)
            arrest = int(parts[15])
            inf_us = float(parts[17])
            assert np.all(np.isfinite(tgt15))
            assert arrest == 0, f"Unexpected balance arrest at tick {tick} (tilt={parts[16]} deg)"
            inf_us_samples.append(inf_us)

            sensor = plant.step(tgt15)
            gt = plant.get_ground_truth_base_state()
            assert not gt["is_fallen"], f"Robot fell at tick {tick} under C++20 robotd closed-loop control!"

        travel_x = float(plant.get_ground_truth_base_state()["pos_xyz"][0]) - p0_x
        assert travel_x > 0.22, f"Expected forward walking travel > 0.22 m under C++20 robotd, got {travel_x:.3f} m"
        assert float(np.median(inf_us_samples)) < 1000.0

        # Verify brownout lockout (6.2 V < 6.5 V) immediately triggers arrest=1 inside C++20 robotd!
        brownout_vals = [
            *sensor.gyro.tolist(),
            *sensor.grav.tolist(),
            *sensor.qpos.tolist(),
            *sensor.qvel.tolist(),
            6.2,
            0.25,
            0.0,
            0.0,
            0.0,
        ]
        proc.stdin.write(" ".join(f"{v:.6f}" for v in brownout_vals) + "\n")
        proc.stdin.flush()
        bo_parts = proc.stdout.readline().strip().split()
        assert int(bo_parts[15]) == 1, "C++20 robotd failed to engage balance/brownout arrest at 6.2 V!"
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait(timeout=5)
        plant.close()
