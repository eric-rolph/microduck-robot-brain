"""Unit and integration tests for physical Microduck hardware calibration & C++20 robotd stack."""

from __future__ import annotations

import math
from pathlib import Path
import numpy as np
import pytest

from microduck_brain.autonomous_runtime import AutonomousMicroduckRuntime, RobotObservation
from microduck_brain.hardware_calibration import (
    DEFAULT_JOINT_NAMES_15,
    HardwareCalibration,
    estimate_battery_model,
    estimate_imu_bias,
    estimate_joint_backlash,
    estimate_joint_offsets,
    main as calib_main,
    run_sim_calibration,
    validate_calibration,
)
from scripts.build_cm4_bundle import collect_cm4_files

ROOT = Path(__file__).resolve().parents[1]


def test_imu_bias_estimation_and_gravity_alignment() -> None:
    """Estimated (roll, pitch) bias must rotate tilted level-stand gravity back to exact [0, 0, -1]."""
    true_roll = math.radians(3.4)
    true_pitch = math.radians(-2.7)
    cr, sr = math.cos(true_roll), math.sin(true_roll)
    cp, sp = math.cos(true_pitch), math.sin(true_pitch)
    # Forward tilt: g_meas = R_x(+r) @ R_y(+p) @ [0, 0, -1]
    gx_p, gz_p = -sp, -cp
    g_meas = np.array([gx_p, -sr * gz_p, cr * gz_p], dtype=np.float64)

    samples = np.repeat(g_meas[None, :], 25, axis=0)
    est_roll, est_pitch = estimate_imu_bias(samples)

    calib = HardwareCalibration(imu_roll_bias_rad=est_roll, imu_pitch_bias_rad=est_pitch)
    aligned = calib.apply_to_gravity(g_meas)
    np.testing.assert_allclose(aligned, np.array([0.0, 0.0, -1.0]), atol=1e-6)


def test_joint_offsets_and_roundtrip_transforms() -> None:
    """Encoder zero offsets subtract cleanly before policy inference and add back to servo targets."""
    nominal = np.linspace(-0.2, 0.2, 15)
    true_offset = np.linspace(-0.04, 0.04, 15)
    samples = np.repeat((nominal + true_offset)[None, :], 30, axis=0)
    est = estimate_joint_offsets(samples, nominal)
    np.testing.assert_allclose(est, true_offset, atol=1e-9)

    calib = HardwareCalibration(joint_zero_offsets_rad=est.tolist())
    q_policy = calib.apply_to_qpos(nominal + true_offset)
    np.testing.assert_allclose(q_policy, nominal, atol=1e-9)
    q_hw = calib.apply_to_targets(q_policy)
    np.testing.assert_allclose(q_hw, nominal + true_offset, atol=1e-9)


def test_joint_backlash_hysteresis_estimator() -> None:
    """Bidirectional sweep accurately recovers per-joint XL330 gear backlash width in degrees."""
    t = np.linspace(0.0, 4.0 * math.pi, 240)
    cmd = np.repeat((math.radians(9.0) * np.sin(t))[:, None], 3, axis=1)
    injected_deg = np.array([0.8, 1.6, 2.4])
    half_rad = np.radians(injected_deg) * 0.5

    meas = np.zeros_like(cmd)
    for j in range(3):
        pos = cmd[0, j]
        hb = half_rad[j]
        for k in range(len(t)):
            tgt = cmd[k, j]
            if tgt - pos > hb:
                pos = tgt - hb
            elif tgt - pos < -hb:
                pos = tgt + hb
            meas[k, j] = pos

    est_deg = estimate_joint_backlash(cmd, meas)
    np.testing.assert_allclose(est_deg, injected_deg, atol=0.12)


def test_battery_ols_sag_estimator() -> None:
    """OLS fit recovers 2S LiPo open-circuit voltage V_oc and internal resistance R_internal."""
    currents = np.array([0.5, 1.0, 2.0, 3.5, 4.5], dtype=np.float64)
    voltages = 8.20 - 0.145 * currents
    v_oc, r_int = estimate_battery_model(currents, voltages)
    assert math.isclose(v_oc, 8.20, abs_tol=1e-6)
    assert math.isclose(r_int, 0.145, abs_tol=1e-6)


def test_validate_calibration_flags_unsafe_hardware() -> None:
    """Safety validator rejects out-of-spec IMU tilt, slipped horn, worn gears, or weak battery."""
    healthy = run_sim_calibration(robot_id="duck_healthy", seed=7)
    rep_ok = validate_calibration(healthy)
    assert rep_ok.passed, f"Expected healthy sim calibration to pass: {rep_ok.errors}"

    broken = HardwareCalibration(
        robot_id="duck_broken",
        imu_roll_bias_rad=math.radians(11.0),
        joint_zero_offsets_rad=[math.radians(18.0)] + [0.0] * 14,
        joint_backlash_deg=[0.0, 3.6] + [0.5] * 13,
        battery_v_oc=6.4,
        battery_r_internal_ohm=0.62,
    )
    rep_bad = validate_calibration(broken)
    assert not rep_bad.passed
    assert len(rep_bad.errors) >= 5


def test_cli_sim_and_verify_roundtrip(tmp_path: Path) -> None:
    """`microduck-calibrate --sim` writes a valid JSON file that passes `--verify`."""
    out_json = tmp_path / "hardware_calibration.json"
    rc_sim = calib_main(["--sim", "--robot-id", "cm4_test_duck", "--output", str(out_json)])
    assert rc_sim == 0
    assert out_json.is_file()

    loaded = HardwareCalibration.load(out_json)
    assert loaded.robot_id == "cm4_test_duck"
    assert loaded.dof_count == 15
    assert loaded.joint_names == list(DEFAULT_JOINT_NAMES_15)

    rc_verify = calib_main(["--verify", str(out_json)])
    assert rc_verify == 0


def test_autonomous_runtime_applies_hardware_calibration() -> None:
    """AutonomousMicroduckRuntime removes IMU tilt bias & applies servo offsets transparently."""
    # Mount IMU with +6 deg roll bias
    roll_bias = math.radians(6.0)
    tilted_grav = np.array([0.0, math.sin(roll_bias), -math.cos(roll_bias)], dtype=np.float64)
    offsets = np.linspace(-0.03, 0.03, 15)
    calib = HardwareCalibration(
        robot_id="rt_calib_duck",
        imu_roll_bias_rad=roll_bias,
        imu_pitch_bias_rad=0.0,
        joint_zero_offsets_rad=offsets.tolist(),
    )

    rt_cal = AutonomousMicroduckRuntime(enable_duckmotion=False, calibration=calib)
    rt_raw = AutonomousMicroduckRuntime(enable_duckmotion=False, calibration=None)

    obs_raw_level = RobotObservation(
        qpos_15=rt_raw.default_q.copy(),
        qvel_15=np.zeros(15, dtype=np.float64),
        gyro_3=np.zeros(3, dtype=np.float64),
        grav_3=np.array([0.0, 0.0, -1.0], dtype=np.float64),
        now_s=0.02,
    )
    obs_tilted_with_offsets = RobotObservation(
        qpos_15=rt_cal.default_q + offsets,
        qvel_15=np.zeros(15, dtype=np.float64),
        gyro_3=np.zeros(3, dtype=np.float64),
        grav_3=tilted_grav,
        now_s=0.02,
    )

    res_raw = rt_raw.step_tick(obs_raw_level)
    res_cal = rt_cal.step_tick(obs_tilted_with_offsets)

    # Calibrated runtime should perceive near-zero tilt (upright) despite +6 deg IMU mount tilt
    assert rt_cal.world.tilt_deg < 1e-3
    # Outgoing servo targets must equal raw policy targets + hardware zero offsets
    np.testing.assert_allclose(res_cal.ctrl_target_15, res_raw.ctrl_target_15 + offsets, atol=1e-5)

    snap = rt_cal.get_dashboard_snapshot()
    assert snap["calibration_active"] is True
    assert snap["calibration_robot_id"] == "rt_calib_duck"


def test_cpp20_robotd_and_cm4_bundle_contracts() -> None:
    """Verify C++20 robotd headers, CMakeLists, and CM4 deployment bundle stay synchronized."""
    shm_hpp = (ROOT / "include" / "duck_shm.hpp").read_text(encoding="utf-8")
    runner_hpp = (ROOT / "include" / "onnx_policy_runner.hpp").read_text(encoding="utf-8")
    robotd_cpp = (ROOT / "src" / "robotd_main.cpp").read_text(encoding="utf-8")
    cmake = (ROOT / "CMakeLists.txt").read_text(encoding="utf-8")

    assert "MICRODUCK_NUM_DOFS = 15" in shm_hpp
    assert "float mouth_cmd" in shm_hpp
    assert "uint8_t balance_arrest" in shm_hpp
    assert "load_from_json" in runner_hpp
    assert "apply_imu_bias" in runner_hpp
    assert "MICRODUCK_WITH_ONNXRUNTIME" in runner_hpp
    assert "--calib" in robotd_cpp
    assert "--onnx" in robotd_cpp
    assert "--benchmark" in robotd_cpp
    safety_hpp = (ROOT / "include" / "safety_controller.hpp").read_text(encoding="utf-8")
    assert "SafetySupervisor" in robotd_cpp
    assert "balance_arrest_deg" in safety_hpp
    assert "ONNXRUNTIME_ROOT" in cmake

    rel_paths = {rel for _, rel in collect_cm4_files()}
    for expected in (
        "CMakeLists.txt",
        "include/duck_shm.hpp",
        "include/onnx_policy_runner.hpp",
        "src/robotd_main.cpp",
        "microduck_brain/hardware_calibration.py",
        "systemd/robotd.service",
    ):
        assert expected in rel_paths, f"Missing {expected} from CM4 deployment bundle"
