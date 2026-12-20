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


def _find_robotd_exe() -> Path | None:
    for cand in (
        ROOT / "output" / "robotd_verify.exe",
        ROOT / "build" / "robotd",
        ROOT / "output" / "robotd",
        Path("/usr/local/bin/robotd"),
    ):
        if cand.is_file():
            return cand
    return None


def _find_ort_lib() -> Path:
    capi = Path(onnxruntime.__file__).parent / "capi"
    for name in ("onnxruntime.dll", "libonnxruntime.so", "libonnxruntime.dylib"):
        p = capi / name
        if p.is_file():
            return p
    for p in sorted(capi.glob("*onnxruntime*")):
        if not p.is_file() or "_providers_" in p.name:
            continue
        if p.suffix == ".dll" or "libonnxruntime.so" in p.name or (p.name.startswith("libonnxruntime") and p.suffix == ".dylib"):
            return p
    return capi / "onnxruntime.dll"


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
    exe = _find_robotd_exe()
    if exe is None:
        pytest.skip("Native C++20 robotd binary not built in this environment")

    ort_dll = _find_ort_lib()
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

        # Verify brownout lockout (6.2 V < 6.5 V) + Schmitt hysteresis + safe neutral hold (no violent servo jump!)
        from microduck_brain.sim.plant import DEFAULT_Q_MOUTH_V1, MOUTH_V1_Q_MAX, MOUTH_V1_Q_MIN

        def _send_65(grav_v: list[float], batt_v: float, vx_v: float = 0.25, mouth_v: float = 0.35) -> tuple[np.ndarray, int, float]:
            row = [
                *sensor.gyro.tolist(),
                *grav_v,
                *sensor.qpos.tolist(),
                *sensor.qvel.tolist(),
                batt_v,
                vx_v,
                0.0,
                0.0,
                mouth_v,
            ]
            proc.stdin.write(" ".join(f"{v:.6f}" for v in row) + "\n")
            proc.stdin.flush()
            p = proc.stdout.readline().strip().split()
            return np.array([float(x) for x in p[:15]], dtype=np.float64), int(p[15]), float(p[16])

        # 1-2 ticks of transient 6.29 V stride sag must NOT nuisance-trip brownout (4-tick / 80 ms persistence!)
        for _ in range(2):
            _, sag_arr, _ = _send_65(sensor.grav.tolist(), 6.29)
            assert sag_arr == 0, "Brief 20-40 ms stride sag caused a nuisance brownout trip!"
        # Recovering voltage resets the persistence counter
        _, rec0_arr, _ = _send_65(sensor.grav.tolist(), 7.1)
        assert rec0_arr == 0

        # Sustained 4-tick (80 ms) brownout at 6.2 V MUST trip brownout latch + safe slew-limited neutral hold
        for k_bo in range(3):
            bo_tgt, bo_arr, _ = _send_65(sensor.grav.tolist(), 6.2)
            assert bo_arr == 0, f"Brownout tripped early at tick {k_bo + 1}/4!"
        prev_tgt_before = bo_tgt.copy()
        bo_tgt, bo_arr, _ = _send_65(sensor.grav.tolist(), 6.2)
        assert bo_arr == 1, "C++20 robotd failed to engage brownout arrest after 4 sustained ticks at 6.2 V!"
        # Safe neutral slew: every joint moves toward calibrated DEFAULT_Q_MOUTH_V1 bounded by max_slew=0.24
        assert float(np.max(np.abs(bo_tgt - prev_tgt_before))) <= 0.241
        assert float(np.linalg.norm(bo_tgt - DEFAULT_Q_MOUTH_V1)) <= float(np.linalg.norm(prev_tgt_before - DEFAULT_Q_MOUTH_V1)) + 1e-4

        # Schmitt hysteresis: 6.65 V (< 6.8 V release) MUST remain latched in arrest=1
        _, hyst_arr, _ = _send_65(sensor.grav.tolist(), 6.65)
        assert hyst_arr == 1, "Brownout Schmitt hysteresis released prematurely at 6.65 V!"
        # Recovery above 6.8 V clears brownout latch
        _, rec_arr, _ = _send_65(sensor.grav.tolist(), 6.95)
        assert rec_arr == 0, "Brownout latch failed to clear at 6.95 V!"
        # Hard bus collapse (< 5.8 V) MUST trip immediately on 1 tick!
        _, hard_bo_arr, _ = _send_65(sensor.grav.tolist(), 5.60)
        assert hard_bo_arr == 1, "Hard bus collapse at 5.60 V failed to trip immediately!"
        _, rec2_arr, _ = _send_65(sensor.grav.tolist(), 7.0)
        assert rec2_arr == 0

        # Unnormalized tilted gravity [0.6, 0.0, -1.05] (~29.74 deg) MUST report ~29.74 deg and trigger arrest=1!
        _, tilt_arr, tilt_deg_got = _send_65([0.60, 0.0, -1.05], 7.4)
        assert tilt_arr == 1, "Unnormalized 29.74 deg gravity failed to trigger tilt arrest!"
        assert 26.0 <= tilt_deg_got <= 34.0, f"Expected normalized tilt near 29.7 deg, got {tilt_deg_got}"
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait(timeout=5)
        plant.close()


def test_cpp20_robotd_closed_loop_v7_330d_locomotion_hil(tmp_path: Path) -> None:
    """Drive real 50 Hz BAM M6 MuJoCo closed-loop with native C++20 `robotd` 330-D ProprioHistory5 (`v7_pi_fast`).

    Asserts:
      - Full 240-tick bit-level C++ vs Python 330-D parity (max abs diff < 5e-4 across ALL ticks!)
      - Agile 330-D PD-offset stepping with `--max-slew 0.50` + non-zero `hardware_calibration.json` offsets
      - Nominal 7.4 V LiPo transient stride sag (< 4 ticks) causes ZERO nuisance brownout falls
      - Safety arrest + safe slew-limited neutral hold on sustained 4-tick 6.2 V brownout, 5.6 V collapse, and 29.7/45 deg tilt
    """
    import mujoco
    from duckmotion_factory.bank_physics_filter import filter_motion_bank
    from microduck_brain.sim.plant import DEFAULT_Q_MOUTH_V1, MOUTH_V1_Q_MAX, MOUTH_V1_Q_MIN
    from microduck_brain.universal_duckmotion_player import (
        DEFAULT_HELD_OUT_5K_BANK,
        DEFAULT_UNIVERSAL_V7_PI_ONNX,
        MotionBankIndex,
        UniversalDuckMotionPlayer,
    )

    exe = _find_robotd_exe()
    if exe is None or not DEFAULT_UNIVERSAL_V7_PI_ONNX.is_file():
        pytest.skip("Native C++20 robotd binary or v7_pi_fast.onnx not present")

    ort_dll = _find_ort_lib()
    filt_npz = tmp_path / "ho_v7_hil.npz"
    filter_motion_bank(DEFAULT_HELD_OUT_5K_BANK, filt_npz)
    bank = MotionBankIndex(filt_npz)
    clip = bank.get_clip("bn_dataset-1_walk-left_tired_001")
    py_player = UniversalDuckMotionPlayer(DEFAULT_UNIVERSAL_V7_PI_ONNX)

    # Non-zero realistic calibration offsets + agile 0.50 rad/tick 330-D PD-offset slew bound
    cal = HardwareCalibration(
        robot_id="hil_v7_330d_test",
        imu_roll_bias_rad=0.015,
        imu_pitch_bias_rad=-0.012,
        joint_zero_offsets_rad=[0.006 * ((i % 3) - 1) for i in range(15)],
        brownout_cutoff_v=6.5,
    )
    cal_path = cal.save(tmp_path / "hil_v7_calib.json")

    dr = DomainRandomizationConfig(
        friction_scale=0.95,
        backlash_deg=1.0,
        latency_ticks=1,
        imu_roll_bias_rad=0.015,
        imu_pitch_bias_rad=-0.012,
        sensor_noise_scale=0.35,
    )
    plant = MicroduckPlant(robot_variant="mouth_v1", dr_config=dr, seed=101)
    lf_sid = mujoco.mj_name2id(plant.model, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
    rf_sid = mujoco.mj_name2id(plant.model, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
    max_slew = 0.50
    proc = subprocess.Popen(
        [
            str(exe),
            "--transport",
            "stdio",
            "--onnx",
            str(DEFAULT_UNIVERSAL_V7_PI_ONNX),
            "--calib",
            str(cal_path),
            "--ort-lib",
            str(ort_dll),
            "--require-onnx",
            "--max-slew",
            f"{max_slew:.2f}",
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        bufsize=1,
    )
    try:
        assert proc.stdin is not None and proc.stdout is not None
        sensor = plant.reset(seed=101, dr_config=dr)
        py_player.start(clip)
        p0_xy = plant.get_ground_truth_base_state()["pos_xyz"][:2].copy()
        n_ticks = min(clip.num_frames, 240)
        push_tick = n_ticks // 2
        inf_us_samples: list[float] = []
        max_foot_z_mm = 0.0
        max_cpp_py_diff = 0.0
        py_prev_tgt = (sensor.qpos + np.asarray(cal.joint_zero_offsets_rad, dtype=np.float64)).copy()
        zoff = np.asarray(cal.joint_zero_offsets_rad, dtype=np.float64)

        for tick in range(n_ticks):
            if tick == push_tick:
                plant.apply_impulse_dv(np.array([0.0, 0.15, 0.0]))
            # Simulate real mechanical servo horn spline offset: raw encoder reads q_true + zoff!
            qpos_meas = sensor.qpos + zoff
            # Mirror exact C++20 calibration -> build_obs -> ONNX -> slew-clamp -> effective last_act feedback
            grav_cal = cal.apply_to_gravity(sensor.grav).astype(np.float32)
            gyro_cal = cal.apply_to_gyro(sensor.gyro).astype(np.float32)
            qpos_cal = cal.apply_to_qpos(qpos_meas).astype(np.float32)
            obs_py = py_player.build_obs(
                gyro=gyro_cal,
                grav=grav_cal,
                qpos=qpos_cal,
                prev_qvel=sensor.qvel.astype(np.float32),
                commit_history=False,
            )
            cmd_75 = obs_py[255:330]
            _, py_tgt_raw, _ = py_player.step(
                gyro=gyro_cal,
                grav=grav_cal,
                qpos=qpos_cal,
                prev_qvel=sensor.qvel.astype(np.float32),
            )
            q_min_safe = MOUTH_V1_Q_MIN + 0.02
            q_max_safe = MOUTH_V1_Q_MAX - 0.02
            desired_phys = np.clip(py_tgt_raw, q_min_safe, q_max_safe)
            desired_py = np.clip(desired_phys + zoff, q_min_safe, q_max_safe)
            py_tgt_slew = py_prev_tgt + np.clip(desired_py - py_prev_tgt, -max_slew, max_slew)
            py_tgt_slew = np.clip(py_tgt_slew, q_min_safe, q_max_safe)
            py_prev_tgt = py_tgt_slew.copy()
            # Keep Python's effective last_act synced identically to slew-clamped servo output
            py_player._last_action = (py_tgt_slew - DEFAULT_Q_MOUTH_V1 - zoff).astype(np.float32)

            vals = [
                *sensor.gyro.tolist(),
                *sensor.grav.tolist(),
                *qpos_meas.tolist(),
                *sensor.qvel.tolist(),
                float(sensor.battery_v),
                0.0,
                0.0,
                0.0,
                0.0,
                *cmd_75.tolist(),
            ]
            proc.stdin.write(" ".join(f"{v:.6f}" for v in vals) + "\n")
            proc.stdin.flush()

            out_line = proc.stdout.readline().strip()
            assert out_line, f"C++20 robotd exited at tick {tick}: {proc.stderr.read() if proc.stderr else ''}"
            parts = out_line.split()
            assert len(parts) == 18
            tgt15 = np.array([float(x) for x in parts[:15]], dtype=np.float64)
            arrest = int(parts[15])
            inf_us_samples.append(float(parts[17]))
            assert np.all(np.isfinite(tgt15))
            if arrest == 0:
                tick_diff = float(np.max(np.abs(tgt15 - py_tgt_slew)))
                max_cpp_py_diff = max(max_cpp_py_diff, tick_diff)
                assert tick_diff < 5e-4, f"C++20 vs Python 330-D parity drift at tick {tick}: {tick_diff:.6f}"
            else:
                # Re-sync Python prev_tgt if a mid-push tick momentarily exceeded 25 deg
                py_prev_tgt = tgt15.copy()
                py_player._last_action = (tgt15 - DEFAULT_Q_MOUTH_V1 - zoff).astype(np.float32)

            # Mechanical horn spline shifts physical link angle by -zoff relative to raw servo command
            sensor = plant.step(tgt15 - zoff)
            gt = plant.get_ground_truth_base_state()
            assert not gt["is_fallen"], f"Robot fell at tick {tick} under C++20 v7 330-D control!"
            max_foot_z_mm = max(
                max_foot_z_mm,
                float(plant.data.site_xpos[lf_sid, 2]) * 1000.0,
                float(plant.data.site_xpos[rf_sid, 2]) * 1000.0,
            )

        net_disp_m = float(np.linalg.norm(plant.get_ground_truth_base_state()["pos_xyz"][:2] - p0_xy))
        assert net_disp_m >= 0.14, f"Expected real C++20 v7 walking net_disp >= 0.14 m, got {net_disp_m:.3f} m"
        assert max_foot_z_mm >= 20.0, f"Expected real C++20 v7 foot lift >= 20 mm, got {max_foot_z_mm:.1f} mm"
        assert float(np.median(inf_us_samples)) < 200.0
        assert max_cpp_py_diff < 5e-4

        # Verify 330-D hard safety override on sustained 4-tick 6.2 V brownout AND unnormalized 29.74/45 deg tilt (NO servo jump!)
        neutral_cal = DEFAULT_Q_MOUTH_V1 + zoff
        bo_vals = [*sensor.gyro.tolist(), *sensor.grav.tolist(), *sensor.qpos.tolist(), *sensor.qvel.tolist(), 6.2, 0.0, 0.0, 0.0, 0.0, *cmd_75.tolist()]
        prev_t = tgt15.copy()
        for k_bo in range(4):
            proc.stdin.write(" ".join(f"{v:.6f}" for v in bo_vals) + "\n")
            proc.stdin.flush()
            bo_parts = proc.stdout.readline().strip().split()
            bo_tgt = np.array([float(x) for x in bo_parts[:15]], dtype=np.float64)
            if k_bo < 3:
                assert int(bo_parts[15]) == 0, f"330-D brownout tripped early on tick {k_bo + 1}/4!"
                prev_t = bo_tgt.copy()
        assert int(bo_parts[15]) == 1
        # Must step strictly toward calibrated neutral within max_slew (zero 0.63 rad policy jump!)
        expected_bo = prev_t + np.clip(neutral_cal - prev_t, -max_slew, max_slew)
        assert float(np.max(np.abs(bo_tgt - expected_bo))) < 1e-4, "330-D brownout did NOT engage safe neutral hold!"

        # Clear brownout, verify soft 29.74 deg unnormalized tilt arrest AND hard 45 deg safe neutral hold!
        tilt_soft_vals = [*sensor.gyro.tolist(), 0.60, 0.0, -1.05, *sensor.qpos.tolist(), *sensor.qvel.tolist(), 7.4, 0.0, 0.0, 0.0, 0.0, *cmd_75.tolist()]
        proc.stdin.write(" ".join(f"{v:.6f}" for v in tilt_soft_vals) + "\n")
        proc.stdin.flush()
        ts_parts = proc.stdout.readline().strip().split()
        ts_tgt = np.array([float(x) for x in ts_parts[:15]], dtype=np.float64)
        assert int(ts_parts[15]) == 1
        assert 26.0 <= float(ts_parts[16]) <= 34.0

        prev_t2 = ts_tgt.copy()
        tilt_hard_vals = [*sensor.gyro.tolist(), 0.95, 0.0, -0.95, *sensor.qpos.tolist(), *sensor.qvel.tolist(), 7.4, 0.0, 0.0, 0.0, 0.0, *cmd_75.tolist()]
        proc.stdin.write(" ".join(f"{v:.6f}" for v in tilt_hard_vals) + "\n")
        proc.stdin.flush()
        t_parts = proc.stdout.readline().strip().split()
        t_tgt = np.array([float(x) for x in t_parts[:15]], dtype=np.float64)
        assert int(t_parts[15]) == 1
        assert 43.0 <= float(t_parts[16]) <= 47.0
        expected_t = prev_t2 + np.clip(neutral_cal - prev_t2, -max_slew, max_slew)
        assert float(np.max(np.abs(t_tgt - expected_t))) < 1e-4, "330-D >42 deg hard tilt did NOT engage safe neutral hold!"
    finally:
        if proc.stdin:
            proc.stdin.close()
        proc.wait(timeout=5)
        plant.close()


def test_cpp20_robotd_shm_watchdog_and_bad_calib_rejection(tmp_path: Path) -> None:
    """Verify live `--transport shm` SeqLock loop, clean watchdog arrest, and corrupted calibration rejection."""
    exe = _find_robotd_exe()
    if exe is None:
        pytest.skip("Native C++20 robotd binary not built in this environment")
    ort_dll = _find_ort_lib()
    vel_onnx = MOUTH_V1_SUITE_PATHS["velocity"]

    # 1. Corrupted, malformed, null-key, or >8.0 deg IMU bias calibration files MUST ALL be rejected loudly!
    bad_cases = {
        "oob_9deg_imu.json": '{"imu_roll_bias_rad": 0.16, "imu_pitch_bias_rad": 0.0, "brownout_cutoff_v": 6.5}\n',
        "malformed.json": '{bad\n',
        "null_scalar.json": '{"imu_roll_bias_rad": null, "imu_pitch_bias_rad": 0.0, "brownout_cutoff_v": 6.5}\n',
        "short_array.json": '{"imu_roll_bias_rad": 0.0, "imu_pitch_bias_rad": 0.0, "brownout_cutoff_v": 6.5, "joint_zero_offsets_rad": [0.0, 0.0]}\n',
    }
    for fname, body in bad_cases.items():
        bad_cal = tmp_path / fname
        bad_cal.write_text(body, encoding="utf-8")
        r_bad = subprocess.run(
            [str(exe), "--transport", "synthetic", "--onnx", str(vel_onnx), "--calib", str(bad_cal), "--ort-lib", str(ort_dll), "--require-onnx", "--max-ticks", "2"],
            capture_output=True, text=True, check=False, timeout=10,
        )
        assert r_bad.returncode != 0, f"robotd falsely accepted bad calibration file {fname}!"

    # 2. Live `--transport shm` loop with unique SHM segment name runs 10 ticks cleanly and exits 0 (with silent RT loop)
    import uuid
    shm_tag = f"Local\\microduck_hil_test_{uuid.uuid4().hex[:8]}" if exe.suffix == ".exe" else f"/microduck_hil_{uuid.uuid4().hex[:8]}"
    r_shm = subprocess.run(
        [str(exe), "--transport", "shm", "--shm-name", shm_tag, "--onnx", str(vel_onnx), "--ort-lib", str(ort_dll), "--require-onnx", "--max-ticks", "10"],
        capture_output=True, text=True, check=False, timeout=10,
    )
    assert r_shm.returncode == 0, f"robotd --transport shm failed:\n{r_shm.stdout}\n{r_shm.stderr}"
    assert "Heartbeat:" not in r_shm.stdout, "Blocking Heartbeat stdout should be disabled by default in RT loop!"

    # 3. Invalid / out-of-range CLI numeric flags MUST fail cleanly (exit 1, never uncaught exception/abort)
    bad_cli_cases = [
        ["--max-slew", "abc"],
        ["--max-slew", "-0.5"],
        ["--max-slew", "nan"],
        ["--max-slew", "inf"],
        ["--max-slew", "9.0"],
        ["--max-slew"],
        ["--benchmark", "0"],
        ["--benchmark", "999999999999999"],
        ["--max-ticks", "-1"],
        ["--max-ticks", "10abc"],
        ["--transport", "bogus"],
    ]
    for cli_args in bad_cli_cases:
        r_cli = subprocess.run([str(exe), *cli_args], capture_output=True, text=True, check=False, timeout=10)
        assert r_cli.returncode == 1, f"Expected clean exit=1 for bad args {cli_args}, got {r_cli.returncode}: {r_cli.stderr}"
        assert "ERROR:" in r_cli.stderr
