"""Unit tests for MuJoCo simulation physics fixes across ExactBamPlant, MicroduckPlant, and MicroduckMuJoCoEnv."""

from __future__ import annotations

import math

import mujoco
import numpy as np
import pytest

from microduck_brain.duckmotion_onnx_compiler import OFFICIAL_DEFAULT_POSE
from microduck_brain.hardware_calibration import HardwareCalibration, estimate_imu_bias
from microduck_brain.sim.bam_actuator import BamM6Config
from microduck_brain.sim.env import MicroduckMuJoCoEnv
from microduck_brain.sim.exact_bam_plant import ExactBamPlant, PlantRandomization
from microduck_brain.sim.plant import (
    WORLD_DOWN,
    DomainRandomizationConfig,
    MicroduckPlant,
)


def test_exact_bam_plant_friction_scale_honored_on_contacts() -> None:
    """ExactBamPlant friction_scale < 1.0 must propagate to actual MuJoCo data.contact.friction."""
    p_nom = ExactBamPlant(randomization=PlantRandomization(friction_scale=1.0))
    p_low = ExactBamPlant(randomization=PlantRandomization(friction_scale=0.5))

    for _ in range(8):
        p_nom.step_control(OFFICIAL_DEFAULT_POSE)
        p_low.step_control(OFFICIAL_DEFAULT_POSE)

    assert p_nom.data.ncon > 0 and p_low.data.ncon > 0
    foot_gids = {
        mujoco.mj_name2id(p_low.model, mujoco.mjtObj.mjOBJ_GEOM, n)
        for n in ("left_foot_collision", "right_foot_collision")
    }
    low_foot_mu = [
        float(p_low.data.contact[ci].friction[0])
        for ci in range(int(p_low.data.ncon))
        if int(p_low.data.contact[ci].geom1) in foot_gids or int(p_low.data.contact[ci].geom2) in foot_gids
    ]
    assert len(low_foot_mu) > 0
    for mu in low_foot_mu:
        assert mu == pytest.approx(0.5, abs=1e-6)

    # Verify in-place apply_randomization recovers cleanly from 0.0 -> 0.5 -> 1.2 without ratio drift
    p_low.apply_randomization(PlantRandomization(friction_scale=0.0))
    p_low.apply_randomization(PlantRandomization(friction_scale=0.5))
    p_low.step_control(OFFICIAL_DEFAULT_POSE)
    assert any(
        float(p_low.data.contact[ci].friction[0]) == pytest.approx(0.5, abs=1e-6)
        for ci in range(int(p_low.data.ncon))
    )
    p_low.apply_randomization(PlantRandomization(friction_scale=1.2))
    p_low.step_control(OFFICIAL_DEFAULT_POSE)
    assert any(
        float(p_low.data.contact[ci].friction[0]) == pytest.approx(1.2, abs=1e-6)
        for ci in range(int(p_low.data.ncon))
    )


def test_microduck_plant_zero_qacc_and_imu_accel_time_skew() -> None:
    """After step(), qacc, xmat/xpos, and imu_accel must reflect the exact post-step state with zero 5 ms skew."""
    plant = MicroduckPlant(
        robot_variant="mouth_v1",
        dr_config=DomainRandomizationConfig(sensor_noise_scale=0.0),
        seed=0,
    )
    try:
        plant.reset(seed=0)
        plant.apply_impulse_dv(np.array([0.30, -0.25, 0.15]))
        tgt = plant.default_qpos.copy()
        tgt[2] += 0.25
        tgt[3] += 0.20
        tgt[12] -= 0.25
        for _ in range(4):
            sensor = plant.step(tgt)

        # Position in xpos must match qpos (no 5 ms lag behind integration)
        np.testing.assert_allclose(
            plant.data.xpos[plant.trunk_body_id],
            plant.data.qpos[plant.trunk_qadr : plant.trunk_qadr + 3],
            atol=1e-12,
        )

        # Returned sensor.accel must match MuJoCo imu_accel sensor at the same post-step instant
        acc_id = mujoco.mj_name2id(plant.model, mujoco.mjtObj.mjOBJ_SENSOR, "imu_accel")
        acc_adr = int(plant.model.sensor_adr[acc_id])
        mj_imu_accel = plant.data.sensordata[acc_adr : acc_adr + 3].copy()
        np.testing.assert_allclose(sensor.accel, mj_imu_accel, atol=1e-10)

        # Re-evaluating mj_forward after step() must leave qacc and imu_accel unchanged (zero skew)
        qacc_after_step = plant.data.qacc.copy()
        mujoco.mj_forward(plant.model, plant.data)
        np.testing.assert_allclose(plant.data.qacc, qacc_after_step, atol=1e-12)
        np.testing.assert_allclose(plant.data.sensordata[acc_adr : acc_adr + 3], sensor.accel, atol=1e-10)
    finally:
        plant.close()


def test_imu_bias_rot_and_hardware_calibration_roundtrip_zero_residual() -> None:
    """Simultaneous non-zero roll & pitch biases in MicroduckPlant must invert cleanly to ~0 deg residual."""
    roll_b = math.radians(12.5)
    pitch_b = math.radians(-9.3)
    dr = DomainRandomizationConfig(
        imu_roll_bias_rad=roll_b,
        imu_pitch_bias_rad=pitch_b,
        sensor_noise_scale=0.0,
    )
    plant = MicroduckPlant(robot_variant="mouth_v1", dr_config=dr, seed=42)
    try:
        # Tilt trunk dynamically so true gravity is non-vertical, testing full 3D SO(3) non-commutativity
        plant.apply_impulse_dv(np.array([0.20, 0.18, 0.0]))
        tgt = plant.default_qpos.copy()
        tgt[4] += 0.12
        tgt[14] -= 0.12
        tgt[1] += 0.08
        tgt[11] += 0.08
        sensor = plant.step(tgt)

        rot = plant.data.xmat[plant.trunk_body_id].reshape(3, 3)
        grav_true = rot.T @ WORLD_DOWN

        cal = HardwareCalibration(imu_roll_bias_rad=roll_b, imu_pitch_bias_rad=pitch_b)
        grav_recovered = cal.apply_to_gravity(sensor.grav)
        cos_err = float(
            np.clip(
                np.dot(grav_recovered, grav_true)
                / (np.linalg.norm(grav_recovered) * np.linalg.norm(grav_true)),
                -1.0,
                1.0,
            )
        )
        ang_err_deg = math.degrees(math.acos(cos_err))
        assert ang_err_deg < 1e-6, f"Expected ~0 deg roundtrip residual, got {ang_err_deg:.6f} deg"

        # Level gravity roundtrip through estimate_imu_bias -> apply_to_gravity
        plant.reset(seed=42)
        s0 = plant.get_sensor_packet()
        est_r, est_p = estimate_imu_bias(s0.grav[None, :])
        cal_est = HardwareCalibration(imu_roll_bias_rad=est_r, imu_pitch_bias_rad=est_p)
        aligned = cal_est.apply_to_gravity(s0.grav)
        np.testing.assert_allclose(aligned, np.array([0.0, 0.0, -1.0]), atol=1e-6)
    finally:
        plant.close()


def test_pwm_and_rotor_inertia_limited_backlash_traversal() -> None:
    """Inside backlash deadband, _gear_center_q must advance at PWM/rotor-inertia speed, not full 20.2 rad/s."""
    dr = DomainRandomizationConfig(backlash_deg=3.0, sensor_noise_scale=0.0)
    p_tiny = MicroduckPlant(robot_variant="mouth_v1", dr_config=dr, seed=0)
    p_full = MicroduckPlant(robot_variant="mouth_v1", dr_config=dr, seed=0)
    try:
        j_idx = 7  # head_yaw (unloaded rotary joint)
        for p in (p_tiny, p_full):
            p.reset(seed=0)
            p._gear_center_q[j_idx] = float(p.data.qpos[p.qadr[j_idx]])
            p._gear_motor_vel[j_idx] = 0.0

        q_start = float(p_tiny.data.qpos[p_tiny.qadr[j_idx]])
        tgt_tiny = p_tiny.default_qpos.copy()
        tgt_tiny[j_idx] = q_start + 0.015  # ~0.86% PWM (< half-deadband 0.02618 rad)
        p_tiny._step_bam_substep(tgt_tiny)
        step_tiny = float(p_tiny._gear_center_q[j_idx] - q_start)

        tgt_full = p_full.default_qpos.copy()
        tgt_full[j_idx] = q_start + 1.50  # ~86% PWM
        p_full._step_bam_substep(tgt_full)
        step_full = float(p_full._gear_center_q[j_idx] - q_start)

        # Tiny PWM must NOT teleport by 0.015 rad (or 0.101 rad) in one 5 ms substep
        assert 0.0 < step_tiny < 0.001, f"Tiny PWM moved too fast in 5 ms: {step_tiny:.6f} rad"
        # Full PWM accelerates significantly faster yet remains rotor-inertia limited (< 0.101 rad jump)
        assert step_full > 10.0 * step_tiny
        assert step_full < 0.020, f"Full PWM ignored rotor inertia: {step_full:.6f} rad"
    finally:
        p_tiny.close()
        p_full.close()


def test_battery_current_clamp_and_rc_bus_filter() -> None:
    """motor_currents must be clamped before discharge sum, and battery_v must be RC-damped (tau ~ 10 ms)."""
    dr = DomainRandomizationConfig(
        battery_v_oc=7.4,
        battery_r_int=0.35,
        battery_quiescent_a=0.35,
        backlash_deg=0.0,
        sensor_noise_scale=0.0,
    )
    plant = MicroduckPlant(robot_variant="mouth_v1", dr_config=dr, seed=0)
    try:
        plant.reset(seed=0)
        # Inject strong negative velocity so unconstrained (pwm*V - kt*qd)/R would exceed vin/R
        plant.data.qvel[plant.dadr] = -15.0
        tgt = plant.data.qpos[plant.qadr] + 2.0  # saturates pwm = +1.0 on all DOFs
        plant._step_bam_substep(tgt)

        # Clamped total discharge current cannot exceed n_dof * min(V/R, 2.8) + quiescent
        max_possible_i = dr.battery_quiescent_a + plant.n_dof * min(7.4 / plant.p["R"], 2.8)
        assert plant.battery_current_a <= max_possible_i + 1e-6

        # RC bus filter prevents instantaneous 1-step collapse and 200 Hz ping-pong under steady load
        plant.reset(seed=0)
        v_trace = [plant.battery_v]
        tgt_heavy = plant.default_qpos + 1.5
        for _ in range(20):
            plant._step_bam_substep(tgt_heavy)
            v_trace.append(plant.battery_v)
        # First 5 ms step must move only ~39% toward steady-state sag (not 100% jump to v_min=6.0)
        assert v_trace[1] > 6.3, f"battery_v collapsed instantaneously on 1st substep: {v_trace[1]:.3f} V"
        # Monotonic RC decay (no 200 Hz ping-pong reversals!)
        diffs = np.diff(v_trace)
        assert np.all(diffs <= 1e-4), f"200 Hz battery voltage ping-pong detected: {v_trace}"
    finally:
        plant.close()


def test_condim4_and_settled_reset_grf_equilibrium() -> None:
    """Foot/floor contacts must use condim=4 and reset() must settle GRF within 5% of mg with max|qvel|<1e-3."""
    for variant in ("mouth_v1", "legacy_14"):
        p = MicroduckPlant(robot_variant=variant, seed=0)
        try:
            assert int(p.model.geom_condim[p.floor_geom_id]) == 4
            assert int(p.model.geom_condim[p.left_foot_geom_id]) == 4
            assert int(p.model.geom_condim[p.right_foot_geom_id]) == 4
        finally:
            p.close()

    plant = MicroduckPlant(robot_variant="mouth_v1", seed=0)
    try:
        mg = float(np.sum(plant.model.body_mass)) * 9.81
        lf, rf = plant.get_foot_normal_forces()
        assert lf > 1.0 and rf > 1.0
        assert abs((lf + rf) - mg) / mg <= 0.05, f"GRF {(lf + rf):.3f} N differs from mg={mg:.3f} N"
        lr_asym = abs(lf - rf) / (0.5 * (lf + rf))
        assert lr_asym < 0.05, f"L/R foot GRF asymmetry too high: {lr_asym * 100:.2f}%"
        assert float(np.max(np.abs(plant.data.qvel))) < 1e-3
        # Contact dim must reflect condim=4 torsional friction
        assert any(int(plant.data.contact[ci].dim) == 4 for ci in range(int(plant.data.ncon)))
    finally:
        plant.close()


def test_sloped_floor_downhill_not_spuriously_fallen() -> None:
    """Walking downhill on a sloped DR floor must evaluate height relative to z_floor(x, y)."""
    dr = DomainRandomizationConfig(
        floor_slope_pitch_rad=math.radians(5.0),
        floor_slope_roll_rad=math.radians(2.0),
    )
    plant = MicroduckPlant(robot_variant="mouth_v1", dr_config=dr, seed=0)
    try:
        gt0 = plant.get_ground_truth_base_state()
        assert gt0["is_fallen"] is False
        lf, rf = plant.get_foot_normal_forces()
        assert lf > 1.0 and rf > 1.0

        # Place upright duck 2.5 m downhill where world z < 0 (below 0.055 m!), yet 0.118 m above sloped floor
        z_downhill = plant.get_floor_height_at(2.5, 0.0)
        assert z_downhill < -0.15
        plant.data.qpos[plant.trunk_qadr : plant.trunk_qadr + 3] = [2.5, 0.0, z_downhill + 0.118]
        plant.data.qpos[plant.trunk_qadr + 3 : plant.trunk_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(plant.model, plant.data)
        gt_down = plant.get_ground_truth_base_state()
        assert gt_down["pos_xyz"][2] < 0.0
        assert gt_down["is_fallen"] is False

        # Genuine collapse 3 cm above the sloped floor (both downhill and uphill) MUST still trigger is_fallen
        plant.data.qpos[plant.trunk_qadr + 2] = z_downhill + 0.030
        mujoco.mj_forward(plant.model, plant.data)
        assert plant.get_ground_truth_base_state()["is_fallen"] is True

        z_uphill = plant.get_floor_height_at(-2.5, 0.0)
        assert z_uphill > 0.15
        plant.data.qpos[plant.trunk_qadr : plant.trunk_qadr + 3] = [-2.5, 0.0, z_uphill + 0.030]
        mujoco.mj_forward(plant.model, plant.data)
        assert plant.get_ground_truth_base_state()["is_fallen"] is True
    finally:
        plant.close()


def test_mujoco_env_battery_voltage_wiring_both_modes() -> None:
    """MicroduckMuJoCoEnv must wire bam.battery_voltage into use_exact_bam=True and scale gains in False."""
    # 1. use_exact_bam=True respects BamM6Config battery voltage instead of hardcoding 7.4 V
    env_hi = MicroduckMuJoCoEnv(
        use_backlash=True,
        use_exact_bam=True,
        bam_config=BamM6Config(v_open_circuit=8.2, v_min=6.0, r_internal_batt=0.0, delay_steps=0),
    )
    env_lo = MicroduckMuJoCoEnv(
        use_backlash=True,
        use_exact_bam=True,
        bam_config=BamM6Config(v_open_circuit=6.2, v_min=6.0, r_internal_batt=0.0, delay_steps=0),
    )
    env_hi.reset(randomize_noise=0.0, seed=0)
    env_lo.reset(randomize_noise=0.0, seed=0)

    action = np.full(14, 0.8, dtype=np.float32)
    env_hi.step(action)
    env_lo.step(action)
    assert float(np.max(np.abs(env_hi.bam.last_torques))) > float(np.max(np.abs(env_lo.bam.last_torques))) * 1.25
    assert float(env_hi.model.actuator_forcerange[0, 1]) > float(env_lo.model.actuator_forcerange[0, 1]) * 1.25

    # Under non-zero internal resistance, dynamic sag lowers battery_voltage and scales down exact-BAM torque
    env_sag = MicroduckMuJoCoEnv(
        use_backlash=True,
        use_exact_bam=True,
        bam_config=BamM6Config(v_open_circuit=8.2, v_min=6.0, r_internal_batt=0.18, delay_steps=0),
    )
    env_sag.reset(randomize_noise=0.0, seed=0)
    _, _, _, _, info_sag = env_sag.step(action)
    assert info_sag["battery_voltage"] < 8.2
    assert float(np.max(np.abs(env_sag.bam.last_torques))) < float(np.max(np.abs(env_hi.bam.last_torques)))

    # 2. use_exact_bam=False reads servo coordinates (no false 6.67 V backlash sag) and scales kp/forcerange
    env_pos = MicroduckMuJoCoEnv(use_backlash=True, use_exact_bam=False)
    env_pos.reset(randomize_noise=0.0, seed=0)
    _, _, term, _, info = env_pos.step(np.zeros(14, dtype=np.float32))
    assert not term
    assert info["battery_voltage"] > 7.8, f"False backlash torque caused spurious sag: {info['battery_voltage']:.3f} V"
    expected_v_scale = env_pos.bam.battery_voltage / env_pos.bam.cfg.v_nominal
    assert float(env_pos.model.actuator_gainprm[0, 0]) == pytest.approx(
        env_pos.bam.cfg.kp * expected_v_scale, rel=0.05
    )


def test_sloped_floor_clears_sameframe_and_verifies_normal() -> None:
    """Sloped DR resets must clear floor geom_sameframe (MuJoCo 3.10 parity), verify normals, and restore flat."""
    plant = MicroduckPlant(robot_variant="mouth_v1", seed=0)
    try:
        flat_sf = int(plant._flat_floor_sameframe)
        cases = [
            (math.radians(8.0), 0.0),
            (math.radians(-8.0), 0.0),
            (0.0, math.radians(6.0)),
            (0.0, math.radians(-6.0)),
            (math.radians(5.0), math.radians(-4.0)),
            (math.radians(-5.0), math.radians(4.0)),
        ]
        for pitch, roll in cases:
            dr = DomainRandomizationConfig(floor_slope_pitch_rad=pitch, floor_slope_roll_rad=roll)
            plant.reset(seed=101, dr_config=dr)
            assert int(plant.model.geom_sameframe[plant.floor_geom_id]) == int(mujoco.mjtSameFrame.mjSAMEFRAME_NONE)
            expected = np.array(
                [math.sin(pitch) * math.cos(roll), -math.sin(roll), math.cos(pitch) * math.cos(roll)],
                dtype=np.float64,
            )
            normal = plant.data.geom_xmat[plant.floor_geom_id].reshape(3, 3)[:, 2]
            np.testing.assert_allclose(normal, expected, rtol=0.0, atol=1e-9)
            lf, rf = plant.get_foot_normal_forces()
            assert lf > 1.0 and rf > 1.0

        # Resetting back to flat restores original sameframe flag and [0, 0, 1] normal
        plant.reset(seed=101, dr_config=DomainRandomizationConfig(floor_slope_pitch_rad=0.0, floor_slope_roll_rad=0.0))
        assert int(plant.model.geom_sameframe[plant.floor_geom_id]) == flat_sf
        normal_flat = plant.data.geom_xmat[plant.floor_geom_id].reshape(3, 3)[:, 2]
        np.testing.assert_allclose(normal_flat, [0.0, 0.0, 1.0], rtol=0.0, atol=1e-9)

        # Non-finite angles must fail fast with ValueError
        for bad_angle in (math.nan, math.inf, -math.inf):
            with pytest.raises(ValueError, match="finite"):
                plant.apply_domain_randomization(DomainRandomizationConfig(floor_slope_pitch_rad=bad_angle))
            with pytest.raises(ValueError, match="finite"):
                plant.apply_domain_randomization(DomainRandomizationConfig(floor_slope_roll_rad=bad_angle))

        # Missing floor with nonzero slope must fail fast with RuntimeError
        saved_gid = plant.floor_geom_id
        try:
            plant.floor_geom_id = -1
            with pytest.raises(RuntimeError, match="without a floor"):
                plant.apply_domain_randomization(DomainRandomizationConfig(floor_slope_pitch_rad=math.radians(5.0)))
        finally:
            plant.floor_geom_id = saved_gid
    finally:
        plant.close()
