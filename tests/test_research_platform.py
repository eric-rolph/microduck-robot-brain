"""Comprehensive tests for the Microduck Stanford-grade research platform deliverables.

Covers:
  1. Canonical 15-DOF & 14-DOF `MicroduckPlant` (BAM M6, real battery voltage sag,
     physical backlash, configurable latency, deterministic seeding, zero teleport).
  2. Verified `gymnasium.Env` suite (`check_env`, `SyncVectorEnv`, `LocomotionMetricsWrapper`).
  3. Causal `ContactGatedKinematicEKF` (mj_jacSite + zero-slip stance constraint, zero GT leakage).
  4. Pluggable `LowLevelController` protocols (`OnnxPolicyController`, `CapturePointBalanceController`).
  5. Whole-body locomotion mechanics (CoM, ZMP/CoP, ICP, Angular Momentum, Mech/Elec CoT, slip).
  6. `microduck-bench` multi-seed evaluation, true binary-search push envelope, Markdown/LaTeX export.
  7. `EpisodeRecorder` lossless robomimic HDF5 & LeRobot v2 Parquet exports.
  8. Honest excitation-trajectory `SystemIdentifier` (IMU bias, battery R_int, latency, backlash, R^2).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import gymnasium as gym
from gymnasium.utils.env_checker import check_env
import h5py
import numpy as np
import pytest

import microduck_brain.envs as menvs
from microduck_brain.benchmark.suite import (
    bootstrap_ci95,
    format_comparison_latex,
    format_comparison_markdown,
    run_binary_search_push_envelope,
    run_velocity_tracking_suite,
)
from microduck_brain.controllers.baselines import CapturePointBalanceController, OnnxPolicyController
from microduck_brain.datasets.recorder import EpisodeRecorder
from microduck_brain.estimators.kinematic_ekf import ContactGatedKinematicEKF
from microduck_brain.interfaces import LowLevelController, StateEstimator
from microduck_brain.metrics.locomotion import (
    LocomotionMetricsComputer,
    convex_hull_2d,
    signed_distance_to_polygon,
)
from microduck_brain.production_suite import MOUTH_V1_SUITE_PATHS
from microduck_brain.sim.exact_bam_plant import CONTROL_DT_S
from microduck_brain.sim.plant import DomainRandomizationConfig, MicroduckPlant
from microduck_brain.sysid.identifier import SystemIdentifier


def test_canonical_plant_determinism_and_battery_sag():
    dr = DomainRandomizationConfig(
        friction_scale=0.85,
        backlash_deg=1.0,
        latency_ticks=1,
        battery_v_oc=7.8,
        battery_r_int=0.18,
        sensor_noise_scale=0.5,
    )
    p1 = MicroduckPlant(robot_variant="mouth_v1", dr_config=dr, seed=123)
    p2 = MicroduckPlant(robot_variant="mouth_v1", dr_config=dr, seed=123)
    s1 = p1.reset(seed=123)
    s2 = p2.reset(seed=123)
    assert np.allclose(s1.qpos, s2.qpos)
    for k in range(12):
        tgt = p1.default_qpos.copy()
        tgt[7] += 0.25 * math.sin(0.3 * k)
        s1 = p1.step(tgt)
        s2 = p2.step(tgt)
    assert np.allclose(s1.qpos, s2.qpos, atol=1e-7)
    assert np.allclose(s1.gyro, s2.gyro, atol=1e-7)
    # Real electrical load sag: V_bus strictly <= V_oc when motors draw current
    assert s1.battery_current_a > dr.battery_quiescent_a
    assert s1.battery_v < dr.battery_v_oc
    p1.close()
    p2.close()


@pytest.mark.parametrize(
    "env_id",
    [
        "MicroduckVelocity-v0",
        "MicroduckPushRecovery-v0",
        "MicroduckMotionTrack-v0",
        "MicroduckSoccer-v0",
    ],
)
def test_gymnasium_check_env_all_tasks(env_id: str):
    env = gym.make(env_id)
    check_env(env.unwrapped, skip_render_check=True)
    env.close()


def test_sync_vector_env_compatibility():
    vec = gym.vector.SyncVectorEnv([lambda: gym.make("MicroduckVelocity-v0") for _ in range(2)])
    obs, _ = vec.reset(seed=9)
    assert obs.shape == (2, 65)
    nxt, rew, term, trunc, _ = vec.step(np.zeros((2, 15), dtype=np.float32))
    assert nxt.shape == (2, 65)
    assert rew.shape == (2,)
    vec.close()


def test_convex_hull_and_support_polygon_signed_distance():
    pts = np.array([[0.0, 0.0], [1.0, 0.0], [1.0, 1.0], [0.0, 1.0], [0.5, 0.5]])
    hull = convex_hull_2d(pts)
    assert len(hull) == 4
    assert math.isclose(signed_distance_to_polygon(np.array([0.5, 0.5]), hull), 0.5, abs_tol=1e-6)
    assert signed_distance_to_polygon(np.array([1.5, 0.5]), hull) < -0.49
    # Empty hull (flight) returns NaN rather than corrupting stance averages with -1.0
    assert math.isnan(signed_distance_to_polygon(np.array([0.0, 0.0]), np.zeros((0, 2))))


def test_settled_reset_and_floor_only_contact_filter():
    # 15-DOF mouth_v1 must be physically resting on the floor at t=0 (not mid-air)
    p15 = MicroduckPlant(robot_variant="mouth_v1", seed=1)
    s15 = p15.reset(seed=1)
    assert s15.foot_forces_n[0] > 1.0 and s15.foot_forces_n[1] > 1.0
    assert s15.foot_contacts == (True, True)
    p15.close()

    # 14-DOF legacy must filter out self-collisions (no 224 N phantom GRF!)
    p14 = MicroduckPlant(robot_variant="legacy_14", seed=1)
    s14 = p14.reset(seed=1)
    assert s14.foot_forces_n[0] < 25.0 and s14.foot_forces_n[1] < 25.0
    p14.close()


def test_motion_track_env_21d_joint_slicing_and_non_zero_ref_extra():
    env = gym.make("MicroduckMotionTrack-v0", clip_index=0, max_episode_steps=20)
    obs, info = env.reset(seed=0)
    q0 = env.unwrapped._ref_pose_at(0)
    # Must slice joint angles [7:21] (not root xyz/quat!) — mouth is 0.0 and joints are finite
    assert abs(float(q0[9])) < 1e-6
    assert np.all(np.abs(q0) < 2.8)
    # Trailing 13-D ref_extra must contain real grav_ref (norm ~ 1), not all zeros
    ref_extra = obs[-13:]
    assert float(np.linalg.norm(ref_extra[:3])) > 0.5
    env.close()


def test_typing_get_type_hints_clean():
    import typing
    from microduck_brain.sim.env import MicroduckMuJoCoEnv

    hints = typing.get_type_hints(MicroduckMuJoCoEnv.reset)
    assert "seed" in hints


def test_honest_excitation_sysid_identifies_hidden_plant_parameters():
    hidden_dr = DomainRandomizationConfig(
        kp_scale=0.80,
        backlash_deg=1.4,
        latency_ticks=2,
        battery_v_oc=7.95,
        battery_r_int=0.19,
        imu_roll_bias_rad=math.radians(2.6),
        imu_pitch_bias_rad=math.radians(-1.8),
        imu_gyro_bias_rad_s=(0.015, -0.010, 0.020),
        sensor_noise_scale=0.25,
    )
    unknown = MicroduckPlant(robot_variant="mouth_v1", dr_config=hidden_dr, seed=77)
    report = SystemIdentifier().run_on_plant(unknown, seed=77)
    unknown.close()

    # Strictly causal estimation (live 50 Hz physics, zero frozen reset, joint kp_scale + backlash)
    assert abs(report.imu_roll_bias_deg - 2.6) < 0.65
    assert abs(report.imu_pitch_bias_deg - (-1.8)) < 0.65
    assert abs(report.battery_v_oc - 7.95) < 0.12
    assert abs(report.battery_r_int_ohm - 0.19) < 0.05
    assert report.battery_r2 > 0.90
    assert report.estimated_latency_ticks == 2
    assert abs(report.estimated_kp_scale - 0.80) < 0.18
    assert abs(report.estimated_backlash_deg - 1.4) < 0.70
    assert report.validation_r2 > 0.95
    assert report.validation_joint_rmse_deg < 2.0


def test_pluggable_protocols_ekf_and_locomotion_metrics():
    ctrl = OnnxPolicyController(MOUTH_V1_SUITE_PATHS["velocity"])
    icp = CapturePointBalanceController()
    assert isinstance(ctrl, LowLevelController)
    assert isinstance(icp, LowLevelController)

    env = menvs.LocomotionMetricsWrapper(
        gym.make("MicroduckVelocity-v0", cmd_vel=(0.20, 0.0, 0.0), max_episode_steps=150)
    )
    assert isinstance(env.ekf, StateEstimator)
    obs, info = env.reset(seed=5)
    ctrl.reset(env.unwrapped.plant.default_qpos)
    scale = float(env.unwrapped.action_scale)
    for _ in range(150):
        u = ctrl.compute_control(env.unwrapped.last_sensor, env.unwrapped.cmd_vel, env.last_state_estimate)
        obs, r, term, trunc, info = env.step(u.raw_action / scale)
        if term or trunc:
            break

    summ = info["locomotion_summary"]
    assert summ["steps"] == 151
    assert summ["distance_m"] > 0.15
    assert 0.05 < summ["mech_cot"] < 5.0
    assert summ["elec_cot"] > summ["mech_cot"]
    assert info["ekf_mean_ate_m"] < 0.15
    env.close()


def test_analytical_icp_pd_survives_impulse_push():
    env = menvs.LocomotionMetricsWrapper(
        gym.make("MicroduckVelocity-v0", cmd_vel=(0.0, 0.0, 0.0), max_episode_steps=120)
    )
    icp = CapturePointBalanceController()
    obs, info = env.reset(seed=3)
    icp.reset(env.unwrapped.plant.default_qpos)
    scale = float(env.unwrapped.action_scale)
    for step_i in range(120):
        if step_i == 35:
            env.unwrapped.plant.apply_impulse_dv(np.array([0.14, 0.05, 0.0]))
        u = icp.compute_control(env.unwrapped.last_sensor, np.zeros(3), env.last_state_estimate)
        obs, r, term, trunc, info = env.step(u.raw_action / scale)
        if term or trunc:
            break
    assert not info["is_fallen"]
    assert info["locomotion_summary"]["steps"] == 121
    env.close()


def test_benchmark_suite_and_true_push_envelope():
    vt = run_velocity_tracking_suite(
        lambda: OnnxPolicyController(MOUTH_V1_SUITE_PATHS["velocity"]),
        seeds=[0, 1],
        cmd_grid=[(0.0, 0.0, 0.0), (0.20, 0.0, 0.0)],
        steps_per_trial=70,
    )
    assert vt["survival_rate"]["mean"] >= 0.99
    pe = run_binary_search_push_envelope(
        lambda: OnnxPolicyController(MOUTH_V1_SUITE_PATHS["velocity"]),
        n_directions=4,
        search_iters=4,
        settle_steps=20,
        recover_steps=50,
    )
    assert pe["mean_max_dv_mps"] > 0.10
    assert pe["mean_max_impulse_ns"] > 0.05
    rep = [{"controller": "velocity_mouth_v1", "velocity_tracking": vt, "push_envelope": pe}]
    md = format_comparison_markdown(rep)
    tex = format_comparison_latex(rep)
    assert "velocity_mouth_v1" in md
    assert r"\toprule" in tex
    ci = bootstrap_ci95([1.0, 2.0, 3.0, 4.0])
    assert ci["ci95_lo"] <= ci["mean"] <= ci["ci95_hi"]


def test_episode_recorder_hdf5_and_lerobot_v2_export(tmp_path: Path):
    base_env = gym.make("MicroduckVelocity-v0", cmd_vel=(0.18, 0.0, 0.0), max_episode_steps=40)
    rec = EpisodeRecorder(base_env, task_prompt="walk forward 0.18 m/s")
    ctrl = OnnxPolicyController(MOUTH_V1_SUITE_PATHS["velocity"])
    scale = float(rec.unwrapped.action_scale)
    for ep in range(2):
        rec.reset(seed=ep)
        ctrl.reset(rec.unwrapped.plant.default_qpos)
        for _ in range(40):
            u = ctrl.compute_control(rec.unwrapped.last_sensor, rec.unwrapped.cmd_vel)
            _, _, term, trunc, _ = rec.step(u.raw_action / scale)
            if term or trunc:
                break

    h5_p = rec.export_hdf5(tmp_path / "demos.hdf5")
    lr_dir = rec.export_lerobot_v2(tmp_path / "lerobot_v2")
    rec.close()

    with h5py.File(h5_p, "r") as hf:
        assert hf["data"].attrs["total_episodes"] == 2
        assert hf["data/demo_0/actions"].shape == (40, 15)
        assert hf["data/demo_0/obs/policy_obs"].shape == (40, 65)
        assert hf["data/demo_0/obs/foot_grf"].shape == (40, 2)

    info_json = json.loads((lr_dir / "meta" / "info.json").read_text(encoding="utf-8"))
    assert info_json["codebase_version"] == "v2.0"
    assert info_json["total_episodes"] == 2
    assert info_json["total_frames"] == 80
    pq_path = lr_dir / "data" / "chunk-000" / "episode_000000.parquet"
    assert pq_path.is_file() and pq_path.stat().st_size > 100
    import subprocess, sys

    verify_out = subprocess.check_output(
        [
            sys.executable,
            "-c",
            "import json, sys, pyarrow.parquet as pq; t = pq.read_table(sys.argv[1]); print(json.dumps({'rows': t.num_rows, 'cols': t.column_names}))",
            str(pq_path),
        ],
        text=True,
    )
    meta_pq = json.loads(verify_out)
    assert meta_pq["rows"] == 40
    assert "observation.state" in meta_pq["cols"]
    assert "action" in meta_pq["cols"]


def test_ekf_z_height_unbiased_on_settled_mouth_v1():
    env = menvs.LocomotionMetricsWrapper(
        gym.make("MicroduckVelocity-v0", cmd_vel=(0.0, 0.0, 0.0), max_episode_steps=50)
    )
    icp = CapturePointBalanceController()
    obs, info = env.reset(seed=2)
    icp.reset(env.unwrapped.plant.default_qpos)
    scale = float(env.unwrapped.action_scale)
    z_errs = []
    for _ in range(50):
        u = icp.compute_control(env.unwrapped.last_sensor, np.zeros(3), env.last_state_estimate)
        obs, r, term, trunc, info = env.step(u.raw_action / scale)
        z_errs.append(abs(float(info["ekf_pos_xyz"][2]) - float(info["gt_base"]["pos_xyz"][2])))
    assert float(np.mean(z_errs)) < 0.008
    # Settled standing ICP margin must be genuinely POSITIVE (> +10 mm), never corrupted by -1000 mm flight sentinel
    assert info["locomotion_summary"]["mean_icp_margin_m"] > 0.010
    assert info["locomotion_summary"]["mech_cot"] is None
    env.close()
