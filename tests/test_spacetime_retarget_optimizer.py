"""Unit and integration tests for the Gleicher-style spacetime cubic B-spline retarget optimizer
and self-contained native `dance_retarget` module.
"""

from __future__ import annotations

import math
from pathlib import Path

import mujoco
import numpy as np
import pytest

from duckmotion_factory.bank_physics_filter import (
    JOINT_LOWER_14,
    JOINT_UPPER_14,
    filter_and_process_clip,
    filter_motion_bank,
)
from duckmotion_factory.dance_retarget import DEFAULT_POSE, RetargetSettings, retarget_dance
from duckmotion_factory.spacetime_retarget_optimizer import (
    ROBOT_XML,
    SpacetimeBSplineConfig,
    _integrate_displacement,
    build_cubic_bspline_basis,
    evaluate_clip_kinematic_quality,
    optimize_clip_spacetime_bspline,
)
from microduck_brain.universal_duckmotion_player import (
    DEFAULT_HELD_OUT_V7_FILTERED_BANK,
    DEFAULT_UNIVERSAL_V7_PI_ONNX,
    MotionBankIndex,
    UniversalDuckMotionPlayer,
)

ROOT = Path(__file__).resolve().parents[1]
DANCE_BVH = ROOT / "data" / "video2duck" / "musepose_dance.bvh"


def test_cubic_bspline_basis_properties_and_short_clip() -> None:
    for n, stride in ((64, 8), (64, 4), (17, 4), (6, 4), (2, 4)):
        B = build_cubic_bspline_basis(n, stride)
        assert B.shape[0] == n
        assert B.shape[1] >= 1
        # Partition of unity
        np.testing.assert_allclose(B.sum(axis=1), np.ones(n), atol=1e-12)
        # Non-negative weights
        assert np.all(B >= -1e-12)
        # Exact endpoint interpolation
        assert abs(B[0, 0] - 1.0) < 1e-12
        assert abs(B[-1, -1] - 1.0) < 1e-12
        # Local support <= degree + 1 <= 4
        assert int(np.max(np.sum(B > 1e-12, axis=1))) <= 4


def test_mujoco_site_com_and_sole_flatness_jacobians_match_finite_diff() -> None:
    model = mujoco.MjModel.from_xml_path(str(ROBOT_XML))
    data = mujoco.MjData(model)
    lf_sid = int(model.site("left_foot").id)
    rf_sid = int(model.site("right_foot").id)

    q0 = np.zeros(21, dtype=np.float64)
    q0[2] = 0.118
    q0[3:7] = [0.996, 0.04, -0.06, 0.05]
    q0[3:7] /= np.linalg.norm(q0[3:7])
    q0[7:21] = DEFAULT_POSE + np.array([
        0.08, -0.04, -0.10, 0.18, -0.08,
        0.05, -0.05, 0.12, 0.04,
        -0.06, 0.03, 0.08, -0.14, 0.06,
    ])

    data.qpos[:21] = q0
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)

    p_lf0 = data.site_xpos[lf_sid].copy()
    n_lf0 = data.site_xmat[lf_sid].reshape(3, 3)[:, 2].copy()
    p_rf0 = data.site_xpos[rf_sid].copy()
    com0 = data.subtree_com[0].copy()

    jp_lf = np.zeros((3, model.nv))
    jr_lf = np.zeros((3, model.nv))
    jp_rf = np.zeros((3, model.nv))
    jr_rf = np.zeros((3, model.nv))
    jcom = np.zeros((3, model.nv))
    mujoco.mj_jacSite(model, data, jp_lf, jr_lf, lf_sid)
    mujoco.mj_jacSite(model, data, jp_rf, jr_rf, rf_sid)
    mujoco.mj_jacSubtreeCom(model, data, jcom, 0)

    nx, ny, nz = n_lf0
    j_flat_ana = np.vstack([
        nz * jr_lf[1] - ny * jr_lf[2],
        -nz * jr_lf[0] + nx * jr_lf[2],
    ])

    eps = 1e-6
    j_lf_fd = np.zeros((3, model.nv))
    j_rf_fd = np.zeros((3, model.nv))
    j_com_fd = np.zeros((3, model.nv))
    j_flat_fd = np.zeros((2, model.nv))
    for k in range(model.nv):
        dq = np.zeros(model.nv)
        dq[k] = eps
        qp = q0.copy()
        mujoco.mj_integratePos(model, qp, dq, 1.0)
        data.qpos[:21] = qp
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        j_lf_fd[:, k] = (data.site_xpos[lf_sid] - p_lf0) / eps
        j_rf_fd[:, k] = (data.site_xpos[rf_sid] - p_rf0) / eps
        j_com_fd[:, k] = (data.subtree_com[0] - com0) / eps
        np_k = data.site_xmat[lf_sid].reshape(3, 3)[:, 2]
        j_flat_fd[:, k] = (np_k[:2] - n_lf0[:2]) / eps

    # All 20 generalized coordinates (including freejoint rotational axes 3..5) match exact FD
    assert float(np.max(np.abs(jp_lf - j_lf_fd))) < 1e-4
    assert float(np.max(np.abs(jp_rf - j_rf_fd))) < 1e-4
    assert float(np.max(np.abs(jcom - j_com_fd))) < 1e-4
    assert float(np.max(np.abs(j_flat_ana - j_flat_fd))) < 1e-4


def test_synthetic_torture_clip_fixes_slew_slip_and_com() -> None:
    model = mujoco.MjModel.from_xml_path(str(ROBOT_XML))
    n = 60
    qpos = np.zeros((n, 21), dtype=np.float64)
    qpos[:, 2] = 0.12
    qpos[:, 3] = 1.0
    qpos[:, 7:21] = DEFAULT_POSE[None, :]

    # Physically reachable double-stance torture clip:
    # - 30 mm mid-clip root teleport + skating lateral/sagittal drift within 10 cm leg reach
    # - 0.75 rad/tick hip-pitch spike
    # - Off-center forward CoM pitch lean
    # - Expressive head yaw wave (must stay preserved via Shin et al. importance weighting)
    qpos[:, 0] = np.linspace(0.0, 0.025, n)
    qpos[28:, 0] += 0.030  # 30 mm single-frame root teleport
    qpos[:, 1] = 0.020 * np.sin(np.linspace(0.0, 2.0 * math.pi, n))
    qpos[20, 7 + 2] -= 0.75
    qpos[:, 7 + 7] = 0.25 * np.sin(np.linspace(0.0, 2.0 * math.pi, n))
    qpos[:, 7 + 2] -= 0.18
    qpos[:, 7 + 11] += 0.18

    res = optimize_clip_spacetime_bspline(qpos, model=model)
    assert res.before.max_slew_rad_per_tick > 0.70
    assert res.after.max_slew_rad_per_tick <= 0.2201
    assert res.after.slew_violation_frac == 0.0
    assert res.after.stance_slip_mean_mm_s < 0.35 * res.before.stance_slip_mean_mm_s
    assert res.after.com_p90_dist_mm < res.before.com_p90_dist_mm
    assert res.after.head_fidelity_rmse_deg < 8.0
    assert np.all(res.qpos[:, 7:21] >= JOINT_LOWER_14[None, :] - 1e-6)
    assert np.all(res.qpos[:, 7:21] <= JOINT_UPPER_14[None, :] + 1e-6)


def test_highest_slew_real_held_out_clip_improves_and_is_fk_consistent() -> None:
    assert DEFAULT_HELD_OUT_V7_FILTERED_BANK.is_file()
    bank = MotionBankIndex(DEFAULT_HELD_OUT_V7_FILTERED_BANK)
    best_idx = 0
    best_slew = -1.0
    for i in range(len(bank)):
        c = bank.get_clip(i)
        if np.linalg.norm(c.qpos[-1, :2] - c.qpos[0, :2]) < 0.18:
            continue
        slew = float(np.max(np.abs(np.diff(c.qpos[:, 7:21], axis=0))))
        if slew > best_slew:
            best_slew = slew
            best_idx = i

    clip = bank.get_clip(best_idx)
    assert best_slew > 0.24
    res = optimize_clip_spacetime_bspline(clip.qpos)
    assert res.after.max_slew_rad_per_tick <= 0.2201
    assert res.after.stance_slip_mean_mm_s < res.before.stance_slip_mean_mm_s
    assert res.after.slew_violation_frac == 0.0
    assert np.all(np.isfinite(res.qpos))
    assert np.all(np.isfinite(res.qvel_j))
    assert np.all(np.isfinite(res.grav_ref))
    assert np.all(np.isfinite(res.foot_z_ref))
    assert np.all(np.isfinite(res.foot_contact_ref))
    assert np.all(np.isfinite(res.root_vel_local))

    # Spot-check FK consistency on grav_ref and foot_z_ref
    model = mujoco.MjModel.from_xml_path(str(ROBOT_XML))
    data = mujoco.MjData(model)
    tid = int(model.body("trunk_base").id)
    lf_sid = int(model.site("left_foot").id)
    mid = len(res.qpos) // 2
    data.qpos[:21] = res.qpos[mid]
    mujoco.mj_kinematics(model, data)
    grav_fk = data.xmat[tid].reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])
    np.testing.assert_allclose(res.grav_ref[mid], grav_fk, atol=1e-4)
    assert abs(float(res.foot_z_ref[mid, 0]) - max(0.0, float(data.site_xpos[lf_sid][2]) - float(np.percentile(np.min(res.foot_z_ref, axis=1), 5)))) < 0.01


def test_bank_physics_filter_spacetime_integration() -> None:
    bank = MotionBankIndex(DEFAULT_HELD_OUT_V7_FILTERED_BANK)
    clip = bank.get_clip(0)
    processed, rep = filter_and_process_clip(
        clip_id=clip.clip_id,
        source_set="test",
        category=clip.category,
        qpos=clip.qpos,
        qvel_j=clip.qvel_j,
        grav_ref=clip.grav_ref,
        foot_z_ref=clip.foot_z_ref,
        root_vel_local=clip.root_vel_local,
        use_spacetime_bspline=True,
    )
    assert processed is not None
    assert rep.retained is True
    assert rep.max_slew_rad_per_tick <= 0.2201
    assert processed["qpos"].shape == clip.qpos.shape
    assert processed["foot_contact_ref"].shape == (clip.num_frames, 2)


def test_zero_shot_bvh_retarget_and_v7_player_step() -> None:
    assert DANCE_BVH.is_file()
    traj = UniversalDuckMotionPlayer.retarget_bvh_zero_shot(DANCE_BVH, max_dur_s=2.0)
    assert traj.num_frames >= 50
    assert traj.qpos.shape == (traj.num_frames, 21)
    assert traj.foot_contact_ref is not None
    assert np.all(np.isfinite(traj.qpos))
    max_slew = float(np.max(np.abs(np.diff(traj.qpos[:, 7:21], axis=0))))
    assert max_slew <= 0.2201

    if DEFAULT_UNIVERSAL_V7_PI_ONNX.is_file():
        player = UniversalDuckMotionPlayer(DEFAULT_UNIVERSAL_V7_PI_ONNX)
        player.start(traj)
        q15 = np.insert(traj.qpos[0, 7:21], 9, 0.0)
        done, tgt, act = player.step(
            gyro=np.zeros(3, dtype=np.float32),
            grav=np.array([0.0, 0.0, -1.0], dtype=np.float32),
            qpos=q15,
            prev_qvel=np.zeros(15, dtype=np.float32),
        )
        assert not done
        assert tgt.shape == (15,) and act.shape == (15,)
        assert np.all(np.isfinite(tgt)) and np.all(np.isfinite(act))


def test_filter_motion_bank_spacetime_parallel_matches_serial(tmp_path: Path) -> None:
    assert DEFAULT_HELD_OUT_V7_FILTERED_BANK.is_file()
    raw = np.load(DEFAULT_HELD_OUT_V7_FILTERED_BANK, allow_pickle=False)
    offsets = raw["clip_offsets"].astype(np.int64)
    n_clips = 8
    max_f = 35
    qpos_s, qvel_s, grav_s, fz_s, rv_s = [], [], [], [], []
    new_off = [0]
    for i in range(n_clips):
        s = int(offsets[i])
        e = min(int(offsets[i + 1]), s + max_f)
        qpos_s.append(raw["qpos"][s:e])
        qvel_s.append(raw["qvel_j"][s:e])
        grav_s.append(raw["grav_ref"][s:e])
        fz_s.append(raw["foot_z_ref"][s:e])
        rv_s.append(raw["root_vel_local"][s:e])
        new_off.append(new_off[-1] + (e - s))

    mini_in = tmp_path / "mini_in.npz"
    np.savez_compressed(
        mini_in,
        qpos=np.concatenate(qpos_s, axis=0),
        qvel_j=np.concatenate(qvel_s, axis=0),
        grav_ref=np.concatenate(grav_s, axis=0),
        foot_z_ref=np.concatenate(fz_s, axis=0),
        root_vel_local=np.concatenate(rv_s, axis=0),
        clip_offsets=np.asarray(new_off, dtype=np.int64),
        clip_ids=raw["clip_ids"][:n_clips],
        categories=raw["categories"][:n_clips],
        source_sets=raw["source_sets"][:n_clips],
    )

    out_serial = tmp_path / "out_serial.npz"
    out_parallel = tmp_path / "out_parallel.npz"
    sum_s = filter_motion_bank(mini_in, out_serial, use_spacetime_bspline=True, num_workers=1)
    sum_p = filter_motion_bank(mini_in, out_parallel, use_spacetime_bspline=True, num_workers=2, progress_every=4)
    assert sum_s["retained_clips"] == sum_p["retained_clips"]

    ds = np.load(out_serial, allow_pickle=False)
    dp = np.load(out_parallel, allow_pickle=False)
    assert ds["clip_ids"].tolist() == dp["clip_ids"].tolist()
    np.testing.assert_array_equal(ds["clip_offsets"], dp["clip_offsets"])
    for key in ("qpos", "qvel_j", "grav_ref", "foot_z_ref", "foot_contact_ref", "root_vel_local"):
        np.testing.assert_allclose(ds[key], dp[key], atol=1e-5)
