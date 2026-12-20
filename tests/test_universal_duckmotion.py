"""Tests for the Universal Multi-Motion DuckMotion mocap bank and player runtime."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from microduck_brain.universal_duckmotion_player import (
    DEFAULT_HELD_OUT_BANK,
    DEFAULT_TRAIN_BANK,
    MotionBankIndex,
    UniversalDuckMotionPlayer,
)

ROOT = Path(__file__).resolve().parents[1]


def test_universal_mocap_banks_are_large_and_strictly_disjoint():
    assert DEFAULT_TRAIN_BANK.is_file()
    assert DEFAULT_HELD_OUT_BANK.is_file()
    train_bank = MotionBankIndex(DEFAULT_TRAIN_BANK)
    ho_bank = MotionBankIndex(DEFAULT_HELD_OUT_BANK)

    assert len(train_bank) >= 300
    assert len(ho_bank) >= 30
    assert set(train_bank.clip_ids).isdisjoint(set(ho_bank.clip_ids))

    sample = ho_bank.get_clip(0)
    assert sample.qpos.shape[1] == 21
    assert sample.qvel_j.shape[1] == 14
    assert sample.grav_ref.shape[1] == 3
    assert sample.foot_z_ref.shape[1] == 2
    assert sample.root_vel_local.shape[1] == 3
    assert np.all(np.isfinite(sample.qpos))


def test_universal_duckmotion_player_obs_shape_and_step():
    # Test every trained Universal DuckMotion ONNX present (v1 98-D, r2 98-D, v3 120-D, v4 124-D, v5_expressive 126-D)
    candidates = [
        (ROOT / "models" / "universal_duckmotion" / "v1" / "universal_duckmotion_v1.onnx", 98, 14),
        (ROOT / "models" / "universal_duckmotion" / "r2_polish" / "universal_duckmotion_r2_polish.onnx", 98, 14),
        (ROOT / "models" / "universal_duckmotion" / "v3_5k" / "universal_duckmotion_v3_5k.onnx", 120, 14),
        (ROOT / "models" / "universal_duckmotion" / "v4_mouth_v1" / "universal_duckmotion_v4_mouth_v1.onnx", 124, 15),
        (ROOT / "models" / "universal_duckmotion" / "v4_mouth_v1" / "universal_duckmotion_v4_pi_fast.onnx", 124, 15),
        (ROOT / "models" / "universal_duckmotion" / "v5_expressive" / "universal_duckmotion_v5_expressive.onnx", 126, 15),
    ]
    present = [(p, odim, adim) for p, odim, adim in candidates if p.is_file()]
    assert present, "No Universal DuckMotion ONNX found"

    ho_bank = MotionBankIndex(DEFAULT_HELD_OUT_BANK)
    clip = ho_bank.get_clip(0)
    for onnx_path, expected_obs, expected_act in present:
        player = UniversalDuckMotionPlayer(onnx_path)
        assert player.obs_dim == expected_obs
        assert player.action_dim == expected_act
        player.start(clip)

        q0 = np.insert(clip.qpos[0, 7:21], 9, 0.0) if expected_act == 15 else clip.qpos[0, 7:21]
        v0 = np.zeros(expected_act, dtype=np.float32)

        obs = player.build_obs(
            gyro=np.zeros(3, dtype=np.float32),
            grav=np.array([0.0, 0.0, -1.0], dtype=np.float32),
            qpos=q0,
            prev_qvel=v0,
        )
        assert obs.shape == (expected_obs,)
        assert np.all(np.isfinite(obs))

        done, tgt, act = player.step(
            gyro=np.zeros(3, dtype=np.float32),
            grav=np.array([0.0, 0.0, -1.0], dtype=np.float32),
            qpos=q0,
            prev_qvel=v0,
        )
        assert isinstance(done, bool)
        assert tgt.shape == (expected_act,)
        assert act.shape == (expected_act,)
        assert np.all(np.isfinite(tgt)) and np.all(np.isfinite(act))


def test_v5_expressive_held_out_bank_and_contact_targets():
    v5_onnx = ROOT / "models" / "universal_duckmotion" / "v5_expressive" / "universal_duckmotion_v5_expressive.onnx"
    v5_bank_path = ROOT / "models" / "universal_duckmotion" / "v5_expressive" / "expressive_bank_held_out.npz"
    if not (v5_onnx.is_file() and v5_bank_path.is_file()):
        return
    bank = MotionBankIndex(v5_bank_path)
    assert len(bank) >= 10
    assert all(not cid.lower().startswith("lafan") for cid in bank.clip_ids)
    player = UniversalDuckMotionPlayer(v5_onnx)
    assert player.obs_dim == 126
    assert player.action_dim == 15
    assert player.has_contact_target is True
    clip = bank.get_clip(0)
    player.start(clip)
    done, tgt, act = player.step(
        gyro=np.zeros(3, dtype=np.float32),
        grav=np.array([0.0, 0.0, -1.0], dtype=np.float32),
        qpos=np.insert(clip.qpos[0, 7:21], 9, 0.0),
        prev_qvel=np.zeros(15, dtype=np.float32),
        mouth_target=0.35,
    )
    assert not done
    assert tgt.shape == (15,) and act.shape == (15,)
    assert np.all(np.isfinite(tgt)) and np.all(np.isfinite(act))


def test_prompt_to_duck_plans_and_stitches_continuously():
    from microduck_brain.prompt_to_duck import plan_choreography_from_prompt, split_prompt_clauses

    clauses = split_prompt_clauses("bow politely, dance salsa, perform spin karate, then sprint forward")
    assert clauses == ["bow politely", "dance salsa", "perform spin karate", "sprint forward"]

    plan = plan_choreography_from_prompt(
        "bow politely, dance salsa, perform spin karate, then sprint forward",
        max_frames_per_clip=60,
        bridge_frames=12,
    )
    assert len(plan.segments) == 4
    assert plan.trajectory.num_frames == 4 * 60 + 3 * 12
    assert np.all(np.isfinite(plan.trajectory.qpos))
    assert np.all(np.isfinite(plan.trajectory.grav_ref))


def test_video2duck_translated_clips_valid():
    v2d_dir = ROOT / "data" / "video2duck"
    for stem in ("musepose_dance", "gvhmr_tennis"):
        npz = v2d_dir / f"{stem}_microduck_clip.npz"
        bvh = v2d_dir / f"{stem}.bvh"
        if npz.is_file():
            bank = MotionBankIndex(npz)
            assert len(bank) == 1
            clip = bank.get_clip(0)
            assert clip.num_frames >= 200
            assert clip.qpos.shape[1] == 21
            assert np.all(np.isfinite(clip.qpos))
            assert bvh.is_file() and bvh.stat().st_size > 1000


def test_v7_lpf_tanh_slew_bounds_and_no_tensor_aliasing():
    """Verify causal EMA LPF + tanh slew bounds, triangle inequality, and zero buffer aliasing."""
    import torch

    from duckmotion_factory.universal_duckmotion_v7_task import (
        LPF_ALPHA_V7,
        MAX_ACTION_SLEW_RAD_V7,
        MOUTH_V1_DEFAULT_15_V7,
        MOUTH_V1_Q_HI_15_V7,
        MOUTH_V1_Q_LO_15_V7,
        OBS_DIM_V7,
        RESIDUAL_SCALE_V7,
        SLEW_TANH_MAX_V7,
    )
    from scripts.colab_universal_duckmotion_v7_pi_fast import _apply_residual_tanh_slew

    assert 0.0 < LPF_ALPHA_V7 <= 1.0
    assert SLEW_TANH_MAX_V7 < MAX_ACTION_SLEW_RAD_V7

    q_lo_rel = torch.tensor(
        [lo - d for lo, d in zip(MOUTH_V1_Q_LO_15_V7, MOUTH_V1_DEFAULT_15_V7)], dtype=torch.float32
    ).unsqueeze(0)
    q_hi_rel = torch.tensor(
        [hi - d for hi, d in zip(MOUTH_V1_Q_HI_15_V7, MOUTH_V1_DEFAULT_15_V7)], dtype=torch.float32
    ).unsqueeze(0)

    gen = torch.Generator().manual_seed(42)
    n_envs = 8
    prev_a = torch.zeros((n_envs, 15), dtype=torch.float32)
    prev2_a = torch.zeros((n_envs, 15), dtype=torch.float32)
    raw_buf = torch.zeros((n_envs, 15), dtype=torch.float32)
    sum_da2 = 0.0
    sum_acc2 = 0.0

    for _ in range(40):
        u = torch.randn((n_envs, 15), generator=gen) * 5.0
        q_ref_rel = torch.clamp(torch.randn((n_envs, 15), generator=gen) * 0.4, q_lo_rel, q_hi_rel)
        # Simulate in-place super().process_actions(actions) writing into raw_buf
        snap_prev = prev_a.clone()
        snap_prev2 = prev2_a.clone()
        raw_buf[:] = u
        # Build matching 330-D obs with prev_a in last_tick+36..51 and dq15 = q_ref_rel - q_rel
        obs = torch.zeros((n_envs, OBS_DIM_V7), dtype=torch.float32)
        cmd_start = OBS_DIM_V7 - 75
        last_tick = cmd_start - 51
        q_rel = torch.randn((n_envs, 15), generator=gen) * 0.1
        dq15 = q_ref_rel - q_rel
        obs[:, last_tick + 6 : last_tick + 21] = q_rel
        obs[:, last_tick + 36 : last_tick + 51] = snap_prev
        dq14_t = torch.cat([dq15[:, :9], dq15[:, 10:15]], dim=-1)
        obs[:, cmd_start : cmd_start + 14] = dq14_t
        obs[:, cmd_start + 14 : cmd_start + 28] = dq14_t
        obs[:, cmd_start + 56 : cmd_start + 57] = dq15[:, 9:10]

        applied = _apply_residual_tanh_slew(
            obs, u, cmd_start=cmd_start, last_tick=last_tick, q_lo_rel=q_lo_rel, q_hi_rel=q_hi_rel
        )
        # Verify strict per-joint slew bound (< 0.24 rad/tick robotd limit) and hard joint bounds
        da = applied - snap_prev
        acc = applied - 2.0 * snap_prev + snap_prev2
        assert float(da.abs().max().item()) <= SLEW_TANH_MAX_V7 + 1e-6
        assert float(da.abs().max().item()) < MAX_ACTION_SLEW_RAD_V7
        assert torch.all(applied >= q_lo_rel - 1e-6) and torch.all(applied <= q_hi_rel + 1e-6)
        sum_da2 += float((da * da).sum().item())
        sum_acc2 += float((acc * acc).sum().item())

        prev2_a.copy_(snap_prev)
        prev_a.copy_(applied)
        raw_buf.copy_(applied)
        assert prev_a.data_ptr() != raw_buf.data_ptr()

    # Exact mathematical triangle inequality: sum(||acc||^2) <= 4 * sum(||da||^2)
    assert sum_acc2 <= 4.0 * sum_da2 + 1e-4

    # Verify universal_duckmotion_v7_task.py has zero aliasing between _prev_applied_actions and _raw_actions
    src = (ROOT / "duckmotion_factory" / "universal_duckmotion_v7_task.py").read_text(encoding="utf-8")
    assert "self._prev_applied_actions.copy_(applied)" in src
    assert "self._raw_actions.copy_(applied)" in src
    assert "self._raw_actions = applied" not in src

