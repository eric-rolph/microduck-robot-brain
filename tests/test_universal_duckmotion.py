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
    assert len(bank) >= 25
    player = UniversalDuckMotionPlayer(v5_onnx)
    assert player.obs_dim == 126
    assert player.action_dim == 15
    assert player.has_contact_target is True
    clip = bank.get_clip("lafan_obstacles6_subject5_p02")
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
