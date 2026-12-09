"""Tests for the Universal Multi-Motion ReActor mocap bank and player runtime."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from microduck_brain.universal_reactor_player import (
    DEFAULT_HELD_OUT_BANK,
    DEFAULT_TRAIN_BANK,
    MotionBankIndex,
    UniversalReactorPlayer,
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


def test_universal_reactor_player_obs_shape_and_step():
    # Use whichever trained or smoke ONNX exists
    candidates = [
        ROOT / "models" / "universal_reactor" / "v2" / "universal_reactor_v2.onnx",
        ROOT / "models" / "universal_reactor" / "v1" / "universal_reactor_v1.onnx",
        ROOT / "models" / "universal_reactor" / "rtx5090_v1" / "universal_reactor_rtx5090_v1.onnx",
        ROOT / "output" / "universal_reactor_smoke" / "universal_reactor_smoke.onnx",
    ]
    onnx_path = next((p for p in candidates if p.is_file()), None)
    assert onnx_path is not None, "No Universal ReActor ONNX found"

    ho_bank = MotionBankIndex(DEFAULT_HELD_OUT_BANK)
    clip = ho_bank.get_clip(0)
    player = UniversalReactorPlayer(onnx_path)
    player.start(clip)

    obs = player.build_obs(
        gyro=np.zeros(3, dtype=np.float32),
        grav=np.array([0.0, 0.0, -1.0], dtype=np.float32),
        qpos_14=clip.qpos[0, 7:21],
        prev_qvel_14=np.zeros(14, dtype=np.float32),
    )
    assert obs.shape == (98,)
    assert np.all(np.isfinite(obs))

    done, tgt, act = player.step(
        gyro=np.zeros(3, dtype=np.float32),
        grav=np.array([0.0, 0.0, -1.0], dtype=np.float32),
        qpos_14=clip.qpos[0, 7:21],
        prev_qvel_14=np.zeros(14, dtype=np.float32),
    )
    assert isinstance(done, bool)
    assert tgt.shape == (14,)
    assert act.shape == (14,)
    assert np.all(np.isfinite(tgt)) and np.all(np.isfinite(act))
