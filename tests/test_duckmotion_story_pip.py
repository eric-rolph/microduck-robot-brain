"""Integration tests for Video 04 — Universal DuckMotion Zero-Shot Human-to-Robot Showcase with Synced PiP."""

from __future__ import annotations

from microduck_brain.universal_duckmotion_player import DEFAULT_UNIVERSAL_V7_PI_ONNX, MotionBankIndex
from scripts.render_duckmotion_story_pip_1080p import (
    BANK_HELD_OUT,
    ZERO_SHOT_CHAPTERS,
    _find_bvh_for_clip,
    _rollout_zero_shot_clip,
)


def test_all_zero_shot_chapters_exist_in_held_out_bank_and_have_bvh() -> None:
    """Every Video 04 chapter must be strictly held-out and map 1:1 to a real Bandai-Namco BVH for the synced PiP."""
    assert len(ZERO_SHOT_CHAPTERS) == 4
    assert BANK_HELD_OUT.is_file(), f"Missing held-out bank NPZ: {BANK_HELD_OUT}"
    bank = MotionBankIndex(BANK_HELD_OUT)
    held_ids = set(bank.clip_ids)
    for ch in ZERO_SHOT_CHAPTERS:
        cid = ch["clip_id"]
        assert cid in held_ids, f"Clip {cid} is not in strictly held-out bank!"
        bvh_path = _find_bvh_for_clip(cid)
        assert bvh_path.is_file(), f"Missing matching BVH for {cid}: {bvh_path}"


def test_duckmotion_zero_shot_v7_pure_physics_chapters() -> None:
    """End-to-end 50 Hz pure-physics v7 rollouts verify 100% survival and real travel across unseen locomotion clips."""
    bank = MotionBankIndex(BANK_HELD_OUT)
    for idx, ch in enumerate(ZERO_SHOT_CHAPTERS):
        clip = bank.get_clip(ch["clip_id"])
        ro = _rollout_zero_shot_clip(DEFAULT_UNIVERSAL_V7_PI_ONNX, clip, max_frames=int(ch["max_frames"]))
        assert ro["survived"] is True, f"Chapter {idx + 1} ({ch['clip_id']}) fell!"
        if idx < 3:
            assert ro["net_disp_m"] >= 0.30, f"Locomotion chapter {ch['clip_id']} stalled: {ro['net_disp_m']}m"
        else:
            assert ro["rmse_deg"] < 15.0, f"Expressive bow chapter RMSE too high: {ro['rmse_deg']} deg"
