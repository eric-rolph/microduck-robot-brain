"""Integration tests for Option B — Story-Driven DuckMotion Performance with Synced Human Mocap PiP."""

from __future__ import annotations

from scripts.render_duckmotion_story_pip_1080p import (
    MOOD_CLIPS,
    _find_bvh_for_clip,
    simulate_duckmotion_story,
)


def test_all_emotional_mood_clips_have_matching_bvh() -> None:
    """Every story mood clip must map 1:1 to a real Bandai-Namco BVH file for the synced corner PiP."""
    assert len(MOOD_CLIPS) == 5
    for state_name, mspec in MOOD_CLIPS.items():
        assert mspec.bank_path.is_file(), f"Missing bank NPZ for {state_name}: {mspec.bank_path}"
        bvh_path = _find_bvh_for_clip(mspec.clip_id)
        assert bvh_path.is_file(), f"Missing BVH for {state_name}: {bvh_path}"


def test_duckmotion_story_pip_pure_physics_and_fluid_transitions() -> None:
    """End-to-end 50 Hz pure-physics rollout verifies zero falls, all 5 moods, boop, somersault, and tower smash."""
    sim = simulate_duckmotion_story()
    assert sim["fell"] is False
    assert sim["stayed_on_mat"] is True
    assert sim["inversions"] >= 1
    assert sim["toppled_blocks"] >= 4
    assert "tower_strike" in sim["events"]
    assert sim["events"].get("boop_ball_travel_cm", 0) >= 15

    # Every emotionally coherent Bandai-Namco mood ran with tight closed-loop tracking
    for sname in MOOD_CLIPS:
        rmse = sim["mood_rmse_deg"][sname]
        assert rmse is not None and rmse < 15.0, f"{sname} RMSE too high: {rmse}"

    # Verify every transition used smooth cosine action blending
    assert len(sim["transitions"]) >= 14
    assert all(tr["blend_ticks"] >= 1 for tr in sim["transitions"])
