"""Tests for the Living Cognitive Microduck Brain, Spatial Precondition Reasoning,
and End-to-End 50 Hz Pure-Physics Living Cognitive Showcase + Immutable RSI Gate."""

from __future__ import annotations

import math

from microduck_brain.cognitive_brain import (
    MicroduckCognitiveBrain,
    ObstacleBox2D,
    SpatialWorldSnapshot,
    compute_clearance_m,
    find_best_open_heading,
)
from scripts.render_living_cognitive_showcase_1080p import (
    ARCH_OBSTACLES,
    MAT_BOUNDS,
    simulate_living_cognitive_showcase,
)


def _make_snap(
    *,
    t_s: float = 1.0,
    duck_xy: tuple[float, float] = (0.0, 0.0),
    duck_yaw: float = 0.0,
    ball_xy: tuple[float, float] = (0.45, 0.02),
) -> SpatialWorldSnapshot:
    return SpatialWorldSnapshot(
        t_s=t_s,
        duck_xy=duck_xy,
        duck_yaw=duck_yaw,
        ball_xy=ball_xy,
        ball_visible=True,
        ball_speed_mps=0.0,
        tower_xy=(1.10, 0.08),
        tower_intact=True,
        speaker_xy=(-0.10, -1.25),
        mat_bounds=MAT_BOUNDS,
        obstacles=ARCH_OBSTACLES,
    )


def test_ray_clearance_detects_arch_and_mat_edges() -> None:
    # Facing directly toward the wooden arch at x=1.10 from x=0.55 (with 0.14m body buffer -> ~0.27m clearance)
    c_arch = compute_clearance_m((0.55, 0.08), 0.0, MAT_BOUNDS, ARCH_OBSTACLES)
    assert 0.15 <= c_arch <= 0.45

    # Facing open left mat from x=0.55 -> clearance > 1.5m
    c_open = compute_clearance_m((0.55, 0.08), math.pi, MAT_BOUNDS, ARCH_OBSTACLES)
    assert c_open >= 1.50

    best_yaw, best_clear = find_best_open_heading((0.55, 0.08), MAT_BOUNDS, ARCH_OBSTACLES)
    assert best_clear >= 1.15
    assert math.cos(best_yaw) < 0.0  # points away from the wooden arch


def test_cognitive_brain_spatial_reposition_and_memory_follow_through() -> None:
    brain = MicroduckCognitiveBrain(enable_gemini=False)

    # 1. Intrinsic exploration
    p0 = brain.plan_intrinsic_explore(_make_snap(t_s=0.0, duck_xy=(-0.88, -0.02)))
    assert p0.steps[0].action == "EXPLORE_SCAN"
    assert "_" not in p0.thought

    # 2. Ball enters view -> sets unfinished desire in working memory
    p1 = brain.react_to_ball_entering_view(_make_snap(t_s=2.2, duck_xy=(-0.85, 0.0)))
    assert [s.action for s in p1.steps] == ["APPROACH_BOOP", "BEAK_BOOP", "CHASE_BALL"]
    assert brain.unfinished_desire == "knock_down_tower"

    # 3. Conversational check-in references current activity & unfinished goal naturally
    p2 = brain.react_to_verbal_utterance("Hey buddy, what are you up to?", _make_snap(t_s=6.5, duck_xy=(-0.1, 0.0)))
    assert p2.steps[0].action == "TURN_TO_SPEAKER"
    assert "blocks" in p2.thought.lower()
    assert "..." not in p2.thought

    # 4. Somersault requested (WITHOUT mentioning bow!) while facing tight south rail (< 1.15m)
    # -> inserts REPOSITION_OPEN_SPACE AND autonomously decides to take a bow afterward!
    tight_snap = _make_snap(t_s=13.0, duck_xy=(0.15, -0.10), duck_yaw=math.radians(-70.0))
    p3 = brain.react_to_verbal_utterance("Forget the ball, show me a summer salt.", tight_snap)
    assert p3.repositioned_for_space is True
    assert [s.action for s in p3.steps] == ["REPOSITION_OPEN_SPACE", "SOMERSAULT", "PROUD_BOW"]
    assert "bow" in p3.steps[2].thought.lower()
    assert all("_" not in s.thought and "..." not in s.thought for s in p3.steps)

    # 5. Autonomous memory follow-through resumes smashing the wooden tower!
    p4 = brain.plan_memory_follow_through(_make_snap(t_s=21.0, duck_xy=(-0.60, 0.0)))
    assert p4.source == "MEMORY_RESUME"
    assert [s.action for s in p4.steps] == ["LINE_UP_KICK", "KICK_TOWER", "CELEBRATE_GLANCE"]


def test_living_cognitive_showcase_physics_rollout_passes_all_gates() -> None:
    sim = simulate_living_cognitive_showcase(use_real_asr=False)
    assert sim["fell"] is False
    assert sim["stayed_on_mat"] is True
    assert sim["max_obstacle_stall_s"] <= 2.5
    assert sim["boop_ball_travel_cm"] >= 20.0
    assert sim["spatial_repositioned_before_somersault"] is True
    assert sim["somersault_launch_clearance_m"] >= 0.65
    assert sim["inversions"] >= 1
    assert "proud_bow_start" in sim["events"]
    if sim["proud_bow_rmse_deg"] is not None:
        assert sim["proud_bow_rmse_deg"] <= 8.0
    assert sim["toppled_blocks"] >= 3, {
        "toppled_blocks": sim["toppled_blocks"],
        "last_kick_start": sim["events"].get("real_kick_start"),
        "tower_strike": sim["events"].get("tower_strike"),
        "celebrate_start": sim["events"].get("celebrate_start"),
        "ticks": len(sim["phase_log"]),
        "last_phase": sim["phase_log"][-1:] or None,
        "kick_attempts": sum(
            phase == "KICK_TOWER" and (i == 0 or sim["phase_log"][i - 1] != phase)
            for i, phase in enumerate(sim["phase_log"])
        ),
        "final_ball_xy": sim["ball_xy_traj"][-1:].tolist(),
    }
    assert sim["used_robot_tts"] is False
    assert sim["hud_area_frac"] <= 0.12
    seen_policies = {name for name, _ in sim["policy_log"]}
    assert {"Locomotion", "Forward Roll", "Deep Bow", "Ball Strike"}.issubset(seen_policies)
    for txt in sim["displayed_texts"]:
        low = txt.lower()
        assert "..." not in txt
        assert "duckmotion mood" not in low
        assert "proud_bow" not in low
        assert "roulade" not in low
