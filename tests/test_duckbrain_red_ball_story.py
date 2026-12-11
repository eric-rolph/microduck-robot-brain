"""Integration test verifying live 4-Tier DuckBrain execution of the Red Ball story short."""

from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import render_duckbrain_red_ball_story_1080p as db_story


def test_duckbrain_red_ball_story_4tier_execution() -> None:
    sim = db_story.run_duckbrain_story_sim()
    trace = sim["duckbrain_trace"]

    # Tier 1: live natural-language prompt -> 8 parsed MissionSteps
    steps = trace["tier1_intent_parser"]["parsed_steps"]
    assert len(steps) == 8
    assert [s["target"] for s in steps] == [
        "ball",
        "ground_pick",
        "ball",
        "roulade",
        "ball_kick_left",
        "bow",
        "roulade",
        "roulade",
    ]

    # Tier 2: live WorldState debouncer + stability Schmitt trigger + logit precondition masking
    t2 = trace["tier2_world_state"]
    assert t2["ball_debounced_tick"] is not None
    assert t2["logit_mask_checks"] == len(sim["qpos_traj"])
    assert t2["pickup_unmasked_ticks"] > 0

    # Tier 3: live BehaviorTree + Blackboard + SkillLatch (all latched skills released cleanly)
    t3 = trace["tier3_behavior_tree_and_latch"]
    assert t3["active_latch_at_end"] is None
    for skill in ("ground_pick", "roulade_pursuit", "ball_kick_left", "bow", "roulade_victory_1", "roulade_victory_2"):
        assert skill in t3["blackboard_gestures"]

    # Tier 4: all 5 mouth-v1 ONNX contracts valid + zero-fall pure rigid-body physics verification
    assert all(v["valid"] for v in trace["tier4_mouth_v1_suite_audit"].values())
    assert sim["fell"] is False
    assert sim["inversions"] == 3
    assert sim["toppled_blocks"] >= 3
    assert sim["stayed_on_mat"] is True
