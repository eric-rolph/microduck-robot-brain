"""Integration test verifying live 4-Tier DuckBrain execution of the Red Ball story short."""

from __future__ import annotations

import sys
from pathlib import Path

import mujoco
import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / "scripts") not in sys.path:
    sys.path.insert(0, str(ROOT / "scripts"))

import render_duckbrain_red_ball_story_1080p as db_story
import render_microduck_red_ball_story_1080p as story_base


def test_duckbrain_red_ball_story_4tier_execution(monkeypatch: pytest.MonkeyPatch) -> None:
    inferred_ticks: set[int] = set()
    orig_step_vel = db_story._DuckBrainMotorContext.step_vel
    orig_step_episodic = db_story._DuckBrainMotorContext.step_episodic

    def _tracked_step_vel(self: db_story._DuckBrainMotorContext, vx: float, vy: float, vyaw: float) -> None:
        inferred_ticks.add(self.k)
        orig_step_vel(self, vx, vy, vyaw)

    def _tracked_step_episodic(
        self: db_story._DuckBrainMotorContext, key: str, local_k: int, total_k: int, *, use_phase: bool = False
    ) -> None:
        inferred_ticks.add(self.k)
        orig_step_episodic(self, key, local_k, total_k, use_phase=use_phase)

    monkeypatch.setattr(db_story._DuckBrainMotorContext, "step_vel", _tracked_step_vel)
    monkeypatch.setattr(db_story._DuckBrainMotorContext, "step_episodic", _tracked_step_episodic)

    sim = db_story.run_duckbrain_story_sim()
    trace = sim["duckbrain_trace"]

    # Zero ticks may skip policy inference across sub-state or BT node transitions
    expected_ticks = set(range(len(sim["qpos_traj"])))
    skipped_ticks = sorted(expected_ticks - inferred_ticks)
    assert skipped_ticks == [], f"Policy inference skipped on ticks: {skipped_ticks}"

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
    assert any(t["node"] == "PursuitRunOutAndAim" and t.get("event") == "ENTER" for t in t3["node_transitions"])

    # Story event presence & causal ordering
    events = sim["events"]
    for key in ("pursuit_run_out", "aim_and_glance", "real_kick_start", "tower_strike", "story_end"):
        assert key in events, f"Missing expected story event: {key}"
    assert (
        events["pursuit_run_out"]
        < events["aim_and_glance"]
        < events["real_kick_start"]
        < events["tower_strike"]
        < events["story_end"]
    )

    # Zero blocks toppled before the kick is launched
    model = sim["model"]
    data = mujoco.MjData(model)
    data.qpos[:] = sim["qpos_traj"][events["real_kick_start"]]
    mujoco.mj_forward(model, data)
    for bname, bpos0, _, _ in story_base.BLOCK_SPECS:
        bid = int(model.body(bname).id)
        disp = float(np.linalg.norm(data.xpos[bid] - np.asarray(bpos0)))
        assert disp < 0.01, f"Block {bname} displaced {disp:.4f} m before real_kick_start"

    # Tier 4: all 5 mouth-v1 ONNX contracts valid + zero-fall pure rigid-body physics verification
    assert all(v["valid"] for v in trace["tier4_mouth_v1_suite_audit"].values())
    assert sim["fell"] is False
    assert sim["inversions"] == 3
    assert sim["toppled_blocks"] >= 3
    assert sim["stayed_on_mat"] is True


def test_red_ball_tower_static_stability() -> None:
    """Verify the 6-block wooden pyramid stays rock-steady (<5mm drift) over 8s of pure physics."""
    spec = story_base._build_sunlit_craftsman_studio_spec()
    model = spec.compile()
    data = mujoco.MjData(model)

    # Place robot and red ball safely away from the tower so only pure block-stack physics acts on the pyramid
    data.qpos[0:3] = [-0.98, -0.02, 0.12]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    bqadr = int(model.joint("red_ball_free").qposadr[0])
    data.qpos[bqadr : bqadr + 3] = [-0.45, -0.45, story_base.BALL_RADIUS]
    data.qpos[bqadr + 3 : bqadr + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    n_steps = int(round(8.0 / model.opt.timestep))
    for _ in range(n_steps):
        mujoco.mj_step(model, data)
    mujoco.mj_forward(model, data)

    max_disp = 0.0
    for bname, bpos0, _, _ in story_base.BLOCK_SPECS:
        bid = int(model.body(bname).id)
        disp = float(np.linalg.norm(data.xpos[bid] - np.asarray(bpos0)))
        max_disp = max(max_disp, disp)
    assert max_disp < 0.005, f"Tower static drift too large over 8s: max_disp={max_disp:.5f} m"
