"""Unit and integration tests for 2D Spatial Cognitive Map, Episodic Memory, Objective Telemetry,
Multi-Environment Studio, and Toggleable LLM Human Scene Partner."""

from __future__ import annotations

import math
import time
import numpy as np

from microduck_brain.ai_human_partner import AIHumanScenePartner
from microduck_brain.autonomous_mind import AutonomousDuckMind, BehaviorStep, Objective
from microduck_brain.autonomous_runtime import AutonomousMicroduckRuntime, RobotObservation
from microduck_brain.cognitive_memory import (
    AllocentricSpatialMap,
    CELL_FREE,
    CELL_OBSTACLE,
    CELL_VISITED,
    EpisodicMemory,
    ObjectiveTelemetryLedger,
)
from microduck_brain.live_sandbox import LiveMicroduckSandbox, STUDIO_ENVIRONMENTS


def test_allocentric_spatial_map_tof_fan_landmarks_and_frontier() -> None:
    """2D cognitive map projects 8-beam ToF rays, keeps landmarks accurate after walking/turning, and finds frontiers."""
    sm = AllocentricSpatialMap(size_m=4.0, resolution_m=0.10)
    # Observe red_ball 0.80 m straight ahead at (0.8, 0.0)
    sm.observe_landmark("red_ball", bearing_rad=0.0, range_m=0.80, now_s=1.0)
    # Cast an 8-beam ToF fan hitting a wall at 1.2 m ahead
    beams = [(math.radians(24.0 - c * (48.0 / 7.0)), 1.20) for c in range(8)]
    for _ in range(3):
        sm.update_from_tof_fan(beams)

    assert sm.coverage_pct > 2.0
    assert int(np.count_nonzero(sm.grid == CELL_OBSTACLE)) >= 3
    assert int(np.count_nonzero(sm.grid == CELL_FREE)) >= 5
    assert int(np.count_nonzero(sm.grid == CELL_VISITED)) >= 4

    # Walk forward 0.40 m and turn 180 degrees -> red_ball at (0.8, 0.0) is now 0.40 m BEHIND (+pi or -pi)
    sm.sync_pose(0.40, 0.0, math.pi)
    ego = sm.get_landmark_egocentric("red_ball", now_s=5.0)
    assert ego is not None
    bearing, dist, conf = ego
    assert abs(abs(bearing) - math.pi) < 0.08
    assert abs(dist - 0.40) < 0.08
    assert conf > 0.9

    # Frontier suggestion returns a valid reachable unvisited point
    fb, fdist, (fx, fy) = sm.suggest_frontier_bearing()
    assert 0.30 <= fdist <= 2.30
    assert abs(fx) < 1.6 and abs(fy) < 1.6
    assert -math.pi <= fb <= math.pi


def test_retry_resets_step_ticks_no_60ms_burn() -> None:
    """Regression test: closed-loop retry must cleanly reset `_step_ticks` instead of burning retries in 60 ms."""
    rt = AutonomousMicroduckRuntime(enable_duckmotion=False)
    obj = Objective(
        title="Test Approach",
        source="VERBAL_COMMAND",
        steps=[BehaviorStep(kind="APPROACH_BALL", target="red_ball", duration_s=0.4, max_retries=2)],
        base_priority=90.0,
    )
    rt.mind.inject_objective(obj, now_s=0.0)
    obs = RobotObservation(
        qpos_15=rt.default_q.copy(),
        qvel_15=np.zeros(15, dtype=np.float64),
        gyro_3=np.zeros(3, dtype=np.float64),
        grav_3=np.array([0.0, 0.0, -1.0], dtype=np.float64),
        now_s=0.02,
    )
    # Run past the first attempt (0.4 s = 20 ticks) without seeing the ball -> triggers retry 1/2
    for i in range(22):
        obs.now_s = (i + 1) * 0.02
        rt.step_tick(obs)

    assert obj.steps[0].retries == 1
    assert not obj.cancelled, "Objective should NOT burn through retries on consecutive ticks!"
    # Run 10 more ticks -> must still be actively running retry 1 (not burned to retry 2 or failed!)
    for i in range(22, 32):
        obs.now_s = (i + 1) * 0.02
        rt.step_tick(obs)
    assert obj.steps[0].retries == 1
    assert not obj.cancelled


def test_episodic_memory_and_telemetry_ledger() -> None:
    """Telemetry ledger tracks completion rate and retry recoveries accurately."""
    led = ObjectiveTelemetryLedger()
    led.on_objective_started(objective_id="o1", title="Kick", source="VERBAL_COMMAND", now_s=1.0, coverage_pct=10.0, steps_planned=2)
    led.on_step_retried("o1", reason="kick_missed")
    led.on_step_succeeded("o1")
    led.on_objective_finished(objective_id="o1", outcome="SUCCESS", now_s=5.0, coverage_pct=18.0)

    s = led.summary()
    assert s["total_finished"] == 1
    assert s["completion_rate_pct"] == 100.0
    assert s["total_retries"] == 1
    assert s["retry_recoveries"] == 1
    assert s["retry_recovery_rate_pct"] == 100.0

    em = EpisodicMemory()
    em.record_episode(t_s=5.0, kind="OBJECTIVE_DONE", title="Kick", outcome="SUCCESS", skill_key="KICK_BALL")
    em.record_dialogue(t_s=5.1, speaker="HUMAN", text="Nice kick!", tone="coach")
    em.record_dialogue(t_s=5.2, speaker="MICRODUCK", text="Quack! Thanks!", tone="proud")
    snap = em.snapshot()
    assert snap["total_episodes"] == 1
    assert snap["skill_stats"]["KICK_BALL"]["success_rate_pct"] == 100.0
    assert len(snap["recent_dialogue"]) == 2


def test_ai_human_scene_partner_modes_llm_json_and_fall_reaction() -> None:
    """AI Human supports all 4 modes, parses structured LLM JSON, and reacts to falls/high tilt."""
    hp = AIHumanScenePartner(seed=123)
    hp.configure(enabled=True, mode="random_mix", now_s=0.0)
    assert hp.avatar.enabled is True

    # Test strict LLM JSON parser (including markdown fence stripping)
    raw = """```json
    {
      "utterance": "Watch that corner, Agent Duck!",
      "duck_command": "explore the room",
      "human_action": "walk_flank",
      "tone_tag": "drama",
      "story_beat": "Act I: Recon",
      "stage_direction": "points to the hallway"
    }
    ```"""
    parsed = hp._parse_llm_json(raw, "gemini:test")
    assert parsed.utterance == "Watch that corner, Agent Duck!"
    assert parsed.duck_command == "explore the room"
    assert parsed.human_action == "walk_flank"
    assert parsed.backend_used == "gemini:test"

    # Test embodied fall awareness
    d_fall = hp._local_improv_turn(
        {"environment_label": "Living Room", "mood": "CAUTIOUS", "is_fallen": True, "tilt_deg": 84.0},
        turn_idx=2,
    )
    assert "84" in d_fall.utterance
    assert d_fall.duck_command == "do a somersault"

    # Test all 4 story modes produce valid directives
    for mode in ("coach", "comedy", "drama", "random_mix"):
        hp.configure(mode=mode, now_s=1.0)
        d = hp._local_improv_turn(
            {"environment_label": "Soccer Pitch", "mood": "PLAYFUL", "map_coverage_pct": 42.0, "blocks_toppled": 0},
            turn_idx=1,
        )
        assert d.utterance and d.human_action


def test_studio_four_environments_and_human_toggle_lifecycle() -> None:
    """Studio hot-switches all 4 environments, spawns/despawns Human cleanly, and updates 2D map."""
    sb = LiveMicroduckSandbox(enable_render=False, enable_vision_onnx=False, enable_gguf=False, environment_key="workshop")
    try:
        for env_key in STUDIO_ENVIRONMENTS:
            res = sb.switch_environment(env_key)
            assert res["environment"] == env_key
            sb.step_once()
            snap = sb.get_telemetry_snapshot()
            assert snap["environment_key"] == env_key
            assert "spatial_map" in snap
            gn = snap["spatial_map"]["grid_n"]
            assert gn == 80 and len(snap["spatial_map"]["grid_str"]) == gn * gn
            assert "telemetry_ledger" in snap

        # Toggle AI Human ON, force a turn, verify dialogue & person landmark, then toggle OFF and verify cleanup
        sb.configure_human({"enabled": True, "mode": "comedy", "action": "next_turn"})
        for _ in range(25):
            if sb.human_partner._thinking:
                time.sleep(0.02)
            sb.step_once()
        snap_on = sb.get_telemetry_snapshot()
        assert snap_on["human"]["enabled"] is True
        assert len(snap_on["human"]["transcript"]) >= 2  # Human turn + Microduck reply
        assert "person" in snap_on["spatial_map"]["landmarks"]

        sb.configure_human({"enabled": False})
        snap_off = sb.get_telemetry_snapshot()
        assert snap_off["human"]["enabled"] is False
        assert "person" not in snap_off["spatial_map"]["landmarks"]
    finally:
        sb.close()


def test_bayesian_log_odds_astar_routes_around_obstacle_and_dual_odom() -> None:
    """A* path planner routes around Bayesian log-odds obstacles, and dual odom tracks ATE accurately."""
    sm = AllocentricSpatialMap(size_m=4.0, resolution_m=0.10)
    # Place a solid obstacle wall at x = 0.50 m, y in [-0.30, +0.30]
    for wy in (-0.30, -0.20, -0.10, 0.0, 0.10, 0.20, 0.30):
        cell = sm.world_to_cell(0.50, wy)
        assert cell is not None
        cx, cy = cell
        sm.log_odds[cy, cx] = 3.0
        sm.grid[cy, cx] = CELL_OBSTACLE

    path = sm.plan_path_to(1.0, 0.0)
    assert len(path) >= 3
    # Every planned waypoint must steer around the wall (none inside obstacle cells)
    for px, py in path:
        c = sm.world_to_cell(px, py)
        assert c is not None
        assert sm.grid[c[1], c[0]] != CELL_OBSTACLE

    # Verify dual pose tracking without aliasing
    sm.sync_pose(0.40, 0.10, 0.2)
    sm.set_pose_source("odom")
    sm.integrate_motion(0.20, 0.0, 0.0, 0.5)  # odom moves to ~(0.10, 0.0)
    snap = sm.to_snapshot(now_s=1.0)
    assert snap["pose_source"] == "odom"
    assert snap["gt_pose"]["x"] == 0.4
    assert snap["odom_pose"]["x"] != snap["gt_pose"]["x"]
    expected_ate = math.hypot(snap["gt_pose"]["x"] - snap["odom_pose"]["x"], snap["gt_pose"]["y"] - snap["odom_pose"]["y"])
    assert abs(snap["odom_ate_m"] - expected_ate) < 1e-2


def test_studio_research_lab_sim2real_diagnostics_and_csv_export() -> None:
    """Research Lab perturbations, HW calibration recovery, foot GRF, A* click-nav, and unaliased CSV export."""
    import csv
    import io

    sb = LiveMicroduckSandbox(enable_render=False, enable_vision_onnx=False, enable_gguf=False, environment_key="workshop")
    try:
        sb.configure_sim2real({
            "backlash_deg": 1.5,
            "latency_ticks": 1,
            "floor_friction": 0.55,
            "imu_bias_deg": 4.5,
            "apply_calibration": False,
            "pose_source": "odom",
        })
        sb.handle_command("stop")
        for _ in range(25):
            sb.step_once()
        uncal = sb.get_telemetry_snapshot()
        uncal_err = abs(uncal["diagnostics"]["perceived_tilt_deg"] - uncal["tilt_deg"])

        sb.configure_sim2real({"apply_calibration": True})
        for _ in range(15):
            sb.step_once()
        cal = sb.get_telemetry_snapshot()
        cal_err = abs(cal["diagnostics"]["perceived_tilt_deg"] - cal["tilt_deg"])
        assert uncal_err > 1.0
        assert cal_err < 0.5

        dg = cal["diagnostics"]
        assert dg["lf_force_n"] + dg["rf_force_n"] > 2.0
        assert len(dg["joint_err_deg"]) == 15
        assert len(dg["joint_torque_nm"]) == 15
        assert len(dg["scope"]) >= 10

        nav = sb.navigate_to_world_xy(0.55, -0.40)
        assert nav["ok"] is True and nav["waypoints"] >= 1

        rows = list(csv.DictReader(io.StringIO(sb.export_trajectory_csv().decode("utf-8"))))
        assert len(rows) >= 35
        last = rows[-1]
        for col in ("pose_source", "gt_x", "gt_y", "gt_yaw", "odom_x", "odom_y", "odom_yaw", "odom_ate_m"):
            assert col in last
        ate_calc = math.hypot(float(last["gt_x"]) - float(last["odom_x"]), float(last["gt_y"]) - float(last["odom_y"]))
        assert abs(ate_calc - float(last["odom_ate_m"])) < 1e-3
    finally:
        sb.close()
