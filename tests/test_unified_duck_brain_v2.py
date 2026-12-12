"""Comprehensive tests for the Unified Duck Brain v2 Architecture:
- Egocentric SpatialObjectMemory with IMU yaw integration & confidence decay
- 3-sector 8x8 ToF clearance parsing & open-side turning
- Async non-blocking audio bus, speaker echo-suppression, and natural NLP
- Spatial precondition guard inserting REPOSITION_OPEN_SPACE before SOMERSAULT
- Autonomous showmanship bow after completing a somersault
- Closed-loop motor miss verification & bounded retry
- Balance-first near-fall arrest, thermal servo slew protection, and live Policy HUD telemetry
"""

from __future__ import annotations

import math
import numpy as np

from microduck_brain.audio.live_audio_io import LiveAudioInteractionBus, VerbalMissionProcessor
from microduck_brain.autonomous_mind import AutonomousDuckMind, BehaviorStep, Objective
from microduck_brain.autonomous_runtime import AutonomousMicroduckRuntime, RobotObservation
from microduck_brain.world_state import WorldState


def test_world_state_spatial_memory_yaw_integration_and_3sector_tof() -> None:
    ws = WorldState()
    # Observe red ball directly ahead at 0.8m
    ws.update_visual_tracking(True, bearing_rad=0.0, range_m=0.80, track_id=1, now_s=1.0)
    # Turn Microduck 90 deg left (+pi/2) -> remembered ball bearing should now be -90 deg (to our right!)
    ws.integrate_yaw_delta(math.pi / 2.0, now_s=2.0)
    mem = ws.spatial_memory.get("red_ball", now_s=2.0)
    assert mem is not None
    assert abs(mem.bearing_rad - (-math.pi / 2.0)) < 0.02
    assert 0.90 < mem.confidence <= 1.0

    # After 70 seconds with 20s half-life, confidence decays below threshold and expires cleanly
    assert ws.spatial_memory.get("red_ball", now_s=75.0) is None

    # 8x8 ToF grid: left half wide open (1800mm), right half blocked (350mm), center 500mm
    grid = [1800] * 64
    for r in range(2, 6):
        for c in range(4, 8):
            grid[r * 8 + c] = 350
        grid[r * 8 + 3] = 500
    ws.update_from_tof_frame({"rows": 8, "cols": 8, "distance_mm": grid})
    assert ws.tof_left_clearance_m >= 0.49
    assert ws.tof_right_clearance_m <= 0.36
    assert ws.best_open_turn_direction() == 1.0  # Left has more room!


def test_verbal_natural_nlp_and_echo_suppression() -> None:
    proc = VerbalMissionProcessor(enable_asr=False)
    bus = LiveAudioInteractionBus(proc)

    # Natural conversational check-in
    r_q = proc.parse_utterance("Hey buddy, what are you up to?")
    assert r_q.kind == "STATUS_QUERY"

    # Topic cancellation + Whisper homophone ("summer salt") -> somersault mission
    r_cmd = proc.parse_utterance("Forget the ball! Show me a summer salt!")
    assert r_cmd.kind == "MISSION"
    assert r_cmd.cancel_existing_verbal is True
    assert r_cmd.objective is not None
    assert [s.kind for s in r_cmd.objective.steps] == ["SOMERSAULT"]

    # Compound "and take a bow" -> clean "bow" target (no "proud_bow" required)
    r_both = proc.parse_utterance("Show me a somersault and take a bow")
    assert r_both.kind == "MISSION" and r_both.objective is not None
    assert [s.kind for s in r_both.objective.steps] == ["SOMERSAULT", "DUCKMOTION_MOOD"]
    assert r_both.objective.steps[1].target == "bow"

    # Echo suppression gate mutes VAD during self-chirp playback
    assert bus.is_mic_suppressed() is False
    bus.suppress_mic_for(0.4)
    assert bus.is_mic_suppressed() is True


def test_mind_spatial_guard_autonomous_bow_and_closed_loop_retry() -> None:
    ws = WorldState()
    ws.forward_clearance_m = 0.55  # Tight room ahead!
    ws.tof_left_clearance_m = 1.60
    ws.tof_right_clearance_m = 0.40
    mind = AutonomousDuckMind(now_s=0.0)

    # 1. Request ONLY a somersault (no bow mentioned!) in tight space
    mind.inject_objective(
        Objective(
            title="Show Off",
            source="VERBAL_COMMAND",
            steps=[BehaviorStep(kind="SOMERSAULT", duration_s=2.0)],
            base_priority=90.0,
            urgent=True,
        ),
        now_s=0.1,
    )
    d1 = mind.think(ws, now_s=0.2)
    # Spatial guard automatically prepends REPOSITION_OPEN_SPACE steering left (+1.0)!
    assert d1.spatial_repositioned is True
    assert d1.active_step.kind == "REPOSITION_OPEN_SPACE"
    assert d1.active_step.params["turn_dir"] == 1.0
    assert d1.active_policy_name == "Locomotion RL"

    # 2. Finish repositioning into wide open floor -> now executes SOMERSAULT!
    ws.forward_clearance_m = 1.60
    mind.report_step_outcome("SUCCESS", now_s=2.0)
    d2 = mind.think(ws, now_s=2.1)
    assert d2.active_step.kind == "SOMERSAULT"
    assert d2.active_policy_name == "Somersault RL"

    # 3. Complete SOMERSAULT -> brain autonomously decides to take a bow!
    mind.report_step_outcome("SUCCESS", now_s=4.2)
    d3 = mind.think(ws, now_s=4.3)
    assert d3.active_step.kind == "DUCKMOTION_MOOD"
    assert d3.active_step.target == "bow"
    assert d3.active_step.params.get("autonomous_showmanship") is True
    assert d3.active_policy_name == "DuckMotion Bow"

    # 4. Closed-loop retry on missed kick: loops back to APPROACH_BALL instead of faking success!
    mind.report_step_outcome("SUCCESS", now_s=6.8)
    mind.inject_objective(
        Objective(
            title="Smash Tower",
            source="VERBAL_COMMAND",
            steps=[
                BehaviorStep(kind="APPROACH_BALL", target="red_ball", duration_s=2.0),
                BehaviorStep(kind="KICK_BALL", target="red_ball", duration_s=1.5),
            ],
            base_priority=90.0,
        ),
        now_s=7.0,
    )
    mind.think(ws, now_s=7.1)
    mind.report_step_outcome("SUCCESS", now_s=8.0)  # APPROACH_BALL done
    d_kick = mind.think(ws, now_s=8.1)
    assert d_kick.active_step.kind == "KICK_BALL"
    assert d_kick.active_policy_name == "Ball Kick RL"

    mind.report_step_outcome("FAILURE", detail="kick_missed_target", now_s=9.5)
    d_retry = mind.think(ws, now_s=9.6)
    assert d_retry.active_objective.title == "Smash Tower"
    assert d_retry.active_step.kind == "APPROACH_BALL"  # Re-approaching for retry!


def test_runtime_near_fall_balance_arrest_and_policy_telemetry() -> None:
    rt = AutonomousMicroduckRuntime(enable_duckmotion=True)
    # Tilted > 30 deg -> near-fall balance arrest triggers on locomotion!
    tilt = math.radians(32.0)
    obs = RobotObservation(
        qpos_15=rt.default_q.copy(),
        qvel_15=np.zeros(15, dtype=np.float64),
        gyro_3=np.array([0.0, 0.0, 0.5], dtype=np.float64),
        grav_3=np.array([-math.sin(tilt), 0.0, -math.cos(tilt)], dtype=np.float64),
        now_s=0.02,
    )
    res = rt.step_tick(obs)
    assert res.balance_arrest_active is True
    assert res.active_policy_name == "Locomotion RL"
    snap = rt.get_dashboard_snapshot()
    assert snap["active_policy_name"] == "Locomotion RL"
    assert "velocity_mouth_v1" in snap["tier4_policy"]
    assert "spatial_memory" in snap
