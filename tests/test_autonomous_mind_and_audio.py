"""Unit & end-to-end 50 Hz MuJoCo tests for AutonomousDuckMind, VerbalMissionProcessor, and AutonomousMicroduckRuntime."""

from __future__ import annotations

from microduck_brain.audio.live_audio_io import LiveAudioInteractionBus, VerbalMissionProcessor
from microduck_brain.autonomous_mind import AutonomousDuckMind, BehaviorStep, Objective
from microduck_brain.world_state import WorldState
from scripts.run_autonomous_life_demo import run_autonomous_sim_demo


def test_world_state_thermal_cliff_and_social_sensors() -> None:
    ws = WorldState()
    # Thermal hysteresis
    warn, crit = ws.update_servo_temperature(59.0)
    assert warn is True and crit is False
    warn, crit = ws.update_servo_temperature(69.5)
    assert warn is True and crit is True
    warn, crit = ws.update_servo_temperature(50.0)
    assert warn is False and crit is False

    # Bottom-row ToF cliff detection (center clear at 1.2m, bottom row sudden drop 0.95m)
    grid = [1200] * 64
    for c in range(2, 6):
        grid[7 * 8 + c] = 950
    for _ in range(3):
        ws.update_from_tof_frame({"rows": 8, "cols": 8, "distance_mm": grid})
    assert ws.cliff_detected is True

    # Debounced human sighting
    for _ in range(4):
        ws.update_person_sighting(True, bearing_rad=0.25, range_m=1.1, waving=True)
    assert ws.person_visible is True
    assert ws.person_waving is True


def test_autonomous_mind_priority_weighing_and_resumable_preemption() -> None:
    ws = WorldState()
    mind = AutonomousDuckMind(now_s=0.0)

    # 1. Starts autonomously exploring on intrinsic curiosity
    d0 = mind.think(ws, now_s=0.5)
    assert d0.active_objective.source == "INTRINSIC_DRIVE"
    assert "Explore" in d0.active_objective.title

    # 2. Ball enters vision -> mind reactively switches to play with ball!
    for _ in range(5):
        ws.update_visual_tracking(True, bearing_rad=0.1, range_m=0.55, track_id=7)
    d1 = mind.think(ws, now_s=1.0)
    assert d1.switched_mind is True
    assert d1.active_objective.source == "PERCEPTION_EVENT"
    assert "Ball" in d1.active_objective.title

    # 3. Verbal mission injected -> preempts perceptual curiosity
    proc = VerbalMissionProcessor(enable_asr=False)
    res = proc.apply_to_mind("Patrol the room, then take a proud bow!", mind, ws, now_s=1.5)
    assert res.kind == "MISSION" and res.objective is not None and len(res.objective.steps) == 2
    d2 = mind.think(ws, now_s=1.6)
    assert d2.active_objective.source == "VERBAL_COMMAND"

    # 4. Cliff hazard preempts verbal mission (Safety > Verbal), while keeping verbal mission resumable!
    ws.cliff_detected = True
    d3 = mind.think(ws, now_s=2.0)
    assert d3.active_objective.source == "SAFETY"
    assert d3.active_step.kind == "AVOID_OBSTACLE"
    assert any(o.source == "VERBAL_COMMAND" for o in mind.mission_queue)

    # 5. Hazard clears -> finishes avoid step -> resumes queued verbal mission automatically!
    ws.cliff_detected = False
    mind.report_step_outcome("SUCCESS", now_s=2.8)
    d4 = mind.think(ws, now_s=3.0)
    assert d4.active_objective.source == "VERBAL_COMMAND"


def test_thermal_adaptation_masks_high_torque_acrobatics() -> None:
    ws = WorldState()
    ws.update_servo_temperature(60.0)  # Thermal warn active
    mind = AutonomousDuckMind(now_s=0.0)
    mind.inject_objective(
        Objective(
            title="Acrobatic Request",
            source="VERBAL_COMMAND",
            steps=[BehaviorStep(kind="SOMERSAULT", duration_s=2.2)],
            base_priority=90.0,
            urgent=True,
            reason="User requested somersault",
        ),
        now_s=0.1,
    )
    d = mind.think(ws, now_s=0.2)
    assert d.thermal_adapted is True
    assert d.active_step.kind == "DEEP_BOW"


def test_verbal_processor_introspection_cancellation_and_audio_bus() -> None:
    ws = WorldState()
    ws.update_battery_voltage(7.25, percent=86.0)
    mind = AutonomousDuckMind(now_s=0.0)
    proc = VerbalMissionProcessor(enable_asr=False)
    bus = LiveAudioInteractionBus(proc)

    # Inject multi-step mission + query via non-blocking queue
    bus.push_text("First act shy, then do a somersault, then strut proudly!")
    bus.push_text("What are you doing right now and how is your battery?")
    items = bus.poll_utterances()
    assert len(items) == 2

    r1 = proc.apply_to_mind(items[0], mind, ws, now_s=0.5)
    assert r1.kind == "MISSION" and r1.objective is not None
    assert [s.kind for s in r1.objective.steps] == ["DUCKMOTION_MOOD", "SOMERSAULT", "DUCKMOTION_MOOD"]
    mind.think(ws, now_s=0.6)

    r2 = proc.apply_to_mind(items[1], mind, ws, now_s=0.8)
    assert r2.kind == "STATUS_QUERY"
    assert r2.reply_text is not None
    assert "shy" in r2.reply_text.lower()
    assert "somersault" in r2.reply_text.lower()
    assert "86 percent" in r2.reply_text.lower()

    # Verbal cancellation & emergency stop / resume
    r3 = proc.apply_to_mind("Never mind, cancel that.", mind, ws, now_s=1.0)
    assert r3.kind == "CANCEL"
    assert mind.active_objective is None

    r4 = proc.apply_to_mind("Microduck, freeze right now!", mind, ws, now_s=1.2)
    assert r4.kind == "ESTOP" and mind.estop_active is True

    r5 = proc.apply_to_mind("Okay resume", mind, ws, now_s=1.4)
    assert r5.kind == "RESUME" and mind.estop_active is False

    # Procedural duck voice chirp synthesis works cleanly
    pcm = proc.synthesize_duck_chirp("greet")
    assert pcm.ndim == 1 and len(pcm) > 1000


def test_50hz_mujoco_autonomous_life_demo_e2e() -> None:
    """Full 26-second 50 Hz MuJoCo autonomous life loop proves zero falls, ball reaction, verbal override, and safe sleep."""
    summary = run_autonomous_sim_demo(use_real_asr=False, verbose=False)
    assert summary["fell"] is False
    assert summary["inversions"] >= 1
    assert summary["mind_change_count"] >= 5
    assert len(summary["reply_history"]) == 3
    final_obj = summary["final_mental_state"]["current_objective"]
    assert final_obj is not None and "Safe Power-Down" in final_obj["title"]


def test_autonomous_mind_showcase_rollout_physics_and_thermal_guard() -> None:
    """Verify the 1080p showcase rollout stays on mat, adapts to warm servos, and handles all 4 verbal turns."""
    from scripts.render_autonomous_mind_showcase_1080p import simulate_autonomous_mind_showcase

    sim = simulate_autonomous_mind_showcase(use_real_asr=False)
    assert sim["fell"] is False
    assert sim["stayed_on_mat"] is True
    assert sim["inversions"] >= 1
    assert sim["thermal_adapted_seen"] is True
    assert len(sim["reply_history"]) == 4
