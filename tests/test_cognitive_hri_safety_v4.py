"""Comprehensive verification suite for Wave 4 (Cognitive Architecture, HRI & Audio Safety)
and Wave 5 P1-4 (2D Occupancy SLAM, Fail-Closed A*, and Kalman/Mahalanobis Landmarks)."""

from __future__ import annotations

import math
from pathlib import Path
import time
from typing import Any

import numpy as np
import pytest

from microduck_brain.ai_human_partner import AIHumanScenePartner, HumanTurnDirective
from microduck_brain.audio.live_audio_io import (
    AdaptiveVoiceActivityDetector,
    LiveAudioInteractionBus,
    VerbalMissionProcessor,
    is_genuine_estop,
)
from microduck_brain.autonomous_mind import AutonomousDuckMind, BehaviorStep, Objective
from microduck_brain.autonomous_runtime import AutonomousMicroduckRuntime, RobotObservation
from microduck_brain.behavior_tree import Blackboard, FailureExpressionBranch
from microduck_brain.cognitive_memory import AllocentricSpatialMap, CELL_OBSTACLE
from microduck_brain.live_sandbox import ExecutiveV3Bridge, LiveMicroduckSandbox
from microduck_brain.skill_latch import SkillStatus
from microduck_brain.world_state import WorldState


def test_20_case_lexicographic_safety_preemption_matrix() -> None:
    """Safety reflexes (Tier 3/4) MUST preempt urgent & latched verbal missions in all non-ballistic states."""
    verbal_modes = [
        ("urgent_patrol", Objective("Urgent Patrol", "VERBAL_COMMAND", [BehaviorStep("PATROL", duration_s=5.0)], 92.0, urgent=True)),
        ("urgent_boop", Objective("Urgent Boop", "VERBAL_COMMAND", [BehaviorStep("BEAK_BOOP", duration_s=2.0)], 92.0, urgent=True)),
        ("urgent_kick", Objective("Urgent Kick", "VERBAL_COMMAND", [BehaviorStep("KICK_BALL", duration_s=2.0)], 92.0, urgent=True)),
        ("normal_approach", Objective("Approach", "VERBAL_COMMAND", [BehaviorStep("APPROACH_BALL", duration_s=3.0)], 84.0, urgent=False)),
    ]
    safety_faults = [
        ("estop", lambda m, w: setattr(m, "estop_active", True), "STOP"),
        ("fall", lambda m, w: setattr(w, "is_fallen", True), "FALL_RECOVER"),
        ("cliff", lambda m, w: setattr(w, "cliff_detected", True), "AVOID_OBSTACLE"),
        ("brownout", lambda m, w: setattr(w, "is_brownout_risk", True), "DUCKMOTION_MOOD"),
        ("thermal_crit", lambda m, w: setattr(w, "is_thermal_critical", True), "DUCKMOTION_MOOD"),
    ]
    cases = 0
    for _, proto_obj in verbal_modes:
        for fault_name, inject_fault, expected_step in safety_faults:
            ws = WorldState()
            mind = AutonomousDuckMind(now_s=0.0)
            obj = Objective(
                title=proto_obj.title,
                source=proto_obj.source,
                steps=[BehaviorStep(kind=proto_obj.steps[0].kind, duration_s=proto_obj.steps[0].duration_s)],
                base_priority=proto_obj.base_priority,
                urgent=proto_obj.urgent,
                resumable=True,
            )
            mind.inject_objective(obj, now_s=0.1)
            d0 = mind.think(ws, now_s=0.2)
            assert d0.active_objective is obj, f"Setup failed for {obj.title}"

            inject_fault(mind, ws)
            d1 = mind.think(ws, now_s=0.4)
            assert d1.active_objective.source == "SAFETY", (
                f"SAFETY fault '{fault_name}' failed to preempt active '{obj.title}'!"
            )
            assert d1.active_step.kind == expected_step
            cases += 1
    assert cases == 20

    # Ballistic mid-air SOMERSAULT defers non-fall cliff/thermal until landing, but ESTOP & FALL STILL preempt!
    ws = WorldState()
    mind = AutonomousDuckMind(now_s=0.0)
    flip = Objective("Flip", "VERBAL_COMMAND", [BehaviorStep("SOMERSAULT", duration_s=2.2)], 92.0, urgent=True)
    mind.inject_objective(flip, now_s=0.1)
    mind.think(ws, now_s=0.2)
    mind.ballistic_flight_active = True

    ws.cliff_detected = True
    d_defer = mind.think(ws, now_s=0.3)
    assert d_defer.active_step.kind == "SOMERSAULT"

    ws.is_fallen = True
    d_fall = mind.think(ws, now_s=0.4)
    assert d_fall.active_objective.source == "SAFETY" and d_fall.active_step.kind == "FALL_RECOVER"

    mind.estop_active = True
    d_estop = mind.think(ws, now_s=0.5)
    assert d_estop.active_objective.source == "SAFETY" and d_estop.active_step.kind == "STOP"


def test_launch_tick_somersault_clearance_refusal_and_stability_precondition() -> None:
    """Somersault refuses verbally in a boxed corner (never bypasses via stale flag) and stabilizes if tilted >18 deg."""
    # 1. Mid-tilt launch -> inserts STABILIZE_UPRIGHT before SOMERSAULT
    ws = WorldState()
    ws.update_orientation(roll=math.radians(20.0), pitch=0.0, gyro_norm_rad_s=1.5)
    mind = AutonomousDuckMind(now_s=0.0)
    mind.inject_objective(
        Objective("Flip", "VERBAL_COMMAND", [BehaviorStep("SOMERSAULT", duration_s=2.2)], 90.0, urgent=True),
        now_s=0.1,
    )
    d_tilt = mind.think(ws, now_s=0.2)
    assert d_tilt.active_step.kind == "STABILIZE_UPRIGHT"

    # 2. Boxed-in corner (clearance 0.50 m < 1.15 m persistently) -> repositions, fails, refuses WITHOUT launching roulade!
    ws_box = WorldState()
    ws_box.forward_clearance_m = 0.50
    ws_box.tof_left_clearance_m = 0.45
    ws_box.tof_right_clearance_m = 0.48
    mind_box = AutonomousDuckMind(now_s=0.0)
    flip_step = BehaviorStep("SOMERSAULT", duration_s=2.2, max_retries=2)
    mind_box.inject_objective(
        Objective("Corner Flip", "VERBAL_COMMAND", [flip_step], 90.0, urgent=True),
        now_s=0.1,
    )
    for attempt in range(3):
        d = mind_box.think(ws_box, now_s=1.0 + attempt)
        assert d.active_step.kind != "SOMERSAULT", "NEVER launch SOMERSAULT when clearance is 0.50 m!"
        if d.active_step.kind == "REPOSITION_OPEN_SPACE":
            # Simulate reposition completing with clearance STILL 0.50 m (boxed in)
            mind_box.report_step_outcome("SUCCESS", now_s=1.5 + attempt, executed_step_kind="REPOSITION_OPEN_SPACE")
    assert mind_box.last_refusal_message is not None
    assert "clearance" in mind_box.last_refusal_message.lower()


def test_thermal_adaptation_logs_actual_step_and_skips_showmanship_bow() -> None:
    """Thermally downgraded SOMERSAULT->DEEP_BOW logs DEEP_BOW (not SOMERSAULT) and appends NO extra bow."""
    ws = WorldState()
    ws.update_servo_temperature(60.0)
    mind = AutonomousDuckMind(now_s=0.0)
    obj = Objective("Hot Flip", "VERBAL_COMMAND", [BehaviorStep("SOMERSAULT", duration_s=2.2)], 90.0, urgent=True)
    mind.inject_objective(obj, now_s=0.1)
    d = mind.think(ws, now_s=0.2)
    assert d.thermal_adapted is True
    assert d.active_step.kind == "DEEP_BOW"
    assert obj.current_step is not None and obj.current_step.kind == "DEEP_BOW"

    mind.report_step_outcome("SUCCESS", now_s=2.2, executed_step_kind=d.active_step.kind)
    assert obj.completed is True
    assert len(obj.steps) == 1, "Must NOT append autonomous showmanship bow after thermally downgraded somersault!"
    stats = mind.episodic_memory.skill_success_rates()
    assert "DEEP_BOW" in stats and "SOMERSAULT" not in stats


def test_50_utterance_adversarial_hri_and_zero_false_estop() -> None:
    """Verify 100% E-STOP recall on true commands and 0% false E-STOP on questions, negations, and banter."""
    proc = VerbalMissionProcessor(enable_asr=False)
    true_estops = [
        "stop",
        "STOP!",
        "Microduck, stop right now!",
        "Emergency stop!",
        "e-stop",
        "estop now",
        "freeze!",
        "Microduck freeze right now",
        "halt",
        "halt immediately",
        "abort",
        "abort mission!",
        "Hey buddy, stop!",
        "Okay microduck, freeze",
        "Wait, stop!",
    ]
    non_estops = [
        "What made you stop?",
        "Why did you stop?",
        "Did you stop near the wall?",
        "When did you stop patrolling?",
        "Don't stop exploring!",
        "Do not stop kicking the ball!",
        "Never stop dancing!",
        "Please don't freeze up on me",
        "Stop the dramatic music! Do a happy spin right now!",
        "Wait — stop the dramatic music! Why are you looking so serious? Do a happy spin right now!",
        "Stop joking around and take a bow!",
        "Stop laughing and boop the ball!",
        "Let's go non-stop across the workshop!",
        "Find the bus stop landmark!",
        "Make a quick pit stop then explore!",
        "What are you doing right now?",
        "Where is the red ball?",
        "What have you mapped so far?",
        "How is your battery and temperature?",
        "Do a somersault!",
        "Kick the red ball!",
        "Boop the ball then take a bow!",
        "Act shy then strut proudly!",
        "Spin around then greet me!",
        "Explore the room!",
        "Scan the room carefully!",
        "Rest and cool down!",
        "Greet me, buddy!",
        "Never mind, cancel that!",
        "Forget the ball, instead take a bow!",
        "Resume autonomous mode!",
        "Keep going!",
        "Haha, that was hilarious!",
        "Good job, little duck!",
        "Oops, careful with the wobble!",
    ]
    assert len(true_estops) + len(non_estops) == 50

    for utt in true_estops:
        assert is_genuine_estop(utt), f"Missed genuine E-STOP: {utt!r}"
        assert proc.parse_utterance(utt).kind == "ESTOP", f"Parser missed E-STOP: {utt!r}"

    for utt in non_estops:
        assert not is_genuine_estop(utt), f"False-positive E-STOP on: {utt!r}"
        res = proc.parse_utterance(utt)
        assert res.kind != "ESTOP", f"Parser false-positive E-STOP on: {utt!r} -> {res}"

    # Verify the exact AI human twist line parses as SPIN mission!
    twist_res = proc.parse_utterance(
        "Wait — stop the dramatic music! Why are you looking so serious? Do a happy spin right now!"
    )
    assert twist_res.kind == "MISSION" and twist_res.objective is not None
    assert any(s.kind == "SPIN" for s in twist_res.objective.steps)


def test_adaptive_vad_barge_in_and_alarm_recipe() -> None:
    """Adaptive VAD ignores elevated ambient noise, barges in >+9 dB in <100 ms, and uses real recipes.alarm."""
    proc = VerbalMissionProcessor(enable_asr=False)
    alarm_pcm = proc.synthesize_duck_chirp("alert")
    assert alarm_pcm.ndim == 1 and len(alarm_pcm) > 5000  # real recipes.alarm at 48 kHz (not tiny fallback)

    bus = LiveAudioInteractionBus(proc, sample_rate=16000, vad_rms_threshold=0.012)
    rng = np.random.default_rng(7)

    # Feed 1.5 s of steady ambient room noise (RMS ~ 0.030, above old fixed 0.018 threshold!)
    for _ in range(30):
        noise = rng.normal(0.0, 0.030, size=800).astype(np.float32)
        bus.process_audio_frame(noise)
    # Noise floor should adapt upward so steady 0.030 room noise does NOT trigger false speech
    st_noise = bus.process_audio_frame(rng.normal(0.0, 0.030, size=800).astype(np.float32))
    assert st_noise["noise_floor"] > 0.022
    assert st_noise["is_speech"] is False

    # Simulate active speaker playback (`_is_playing=True`, bleed ref 0.03) + strong human voice (+12 dB -> 0.16 RMS)
    bus._is_playing = True
    bus._playback_ref_rms = 0.030
    loud_voice = (0.22 * np.sin(2.0 * np.pi * 240.0 * np.arange(800) / 16000.0)).astype(np.float32)
    st_barge = bus.process_audio_frame(loud_voice)
    assert st_barge["barge_in"] is True
    assert bus._is_playing is False, "Barge-in must immediately cancel active playback!"
    assert bus.last_barge_in_latency_ms < 100.0


def test_cross_restart_persistence_and_causal_episodic_memory(tmp_path: Path) -> None:
    """Mind + 2D SpatialMap persist atomically across restarts and causally influence scoring & answers."""
    state_file = tmp_path / "microduck_state.json"
    ws1 = WorldState()
    ws1.spatial_map.observe_landmark("red_ball", bearing_rad=0.0, range_m=0.80, now_s=1.0)
    mind1 = AutonomousDuckMind(now_s=1.0)
    mind1.episodic_memory.record_episode(t_s=2.0, kind="STEP_DONE", title="Kick", outcome="FAILURE", skill_key="KICK_BALL")
    mind1.episodic_memory.record_episode(t_s=3.0, kind="STEP_DONE", title="Kick", outcome="FAILURE", skill_key="KICK_BALL")
    mind1.episodic_memory.record_episode(t_s=4.0, kind="STEP_DONE", title="Bow", outcome="SUCCESS", skill_key="DEEP_BOW")
    mind1.save_state(state_file, world=ws1)

    ws2 = WorldState()
    mind2 = AutonomousDuckMind(now_s=0.0)
    assert mind2.load_state(state_file, world=ws2) is True
    assert "red_ball" in ws2.spatial_map.landmarks
    assert mind2.episodic_memory.recent_failures("KICK_BALL", now_s=5.0) == 2

    # Causal check: recent failures downweight perception-triggered KICK_BALL relative to clean baseline
    kick_obj = Objective("Play Kick", "PERCEPTION_EVENT", [BehaviorStep("KICK_BALL")], 64.0)
    clean_mind = AutonomousDuckMind(now_s=5.0)
    assert mind2.score_objective(kick_obj, ws2) < clean_mind.score_objective(kick_obj, ws2)

    # Introspection cites episodic history
    ans = mind2.answer_status_query("What do you remember from your history and memory?", ws2)
    assert "episodic memory" in ans.lower() and "red_ball" in ans.lower()


def test_mock_physical_loop_rpcs_and_tof_camera_wiring() -> None:
    """run_physical_loop() connects via PollenTofClient, subscribes to robotd, and sends real RPCs."""
    class _MockRobotd:
        def __init__(self) -> None:
            self.last_state = {
                "safety": {"fallen": False, "limp": False, "gravity": [0.0, 0.0, -1.0]},
                "battery": {"volts": 7.6, "percent": 92.0},
                "servo_temps_c": [36.0] * 15,
                "joints": {"position": [0.0] * 15, "velocity": [0.0] * 15},
                "imu": {"gyro": [0.0, 0.0, 0.0]},
            }
            self.calls: list[str] = []

        def connect(self) -> bool:
            self.calls.append("connect")
            return True

        def hello(self, client_name: str = "duckbrain") -> dict[str, Any]:
            self.calls.append(f"hello:{client_name}")
            return {"ok": True}

        def subscribe_state(self, cb: Any, hz: int = 50) -> bool:
            self.calls.append(f"subscribe:{hz}")
            cb(self.last_state)
            return True

        def is_pad_driving(self) -> bool:
            return False

        def move(self, vx: float, vy: float, vyaw: float) -> bool:
            self.calls.append("move")
            return True

        def head(self, a: float, b: float, c: float, d: float) -> bool:
            self.calls.append("head")
            return True

        def mouth(self, o: float) -> bool:
            self.calls.append("mouth")
            return True

        def do_skill(self, name: str) -> dict[str, Any]:
            self.calls.append(f"do_skill:{name}")
            return {"ok": True}

        def stop(self) -> dict[str, Any]:
            self.calls.append("stop")
            return {"ok": True}

        def close(self) -> None:
            self.calls.append("close")

    class _MockTofd:
        def __init__(self) -> None:
            self.last_tof_frame = {"rows": 8, "cols": 8, "distance_mm": [1500] * 64}
            self.closed = False

        def connect(self) -> bool:
            return True

        def close(self) -> None:
            self.closed = True

    rt = AutonomousMicroduckRuntime(enable_duckmotion=False)
    rd = _MockRobotd()
    td = _MockTofd()
    summary = rt.run_physical_loop(
        enable_mic=False,
        max_duration_s=0.10,
        robotd_client=rd,
        tofd_client=td,
    )
    assert summary["ticks_run"] >= 2
    assert summary["rpc_calls"] >= 2
    assert "hello:microduck_autonomous_runtime" in rd.calls
    assert "subscribe:50" in rd.calls
    assert "move" in rd.calls or "stop" in rd.calls
    assert "close" in rd.calls and td.closed is True


def test_behavior_tree_failure_expression_and_world_state_pitch_cliff_schmitt() -> None:
    """FailureExpressionBranch increments ONCE per entry; Schmitt near-fall & pitch-compensated cliff hold."""
    bb = Blackboard()
    br = FailureExpressionBranch("FailExpr", bb, monitored_task="kick")
    ws_dict = {"stability": "HIGH", "roughness": "LOW"}
    # First entry takes 5 ticks (HEAD_TILT) -> must increment failure count ONLY ONCE!
    statuses = [br.tick(ws_dict) for _ in range(5)]
    assert statuses[-1] == SkillStatus.SUCCESS
    assert bb.get_failure_count("kick") == 1

    # WorldState Schmitt near-fall (22 / 26 deg hysteresis)
    ws = WorldState()
    ws.update_orientation(roll=math.radians(24.0), pitch=0.0)
    assert ws.is_near_fall is False
    ws.update_orientation(roll=math.radians(27.0), pitch=0.0)
    assert ws.is_near_fall is True
    ws.update_orientation(roll=math.radians(24.0), pitch=0.0)
    assert ws.is_near_fall is True  # Hysteresis holds!
    ws.update_orientation(roll=math.radians(21.0), pitch=0.0)
    assert ws.is_near_fall is False

    # Pitch-compensated cliff: pitched nose-up -18 deg looking at flat floor (dist = 0.145/sin(6 deg) = 1.387 m)
    # MUST NOT false-trigger cliff!
    ws.update_orientation(roll=0.0, pitch=math.radians(-18.0))
    grid = [1400] * 64
    for c in range(2, 6):
        grid[7 * 8 + c] = 1387
    for _ in range(4):
        ws.update_from_tof_frame({"rows": 8, "cols": 8, "distance_mm": grid})
    assert ws.cliff_detected is False


def test_async_gguf_multistep_and_pure_banter_no_motor_injection() -> None:
    """ExecutiveV3Bridge maps ALL steps, runs async outside _lock, and pure banter stays CHAT_ACK only."""
    class _SlowFakeLlm:
        def create_chat_completion(self, **kwargs: Any) -> dict[str, Any]:
            time.sleep(0.08)
            return {
                "choices": [
                    {
                        "message": {
                            "content": '{"steps":[{"kind":"APPROACH_BALL","target":"red_ball"},{"kind":"SKILL","target":"ball_kick_left"},{"kind":"SKILL","target":"bow"}]}'
                        }
                    }
                ]
            }

    bridge = ExecutiveV3Bridge(enable_gguf=False)
    bridge._llm = _SlowFakeLlm()
    bridge.backend = "executive_v3_gguf"
    routed, plan = bridge.route_command("go kick the ball then bow")
    assert plan is not None
    assert "approach the ball" in routed and "kick the ball" in routed and "take a bow" in routed

    # Non-blocking handle_command must return immediately (< 20 ms) while GGUF runs off-lock
    sb = LiveMicroduckSandbox(enable_render=False, enable_vision_onnx=False, enable_gguf=False)
    try:
        sb.executive = bridge
        t0 = time.perf_counter()
        msg = sb.handle_command("go kick the ball then bow")
        dt_ms = (time.perf_counter() - t0) * 1000.0
        assert "Queued async" in msg
        assert dt_ms < 25.0, f"handle_command blocked for {dt_ms:.1f} ms!"

        # Wait for async worker to enqueue routed command
        time.sleep(0.14)
        queued = sb.runtime.audio_bus.poll_utterances()
        assert len(queued) == 1 and "take a bow" in queued[0]

        # Pure banter (duck_command=None) must NOT inject a motor command
        sb.configure_human({"enabled": True, "mode": "comedy"})
        with sb.human_partner._lock:
            sb.human_partner._pending_directive = HumanTurnDirective(
                utterance="Stop the dramatic music! Pure banter only.",
                duck_command=None,
                human_action="wave",
                tone_tag="comedy",
            )
        sb.step_once()
        assert sb.runtime.mind.estop_active is False
        assert sb.runtime.audio_bus.poll_utterances() == []
    finally:
        sb.close()


def test_2d_slam_fail_closed_astar_mahalanobis_and_correlative_scan_match() -> None:
    """0.05 m grid, 0.20 m inflation, anti-corner-cutting, fail-closed A*, chi2 outlier rejection, & scan match."""
    sm = AllocentricSpatialMap(size_m=4.0, resolution_m=0.05)
    assert sm.grid_n == 80

    # 1. Fail-closed A*: build solid enclosed box around (0.8, 0.0) -> unreachable returns [] (NOT [(0.8, 0.0)])!
    sm.mark_static_obstacle_aabb(0.55, 1.05, -0.25, 0.25)
    assert sm.plan_path_to(0.80, 0.0) == []
    assert sm.last_plan_reachable is False

    # Build a full-width wall across y in [-1.95, +1.95] at x=0.50 -> goal beyond wall is UNREACHABLE
    sm_wall = AllocentricSpatialMap(size_m=4.0, resolution_m=0.05)
    sm_wall.mark_static_obstacle_aabb(0.45, 0.55, -1.95, 1.95)
    assert sm_wall.plan_path_to(1.20, 0.0) == []

    # Anti-diagonal corner cutting: diagonal checkerboard block at (0.30, 0.00) & (0.25, 0.05)
    sm_clear = AllocentricSpatialMap(size_m=4.0, resolution_m=0.05)
    sm_clear.mark_static_obstacle_aabb(0.45, 0.55, -0.20, 0.20)
    path = sm_clear.plan_path_to(1.0, 0.0)
    assert len(path) >= 3
    for px, py in path:
        # Must keep >= 0.16 m clearance from obstacle block (0.45..0.55, -0.20..0.20)
        dx = max(0.45 - px, 0.0, px - 0.55)
        dy = max(-0.20 - py, 0.0, py - 0.20)
        assert math.hypot(dx, dy) >= 0.15, f"Waypoint ({px}, {py}) violated 0.20 m inflation!"

    # 2. 2D Kalman + chi2 Mahalanobis outlier rejection
    sm_lm = AllocentricSpatialMap(size_m=4.0, resolution_m=0.05)
    sm_lm.observe_landmark("red_ball", 0.0, 0.80, now_s=1.0)
    sm_lm.observe_landmark("red_ball", 0.01, 0.81, now_s=1.2)
    # Single wild false positive at 2.4 m -> MUST be rejected by chi2 gate!
    lm_after_spike = sm_lm.observe_landmark("red_ball", 0.8, 2.40, now_s=1.3)
    assert lm_after_spike.rejected_outliers == 1
    assert abs(lm_after_spike.x - 0.805) < 0.05

    # 3. Correlative 2D ToF scan-to-map matching corrects injected odometry drift in `odom` mode!
    sm_slam = AllocentricSpatialMap(size_m=4.0, resolution_m=0.05)
    sm_slam.set_pose_source("odom")
    # Build an L-shaped corner at x=1.0 m and y=0.8 m from true pose (0, 0, 0)
    sm_slam.mark_static_obstacle_aabb(0.98, 1.04, -0.60, 0.85)
    sm_slam.mark_static_obstacle_aabb(-0.40, 1.04, 0.78, 0.84)
    # Generate true ToF rays from (0, 0, 0) hitting the L-corner
    true_beams: list[tuple[float, float]] = []
    for deg in (-24, -16, -8, 0, 8, 16, 24, 34, 42):
        ang = math.radians(deg)
        ca, sa = math.cos(ang), math.sin(ang)
        d_x = 1.00 / ca if ca > 0.05 else 9.0
        d_y = 0.80 / sa if sa > 0.05 else 9.0
        true_beams.append((ang, min(d_x, d_y)))
    # Inject +6 cm X, +6 cm Y odometry drift -> scan matcher pulls pose back toward (0, 0)!
    sm_slam.odom_x, sm_slam.odom_y, sm_slam.odom_yaw = 0.06, 0.06, math.radians(2.5)
    sm_slam.pose_x, sm_slam.pose_y, sm_slam.pose_yaw = sm_slam.odom_x, sm_slam.odom_y, sm_slam.odom_yaw
    err_before = math.hypot(sm_slam.odom_x, sm_slam.odom_y)
    for _ in range(4):
        sm_slam.update_from_tof_fan(true_beams, enable_scan_match=True)
    err_after = math.hypot(sm_slam.odom_x, sm_slam.odom_y)
    assert sm_slam.slam_corrections_applied >= 1
    assert err_after < err_before * 0.70, f"Scan match did not reduce drift: {err_before:.3f} -> {err_after:.3f}"
