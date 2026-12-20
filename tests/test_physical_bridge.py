"""
Unit tests for Pollen Robotics physical hardware bridge and WorldState ingestion.
"""

from unittest.mock import MagicMock
import pytest
from microduck_brain.pollen_bridge import PollenRobotdClient, parse_endpoint
from microduck_brain.world_state import WorldState
from scripts.run_physical_microduck import PhysicalMicroduckController


def test_parse_endpoint():
    # Unix socket paths
    family, addr = parse_endpoint("/run/robotd.sock")
    assert family == "unix"
    assert addr is None

    # TCP host and port
    family, addr = parse_endpoint("192.168.1.100:8088")
    assert family == "tcp"
    assert addr == ("192.168.1.100", 8088)

    family, addr = parse_endpoint("tcp://microduck.local:8088")
    assert family == "tcp"
    assert addr == ("microduck.local", 8088)

    # Windows file path should not be parsed as TCP
    family, addr = parse_endpoint("C:\\Users\\test\\robotd.sock")
    assert family == "unix"


def test_world_state_telemetry_orientation_and_safety():
    ws = WorldState()

    # Normal upright posture: gravity is [0, 0, -1]
    ws.update_from_robot_state({
        "safety": {
            "fallen": False,
            "limp": False,
            "gravity": [0.0, 0.0, -1.0],
        },
        "battery": {
            "volts": 7.4,
            "percent": 80.0,
        },
    })
    d = ws.to_dict()
    assert d["is_fallen"] is False
    assert d["is_limp"] is False
    assert d["stability"] == "HIGH"
    assert d["battery_volts"] == 7.4
    assert d["is_brownout_risk"] is False

    # Fallen state
    ws.update_from_robot_state({
        "safety": {
            "fallen": True,
            "limp": True,
            "gravity": [0.0, -1.0, 0.0],
        },
    })
    d = ws.to_dict()
    assert d["is_fallen"] is True
    assert d["is_limp"] is True


def test_world_state_battery_brownout_hysteresis():
    ws = WorldState()

    # Initial normal voltage
    ws.update_battery_voltage(7.4)
    assert ws.is_brownout_risk is False

    # Brownout condition (<= 6.5V)
    ws.update_battery_voltage(6.4)
    assert ws.is_brownout_risk is True

    # Voltage sags up slightly to 6.6V (below 6.8V upper threshold)
    ws.update_battery_voltage(6.6)
    assert ws.is_brownout_risk is True  # Hysteresis keeps lockout active

    # Full recovery to 7.2V
    ws.update_battery_voltage(7.2)
    assert ws.is_brownout_risk is False


def test_world_state_tof_depth_processing():
    ws = WorldState()

    # 8x8 matrix = 64 zones with 1500 mm depth
    tof_frame_clear = {
        "rows": 8,
        "cols": 8,
        "distance_mm": [1500] * 64,
    }
    clearance = ws.update_from_tof_frame(tof_frame_clear)
    assert clearance == 1.5

    # Center zone obstacle at 200 mm (0.2m)
    depths = [1500] * 64
    for r in range(2, 6):
        for c in range(2, 6):
            depths[r * 8 + c] = 200

    tof_frame_obstacle = {
        "rows": 8,
        "cols": 8,
        "distance_mm": depths,
    }
    for _ in range(5):
        ws.update_from_tof_frame(tof_frame_obstacle)

    assert ws.forward_clearance_m == 0.2
    assert ws.obstacle_close is True


def test_physical_controller_safety_locks():
    ctrl = PhysicalMicroduckController(dry_run=True)
    ctrl.start()
    ctrl.set_intent("come")

    # Set brownout condition
    ctrl.world_state.update_battery_voltage(6.2)
    assert ctrl.world_state.is_brownout_risk is True

    # Tick should not crash and should refuse locomotion
    ctrl.tick_behavior_tree()

    # Set fallen condition
    ctrl.world_state.update_battery_voltage(7.4)
    ctrl.world_state.is_fallen = True
    ctrl.tick_behavior_tree()

    ctrl.stop()


def test_physical_controller_intent_dispatch_and_behavior_trees():
    ctrl = PhysicalMicroduckController(dry_run=False)
    ctrl.client = MagicMock()
    ctrl.tof_client = MagicMock()
    ctrl.running = True
    ctrl.world_state.update_battery_voltage(7.6)

    # 1. 'quack' dispatches play_sound("quack"), NOT emergency stop
    assert ctrl.set_intent("quack") == "QUACK"
    ctrl.client.play_sound.assert_called_once_with("quack")
    ctrl.client.stop.assert_not_called()

    # 2. 'bow' and 'kick' dispatch stop() + do_skill(...)
    ctrl.client.reset_mock()
    assert ctrl.set_intent("bow") == "SKILL"
    ctrl.client.stop.assert_called_once()
    ctrl.client.do_skill.assert_called_once_with("bow")

    ctrl.client.reset_mock()
    assert ctrl.set_intent("kick") == "SKILL"
    ctrl.client.stop.assert_called_once()
    ctrl.client.do_skill.assert_called_once_with("kick")

    # 3. 'come' -> FOLLOW BT moves forward when clear, stops when obstacle close
    ctrl.client.reset_mock()
    assert ctrl.set_intent("come") == "FOLLOW"
    ctrl.world_state.obstacle_close = False
    ctrl.tick_behavior_tree()
    ctrl.client.move.assert_called_with(vx=0.10, vy=0.0, vyaw=0.0)

    ctrl.client.reset_mock()
    ctrl.world_state.obstacle_close = True
    ctrl.tick_behavior_tree()
    ctrl.client.stop.assert_called_once()

    # 4. 'fetch ball' -> Selector BT: search -> approach -> ground_pick + quack
    ctrl.client.reset_mock()
    assert ctrl.set_intent("fetch ball") == "FETCH"
    ctrl.world_state.ball_visible = False
    ctrl.world_state.obstacle_close = False
    ctrl.tick_behavior_tree()
    ctrl.client.move.assert_called_with(vx=0.0, vy=0.0, vyaw=0.25)

    ctrl.client.reset_mock()
    ctrl.world_state.ball_visible = True
    ctrl.world_state.obstacle_close = False
    ctrl.tick_behavior_tree()
    ctrl.client.move.assert_called_with(vx=0.12, vy=0.0, vyaw=0.0)

    ctrl.client.reset_mock()
    ctrl.world_state.ball_visible = True
    ctrl.world_state.obstacle_close = True
    ctrl.tick_behavior_tree()
    ctrl.client.do_skill.assert_called_once_with("ground_pick")
    ctrl.client.play_sound.assert_called_once_with("quack")
    assert ctrl.active_intent == "WAIT"

    # 5. 'wait' resets intent cleanly and ambient scan clamps to 0 when unstable
    assert ctrl.set_intent("wait") == "WAIT"
    ctrl.world_state.stability = "LOW"
    ctrl.tick_behavior_tree()
    assert ctrl.head_trim == [0.0, 0.0]

    # 6. Brownout lock stops robot and refuses locomotion
    ctrl.client.reset_mock()
    ctrl.set_intent("patrol")
    ctrl.world_state.update_battery_voltage(6.2)
    ctrl.tick_behavior_tree()
    ctrl.client.stop.assert_called_once()
    ctrl.client.move.assert_not_called()

    # 7. Telemetry staleness watchdog stops robot when telemetry goes silent
    import time
    ctrl.client.reset_mock()
    ctrl.world_state.update_battery_voltage(7.6)
    ctrl.set_intent("come")
    ctrl.telemetry_timeout_s = 0.05
    ctrl.last_telemetry_time = time.monotonic() - 1.0
    ctrl.tick_behavior_tree()
    ctrl.client.stop.assert_called_once()
    ctrl.client.move.assert_not_called()


def test_world_state_visual_tracking_debounces_loss_and_type_hints():
    import typing
    hints = typing.get_type_hints(WorldState.update_visual_tracking)
    assert "target_locked" in hints

    ws = WorldState()
    for _ in range(5):
        ws.update_visual_tracking(True, bearing_rad=0.15, range_m=0.5, track_id=7)
    assert ws.target_locked is True
    assert ws.ball_visible is True

    # Losing target lock must debounce ball_visible back to False
    for _ in range(5):
        ws.update_visual_tracking(False, bearing_rad=0.0, range_m=1.0, track_id=None)
    assert ws.target_locked is False
    assert ws.ball_visible is False


def test_visual_track_approach_node_executes_without_name_error():
    from microduck_brain.behavior_tree import VisualTrackApproachNode
    from microduck_brain.skill_latch import SkillStatus

    cmds = []
    node = VisualTrackApproachNode("TrackApproach", velocity_callback=lambda vx, vy, wz: cmds.append((vx, vy, wz)))
    status = node.tick({"target_locked": True, "visual_bearing_rad": 0.2, "visual_range_m": 0.5})
    assert status == SkillStatus.RUNNING
    assert len(cmds) == 1
    assert cmds[0][0] > 0.0 and cmds[0][2] < 0.0


def test_physical_controller_visual_servoing_and_search_timeout():
    ctrl = PhysicalMicroduckController(dry_run=False)
    ctrl.client = MagicMock()
    ctrl.tof_client = MagicMock()
    ctrl.running = True
    ctrl.world_state.update_battery_voltage(7.6)

    assert ctrl.set_intent("fetch ball") == "FETCH"
    # Stream locked target slightly to the right at 0.50m
    for _ in range(5):
        ctrl.update_vision_observation(target_locked=True, bearing_rad=0.20, range_m=0.50, track_id=1)
    ctrl.client.reset_mock()
    ctrl.tick_behavior_tree()
    assert ctrl.client.move.called
    kwargs = ctrl.client.move.call_args.kwargs
    assert kwargs["vx"] > 0.0
    assert kwargs["vyaw"] < 0.0  # steers right toward positive bearing

    # Target reaches grasp range -> completes pickup + quack
    ctrl.client.reset_mock()
    ctrl.update_vision_observation(target_locked=True, bearing_rad=0.02, range_m=0.19, track_id=1)
    ctrl.tick_behavior_tree()
    ctrl.client.do_skill.assert_called_once_with("ground_pick")
    ctrl.client.play_sound.assert_called_once_with("quack")
    assert ctrl.active_intent == "WAIT"

    # Search timeout triggers FailureExpressionBranch (HEAD_TILT) when stable
    ctrl.client.reset_mock()
    for _ in range(5):
        ctrl.update_vision_observation(target_locked=False)
    ctrl.search_timeout_ticks = 2
    assert ctrl.set_intent("fetch ball") == "FETCH"
    ctrl.tick_behavior_tree()
    ctrl.tick_behavior_tree()
    assert "HEAD_TILT" in ctrl.blackboard.data["executed_gestures"]


def test_autonomous_runtime_run_physical_loop_with_mock_bridge(monkeypatch):
    """Verify AutonomousMicroduckRuntime.run_physical_loop wires subscribe_state, last_tof_frame, and PollenRobotdClient API."""
    import microduck_brain.pollen_bridge as pb
    from microduck_brain.autonomous_runtime import AutonomousMicroduckRuntime
    from microduck_brain.autonomous_mind import BehaviorStep, Objective

    instances: dict[str, object] = {}

    class _MockRobotd:
        def __init__(self, endpoint: str) -> None:
            self.endpoint = endpoint
            self.connected = False
            self.closed = False
            self.hello_clients: list[str] = []
            self.subscriptions: list[tuple[object, object]] = []
            self.moves: list[tuple[float, float, float]] = []
            self.heads: list[tuple[float, float, float, float]] = []
            self.mouths: list[float] = []
            self.skills: list[str] = []
            self.stops = 0
            self.pad_driving = False
            self.tick_i = 0
            self.last_state = {
                "battery": {"volts": 7.5, "percent": 90.0},
                "safety": {"fallen": False, "limp": False, "gravity": [0.0, 0.0, -1.0]},
                "imu": {"gyro": [0.0, 0.0, 0.0]},
                "joints": {"position": [0.0] * 15, "velocity": [0.0] * 15},
            }
            instances["robotd"] = self

        def connect(self, timeout: float = 2.0) -> bool:
            self.connected = True
            return True

        def hello(self, client_name: str = "duckbrain"):
            self.hello_clients.append(client_name)
            return {"result": {"ok": True}}

        def subscribe_state(self, callback, hz=None) -> bool:
            self.subscriptions.append((callback, hz))
            return True

        def is_pad_driving(self) -> bool:
            return self.pad_driving

        def move(self, vx: float, vy: float, vyaw: float) -> bool:
            self.moves.append((vx, vy, vyaw))
            self.tick_i += 1
            return True

        def head(self, neck_pitch: float, head_pitch: float, head_yaw: float, head_roll: float) -> bool:
            self.heads.append((neck_pitch, head_pitch, head_yaw, head_roll))
            return True

        def mouth(self, open_ratio: float) -> bool:
            self.mouths.append(open_ratio)
            return True

        def do_skill(self, skill_name: str):
            self.skills.append(skill_name)
            return {"result": {"accepted": True}}

        def stop(self):
            self.stops += 1
            return {"result": {"stopped": True}}

        def close(self) -> None:
            self.closed = True

    class _MockTof:
        center_mm = 190
        floor_mm = 450

        def __init__(self, endpoint: str) -> None:
            self.endpoint = endpoint
            self.connected = False
            self.closed = False
            depths = [1500] * 64
            for c in range(8):
                depths[7 * 8 + c] = self.floor_mm
            for r in range(2, 6):
                for c in range(2, 6):
                    depths[r * 8 + c] = self.center_mm
            self.last_tof_frame = {"rows": 8, "cols": 8, "distance_mm": depths}
            instances["tofd"] = self

        def connect(self, timeout: float = 2.0) -> bool:
            self.connected = True
            return True

        def close(self) -> None:
            self.closed = True

    monkeypatch.setattr(pb, "PollenRobotdClient", _MockRobotd)
    monkeypatch.setattr(pb, "PollenTofClient", _MockTof)
    from microduck_brain.audio.live_audio_io import LiveAudioInteractionBus
    played_cues: list[str] = []
    monkeypatch.setattr(LiveAudioInteractionBus, "play_duck_chirp_async", lambda self, cue: played_cues.append(cue))

    rt = AutonomousMicroduckRuntime(enable_duckmotion=False, think_every_ticks=1)
    # 1. Normal autonomous loop ingests last_tof_frame, subscribes state, sends move/head/mouth, stops cleanly on exit
    rt.run_physical_loop(
        robotd_endpoint="127.0.0.1:8088",
        tofd_endpoint="127.0.0.1:8089",
        enable_mic=False,
        max_duration_s=0.14,
    )
    r_mock: _MockRobotd = instances["robotd"]  # type: ignore[assignment]
    t_mock: _MockTof = instances["tofd"]  # type: ignore[assignment]
    assert r_mock.connected is True and r_mock.closed is True
    assert t_mock.connected is True and t_mock.closed is True
    assert r_mock.hello_clients == ["duckbrain"]
    assert len(r_mock.subscriptions) == 1 and r_mock.subscriptions[0][1] == 50
    assert rt.world.forward_clearance_m == pytest.approx(0.19, abs=1e-6)
    assert rt.world.obstacle_close is True
    assert len(r_mock.moves) >= 1
    assert len(r_mock.heads) == len(r_mock.moves)
    assert len(r_mock.mouths) == len(r_mock.moves)
    assert r_mock.stops >= 1  # Safe stop on exit

    # 2. Episodic skill dispatches do_skill() cleanly when ToF path is clear
    monkeypatch.setattr(_MockTof, "center_mm", 1500)
    rt2 = AutonomousMicroduckRuntime(enable_duckmotion=False, think_every_ticks=1)
    rt2.mind.inject_objective(
        Objective(
            title="Test Bow",
            source="VERBAL_COMMAND",
            steps=[BehaviorStep(kind="DEEP_BOW", duration_s=1.0)],
            base_priority=90.0,
            urgent=True,
        ),
        now_s=0.0,
    )
    rt2.run_physical_loop(enable_mic=False, max_duration_s=0.06)
    r2: _MockRobotd = instances["robotd"]  # type: ignore[assignment]
    assert "bow" in r2.skills

    # 3. Pad-driving yields control (no move/head/mouth sent while human gamepad owns robot.move)
    rt3 = AutonomousMicroduckRuntime(enable_duckmotion=False, think_every_ticks=1)
    orig_init = _MockRobotd.__init__

    def _pad_init(self, endpoint: str) -> None:
        orig_init(self, endpoint)
        self.pad_driving = True

    monkeypatch.setattr(_MockRobotd, "__init__", _pad_init)
    rt3.run_physical_loop(enable_mic=False, max_duration_s=0.06)
    r3: _MockRobotd = instances["robotd"]  # type: ignore[assignment]
    assert r3.moves == [] and r3.heads == [] and r3.mouths == [] and r3.skills == []
    assert r3.stops >= 1  # Safe stop on loop exit

    # 4. Brownout state (6.2V < 6.5V) in robotd.last_state triggers safety stop and prevents locomotion
    rt4 = AutonomousMicroduckRuntime(enable_duckmotion=False, think_every_ticks=1)

    def _low_batt_init(self, endpoint: str) -> None:
        orig_init(self, endpoint)
        self.last_state["battery"] = {"volts": 6.2, "percent": 5.0}

    monkeypatch.setattr(_MockRobotd, "__init__", _low_batt_init)
    rt4.run_physical_loop(enable_mic=False, max_duration_s=0.08)
    r4: _MockRobotd = instances["robotd"]  # type: ignore[assignment]
    assert rt4.world.is_brownout_risk is True
    assert r4.stops >= 1
    assert all(vx == 0.0 and vy == 0.0 and vyaw == 0.0 for (vx, vy, vyaw) in r4.moves)


def test_find_ort_lib_matches_versioned_linux_so(monkeypatch, tmp_path):
    """Verify _find_ort_lib matches versioned Linux libonnxruntime.so.* and excludes _providers_."""
    import importlib.util
    from pathlib import Path
    import onnxruntime

    hil_path = Path(__file__).resolve().parent / "test_hil_bringup.py"
    spec = importlib.util.spec_from_file_location("_test_hil_bringup_mod", hil_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    _find_ort_lib = mod._find_ort_lib

    capi = tmp_path / "capi"
    capi.mkdir()
    (capi / "libonnxruntime_providers_shared.so").write_bytes(b"prov")
    (capi / "libonnxruntime.so.1.32.0").write_bytes(b"ort")
    (capi / "onnxruntime_pybind11_state.cpython-312-x86_64-linux-gnu.so").write_bytes(b"pyb")

    fake_init = tmp_path / "__init__.py"
    fake_init.write_text("", encoding="utf-8")
    monkeypatch.setattr(onnxruntime, "__file__", str(fake_init))
    found = _find_ort_lib()
    assert found.name == "libonnxruntime.so.1.32.0"
