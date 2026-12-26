"""Real-schema wire-protocol contract tests parsed directly from Pollen's Rust `duck-ipc-proto`.

Prevents mock/client drift by asserting Python clients, `MockPollenHardwareServer`, and C++20
`DEFAULT_SERVO_IDS` stay in lockstep with `external/pollen/microduck/duck-ipc-proto/src/lib.rs`.
"""

from __future__ import annotations

import json
from pathlib import Path
import re
import socket
import threading
from unittest.mock import MagicMock

import numpy as np
import pytest

from microduck_brain.pollen_bridge import (
    POLLEN_IPC_API_VERSION,
    POLLEN_SOUND_TAGS,
    PollenRobotdClient,
    PollenTofClient,
    normalize_pollen_sound_tag,
    parse_pollen_robot_state,
)
from microduck_brain.rk3566_support import PollenJsonRpcClient, PollenRobotdContract
from microduck_brain.world_state import WorldState
from scripts.day1_bringup_cli import StagedBringupRunner, _parse_telemetry
from scripts.day1_hardware_sysid import _extract_state_fields
from scripts.mock_pollen_robotd import MockPollenHardwareServer

ROOT = Path(__file__).resolve().parents[1]
POLLEN_PROTO_RS = ROOT / "external" / "pollen" / "microduck" / "duck-ipc-proto" / "src" / "lib.rs"
HW_TRANSPORT_HPP = ROOT / "include" / "hardware_transport.hpp"


def _parse_rust_struct_fields(src: str, struct_name: str) -> set[str]:
    m = re.search(rf"pub struct {struct_name}\s*\{{(.*?)\n\}}", src, re.S)
    assert m, f"Could not find `pub struct {struct_name}` in duck-ipc-proto/src/lib.rs"
    fields: set[str] = set()
    for line in m.group(1).splitlines():
        s = line.strip()
        if not s or s.startswith("//") or s.startswith("#["):
            continue
        fm = re.match(r"pub\s+([a-z_0-9]+)\s*:", s)
        if fm:
            fields.add(fm.group(1))
    return fields


def _parse_rust_enum_snake_variants(src: str, enum_name: str) -> set[str]:
    m = re.search(rf"pub enum {enum_name}\s*\{{(.*?)\n\}}", src, re.S)
    assert m, f"Could not find `pub enum {enum_name}` in duck-ipc-proto/src/lib.rs"
    out: set[str] = set()
    for line in m.group(1).splitlines():
        s = line.strip()
        if not s or s.startswith("//") or s.startswith("#["):
            continue
        vm = re.match(r"([A-Z][A-Za-z0-9]*)\s*,", s)
        if vm:
            snake = re.sub(r"(?<!^)(?=[A-Z])", "_", vm.group(1)).lower()
            out.add(snake)
    return out


def _send_raw_rpc(endpoint: str, payload: dict) -> dict:
    host, port_str = endpoint.rsplit(":", 1)
    with socket.create_connection((host, int(port_str)), timeout=2.0) as s:
        s.sendall((json.dumps(payload) + "\n").encode("utf-8"))
        buf = b""
        while b"\n" not in buf:
            chunk = s.recv(4096)
            if not chunk:
                break
            buf += chunk
    return json.loads(buf.decode("utf-8").splitlines()[0])


@pytest.mark.skipif(not POLLEN_PROTO_RS.is_file(), reason="Pollen duck-ipc-proto Rust source not vendored")
def test_constants_sound_tags_and_cpp_servo_ids_match_pollen_rust() -> None:
    src = POLLEN_PROTO_RS.read_text(encoding="utf-8")

    m_ver = re.search(r"pub const API_VERSION:\s*u32\s*=\s*(\d+);", src)
    assert m_ver is not None
    assert POLLEN_IPC_API_VERSION == int(m_ver.group(1))

    m_tof = re.search(r'pub const TOF_STREAM:\s*&str\s*=\s*"([^"]+)";', src)
    assert m_tof is not None and m_tof.group(1) == "tof.stream"

    rust_sound_tags = _parse_rust_enum_snake_variants(src, "SoundTag")
    assert set(POLLEN_SOUND_TAGS) == rust_sound_tags

    m_ids = re.search(r"pub const JOINT_IDS:\s*\[u8;\s*15\]\s*=\s*\[([^\]]+)\];", src, re.S)
    assert m_ids is not None
    rust_ids = [int(x) for x in re.findall(r"\b\d+\b", re.sub(r"//.*", "", m_ids.group(1)))]
    assert len(rust_ids) == 15

    hpp = HW_TRANSPORT_HPP.read_text(encoding="utf-8")
    m_cpp = re.search(r"DEFAULT_SERVO_IDS\s*=\s*\{([^}]+)\};", hpp, re.S)
    assert m_cpp is not None
    cpp_ids = [int(x) for x in re.findall(r"\b\d+\b", re.sub(r"//.*", "", m_cpp.group(1)))]
    assert cpp_ids == rust_ids, f"C++ DEFAULT_SERVO_IDS {cpp_ids} != Pollen JOINT_IDS {rust_ids}"
    assert 1 not in cpp_ids and 200 not in cpp_ids


@pytest.mark.skipif(not POLLEN_PROTO_RS.is_file(), reason="Pollen duck-ipc-proto Rust source not vendored")
def test_emitted_jsonrpc_params_strictly_subset_of_pollen_rust_structs() -> None:
    src = POLLEN_PROTO_RS.read_text(encoding="utf-8")
    struct_map = {
        "hello": _parse_rust_struct_fields(src, "HelloParams"),
        "robot.sound": _parse_rust_struct_fields(src, "SoundParams"),
        "robot.look": _parse_rust_struct_fields(src, "LookParams"),
        "robot.move": _parse_rust_struct_fields(src, "MoveParams"),
        "robot.head": _parse_rust_struct_fields(src, "HeadParams"),
        "robot.pose": _parse_rust_struct_fields(src, "PoseParams"),
        "robot.mouth": _parse_rust_struct_fields(src, "MouthParams"),
        "robot.do": _parse_rust_struct_fields(src, "DoParams"),
        "robot.enable": _parse_rust_struct_fields(src, "EnableParams"),
        "robot.autonomous": _parse_rust_struct_fields(src, "AutonomyParams"),
        "robot.laserTrack": _parse_rust_struct_fields(src, "LaserTrackParams"),
        "robot.soccer": _parse_rust_struct_fields(src, "SoccerParams"),
        "robot.setMode": _parse_rust_struct_fields(src, "SetModeParams"),
        "robot.subscribe": _parse_rust_struct_fields(src, "SubscribeParams"),
    }

    sent_msgs: list[dict] = []
    client = PollenRobotdClient()
    mock_sock = MagicMock()

    def _capture(raw: bytes) -> None:
        sent_msgs.append(json.loads(raw.decode("utf-8")))

    mock_sock.sendall.side_effect = _capture
    mock_sock.recv.return_value = b'{"jsonrpc":"2.0","id":1,"result":{"accepted":true}}\n'
    client.sock = mock_sock

    client.hello("duckbrain")
    client.play_sound("quack")
    client.play_sound("wheee", hold=True)
    client.look(0.3, 0.1, 0.05, neck_pitch=0.2)
    client.move(0.1, 0.0, 0.2)
    client.head(0.1, 0.2, 0.3, 0.0, alpha=0.5)
    client.pose(0.0, 0.05, -0.05, active=True)
    client.mouth(0.4)
    client.do_skill("bow")
    client.enable(True)
    client.set_autonomous(True)
    client.laser_track(False)
    client.soccer(True, autonomous=True)
    client.set_mode("walk")
    client.subscribe_state(lambda _s: None, hz=50)

    assert len(sent_msgs) == 15
    for msg in sent_msgs:
        method = msg["method"]
        params = msg.get("params") or {}
        allowed = struct_map[method]
        assert set(params.keys()).issubset(allowed), f"{method} sent unknown fields {set(params) - allowed} (allowed={allowed})"

    assert normalize_pollen_sound_tag("quack") == "chirp"
    with pytest.raises(ValueError):
        normalize_pollen_sound_tag("nonexistent_duck_sound")

    # Verify PollenJsonRpcClient emits real SoundParams `{"tag": ...}`
    seen_rpc: list[dict] = []
    rpc = PollenJsonRpcClient("/run/robotd.sock", transport=lambda req: (seen_rpc.append(req), {"jsonrpc": "2.0", "id": req["id"], "result": {"accepted": True}})[1])
    rpc.play_sound("quack")
    assert seen_rpc[0]["params"] == {"tag": "chirp"}
    with pytest.raises(ValueError):
        rpc.do("bow", params={"bogus": 1})


def test_mock_pollen_server_rejects_legacy_wire_mismatches() -> None:
    srv = MockPollenHardwareServer(robotd_port=0, tofd_port=0)
    r_ep, t_ep = srv.start()
    try:
        # 1. hello missing api_version -> INVALID_PARAMS (-32602)
        r_hello_bad = _send_raw_rpc(r_ep, {"jsonrpc": "2.0", "id": 1, "method": "hello", "params": {"client": "duckbrain"}})
        assert r_hello_bad["error"]["code"] == -32602

        # 2. robot.sound with legacy {"sound": "quack"} -> INVALID_PARAMS (-32602)
        r_snd_bad = _send_raw_rpc(r_ep, {"jsonrpc": "2.0", "id": 2, "method": "robot.sound", "params": {"sound": "quack"}})
        assert r_snd_bad["error"]["code"] == -32602

        # 3. robot.look with legacy {"point": [...]} -> INVALID_PARAMS (-32602)
        r_look_bad = _send_raw_rpc(r_ep, {"jsonrpc": "2.0", "id": 3, "method": "robot.look", "params": {"point": [1.0, 0.0, 0.0]}})
        assert r_look_bad["error"]["code"] == -32602

        # 4. robot.do with unknown duckmotion:* skill -> accepted=False
        r_do_bad = _send_raw_rpc(r_ep, {"jsonrpc": "2.0", "id": 4, "method": "robot.do", "params": {"skill": "duckmotion:bogus"}})
        assert r_do_bad["result"]["accepted"] is False

        # 5. tofd legacy "tof.subscribe" -> METHOD_NOT_FOUND (-32601)
        r_tof_bad = _send_raw_rpc(t_ep, {"jsonrpc": "2.0", "id": 5, "method": "tof.subscribe"})
        assert r_tof_bad["error"]["code"] == -32601

        # 6. Real PollenTofClient uses "tof.stream" and receives frames + stream_meta
        tof_cli = PollenTofClient(t_ep)
        assert tof_cli.connect(timeout=2.0)
        try:
            import time
            deadline = time.monotonic() + 1.5
            while not tof_cli.last_tof_frame and time.monotonic() < deadline:
                time.sleep(0.02)
            assert tof_cli.stream_meta.get("accepted") is True
            assert tof_cli.last_tof_frame.get("rows") == 8
            assert "seq" in tof_cli.last_tof_frame and "t_ns" in tof_cli.last_tof_frame
        finally:
            tof_cli.close()
    finally:
        srv.stop()


def test_real_health_and_flat_array_robot_state_consumers() -> None:
    # Real Pollen HealthResult during initial boot: NO `safety`, optional `battery=None`
    boot_health = {"healthy": True, "degraded": False, "bus": {"consecutive_errors": 0, "startup_failures": 0}}
    ok_h, errs_h = PollenRobotdContract.validate_health_payload(boot_health, require_battery=False)
    assert ok_h, errs_h
    ok_h2, _ = PollenRobotdContract.validate_status_payload(boot_health)
    assert ok_h2

    full_health = {
        "healthy": True,
        "degraded": False,
        "battery": {"volts": 7.62, "percent": 63.8},
        "motors": {"hottest": "left_knee", "max_c": 41.5, "mean_c": 36.2},
        "bus": {"consecutive_errors": 0, "startup_failures": 0},
    }
    flat_joints = [0.05 * i for i in range(15)]
    flat_vels = [0.01 * i for i in range(15)]
    real_state = {
        "t": 12.34,
        "move": {"requested": [0.0, 0.0, 0.0], "applied": [0.0, 0.0, 0.0], "source": "duckbrain", "limited_by": []},
        "head": [0.0, 0.0, 0.0, 0.0],
        "policy": "walk",
        "safety": {"fallen": False, "limp": False, "gravity": [0.0, 0.0, -1.0], "picked_up": False},
        "loop": {"hz": 50.0, "missed": 0},
        "joints": flat_joints,
        "targets": flat_joints,
        "velocities": flat_vels,
        "currents_ma": [120.0] * 15,
        "imu": {"gyro": [0.01, -0.02, 0.0], "quat": [1.0, 0.0, 0.0, 0.0]},
    }
    ok_s, errs_s = PollenRobotdContract.validate_state_payload(real_state)
    assert ok_s, errs_s

    parsed = parse_pollen_robot_state(real_state, full_health)
    assert parsed["joint_positions"] == pytest.approx(flat_joints)
    assert parsed["joint_velocities"] == pytest.approx(flat_vels)
    assert parsed["battery_volts"] == pytest.approx(7.62)
    assert parsed["max_temp_c"] == pytest.approx(41.5)

    # day1_bringup_cli._parse_telemetry must NOT crash with AttributeError on flat list `joints`
    tel = _parse_telemetry(real_state, full_health)
    assert tel["battery_v"] == pytest.approx(7.62)
    assert tel["max_temp_c"] == pytest.approx(41.5)
    assert tel["fallen"] is False

    # day1_hardware_sysid._extract_state_fields handles flat list `joints` + split health
    grav, gyro, qpos, volts, curr = _extract_state_fields(real_state, full_health)
    assert qpos == pytest.approx(flat_joints)
    assert volts == pytest.approx(7.62)
    assert curr == pytest.approx(1.8)
    assert grav == pytest.approx([0.0, 0.0, -1.0])
    assert gyro == pytest.approx([0.01, -0.02, 0.0])

    # WorldState ingests split health + flat-array RobotState cleanly
    ws = WorldState()
    ws.update_from_health(full_health)
    ws.update_from_robot_state(real_state)
    assert ws.battery_volts == pytest.approx(7.62)
    assert ws.servo_max_temp_c == pytest.approx(41.5)
    assert ws.is_fallen is False

    # AutonomousMicroduckRuntime.run_physical_loop preserves flat-array joints cleanly
    from microduck_brain.autonomous_runtime import AutonomousMicroduckRuntime, RobotObservation
    import microduck_brain.pollen_bridge as pb

    seen_qpos: list[np.ndarray] = []

    class _FlatMockRobotd:
        def __init__(self, endpoint: str) -> None:
            self.last_state = real_state

        def connect(self, timeout: float = 2.0) -> bool:
            return True

        def hello(self, client_name: str = "duckbrain"):
            return {"result": {"api_version": POLLEN_IPC_API_VERSION}}

        def get_health(self):
            return {"result": full_health}

        def subscribe_state(self, cb, hz=None) -> bool:
            cb(real_state)
            return True

        def is_pad_driving(self) -> bool:
            return False

        def move(self, vx, vy, vyaw) -> bool:
            return True

        def head(self, *args, **kwargs) -> bool:
            return True

        def mouth(self, *args, **kwargs) -> bool:
            return True

        def stop(self):
            return {"result": {"accepted": True}}

        def close(self) -> None:
            pass

    class _NoopTof:
        last_tof_frame: dict = {}

        def __init__(self, endpoint: str) -> None:
            pass

        def connect(self, timeout: float = 2.0) -> bool:
            return True

        def close(self) -> None:
            pass

    rt = AutonomousMicroduckRuntime(enable_duckmotion=False, think_every_ticks=1)
    orig_step = rt.step_tick

    def _spy_step(obs: RobotObservation):
        seen_qpos.append(obs.qpos_15.copy())
        return orig_step(obs)

    rt.step_tick = _spy_step  # type: ignore[method-assign]
    rt.run_physical_loop(
        enable_mic=False,
        max_duration_s=0.06,
        robotd_client=_FlatMockRobotd("mock"),
        tofd_client=_NoopTof("mock"),
    )
    assert len(seen_qpos) >= 1
    np.testing.assert_allclose(seen_qpos[0], np.asarray(flat_joints), atol=1e-6)


def test_bringup_stages_3_and_4_abort_when_require_onboard_v7_or_skill_rejected() -> None:
    srv = MockPollenHardwareServer(robotd_port=0, tofd_port=0)
    r_ep, t_ep = srv.start()
    try:
        runner = StagedBringupRunner(r_ep, t_ep)
        assert runner.connect(timeout_s=2.0)
        try:
            # Strict mode MUST abort loudly because factory Pollen robotd lacks duckmotion:* skills
            s3 = runner.run_stage3_v7_expressive(duration_s=0.3, require_onboard_v7=True)
            assert s3.passed is False
            assert "does not advertise" in s3.aborted_reason

            s4 = runner.run_stage4_tethered_v7_walk(
                confirm_tether_and_mat=True,
                duration_s=0.3,
                require_onboard_v7=True,
            )
            assert s4.passed is False
            assert "does not advertise" in s4.aborted_reason

            # Default Path A mode runs real closed-loop v7 dry-run + records onboard_v7_supported=False
            s3_ok = runner.run_stage3_v7_expressive(duration_s=0.3, require_onboard_v7=False)
            assert s3_ok.passed is True
            assert s3_ok.metrics["onboard_v7_supported"] is False
            assert s3_ok.metrics["onnx_verification"]["closed_loop_ticks"] >= 10
        finally:
            runner.close()
    finally:
        srv.stop()
