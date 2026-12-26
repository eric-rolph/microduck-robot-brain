"""
Pollen Robotics robotd and tofd JSON-RPC socket client bridge.
Connects DuckBrain (Tier 1-3) directly to Pollen's /run/robotd.sock and /run/tofd/tof.sock,
or across network TCP endpoints for remote workstation control.
"""

from __future__ import annotations
import json
import math
import socket
import threading
import time
from typing import Any, Callable, Optional, Tuple

POLLEN_IPC_API_VERSION: int = 73
POLLEN_SOUND_TAGS: tuple[str, ...] = (
    "alarm",
    "greet",
    "inquire",
    "peck",
    "chirp",
    "coo",
    "wheee",
    "bwep",
)
POLLEN_SOUND_ALIASES: dict[str, str] = {
    "quack": "chirp",
    "honk": "alarm",
    "hello": "greet",
    "happy": "chirp",
    "curious": "inquire",
}


def normalize_pollen_sound_tag(tag: str) -> str:
    """Normalize friendly sound names onto official Pollen `SoundTag` enum variants."""
    cleaned = str(tag).strip().lower()
    mapped = POLLEN_SOUND_ALIASES.get(cleaned, cleaned)
    if mapped not in POLLEN_SOUND_TAGS:
        raise ValueError(
            f"Unsupported Pollen SoundTag {tag!r}; expected one of {POLLEN_SOUND_TAGS} "
            f"(aliases: {tuple(sorted(POLLEN_SOUND_ALIASES))})"
        )
    return mapped


def _is_finite_number(val: Any) -> bool:
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


def parse_pollen_health(health: dict[str, Any] | None) -> dict[str, Any]:
    """Parse real Pollen `HealthResult` (or legacy health dict) into normalized fields."""
    h = health if isinstance(health, dict) else {}
    healthy = h.get("healthy") if isinstance(h.get("healthy"), bool) else None
    degraded = bool(h.get("degraded", False)) if isinstance(h.get("degraded"), bool) else False
    reason = str(h["reason"]) if isinstance(h.get("reason"), str) else None

    bat = h.get("battery")
    battery_volts: Optional[float] = None
    battery_percent: Optional[float] = None
    battery_current_a: Optional[float] = None
    if isinstance(bat, dict):
        raw_v = bat.get("volts", bat.get("voltage"))
        if _is_finite_number(raw_v):
            battery_volts = float(raw_v)
        if _is_finite_number(bat.get("percent")):
            battery_percent = float(bat["percent"])
        if _is_finite_number(bat.get("current")):
            battery_current_a = float(bat["current"])
    elif _is_finite_number(h.get("battery_volts")):
        battery_volts = float(h["battery_volts"])

    motors = h.get("motors")
    motor_max_temp_c: Optional[float] = None
    hottest_motor: Optional[str] = None
    if isinstance(motors, dict):
        if _is_finite_number(motors.get("max_c")):
            motor_max_temp_c = float(motors["max_c"])
        if isinstance(motors.get("hottest"), str):
            hottest_motor = motors["hottest"]
    else:
        temps = h.get("servo_temps_c")
        if isinstance(temps, (list, tuple)) and temps:
            vals = [float(t) for t in temps if _is_finite_number(t)]
            if vals:
                motor_max_temp_c = max(vals)
        elif _is_finite_number(h.get("servo_max_temp_c")):
            motor_max_temp_c = float(h["servo_max_temp_c"])

    bus = h.get("bus") if isinstance(h.get("bus"), dict) else {}
    raw_ce = bus.get("consecutive_errors", 0)
    bus_consecutive_errors = int(raw_ce) if isinstance(raw_ce, int) and not isinstance(raw_ce, bool) else 0
    raw_missing = bus.get("missing")
    bus_missing = (
        [int(x) for x in raw_missing if isinstance(x, int) and not isinstance(x, bool)]
        if isinstance(raw_missing, (list, tuple))
        else []
    )
    return {
        "healthy": healthy,
        "degraded": degraded,
        "reason": reason,
        "battery_volts": battery_volts,
        "battery_percent": battery_percent,
        "battery_current_a": battery_current_a,
        "motor_max_temp_c": motor_max_temp_c,
        "hottest_motor": hottest_motor,
        "bus_consecutive_errors": bus_consecutive_errors,
        "bus_missing": bus_missing,
    }


def parse_pollen_robot_state(
    state: dict[str, Any] | None,
    health: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Parse real Pollen flat-array `RobotState` (with optional split `HealthResult`) & legacy dicts."""
    st = state if isinstance(state, dict) else {}
    h = parse_pollen_health(health)

    # 1. Joint positions (real Pollen: flat list `joints`; legacy: dict `joints.position` / `joint_positions`)
    raw_joints = st.get("joints")
    joint_positions: Optional[list[float]] = None
    joint_velocities: Optional[list[float]] = None
    legacy_temps: list[float] = []
    legacy_hw_errs: list[int] = []
    if isinstance(raw_joints, list):
        if all(_is_finite_number(v) for v in raw_joints):
            joint_positions = [float(v) for v in raw_joints]
    elif isinstance(raw_joints, dict):
        pos_cand = raw_joints.get("absolute_position")
        if pos_cand is None:
            pos_cand = raw_joints.get("position")
        if isinstance(pos_cand, list) and all(_is_finite_number(v) for v in pos_cand):
            joint_positions = [float(v) for v in pos_cand]
        vel_cand = raw_joints.get("velocity")
        if isinstance(vel_cand, list) and all(_is_finite_number(v) for v in vel_cand):
            joint_velocities = [float(v) for v in vel_cand]
        t_cand = raw_joints.get("temperature_c")
        if isinstance(t_cand, list):
            legacy_temps = [float(v) for v in t_cand if _is_finite_number(v)]
        e_cand = raw_joints.get("hardware_error")
        if isinstance(e_cand, list):
            legacy_hw_errs = [int(v) for v in e_cand if isinstance(v, (int, float)) and not isinstance(v, bool)]

    if joint_positions is None:
        for alt_key in ("joint_positions", "joint_pos"):
            cand = st.get(alt_key)
            if isinstance(cand, list) and all(_is_finite_number(v) for v in cand):
                joint_positions = [float(v) for v in cand]
                break

    # 2. Joint velocities (real Pollen: flat list `velocities`; legacy: `joint_velocities` / `joint_vel`)
    if joint_velocities is None:
        for vkey in ("velocities", "joint_velocities", "joint_vel"):
            cand = st.get(vkey)
            if isinstance(cand, list) and cand and all(_is_finite_number(v) for v in cand):
                joint_velocities = [float(v) for v in cand]
                break

    # 3. Currents (real Pollen: flat list `currents_ma`)
    raw_cur = st.get("currents_ma")
    currents_ma: Optional[list[float]] = None
    if isinstance(raw_cur, list) and raw_cur and all(_is_finite_number(v) for v in raw_cur):
        currents_ma = [float(v) for v in raw_cur]

    # 4. Safety & IMU
    safety = st.get("safety") if isinstance(st.get("safety"), dict) else {}
    imu = st.get("imu") if isinstance(st.get("imu"), dict) else {}
    fallen = bool(safety.get("fallen", False))
    limp = bool(safety.get("limp", False))
    picked_up = bool(safety.get("picked_up", False))

    grav_raw = safety.get("gravity")
    if grav_raw is None:
        grav_raw = imu.get("gravity")
    if grav_raw is None:
        grav_raw = st.get("projected_gravity")
    if isinstance(grav_raw, (list, tuple)) and len(grav_raw) >= 3 and all(_is_finite_number(x) for x in grav_raw[:3]):
        gravity = [float(grav_raw[0]), float(grav_raw[1]), float(grav_raw[2])]
        imu_valid = True
    else:
        gravity = [0.0, 0.0, -1.0]
        imu_valid = False

    gn = math.sqrt(gravity[0] ** 2 + gravity[1] ** 2 + gravity[2] ** 2)
    if gn > 1e-6:
        cos_t = max(-1.0, min(1.0, -gravity[2] / gn))
        tilt_deg = math.degrees(math.acos(cos_t))
    else:
        tilt_deg = 90.0

    gyro_raw = imu.get("gyro") if imu.get("gyro") is not None else safety.get("gyro")
    if isinstance(gyro_raw, (list, tuple)) and len(gyro_raw) >= 3 and all(_is_finite_number(x) for x in gyro_raw[:3]):
        gyro = [float(gyro_raw[0]), float(gyro_raw[1]), float(gyro_raw[2])]
    else:
        gyro = [0.0, 0.0, 0.0]

    quat_raw = imu.get("quat")
    quat: Optional[list[float]] = None
    if isinstance(quat_raw, (list, tuple)) and len(quat_raw) >= 4 and all(_is_finite_number(x) for x in quat_raw[:4]):
        quat = [float(x) for x in quat_raw[:4]]

    # 5. Battery & thermal (prefer split HealthResult, fall back to legacy RobotState fields)
    battery_volts = h["battery_volts"]
    battery_percent = h["battery_percent"]
    battery_current_a = h["battery_current_a"]
    if battery_volts is None:
        bat = st.get("battery")
        if isinstance(bat, dict):
            raw_v = bat.get("volts", bat.get("voltage"))
            if _is_finite_number(raw_v):
                battery_volts = float(raw_v)
            if battery_percent is None and _is_finite_number(bat.get("percent")):
                battery_percent = float(bat["percent"])
            if battery_current_a is None and _is_finite_number(bat.get("current")):
                battery_current_a = float(bat["current"])
        elif _is_finite_number(st.get("battery_volts")):
            battery_volts = float(st["battery_volts"])
    if battery_current_a is None:
        bat = st.get("battery")
        if isinstance(bat, dict) and _is_finite_number(bat.get("current")):
            battery_current_a = float(bat["current"])
        elif _is_finite_number(st.get("battery_current_a")):
            battery_current_a = float(st["battery_current_a"])
        elif currents_ma:
            battery_current_a = sum(abs(c) for c in currents_ma) / 1000.0

    motor_max_temp_c = h["motor_max_temp_c"]
    if motor_max_temp_c is None:
        if legacy_temps:
            motor_max_temp_c = max(legacy_temps)
        else:
            st_temps = st.get("servo_temps_c")
            if isinstance(st_temps, (list, tuple)) and st_temps:
                vals = [float(t) for t in st_temps if _is_finite_number(t)]
                if vals:
                    motor_max_temp_c = max(vals)
            elif _is_finite_number(st.get("servo_max_temp_c")):
                motor_max_temp_c = float(st["servo_max_temp_c"])

    hw_errs = legacy_hw_errs
    if not hw_errs:
        st_errs = st.get("hardware_errors")
        if isinstance(st_errs, list):
            hw_errs = [int(e) for e in st_errs if isinstance(e, (int, float)) and not isinstance(e, bool)]
    hw_error_count = sum(1 for e in hw_errs if int(e) != 0)

    return {
        "joint_positions": joint_positions,
        "joint_velocities": joint_velocities,
        "currents_ma": currents_ma,
        "gravity": gravity,
        "imu_valid": imu_valid,
        "gyro": gyro,
        "quat": quat,
        "tilt_deg": float(tilt_deg),
        "fallen": fallen,
        "limp": limp,
        "picked_up": picked_up,
        "battery_volts": battery_volts,
        "battery_percent": battery_percent,
        "battery_current_a": battery_current_a,
        "motor_max_temp_c": motor_max_temp_c,
        "max_temp_c": float(motor_max_temp_c) if motor_max_temp_c is not None else 0.0,
        "hw_error_count": int(hw_error_count),
    }


def parse_endpoint(endpoint: str) -> Tuple[str, Optional[Tuple[str, int]]]:
    """
    Parses an endpoint into socket family and address tuple.
    Supports:
      - Unix socket path: "/run/robotd.sock"
      - TCP address: "192.168.1.50:8088", "localhost:8088", "tcp://microduck.local:8088"
    """
    cleaned = endpoint.strip()
    if cleaned.startswith("tcp://"):
        cleaned = cleaned[6:]

    # Check for host:port (ensuring not a Windows drive letter like C:\...)
    if ":" in cleaned and not (len(cleaned) >= 2 and cleaned[1] == ":" and cleaned[2] in ("\\", "/")):
        host, port_str = cleaned.rsplit(":", 1)
        return "tcp", (host, int(port_str))

    return "unix", None


class PollenRobotdClient:
    """
    JSON-RPC 2.0 client for Pollen Robotics robotd daemon.
    Supports Unix domain sockets, TCP network sockets, demultiplexed request-reply,
    and continuous telemetry subscription streams.
    """

    def __init__(self, endpoint: str = "/run/robotd.sock") -> None:
        self.endpoint = endpoint
        self.sock: Optional[socket.socket] = None
        self.msg_id = 0
        self.send_lock = threading.Lock()
        self.pending_responses: dict[int, dict[str, Any]] = {}
        self.response_events: dict[int, threading.Event] = {}
        self.pending_lock = threading.Lock()

        self.last_state: dict[str, Any] = {}
        self.state_callback: Optional[Callable[[dict[str, Any]], None]] = None

        self._running = False
        self._reader_thread: Optional[threading.Thread] = None

    @property
    def is_connected(self) -> bool:
        return self.sock is not None and self._running

    def connect(self, timeout: float = 2.0) -> bool:
        """Connect to robotd over Unix socket or TCP."""
        self.close()
        family, tcp_addr = parse_endpoint(self.endpoint)

        try:
            if family == "tcp" and tcp_addr is not None:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(timeout)
                s.connect(tcp_addr)
                s.settimeout(None)
                self.sock = s
            else:
                if not hasattr(socket, "AF_UNIX"):
                    return False
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.settimeout(timeout)
                s.connect(self.endpoint)
                s.settimeout(None)
                self.sock = s

            self._running = True
            self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
            self._reader_thread.start()
            return True
        except (OSError, ValueError):
            self.sock = None
            self._running = False
            return False

    def close(self) -> None:
        """Closes socket connection and stops receiver thread."""
        self._running = False
        if self.sock is not None:
            try:
                self.sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None

        if self._reader_thread is not None and self._reader_thread.is_alive():
            if threading.current_thread() != self._reader_thread:
                self._reader_thread.join(timeout=0.5)
            self._reader_thread = None

        with self.pending_lock:
            for event in self.response_events.values():
                event.set()
            self.response_events.clear()
            self.pending_responses.clear()

    MAX_BUFFER_BYTES = 1_048_576

    def _reader_loop(self) -> None:
        """Background thread reading newline-delimited JSON-RPC messages."""
        buffer = b""
        while self._running:
            sock = self.sock
            if sock is None:
                break
            try:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                buffer += chunk
                if len(buffer) > self.MAX_BUFFER_BYTES:
                    # Drop oversized malformed stream without newline to prevent OOM
                    buffer = b""
                    continue

                while b"\n" in buffer:
                    line, buffer = buffer.split(b"\n", 1)
                    line_str = line.decode("utf-8", errors="replace").strip()
                    if not line_str:
                        continue
                    self._handle_incoming_message(line_str)
            except (OSError, ValueError):
                break

        self._running = False

    def _handle_incoming_message(self, line: str) -> None:
        """Routes responses by id and server notifications by method."""
        try:
            msg = json.loads(line)
        except json.JSONDecodeError:
            return

        if not isinstance(msg, dict):
            return

        # Handle request-response (ignore late replies for already timed-out requests)
        if "id" in msg and msg["id"] is not None:
            req_id = msg["id"]
            with self.pending_lock:
                event = self.response_events.get(req_id)
                if event is not None:
                    self.pending_responses[req_id] = msg
                    event.set()
            return

        # Handle server notifications (e.g. robot.state)
        method = msg.get("method")
        params = msg.get("params", {})
        if method == "robot.state":
            self.last_state = params
            if self.state_callback is not None:
                try:
                    self.state_callback(params)
                except Exception:
                    pass

    def send_notification(self, method: str, params: dict[str, Any]) -> bool:
        """Sends continuous intent as JSON-RPC notification (no id, no reply expected)."""
        payload = {
            "jsonrpc": "2.0",
            "method": method,
            "params": params,
        }
        return self._send_raw(payload)

    def send_request(
        self,
        method: str,
        params: Optional[dict[str, Any]] = None,
        timeout: float = 2.0,
    ) -> Optional[dict[str, Any]]:
        """Sends discrete call and waits for answer matching request id."""
        with self.send_lock:
            self.msg_id += 1
            call_id = self.msg_id

        event = threading.Event()
        with self.pending_lock:
            self.response_events[call_id] = event

        payload: dict[str, Any] = {
            "jsonrpc": "2.0",
            "id": call_id,
            "method": method,
        }
        if params is not None:
            payload["params"] = params

        if not self._send_raw(payload):
            with self.pending_lock:
                self.response_events.pop(call_id, None)
            return None

        # If reader loop is not running, fallback to synchronous receive
        if not self._running or self._reader_thread is None:
            return self._sync_recv(call_id, timeout)

        # Wait for reader thread to notify
        got_reply = event.wait(timeout=timeout)
        with self.pending_lock:
            self.response_events.pop(call_id, None)
            return self.pending_responses.pop(call_id, None) if got_reply else None

    def _sync_recv(self, call_id: int, timeout: float) -> Optional[dict[str, Any]]:
        """Fallback synchronous reader when reader loop is inactive."""
        if self.sock is None:
            return None
        self.sock.settimeout(timeout)
        try:
            buf = b""
            while not buf.endswith(b"\n"):
                chunk = self.sock.recv(4096)
                if not chunk:
                    break
                buf += chunk
            if buf:
                msg = json.loads(buf.decode("utf-8"))
                if msg.get("id") == call_id:
                    return msg
        except (OSError, json.JSONDecodeError):
            return None
        finally:
            if self.sock is not None:
                self.sock.settimeout(None)
        return None

    def subscribe_state(
        self,
        callback: Callable[[dict[str, Any]], None],
        hz: Optional[int] = None,
    ) -> bool:
        """Subscribes to robot.state telemetry stream (default 50 Hz; daemon-v0.24+ accepts optional hz)."""
        self.state_callback = callback
        params = {"hz": int(hz)} if hz is not None else None
        resp = self.send_request("robot.subscribe", params)
        if resp is None or resp.get("error") is not None:
            return False
        result = resp.get("result")
        if isinstance(result, dict):
            if "accepted" in result:
                return bool(result["accepted"])
            return bool(result.get("subscribed", True))
        return bool(result) if result is not None else True

    def hello(
        self,
        client_name: Optional[str] = "duckbrain",
        *,
        api_version: int = POLLEN_IPC_API_VERSION,
    ) -> Optional[dict[str, Any]]:
        """Identifies this client to robotd (HelloParams: api_version + optional client)."""
        params: dict[str, Any] = {"api_version": int(api_version)}
        if client_name is not None:
            params["client"] = str(client_name)
        return self.send_request("hello", params)

    def enable(self, on: bool = True) -> Optional[dict[str, Any]]:
        """Enables or disables motor policy execution (robot.enable)."""
        return self.send_request("robot.enable", {"on": bool(on)})

    def set_autonomous(self, active: bool) -> Optional[dict[str, Any]]:
        """Toggles robotd autonomous switch (robot.autonomous)."""
        return self.send_request("robot.autonomous", {"active": bool(active)})

    def laser_track(self, active: bool) -> Optional[dict[str, Any]]:
        """Toggles onboard laser-dot chasing mode (robot.laserTrack)."""
        return self.send_request("robot.laserTrack", {"active": bool(active)})

    def soccer(self, active: bool, *, autonomous: bool = False) -> Optional[dict[str, Any]]:
        """Toggles autonomous ball-play/soccer mode (robot.soccer)."""
        return self.send_request("robot.soccer", {"active": bool(active), "autonomous": bool(autonomous)})

    def get_health(self) -> Optional[dict[str, Any]]:
        """Queries robotd health diagnostics (robot.health)."""
        return self.send_request("robot.health")

    def get_model_api(self) -> Optional[int]:
        """Queries the daemon's supported policy model_api version (1=61/14, 2=LSTM, 3=mouth-v1 65/15)."""
        resp = self.send_request("robot.modelApi")
        if resp and "result" in resp:
            res = resp["result"]
            if isinstance(res, dict) and "model_api" in res:
                return int(res["model_api"])
            if isinstance(res, int):
                return res
        return None

    def is_pad_driving(self) -> bool:
        """Returns True if a human gamepad (padd) currently owns robot.move (v0.24 autod yield rule)."""
        move = self.last_state.get("move")
        if not isinstance(move, dict):
            return False
        if move.get("source") != "padd":
            return False
        limited_by = move.get("limited_by") or []
        return "deadman" not in limited_by

    def move(self, vx: float, vy: float, vyaw: float) -> bool:
        """Continuous body velocity twist in m/s and rad/s."""
        return self.send_notification("robot.move", {"vx": vx, "vy": vy, "vyaw": vyaw})

    def head(
        self,
        neck_pitch: float,
        head_pitch: float,
        head_yaw: float,
        head_roll: float,
        *,
        alpha: Optional[float] = None,
    ) -> bool:
        """Continuous head and neck angles in radians (optional v60 per-intent alpha)."""
        params: dict[str, Any] = {
            "neck_pitch": neck_pitch,
            "head_pitch": head_pitch,
            "head_yaw": head_yaw,
            "head_roll": head_roll,
        }
        if alpha is not None:
            params["alpha"] = float(alpha)
        return self.send_notification("robot.head", params)

    def pose(self, z: float, roll: float, pitch: float, active: bool = True) -> bool:
        """Continuous standing posture trims (z in m, roll/pitch in radians)."""
        return self.send_notification("robot.pose", {
            "z": z,
            "roll": roll,
            "pitch": pitch,
            "active": active,
        })

    def look(self, x: float, y: float, z: float, *, neck_pitch: float = 0.0) -> Optional[dict[str, Any]]:
        """Discrete gaze point in trunk frame meters (LookParams: x, y, z, neck_pitch)."""
        return self.send_request(
            "robot.look",
            {"x": float(x), "y": float(y), "z": float(z), "neck_pitch": float(neck_pitch)},
        )

    def do_skill(self, skill_name: str) -> Optional[dict[str, Any]]:
        """Triggers episodic skill (e.g. ground_pick, sit_toggle, kick_left)."""
        return self.send_request("robot.do", {"skill": skill_name})

    def stop(self) -> Optional[dict[str, Any]]:
        """Zeros velocities immediately."""
        return self.send_request("robot.stop")

    def play_sound(self, sound_tag: str, *, hold: Optional[bool] = None) -> Optional[dict[str, Any]]:
        """Plays SoundTag from official Pollen soundbank (maps 'quack' -> 'chirp')."""
        tag = normalize_pollen_sound_tag(sound_tag)
        params: dict[str, Any] = {"tag": tag}
        if hold is not None:
            params["hold"] = bool(hold)
        return self.send_request("robot.sound", params)

    def mouth(self, open_ratio: float) -> bool:
        """Commands beak opening (0.0 closed to 1.0 open)."""
        return self.send_notification("robot.mouth", {"open": open_ratio})

    def get_mode(self) -> Optional[str]:
        """Queries current locomotion mode ('walk' or 'roller')."""
        resp = self.send_request("robot.mode")
        if resp and "result" in resp:
            return resp["result"].get("mode")
        return None

    def set_mode(self, mode: str) -> Optional[dict[str, Any]]:
        """Switches drive mode ('walk' or 'roller')."""
        return self.send_request("robot.setMode", {"mode": mode})

    def get_skills(self) -> Optional[dict[str, Any]]:
        """Queries list of registered skills."""
        return self.send_request("robot.skills")

    def get_model(self) -> Optional[dict[str, Any]]:
        """Queries robot kinematic model and joint structure."""
        return self.send_request("robot.model")

    def shutdown(self) -> Optional[dict[str, Any]]:
        """Commands robot to sit and safely power down."""
        return self.send_request("robot.shutdown")

    def _send_raw(self, payload: dict[str, Any]) -> bool:
        try:
            data = (json.dumps(payload) + "\n").encode("utf-8")
            with self.send_lock:
                sock = self.sock
                if sock is None:
                    return False
                sock.sendall(data)
            return True
        except OSError:
            self.close()
            return False


class PollenTofClient:
    """
    JSON-RPC client for Pollen Robotics tofd daemon.
    Streams 8x8 matrix distance frames and head IMU samples.
    """

    def __init__(self, endpoint: str = "/run/tofd/tof.sock") -> None:
        self.endpoint = endpoint
        self.sock: Optional[socket.socket] = None
        self._running = False
        self._reader_thread: Optional[threading.Thread] = None

        self.last_tof_frame: dict[str, Any] = {}
        self.last_imu_frame: dict[str, Any] = {}
        self.stream_meta: dict[str, Any] = {}
        self.tof_callback: Optional[Callable[[dict[str, Any]], None]] = None
        self.imu_callback: Optional[Callable[[dict[str, Any]], None]] = None

    def connect(self, timeout: float = 2.0) -> bool:
        self.close()
        family, tcp_addr = parse_endpoint(self.endpoint)

        try:
            if family == "tcp" and tcp_addr is not None:
                s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
                s.settimeout(timeout)
                s.connect(tcp_addr)
                s.settimeout(None)
                self.sock = s
            else:
                if not hasattr(socket, "AF_UNIX"):
                    return False
                s = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                s.settimeout(timeout)
                s.connect(self.endpoint)
                s.settimeout(None)
                self.sock = s

            self._running = True
            self._reader_thread = threading.Thread(target=self._reader_loop, daemon=True)
            self._reader_thread.start()

            # Subscribe to official Pollen `tof.stream` (method::TOF_STREAM)
            sub_payload = json.dumps({"jsonrpc": "2.0", "id": 1, "method": "tof.stream", "params": {}}) + "\n"
            self.sock.sendall(sub_payload.encode("utf-8"))
            return True
        except (OSError, ValueError):
            self.sock = None
            self._running = False
            return False

    def close(self) -> None:
        self._running = False
        if self.sock is not None:
            try:
                self.sock.close()
            except OSError:
                pass
            self.sock = None
        if self._reader_thread is not None and self._reader_thread.is_alive():
            if threading.current_thread() != self._reader_thread:
                self._reader_thread.join(timeout=0.5)
            self._reader_thread = None

    MAX_BUFFER_BYTES = 1_048_576

    def _reader_loop(self) -> None:
        buffer = b""
        while self._running:
            sock = self.sock
            if sock is None:
                break
            try:
                chunk = sock.recv(4096)
                if not chunk:
                    break
                buffer += chunk
                if len(buffer) > self.MAX_BUFFER_BYTES:
                    buffer = b""
                    continue

                while b"\n" in buffer:
                    line, buffer = buffer.split(b"\n", 1)
                    line_str = line.decode("utf-8", errors="replace").strip()
                    if not line_str:
                        continue
                    try:
                        msg = json.loads(line_str)
                    except json.JSONDecodeError:
                        continue

                    if msg.get("id") == 1 and isinstance(msg.get("result"), dict):
                        self.stream_meta = dict(msg["result"])
                        continue

                    method = msg.get("method")
                    params = msg.get("params", {})
                    if method == "tof.frame":
                        self.last_tof_frame = params
                        if self.tof_callback is not None:
                            try:
                                self.tof_callback(params)
                            except Exception:
                                pass
                    elif method == "head_imu.frame":
                        self.last_imu_frame = params
                        if self.imu_callback is not None:
                            try:
                                self.imu_callback(params)
                            except Exception:
                                pass
            except (OSError, ValueError):
                break
        self._running = False
