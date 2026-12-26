#!/usr/bin/env python3
"""Pre-Arrival Hardware-in-the-Loop (HIL) Mock Pollen `robotd` & `tofd` JSON-RPC Server.

Backed by the canonical 50 Hz MuJoCo BAM M6 `MicroduckPlant` + `velocity_mouth_v1.onnx`, this
server exposes the exact Pollen Robotics JSON-RPC 2.0 wire protocol over TCP so you can rehearse
the entire Day-1 physical Microduck bring-up workflow on Windows/Linux/macOS BEFORE hardware arrives:

    # Terminal 1: Start MuJoCo-backed mock Pollen RK3566 daemons (with realistic IMU bias & backlash)
    python scripts/mock_pollen_robotd.py --imu-roll-bias-deg 2.2 --imu-pitch-bias-deg -1.5 --backlash-deg 1.0

    # Terminal 2: Run the REAL hardware pre-flight check, live calibration, and interactive brain!
    python scripts/check_physical_duck.py --target rk3566 --endpoint 127.0.0.1:8088 --tof-endpoint 127.0.0.1:8089
    microduck-calibrate --live --endpoint 127.0.0.1:8088 --output output/day1_rehearsal_calib.json
    microduck-calibrate --verify output/day1_rehearsal_calib.json
    python scripts/run_physical_microduck.py --target rk3566 --endpoint 127.0.0.1:8088 --tof-endpoint 127.0.0.1:8089 --interactive
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import socket
import sys
import threading
import time
from typing import Any, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from microduck_brain.controllers.baselines import OnnxPolicyController
from microduck_brain.pollen_bridge import POLLEN_IPC_API_VERSION, POLLEN_SOUND_TAGS
from microduck_brain.production_suite import MOUTH_V1_SUITE_PATHS
from microduck_brain.sim.plant import (
    DEFAULT_Q_MOUTH_V1,
    MOUTH_V1_JOINT_NAMES,
    DomainRandomizationConfig,
    MicroduckPlant,
)

_BUILTIN_SKILLS: tuple[str, ...] = ("sit_toggle", "ground_pick")
_CONFIGURED_SKILLS: tuple[str, ...] = ("bow", "somersault", "roulade", "ball_kick_left", "kick_left", "spin")


def _validate_params(
    params: Any,
    *,
    required: tuple[str, ...] = (),
    optional: tuple[str, ...] = (),
) -> Optional[str]:
    """Mirror Rust `#[serde(deny_unknown_fields)]` strictness for Pollen JSON-RPC params."""
    if not isinstance(params, dict):
        return f"params must be a JSON object, got {type(params).__name__}"
    allowed = set(required) | set(optional)
    unknown = sorted(set(params.keys()) - allowed)
    if unknown:
        return f"unknown field(s): {unknown}"
    missing = [k for k in required if k not in params]
    if missing:
        return f"missing required field(s): {missing}"
    return None


class MockPollenHardwareServer:
    """Live 50 Hz MuJoCo-backed Pollen `robotd` + `tofd` JSON-RPC 2.0 TCP emulator."""

    def __init__(
        self,
        *,
        host: str = "127.0.0.1",
        robotd_port: int = 8088,
        tofd_port: int = 8089,
        imu_roll_bias_deg: float = 0.0,
        imu_pitch_bias_deg: float = 0.0,
        backlash_deg: float = 0.0,
        battery_v_override: Optional[float] = None,
        force_fallen: bool = False,
        min_tof_mm: int = 1250,
        seed: int = 42,
    ) -> None:
        self.host = host
        self._req_robotd_port = int(robotd_port)
        self._req_tofd_port = int(tofd_port)
        self.robotd_port: int = 0
        self.tofd_port: int = 0

        self.battery_v_override = battery_v_override
        self.force_fallen = bool(force_fallen)
        self.min_tof_mm = int(min_tof_mm)

        dr = DomainRandomizationConfig(
            backlash_deg=float(backlash_deg),
            imu_roll_bias_rad=math.radians(float(imu_roll_bias_deg)),
            imu_pitch_bias_rad=math.radians(float(imu_pitch_bias_deg)),
            sensor_noise_scale=0.15,
        )
        self.plant = MicroduckPlant(robot_variant="mouth_v1", dr_config=dr, seed=seed)
        self.sensor = self.plant.reset(seed=seed, dr_config=dr)
        self.ctrl = OnnxPolicyController(MOUTH_V1_SUITE_PATHS["velocity"])
        self.ctrl.reset(self.plant.default_qpos)

        self._lock = threading.RLock()
        self._running = False
        self._mode = "walk"
        self._enabled = True
        self._cmd_vel = np.zeros(3, dtype=np.float64)
        self._head_offsets = np.zeros(4, dtype=np.float64)
        self._mouth_open = 0.0
        self._client_name = "unknown"
        self._start_mono = time.monotonic()
        self._last_target_q = DEFAULT_Q_MOUTH_V1.copy()
        self._tof_seq = 0
        self._configured_skills = set(_CONFIGURED_SKILLS)
        self._builtin_skills = set(_BUILTIN_SKILLS)
        self._known_skills = self._configured_skills | self._builtin_skills
        self.received_methods: list[str] = []
        self.played_sounds: list[str] = []
        self.triggered_skills: list[str] = []

        self._robotd_sock: Optional[socket.socket] = None
        self._tofd_sock: Optional[socket.socket] = None
        self._robotd_subs: list[socket.socket] = []
        self._tofd_subs: list[socket.socket] = []
        self._threads: list[threading.Thread] = []

    @property
    def robotd_endpoint(self) -> str:
        return f"{self.host}:{self.robotd_port}"

    @property
    def tofd_endpoint(self) -> str:
        return f"{self.host}:{self.tofd_port}"

    def _build_health_payload(self) -> dict[str, Any]:
        """Return real Pollen `HealthResult` (NO `safety` field; battery + motor thermal live here)."""
        with self._lock:
            gt = self.plant.get_ground_truth_base_state()
            volts = (
                float(self.battery_v_override)
                if self.battery_v_override is not None
                else float(self.sensor.battery_v)
            )
            pct = max(0.0, min(100.0, ((volts - 6.6) / (8.2 - 6.6)) * 100.0))
            fallen = self.force_fallen or bool(gt["is_fallen"])
            return {
                "healthy": not fallen,
                "degraded": False,
                "battery": {
                    "volts": round(volts, 3),
                    "percent": round(pct, 1),
                },
                "motors": {
                    "hottest": "left_knee",
                    "max_c": 34.0,
                    "mean_c": 31.0,
                },
                "bus": {
                    "consecutive_errors": 0,
                    "startup_failures": 0,
                },
            }

    def _build_state_payload(self) -> dict[str, Any]:
        """Return real Pollen `RobotState` (flat `joints`/`velocities`/`currents_ma`; NO `battery` field)."""
        with self._lock:
            gt = self.plant.get_ground_truth_base_state()
            fallen = self.force_fallen or bool(gt["is_fallen"])
            torques = getattr(self.sensor, "joint_torques_nm", np.zeros(15, dtype=np.float64))
            elapsed_s = time.monotonic() - self._start_mono
            return {
                "t": round(elapsed_s, 4),
                "move": {
                    "requested": [float(self._cmd_vel[0]), float(self._cmd_vel[1]), float(self._cmd_vel[2])],
                    "applied": [float(self._cmd_vel[0]), float(self._cmd_vel[1]), float(self._cmd_vel[2])],
                    "source": self._client_name,
                    "limited_by": [],
                },
                "head": [round(float(v), 6) for v in self._head_offsets.tolist()],
                "policy": "walk" if self._enabled else "held",
                "safety": {
                    "fallen": fallen,
                    "limp": not self._enabled,
                    "gravity": [round(float(v), 6) for v in self.sensor.grav],
                    "picked_up": False,
                },
                "loop": {"hz": 50.0, "missed": 0},
                "joints": [round(float(v), 6) for v in self.sensor.qpos.tolist()],
                "targets": [round(float(v), 6) for v in self._last_target_q.tolist()],
                "velocities": [round(float(v), 6) for v in self.sensor.qvel.tolist()],
                "currents_ma": [round(abs(float(t)) * 1000.0, 1) for t in torques],
                "imu": {
                    "gyro": [round(float(v), 6) for v in self.sensor.gyro],
                    "quat": [round(float(v), 6) for v in gt["quat_wxyz"]],
                },
            }

    def start(self) -> tuple[str, str]:
        self._running = True
        self._robotd_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._robotd_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._robotd_sock.bind((self.host, self._req_robotd_port))
        self._robotd_sock.listen(8)
        self._robotd_sock.settimeout(0.2)
        self.robotd_port = int(self._robotd_sock.getsockname()[1])

        self._tofd_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._tofd_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._tofd_sock.bind((self.host, self._req_tofd_port))
        self._tofd_sock.listen(8)
        self._tofd_sock.settimeout(0.2)
        self.tofd_port = int(self._tofd_sock.getsockname()[1])

        for target in (self._accept_robotd_loop, self._accept_tofd_loop, self._physics_and_stream_loop):
            t = threading.Thread(target=target, daemon=True)
            t.start()
            self._threads.append(t)
        return self.robotd_endpoint, self.tofd_endpoint

    def stop(self) -> None:
        self._running = False
        for s in (self._robotd_sock, self._tofd_sock):
            if s is not None:
                try:
                    s.close()
                except OSError:
                    pass
        with self._lock:
            for c in list(self._robotd_subs) + list(self._tofd_subs):
                try:
                    c.close()
                except OSError:
                    pass
            self._robotd_subs.clear()
            self._tofd_subs.clear()
        for t in self._threads:
            t.join(timeout=1.0)
        self._threads.clear()
        self.plant.close()

    def _accept_robotd_loop(self) -> None:
        assert self._robotd_sock is not None
        while self._running:
            try:
                conn, _ = self._robotd_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_robotd_conn, args=(conn,), daemon=True).start()

    def _accept_tofd_loop(self) -> None:
        assert self._tofd_sock is not None
        while self._running:
            try:
                conn, _ = self._tofd_sock.accept()
            except socket.timeout:
                continue
            except OSError:
                break
            threading.Thread(target=self._handle_tofd_conn, args=(conn,), daemon=True).start()

    def _handle_robotd_conn(self, conn: socket.socket) -> None:
        conn.settimeout(0.2)
        buf = b""
        try:
            while self._running:
                try:
                    chunk = conn.recv(4096)
                except socket.timeout:
                    continue
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    raw = line.decode("utf-8", errors="replace").strip()
                    if not raw:
                        continue
                    try:
                        msg = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    resp = self._dispatch_robotd(msg, conn)
                    if resp is not None:
                        conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
        except OSError:
            pass
        finally:
            with self._lock:
                if conn in self._robotd_subs:
                    self._robotd_subs.remove(conn)
            try:
                conn.close()
            except OSError:
                pass

    def _dispatch_robotd(self, msg: dict[str, Any], conn: socket.socket) -> Optional[dict[str, Any]]:
        method = str(msg.get("method", ""))
        params = msg.get("params") if "params" in msg and msg["params"] is not None else {}
        req_id = msg.get("id")

        def _err(code: int, message: str) -> Optional[dict[str, Any]]:
            if req_id is None:
                return None
            return {"jsonrpc": "2.0", "id": req_id, "error": {"code": code, "message": message}}

        with self._lock:
            self.received_methods.append(method)
            result: Any = {"accepted": True}
            if method == "hello":
                perr = _validate_params(params, required=("api_version",), optional=("client",))
                if perr:
                    return _err(-32602, f"hello: {perr}")
                api_v = params["api_version"]
                if not isinstance(api_v, int) or isinstance(api_v, bool):
                    return _err(-32602, "hello: api_version must be an integer")
                if "client" in params and params["client"] is not None:
                    self._client_name = str(params["client"])
                result = {
                    "api_version": POLLEN_IPC_API_VERSION,
                    "daemon_version": "0.24.0-mock",
                    "revision": "sim-hil",
                }
            elif method == "robot.health":
                result = self._build_health_payload()
            elif method == "robot.mode":
                result = {"mode": self._mode}
            elif method == "robot.setMode":
                perr = _validate_params(params, required=("mode",))
                if perr:
                    return _err(-32602, f"robot.setMode: {perr}")
                self._mode = str(params["mode"])
                result = {"mode": self._mode}
            elif method == "robot.model":
                result = {
                    "asset": "microduck_mouth_v1_mujoco_hil",
                    "trunk_height_m": 0.14,
                    "joint_names": list(MOUTH_V1_JOINT_NAMES),
                    "head_joints": ["neck_pitch", "head_pitch", "head_yaw", "head_roll"],
                }
            elif method == "robot.modelApi":
                result = {"model_api": 3}
            elif method == "robot.skills":
                result = {
                    "skills": [{"name": s} for s in sorted(self._configured_skills)],
                    "built_in": sorted(self._builtin_skills),
                }
            elif method == "robot.enable":
                perr = _validate_params(params, required=("on",), optional=("toggle",))
                if perr:
                    return _err(-32602, f"robot.enable: {perr}")
                if params.get("toggle"):
                    self._enabled = not self._enabled
                else:
                    self._enabled = bool(params["on"])
                result = {"accepted": True}
            elif method == "robot.autonomous":
                perr = _validate_params(params, required=("active",))
                if perr:
                    return _err(-32602, f"robot.autonomous: {perr}")
                result = {"accepted": True}
            elif method == "robot.laserTrack":
                perr = _validate_params(params, required=("active",))
                if perr:
                    return _err(-32602, f"robot.laserTrack: {perr}")
                result = {"accepted": True}
            elif method == "robot.soccer":
                perr = _validate_params(params, required=("active",), optional=("autonomous",))
                if perr:
                    return _err(-32602, f"robot.soccer: {perr}")
                result = {"accepted": True}
            elif method == "robot.subscribe":
                perr = _validate_params(params, optional=("hz",))
                if perr:
                    return _err(-32602, f"robot.subscribe: {perr}")
                if conn not in self._robotd_subs:
                    self._robotd_subs.append(conn)
                result = {
                    "accepted": True,
                    "walk": "velocity_mouth_v1",
                    "stand": "velocity_mouth_v1",
                    "skills": sorted(self._known_skills),
                }
            elif method == "robot.move":
                perr = _validate_params(params, optional=("vx", "vy", "vyaw"))
                if perr:
                    return _err(-32602, f"robot.move: {perr}")
                self._cmd_vel[:] = [
                    float(params.get("vx", 0.0)),
                    float(params.get("vy", 0.0)),
                    float(params.get("vyaw", 0.0)),
                ]
            elif method == "robot.head":
                perr = _validate_params(params, optional=("neck_pitch", "head_pitch", "head_yaw", "head_roll", "alpha"))
                if perr:
                    return _err(-32602, f"robot.head: {perr}")
                self._head_offsets[:] = [
                    float(params.get("neck_pitch", 0.0)),
                    float(params.get("head_pitch", 0.0)),
                    float(params.get("head_yaw", 0.0)),
                    float(params.get("head_roll", 0.0)),
                ]
            elif method == "robot.look":
                perr = _validate_params(params, optional=("x", "y", "z", "neck_pitch"))
                if perr:
                    return _err(-32602, f"robot.look: {perr}")
                result = {
                    "head": {
                        "neck_pitch": float(params.get("neck_pitch", 0.0)),
                        "head_pitch": 0.0,
                        "head_yaw": 0.0,
                        "head_roll": 0.0,
                    },
                    "clamped": False,
                }
            elif method == "robot.pose":
                perr = _validate_params(params, optional=("z", "roll", "pitch", "active"))
                if perr:
                    return _err(-32602, f"robot.pose: {perr}")
                result = {"accepted": True}
            elif method == "robot.mouth":
                perr = _validate_params(params, optional=("open",))
                if perr:
                    return _err(-32602, f"robot.mouth: {perr}")
                self._mouth_open = float(np.clip(float(params.get("open", 0.0)), 0.0, 1.0))
            elif method == "robot.do":
                perr = _validate_params(params, required=("skill",))
                if perr:
                    return _err(-32602, f"robot.do: {perr}")
                skill_name = str(params["skill"])
                if skill_name in self._known_skills:
                    self.triggered_skills.append(skill_name)
                    result = {"accepted": True}
                else:
                    result = {"accepted": False, "reason": f"unknown skill '{skill_name}'"}
            elif method == "robot.sound":
                perr = _validate_params(params, required=("tag",), optional=("hold",))
                if perr:
                    return _err(-32602, f"robot.sound: {perr}")
                tag = str(params["tag"])
                if tag not in POLLEN_SOUND_TAGS:
                    return _err(-32602, f"robot.sound: unknown SoundTag {tag!r}")
                self.played_sounds.append(tag)
                result = {"accepted": True}
            elif method in ("robot.stop", "robot.shutdown"):
                self._cmd_vel[:] = 0.0
                result = {"accepted": True}
            else:
                return _err(-32601, f"Method not found: {method}")

        if req_id is None:
            return None
        return {"jsonrpc": "2.0", "id": req_id, "result": result}

    def _handle_tofd_conn(self, conn: socket.socket) -> None:
        conn.settimeout(0.2)
        buf = b""
        try:
            while self._running:
                try:
                    chunk = conn.recv(4096)
                except socket.timeout:
                    continue
                if not chunk:
                    break
                buf += chunk
                while b"\n" in buf:
                    line, buf = buf.split(b"\n", 1)
                    raw = line.decode("utf-8", errors="replace").strip()
                    if not raw:
                        continue
                    try:
                        msg = json.loads(raw)
                    except json.JSONDecodeError:
                        continue
                    req_method = str(msg.get("method", ""))
                    if req_method == "tof.stream":
                        with self._lock:
                            if conn not in self._tofd_subs:
                                self._tofd_subs.append(conn)
                        if msg.get("id") is not None:
                            resp = {
                                "jsonrpc": "2.0",
                                "id": msg["id"],
                                "result": {
                                    "accepted": True,
                                    "sensor": "vl53l5cx_mock",
                                    "rows": 8,
                                    "cols": 8,
                                    "hz": 15,
                                },
                            }
                            conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
                    elif msg.get("id") is not None:
                        err_resp = {
                            "jsonrpc": "2.0",
                            "id": msg["id"],
                            "error": {"code": -32601, "message": f"Method not found: {req_method}"},
                        }
                        conn.sendall((json.dumps(err_resp) + "\n").encode("utf-8"))
        except OSError:
            pass
        finally:
            with self._lock:
                if conn in self._tofd_subs:
                    self._tofd_subs.remove(conn)
            try:
                conn.close()
            except OSError:
                pass

    def _physics_and_stream_loop(self) -> None:
        tick = 0
        while self._running:
            t0 = time.perf_counter()
            with self._lock:
                if self._enabled:
                    u = self.ctrl.compute_control(self.sensor, self._cmd_vel.copy(), None)
                    tgt = u.target_qpos.copy()
                    raw_act = u.raw_action
                else:
                    # Level bench-jig hold (Day-1 static calibration stand with servos relaxed/level)
                    tgt = DEFAULT_Q_MOUTH_V1.copy()
                    tgt[5:9] += np.clip(self._head_offsets, -0.35, 0.35)
                    tgt[9] = float(np.clip(self._mouth_open * 0.44, 0.0, 0.44))
                    self.plant.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
                    self.plant.data.qpos[self.plant.qadr] = tgt
                    self.plant.data.qvel[:] = 0.0
                    raw_act = np.zeros(15, dtype=np.float64)
                # Overlay non-locomotive head & beak targets for check_physical_duck actuation tests
                if self._enabled:
                    tgt[5:9] += np.clip(self._head_offsets, -0.35, 0.35)
                    tgt[9] = float(np.clip(self._mouth_open * 0.44, 0.0, 0.44))
                self._last_target_q = tgt.copy()
                self.sensor = self.plant.step(tgt, raw_action=raw_act)
                if not self._enabled:
                    # Hold stationary on the physical bench jig (prevents gravity/contact velocity jitter
                    # from falsely failing hardware_calibration.py's 0.02 rad/s stationary check).
                    self.sensor.qvel[:] = 0.0
                    self.plant.data.qpos[self.plant.qadr] = tgt
                    self.plant.data.qvel[:] = 0.0
                state_msg = (json.dumps({"jsonrpc": "2.0", "method": "robot.state", "params": self._build_state_payload()}) + "\n").encode("utf-8")
                r_subs = list(self._robotd_subs)
                t_subs = list(self._tofd_subs)

            dead_r: list[socket.socket] = []
            for s in r_subs:
                try:
                    s.sendall(state_msg)
                except OSError:
                    dead_r.append(s)
            if dead_r:
                with self._lock:
                    for s in dead_r:
                        if s in self._robotd_subs:
                            self._robotd_subs.remove(s)

            if tick % 3 == 0 and t_subs:
                self._tof_seq += 1
                now_ns = time.monotonic_ns()
                at_us = int((time.monotonic() - self._start_mono) * 1_000_000)
                tof_msg = (
                    json.dumps({
                        "jsonrpc": "2.0",
                        "method": "tof.frame",
                        "params": {
                            "seq": self._tof_seq,
                            "at_us": at_us,
                            "t_ns": now_ns,
                            "rows": 8,
                            "cols": 8,
                            "distance_mm": [self.min_tof_mm] * 64,
                            "status": [5] * 64,
                        },
                    })
                    + "\n"
                ).encode("utf-8")
                dead_t: list[socket.socket] = []
                for s in t_subs:
                    try:
                        s.sendall(tof_msg)
                    except OSError:
                        dead_t.append(s)
                if dead_t:
                    with self._lock:
                        for s in dead_t:
                            if s in self._tofd_subs:
                                self._tofd_subs.remove(s)

            tick += 1
            sleep_s = max(0.0, 0.02 - (time.perf_counter() - t0))
            if sleep_s > 0.0:
                time.sleep(sleep_s)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="MuJoCo-backed Mock Pollen RK3566 robotd + tofd server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--robotd-port", type=int, default=8088)
    parser.add_argument("--tofd-port", type=int, default=8089)
    parser.add_argument("--imu-roll-bias-deg", type=float, default=0.0)
    parser.add_argument("--imu-pitch-bias-deg", type=float, default=0.0)
    parser.add_argument("--backlash-deg", type=float, default=0.0)
    parser.add_argument("--battery-volts", type=float, default=None, help="Optional fixed battery voltage (e.g. 6.2 to test brownout lockout)")
    parser.add_argument("--force-fallen", action="store_true", help="Force safety.fallen=True to test fall lockout")
    parser.add_argument("--min-tof-mm", type=int, default=1250)
    args = parser.parse_args(argv)

    srv = MockPollenHardwareServer(
        host=args.host,
        robotd_port=args.robotd_port,
        tofd_port=args.tofd_port,
        imu_roll_bias_deg=args.imu_roll_bias_deg,
        imu_pitch_bias_deg=args.imu_pitch_bias_deg,
        backlash_deg=args.backlash_deg,
        battery_v_override=args.battery_volts,
        force_fallen=args.force_fallen,
        min_tof_mm=args.min_tof_mm,
    )
    r_ep, t_ep = srv.start()
    print(f"[MockPollenHIL] MuJoCo BAM M6 50 Hz robotd -> {r_ep} | tofd -> {t_ep}", flush=True)
    print("  Test pre-flight:  python scripts/check_physical_duck.py --target rk3566 --endpoint " + r_ep + " --tof-endpoint " + t_ep, flush=True)
    print("  Test calibration: microduck-calibrate --live --endpoint " + r_ep + " --output output/day1_rehearsal_calib.json", flush=True)
    print("  Press Ctrl+C to stop.", flush=True)
    try:
        while True:
            time.sleep(0.5)
    except KeyboardInterrupt:
        print("\n[MockPollenHIL] Stopping...", flush=True)
    finally:
        srv.stop()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
