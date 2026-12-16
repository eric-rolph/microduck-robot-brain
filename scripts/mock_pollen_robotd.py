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
from microduck_brain.production_suite import MOUTH_V1_SUITE_PATHS
from microduck_brain.sim.plant import (
    DEFAULT_Q_MOUTH_V1,
    MOUTH_V1_JOINT_NAMES,
    DomainRandomizationConfig,
    MicroduckPlant,
)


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

    def _build_state_payload(self) -> dict[str, Any]:
        with self._lock:
            gt = self.plant.get_ground_truth_base_state()
            volts = (
                float(self.battery_v_override)
                if self.battery_v_override is not None
                else float(self.sensor.battery_v)
            )
            fallen = self.force_fallen or bool(gt["is_fallen"])
            q_rel = (self.sensor.qpos - DEFAULT_Q_MOUTH_V1).tolist()
            q_abs = self.sensor.qpos.tolist()
            return {
                "battery": {
                    "volts": round(volts, 3),
                    "voltage": round(volts, 3),
                    "current": round(float(self.sensor.battery_current_a), 3),
                },
                "battery_volts": round(volts, 3),
                "safety": {
                    "fallen": fallen,
                    "limp": not self._enabled,
                    "gravity": [round(float(v), 6) for v in self.sensor.grav],
                    "gyro": [round(float(v), 6) for v in self.sensor.gyro],
                },
                "imu": {
                    "gravity": [round(float(v), 6) for v in self.sensor.grav],
                    "gyro": [round(float(v), 6) for v in self.sensor.gyro],
                },
                "joints": {
                    "names": list(MOUTH_V1_JOINT_NAMES),
                    "position": [round(float(v), 6) for v in q_rel],
                    "absolute_position": [round(float(v), 6) for v in q_abs],
                },
                "joint_positions": [round(float(v), 6) for v in q_rel],
                "move": {
                    "source": self._client_name,
                    "vx": float(self._cmd_vel[0]),
                    "vy": float(self._cmd_vel[1]),
                    "vyaw": float(self._cmd_vel[2]),
                    "limited_by": [],
                },
                "mode": self._mode,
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
        params = msg.get("params") or {}
        req_id = msg.get("id")
        with self._lock:
            self.received_methods.append(method)
            result: Any = {"ok": True}
            if method == "hello":
                self._client_name = str(params.get("client", "duckbrain"))
                result = {"ok": True, "server": "mock_pollen_robotd_mujoco"}
            elif method == "robot.health":
                result = self._build_state_payload()
                result["ok"] = True
            elif method == "robot.mode":
                result = {"mode": self._mode}
            elif method == "robot.setMode":
                self._mode = str(params.get("mode", "walk"))
                result = {"mode": self._mode}
            elif method == "robot.model":
                result = {"asset": "microduck_mouth_v1_mujoco_hil", "joint_names": list(MOUTH_V1_JOINT_NAMES)}
            elif method == "robot.modelApi":
                result = {"model_api": 3}
            elif method == "robot.skills":
                result = {"skills": ["bow", "somersault", "ball_kick_left", "spin", "sit_toggle"]}
            elif method == "robot.enable":
                self._enabled = bool(params.get("on", True))
                result = {"enabled": self._enabled}
            elif method == "robot.subscribe":
                if conn not in self._robotd_subs:
                    self._robotd_subs.append(conn)
                result = {"subscribed": True, "hz": int(params.get("hz", 50))}
            elif method == "robot.move":
                self._cmd_vel[:] = [
                    float(params.get("vx", 0.0)),
                    float(params.get("vy", 0.0)),
                    float(params.get("vyaw", params.get("wz", 0.0))),
                ]
            elif method == "robot.head":
                self._head_offsets[:] = [
                    float(params.get("neck_pitch", 0.0)),
                    float(params.get("head_pitch", 0.0)),
                    float(params.get("head_yaw", 0.0)),
                    float(params.get("head_roll", 0.0)),
                ]
            elif method == "robot.mouth":
                self._mouth_open = float(np.clip(float(params.get("open", 0.0)), 0.0, 1.0))
            elif method == "robot.do":
                self.triggered_skills.append(str(params.get("skill", "")))
                result = {"accepted": True, "skill": str(params.get("skill", ""))}
            elif method == "robot.sound":
                self.played_sounds.append(str(params.get("sound", "")))
                result = {"played": str(params.get("sound", ""))}
            elif method in ("robot.stop", "robot.shutdown"):
                self._cmd_vel[:] = 0.0
                result = {"stopped": True}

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
                    if msg.get("method") == "tof.subscribe":
                        with self._lock:
                            if conn not in self._tofd_subs:
                                self._tofd_subs.append(conn)
                        if msg.get("id") is not None:
                            resp = {"jsonrpc": "2.0", "id": msg["id"], "result": {"subscribed": True}}
                            conn.sendall((json.dumps(resp) + "\n").encode("utf-8"))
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
                    self.plant.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
                    self.plant.data.qvel[:6] = 0.0
                    tgt = DEFAULT_Q_MOUTH_V1.copy()
                    raw_act = np.zeros(15, dtype=np.float64)
                # Overlay non-locomotive head & beak targets for check_physical_duck actuation tests
                tgt[5:9] += np.clip(self._head_offsets, -0.35, 0.35)
                tgt[9] = float(np.clip(self._mouth_open * 0.44, 0.0, 0.44))
                self.sensor = self.plant.step(tgt, raw_action=raw_act)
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
                tof_msg = (
                    json.dumps({
                        "jsonrpc": "2.0",
                        "method": "tof.frame",
                        "params": {"rows": 8, "cols": 8, "distance_mm": [self.min_tof_mm] * 64},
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
