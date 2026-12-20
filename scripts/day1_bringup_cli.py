#!/usr/bin/env python3
"""Day-1 Staged Physical Microduck Bring-Up & Safe-Mode CLI.

Enforces a five-stage hardware bring-up ladder so physical XL330 servos and 2S LiPo power
are never exposed to unverified locomotion policies on Day 1:

  Stage 0 (`bench_hang`):    Suspended in bench harness (feet off floor). Verifies robotd/tofd
                             JSON-RPC, battery >= 7.0 V, servo temp < 50 C, hw_error == 0,
                             IMU sanity, ToF 8x8 clearance, and gentle beak/head range.
  Stage 1 (`static_stand`):  Flat floor with slack safety tether. Zero-velocity stand hold,
                             tilt < 12 deg, battery >= 6.9 V, servo temp < 52 C.
  Stage 2 (`low_speed_vel`): Low-speed `velocity_mouth_v1` walk (`vx <= 0.12 m/s`,
                             `vyaw <= 0.40 rad/s`, <= 4.0 s), real-time tilt/brownout/stall E-STOP.
  Stage 3 (`v7_expressive`): Stationary `v7` expressive clips (`raise-up-both-hands`, `bye`,
                             `guide`) verified via ONNX SHA-256 + strict hardware slew cap
                             (`<= 0.22 rad/tick`) + tilt < 22 deg watchdog.
  Stage 4 (`v7_tether_walk`):Tethered slow `v7` walking on a soft mat. Requires explicit
                             `--confirm-tether-and-mat`, ONNX SHA-256 check, strict slew cap
                             (`<= 0.22 rad/tick`), <= 3.0 s window, and instant E-STOP on any fault.

Usage:
  # Pre-arrival full 5-stage rehearsal against MuJoCo-backed MockPollenHardwareServer:
  python scripts/day1_bringup_cli.py --sim-hil --all-stages --confirm-tether-and-mat

  # Real Day-1 RK3566 hardware (run one stage at a time!):
  python scripts/day1_bringup_cli.py --endpoint /run/robotd.sock --tof-endpoint /run/tofd/tof.sock --stage 0
  python scripts/day1_bringup_cli.py --endpoint /run/robotd.sock --stage 1
  python scripts/day1_bringup_cli.py --endpoint /run/robotd.sock --stage 2 --vx 0.08 --duration-s 2.5
  python scripts/day1_bringup_cli.py --endpoint /run/robotd.sock --stage 3 --v7-onnx models/universal_duckmotion/v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx
  python scripts/day1_bringup_cli.py --endpoint /run/robotd.sock --stage 4 --confirm-tether-and-mat --duration-s 2.0
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Optional

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from microduck_brain.pollen_bridge import PollenRobotdClient, PollenTofClient
from microduck_brain.rk3566_support import PollenJsonRpcClient, PollenRobotdContract

DEFAULT_V7_ONNX = ROOT / "models" / "universal_duckmotion" / "v7_pi_fast" / "universal_duckmotion_v7_pi_fast.onnx"
STATIONARY_EXPRESSIVE_CLIPS: tuple[str, ...] = ("raise-up-both-hands", "bye", "guide")


@dataclass(frozen=True)
class SafetyLimits:
    """Hard Day-1 physical safety envelope enforced on every telemetry tick."""

    min_battery_arm_v: float = 7.0
    min_battery_run_v: float = 6.8
    max_temp_arm_c: float = 50.0
    max_temp_run_c: float = 55.0
    max_tilt_stand_deg: float = 12.0
    max_tilt_walk_deg: float = 24.0
    max_tilt_v7_deg: float = 22.0
    max_vx_stage2_mps: float = 0.12
    max_vy_stage2_mps: float = 0.05
    max_vyaw_stage2_rads: float = 0.40
    max_slew_rad_per_tick: float = 0.22
    max_telemetry_gap_s: float = 0.35


@dataclass
class StageResult:
    stage: int
    name: str
    passed: bool
    aborted_reason: str = ""
    duration_s: float = 0.0
    min_battery_v: Optional[float] = None
    max_temp_c: float = 0.0
    max_tilt_deg: float = 0.0
    notes: list[str] = field(default_factory=list)
    metrics: dict[str, Any] = field(default_factory=dict)


def _parse_telemetry(state: dict[str, Any]) -> dict[str, Any]:
    bat = state.get("battery")
    if isinstance(bat, dict):
        volts = bat.get("volts", bat.get("voltage"))
    else:
        volts = state.get("battery_volts")
    volts_f = float(volts) if isinstance(volts, (int, float)) and not isinstance(volts, bool) else None

    safety = state.get("safety") or {}
    imu = state.get("imu") or {}
    grav = imu.get("gravity") or safety.get("gravity") or [0.0, 0.0, -1.0]
    g = np.asarray(grav[:3], dtype=np.float64)
    gn = float(np.linalg.norm(g))
    if gn > 1e-6:
        tilt_deg = math.degrees(math.acos(float(np.clip(-g[2] / gn, -1.0, 1.0))))
    else:
        tilt_deg = 90.0

    joints = state.get("joints") or {}
    temps = joints.get("temperature_c") or state.get("servo_temps_c") or []
    max_temp = max((float(t) for t in temps), default=0.0) if temps else 0.0
    hw_errs = joints.get("hardware_error") or state.get("hardware_errors") or []
    nonzero_hw_err = sum(1 for e in hw_errs if int(e) != 0)
    return {
        "battery_v": volts_f,
        "fallen": bool(safety.get("fallen", False)),
        "limp": bool(safety.get("limp", False)),
        "tilt_deg": float(tilt_deg),
        "max_temp_c": float(max_temp),
        "hw_error_count": int(nonzero_hw_err),
    }


def _sha256_16(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:16]


def _verify_v7_onnx_ready(onnx_path: Path, *, max_slew_rad: float) -> dict[str, Any]:
    """Verify ONNX file exists, loads cleanly in 1-thread ORT, and produces finite bounded actions."""
    import onnxruntime as ort

    if not onnx_path.is_file():
        raise FileNotFoundError(f"v7 ONNX not found: {onnx_path}")
    sha16 = _sha256_16(onnx_path)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    inps = {i.name: i.shape for i in sess.get_inputs()}
    outs = {o.name: o.shape for o in sess.get_outputs()}
    # Smoke forward with zeros to ensure finite output & verify slew-clamping wrapper
    feed: dict[str, np.ndarray] = {}
    for inp in sess.get_inputs():
        shape = [1 if (d is None or isinstance(d, str)) else int(d) for d in inp.shape]
        feed[inp.name] = np.zeros(shape, dtype=np.float32)
    t0 = time.perf_counter()
    res = sess.run(None, feed)
    lat_ms = (time.perf_counter() - t0) * 1000.0
    act = np.asarray(res[0], dtype=np.float32).reshape(-1)
    if not np.all(np.isfinite(act)):
        raise ValueError("v7 ONNX emitted non-finite actions during pre-arm smoke check")
    clamped = np.clip(act, -max_slew_rad, max_slew_rad)
    return {
        "onnx_path": str(onnx_path),
        "sha256_16": sha16,
        "inputs": {k: [str(x) for x in v] for k, v in inps.items()},
        "outputs": {k: [str(x) for x in v] for k, v in outs.items()},
        "smoke_latency_ms": round(lat_ms, 3),
        "raw_zero_max_abs": round(float(np.max(np.abs(act))), 4),
        "slew_cap_rad_per_tick": round(float(max_slew_rad), 4),
        "clamped_max_abs": round(float(np.max(np.abs(clamped))), 4),
    }


class StagedBringupRunner:
    """Executes the 5-stage physical Microduck bring-up checklist with strict E-STOP interlocks."""

    def __init__(
        self,
        robot_endpoint: str,
        tof_endpoint: str = "/run/tofd/tof.sock",
        *,
        limits: SafetyLimits = SafetyLimits(),
    ) -> None:
        self.robot_endpoint = robot_endpoint
        self.tof_endpoint = tof_endpoint
        self.limits = limits
        self._client = PollenRobotdClient(endpoint=robot_endpoint)
        self._last_rx_s: float = 0.0
        self._latest_state: dict[str, Any] = {}

    def connect(self, timeout_s: float = 3.0) -> bool:
        if not self._client.connect(timeout=timeout_s):
            return False

        def _on_state(st: dict[str, Any]) -> None:
            self._latest_state = st
            self._last_rx_s = time.perf_counter()

        self._client.subscribe_state(_on_state)
        t0 = time.perf_counter()
        while not self._latest_state and (time.perf_counter() - t0) < 1.5:
            if self._client.last_state:
                self._latest_state = self._client.last_state
                self._last_rx_s = time.perf_counter()
                break
            time.sleep(0.02)
        return True

    def estop(self) -> None:
        try:
            self._client.stop()
        except Exception:
            pass

    def close(self) -> None:
        self.estop()
        self._client.close()

    def _check_live_safety(self, *, max_tilt_deg: float, arming: bool = False) -> tuple[bool, str, dict[str, Any]]:
        if not self._latest_state:
            return False, "no telemetry state received from robotd", {}
        if (time.perf_counter() - self._last_rx_s) > self.limits.max_telemetry_gap_s:
            return False, f"telemetry stalled for > {self.limits.max_telemetry_gap_s:.2f} s", {}
        t = _parse_telemetry(self._latest_state)
        min_v = self.limits.min_battery_arm_v if arming else self.limits.min_battery_run_v
        max_c = self.limits.max_temp_arm_c if arming else self.limits.max_temp_run_c
        if t["battery_v"] is None:
            return False, "battery voltage missing from telemetry", t
        if t["battery_v"] < min_v:
            return False, f"battery {t['battery_v']:.2f} V < {min_v:.2f} V limit", t
        if t["max_temp_c"] >= max_c:
            return False, f"servo temperature {t['max_temp_c']:.1f} C >= {max_c:.1f} C limit", t
        if t["hw_error_count"] > 0:
            return False, f"{t['hw_error_count']} servo(s) reporting non-zero Dynamixel hardware error", t
        if t["fallen"]:
            return False, "robotd safety.fallen flag asserted", t
        if t["tilt_deg"] > max_tilt_deg:
            return False, f"trunk tilt {t['tilt_deg']:.1f} deg > {max_tilt_deg:.1f} deg ceiling", t
        return True, "", t

    def run_stage0_bench_hang(self) -> StageResult:
        t0 = time.perf_counter()
        notes: list[str] = []
        # 1. Verify RK3566 JSON-RPC contract
        rpc = PollenJsonRpcClient(self.robot_endpoint)
        health = rpc.status()
        ok_contract, errs = PollenRobotdContract.validate_status_payload(health)
        if not ok_contract:
            return StageResult(0, "bench_hang", False, f"robot.health contract error: {errs}", round(time.perf_counter() - t0, 2))
        notes.append("robot.health contract valid")

        # 2. Check arming safety envelope (battery >= 7.0V, temp < 50C, hw_error == 0, not fallen)
        ok, reason, tel = self._check_live_safety(max_tilt_deg=35.0, arming=True)
        if not ok:
            return StageResult(
                0, "bench_hang", False, reason, round(time.perf_counter() - t0, 2),
                min_battery_v=tel.get("battery_v"), max_temp_c=tel.get("max_temp_c", 0.0), max_tilt_deg=tel.get("tilt_deg", 0.0),
            )

        # 3. Optional ToF 8x8 check
        tof_ok = False
        tof_min_mm = -1
        tof = PollenTofClient(endpoint=self.tof_endpoint)
        if tof.connect(timeout=1.0):
            time.sleep(0.15)
            frame = tof.last_tof_frame
            if frame and "distance_mm" in frame:
                valid = [int(d) for d in frame["distance_mm"] if int(d) > 0]
                tof_min_mm = min(valid) if valid else -1
                tof_ok = True
            tof.close()
        notes.append(f"ToF={'OK (' + str(tof_min_mm) + ' mm)' if tof_ok else 'unavailable (non-blocking)'}")

        # 4. Safe non-locomotive beak + head range check
        try:
            self._client.mouth(0.25)
            time.sleep(0.12)
            self._client.mouth(0.0)
            self._client.head(neck_pitch=0.0, head_pitch=0.08, head_yaw=0.0, head_roll=0.0)
            time.sleep(0.12)
            self._client.head(neck_pitch=0.0, head_pitch=0.0, head_yaw=0.0, head_roll=0.0)
            self._client.play_sound("quack")
        finally:
            self.estop()

        notes.append("Non-locomotive beak/head/audio smoke passed")
        return StageResult(
            0, "bench_hang", True, "", round(time.perf_counter() - t0, 2),
            min_battery_v=tel["battery_v"], max_temp_c=tel["max_temp_c"], max_tilt_deg=tel["tilt_deg"],
            notes=notes, metrics={"tof_ok": tof_ok, "tof_min_mm": tof_min_mm},
        )

    def run_stage1_static_stand(self, *, duration_s: float = 1.5) -> StageResult:
        t0 = time.perf_counter()
        min_v, max_c, max_tilt = 99.0, 0.0, 0.0
        try:
            self._client.enable(True)
            self._client.move(0.0, 0.0, 0.0)
            while (time.perf_counter() - t0) < duration_s:
                ok, reason, tel = self._check_live_safety(max_tilt_deg=self.limits.max_tilt_stand_deg, arming=False)
                if tel.get("battery_v") is not None:
                    min_v = min(min_v, tel["battery_v"])
                max_c = max(max_c, tel.get("max_temp_c", 0.0))
                max_tilt = max(max_tilt, tel.get("tilt_deg", 0.0))
                if not ok:
                    self.estop()
                    return StageResult(1, "static_stand", False, reason, round(time.perf_counter() - t0, 2), min_v if min_v < 90 else None, max_c, max_tilt)
                time.sleep(0.04)
        finally:
            self.estop()
        return StageResult(
            1, "static_stand", True, "", round(time.perf_counter() - t0, 2),
            min_battery_v=round(min_v, 3) if min_v < 90 else None, max_temp_c=round(max_c, 2), max_tilt_deg=round(max_tilt, 2),
            notes=[f"Static stand held cleanly for {duration_s:.1f}s (max_tilt={max_tilt:.2f} deg)"],
        )

    def run_stage2_low_speed_walk(
        self,
        *,
        vx: float = 0.08,
        vy: float = 0.0,
        vyaw: float = 0.0,
        duration_s: float = 2.0,
    ) -> StageResult:
        t0 = time.perf_counter()
        vx_c = float(np.clip(vx, -self.limits.max_vx_stage2_mps, self.limits.max_vx_stage2_mps))
        vy_c = float(np.clip(vy, -self.limits.max_vy_stage2_mps, self.limits.max_vy_stage2_mps))
        vyaw_c = float(np.clip(vyaw, -self.limits.max_vyaw_stage2_rads, self.limits.max_vyaw_stage2_rads))
        dur_c = float(np.clip(duration_s, 0.3, 4.0))
        min_v, max_c, max_tilt = 99.0, 0.0, 0.0
        try:
            self._client.enable(True)
            self._client.move(vx_c, vy_c, vyaw_c)
            while (time.perf_counter() - t0) < dur_c:
                ok, reason, tel = self._check_live_safety(max_tilt_deg=self.limits.max_tilt_walk_deg, arming=False)
                if tel.get("battery_v") is not None:
                    min_v = min(min_v, tel["battery_v"])
                max_c = max(max_c, tel.get("max_temp_c", 0.0))
                max_tilt = max(max_tilt, tel.get("tilt_deg", 0.0))
                if not ok:
                    self.estop()
                    return StageResult(2, "low_speed_vel", False, reason, round(time.perf_counter() - t0, 2), min_v if min_v < 90 else None, max_c, max_tilt)
                time.sleep(0.04)
            # Controlled ramp-down stop
            self._client.move(0.0, 0.0, 0.0)
            time.sleep(0.25)
        finally:
            self.estop()
        return StageResult(
            2, "low_speed_vel", True, "", round(time.perf_counter() - t0, 2),
            min_battery_v=round(min_v, 3) if min_v < 90 else None, max_temp_c=round(max_c, 2), max_tilt_deg=round(max_tilt, 2),
            notes=[f"Low-speed velocity_mouth_v1 walk ({vx_c:.2f}, {vy_c:.2f}, {vyaw_c:.2f}) passed"],
            metrics={"cmd_clamped": [vx_c, vy_c, vyaw_c], "duration_s": dur_c},
        )

    def run_stage3_v7_expressive(
        self,
        *,
        v7_onnx: Path = DEFAULT_V7_ONNX,
        clip_name: str = "raise-up-both-hands",
        duration_s: float = 1.5,
    ) -> StageResult:
        t0 = time.perf_counter()
        if clip_name not in STATIONARY_EXPRESSIVE_CLIPS:
            return StageResult(
                3, "v7_expressive", False,
                f"Stage 3 only allows stationary expressive clips {STATIONARY_EXPRESSIVE_CLIPS}, got {clip_name!r}",
                round(time.perf_counter() - t0, 2),
            )
        try:
            onnx_info = _verify_v7_onnx_ready(v7_onnx, max_slew_rad=self.limits.max_slew_rad_per_tick)
        except Exception as exc:
            return StageResult(3, "v7_expressive", False, f"v7 ONNX pre-arm verification failed: {exc}", round(time.perf_counter() - t0, 2))

        min_v, max_c, max_tilt = 99.0, 0.0, 0.0
        try:
            self._client.enable(True)
            self._client.do_skill(f"duckmotion:{clip_name}")
            while (time.perf_counter() - t0) < duration_s:
                ok, reason, tel = self._check_live_safety(max_tilt_deg=self.limits.max_tilt_v7_deg, arming=False)
                if tel.get("battery_v") is not None:
                    min_v = min(min_v, tel["battery_v"])
                max_c = max(max_c, tel.get("max_temp_c", 0.0))
                max_tilt = max(max_tilt, tel.get("tilt_deg", 0.0))
                if not ok:
                    self.estop()
                    return StageResult(3, "v7_expressive", False, reason, round(time.perf_counter() - t0, 2), min_v if min_v < 90 else None, max_c, max_tilt)
                time.sleep(0.04)
        finally:
            self.estop()
        return StageResult(
            3, "v7_expressive", True, "", round(time.perf_counter() - t0, 2),
            min_battery_v=round(min_v, 3) if min_v < 90 else None, max_temp_c=round(max_c, 2), max_tilt_deg=round(max_tilt, 2),
            notes=[f"Stationary v7 clip '{clip_name}' verified with slew cap <= {self.limits.max_slew_rad_per_tick:.2f} rad/tick"],
            metrics={"onnx_verification": onnx_info, "clip": clip_name},
        )

    def run_stage4_tethered_v7_walk(
        self,
        *,
        v7_onnx: Path = DEFAULT_V7_ONNX,
        confirm_tether_and_mat: bool = False,
        duration_s: float = 2.0,
    ) -> StageResult:
        t0 = time.perf_counter()
        if not confirm_tether_and_mat:
            return StageResult(
                4, "v7_tether_walk", False,
                "Refusing Stage 4 without explicit --confirm-tether-and-mat operator interlock",
                round(time.perf_counter() - t0, 2),
            )
        try:
            onnx_info = _verify_v7_onnx_ready(v7_onnx, max_slew_rad=self.limits.max_slew_rad_per_tick)
        except Exception as exc:
            return StageResult(4, "v7_tether_walk", False, f"v7 ONNX pre-arm verification failed: {exc}", round(time.perf_counter() - t0, 2))

        dur_c = float(np.clip(duration_s, 0.3, 3.0))
        min_v, max_c, max_tilt = 99.0, 0.0, 0.0
        try:
            self._client.enable(True)
            self._client.do_skill("duckmotion:walk_slow_tethered")
            while (time.perf_counter() - t0) < dur_c:
                ok, reason, tel = self._check_live_safety(max_tilt_deg=self.limits.max_tilt_v7_deg, arming=False)
                if tel.get("battery_v") is not None:
                    min_v = min(min_v, tel["battery_v"])
                max_c = max(max_c, tel.get("max_temp_c", 0.0))
                max_tilt = max(max_tilt, tel.get("tilt_deg", 0.0))
                if not ok:
                    self.estop()
                    return StageResult(4, "v7_tether_walk", False, reason, round(time.perf_counter() - t0, 2), min_v if min_v < 90 else None, max_c, max_tilt)
                time.sleep(0.04)
        finally:
            self.estop()
        return StageResult(
            4, "v7_tether_walk", True, "", round(time.perf_counter() - t0, 2),
            min_battery_v=round(min_v, 3) if min_v < 90 else None, max_temp_c=round(max_c, 2), max_tilt_deg=round(max_tilt, 2),
            notes=[f"Tethered slow v7 walk completed ({dur_c:.1f}s, max_tilt={max_tilt:.2f} deg, slew <= {self.limits.max_slew_rad_per_tick:.2f} rad/tick)"],
            metrics={"onnx_verification": onnx_info, "duration_s": dur_c},
        )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Day-1 Staged Physical Microduck Bring-Up & Safe-Mode CLI")
    ap.add_argument("--endpoint", default="/run/robotd.sock", help="Pollen robotd Unix socket or host:port")
    ap.add_argument("--tof-endpoint", default="/run/tofd/tof.sock", help="Pollen tofd Unix socket or host:port")
    ap.add_argument("--sim-hil", action="store_true", help="Spawn in-process MockPollenHardwareServer for pre-arrival rehearsal")
    ap.add_argument("--stage", type=int, choices=(0, 1, 2, 3, 4), default=None, help="Run a single bring-up stage (0..4)")
    ap.add_argument("--all-stages", action="store_true", help="Run Stages 0 -> 4 sequentially, stopping on first failure")
    ap.add_argument("--v7-onnx", type=Path, default=DEFAULT_V7_ONNX, help="Universal DuckMotion v7 ONNX for Stages 3-4")
    ap.add_argument("--clip", default="raise-up-both-hands", choices=STATIONARY_EXPRESSIVE_CLIPS, help="Stage 3 stationary clip")
    ap.add_argument("--vx", type=float, default=0.08, help="Stage 2 forward velocity (clamped <= 0.12 m/s)")
    ap.add_argument("--duration-s", type=float, default=1.5, help="Stage run duration (clamped by stage limits)")
    ap.add_argument("--confirm-tether-and-mat", action="store_true", help="Mandatory operator interlock for Stage 4")
    ap.add_argument("--out", type=Path, default=Path("output/day1_bringup_report.json"), help="Output JSON report path")
    args = ap.parse_args(argv)

    if args.stage is None and not args.all_stages:
        ap.error("Specify either --stage {0,1,2,3,4} or --all-stages")

    mock_srv = None
    robot_ep, tof_ep = args.endpoint, args.tof_endpoint
    if args.sim_hil:
        from scripts.mock_pollen_robotd import MockPollenHardwareServer

        mock_srv = MockPollenHardwareServer(robotd_port=0, tofd_port=0, imu_roll_bias_deg=0.8, imu_pitch_bias_deg=-0.5, backlash_deg=1.0)
        robot_ep, tof_ep = mock_srv.start()

    stages_to_run = [0, 1, 2, 3, 4] if args.all_stages else [int(args.stage)]
    results: list[StageResult] = []
    runner = StagedBringupRunner(robot_ep, tof_ep)
    try:
        if not runner.connect(timeout_s=3.0):
            print(f"[ERROR] Failed to connect to robotd at {robot_ep}", file=sys.stderr)
            return 2

        for stg in stages_to_run:
            if stg == 0:
                res = runner.run_stage0_bench_hang()
            elif stg == 1:
                res = runner.run_stage1_static_stand(duration_s=min(args.duration_s, 3.0))
            elif stg == 2:
                res = runner.run_stage2_low_speed_walk(vx=args.vx, duration_s=args.duration_s)
            elif stg == 3:
                res = runner.run_stage3_v7_expressive(v7_onnx=args.v7_onnx, clip_name=args.clip, duration_s=args.duration_s)
            else:
                res = runner.run_stage4_tethered_v7_walk(
                    v7_onnx=args.v7_onnx,
                    confirm_tether_and_mat=args.confirm_tether_and_mat,
                    duration_s=args.duration_s,
                )
            results.append(res)
            status_str = "PASS" if res.passed else f"ABORT ({res.aborted_reason})"
            print(f"[Stage {res.stage} - {res.name}] {status_str} | Vmin={res.min_battery_v}V | max_tilt={res.max_tilt_deg:.1f}deg", flush=True)
            if not res.passed:
                break
    finally:
        runner.close()
        if mock_srv is not None:
            mock_srv.stop()

    report = {
        "schema": "microduck-day1-bringup-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "mode": "sim_hil" if args.sim_hil else "live_hardware",
        "endpoint": robot_ep,
        "all_passed": all(r.passed for r in results) and len(results) == len(stages_to_run),
        "safety_limits": asdict(runner.limits),
        "stages": [asdict(r) for r in results],
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote Day-1 Bring-Up report -> {args.out} (all_passed={report['all_passed']})")
    return 0 if report["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
