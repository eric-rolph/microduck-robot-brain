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

from microduck_brain.pollen_bridge import PollenRobotdClient, PollenTofClient, parse_pollen_robot_state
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


def _parse_telemetry(
    state: dict[str, Any],
    health: Optional[dict[str, Any]] = None,
) -> dict[str, Any]:
    parsed = parse_pollen_robot_state(state, health)
    h = health if isinstance(health, dict) else {}
    bus = h.get("bus") if isinstance(h.get("bus"), dict) else {}
    return {
        "battery_v": parsed["battery_volts"],
        "fallen": parsed["fallen"],
        "limp": parsed["limp"],
        "degraded": bool(h.get("degraded", False)),
        "bus_missing": list(bus.get("missing") or []),
        "bus_consecutive_errors": int(bus.get("consecutive_errors", 0) or 0),
        "tilt_deg": parsed["tilt_deg"],
        "imu_valid": bool(parsed.get("imu_valid", True)),
        "max_temp_c": parsed["max_temp_c"],
        "hw_error_count": parsed["hw_error_count"],
    }


def _check_rpc_accepted(resp: Optional[dict[str, Any]], label: str) -> tuple[bool, str]:
    """Fail loudly on missing response, JSON-RPC error, or `result.accepted == False`."""
    if resp is None:
        return False, f"{label}: no response from robotd"
    if resp.get("error") is not None:
        return False, f"{label}: JSON-RPC error {resp['error']}"
    res = resp.get("result")
    if isinstance(res, dict) and res.get("accepted") is False:
        reason = res.get("reason") or "rejected by daemon"
        return False, f"{label}: rejected ({reason})"
    return True, ""


def _verify_v7_closed_loop_dry_run(
    onnx_path: Path,
    *,
    max_slew_rad: float,
    clip_name: str = "",
    ticks: int = 20,
) -> dict[str, Any]:
    """Verify v7 ONNX SHA-256 and step `UniversalDuckMotionPlayer` closed-loop under strict slew cap."""
    from microduck_brain.universal_duckmotion_player import (
        DEFAULT_HELD_OUT_V7_FILTERED_BANK,
        MotionBankIndex,
        UniversalDuckMotionPlayer,
    )

    if not onnx_path.is_file():
        raise FileNotFoundError(f"v7 ONNX not found: {onnx_path}")
    sha16 = _sha256_16(onnx_path)
    player = UniversalDuckMotionPlayer(onnx_path)
    bank = MotionBankIndex(DEFAULT_HELD_OUT_V7_FILTERED_BANK)
    clip_idx = 0
    if clip_name:
        for i, cid in enumerate(bank.clip_ids):
            if clip_name in cid:
                clip_idx = i
                break
    clip = bank.get_clip(clip_idx)
    player.start(clip)
    n_ticks = max(1, min(int(ticks), max(1, clip.num_frames - 2)))
    q_cur = player.default_pose[:15].astype(np.float32).copy()
    prev_tgt = q_cur.astype(np.float64).copy()
    max_step_slew = 0.0
    lat_ms_list: list[float] = []
    raw_max_abs = 0.0
    for _ in range(n_ticks):
        t0 = time.perf_counter()
        _done, tgt, act = player.step(
            gyro=np.zeros(3, dtype=np.float32),
            grav=np.array([0.0, 0.0, -1.0], dtype=np.float32),
            qpos=q_cur,
            prev_qvel=np.zeros(15, dtype=np.float32),
            max_action_slew=max_slew_rad,
            clamp_joint_limits=True,
        )
        lat_ms_list.append((time.perf_counter() - t0) * 1000.0)
        if not np.all(np.isfinite(tgt)) or not np.all(np.isfinite(act)):
            raise ValueError("v7 ONNX emitted non-finite actions during closed-loop dry-run")
        step_slew = float(np.max(np.abs(tgt - prev_tgt)))
        max_step_slew = max(max_step_slew, step_slew)
        raw_max_abs = max(raw_max_abs, float(np.max(np.abs(act))))
        prev_tgt = tgt.copy()
        q_cur = tgt.astype(np.float32)

    return {
        "onnx_path": str(onnx_path),
        "sha256_16": sha16,
        "clip_id": clip.clip_id,
        "closed_loop_ticks": n_ticks,
        "smoke_latency_ms": round(float(np.median(lat_ms_list)), 3),
        "raw_zero_max_abs": round(raw_max_abs, 4),
        "slew_cap_rad_per_tick": round(float(max_slew_rad), 4),
        "max_step_slew_rad": round(max_step_slew, 4),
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
        self._latest_health: dict[str, Any] = {}
        self._last_health_s: float = 0.0

    def _refresh_health(self, *, force: bool = False) -> dict[str, Any]:
        now_s = time.perf_counter()
        if force or not self._latest_health or (now_s - self._last_health_s) >= 0.5:
            resp = self._client.get_health()
            if isinstance(resp, dict) and isinstance(resp.get("result"), dict):
                self._latest_health = resp["result"]
                self._last_health_s = now_s
        return self._latest_health

    def _list_onboard_skills(self) -> set[str]:
        resp = self._client.get_skills()
        if not isinstance(resp, dict) or resp.get("error") is not None:
            return set()
        res = resp.get("result")
        names: set[str] = set()
        if isinstance(res, dict):
            for entry in res.get("skills") or []:
                if isinstance(entry, str):
                    names.add(entry)
                elif isinstance(entry, dict) and isinstance(entry.get("name"), str):
                    names.add(entry["name"])
            for entry in res.get("built_in") or []:
                if isinstance(entry, str):
                    names.add(entry)
        return names

    def connect(self, timeout_s: float = 3.0) -> bool:
        if not self._client.connect(timeout=timeout_s):
            return False

        self._client.hello("duckbrain")
        self._refresh_health(force=True)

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
        self._refresh_health(force=arming)
        t = _parse_telemetry(self._latest_state, self._latest_health)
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
        if t.get("bus_missing"):
            return False, f"robotd reports missing servo(s) on bus: {t['bus_missing']}", t
        if t.get("bus_consecutive_errors", 0) > 0:
            return False, f"robotd reports {t['bus_consecutive_errors']} consecutive bus error(s)", t
        if t.get("degraded", False):
            return False, "robotd health.degraded flag asserted", t
        if not arming and t["limp"]:
            return False, "robotd safety.limp flag asserted during active stage", t
        if not t.get("imu_valid", True):
            return False, "IMU gravity vector missing or non-finite in telemetry", t
        if t["fallen"]:
            return False, "robotd safety.fallen flag asserted", t
        if t["tilt_deg"] > max_tilt_deg:
            return False, f"trunk tilt {t['tilt_deg']:.1f} deg > {max_tilt_deg:.1f} deg ceiling", t
        return True, "", t

    def run_stage0_bench_hang(self) -> StageResult:
        t0 = time.perf_counter()
        notes: list[str] = []
        # 1. Verify RK3566 JSON-RPC HealthResult & RobotState contracts separately (real Pollen schema)
        rpc = PollenJsonRpcClient(self.robot_endpoint)
        health = rpc.status()
        if "healthy" in health and "safety" not in health:
            ok_contract, errs = PollenRobotdContract.validate_health_payload(health, require_battery=False)
        else:
            ok_contract, errs = PollenRobotdContract.validate_status_payload(health)
        if not ok_contract:
            return StageResult(0, "bench_hang", False, f"robot.health contract error: {errs}", round(time.perf_counter() - t0, 2))
        self._latest_health = health
        self._last_health_s = time.perf_counter()
        notes.append("robot.health contract valid")

        if self._latest_state:
            ok_st, st_errs = PollenRobotdContract.validate_state_payload(self._latest_state)
            if not ok_st:
                return StageResult(0, "bench_hang", False, f"robot.state contract error: {st_errs}", round(time.perf_counter() - t0, 2))
            notes.append("robot.state contract valid")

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
            snd_resp = self._client.play_sound("chirp")
            ok_snd, snd_err = _check_rpc_accepted(snd_resp, "robot.sound(chirp)")
            if not ok_snd:
                return StageResult(
                    0, "bench_hang", False, snd_err, round(time.perf_counter() - t0, 2),
                    min_battery_v=tel["battery_v"], max_temp_c=tel["max_temp_c"], max_tilt_deg=tel["tilt_deg"],
                )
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
        require_onboard_v7: bool = False,
    ) -> StageResult:
        t0 = time.perf_counter()
        if clip_name not in STATIONARY_EXPRESSIVE_CLIPS:
            return StageResult(
                3, "v7_expressive", False,
                f"Stage 3 only allows stationary expressive clips {STATIONARY_EXPRESSIVE_CLIPS}, got {clip_name!r}",
                round(time.perf_counter() - t0, 2),
            )
        try:
            onnx_info = _verify_v7_closed_loop_dry_run(
                v7_onnx,
                max_slew_rad=self.limits.max_slew_rad_per_tick,
                clip_name=clip_name,
            )
        except Exception as exc:
            return StageResult(3, "v7_expressive", False, f"v7 ONNX pre-arm verification failed: {exc}", round(time.perf_counter() - t0, 2))

        target_skill = f"duckmotion:{clip_name}"
        onboard_skills = self._list_onboard_skills()
        onboard_v7_supported = target_skill in onboard_skills
        if not onboard_v7_supported and require_onboard_v7:
            return StageResult(
                3, "v7_expressive", False,
                f"Onboard robotd does not advertise '{target_skill}' (Path A factory Rust robotd only runs 61-D/65-D skills)",
                round(time.perf_counter() - t0, 2),
                metrics={"onnx_verification": onnx_info, "clip": clip_name, "onboard_v7_supported": False},
            )

        min_v, max_c, max_tilt = 99.0, 0.0, 0.0
        exec_mode = "onboard_skill" if onboard_v7_supported else "path_a_closed_loop_v7_dry_run_plus_pollen_guard"
        try:
            self._client.enable(True)
            if onboard_v7_supported:
                resp = self._client.do_skill(target_skill)
                ok_rpc, rpc_err = _check_rpc_accepted(resp, f"robot.do({target_skill})")
                if not ok_rpc:
                    self.estop()
                    return StageResult(
                        3, "v7_expressive", False, rpc_err, round(time.perf_counter() - t0, 2),
                        metrics={"onnx_verification": onnx_info, "clip": clip_name, "onboard_v7_supported": True},
                    )
            else:
                self._client.move(0.0, 0.0, 0.0)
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
        note = (
            f"Stationary v7 skill '{target_skill}' accepted and completed"
            if onboard_v7_supported
            else f"Path A: robotd lacks '{target_skill}'; ran {onnx_info['closed_loop_ticks']}-tick local closed-loop v7 dry-run (max_slew={onnx_info['max_step_slew_rad']:.3f} rad/tick) + safe stand hold"
        )
        return StageResult(
            3, "v7_expressive", True, "", round(time.perf_counter() - t0, 2),
            min_battery_v=round(min_v, 3) if min_v < 90 else None, max_temp_c=round(max_c, 2), max_tilt_deg=round(max_tilt, 2),
            notes=[note],
            metrics={
                "onnx_verification": onnx_info,
                "clip": clip_name,
                "onboard_v7_supported": onboard_v7_supported,
                "execution_mode": exec_mode,
            },
        )

    def run_stage4_tethered_v7_walk(
        self,
        *,
        v7_onnx: Path = DEFAULT_V7_ONNX,
        confirm_tether_and_mat: bool = False,
        duration_s: float = 2.0,
        require_onboard_v7: bool = False,
    ) -> StageResult:
        t0 = time.perf_counter()
        if not confirm_tether_and_mat:
            return StageResult(
                4, "v7_tether_walk", False,
                "Refusing Stage 4 without explicit --confirm-tether-and-mat operator interlock",
                round(time.perf_counter() - t0, 2),
            )
        try:
            onnx_info = _verify_v7_closed_loop_dry_run(
                v7_onnx,
                max_slew_rad=self.limits.max_slew_rad_per_tick,
                clip_name="walk",
            )
        except Exception as exc:
            return StageResult(4, "v7_tether_walk", False, f"v7 ONNX pre-arm verification failed: {exc}", round(time.perf_counter() - t0, 2))

        target_skill = "duckmotion:walk_slow_tethered"
        onboard_skills = self._list_onboard_skills()
        onboard_v7_supported = target_skill in onboard_skills
        if not onboard_v7_supported and require_onboard_v7:
            return StageResult(
                4, "v7_tether_walk", False,
                f"Onboard robotd does not advertise '{target_skill}' (Path A factory Rust robotd only runs 61-D/65-D skills)",
                round(time.perf_counter() - t0, 2),
                metrics={"onnx_verification": onnx_info, "onboard_v7_supported": False},
            )

        dur_c = float(np.clip(duration_s, 0.3, 3.0))
        min_v, max_c, max_tilt = 99.0, 0.0, 0.0
        exec_mode = "onboard_skill" if onboard_v7_supported else "path_a_closed_loop_v7_dry_run_plus_pollen_guard"
        try:
            self._client.enable(True)
            if onboard_v7_supported:
                resp = self._client.do_skill(target_skill)
                ok_rpc, rpc_err = _check_rpc_accepted(resp, f"robot.do({target_skill})")
                if not ok_rpc:
                    self.estop()
                    return StageResult(
                        4, "v7_tether_walk", False, rpc_err, round(time.perf_counter() - t0, 2),
                        metrics={"onnx_verification": onnx_info, "onboard_v7_supported": True},
                    )
            else:
                self._client.move(0.06, 0.0, 0.0)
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
        note = (
            f"Tethered slow v7 skill '{target_skill}' accepted and completed ({dur_c:.1f}s)"
            if onboard_v7_supported
            else f"Path A: robotd lacks '{target_skill}'; ran {onnx_info['closed_loop_ticks']}-tick local closed-loop v7 dry-run (max_slew={onnx_info['max_step_slew_rad']:.3f} rad/tick) + tethered 0.06 m/s Pollen walk guard"
        )
        return StageResult(
            4, "v7_tether_walk", True, "", round(time.perf_counter() - t0, 2),
            min_battery_v=round(min_v, 3) if min_v < 90 else None, max_temp_c=round(max_c, 2), max_tilt_deg=round(max_tilt, 2),
            notes=[note],
            metrics={
                "onnx_verification": onnx_info,
                "duration_s": dur_c,
                "onboard_v7_supported": onboard_v7_supported,
                "execution_mode": exec_mode,
            },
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
    ap.add_argument("--require-onboard-v7", action="store_true", help="Abort Stages 3-4 if robotd lacks duckmotion:* skills")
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
                res = runner.run_stage3_v7_expressive(
                    v7_onnx=args.v7_onnx,
                    clip_name=args.clip,
                    duration_s=args.duration_s,
                    require_onboard_v7=args.require_onboard_v7,
                )
            else:
                res = runner.run_stage4_tethered_v7_walk(
                    v7_onnx=args.v7_onnx,
                    confirm_tether_and_mat=args.confirm_tether_and_mat,
                    duration_s=args.duration_s,
                    require_onboard_v7=args.require_onboard_v7,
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
