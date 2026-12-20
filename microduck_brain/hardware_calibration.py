"""Physical Microduck Hardware Calibration Suite (`microduck-calibrate`).

Measures, validates, and persists per-robot physical calibration parameters into
`config/hardware_calibration.json`, consumed identically by:
  - Python `AutonomousMicroduckRuntime` (`microduck_brain/autonomous_runtime.py`)
  - C++20 `robotd` Core-3 RT daemon (`include/onnx_policy_runner.hpp`, `--calib`)

Calibrates four hardware domains:
  1. IMU mounting roll/pitch alignment bias (`imu_roll_bias_rad`, `imu_pitch_bias_rad`)
  2. Per-servo Dynamixel XL330 zero-pose encoder offsets (`joint_zero_offsets_rad`, 15-DOF)
  3. Per-joint mechanical gear backlash hysteresis (`joint_backlash_deg`)
  4. 2S LiPo battery open-circuit voltage & internal resistance sag (`V_oc`, `R_internal`)

Usage:
    microduck-calibrate --sim --output config/hardware_calibration.json
    microduck-calibrate --live --endpoint /run/robotd.sock --output config/hardware_calibration.json
    microduck-calibrate --verify config/hardware_calibration.json
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import time
from typing import Any, Optional, Sequence

import numpy as np

DEFAULT_JOINT_NAMES_15: tuple[str, ...] = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "mouth",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
)

DEFAULT_CALIBRATION_PATH = Path(__file__).resolve().parents[1] / "config" / "hardware_calibration.json"


@dataclass
class CalibrationReport:
    """Validation outcome for a `HardwareCalibration` profile."""

    passed: bool
    warnings: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    summary: str = ""


@dataclass
class HardwareCalibration:
    """Per-robot hardware calibration parameters shared by Python runtime and C++20 `robotd`."""

    schema_version: str = "1.0"
    robot_id: str = "microduck_default"
    dof_count: int = 15
    joint_names: list[str] = field(default_factory=lambda: list(DEFAULT_JOINT_NAMES_15))
    imu_roll_bias_rad: float = 0.0
    imu_pitch_bias_rad: float = 0.0
    imu_gyro_bias_rad_s: list[float] = field(default_factory=lambda: [0.0, 0.0, 0.0])
    joint_zero_offsets_rad: list[float] = field(default_factory=lambda: [0.0] * 15)
    joint_backlash_deg: list[float] = field(default_factory=lambda: [0.0] * 15)
    battery_v_oc: float = 8.2
    battery_r_internal_ohm: float = 0.12
    brownout_cutoff_v: float = 6.5
    calibrated_unix_s: float = field(default_factory=lambda: round(time.time(), 1))
    mode: str = "sim"

    def apply_to_gravity(self, grav_3: np.ndarray) -> np.ndarray:
        """Rotate measured body-frame gravity vector by `(-roll_bias, -pitch_bias)`.

        Matches C++ `microduck::HardwareCalibrationData::apply_imu_bias` bit-for-bit.
        """
        g = np.asarray(grav_3, dtype=np.float64).reshape(3)
        cr = math.cos(-self.imu_roll_bias_rad)
        sr = math.sin(-self.imu_roll_bias_rad)
        cp = math.cos(-self.imu_pitch_bias_rad)
        sp = math.sin(-self.imu_pitch_bias_rad)

        y1 = cr * float(g[1]) - sr * float(g[2])
        z1 = sr * float(g[1]) + cr * float(g[2])
        x2 = cp * float(g[0]) + sp * z1
        z2 = -sp * float(g[0]) + cp * z1
        return np.array([x2, y1, z2], dtype=np.float64)

    def apply_to_gyro(self, gyro_3: np.ndarray) -> np.ndarray:
        """Subtract static gyroscope resting bias. Matches C++ `apply_gyro_bias` bit-for-bit."""
        w = np.asarray(gyro_3, dtype=np.float64).reshape(3)
        b = np.asarray(self.imu_gyro_bias_rad_s, dtype=np.float64).reshape(3)
        return w - b

    def apply_to_qpos(self, qpos: np.ndarray) -> np.ndarray:
        """Subtract per-servo zero offsets from raw encoder angles before policy inference."""
        q = np.asarray(qpos, dtype=np.float64).copy()
        n = min(len(q), len(self.joint_zero_offsets_rad))
        q[:n] -= np.asarray(self.joint_zero_offsets_rad[:n], dtype=np.float64)
        return q

    def apply_to_targets(self, ctrl_target: np.ndarray) -> np.ndarray:
        """Add per-servo zero offsets to policy joint targets before commanding XL330 servos."""
        tgt = np.asarray(ctrl_target, dtype=np.float64).copy()
        n = min(len(tgt), len(self.joint_zero_offsets_rad))
        tgt[:n] += np.asarray(self.joint_zero_offsets_rad[:n], dtype=np.float64)
        return tgt

    def to_dict(self) -> dict[str, Any]:
        return {
            "schema_version": self.schema_version,
            "robot_id": self.robot_id,
            "dof_count": int(self.dof_count),
            "joint_names": list(self.joint_names),
            "imu_roll_bias_rad": round(float(self.imu_roll_bias_rad), 6),
            "imu_pitch_bias_rad": round(float(self.imu_pitch_bias_rad), 6),
            "imu_gyro_bias_rad_s": [round(float(x), 6) for x in self.imu_gyro_bias_rad_s],
            "joint_zero_offsets_rad": [round(float(x), 6) for x in self.joint_zero_offsets_rad],
            "joint_backlash_deg": [round(float(x), 4) for x in self.joint_backlash_deg],
            "battery_v_oc": round(float(self.battery_v_oc), 4),
            "battery_r_internal_ohm": round(float(self.battery_r_internal_ohm), 5),
            "brownout_cutoff_v": round(float(self.brownout_cutoff_v), 3),
            "calibrated_unix_s": float(self.calibrated_unix_s),
            "mode": self.mode,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> "HardwareCalibration":
        dof = int(data.get("dof_count", len(data.get("joint_zero_offsets_rad", DEFAULT_JOINT_NAMES_15))))
        return cls(
            schema_version=str(data.get("schema_version", "1.0")),
            robot_id=str(data.get("robot_id", "microduck_default")),
            dof_count=dof,
            joint_names=list(data.get("joint_names", DEFAULT_JOINT_NAMES_15[:dof])),
            imu_roll_bias_rad=float(data.get("imu_roll_bias_rad", 0.0)),
            imu_pitch_bias_rad=float(data.get("imu_pitch_bias_rad", 0.0)),
            imu_gyro_bias_rad_s=[float(x) for x in data.get("imu_gyro_bias_rad_s", [0.0, 0.0, 0.0])],
            joint_zero_offsets_rad=[float(x) for x in data.get("joint_zero_offsets_rad", [0.0] * dof)],
            joint_backlash_deg=[float(x) for x in data.get("joint_backlash_deg", [0.0] * dof)],
            battery_v_oc=float(data.get("battery_v_oc", 8.2)),
            battery_r_internal_ohm=float(data.get("battery_r_internal_ohm", 0.12)),
            brownout_cutoff_v=float(data.get("brownout_cutoff_v", 6.5)),
            calibrated_unix_s=float(data.get("calibrated_unix_s", time.time())),
            mode=str(data.get("mode", "sim")),
        )

    def save(self, path: str | Path) -> Path:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(self.to_dict(), indent=2) + "\n", encoding="utf-8")
        return p

    @classmethod
    def load(cls, path: str | Path) -> "HardwareCalibration":
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        return cls.from_dict(data)


def estimate_imu_bias(grav_samples: np.ndarray) -> tuple[float, float]:
    """Estimate `(imu_roll_bias_rad, imu_pitch_bias_rad)` from level-stand gravity samples `(N, 3)`.

    Returns angles such that `HardwareCalibration.apply_to_gravity(mean_grav) == [0, 0, -1]`.
    """
    arr = np.asarray(grav_samples, dtype=np.float64)
    if arr.ndim == 1:
        arr = arr.reshape(1, 3)
    if arr.shape[0] == 0 or arr.shape[1] != 3:
        raise ValueError(f"Expected grav_samples shape (N, 3), got {arr.shape}")

    mean_g = np.mean(arr, axis=0)
    norm = float(np.linalg.norm(mean_g))
    if norm < 1e-6:
        raise ValueError("Gravity sample norm is near zero")
    mean_g = mean_g / norm

    gx, gy, gz = float(mean_g[0]), float(mean_g[1]), float(mean_g[2])
    roll_bias = math.atan2(gy, -gz)
    # Apply R_x(-roll_bias) to obtain z1 before solving pitch bias
    z1 = math.sin(-roll_bias) * gy + math.cos(-roll_bias) * gz
    pitch_bias = math.atan2(-gx, -z1)
    return float(roll_bias), float(pitch_bias)


def estimate_joint_offsets(
    measured_qpos_samples: np.ndarray,
    nominal_zero_qpos: np.ndarray,
) -> np.ndarray:
    """Estimate per-joint encoder zero offsets (`measured - nominal`) using robust median."""
    meas = np.asarray(measured_qpos_samples, dtype=np.float64)
    if meas.ndim == 1:
        meas = meas.reshape(1, -1)
    nom = np.asarray(nominal_zero_qpos, dtype=np.float64).reshape(-1)
    if meas.shape[1] != nom.shape[0]:
        raise ValueError(f"DOF mismatch: samples have {meas.shape[1]}, nominal has {nom.shape[0]}")
    return np.median(meas, axis=0) - nom


def estimate_joint_backlash(
    commanded_seq: np.ndarray,
    measured_seq: np.ndarray,
) -> np.ndarray:
    """Estimate per-joint mechanical backlash deadband (in degrees) from a bidirectional sweep.

    For each joint `j`, compares tracking error `(commanded - measured)` during positive-velocity
    motion versus negative-velocity motion. Pure gear backlash of total play `B` produces an error
    split of `+B/2` on rising strokes and `-B/2` on falling strokes, so `median(err_pos) - median(err_neg)`
    directly recovers total backlash width `B`.
    """
    cmd = np.asarray(commanded_seq, dtype=np.float64)
    meas = np.asarray(measured_seq, dtype=np.float64)
    if cmd.shape != meas.shape or cmd.ndim != 2 or cmd.shape[0] < 4:
        raise ValueError(f"Expected matching 2D sequences with >= 4 steps, got {cmd.shape} vs {meas.shape}")

    dcmd = np.diff(cmd, axis=0)
    err = cmd[1:] - meas[1:]
    n_dof = cmd.shape[1]
    backlash_deg = np.zeros(n_dof, dtype=np.float64)

    for j in range(n_dof):
        vel = dcmd[:, j]
        v_scale = float(np.max(np.abs(vel)))
        if v_scale < 1e-6:
            backlash_deg[j] = 0.0
            continue
        thresh = 0.15 * v_scale
        pos_mask = vel > thresh
        neg_mask = vel < -thresh
        if np.any(pos_mask) and np.any(neg_mask):
            width_rad = max(0.0, float(np.median(err[pos_mask, j]) - np.median(err[neg_mask, j])))
            backlash_deg[j] = math.degrees(width_rad)
        else:
            backlash_deg[j] = 0.0
    return backlash_deg


def estimate_battery_model(
    currents_a: np.ndarray,
    voltages_v: np.ndarray,
) -> tuple[float, float]:
    """Fit 2S LiPo linear voltage-sag model `V = V_oc - R_internal * I` via OLS.

    Returns `(v_oc_volts, r_internal_ohm)`.
    """
    i_arr = np.asarray(currents_a, dtype=np.float64).reshape(-1)
    v_arr = np.asarray(voltages_v, dtype=np.float64).reshape(-1)
    if i_arr.shape != v_arr.shape or len(i_arr) < 2:
        raise ValueError("Need at least 2 matching (current, voltage) samples")

    i_mean = float(np.mean(i_arr))
    v_mean = float(np.mean(v_arr))
    denom = float(np.sum((i_arr - i_mean) ** 2))
    if denom < 1e-9:
        return v_mean, 0.0
    slope = float(np.sum((i_arr - i_mean) * (v_arr - v_mean)) / denom)
    r_internal = max(0.0, -slope)
    v_oc = v_mean + r_internal * i_mean
    return float(v_oc), float(r_internal)


def validate_calibration(
    calib: HardwareCalibration,
    *,
    max_imu_bias_deg: float = 8.0,
    warn_joint_offset_deg: float = 8.0,
    max_joint_offset_deg: float = 15.0,
    warn_backlash_deg: float = 2.5,
    max_backlash_deg: float = 3.0,
    min_battery_v_oc: float = 6.8,
    max_battery_r_ohm: float = 0.45,
) -> CalibrationReport:
    """Verify calibration numbers are safe for 50 Hz RL deployment on physical Microduck."""
    warnings: list[str] = []
    errors: list[str] = []

    if len(calib.joint_zero_offsets_rad) != calib.dof_count:
        errors.append(
            f"joint_zero_offsets_rad length ({len(calib.joint_zero_offsets_rad)}) != dof_count ({calib.dof_count})"
        )
    if len(calib.joint_backlash_deg) != calib.dof_count:
        errors.append(
            f"joint_backlash_deg length ({len(calib.joint_backlash_deg)}) != dof_count ({calib.dof_count})"
        )

    scalars = [
        calib.imu_roll_bias_rad,
        calib.imu_pitch_bias_rad,
        calib.battery_v_oc,
        calib.battery_r_internal_ohm,
        calib.brownout_cutoff_v,
        *calib.joint_zero_offsets_rad,
        *calib.joint_backlash_deg,
    ]
    if not all(math.isfinite(float(x)) for x in scalars):
        errors.append("Non-finite (NaN/Inf) value found in calibration profile")

    roll_deg = abs(math.degrees(calib.imu_roll_bias_rad))
    pitch_deg = abs(math.degrees(calib.imu_pitch_bias_rad))
    if roll_deg > max_imu_bias_deg:
        errors.append(f"IMU roll bias {roll_deg:.2f} deg exceeds limit {max_imu_bias_deg:.1f} deg")
    if pitch_deg > max_imu_bias_deg:
        errors.append(f"IMU pitch bias {pitch_deg:.2f} deg exceeds limit {max_imu_bias_deg:.1f} deg")

    for idx, off_rad in enumerate(calib.joint_zero_offsets_rad):
        off_deg = abs(math.degrees(off_rad))
        jname = calib.joint_names[idx] if idx < len(calib.joint_names) else f"joint_{idx}"
        if off_deg > max_joint_offset_deg:
            errors.append(
                f"Joint '{jname}' zero offset {off_deg:.2f} deg exceeds {max_joint_offset_deg:.1f} deg (check servo horn spline)"
            )
        elif off_deg > warn_joint_offset_deg:
            warnings.append(f"Joint '{jname}' zero offset {off_deg:.2f} deg is elevated (> {warn_joint_offset_deg:.1f} deg)")

    for idx, bl_deg in enumerate(calib.joint_backlash_deg):
        jname = calib.joint_names[idx] if idx < len(calib.joint_names) else f"joint_{idx}"
        if bl_deg < 0.0:
            errors.append(f"Joint '{jname}' backlash {bl_deg:.2f} deg cannot be negative")
        elif bl_deg > max_backlash_deg:
            errors.append(
                f"Joint '{jname}' backlash {bl_deg:.2f} deg exceeds {max_backlash_deg:.1f} deg (replace XL330 gearset)"
            )
        elif bl_deg > warn_backlash_deg:
            warnings.append(f"Joint '{jname}' backlash {bl_deg:.2f} deg approaching wear limit ({warn_backlash_deg:.1f} deg)")

    if calib.battery_v_oc < min_battery_v_oc:
        errors.append(f"Battery V_oc {calib.battery_v_oc:.2f} V below minimum safe {min_battery_v_oc:.2f} V (charge 2S LiPo)")
    elif calib.battery_v_oc < 7.2:
        warnings.append(f"Battery V_oc {calib.battery_v_oc:.2f} V is low (< 7.2 V)")

    if calib.battery_r_internal_ohm < 0.0 or calib.battery_r_internal_ohm > max_battery_r_ohm:
        errors.append(
            f"Battery internal resistance {calib.battery_r_internal_ohm:.3f} Ohm outside [0, {max_battery_r_ohm:.2f}] Ohm"
        )
    elif calib.battery_r_internal_ohm > 0.30:
        warnings.append(f"Battery internal resistance {calib.battery_r_internal_ohm:.3f} Ohm is high (aging cells)")

    passed = len(errors) == 0
    max_off = max((abs(math.degrees(x)) for x in calib.joint_zero_offsets_rad), default=0.0)
    max_bl = max(calib.joint_backlash_deg, default=0.0)
    status = "PASS" if passed else "FAIL"
    summary = (
        f"[{status}] robot={calib.robot_id} ({calib.mode}) | "
        f"IMU bias=({math.degrees(calib.imu_roll_bias_rad):+.2f}°, {math.degrees(calib.imu_pitch_bias_rad):+.2f}°) | "
        f"max_offset={max_off:.2f}° | max_backlash={max_bl:.2f}° | "
        f"batt={calib.battery_v_oc:.2f}V ({calib.battery_r_internal_ohm:.3f}Ω) | "
        f"warnings={len(warnings)} errors={len(errors)}"
    )
    return CalibrationReport(passed=passed, warnings=warnings, errors=errors, summary=summary)


def run_sim_calibration(
    *,
    robot_id: str = "microduck_sim_twin",
    seed: int = 42,
    injected_imu_bias_deg: tuple[float, float] = (1.15, -0.85),
    injected_backlash_deg: float = 1.0,
    use_mujoco: bool = True,
) -> HardwareCalibration:
    """Run full excitation-trajectory calibration against the canonical 15-DOF MuJoCo BAM M6 plant.

    When `use_mujoco=True` (default) and MuJoCo is installed, executes real 50 Hz physical
    excitation trajectories (stationary IMU sampling, step/PRBS load-step, bidirectional
    triangle backlash sweep, and held-out multi-sine validation) on `MicroduckPlant` via
    `SystemIdentifier` without ever reading ground-truth plant parameters.
    """
    if use_mujoco:
        try:
            from microduck_brain.sim.plant import DomainRandomizationConfig, MicroduckPlant
            from microduck_brain.sysid.identifier import SystemIdentifier

            dr = DomainRandomizationConfig(
                backlash_deg=float(injected_backlash_deg),
                latency_ticks=1,
                battery_v_oc=8.15,
                battery_r_int=0.135,
                imu_roll_bias_rad=math.radians(injected_imu_bias_deg[0]),
                imu_pitch_bias_rad=math.radians(injected_imu_bias_deg[1]),
                sensor_noise_scale=0.35,
            )
            plant = MicroduckPlant(robot_variant="mouth_v1", dr_config=dr, seed=seed)
            try:
                rep = SystemIdentifier().run_on_plant(plant, seed=seed)
                cal = rep.calibration
                cal.robot_id = robot_id
                cal.mode = "sim_mujoco_sysid"
                return cal
            finally:
                plant.close()
        except ImportError:
            pass

    rng = np.random.default_rng(seed)
    n_dof = 15
    nominal_q = np.zeros(n_dof, dtype=np.float64)

    # 1. Simulate level-stand IMU gravity samples under known mounting bias + MEMS noise
    true_r = math.radians(injected_imu_bias_deg[0])
    true_p = math.radians(injected_imu_bias_deg[1])
    # Forward tilt: g_meas = R_x(+r) @ R_y(+p) @ [0, 0, -1]
    cp, sp = math.cos(true_p), math.sin(true_p)
    cr, sr = math.cos(true_r), math.sin(true_r)
    gx_p = -sp
    gz_p = -cp
    g_base = np.array([gx_p, -sr * gz_p, cr * gz_p], dtype=np.float64)
    grav_samples = g_base[None, :] + rng.normal(0.0, 0.0015, size=(60, 3))
    roll_bias, pitch_bias = estimate_imu_bias(grav_samples)

    # 2. Simulate static encoder zero-pose samples
    true_offsets = rng.uniform(-math.radians(2.2), math.radians(2.2), size=n_dof)
    qpos_samples = nominal_q[None, :] + true_offsets[None, :] + rng.normal(0.0, 0.0008, size=(50, n_dof))
    est_offsets = estimate_joint_offsets(qpos_samples, nominal_q)

    # 3. Simulate bidirectional ±8° sine sweep through gear backlash hysteresis
    t = np.linspace(0.0, 4.0 * math.pi, 200)
    cmd_wave = math.radians(8.0) * np.sin(t)
    cmd_seq = np.repeat(cmd_wave[:, None], n_dof, axis=1)
    true_bl_deg = np.clip(injected_backlash_deg + rng.normal(0.0, 0.12, size=n_dof), 0.25, 2.2)
    half_bl_rad = np.radians(true_bl_deg) * 0.5

    meas_seq = np.zeros_like(cmd_seq)
    for j in range(n_dof):
        hb = half_bl_rad[j]
        pos = cmd_seq[0, j]
        for k in range(len(t)):
            target = cmd_seq[k, j]
            if target - pos > hb:
                pos = target - hb
            elif target - pos < -hb:
                pos = target + hb
            meas_seq[k, j] = pos + rng.normal(0.0, 0.0005)
    est_bl_deg = estimate_joint_backlash(cmd_seq, meas_seq)

    # 4. Simulate 2S LiPo load-step currents (0.4 A idle -> 4.2 A high torque)
    currents = np.linspace(0.4, 4.2, 24)
    true_voc, true_r_int = 8.15, 0.135
    voltages = true_voc - true_r_int * currents + rng.normal(0.0, 0.008, size=len(currents))
    est_voc, est_r_int = estimate_battery_model(currents, voltages)

    return HardwareCalibration(
        robot_id=robot_id,
        dof_count=n_dof,
        joint_names=list(DEFAULT_JOINT_NAMES_15),
        imu_roll_bias_rad=roll_bias,
        imu_pitch_bias_rad=pitch_bias,
        joint_zero_offsets_rad=est_offsets.tolist(),
        joint_backlash_deg=est_bl_deg.tolist(),
        battery_v_oc=est_voc,
        battery_r_internal_ohm=est_r_int,
        brownout_cutoff_v=6.5,
        mode="sim",
    )


def run_live_calibration(
    *,
    endpoint: str = "/run/robotd.sock",
    robot_id: str = "microduck_physical",
    num_samples: int = 50,
    nominal_zero_qpos: Optional[Sequence[float]] = None,
    pose_mode: str = "stand_nominal",
) -> HardwareCalibration:
    """Collect live level-stand calibration samples from a physical Microduck via `PollenRobotdClient`.

    pose_mode:
      - ``stand_nominal`` (default): keeps standing hold enabled (NEVER calls enable(False) which would
        collapse an un-jigged biped!) and auto-detects whether joints.position is absolute vs relative.
      - ``bench_jig_zero``: robot is mechanically supported in a zero-pose bench jig; disables torque cleanly.
    """
    from .pollen_bridge import PollenRobotdClient
    from .sim.plant import DEFAULT_Q_MOUTH_V1

    if pose_mode not in ("stand_nominal", "bench_jig_zero"):
        raise ValueError(f"Unsupported pose_mode={pose_mode!r}; choose 'stand_nominal' or 'bench_jig_zero'")

    client = PollenRobotdClient(endpoint)
    if not client.connect():
        raise ConnectionError(f"Could not connect to Pollen robotd at {endpoint}")

    grav_list: list[np.ndarray] = []
    gyro_list: list[np.ndarray] = []
    qpos_list: list[np.ndarray] = []
    qvel_list: list[np.ndarray] = []
    curr_list: list[float] = []
    volt_list: list[float] = []

    try:
        if pose_mode == "bench_jig_zero":
            try:
                client.enable(False)
                time.sleep(0.15)
            except Exception:
                pass
        # Real Pollen robotd only streams `robot.state` after explicit `robot.subscribe`!
        client.subscribe_state(lambda _s: None, hz=50)
        wait_deadline = time.monotonic() + 2.5
        while not client.last_state and time.monotonic() < wait_deadline:
            time.sleep(0.02)
        if not client.last_state:
            raise TimeoutError(f"No robot.state telemetry received from Pollen robotd at {endpoint}")

        for _ in range(max(10, num_samples)):
            state = client.last_state or {}
            safety = state.get("safety", {}) if isinstance(state.get("safety"), dict) else {}
            imu = state.get("imu", {}) if isinstance(state.get("imu"), dict) else {}
            grav = safety.get("gravity") or imu.get("gravity") or [0.0, 0.0, -1.0]
            gyro = imu.get("gyro") or safety.get("gyro")
            joints = state.get("joints", {}) if isinstance(state.get("joints"), dict) else {}
            qpos = joints.get("position") or state.get("joint_positions") or [0.0] * 15
            qvel = joints.get("velocity") or state.get("joint_velocities")
            batt = state.get("battery", {}) if isinstance(state.get("battery"), dict) else {}

            grav_list.append(np.asarray(grav, dtype=np.float64)[:3])
            if gyro is not None and len(gyro) >= 3:
                gyro_list.append(np.asarray(gyro, dtype=np.float64)[:3])
            qpos_list.append(np.asarray(qpos, dtype=np.float64)[:15])
            if qvel is not None and len(qvel) >= 15:
                qvel_list.append(np.asarray(qvel, dtype=np.float64)[:15])
            bv = batt.get("volts", batt.get("voltage", state.get("battery_volts")))
            if bv is not None:
                volt_list.append(float(bv))
                curr_list.append(float(batt.get("current", 0.6)))
            time.sleep(0.02)
    finally:
        client.close()

    grav_arr = np.stack(grav_list, axis=0)
    qpos_arr = np.stack(qpos_list, axis=0)
    # Reject slumped or moving robot during calibration sampling!
    grav_var = float(np.max(np.var(grav_arr, axis=0)))
    if grav_var > 0.005:
        raise ValueError(
            f"Calibration rejected: IMU gravity variance {grav_var:.5f} > 0.005 (robot moved or slumped during sampling)."
        )
    if qvel_list:
        max_qvel = float(np.max(np.abs(np.stack(qvel_list, axis=0))))
        if max_qvel > 0.02:
            raise ValueError(
                f"Calibration rejected: joint velocity {max_qvel:.4f} rad/s > 0.02 rad/s (robot not stationary)."
            )

    n_dof = qpos_arr.shape[1]
    med_q = np.median(qpos_arr, axis=0)
    if nominal_zero_qpos is not None:
        nom = np.asarray(nominal_zero_qpos, dtype=np.float64)[:n_dof]
    elif pose_mode == "bench_jig_zero":
        nom = np.zeros(n_dof, dtype=np.float64)
    else:
        def_stand = DEFAULT_Q_MOUTH_V1[:n_dof]
        err_vs_stand = float(np.linalg.norm(med_q - def_stand))
        err_vs_zero = float(np.linalg.norm(med_q))
        nom = def_stand.copy() if err_vs_stand < err_vs_zero else np.zeros(n_dof, dtype=np.float64)

    roll_bias, pitch_bias = estimate_imu_bias(grav_arr)
    gyro_bias = np.mean(np.stack(gyro_list, axis=0), axis=0).tolist() if gyro_list else [0.0, 0.0, 0.0]
    offsets = estimate_joint_offsets(qpos_arr, nom)
    if len(volt_list) >= 2:
        v_oc, r_int = estimate_battery_model(np.asarray(curr_list), np.asarray(volt_list))
    else:
        v_oc, r_int = (volt_list[0] if volt_list else 8.0), 0.12

    return HardwareCalibration(
        robot_id=robot_id,
        dof_count=n_dof,
        joint_names=list(DEFAULT_JOINT_NAMES_15[:n_dof]),
        imu_roll_bias_rad=roll_bias,
        imu_pitch_bias_rad=pitch_bias,
        imu_gyro_bias_rad_s=[float(x) for x in gyro_bias],
        joint_zero_offsets_rad=offsets.tolist(),
        joint_backlash_deg=[0.0] * n_dof,
        battery_v_oc=v_oc,
        battery_r_internal_ohm=r_int,
        brownout_cutoff_v=6.5,
        mode=f"live:{pose_mode}",
    )


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="Microduck physical hardware calibration & validation CLI")
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--sim", action="store_true", help="Run calibration against the 15-DOF digital twin")
    mode.add_argument("--live", action="store_true", help="Run calibration live against physical Pollen robotd")
    mode.add_argument("--verify", type=Path, help="Verify an existing hardware_calibration.json against safety bounds")
    parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_CALIBRATION_PATH,
        help="Destination path for hardware_calibration.json (used with --sim / --live)",
    )
    parser.add_argument("--endpoint", type=str, default="/run/robotd.sock", help="Pollen robotd Unix socket or host:port")
    parser.add_argument("--robot-id", type=str, default="microduck_01", help="Identifier stored in calibration JSON")
    parser.add_argument(
        "--pose-mode",
        choices=("stand_nominal", "bench_jig_zero"),
        default="stand_nominal",
        help="Live calibration posture mode: stand_nominal (torque held upright) or bench_jig_zero (jigged torque off)",
    )
    args = parser.parse_args(argv)

    if args.verify is not None:
        calib = HardwareCalibration.load(args.verify)
        report = validate_calibration(calib)
        print(report.summary)
        for w in report.warnings:
            print(f"  WARN: {w}")
        for e in report.errors:
            print(f"  ERR : {e}")
        return 0 if report.passed else 1

    if args.sim:
        calib = run_sim_calibration(robot_id=args.robot_id)
    else:
        calib = run_live_calibration(endpoint=args.endpoint, robot_id=args.robot_id, pose_mode=args.pose_mode)

    report = validate_calibration(calib)
    saved_path = calib.save(args.output)
    print(report.summary)
    print(f"Saved calibration -> {saved_path}")
    for w in report.warnings:
        print(f"  WARN: {w}")
    for e in report.errors:
        print(f"  ERR : {e}")
    return 0 if report.passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
