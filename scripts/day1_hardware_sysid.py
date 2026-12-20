#!/usr/bin/env python3
"""Day-1 Real-Hardware System Identification & BAM M6 Calibration Utility.

Measures physical Pollen Microduck hardware dynamics before full locomotion bring-up and
compares them against the canonical BAM M6 simulation parameters (`XL330_M6_PARAMS` &
`DomainRandomizationConfig`):

  1. XL330 step response (63.2% rise time, overshoot, steady-state error, effective kp_scale)
  2. Bidirectional gear backlash deadband sweep (peak-to-peak free-play in degrees)
  3. Bus round-trip latency & control-loop jitter (RTT p50/p95/max, tick dt jitter, transport ticks)
  4. 2S LiPo battery open-circuit voltage & internal resistance sag (`V_oc`, `R_int`)
  5. Static IMU gravity roll/pitch mounting bias, gyro resting bias, and 1-sigma sensor noise

Modes:
  - Live hardware / HIL TCP bench test (robot MUST be suspended in bench harness for actuator sweeps):
      python scripts/day1_hardware_sysid.py --live --endpoint /run/robotd.sock --joint head_pitch
  - Offline analysis of recorded telemetry JSONL logs:
      python scripts/day1_hardware_sysid.py --from-log output/day1_telemetry.jsonl
  - Pre-arrival simulation self-test against canonical 50 Hz MuJoCo BAM M6 plant:
      python scripts/day1_hardware_sysid.py --sim-hil --out output/day1_sysid_sim_hil.json
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from microduck_brain.hardware_calibration import (
    DEFAULT_JOINT_NAMES_15,
    HardwareCalibration,
    validate_calibration,
)
from microduck_brain.pollen_bridge import PollenRobotdClient
from microduck_brain.sim.exact_bam_plant import CONTROL_DT_S, XL330_M6_PARAMS
from microduck_brain.sim.plant import (
    DEFAULT_Q_MOUTH_V1,
    MOUTH_V1_JOINT_NAMES,
    DomainRandomizationConfig,
    MicroduckPlant,
)

# Canonical single-axis head/neck joints safe to command via Pollen JSON-RPC `robot.head`
HEAD_JOINT_TO_ARG: dict[str, str] = {
    "neck_pitch": "neck_pitch",
    "head_pitch": "head_pitch",
    "head_yaw": "head_yaw",
    "head_roll": "head_roll",
}


def fit_step_response(
    t_s: Sequence[float],
    cmd_rad: Sequence[float],
    meas_rad: Sequence[float],
    *,
    nominal_tau_ms: float = 55.0,
) -> dict[str, Any]:
    """Identify step-response metrics (`tau_63_ms`, dead-time, overshoot, steady-state error, `kp_scale`)."""
    t = np.asarray(t_s, dtype=np.float64)
    u = np.asarray(cmd_rad, dtype=np.float64)
    y = np.asarray(meas_rad, dtype=np.float64)
    if t.size < 6:
        return {"valid": False, "reason": "fewer than 6 samples"}

    du = np.diff(u)
    step_idx = int(np.argmax(np.abs(du))) + 1
    step_amp = float(u[step_idx] - u[step_idx - 1])
    if abs(step_amp) < 1e-3:
        return {"valid": False, "reason": "no step transition detected in command"}

    y0 = float(np.mean(y[max(0, step_idx - 5) : step_idx]))
    tail_n = max(3, min(10, (t.size - step_idx) // 3))
    y_ss = float(np.mean(y[-tail_n:]))
    y_delta = y_ss - y0
    if abs(y_delta) < 1e-4:
        return {"valid": False, "reason": "joint did not respond to step command"}

    sign = 1.0 if step_amp > 0.0 else -1.0
    t_post = t[step_idx:] - t[step_idx]
    prog = (y[step_idx:] - y0) * sign
    target_delta = abs(y_delta)

    # Transport dead-time: linearly interpolated onset crossing (5% of steady-state excursion)
    dead_hits = np.where(prog >= 0.05 * target_delta)[0]
    if dead_hits.size:
        di = int(dead_hits[0])
        if di > 0 and prog[di] > prog[di - 1]:
            frac_d = (0.05 * target_delta - prog[di - 1]) / (prog[di] - prog[di - 1])
            dead_time_ms = float((t_post[di - 1] + frac_d * (t_post[di] - t_post[di - 1])) * 1000.0)
        else:
            dead_time_ms = float(t_post[di] * 1000.0)
    else:
        dead_time_ms = float("nan")

    # 63.2% rise time measured from command edge (subtracting dead-time gives actuator tau)
    rise_hits = np.where(prog >= 0.632 * target_delta)[0]
    if rise_hits.size:
        ri = int(rise_hits[0])
        if ri > 0 and prog[ri] > prog[ri - 1]:
            frac = (0.632 * target_delta - prog[ri - 1]) / (prog[ri] - prog[ri - 1])
            t63_total_ms = float((t_post[ri - 1] + frac * (t_post[ri] - t_post[ri - 1])) * 1000.0)
        else:
            t63_total_ms = float(t_post[ri] * 1000.0)
    else:
        t63_total_ms = float(t_post[-1] * 1000.0)

    tau_act_ms = max(8.0, t63_total_ms - (dead_time_ms if math.isfinite(dead_time_ms) else 0.0))
    peak_prog = float(np.max(prog))
    overshoot_pct = max(0.0, (peak_prog - target_delta) / max(target_delta, 1e-6) * 100.0)
    ss_err_rad = abs(abs(step_amp) - target_delta)

    # Settling time (last exit outside +/-5% band around y_ss)
    outside = np.where(np.abs(prog - target_delta) > 0.05 * target_delta)[0]
    if outside.size and int(outside[-1]) + 1 < t_post.size:
        settling_ms = float(t_post[int(outside[-1]) + 1] * 1000.0)
    elif outside.size:
        settling_ms = float(t_post[-1] * 1000.0)
    else:
        settling_ms = 0.0

    # First-order effective stiffness scale relative to canonical BAM M6 step time constant
    kp_scale_est = float(np.clip(nominal_tau_ms / max(tau_act_ms, 10.0), 0.50, 1.50))
    est_latency_ticks = int(np.clip(round((dead_time_ms if math.isfinite(dead_time_ms) else 20.0) / 20.0), 0, 3))

    return {
        "valid": True,
        "step_amp_rad": round(step_amp, 5),
        "steady_state_delta_rad": round(y_delta, 5),
        "steady_state_err_rad": round(ss_err_rad, 5),
        "dead_time_ms": round(dead_time_ms, 2) if math.isfinite(dead_time_ms) else None,
        "t63_total_ms": round(t63_total_ms, 2),
        "actuator_tau_63_ms": round(tau_act_ms, 2),
        "overshoot_pct": round(overshoot_pct, 2),
        "settling_5pct_ms": round(settling_ms, 2),
        "estimated_kp_scale": round(kp_scale_est, 4),
        "estimated_latency_ticks": est_latency_ticks,
    }


def estimate_backlash_deadband_deg(
    cmd_rad: Sequence[float],
    meas_rad: Sequence[float],
    *,
    min_cmd_vel_rad: float = 1e-4,
    stribeck_baseline_deg: float = 0.0,
) -> dict[str, Any]:
    """Estimate closed-loop hysteresis & excess backlash deadband (deg) from a quasi-static sweep.

    In a closed-loop XL330 position sweep, observed hysteresis equals
    `gear_backlash + 2 * tau_stribeck / K_eff`. Passing `stribeck_baseline_deg` (e.g. 2.7 deg
    for canonical XL330-M288-T Stribeck deadband) separates excess mechanical play from nominal
    Coulomb/Stribeck stiction. Both raw total hysteresis and baseline-adjusted excess backlash are
    reported explicitly.
    """
    u = np.asarray(cmd_rad, dtype=np.float64)
    y = np.asarray(meas_rad, dtype=np.float64)
    if u.size < 20:
        return {"valid": False, "reason": "fewer than 20 sweep samples"}

    du = np.gradient(u)
    u_lo, u_hi = float(np.min(u)), float(np.max(u))
    span = u_hi - u_lo
    if span < 0.04:
        return {"valid": False, "reason": f"sweep amplitude too small ({span:.4f} rad)"}

    # Evaluate only inside the central 60% of the command span to avoid turnaround transients
    band_lo = u_lo + 0.20 * span
    band_hi = u_hi - 0.20 * span
    in_band = (u >= band_lo) & (u <= band_hi)
    up_mask = in_band & (du > min_cmd_vel_rad)
    dn_mask = in_band & (du < -min_cmd_vel_rad)
    if int(np.sum(up_mask)) < 5 or int(np.sum(dn_mask)) < 5:
        return {"valid": False, "reason": "insufficient rising/falling interior samples"}

    # Fit linear trends on rising & falling branches over shared interior grid
    grid = np.linspace(band_lo, band_hi, 25)
    u_up, y_up = u[up_mask], y[up_mask]
    u_dn, y_dn = u[dn_mask], y[dn_mask]
    c_up = np.polyfit(u_up, y_up, 1)
    c_dn = np.polyfit(u_dn, y_dn, 1)
    y_up_g = np.polyval(c_up, grid)
    y_dn_g = np.polyval(c_dn, grid)

    # Hysteresis width: falling branch lags higher than rising branch
    hyst_rad = np.maximum(0.0, y_dn_g - y_up_g)
    med_deg = math.degrees(float(np.median(hyst_rad)))
    p90_deg = math.degrees(float(np.percentile(hyst_rad, 90)))
    excess_deg = max(0.0, med_deg - float(stribeck_baseline_deg))
    return {
        "valid": True,
        "samples_rising": int(np.sum(up_mask)),
        "samples_falling": int(np.sum(dn_mask)),
        "sweep_span_deg": round(math.degrees(span), 2),
        "total_hysteresis_deg_median": round(med_deg, 3),
        "total_hysteresis_deg_p90": round(p90_deg, 3),
        "stribeck_baseline_deg": round(float(stribeck_baseline_deg), 3),
        "backlash_deg_median": round(excess_deg, 3),
        "backlash_deg_p90": round(max(0.0, p90_deg - float(stribeck_baseline_deg)), 3),
        "rising_slope": round(float(c_up[0]), 4),
        "falling_slope": round(float(c_dn[0]), 4),
        "method_note": (
            "Closed-loop command-to-encoder sweep captures Stribeck stiction + gear deadband; "
            "verify pure mechanical horn/gearbox play with a manual torque-held rock test on Day 1."
        ),
    }


def fit_lipo_sag(
    volts: Sequence[float],
    currents_a: Sequence[float],
    *,
    min_current_span_a: float = 0.25,
) -> dict[str, Any]:
    """Regress 2S LiPo terminal voltage `V = V_oc - R_int * I` from discharge telemetry."""
    v = np.asarray(volts, dtype=np.float64)
    i = np.asarray(currents_a, dtype=np.float64)
    mask = np.isfinite(v) & np.isfinite(i) & (v > 4.0) & (v < 13.0) & (i >= 0.0)
    v, i = v[mask], i[mask]
    if v.size < 5:
        return {"valid": False, "reason": "insufficient valid (voltage, current) samples"}

    i_span = float(np.max(i) - np.min(i))
    v_min = float(np.min(v))
    v_max = float(np.max(v))
    v_mean = float(np.mean(v))
    if i_span < min_current_span_a:
        return {
            "valid": True,
            "r_int_identifiable": False,
            "reason": f"current span {i_span:.3f} A < {min_current_span_a:.2f} A; reporting resting voltage only",
            "samples": int(v.size),
            "v_oc_est": round(v_mean, 4),
            "r_internal_ohm_est": float(DomainRandomizationConfig().battery_r_int),
            "v_min_observed": round(v_min, 4),
            "v_max_observed": round(v_max, 4),
            "brownout_margin_v": round(v_min - 6.5, 4),
        }

    # OLS: V = a + b * I -> V_oc = a, R_int = -b
    slope, intercept = np.polyfit(i, v, 1)
    r_int = float(np.clip(-slope, 0.01, 1.20))
    v_pred = intercept + slope * i
    ss_res = float(np.sum((v - v_pred) ** 2))
    ss_tot = float(np.sum((v - np.mean(v)) ** 2))
    r2 = 1.0 - ss_res / max(ss_tot, 1e-12)
    return {
        "valid": True,
        "r_int_identifiable": True,
        "samples": int(v.size),
        "current_span_a": round(i_span, 4),
        "v_oc_est": round(float(intercept), 4),
        "r_internal_ohm_est": round(r_int, 5),
        "fit_r2": round(float(r2), 4),
        "v_min_observed": round(v_min, 4),
        "v_max_observed": round(v_max, 4),
        "brownout_margin_v": round(v_min - 6.5, 4),
    }


def estimate_imu_static_profile(
    grav_samples: Sequence[Sequence[float]],
    gyro_samples: Sequence[Sequence[float]],
) -> dict[str, Any]:
    """Identify static IMU roll/pitch mounting bias, gyro resting bias, and 1-sigma noise floors."""
    g_arr = np.asarray(grav_samples, dtype=np.float64).reshape(-1, 3)
    w_arr = np.asarray(gyro_samples, dtype=np.float64).reshape(-1, 3)
    if g_arr.shape[0] < 5:
        return {"valid": False, "reason": "fewer than 5 static IMU samples"}

    # Normalize each gravity vector to unit length before averaging
    norms = np.linalg.norm(g_arr, axis=1, keepdims=True)
    g_unit = g_arr / np.maximum(norms, 1e-9)
    g_mean = np.mean(g_unit, axis=0)
    g_mean = g_mean / max(float(np.linalg.norm(g_mean)), 1e-9)

    # Exact inverse of `HardwareCalibration.apply_to_gravity`:
    # Forward rotation of [0,0,-1] by (roll, pitch) yields gx = sin(pitch), gy = -sin(roll)*cos(pitch), gz = -cos(roll)*cos(pitch)
    roll_bias_rad = math.atan2(float(g_mean[1]), float(-g_mean[2]))
    pitch_bias_rad = math.atan2(float(-g_mean[0]), math.hypot(float(g_mean[1]), float(g_mean[2])))
    # Verify sign via HardwareCalibration.apply_to_gravity round-trip and pick exact nulling sign
    best_pair = (roll_bias_rad, pitch_bias_rad)
    best_res = float("inf")
    for sr in (-1.0, 1.0):
        for sp in (-1.0, 1.0):
            cand = HardwareCalibration(imu_roll_bias_rad=sr * abs(roll_bias_rad), imu_pitch_bias_rad=sp * abs(pitch_bias_rad))
            corr = cand.apply_to_gravity(g_mean)
            err = float(np.linalg.norm(corr - np.array([0.0, 0.0, -1.0])))
            if err < best_res:
                best_res = err
                best_pair = (cand.imu_roll_bias_rad, cand.imu_pitch_bias_rad)

    roll_bias_rad, pitch_bias_rad = best_pair
    gyro_bias = np.mean(w_arr, axis=0) if w_arr.shape[0] >= 5 else np.zeros(3, dtype=np.float64)
    gyro_std = np.std(w_arr, axis=0) if w_arr.shape[0] >= 5 else np.zeros(3, dtype=np.float64)
    grav_std = np.std(g_unit, axis=0)
    return {
        "valid": True,
        "samples": int(g_arr.shape[0]),
        "imu_roll_bias_rad": round(float(roll_bias_rad), 6),
        "imu_pitch_bias_rad": round(float(pitch_bias_rad), 6),
        "imu_roll_bias_deg": round(math.degrees(roll_bias_rad), 3),
        "imu_pitch_bias_deg": round(math.degrees(pitch_bias_rad), 3),
        "imu_gyro_bias_rad_s": [round(float(x), 6) for x in gyro_bias],
        "gyro_noise_std_rad_s": round(float(np.mean(gyro_std)), 5),
        "gravity_noise_std": round(float(np.mean(grav_std)), 5),
        "post_calibration_gravity_err": round(float(best_res), 6),
    }


def summarize_bus_timing(rtt_ms: Sequence[float], sample_dt_ms: Sequence[float]) -> dict[str, Any]:
    """Summarize JSON-RPC / Dynamixel bus RTT and 50 Hz telemetry period jitter."""
    r = np.asarray(rtt_ms, dtype=np.float64)
    dt = np.asarray(sample_dt_ms, dtype=np.float64)
    dt = dt[(dt > 0.5) & (dt < 500.0)]
    out: dict[str, Any] = {"valid": bool(r.size > 0 or dt.size > 0)}
    if r.size > 0:
        out.update({
            "rtt_samples": int(r.size),
            "rtt_p50_ms": round(float(np.percentile(r, 50)), 3),
            "rtt_p95_ms": round(float(np.percentile(r, 95)), 3),
            "rtt_max_ms": round(float(np.max(r)), 3),
        })
    if dt.size > 0:
        jitter = np.abs(dt - 20.0)
        out.update({
            "dt_samples": int(dt.size),
            "dt_p50_ms": round(float(np.percentile(dt, 50)), 3),
            "dt_p95_ms": round(float(np.percentile(dt, 95)), 3),
            "dt_jitter_p95_ms": round(float(np.percentile(jitter, 95)), 3),
            "estimated_rate_hz": round(1000.0 / max(float(np.median(dt)), 1e-3), 2),
        })
    return out


def build_bam_m6_diff(
    *,
    step_res: dict[str, Any],
    backlash_res: dict[str, Any],
    bus_res: dict[str, Any],
    lipo_res: dict[str, Any],
    imu_res: dict[str, Any],
) -> dict[str, Any]:
    """Build a direct parameter diff against canonical BAM M6 `DomainRandomizationConfig`."""
    canon = DomainRandomizationConfig()
    rec_kp = float(step_res.get("estimated_kp_scale", 1.0)) if step_res.get("valid") else 1.0
    rec_bl = float(backlash_res.get("backlash_deg_median", 0.0)) if backlash_res.get("valid") else 0.0
    rec_lat = int(step_res.get("estimated_latency_ticks", canon.latency_ticks)) if step_res.get("valid") else canon.latency_ticks
    rec_voc = float(lipo_res.get("v_oc_est", canon.battery_v_oc)) if lipo_res.get("valid") else canon.battery_v_oc
    rec_rint = float(lipo_res.get("r_internal_ohm_est", canon.battery_r_int)) if lipo_res.get("valid") else canon.battery_r_int
    rec_roll = float(imu_res.get("imu_roll_bias_rad", 0.0)) if imu_res.get("valid") else 0.0
    rec_pitch = float(imu_res.get("imu_pitch_bias_rad", 0.0)) if imu_res.get("valid") else 0.0
    rec_gyro_bias = list(imu_res.get("imu_gyro_bias_rad_s", [0.0, 0.0, 0.0])) if imu_res.get("valid") else [0.0, 0.0, 0.0]

    warnings: list[str] = []
    if rec_bl > 2.5:
        warnings.append(f"Measured gear backlash {rec_bl:.2f} deg exceeds 2.5 deg stress envelope — inspect servo horn & gearbox.")
    if rec_lat >= 3:
        warnings.append(f"Estimated transport latency {rec_lat} ticks (>= 60 ms) degrades bipedal stability — inspect USB/UART latency_timer.")
    if lipo_res.get("valid") and float(lipo_res.get("v_min_observed", 7.4)) < 6.8:
        warnings.append(f"Observed battery minimum {lipo_res['v_min_observed']:.2f} V < 6.8 V — charge or replace 2S LiPo before walking.")
    if imu_res.get("valid") and max(abs(float(imu_res.get("imu_roll_bias_deg", 0.0))), abs(float(imu_res.get("imu_pitch_bias_deg", 0.0)))) > 6.0:
        warnings.append("Static IMU tilt bias exceeds 6 deg — inspect IMU mounting before calibrating.")

    return {
        "canonical_bam_m6_baseline": {
            "kt_nm_per_a": round(float(XL330_M6_PARAMS["kt"]), 5),
            "resistance_ohm": round(float(XL330_M6_PARAMS["R"]), 4),
            "kp_fw": float(XL330_M6_PARAMS["kp_fw"]),
            "kp_scale": canon.kp_scale,
            "backlash_deg": canon.backlash_deg,
            "latency_ticks": canon.latency_ticks,
            "battery_v_oc": canon.battery_v_oc,
            "battery_r_int": canon.battery_r_int,
        },
        "recommended_dr_calibration": {
            "kp_scale": round(rec_kp, 4),
            "backlash_deg": round(rec_bl, 3),
            "latency_ticks": int(rec_lat),
            "battery_v_oc": round(rec_voc, 4),
            "battery_r_int": round(rec_rint, 5),
            "imu_roll_bias_rad": round(rec_roll, 6),
            "imu_pitch_bias_rad": round(rec_pitch, 6),
            "imu_gyro_bias_rad_s": rec_gyro_bias,
            "gyro_noise_rad_s": float(imu_res.get("gyro_noise_std_rad_s", canon.gyro_noise_rad_s)) if imu_res.get("valid") else canon.gyro_noise_rad_s,
            "gravity_noise": float(imu_res.get("gravity_noise_std", canon.gravity_noise)) if imu_res.get("valid") else canon.gravity_noise,
        },
        "bus_summary": bus_res,
        "warnings": warnings,
    }


def run_sim_hil_sysid(
    *,
    joint_name: str = "head_pitch",
    backlash_deg: float = 1.6,
    latency_ticks: int = 1,
    kp_scale: float = 0.92,
    imu_roll_bias_deg: float = 1.8,
    imu_pitch_bias_deg: float = -1.2,
    battery_v_oc: float = 7.75,
    battery_r_int: float = 0.18,
    seed: int = 42,
) -> dict[str, Any]:
    """Run all 5 Day-1 System ID tests in-process against the canonical 50 Hz BAM M6 `MicroduckPlant`."""
    j_idx = MOUTH_V1_JOINT_NAMES.index(joint_name)
    dr = DomainRandomizationConfig(
        kp_scale=kp_scale,
        backlash_deg=backlash_deg,
        latency_ticks=latency_ticks,
        battery_v_oc=battery_v_oc,
        battery_r_int=battery_r_int,
        imu_roll_bias_rad=math.radians(imu_roll_bias_deg),
        imu_pitch_bias_rad=math.radians(imu_pitch_bias_deg),
        imu_gyro_bias_rad_s=(0.012, -0.008, 0.005),
        sensor_noise_scale=0.15,
    )
    plant = MicroduckPlant(robot_variant="mouth_v1", dr_config=dr, seed=seed)
    pkt = plant.reset(seed=seed, dr_config=dr)

    # 1. Static IMU + resting voltage samples (60 ticks = 1.2 s) in a level bench harness
    #    (holds trunk level at z=0.26 m while keeping full BAM M6 actuator, backlash, latency,
    #    IMU bias/noise, and 2S LiPo sag physics active — matching physical Day-1 bench-hang fixture!)
    grav_s, gyro_s, volts_s, curr_s, dt_ms_s = [], [], [], [], []
    base_tgt = DEFAULT_Q_MOUTH_V1.copy()

    def _step_bench_harness(tgt_q: np.ndarray) -> Any:
        plant.data.qpos[plant.trunk_qadr : plant.trunk_qadr + 3] = [0.0, 0.0, 0.26]
        plant.data.qpos[plant.trunk_qadr + 3 : plant.trunk_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        plant.data.qvel[plant.trunk_dadr : plant.trunk_dadr + 6] = 0.0
        return plant.step(tgt_q)

    for _ in range(60):
        t0 = time.perf_counter()
        pkt = _step_bench_harness(base_tgt)
        dt_ms_s.append(20.0 + (time.perf_counter() - t0) * 100.0)
        grav_s.append(pkt.grav.tolist())
        gyro_s.append(pkt.gyro.tolist())
        volts_s.append(float(pkt.battery_v))
        curr_s.append(float(pkt.battery_current_a))

    # 2. Step response on target joint (+0.14 rad step held for 40 ticks)
    t_step, u_step, y_step = [], [], []
    for k in range(50):
        tgt = base_tgt.copy()
        cmd_off = 0.14 if k >= 10 else 0.0
        tgt[j_idx] += cmd_off
        pkt = _step_bench_harness(tgt)
        t_step.append(k * CONTROL_DT_S)
        u_step.append(float(tgt[j_idx]))
        y_step.append(float(pkt.qpos[j_idx]))
        volts_s.append(float(pkt.battery_v))
        curr_s.append(float(pkt.battery_current_a))

    # 3. Settled quasi-static staircase backlash sweep (0 -> +0.16 -> -0.16 -> +0.16).
    #    Dwelling 8 ticks (160 ms) at each point eliminates transport-delay and viscous-damping lag,
    #    isolating true static gear backlash + Stribeck deadband cleanly.
    waypoints = np.concatenate([
        np.linspace(0.0, 0.16, 9),
        np.linspace(0.14, -0.16, 16),
        np.linspace(-0.14, 0.16, 16),
    ])
    u_sw, y_sw = [], []
    for off in waypoints:
        tgt = base_tgt.copy()
        tgt[j_idx] += float(off)
        for _ in range(8):
            pkt = _step_bench_harness(tgt)
            volts_s.append(float(pkt.battery_v))
            curr_s.append(float(pkt.battery_current_a))
        u_sw.append(float(tgt[j_idx]))
        y_sw.append(float(pkt.qpos[j_idx]))

    # 4. Synthetic loaded current excitation (gentle leg knee crouch + return) so LiPo R_int is observable
    for k in range(40):
        tgt = base_tgt.copy()
        phase = math.sin(2.0 * math.pi * k / 20.0)
        tgt[2] -= 0.10 * phase
        tgt[3] += 0.20 * phase
        tgt[12] += 0.10 * phase
        tgt[13] -= 0.20 * phase
        pkt = _step_bench_harness(tgt)
        volts_s.append(float(pkt.battery_v))
        curr_s.append(float(pkt.battery_current_a))

    step_res = fit_step_response(t_step, u_step, y_step)
    backlash_res = estimate_backlash_deadband_deg(u_sw, y_sw, stribeck_baseline_deg=2.7)
    lipo_res = fit_lipo_sag(volts_s, curr_s)
    imu_res = estimate_imu_static_profile(grav_s, gyro_s)
    bus_res = summarize_bus_timing([1.2, 1.4, 1.5, 1.3, 1.6], dt_ms_s)
    diff = build_bam_m6_diff(
        step_res=step_res,
        backlash_res=backlash_res,
        bus_res=bus_res,
        lipo_res=lipo_res,
        imu_res=imu_res,
    )
    return {
        "schema": "microduck-day1-sysid-v1",
        "mode": "sim_hil",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "tested_joint": joint_name,
        "sim_ground_truth": {
            "kp_scale": kp_scale,
            "backlash_deg": backlash_deg,
            "latency_ticks": latency_ticks,
            "imu_roll_bias_deg": imu_roll_bias_deg,
            "imu_pitch_bias_deg": imu_pitch_bias_deg,
            "battery_v_oc": battery_v_oc,
            "battery_r_int": battery_r_int,
        },
        "step_response": step_res,
        "backlash": backlash_res,
        "lipo_sag": lipo_res,
        "imu_static": imu_res,
        "bus_timing": bus_res,
        "bam_m6_diff": diff,
    }


def _extract_state_fields(state: dict[str, Any]) -> tuple[list[float], list[float], list[float], float, float]:
    safety = state.get("safety") or {}
    imu = state.get("imu") or {}
    grav = imu.get("gravity") or safety.get("gravity") or [0.0, 0.0, -1.0]
    gyro = imu.get("gyro") or safety.get("gyro") or [0.0, 0.0, 0.0]
    joints = state.get("joints") or {}
    qpos = joints.get("absolute_position") or joints.get("position") or state.get("joint_positions") or [0.0] * 15
    bat = state.get("battery")
    if isinstance(bat, dict):
        volts = float(bat.get("volts", bat.get("voltage", 0.0)))
        curr = float(bat.get("current", 0.0))
    else:
        volts = float(state.get("battery_volts", 0.0))
        curr = float(state.get("battery_current_a", 0.0))
    return [float(x) for x in grav[:3]], [float(x) for x in gyro[:3]], [float(x) for x in qpos[:15]], volts, curr


def run_live_sysid(
    endpoint: str,
    *,
    joint_name: str = "head_pitch",
    static_samples: int = 40,
    rtt_probes: int = 20,
    run_actuator_sweeps: bool = True,
) -> dict[str, Any]:
    """Run live Day-1 System ID over Pollen JSON-RPC (`robotd` AF_UNIX or TCP)."""
    if joint_name not in HEAD_JOINT_TO_ARG:
        raise ValueError(f"Live JSON-RPC sweep supports safe head joints {sorted(HEAD_JOINT_TO_ARG)}, got {joint_name!r}")
    j_idx = MOUTH_V1_JOINT_NAMES.index(joint_name)

    client = PollenRobotdClient(endpoint=endpoint)
    if not client.connect(timeout=3.0):
        raise ConnectionError(f"Could not connect to Pollen robotd at {endpoint!r}")

    grav_s: list[list[float]] = []
    gyro_s: list[list[float]] = []
    volts_s: list[float] = []
    curr_s: list[float] = []
    dt_ms_s: list[float] = []
    rtt_ms_s: list[float] = []
    last_rx_t: list[float] = []

    def on_state(st: dict[str, Any]) -> None:
        now = time.perf_counter()
        if last_rx_t:
            dt_ms_s.append((now - last_rx_t[0]) * 1000.0)
        last_rx_t[:] = [now]

    try:
        client.subscribe_state(on_state)
        # 1. Measure JSON-RPC round-trip latency
        for _ in range(rtt_probes):
            t0 = time.perf_counter()
            client.get_mode()
            rtt_ms_s.append((time.perf_counter() - t0) * 1000.0)

        # 2. Static IMU & resting battery baseline (place robot stationary with gains off if possible)
        client.enable(False)
        time.sleep(0.15)
        t_wait = time.perf_counter()
        while len(grav_s) < static_samples and (time.perf_counter() - t_wait) < 6.0:
            if client.last_state:
                g, w, _, v, c = _extract_state_fields(client.last_state)
                grav_s.append(g)
                gyro_s.append(w)
                volts_s.append(v)
                curr_s.append(c)
            time.sleep(0.025)

        step_res: dict[str, Any] = {"valid": False, "reason": "skipped (--no-actuate)"}
        backlash_res: dict[str, Any] = {"valid": False, "reason": "skipped (--no-actuate)"}

        if run_actuator_sweeps:
            client.enable(True)
            time.sleep(0.15)
            head_arg = HEAD_JOINT_TO_ARG[joint_name]

            # 3. Gentle step response on safe head joint (+0.12 rad)
            t_step, u_step, y_step = [], [], []
            t_s0 = time.perf_counter()
            for k in range(36):
                cmd_off = 0.12 if k >= 8 else 0.0
                client.head(**{head_arg: cmd_off})
                time.sleep(0.025)
                if client.last_state:
                    _, _, q, v, c = _extract_state_fields(client.last_state)
                    t_step.append(time.perf_counter() - t_s0)
                    u_step.append(float(DEFAULT_Q_MOUTH_V1[j_idx] + cmd_off))
                    y_step.append(float(q[j_idx]))
                    volts_s.append(v)
                    curr_s.append(c)

            # 4. Settled quasi-static bidirectional staircase sweep for backlash (dwell eliminates lag)
            waypoints = np.concatenate([
                np.linspace(0.0, 0.14, 8),
                np.linspace(0.12, -0.14, 14),
                np.linspace(-0.12, 0.14, 14),
            ])
            u_sw, y_sw = [], []
            for off in waypoints:
                client.head(**{head_arg: float(off)})
                time.sleep(0.14)
                if client.last_state:
                    _, _, q, v, c = _extract_state_fields(client.last_state)
                    u_sw.append(float(DEFAULT_Q_MOUTH_V1[j_idx] + float(off)))
                    y_sw.append(float(q[j_idx]))
                    volts_s.append(v)
                    curr_s.append(c)
            client.head(**{head_arg: 0.0})
            step_res = fit_step_response(t_step, u_step, y_step)
            backlash_res = estimate_backlash_deadband_deg(u_sw, y_sw, stribeck_baseline_deg=2.7)
    finally:
        try:
            client.stop()
        except Exception:
            pass
        client.close()

    lipo_res = fit_lipo_sag(volts_s, curr_s)
    imu_res = estimate_imu_static_profile(grav_s, gyro_s)
    bus_res = summarize_bus_timing(rtt_ms_s, dt_ms_s)
    diff = build_bam_m6_diff(
        step_res=step_res,
        backlash_res=backlash_res,
        bus_res=bus_res,
        lipo_res=lipo_res,
        imu_res=imu_res,
    )
    return {
        "schema": "microduck-day1-sysid-v1",
        "mode": "live",
        "endpoint": endpoint,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "tested_joint": joint_name,
        "step_response": step_res,
        "backlash": backlash_res,
        "lipo_sag": lipo_res,
        "imu_static": imu_res,
        "bus_timing": bus_res,
        "bam_m6_diff": diff,
    }


def run_from_jsonl_log(log_path: Path, *, joint_name: str = "head_pitch") -> dict[str, Any]:
    """Identify IMU bias/noise, bus jitter, LiPo sag, step response & backlash from a Day-1 JSONL log."""
    j_idx = MOUTH_V1_JOINT_NAMES.index(joint_name)
    rows = [json.loads(ln) for ln in log_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    t_s = [float(r.get("t_s", i * CONTROL_DT_S)) for i, r in enumerate(rows)]
    dt_ms = [float((t_s[i] - t_s[i - 1]) * 1000.0) for i in range(1, len(t_s))]
    grav_s = [r["gravity"] for r in rows if "gravity" in r]
    gyro_s = [r["gyro"] for r in rows if "gyro" in r]
    volts_s = [float(r["battery_v"]) for r in rows if "battery_v" in r]
    curr_s = [float(r.get("battery_current_a", 0.0)) for r in rows if "battery_v" in r]
    rtt_s = [float(r["rtt_ms"]) for r in rows if "rtt_ms" in r]

    step_rows = [r for r in rows if r.get("phase") == "step"] or rows
    sweep_rows = [r for r in rows if r.get("phase") == "backlash"] or rows
    u_step = [float(r["cmd_qpos"][j_idx]) for r in step_rows if "cmd_qpos" in r and "qpos" in r]
    y_step = [float(r["qpos"][j_idx]) for r in step_rows if "cmd_qpos" in r and "qpos" in r]
    t_step = [float(r.get("t_s", i * CONTROL_DT_S)) for i, r in enumerate(step_rows) if "cmd_qpos" in r and "qpos" in r]
    u_sw = [float(r["cmd_qpos"][j_idx]) for r in sweep_rows if "cmd_qpos" in r and "qpos" in r]
    y_sw = [float(r["qpos"][j_idx]) for r in sweep_rows if "cmd_qpos" in r and "qpos" in r]

    step_res = fit_step_response(t_step, u_step, y_step)
    backlash_res = estimate_backlash_deadband_deg(u_sw, y_sw, stribeck_baseline_deg=2.7)
    lipo_res = fit_lipo_sag(volts_s, curr_s)
    imu_res = estimate_imu_static_profile(grav_s, gyro_s)
    bus_res = summarize_bus_timing(rtt_s, dt_ms)
    diff = build_bam_m6_diff(
        step_res=step_res,
        backlash_res=backlash_res,
        bus_res=bus_res,
        lipo_res=lipo_res,
        imu_res=imu_res,
    )
    return {
        "schema": "microduck-day1-sysid-v1",
        "mode": "from_log",
        "log_path": str(log_path),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "tested_joint": joint_name,
        "step_response": step_res,
        "backlash": backlash_res,
        "lipo_sag": lipo_res,
        "imu_static": imu_res,
        "bus_timing": bus_res,
        "bam_m6_diff": diff,
    }


def write_calibration_from_sysid(report: dict[str, Any], out_path: Path, *, robot_id: str = "microduck_day1") -> HardwareCalibration:
    """Convert a Day-1 System ID report into a validated `HardwareCalibration` JSON for Python & C++20 `robotd`."""
    rec = report["bam_m6_diff"]["recommended_dr_calibration"]
    bl_deg = float(rec.get("backlash_deg", 0.0))
    tested_joint = str(report.get("tested_joint", ""))
    per_joint_bl = [0.0] * 15
    if tested_joint in DEFAULT_JOINT_NAMES_15:
        per_joint_bl[DEFAULT_JOINT_NAMES_15.index(tested_joint)] = round(bl_deg, 4)
    cal = HardwareCalibration(
        robot_id=robot_id,
        dof_count=15,
        joint_names=list(DEFAULT_JOINT_NAMES_15),
        imu_roll_bias_rad=float(rec.get("imu_roll_bias_rad", 0.0)),
        imu_pitch_bias_rad=float(rec.get("imu_pitch_bias_rad", 0.0)),
        imu_gyro_bias_rad_s=[float(x) for x in rec.get("imu_gyro_bias_rad_s", [0.0, 0.0, 0.0])],
        joint_zero_offsets_rad=[0.0] * 15,
        joint_backlash_deg=per_joint_bl,
        battery_v_oc=float(rec.get("battery_v_oc", 7.4)),
        battery_r_internal_ohm=float(rec.get("battery_r_int", 0.14)),
        brownout_cutoff_v=6.5,
        mode=str(report.get("mode", "day1_sysid")),
    )
    val = validate_calibration(cal)
    if not val.passed:
        raise ValueError(f"Generated calibration failed safety validation: {val.errors}")
    cal.save(out_path)
    return cal


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Day-1 Real-Hardware System ID & BAM M6 Calibration Utility")
    mode_grp = ap.add_mutually_exclusive_group(required=True)
    mode_grp.add_argument("--sim-hil", action="store_true", help="Run against canonical 50 Hz BAM M6 MuJoCo plant")
    mode_grp.add_argument("--live", action="store_true", help="Run live bench-hung sysid over Pollen robotd JSON-RPC")
    mode_grp.add_argument("--from-log", type=Path, help="Analyze recorded Day-1 JSONL telemetry log")
    ap.add_argument("--endpoint", default="/run/robotd.sock", help="Pollen robotd Unix socket or host:port")
    ap.add_argument("--joint", default="head_pitch", choices=MOUTH_V1_JOINT_NAMES, help="Joint for step/backlash sweep")
    ap.add_argument("--no-actuate", action="store_true", help="In --live mode, skip joint sweeps (IMU + bus + LiPo only)")
    ap.add_argument("--out", type=Path, default=Path("output/day1_sysid_report.json"), help="Output report JSON path")
    ap.add_argument("--write-calibration", type=Path, default=None, help="Optional HardwareCalibration JSON output")
    ap.add_argument("--robot-id", default="microduck_day1", help="Robot ID stored in calibration JSON")
    args = ap.parse_args(argv)

    if args.sim_hil:
        report = run_sim_hil_sysid(joint_name=args.joint)
    elif args.live:
        report = run_live_sysid(
            args.endpoint,
            joint_name=args.joint,
            run_actuator_sweeps=not args.no_actuate,
        )
    else:
        report = run_from_jsonl_log(args.from_log, joint_name=args.joint)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    if args.write_calibration is not None:
        write_calibration_from_sysid(report, args.write_calibration, robot_id=args.robot_id)

    print(json.dumps(report["bam_m6_diff"], indent=2))
    print(f"\nWrote Day-1 System ID report -> {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
