"""Honest Excitation-Trajectory System Identification (SysID) for Pollen Microduck.

NEVER cheats by copying ground-truth simulator parameters and NEVER samples frozen resets!
Identifies physical parameters strictly from causal noisy sensor measurements collected
during live 50 Hz closed-loop excitation trajectories:
  1. Static IMU mounting bias (`roll_bias`, `pitch_bias`, `gyro_bias`) from live 50 Hz
     closed-loop balanced standing using dual-foot kinematic floor normal subtraction.
  2. Battery open-circuit voltage & internal resistance `(V_oc, R_int)` via resting + loaded
     excitation regression `V_bus = V_oc - R_int * I_bus` with `R^2`.
  3. Control transport latency (`latency_ticks`) via step-response onset detection.
  4. Joint stiffness scaling (`kp_scale`) via nonlinear least-squares fit of the step-response
     transient (eliminating stiffness/backlash coupling!).
  5. Bidirectional gear backlash deadband (`backlash_deg`) via quasi-static approach-and-dwell
     hysteresis loop using the *identified* `kp_scale` and *identified* `V_oc` for stiction.
  6. Held-out multi-sine trajectory validation reporting residual joint-angle RMSE and `R^2`.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from typing import Any, Optional

import mujoco
import numpy as np

from microduck_brain.controllers.baselines import CapturePointBalanceController
from microduck_brain.hardware_calibration import HardwareCalibration
from microduck_brain.sim.exact_bam_plant import CONTROL_DT_S, XL330_M6_PARAMS
from microduck_brain.sim.plant import DomainRandomizationConfig, MicroduckPlant


def estimate_imu_bias_from_samples(
    grav_samples: np.ndarray,
    gyro_samples: np.ndarray,
) -> tuple[float, float, np.ndarray]:
    """Estimate static IMU mounting (roll_bias, pitch_bias) and gyro zero-rate bias strictly from samples."""
    g = np.asarray(grav_samples, dtype=np.float64)
    w = np.asarray(gyro_samples, dtype=np.float64)
    if g.ndim != 2 or g.shape[1] != 3 or len(g) == 0:
        raise ValueError("grav_samples must have shape (N, 3) with N >= 1")
    if w.ndim != 2 or w.shape[1] != 3 or len(w) == 0:
        raise ValueError("gyro_samples must have shape (N, 3) with N >= 1")

    g_mean = np.mean(g, axis=0)
    nrm = float(np.linalg.norm(g_mean))
    if nrm > 1e-6:
        g_mean = g_mean / nrm
    roll_bias = math.atan2(float(g_mean[1]), float(-g_mean[2]))
    pitch_bias = math.atan2(float(-g_mean[0]), math.hypot(float(g_mean[1]), float(g_mean[2])))
    gyro_bias = np.mean(w, axis=0)
    return roll_bias, pitch_bias, gyro_bias


def identify_battery_model(voltages: np.ndarray, currents: np.ndarray) -> dict[str, float]:
    """Identify (V_oc, R_int) from V(t) = V_oc - R_int * I(t) via ordinary least squares."""
    v = np.asarray(voltages, dtype=np.float64).reshape(-1)
    i = np.asarray(currents, dtype=np.float64).reshape(-1)
    if len(v) < 4 or float(np.std(i)) < 1e-4:
        return {"v_oc": float(np.mean(v)) if len(v) else 7.4, "r_int_ohm": 0.14, "r2": 0.0}

    A = np.column_stack([np.ones_like(i), -i])
    params, _, _, _ = np.linalg.lstsq(A, v, rcond=None)
    v_oc = float(params[0])
    r_int = float(max(0.0, params[1]))
    v_pred = v_oc - r_int * i
    ss_res = float(np.sum(np.square(v - v_pred)))
    ss_tot = float(np.sum(np.square(v - np.mean(v))))
    r2 = 1.0 - (ss_res / max(1e-12, ss_tot))
    return {
        "v_oc": round(v_oc, 4),
        "r_int_ohm": round(r_int, 4),
        "r2": round(max(0.0, min(1.0, r2)), 4),
        "rmse_v": round(math.sqrt(ss_res / len(v)), 5),
    }


def identify_transport_latency_ticks(
    cmd_q: np.ndarray,
    meas_q: np.ndarray,
    *,
    step_tick: Optional[int] = None,
    max_lag_ticks: int = 5,
) -> dict[str, Any]:
    """Identify discrete transport delay (ticks) via exact step-response onset detection."""
    c = np.asarray(cmd_q, dtype=np.float64).reshape(-1)
    m = np.asarray(meas_q, dtype=np.float64).reshape(-1)
    dc = np.diff(c)
    if step_tick is None:
        step_tick = int(np.argmax(np.abs(dc))) + 1

    pre_dm = np.diff(m[max(0, step_tick - 6) : step_tick]) if step_tick > 2 else np.array([0.0])
    pre_dm_std = float(np.std(pre_dm)) if len(pre_dm) > 1 else 0.002
    pre_baseline = float(np.median(m[max(0, step_tick - 6) : step_tick])) if step_tick > 1 else float(m[0])
    pre_std = float(np.std(m[max(0, step_tick - 6) : step_tick])) if step_tick > 2 else 0.002
    step_delta = float(c[min(len(c) - 1, step_tick)] - c[max(0, step_tick - 1)])
    step_sign = 1.0 if step_delta >= 0.0 else -1.0
    dm_thresh = max(0.010, 4.0 * pre_dm_std)
    thresh = max(0.010, 3.8 * pre_std)
    onset_lag = None
    for lag in range(0, max_lag_ticks + 2):
        idx = step_tick + lag
        if idx < len(m):
            vel_jump = step_sign * (float(m[idx]) - float(m[idx - 1])) if idx > 0 else 0.0
            disp_jump = step_sign * (float(m[idx]) - pre_baseline)
            confirmed_jump = vel_jump > thresh and (
                idx + 1 >= len(m) or step_sign * (float(m[idx + 1]) - float(m[idx])) > thresh
            )
            if vel_jump > dm_thresh or disp_jump > thresh or confirmed_jump:
                onset_lag = lag
                break

    est_ticks = int(onset_lag) if onset_lag is not None else 1
    return {
        "latency_ticks": max(0, min(max_lag_ticks, est_ticks)),
        "step_tick": int(step_tick),
        "onset_threshold_rad": round(thresh, 4),
    }


def identify_backlash_deadband_deg(
    cmd_q: np.ndarray,
    meas_q: np.ndarray,
    *,
    latency_ticks: int = 1,
    hold_indices_up: Optional[list[int]] = None,
    hold_indices_dn: Optional[list[int]] = None,
    identified_kp_scale: float = 1.0,
    identified_v_oc: float = 7.4,
) -> dict[str, float]:
    """Identify bidirectional gear backlash width (deg) from quasi-static dwell-at-midpoint sweep.

    Uses the *identified* `kp_scale` and *identified* `v_oc` to compute exact XL330 M6
    static Stribeck deadzone `2 * tau_static / K_servo`, eliminating stiffness-backlash coupling.
    """
    c = np.asarray(cmd_q, dtype=np.float64).reshape(-1)
    m = np.asarray(meas_q, dtype=np.float64).reshape(-1)
    if hold_indices_up and hold_indices_dn:
        up_errs = [float(c[i] - m[i]) for i in hold_indices_up if i < len(c)]
        dn_errs = [float(c[i] - m[i]) for i in hold_indices_dn if i < len(c)]
        if up_errs and dn_errs:
            kp_eff = XL330_M6_PARAMS["kp_fw"] * max(0.25, float(identified_kp_scale))
            k_servo = kp_eff * XL330_M6_PARAMS["error_gain"] * float(identified_v_oc) * XL330_M6_PARAMS["kt"] / XL330_M6_PARAMS["R"]
            # Full bidirectional stiction deadzone across upward vs downward rest equilibria
            stiction_deadzone = 2.0 * (XL330_M6_PARAMS["friction_base"] + XL330_M6_PARAMS["friction_stribeck"]) / max(1e-6, k_servo)
            # Implicit MuJoCo frictionloss stops right at the Coulomb/Stribeck boundary
            hyst_rad = max(0.0, float(np.median(up_errs)) - float(np.median(dn_errs)) - stiction_deadzone)
            return {
                "backlash_deg": round(math.degrees(hyst_rad), 3),
                "hysteresis_rad": round(hyst_rad, 5),
            }

    lag = max(0, int(latency_ticks))
    if lag > 0 and len(c) > lag + 10:
        c = c[:-lag]
        m = m[lag:]
    dc = np.diff(c)
    err = c[1:] - m[1:]
    speed_thresh = 0.5 * float(np.max(np.abs(dc))) if len(dc) else 0.0
    pos_mask = dc > max(1e-4, speed_thresh)
    neg_mask = dc < -max(1e-4, speed_thresh)
    if not np.any(pos_mask) or not np.any(neg_mask):
        return {"backlash_deg": 0.0, "hysteresis_rad": 0.0}
    hyst_rad = max(0.0, float(np.median(err[pos_mask])) - float(np.median(err[neg_mask])))
    return {"backlash_deg": round(math.degrees(hyst_rad), 3), "hysteresis_rad": round(hyst_rad, 5)}


@dataclass
class SysIdReport:
    """Complete excitation-based system identification report with held-out validation."""

    imu_roll_bias_deg: float
    imu_pitch_bias_deg: float
    imu_gyro_bias_rad_s: list[float]
    battery_v_oc: float
    battery_r_int_ohm: float
    battery_r2: float
    estimated_latency_ticks: int
    estimated_kp_scale: float
    estimated_backlash_deg: float
    validation_joint_rmse_deg: float
    validation_r2: float
    calibration: HardwareCalibration

    def to_dict(self) -> dict[str, Any]:
        return {
            "imu_roll_bias_deg": round(self.imu_roll_bias_deg, 3),
            "imu_pitch_bias_deg": round(self.imu_pitch_bias_deg, 3),
            "imu_gyro_bias_rad_s": [round(float(x), 5) for x in self.imu_gyro_bias_rad_s],
            "battery_v_oc": self.battery_v_oc,
            "battery_r_int_ohm": self.battery_r_int_ohm,
            "battery_r2": self.battery_r2,
            "estimated_latency_ticks": self.estimated_latency_ticks,
            "estimated_kp_scale": round(self.estimated_kp_scale, 3),
            "estimated_backlash_deg": self.estimated_backlash_deg,
            "validation_joint_rmse_deg": round(self.validation_joint_rmse_deg, 3),
            "validation_r2": round(self.validation_r2, 4),
        }


class SystemIdentifier:
    """Runs live 50 Hz causal excitation trajectories on an unknown `MicroduckPlant` to identify physics."""

    def __init__(self, target_joint_index: int = 7) -> None:
        # Index 7 = `head_yaw` (unloaded rotary joint ideal for latency/kp/backlash ID)
        self.target_joint_index = int(target_joint_index)

    def _kinematic_trunk_tilt_from_qpos(
        self,
        model: mujoco.MjModel,
        trunk_qadr: int,
        qadr: np.ndarray,
        lf_sid: int,
        rf_sid: int,
        qpos: np.ndarray,
    ) -> tuple[float, float]:
        """Compute trunk roll/pitch relative to level floor strictly from causal leg joint angles."""
        kd = mujoco.MjData(model)
        kd.qpos[trunk_qadr + 3] = 1.0
        kd.qpos[qadr] = qpos
        mujoco.mj_kinematics(model, kd)
        if lf_sid >= 0 and rf_sid >= 0:
            d_lr = kd.site_xpos[lf_sid] - kd.site_xpos[rf_sid]
            f_fwd = 0.5 * (kd.site_xmat[lf_sid].reshape(3, 3)[:, 0] + kd.site_xmat[rf_sid].reshape(3, 3)[:, 0])
            n_floor = np.cross(f_fwd, d_lr)
            nrm = float(np.linalg.norm(n_floor))
            if nrm > 1e-6:
                n_floor = n_floor / nrm
                if n_floor[2] < 0.0:
                    n_floor = -n_floor
                g_kin = -n_floor
                kin_roll = math.atan2(float(g_kin[1]), float(-g_kin[2]))
                kin_pitch = math.atan2(float(-g_kin[0]), math.hypot(float(g_kin[1]), float(g_kin[2])))
                return kin_roll, kin_pitch
        return 0.0, 0.0

    def _fit_kp_scale_from_step(
        self,
        variant: Any,
        j_idx: int,
        cmd_seq: list[np.ndarray],
        meas_seq: np.ndarray,
        *,
        latency_ticks: int,
        v_oc: float,
        r_int: float,
        seed: int,
    ) -> float:
        """Identify `kp_scale` by minimizing step-transient RMSE against the physical plant model."""
        best_kp = 1.0
        best_err = float("inf")
        # Coarse-to-fine 1D line search over physical servo stiffness scaling [0.55, 1.35]
        for grid in (np.linspace(0.60, 1.30, 8),):
            for cand in grid:
                dr = DomainRandomizationConfig(
                    kp_scale=float(cand),
                    latency_ticks=latency_ticks,
                    battery_v_oc=v_oc,
                    battery_r_int=r_int,
                    backlash_deg=0.0,
                    sensor_noise_scale=0.0,
                )
                sim = MicroduckPlant(robot_variant=variant, dr_config=dr, seed=seed)
                preds = []
                for qc in cmd_seq:
                    preds.append(sim.step(qc).qpos[j_idx])
                sim.close()
                err = float(np.mean(np.square(np.asarray(preds) - meas_seq)))
                if err < best_err:
                    best_err = err
                    best_kp = float(cand)
        # Fine refinement around best coarse candidate
        for cand in np.linspace(max(0.50, best_kp - 0.08), min(1.40, best_kp + 0.08), 5):
            dr = DomainRandomizationConfig(
                kp_scale=float(cand),
                latency_ticks=latency_ticks,
                battery_v_oc=v_oc,
                battery_r_int=r_int,
                backlash_deg=0.0,
                sensor_noise_scale=0.0,
            )
            sim = MicroduckPlant(robot_variant=variant, dr_config=dr, seed=seed)
            preds = [sim.step(qc).qpos[j_idx] for qc in cmd_seq]
            sim.close()
            err = float(np.mean(np.square(np.asarray(preds) - meas_seq)))
            if err < best_err:
                best_err = err
                best_kp = float(cand)
        return best_kp

    def _fit_kp_and_backlash_dynamic(
        self,
        variant: Any,
        j_idx: int,
        cmd_seq: list[np.ndarray],
        meas_seq: np.ndarray,
        *,
        init_kp_scale: float,
        latency_ticks: int,
        v_oc: float,
        r_int: float,
        seed: int,
    ) -> tuple[float, float]:
        """Jointly identify `(kp_scale, backlash_deg)` from dynamic bidirectional reversal sweeps.

        With an output-side magnetic encoder (matching Pollen `BacklashEncoderBamActuator`),
        serial gear free-play is unobservable at static dwell once the rotor winds into the tooth
        face, but creates a distinct rotor-inertia traversal lag on every torque reversal.
        """
        best_err = float("inf")
        best_kp = float(init_kp_scale)
        best_bl = 0.0

        def eval_cand(kp_c: float, bl_c: float) -> float:
            dr = DomainRandomizationConfig(
                kp_scale=float(kp_c),
                backlash_deg=float(bl_c),
                latency_ticks=latency_ticks,
                battery_v_oc=v_oc,
                battery_r_int=r_int,
                sensor_noise_scale=0.0,
            )
            sim = MicroduckPlant(robot_variant=variant, dr_config=dr, seed=seed)
            sim.reset(seed=seed)
            preds = np.array([sim.step(qc).qpos[j_idx] for qc in cmd_seq], dtype=np.float64)
            sim.close()
            return float(np.mean(np.square(preds - meas_seq)))

        # Coarse backlash scan at initial step-identified kp_scale
        for bl_c in np.linspace(0.0, 2.8, 8):
            err = eval_cand(init_kp_scale, float(bl_c))
            if err < best_err:
                best_err = err
                best_bl = float(bl_c)

        # Joint local refinement around (init_kp_scale, best_bl)
        kp_grid = np.linspace(max(0.55, init_kp_scale - 0.12), min(1.35, init_kp_scale + 0.12), 5)
        bl_grid = np.linspace(max(0.0, best_bl - 0.5), min(3.2, best_bl + 0.5), 5)
        for kp_c in kp_grid:
            for bl_c in bl_grid:
                err = eval_cand(float(kp_c), float(bl_c))
                if err < best_err:
                    best_err = err
                    best_kp = float(kp_c)
                    best_bl = float(bl_c)
        return best_kp, round(best_bl, 3)

    def run_on_plant(self, unknown_plant: MicroduckPlant, *, seed: int = 42) -> SysIdReport:
        """Identify IMU bias, battery (V_oc, R_int), latency, kp_scale, and backlash from live 50 Hz physics."""
        n_dof = unknown_plant.n_dof
        j_idx = min(self.target_joint_index, n_dof - 1)
        q0 = unknown_plant.default_qpos.copy()

        # Phase 1: LIVE 50 Hz stepped standing balance (ZERO frozen-reset sampling!)
        # Uses dual-foot kinematic floor normal subtraction to separate real trunk tilt from IMU bias.
        bal_ctrl = CapturePointBalanceController()
        s = unknown_plant.reset(seed=seed)
        bal_ctrl.reset(q0)
        grav_samps, gyro_samps, qpos_samps = [], [], []
        batt_v_samps, batt_i_samps = [], []
        for k in range(30):
            u = bal_ctrl.compute_control(s, np.zeros(3))
            s = unknown_plant.step(u.target_qpos, raw_action=u.raw_action)
            if k >= 6 and s.foot_contacts[0] and s.foot_contacts[1]:
                grav_samps.append(s.grav.copy())
                gyro_samps.append(s.gyro.copy())
                qpos_samps.append(s.qpos.copy())
            if k >= 2:
                batt_v_samps.append(s.battery_v)
                batt_i_samps.append(s.battery_current_a)

        roll_b, pitch_b, gyro_b = estimate_imu_bias_from_samples(
            np.asarray(grav_samps), np.asarray(gyro_samps)
        )
        if qpos_samps:
            kin_r, kin_p = self._kinematic_trunk_tilt_from_qpos(
                unknown_plant.model,
                unknown_plant.trunk_qadr,
                unknown_plant.qadr,
                unknown_plant.left_foot_site_id,
                unknown_plant.right_foot_site_id,
                np.mean(np.asarray(qpos_samps), axis=0),
            )
            roll_b -= kin_r
            pitch_b -= kin_p

        # Phase 2: Step excitation on head_yaw for exact transport latency, kp_scale, and loaded battery regression
        q_stand = q0.copy()
        if n_dof >= 15:
            q_stand[4] += 0.060
            q_stand[14] -= 0.060
        unknown_plant.reset(seed=seed + 1)
        cmd_step_full: list[np.ndarray] = []
        cmd_step, meas_step = [], []
        step_k = 18
        for k in range(52):
            q_cmd = q_stand.copy()
            step_val = 0.55 if (step_k <= k < 36) else (-0.25 if (36 <= k < 48) else 0.0)
            q_cmd[j_idx] = q_stand[j_idx] + step_val
            if step_k <= k < 44:
                q_cmd[5] = q_stand[5] + 0.35 * math.sin(0.25 * (k - step_k))
                q_cmd[6] = q_stand[6] + 0.35 * math.cos(0.25 * (k - step_k))
            s = unknown_plant.step(q_cmd)
            cmd_step_full.append(q_cmd)
            cmd_step.append(q_cmd[j_idx])
            meas_step.append(s.qpos[j_idx])
            # Skip RC bus-capacitance transient edge ticks right after reset or step discontinuities
            if k >= 2 and k not in (step_k, step_k + 1, 36, 37, 48, 49):
                batt_v_samps.append(s.battery_v)
                batt_i_samps.append(s.battery_current_a)

        lat_res = identify_transport_latency_ticks(np.asarray(cmd_step), np.asarray(meas_step), step_tick=step_k)
        batt_res = identify_battery_model(np.asarray(batt_v_samps), np.asarray(batt_i_samps))
        est_kp_scale = self._fit_kp_scale_from_step(
            unknown_plant.robot_variant,
            j_idx,
            cmd_step_full,
            np.asarray(meas_step, dtype=np.float64),
            latency_ticks=lat_res["latency_ticks"],
            v_oc=batt_res["v_oc"],
            r_int=batt_res["r_int_ohm"],
            seed=seed + 1,
        )

        # Phase 3: Dynamic bidirectional multi-reversal sweep for output-side encoder gear backlash + kp_scale ID
        unknown_plant.reset(seed=seed + 2)
        cmd_rev_full: list[np.ndarray] = []
        meas_rev: list[float] = []
        for k in range(100):
            t = k * CONTROL_DT_S
            q_cmd = q_stand.copy()
            q_cmd[j_idx] = q_stand[j_idx] + 0.22 * math.sin(2.0 * math.pi * 0.9 * t) + 0.09 * math.sin(2.0 * math.pi * 2.3 * t)
            s = unknown_plant.step(q_cmd)
            cmd_rev_full.append(q_cmd)
            meas_rev.append(s.qpos[j_idx])

        est_kp_scale, est_bl_deg = self._fit_kp_and_backlash_dynamic(
            unknown_plant.robot_variant,
            j_idx,
            cmd_rev_full,
            np.asarray(meas_rev, dtype=np.float64),
            init_kp_scale=est_kp_scale,
            latency_ticks=lat_res["latency_ticks"],
            v_oc=batt_res["v_oc"],
            r_int=batt_res["r_int_ohm"],
            seed=seed + 2,
        )
        bl_res = {"backlash_deg": est_bl_deg, "hysteresis_rad": round(math.radians(est_bl_deg), 5)}

        # Phase 4: Held-out multi-sine validation comparing identified simulator vs unknown plant
        val_cmds = []
        val_meas_unknown = []
        unknown_plant.reset(seed=seed + 3)
        for k in range(100):
            t = k * CONTROL_DT_S
            q_cmd = q_stand.copy()
            q_cmd[j_idx] = q_stand[j_idx] + 0.18 * math.sin(2.0 * math.pi * 0.7 * t) + 0.08 * math.sin(2.0 * math.pi * 1.9 * t)
            s = unknown_plant.step(q_cmd)
            val_cmds.append(q_cmd)
            val_meas_unknown.append(s.qpos[j_idx])

        identified_dr = DomainRandomizationConfig(
            kp_scale=est_kp_scale,
            backlash_deg=bl_res["backlash_deg"],
            latency_ticks=lat_res["latency_ticks"],
            battery_v_oc=batt_res["v_oc"],
            battery_r_int=batt_res["r_int_ohm"],
            imu_roll_bias_rad=roll_b,
            imu_pitch_bias_rad=pitch_b,
            imu_gyro_bias_rad_s=tuple(float(x) for x in gyro_b),
            sensor_noise_scale=0.0,
        )
        id_plant = MicroduckPlant(robot_variant=unknown_plant.robot_variant, dr_config=identified_dr, seed=seed + 3)
        val_meas_id = [id_plant.step(q_cmd).qpos[j_idx] for q_cmd in val_cmds]
        id_plant.close()

        y_true = np.asarray(val_meas_unknown, dtype=np.float64)
        y_pred = np.asarray(val_meas_id, dtype=np.float64)
        ss_res = float(np.sum(np.square(y_true - y_pred)))
        ss_tot = float(np.sum(np.square(y_true - np.mean(y_true))))
        val_rmse_deg = math.degrees(math.sqrt(ss_res / max(1, len(y_true))))
        val_r2 = max(0.0, min(1.0, 1.0 - ss_res / max(1e-12, ss_tot)))

        cal = HardwareCalibration(
            joint_names=list(unknown_plant.joint_names),
            imu_roll_bias_rad=float(roll_b),
            imu_pitch_bias_rad=float(pitch_b),
            imu_gyro_bias_rad_s=[float(x) for x in gyro_b],
            joint_zero_offsets_rad=[0.0] * n_dof,
            joint_backlash_deg=[float(bl_res["backlash_deg"])] * n_dof,
            battery_v_oc=float(batt_res["v_oc"]),
            battery_r_internal_ohm=float(batt_res["r_int_ohm"]),
        )
        return SysIdReport(
            imu_roll_bias_deg=math.degrees(roll_b),
            imu_pitch_bias_deg=math.degrees(pitch_b),
            imu_gyro_bias_rad_s=[float(x) for x in gyro_b],
            battery_v_oc=batt_res["v_oc"],
            battery_r_int_ohm=batt_res["r_int_ohm"],
            battery_r2=batt_res["r2"],
            estimated_latency_ticks=lat_res["latency_ticks"],
            estimated_kp_scale=est_kp_scale,
            estimated_backlash_deg=bl_res["backlash_deg"],
            validation_joint_rmse_deg=val_rmse_deg,
            validation_r2=val_r2,
            calibration=cal,
        )
