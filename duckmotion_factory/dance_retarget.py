"""Self-Contained Kinematic + Spacetime B-Spline Human-to-Microduck Retargeter.

Provides the exact `dance_retarget` interface consumed by `bvh_batch_retarget.py`,
`video_to_duck.py`, `colab_5k_ingest.py`, `colab_expressive_bank.py`, and
`UniversalDuckMotionPlayer.retarget_bvh_zero_shot`:
  - Semantic landmark mapping from canonical Z-up human poses (`Hips`, `Chest`, `Head`,
    `UpperLeg_L/R`, `Foot_L/R`, `Toes_L/R`) onto the 14-DOF armless Microduck biped.
  - Contact-aware damped least-squares MuJoCo Jacobian IK per frame.
  - Optional (default-on) Gleicher-style global spacetime cubic B-spline displacement
    refinement via `spacetime_retarget_optimizer.optimize_clip_spacetime_bspline` to
    eliminate stance-switch root teleports, foot skating, CoM/ZMP excursions, and
    XL330 slew-rate violations right at the retargeting front end.
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Sequence

import mujoco
import numpy as np
from scipy.signal import butter, filtfilt

from duckmotion_factory.bank_physics_filter import JOINT_LOWER_14, JOINT_UPPER_14
from duckmotion_factory.spacetime_retarget_optimizer import (
    SpacetimeBSplineConfig,
    SpacetimeOptimizationResult,
    optimize_clip_spacetime_bspline,
)

CONTROL_DT_S = 0.02

JOINT_NAMES: tuple[str, ...] = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
)

# Exact STAND pose from microduck_brain/sim/mjcf/microduck_walk.xml
DEFAULT_POSE = np.array(
    [
        0.0, -0.08726646259971647, -0.457924, -0.004940, 0.452984,
        0.3490658503988659, 0.3490658503988659, 0.0, 0.0,
        0.0, 0.08726646259971647, 0.457924, 0.004940, -0.452984,
    ],
    dtype=np.float64,
)

STAND_ROOT_Z_M = 0.12
NOMINAL_FOOT_Y_M = 0.041824
SOLE_HEIGHT_M = 0.002872


@dataclass
class RetargetSettings:
    """Configuration matching legacy `microduck_duckmotion.dance_retarget.RetargetSettings`."""

    schema: str = "microduck-native-dance-retarget-v1"
    leg_scale: float | None = None
    vertical_scale: float | None = None
    foot_offset_scale: float | None = None
    support_shift: float = 0.45
    min_swing_clearance_m: float = 0.022
    foot_clearance_cap_m: float = 0.065
    tilt_gain: float = 0.70
    pitch_limits_rad: tuple[float, float] = (-0.42, 0.62)
    roll_limit_rad: float = 0.30
    head_gain: float = 1.0
    head_limit_rad: float = 1.05
    max_heading_rate_rad_s: float = 3.2
    max_heading_accent_rad: float = 2.2
    target_cutoff_hz: float = 6.5
    entry_hold_s: float = 0.30
    terminal_blend_s: float = 0.30
    terminal_hold_s: float = 0.40
    ik_iterations: int = 28
    enable_spacetime_bspline: bool = True
    spacetime_config: SpacetimeBSplineConfig | None = None


@dataclass
class RetargetResult:
    """Output of `retarget_dance(...)`."""

    qpos: np.ndarray  # (N, 21) float64
    stance: np.ndarray  # (N, 2) bool
    residuals: dict[str, Any]
    spacetime_result: SpacetimeOptimizationResult | None = None


def _lowpass_safe(arr: np.ndarray, fs: float, cutoff_hz: float) -> np.ndarray:
    if len(arr) < 15 or cutoff_hz <= 0.0:
        return arr.copy()
    nyq = 0.5 * fs
    wn = min(0.92, max(0.02, cutoff_hz / nyq))
    b, a = butter(3, wn, btype="low")
    orig_shape = arr.shape
    flat = arr.reshape(len(arr), -1)
    out = np.empty_like(flat)
    for c in range(flat.shape[1]):
        out[:, c] = filtfilt(b, a, flat[:, c])
    return out.reshape(orig_shape)


def _euler_xyz_from_rot(R: np.ndarray) -> tuple[float, float, float]:
    """Extract intrinsic (roll_x, pitch_y, yaw_z) from a 3x3 rotation matrix."""
    sy = max(-1.0, min(1.0, float(-R[2, 0])))
    pitch = math.asin(sy)
    if abs(abs(sy) - 1.0) > 1e-6:
        roll = math.atan2(float(R[2, 1]), float(R[2, 2]))
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
    else:
        roll = math.atan2(float(-R[1, 2]), float(R[1, 1]))
        yaw = 0.0
    return roll, pitch, yaw


def _rot_from_euler_zyx(yaw: float, pitch: float, roll: float) -> np.ndarray:
    """Build 3x3 rotation matrix ``Rz(yaw) @ Ry(pitch) @ Rx(roll)``."""
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    return np.array(
        [
            [cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
            [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
            [-sp, cp * sr, cp * cr],
        ],
        dtype=np.float64,
    )


def _mat_to_quat_wxyz(R: np.ndarray) -> np.ndarray:
    q = np.empty(4, dtype=np.float64)
    mujoco.mju_mat2Quat(q, np.asarray(R, dtype=np.float64).reshape(9))
    return q


def _lookup_joint(jnames: Sequence[str], *candidates: str) -> int | None:
    name_map = {n: i for i, n in enumerate(jnames)}
    for c in candidates:
        if c in name_map:
            return name_map[c]
    low_map = {n.lower(): i for i, n in enumerate(jnames)}
    for c in candidates:
        if c.lower() in low_map:
            return low_map[c.lower()]
    return None


def _detect_human_stance(
    foot_l: np.ndarray,
    foot_r: np.ndarray,
    dt: float,
) -> np.ndarray:
    """Detect binary stance flags ``(N, 2)`` from grounded foot height & horizontal speed."""
    n = len(foot_l)
    stance = np.ones((n, 2), dtype=bool)
    if n < 2:
        return stance
    floor_z = float(np.percentile(np.minimum(foot_l[:, 2], foot_r[:, 2]), 5))
    for col, fpos in ((0, foot_l), (1, foot_r)):
        hz = np.maximum(0.0, fpos[:, 2] - floor_z)
        spd = np.zeros(n, dtype=np.float64)
        spd[1:] = np.linalg.norm(np.diff(fpos[:, :2], axis=0), axis=1) / dt
        spd[0] = spd[1]
        z_thr = max(0.045, float(np.percentile(hz, 35)) + 0.03)
        raw = (hz <= z_thr) & (spd <= 0.65)
        # Ensure at least simple height-based contact on fast motions
        if not np.any(raw):
            raw = hz <= float(np.percentile(hz, 40)) + 0.02
        # Debounce 1-tick glitches
        out = raw.copy()
        for t in range(1, n - 1):
            if out[t - 1] == out[t + 1] and out[t] != out[t - 1]:
                out[t] = out[t - 1]
        stance[:, col] = out
    return stance


def retarget_dance(
    positions: np.ndarray,
    rotations: np.ndarray,
    jnames: Sequence[str],
    times: np.ndarray,
    xml_path: Path | str,
    *,
    settings: RetargetSettings | None = None,
) -> RetargetResult:
    """Retarget a canonical Z-up human motion onto the 14-DOF Microduck MJCF model.

    Runs per-frame damped least-squares MuJoCo IK followed by optional global spacetime
    cubic B-spline displacement optimization (Gleicher 1998 + Lee & Shin 1999 + Kovar
    2002 + Tak & Ko 2005) when ``settings.enable_spacetime_bspline`` is True.
    """
    cfg = settings or RetargetSettings()
    pos = np.asarray(positions, dtype=np.float64)
    rot = np.asarray(rotations, dtype=np.float64)
    t_arr = np.asarray(times, dtype=np.float64)
    n = int(len(pos))
    if n < 2:
        raise ValueError(f"Expected >= 2 frames for retargeting, got {n}")
    dt = float(np.median(np.diff(t_arr))) if len(t_arr) > 1 else CONTROL_DT_S
    fs = 1.0 / max(1e-4, dt)

    i_hips = _lookup_joint(jnames, "Hips", "Pelvis", "Root")
    i_chest = _lookup_joint(jnames, "Chest", "Spine2", "Spine1", "UpperChest")
    i_head = _lookup_joint(jnames, "Head", "Neck1")
    i_ul_l = _lookup_joint(jnames, "UpperLeg_L", "LeftUpLeg", "LeftHip")
    i_ul_r = _lookup_joint(jnames, "UpperLeg_R", "RightUpLeg", "RightHip")
    i_fl = _lookup_joint(jnames, "Foot_L", "LeftFoot", "LeftAnkle")
    i_fr = _lookup_joint(jnames, "Foot_R", "RightFoot", "RightAnkle")

    if i_hips is None or i_fl is None or i_fr is None:
        raise ValueError(
            f"Missing required canonical joints (Hips, Foot_L, Foot_R) in skeleton: {list(jnames)[:12]}"
        )
    if i_chest is None:
        i_chest = i_hips
    if i_head is None:
        i_head = i_chest

    hips_p = pos[:, i_hips]
    fl_p = pos[:, i_fl]
    fr_p = pos[:, i_fr]
    r_hips = rot[:, i_hips]
    r_chest = rot[:, i_chest]
    r_head = rot[:, i_head]

    # Estimate human leg length -> Microduck kinematic scale (~0.105 m leg span)
    if i_ul_l is not None and i_ul_r is not None:
        h_leg_l = np.linalg.norm(pos[:, i_ul_l] - fl_p, axis=1)
        h_leg_r = np.linalg.norm(pos[:, i_ul_r] - fr_p, axis=1)
        human_leg_len = float(np.clip(np.median(0.5 * (h_leg_l + h_leg_r)), 0.35, 1.35))
    else:
        human_leg_len = float(np.clip(np.median(hips_p[:, 2] - np.minimum(fl_p[:, 2], fr_p[:, 2])), 0.35, 1.35))

    auto_scale = float(np.clip(0.115 / human_leg_len, 0.10, 0.28))
    leg_scale = float(cfg.leg_scale) if cfg.leg_scale is not None else auto_scale
    vert_scale = float(cfg.vertical_scale) if cfg.vertical_scale is not None else leg_scale
    foot_off_scale = float(cfg.foot_offset_scale) if cfg.foot_offset_scale is not None else leg_scale

    # Align frame 0 XY to origin & yaw to +X
    r0_roll, r0_pitch, r0_yaw = _euler_xyz_from_rot(r_hips[0])
    cy0, sy0 = math.cos(-r0_yaw), math.sin(-r0_yaw)
    Rz0 = np.array([[cy0, -sy0, 0.0], [sy0, cy0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    p0_xy = hips_p[0, :2].copy()

    def _align_pos(p: np.ndarray) -> np.ndarray:
        out = p.copy()
        out[:, :2] -= p0_xy[None, :]
        return out @ Rz0.T

    hips_a = _align_pos(hips_p)
    fl_a = _align_pos(fl_p)
    fr_a = _align_pos(fr_p)
    r_hips_a = np.einsum("ab,tbc->tac", Rz0, r_hips)
    r_chest_a = np.einsum("ab,tbc->tac", Rz0, r_chest)
    r_head_a = np.einsum("ab,tbc->tac", Rz0, r_head)

    # Human stance detection + grounded heights
    stance = _detect_human_stance(fl_a, fr_a, dt)
    floor_z = float(np.percentile(np.minimum(fl_a[:, 2], fr_a[:, 2]), 5))
    hip_z0 = float(np.median(hips_a[: min(10, n), 2] - floor_z))

    # Extract trunk orientation (yaw rate-clamped, pitch/roll gained & bounded) and relative head angles
    raw_yaws = np.zeros(n, dtype=np.float64)
    raw_pitches = np.zeros(n, dtype=np.float64)
    raw_rolls = np.zeros(n, dtype=np.float64)
    head_angles = np.zeros((n, 4), dtype=np.float64)  # neck_pitch, head_pitch, head_yaw, head_roll

    for t in range(n):
        roll_c, pitch_c, yaw_c = _euler_xyz_from_rot(r_chest_a[t])
        raw_yaws[t] = yaw_c
        raw_pitches[t] = float(np.clip((pitch_c - r0_pitch) * cfg.tilt_gain, cfg.pitch_limits_rad[0], cfg.pitch_limits_rad[1]))
        raw_rolls[t] = float(np.clip((roll_c - r0_roll) * cfg.tilt_gain, -cfg.roll_limit_rad, cfg.roll_limit_rad))

        R_rel = r_chest_a[t].T @ r_head_a[t]
        hr, hp, hy = _euler_xyz_from_rot(R_rel)
        head_angles[t, 0] = float(np.clip(DEFAULT_POSE[5] + 0.35 * hp * cfg.head_gain, JOINT_LOWER_14[5], JOINT_UPPER_14[5]))
        head_angles[t, 1] = float(np.clip(DEFAULT_POSE[6] + 0.65 * hp * cfg.head_gain, -cfg.head_limit_rad, cfg.head_limit_rad))
        head_angles[t, 2] = float(np.clip(hy * cfg.head_gain, -cfg.head_limit_rad, cfg.head_limit_rad))
        head_angles[t, 3] = float(np.clip(hr * cfg.head_gain * 0.7, JOINT_LOWER_14[8], JOINT_UPPER_14[8]))

    yaws_u = np.unwrap(raw_yaws)
    # Clamp heading slew rate & total accent safely
    max_dyaw = cfg.max_heading_rate_rad_s * dt
    yaws_c = yaws_u.copy()
    for t in range(1, n):
        d = float(np.clip(yaws_c[t] - yaws_c[t - 1], -max_dyaw, max_dyaw))
        yaws_c[t] = yaws_c[t - 1] + d

    # Smooth reference trajectories
    hips_xy_duck = _lowpass_safe(hips_a[:, :2] * leg_scale, fs, cfg.target_cutoff_hz)
    hip_dz = (hips_a[:, 2] - floor_z - hip_z0) * vert_scale
    root_z_duck = np.clip(STAND_ROOT_Z_M + _lowpass_safe(hip_dz, fs, cfg.target_cutoff_hz), 0.085, 0.145)
    pitches_s = _lowpass_safe(raw_pitches, fs, cfg.target_cutoff_hz)
    rolls_s = _lowpass_safe(raw_rolls, fs, cfg.target_cutoff_hz)
    yaws_s = _lowpass_safe(yaws_c, fs, cfg.target_cutoff_hz)
    head_s = _lowpass_safe(head_angles, fs, cfg.target_cutoff_hz)

    # Build world-frame duck foot targets relative to scaled root with support shift & swing clearance
    foot_tgt = np.zeros((n, 2, 3), dtype=np.float64)
    for f, fpos, side_sign in ((0, fl_a, 1.0), (1, fr_a, -1.0)):
        fz_h = np.maximum(0.0, fpos[:, 2] - floor_z) * vert_scale
        fz_h = np.clip(fz_h, 0.0, cfg.foot_clearance_cap_m)
        # Encourage crisp swing clearance
        swing_mask = ~stance[:, f]
        if np.any(swing_mask):
            peak = float(np.max(fz_h[swing_mask]))
            if peak >= 0.008:
                fz_h[swing_mask] = np.maximum(fz_h[swing_mask], cfg.min_swing_clearance_m * 0.65)
        rel_xy = (fpos[:, :2] - hips_a[:, :2]) * foot_off_scale
        rel_xy = _lowpass_safe(rel_xy, fs, cfg.target_cutoff_hz)

        for t in range(n):
            cy, sy = math.cos(yaws_s[t]), math.sin(yaws_s[t])
            # Nominal standing foot offset in world frame
            nom_xy = hips_xy_duck[t] + np.array([-sy * side_sign * NOMINAL_FOOT_Y_M, cy * side_sign * NOMINAL_FOOT_Y_M])
            tgt_xy = nom_xy + 0.65 * rel_xy[t]
            # Clamp reach to keep 10 cm legs comfortably non-singular
            off = tgt_xy - hips_xy_duck[t]
            rn = float(math.hypot(float(off[0]), float(off[1])))
            if rn > 0.080:
                tgt_xy = hips_xy_duck[t] + off * (0.080 / rn)
            foot_tgt[t, f, :2] = tgt_xy
            foot_tgt[t, f, 2] = SOLE_HEIGHT_M if stance[t, f] else (SOLE_HEIGHT_M + fz_h[t])

        # Gentle lateral support shift over single-support stance foot
    for t in range(n):
        lc, rc = bool(stance[t, 0]), bool(stance[t, 1])
        if lc and not rc:
            hips_xy_duck[t] = (1.0 - cfg.support_shift) * hips_xy_duck[t] + cfg.support_shift * foot_tgt[t, 0, :2]
        elif rc and not lc:
            hips_xy_duck[t] = (1.0 - cfg.support_shift) * hips_xy_duck[t] + cfg.support_shift * foot_tgt[t, 1, :2]

    # Per-frame damped least-squares MuJoCo Jacobian IK (leg joints only; trunk/head follow targets)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    lf_sid = int(model.site("left_foot").id)
    rf_sid = int(model.site("right_foot").id)
    leg_dofs = np.array([6, 7, 8, 9, 10, 15, 16, 17, 18, 19], dtype=np.int32)
    leg_qidx = leg_dofs + 1  # qpos indices (freejoint = 7)
    jp_l = np.zeros((3, model.nv), dtype=np.float64)
    jr_l = np.zeros((3, model.nv), dtype=np.float64)
    jp_r = np.zeros((3, model.nv), dtype=np.float64)
    jr_r = np.zeros((3, model.nv), dtype=np.float64)
    q_lo = JOINT_LOWER_14.astype(np.float64)
    q_hi = JOINT_UPPER_14.astype(np.float64)
    wd = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    q_stand = DEFAULT_POSE.copy()
    q_prev = q_stand.copy()

    qpos_out = np.zeros((n, 21), dtype=np.float64)
    foot_errs: list[float] = []

    for t in range(n):
        qpos_t = np.zeros(21, dtype=np.float64)
        qpos_t[0:2] = hips_xy_duck[t]
        qpos_t[2] = root_z_duck[t]
        R_trunk = _rot_from_euler_zyx(yaws_s[t], pitches_s[t], rolls_s[t])
        qpos_t[3:7] = _mat_to_quat_wxyz(R_trunk)
        qpos_t[7:21] = q_prev
        qpos_t[12:16] = np.clip(head_s[t], q_lo[5:9], q_hi[5:9])

        # Warm-started DLS leg IK
        reg_eye = 0.015 * np.eye(len(leg_dofs), dtype=np.float64)
        for _ in range(max(1, int(cfg.ik_iterations))):
            data.qpos[:21] = qpos_t
            mujoco.mj_kinematics(model, data)
            el_p = foot_tgt[t, 0] - data.site_xpos[lf_sid]
            er_p = foot_tgt[t, 1] - data.site_xpos[rf_sid]
            nl = data.site_xmat[lf_sid].reshape(3, 3)[:, 2]
            nr = data.site_xmat[rf_sid].reshape(3, 3)[:, 2]
            # Sole normal alignment toward world up (+Z)
            el_r = 0.04 * np.cross(nl, wd)
            er_r = 0.04 * np.cross(nr, wd)
            err = np.concatenate([el_p, er_p, el_r, er_r])
            if float(np.linalg.norm(err[:6])) < 5e-4:
                break
            mujoco.mj_jacSite(model, data, jp_l, jr_l, lf_sid)
            mujoco.mj_jacSite(model, data, jp_r, jr_r, rf_sid)
            J = np.vstack([
                jp_l[:, leg_dofs],
                jp_r[:, leg_dofs],
                0.04 * jr_l[:, leg_dofs],
                0.04 * jr_r[:, leg_dofs],
            ])
            # Mild posture bias toward STAND keeps knees/hips natural
            dq_post = 0.02 * (q_stand[[0, 1, 2, 3, 4, 9, 10, 11, 12, 13]] - qpos_t[leg_qidx])
            H = J.T @ J + reg_eye
            g = J.T @ err + 0.02 * dq_post
            step = np.clip(np.linalg.solve(H, g), -0.25, 0.25)
            qpos_t[leg_qidx] = np.clip(
                qpos_t[leg_qidx] + step,
                q_lo[[0, 1, 2, 3, 4, 9, 10, 11, 12, 13]],
                q_hi[[0, 1, 2, 3, 4, 9, 10, 11, 12, 13]],
            )

        data.qpos[:21] = qpos_t
        mujoco.mj_kinematics(model, data)
        el_final = float(np.linalg.norm(foot_tgt[t, 0] - data.site_xpos[lf_sid]))
        er_final = float(np.linalg.norm(foot_tgt[t, 1] - data.site_xpos[rf_sid]))
        foot_errs.extend([el_final, er_final])
        q_prev = qpos_t[7:21].copy()
        qpos_out[t] = qpos_t

    # Smooth entry & terminal blends toward neutral STAND posture (joint angles only)
    n_entry = min(n // 4, int(round(max(0.0, cfg.entry_hold_s) / dt)))
    n_term = min(n // 4, int(round(max(0.0, cfg.terminal_blend_s) / dt)))
    for k in range(n_entry):
        a = 0.5 - 0.5 * math.cos(math.pi * (k + 1) / max(1, n_entry))
        qpos_out[k, 7:21] = (1.0 - a) * q_stand + a * qpos_out[k, 7:21]
    for k in range(n_term):
        a = 0.5 - 0.5 * math.cos(math.pi * (k + 1) / max(1, n_term))
        idx = n - 1 - k
        qpos_out[idx, 7:21] = (1.0 - a) * q_stand + a * qpos_out[idx, 7:21]

    fe_arr = np.asarray(foot_errs, dtype=np.float64)
    residuals: dict[str, Any] = {
        "summary": {
            "feet_position_error_m": {
                "mean": float(np.mean(fe_arr)) if len(fe_arr) else 0.0,
                "p95": float(np.percentile(fe_arr, 95)) if len(fe_arr) else 0.0,
                "max": float(np.max(fe_arr)) if len(fe_arr) else 0.0,
            }
        }
    }

    st_res: SpacetimeOptimizationResult | None = None
    if cfg.enable_spacetime_bspline and n >= 2:
        st_cfg = cfg.spacetime_config or SpacetimeBSplineConfig(
            dt=dt,
            min_swing_clearance_m=max(0.020, float(cfg.min_swing_clearance_m)),
        )
        st_res = optimize_clip_spacetime_bspline(qpos_out, model=model, config=st_cfg)
        qpos_out = st_res.qpos.astype(np.float64)
        stance = st_res.foot_contact_ref > 0.5
        residuals["spacetime_bspline"] = {
            "before": st_res.before.to_dict(),
            "after": st_res.after.to_dict(),
            "solve_time_s": st_res.solve_time_s,
            "passes_run": st_res.passes_run,
        }

    return RetargetResult(
        qpos=qpos_out,
        stance=stance,
        residuals=residuals,
        spacetime_result=st_res,
    )
