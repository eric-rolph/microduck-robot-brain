"""Global Spacetime Cubic B-Spline Displacement Retargeting Optimizer for Microduck.

Combines classical spacetime character animation and modern physics-aware bipedal retargeting:
  - Gleicher (1998): Motion displacement map `q(t) = q_0(t) + d(t)` parameterized by smooth
    cubic B-splines so edits stay low-frequency while preserving original motion nuance.
  - Lee & Shin (1999): Hierarchical coarse-to-fine B-spline knot refinement (stride 8 -> 4).
  - Shin et al. (2001): Importance-weighted objective (high fidelity on expressive head/neck
    gestures, softer on legs so legs absorb balance & contact corrections).
  - Kovar et al. (2002): Soft contiguous stance-segment foot pinning (constant world XY anchor
    per stance phase) + smooth swing clearance envelope to suppress foot skating and root teleports.
  - Tak & Ko (2005): Per-frame CoM and Linear Inverted Pendulum (LIPM) ZMP support-polygon
    containment penalties using exact MuJoCo subtree-CoM Jacobians.
  - Hardware-safe actuator envelope: Soft XL330 joint-limit and slew-rate (`<= 0.22 rad/tick`)
    penalties inside the damped Levenberg-Marquardt solve, followed by a zero-phase symmetric
    Lipschitz slew projection and a coupled post-projection floating-base grounding/XY polish pass.

All kinematics and Jacobians come directly from MuJoCo (`mj_kinematics`, `mj_comPos`,
`mj_jacSite`, `mj_jacSubtreeCom`, `mj_integratePos`, `mj_differentiatePos`).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import math
from pathlib import Path
import time
from typing import Any

import mujoco
import numpy as np
from scipy.interpolate import BSpline
from scipy.ndimage import gaussian_filter1d
from scipy.sparse import csc_matrix
from scipy.sparse.linalg import spsolve

from duckmotion_factory.bank_physics_filter import (
    JOINT_LOWER_14,
    JOINT_UPPER_14,
    MAX_DUCK_LIN_VEL_MPS,
    MAX_DUCK_YAW_VEL_RAD_S,
    MAX_XL330_QVEL_RAD_S,
    _debounce_contact,
)

ROOT = Path(__file__).resolve().parents[1]
ROBOT_XML = ROOT / "microduck_brain" / "sim" / "mjcf" / "microduck_walk.xml"
WORLD_DOWN = np.array([0.0, 0.0, -1.0], dtype=np.float64)
GRAVITY_M_S2 = 9.81
NOMINAL_FOOT_Y_M = 0.041824

_MODEL_CACHE: dict[str, mujoco.MjModel] = {}


def _get_cached_model(xml_path: Path | str) -> mujoco.MjModel:
    key = str(Path(xml_path).resolve())
    cached = _MODEL_CACHE.get(key)
    if cached is None:
        cached = mujoco.MjModel.from_xml_path(key)
        _MODEL_CACHE[key] = cached
    return cached


@dataclass
class SpacetimeBSplineConfig:
    """Configuration for coarse-to-fine spacetime cubic B-spline displacement optimization."""

    dt: float = 0.02
    coarse_knot_stride: int = 8
    fine_knot_stride: int = 4
    coarse_iters: int = 6
    fine_iters: int = 10
    lm_damping: float = 1e-2
    max_lin_vel_mps: float = MAX_DUCK_LIN_VEL_MPS
    max_slew_rad_per_tick: float = 0.22
    stance_z_thresh_m: float = 0.018
    pin_z_thresh_m: float = 0.018
    release_higher_foot_m: float = 0.0
    max_stance_run_travel_m: float = 0.0
    sole_height_m: float = 0.0029
    min_swing_clearance_m: float = 0.024
    com_support_margin_m: float = 0.012
    zmp_support_margin_m: float = 0.016
    lipm_zc_m: float = 0.142
    max_stance_reach_m: float = 0.085
    # Importance-weighted residual weights (Shin et al. 2001) — v1 Pareto winner
    w_pin_xy: float = 65.0
    w_pin_z: float = 80.0
    w_sole_flat: float = 8.0
    w_swing_z: float = 35.0
    w_com: float = 45.0
    w_zmp: float = 20.0
    w_slew: float = 90.0
    w_jlim: float = 120.0
    max_root_step_m: float = 0.0085
    w_root_step: float = 0.0
    w_root_xy: float = 14.0
    w_root_z: float = 6.0
    w_root_rot: float = 12.0
    w_leg_fid: float = 1.2
    w_head_fid: float = 8.0
    w_smooth_acc: float = 2.5
    enforce_hard_slew_projection: bool = True
    eval_slew_limit_rad: float = 0.24


@dataclass
class SpacetimeMetrics:
    """Quantitative kinematic, contact, balance, and actuator-slew metrics for a clip."""

    max_slew_rad_per_tick: float
    p99_slew_rad_per_tick: float
    slew_violation_frac: float
    max_root_step_mm: float
    stance_slip_mean_mm_s: float
    stance_slip_p95_mm_s: float
    com_p90_dist_mm: float
    zmp_p90_dist_mm: float
    mean_foot_lift_mm: float
    net_disp_m: float
    path_travel_m: float
    head_fidelity_rmse_deg: float
    leg_displacement_rmse_deg: float

    def to_dict(self) -> dict[str, float]:
        return {k: round(float(v), 5) for k, v in asdict(self).items()}


@dataclass
class SpacetimeOptimizationResult:
    """FK-consistent optimized clip outputs + before/after diagnostics."""

    qpos: np.ndarray  # (N, 21) float32
    qvel_j: np.ndarray  # (N, 14) float32
    grav_ref: np.ndarray  # (N, 3) float32
    foot_z_ref: np.ndarray  # (N, 2) float32
    foot_contact_ref: np.ndarray  # (N, 2) float32
    root_vel_local: np.ndarray  # (N, 3) float32
    before: SpacetimeMetrics
    after: SpacetimeMetrics
    solve_time_s: float
    passes_run: int


def build_cubic_bspline_basis(n_frames: int, knot_stride: int) -> np.ndarray:
    """Build a clamped uniform B-spline basis matrix ``B`` of shape ``(n_frames, n_ctrl)``.

    Guarantees:
      - Partition of unity: ``sum_k B[t, k] == 1`` for every frame ``t``.
      - Endpoint interpolation: ``B[0, 0] == 1`` and ``B[-1, -1] == 1``.
      - Local support: at most ``degree + 1`` (<= 4) nonzeros per row.
      - Graceful short-clip handling when ``n_frames < 12``.
    """
    n = int(n_frames)
    if n < 1:
        raise ValueError(f"n_frames must be >= 1, got {n}")
    if n == 1:
        return np.ones((1, 1), dtype=np.float64)

    degree = min(3, n - 1)
    stride = max(1, int(knot_stride))
    n_interior = max(0, int(round((n - 1) / stride)) - 1)
    if n_interior > 0:
        interior = np.linspace(0.0, float(n - 1), n_interior + 2, dtype=np.float64)[1:-1]
    else:
        interior = np.empty(0, dtype=np.float64)

    knots = np.concatenate([
        np.zeros(degree + 1, dtype=np.float64),
        interior,
        np.full(degree + 1, float(n - 1), dtype=np.float64),
    ])
    x = np.arange(n, dtype=np.float64)
    B = BSpline.design_matrix(x, knots, degree).toarray().astype(np.float64)
    # Guard floating-point endpoint precision
    B[0, :] = 0.0
    B[0, 0] = 1.0
    B[-1, :] = 0.0
    B[-1, -1] = 1.0
    return B


def _contiguous_runs(mask: np.ndarray) -> list[tuple[int, int]]:
    """Return inclusive ``(start, end)`` index pairs where boolean ``mask`` is True."""
    runs: list[tuple[int, int]] = []
    n = len(mask)
    i = 0
    while i < n:
        if mask[i]:
            j = i
            while j + 1 < n and mask[j + 1]:
                j += 1
            runs.append((i, j))
            i = j + 1
        else:
            i += 1
    return runs


def _fill_short_contact_gaps(contact: np.ndarray, max_gap: int = 2) -> np.ndarray:
    """Close brief 1-2 tick contact dropouts inside a stance phase (glitch suppression)."""
    out = contact.copy()
    n = len(out)
    for col in range(out.shape[1]):
        c = out[:, col]
        i = 0
        while i < n:
            if not c[i]:
                j = i
                while j + 1 < n and not c[j + 1]:
                    j += 1
                gap_len = j - i + 1
                if i > 0 and j + 1 < n and gap_len <= max_gap and c[i - 1] > 0.5 and c[j + 1] > 0.5:
                    c[i : j + 1] = 1.0
                i = j + 1
            else:
                i += 1
    return out


def _project_support_polygon(
    pt_xy: np.ndarray,
    left_xy: np.ndarray,
    right_xy: np.ndarray,
    lc: bool,
    rc: bool,
    margin_m: float,
) -> np.ndarray:
    """Return excess 2D vector outside the support region (zero when inside or airborne)."""
    if not lc and not rc:
        return np.zeros(2, dtype=np.float64)
    if lc and rc:
        ab = right_xy - left_xy
        denom = float(ab[0] * ab[0] + ab[1] * ab[1])
        u = float(np.clip(((pt_xy[0] - left_xy[0]) * ab[0] + (pt_xy[1] - left_xy[1]) * ab[1]) / denom, 0.0, 1.0)) if denom > 1e-10 else 0.5
        closest = left_xy + u * ab
    elif lc:
        closest = left_xy
    else:
        closest = right_xy
    diff = pt_xy - closest
    dist = float(math.hypot(float(diff[0]), float(diff[1])))
    if dist <= margin_m or dist < 1e-12:
        return np.zeros(2, dtype=np.float64)
    return diff * ((dist - margin_m) / dist)


def _support_excess_distance(
    pt_xy: np.ndarray,
    left_xy: np.ndarray,
    right_xy: np.ndarray,
    lc: bool,
    rc: bool,
) -> float:
    """Unsigned distance (m) from ``pt_xy`` to the support segment/point (0.0 in flight)."""
    if not lc and not rc:
        return 0.0
    if lc and rc:
        ab = right_xy - left_xy
        denom = float(ab[0] * ab[0] + ab[1] * ab[1])
        u = float(np.clip(((pt_xy[0] - left_xy[0]) * ab[0] + (pt_xy[1] - left_xy[1]) * ab[1]) / denom, 0.0, 1.0)) if denom > 1e-10 else 0.5
        closest = left_xy + u * ab
    elif lc:
        closest = left_xy
    else:
        closest = right_xy
    return float(math.hypot(float(pt_xy[0] - closest[0]), float(pt_xy[1] - closest[1])))


def _quat_yaw_wxyz(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _compute_froude_root_and_stance_anchors(
    qpos: np.ndarray,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    lf_sid: int,
    rf_sid: int,
    cfg: SpacetimeBSplineConfig,
) -> dict[str, np.ndarray]:
    """Compute Froude-bounded smooth root XY, constant stance XY pins, and swing Z envelopes."""
    n = len(qpos)
    foot_pos_raw = np.zeros((n, 2, 3), dtype=np.float64)
    yaws = np.zeros(n, dtype=np.float64)
    for t in range(n):
        data.qpos[:21] = qpos[t, :21]
        mujoco.mj_kinematics(model, data)
        foot_pos_raw[t, 0] = data.site_xpos[lf_sid]
        foot_pos_raw[t, 1] = data.site_xpos[rf_sid]
        yaws[t] = _quat_yaw_wxyz(qpos[t, 3:7])

    # Ground raw foot heights
    min_foot_z = float(np.percentile(np.min(foot_pos_raw[:, :, 2], axis=1), 5))
    fz_grounded = np.maximum(0.0, foot_pos_raw[:, :, 2] - min_foot_z)

    # Endpoint-pinned zero-phase Gaussian smoothing of planar root XY + Froude speed bound
    raw_xy = qpos[:, :2].astype(np.float64).copy()
    if n >= 15:
        sm_xy = gaussian_filter1d(raw_xy, sigma=8.0, axis=0, mode="nearest")
        t_lin = np.linspace(0.0, 1.0, n, dtype=np.float64)[:, None]
        raw_xy = sm_xy + (1.0 - t_lin) * (raw_xy[0:1] - sm_xy[0:1]) + t_lin * (raw_xy[-1:] - sm_xy[-1:])

    if n > 1:
        raw_dxy = np.diff(raw_xy, axis=0)
        xy_spd = np.linalg.norm(raw_dxy, axis=1) / cfg.dt
        p95_lin_spd = float(np.percentile(xy_spd, 95))
        vel_scale = (cfg.max_lin_vel_mps / max(1e-6, p95_lin_spd)) if p95_lin_spd > cfg.max_lin_vel_mps else 1.0
        max_xy_norm = cfg.max_lin_vel_mps * 1.15
        scaled_dxy = raw_dxy * vel_scale
        step_spd = np.linalg.norm(scaled_dxy, axis=1, keepdims=True) / cfg.dt
        step_cap = np.where(step_spd > max_xy_norm, max_xy_norm / np.maximum(step_spd, 1e-6), 1.0)
        root_xy_target = np.empty_like(raw_xy)
        root_xy_target[0] = raw_xy[0]
        root_xy_target[1:] = raw_xy[0:1] + np.cumsum(scaled_dxy * step_cap, axis=0)
        net_disp = float(np.linalg.norm(root_xy_target[-1] - root_xy_target[0]))
        path_travel = float(np.sum(np.linalg.norm(np.diff(root_xy_target, axis=0), axis=1)))
    else:
        root_xy_target = raw_xy.copy()
        net_disp = path_travel = 0.0

    is_loco_clip = (net_disp >= 0.15) or (path_travel >= 0.18)

    # Internal contact detection for pinning (configurable tighter threshold / edge trimming)
    raw_c = fz_grounded < cfg.pin_z_thresh_m
    if is_loco_clip and cfg.release_higher_foot_m > 0.0:
        d_rel = float(cfg.release_higher_foot_m)
        raw_c[:, 0] &= ~((fz_grounded[:, 0] > fz_grounded[:, 1] + d_rel) & (fz_grounded[:, 0] > 0.003))
        raw_c[:, 1] &= ~((fz_grounded[:, 1] > fz_grounded[:, 0] + d_rel) & (fz_grounded[:, 1] > 0.003))
    contact = _debounce_contact(raw_c)
    contact = _fill_short_contact_gaps(contact, max_gap=1 if (is_loco_clip and cfg.release_higher_foot_m > 0.0) else 2)

    # Optionally trim edges of overly long stance runs exceeding physical 10 cm leg reach
    if is_loco_clip and cfg.max_stance_run_travel_m > 0.0:
        for f in (0, 1):
            for ta, tb in _contiguous_runs(contact[:, f] > 0.5):
                lo, hi = ta, tb
                while hi - lo + 1 > 3 and float(np.linalg.norm(root_xy_target[hi] - root_xy_target[lo])) > cfg.max_stance_run_travel_m:
                    if fz_grounded[lo, f] >= fz_grounded[hi, f]:
                        contact[lo, f] = 0.0
                        lo += 1
                    else:
                        contact[hi, f] = 0.0
                        hi -= 1

    dxy_root = root_xy_target - qpos[:, :2].astype(np.float64)

    # Constant world XY anchor per contiguous stance segment (Kovar et al. 2002)
    pin_xy = np.zeros((n, 2, 2), dtype=np.float64)
    swing_z_target = np.full((n, 2), cfg.sole_height_m, dtype=np.float64)
    for f in (0, 1):
        side_sign = 1.0 if f == 0 else -1.0
        ct = contact[:, f] > 0.5
        for ta, tb in _contiguous_runs(ct):
            shifted_f = foot_pos_raw[ta : tb + 1, f, :2] + dxy_root[ta : tb + 1]
            anchor = np.median(shifted_f, axis=0)
            seg_root_mean = np.mean(root_xy_target[ta : tb + 1], axis=0)
            seg_yaw_mean = float(np.median(yaws[ta : tb + 1]))
            cy, sy = math.cos(seg_yaw_mean), math.sin(seg_yaw_mean)
            # Express offset in trunk-aligned horizontal frame to guard lateral midline collapse
            rel_w = anchor - seg_root_mean
            rel_fwd = cy * rel_w[0] + sy * rel_w[1]
            rel_lat = -sy * rel_w[0] + cy * rel_w[1]
            if side_sign * rel_lat < 0.015:
                rel_lat = side_sign * NOMINAL_FOOT_Y_M
            r_norm = math.hypot(rel_fwd, rel_lat)
            if r_norm > cfg.max_stance_reach_m:
                scale = cfg.max_stance_reach_m / r_norm
                rel_fwd *= scale
                rel_lat *= scale
            anchor_clamped = seg_root_mean + np.array([
                cy * rel_fwd - sy * rel_lat,
                sy * rel_fwd + cy * rel_lat,
            ], dtype=np.float64)
            pin_xy[ta : tb + 1, f] = anchor_clamped

        # Swing segment minimum clearance arc (smooth sinusoidal profile)
        for ta, tb in _contiguous_runs(~ct):
            run_len = tb - ta + 1
            peak_raw = float(np.max(fz_grounded[ta : tb + 1, f]))
            u = np.linspace(0.0, 1.0, run_len, dtype=np.float64)
            if is_loco_clip and run_len >= 3 and peak_raw >= 0.006:
                target_peak = max(peak_raw, max(cfg.min_swing_clearance_m, 0.025))
            else:
                target_peak = max(peak_raw, cfg.min_swing_clearance_m) if peak_raw >= 0.010 else peak_raw
            profile = np.sin(np.pi * u)
            swing_z_target[ta : tb + 1, f] = cfg.sole_height_m + profile * target_peak

    return {
        "root_xy_target": root_xy_target,
        "contact": contact.astype(np.float64),
        "pin_xy": pin_xy,
        "swing_z_target": swing_z_target,
    }


def _despike_isolated_joint_glitches(q14: np.ndarray, dt: float) -> np.ndarray:
    """Replace isolated 1-frame joint spikes where neighbors are smooth (keeps true motion intact)."""
    out = np.asarray(q14, dtype=np.float64).copy()
    n = len(out)
    if n < 3:
        return out
    for t in range(1, n - 1):
        nbr_rate = np.abs(out[t + 1] - out[t - 1]) / (2.0 * dt)
        jump_in = np.abs(out[t] - out[t - 1])
        jump_out = np.abs(out[t + 1] - out[t])
        isolated = (nbr_rate < 15.0) & (jump_in > 0.30) & (jump_out > 0.30)
        if np.any(isolated):
            out[t, isolated] = 0.5 * (out[t - 1, isolated] + out[t + 1, isolated])
    return out


def _project_hard_joint_and_slew_limits(
    q14: np.ndarray,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    max_slew: float,
) -> np.ndarray:
    """Zero-phase symmetric iterative Lipschitz + box projection guaranteeing ``|dq| <= max_slew``."""
    out = np.clip(np.asarray(q14, dtype=np.float64).copy(), q_lo[None, :], q_hi[None, :])
    n = len(out)
    if n < 2:
        return out

    lim = float(max_slew)
    for _ in range(60):
        diff = out[1:] - out[:-1]
        max_err = float(np.max(np.abs(diff)) - lim)
        if max_err <= 1e-6:
            break
        # Pull violating consecutive pairs inward symmetrically (zero phase shift)
        excess = np.where(np.abs(diff) > lim, diff - np.sign(diff) * lim, 0.0)
        corr = np.zeros_like(out)
        counts = np.zeros_like(out)
        mask = excess != 0.0
        corr[:-1] += 0.5 * excess
        corr[1:] -= 0.5 * excess
        counts[:-1] += mask.astype(np.float64)
        counts[1:] += mask.astype(np.float64)
        # Average when a frame participates in two violated edges to avoid oscillation
        scale = np.divide(1.0, counts, out=np.ones_like(counts), where=counts > 1.0)
        out = np.clip(out + corr * scale, q_lo[None, :], q_hi[None, :])

    # Final exact causal clamp fallback if any extreme step survived symmetric relaxation
    if float(np.max(np.abs(np.diff(out, axis=0)))) > lim + 1e-5:
        for t in range(1, n):
            d = np.clip(out[t] - out[t - 1], -lim, lim)
            out[t] = np.clip(out[t - 1] + d, q_lo, q_hi)
    return out


def _compute_fk_arrays(
    qpos: np.ndarray,
    model: mujoco.MjModel,
    data: mujoco.MjData,
    tid: int,
    lf_sid: int,
    rf_sid: int,
    cfg: SpacetimeBSplineConfig,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run MuJoCo FK across all frames -> derived arrays + raw world foot/CoM trajectories."""
    n = len(qpos)
    grav_ref = np.zeros((n, 3), dtype=np.float32)
    foot_pos = np.zeros((n, 2, 3), dtype=np.float64)
    com_pos = np.zeros((n, 3), dtype=np.float64)
    yaws = np.zeros(n, dtype=np.float64)

    for t in range(n):
        data.qpos[:21] = qpos[t, :21]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        R = data.xmat[tid].reshape(3, 3)
        grav_ref[t] = (R.T @ WORLD_DOWN).astype(np.float32)
        foot_pos[t, 0] = data.site_xpos[lf_sid]
        foot_pos[t, 1] = data.site_xpos[rf_sid]
        com_pos[t] = data.subtree_com[0]
        yaws[t] = math.atan2(float(R[1, 0]), float(R[0, 0]))

    min_fz = float(np.percentile(np.min(foot_pos[:, :, 2], axis=1), 5))
    foot_z_ref = np.maximum(0.0, foot_pos[:, :, 2] - min_fz).astype(np.float32)
    contact_ref = _fill_short_contact_gaps(_debounce_contact(foot_z_ref < cfg.stance_z_thresh_m), max_gap=2).astype(np.float32)

    if n > 1:
        yaws_u = np.unwrap(yaws)
        dxy = np.gradient(qpos[:, :2].astype(np.float64), cfg.dt, axis=0)
        dyaw = np.gradient(yaws_u, cfg.dt)
        cy, sy = np.cos(yaws_u), np.sin(yaws_u)
        root_vel_local = np.zeros((n, 3), dtype=np.float32)
        root_vel_local[:, 0] = (cy * dxy[:, 0] + sy * dxy[:, 1]).astype(np.float32)
        root_vel_local[:, 1] = (-sy * dxy[:, 0] + cy * dxy[:, 1]).astype(np.float32)
        root_vel_local[:, 2] = np.clip(dyaw, -MAX_DUCK_YAW_VEL_RAD_S, MAX_DUCK_YAW_VEL_RAD_S).astype(np.float32)
        qvel_j = np.clip(
            np.gradient(qpos[:, 7:21].astype(np.float64), cfg.dt, axis=0).astype(np.float32),
            -MAX_XL330_QVEL_RAD_S,
            MAX_XL330_QVEL_RAD_S,
        )
    else:
        root_vel_local = np.zeros((n, 3), dtype=np.float32)
        qvel_j = np.zeros((n, 14), dtype=np.float32)

    return qvel_j, grav_ref, foot_z_ref, contact_ref, root_vel_local, foot_pos, com_pos, yaws


def evaluate_clip_kinematic_quality(
    qpos: np.ndarray,
    *,
    ref_qpos: np.ndarray | None = None,
    xml_path: Path | str = ROBOT_XML,
    model: mujoco.MjModel | None = None,
    config: SpacetimeBSplineConfig | None = None,
    max_slew_rad: float = 0.24,
) -> SpacetimeMetrics:
    """Measure exact kinematic, contact, balance, fidelity, and slew metrics on a ``(N, 21)`` clip."""
    cfg = config or SpacetimeBSplineConfig()
    if model is None:
        model = _get_cached_model(xml_path)
    data = mujoco.MjData(model)
    tid = int(model.body("trunk_base").id)
    lf_sid = int(model.site("left_foot").id)
    rf_sid = int(model.site("right_foot").id)

    qp = np.asarray(qpos, dtype=np.float64)[:, :21]
    n = len(qp)
    _, _, fz_ref, contact, _, foot_pos, com_pos, _ = _compute_fk_arrays(qp, model, data, tid, lf_sid, rf_sid, cfg)

    if n > 1:
        dq = np.abs(np.diff(qp[:, 7:21], axis=0))
        max_slew = float(np.max(dq))
        p99_slew = float(np.percentile(dq, 99))
        slew_viol = float(np.mean(dq > float(max_slew_rad)))
        dxy = np.linalg.norm(np.diff(qp[:, :2], axis=0), axis=1)
        max_root_step_mm = float(np.max(dxy) * 1000.0)
        path_travel_m = float(np.sum(dxy))
    else:
        max_slew = p99_slew = slew_viol = max_root_step_mm = path_travel_m = 0.0
    net_disp_m = float(np.linalg.norm(qp[-1, :2] - qp[0, :2])) if n > 1 else 0.0

    # Stance foot horizontal slip (mm/s) across consecutive in-contact frames
    slips: list[np.ndarray] = []
    for f in (0, 1):
        ct = contact[:, f] > 0.5
        if n > 1:
            both = ct[:-1] & ct[1:]
            if np.any(both):
                v_mm_s = np.linalg.norm(np.diff(foot_pos[:, f, :2], axis=0)[both], axis=1) / cfg.dt * 1000.0
                slips.append(v_mm_s)
    if slips:
        all_slips = np.concatenate(slips)
        slip_mean = float(np.mean(all_slips))
        slip_p95 = float(np.percentile(all_slips, 95))
    else:
        slip_mean = slip_p95 = 0.0

    # CoM & LIPM ZMP horizontal distance outside support segment/point
    alpha = cfg.lipm_zc_m / (GRAVITY_M_S2 * cfg.dt * cfg.dt)
    com_dists: list[float] = []
    zmp_dists: list[float] = []
    for t in range(n):
        lc = contact[t, 0] > 0.5
        rc = contact[t, 1] > 0.5
        if not lc and not rc:
            continue
        com_dists.append(_support_excess_distance(com_pos[t, :2], foot_pos[t, 0, :2], foot_pos[t, 1, :2], lc, rc))
        if 0 < t < n - 1:
            zmp_xy = (1.0 + 2.0 * alpha) * com_pos[t, :2] - alpha * com_pos[t - 1, :2] - alpha * com_pos[t + 1, :2]
        else:
            zmp_xy = com_pos[t, :2]
        zmp_dists.append(_support_excess_distance(zmp_xy, foot_pos[t, 0, :2], foot_pos[t, 1, :2], lc, rc))

    com_p90_mm = float(np.percentile(com_dists, 90) * 1000.0) if com_dists else 0.0
    zmp_p90_mm = float(np.percentile(zmp_dists, 90) * 1000.0) if zmp_dists else 0.0
    mean_foot_lift_mm = float(np.mean(np.max(fz_ref, axis=1)) * 1000.0)

    if ref_qpos is not None:
        rq = np.asarray(ref_qpos, dtype=np.float64)[:, :21]
        head_rmse_deg = float(np.degrees(np.sqrt(np.mean((qp[:, 12:16] - rq[:, 12:16]) ** 2))))
        leg_idx = [7, 8, 9, 10, 11, 16, 17, 18, 19, 20]
        leg_rmse_deg = float(np.degrees(np.sqrt(np.mean((qp[:, leg_idx] - rq[:, leg_idx]) ** 2))))
    else:
        head_rmse_deg = leg_rmse_deg = 0.0

    return SpacetimeMetrics(
        max_slew_rad_per_tick=max_slew,
        p99_slew_rad_per_tick=p99_slew,
        slew_violation_frac=slew_viol,
        max_root_step_mm=max_root_step_mm,
        stance_slip_mean_mm_s=slip_mean,
        stance_slip_p95_mm_s=slip_p95,
        com_p90_dist_mm=com_p90_mm,
        zmp_p90_dist_mm=zmp_p90_mm,
        mean_foot_lift_mm=mean_foot_lift_mm,
        net_disp_m=net_disp_m,
        path_travel_m=path_travel_m,
        head_fidelity_rmse_deg=head_rmse_deg,
        leg_displacement_rmse_deg=leg_rmse_deg,
    )


def _evaluate_basis_support(B: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Extract per-frame active control-point indices and weights from a B-spline basis matrix."""
    n, k = B.shape
    max_nnz = int(np.max(np.sum(B > 0.0, axis=1)))
    idx = np.zeros((n, max_nnz), dtype=np.int32)
    val = np.zeros((n, max_nnz), dtype=np.float64)
    for t in range(n):
        nz = np.flatnonzero(B[t] > 0.0)
        idx[t, : len(nz)] = nz
        val[t, : len(nz)] = B[t, nz]
    return idx, val


def _integrate_displacement(
    q_base: np.ndarray,
    B: np.ndarray,
    C: np.ndarray,
    model: mujoco.MjModel,
) -> np.ndarray:
    """Apply B-spline tangent displacement ``dQ = B @ C`` onto ``q_base`` via ``mj_integratePos``."""
    dQ = B @ C  # (N, 20)
    q_out = np.empty_like(q_base)
    q_tmp = np.empty(model.nq, dtype=np.float64)
    for t in range(len(q_base)):
        q_tmp[:] = q_base[t]
        mujoco.mj_integratePos(model, q_tmp, dQ[t], 1.0)
        q_out[t] = q_tmp
    return q_out


def _assemble_residuals_and_jacobian(
    q_cur: np.ndarray,
    q_orig: np.ndarray,
    C: np.ndarray,
    B: np.ndarray,
    b_idx: np.ndarray,
    b_val: np.ndarray,
    anchors: dict[str, np.ndarray],
    model: mujoco.MjModel,
    data: mujoco.MjData,
    lf_sid: int,
    rf_sid: int,
    cfg: SpacetimeBSplineConfig,
    q_lo: np.ndarray,
    q_hi: np.ndarray,
    need_jac: bool,
) -> tuple[float, np.ndarray, csc_matrix | None]:
    """Assemble exact nonlinear objective cost and optional sparse residual Jacobian."""
    n = len(q_cur)
    nv = model.nv  # 20
    k_ctrl = C.shape[0]
    n_vars = k_ctrl * nv
    s_nnz = b_idx.shape[1]

    contact = anchors["contact"]
    pin_xy = anchors["pin_xy"]
    swing_z = anchors["swing_z_target"]
    root_xy_tgt = anchors["root_xy_target"]
    alpha = cfg.lipm_zc_m / (GRAVITY_M_S2 * cfg.dt * cfg.dt)

    # First pass: kinematics + CoM + (optional) site/CoM Jacobians cached for ZMP coupling
    foot_pos = np.empty((n, 2, 3), dtype=np.float64)
    foot_n = np.empty((n, 2, 3), dtype=np.float64)
    com_pos = np.empty((n, 3), dtype=np.float64)

    if need_jac:
        jac_lf_p = np.empty((n, 3, nv), dtype=np.float64)
        jac_lf_r = np.empty((n, 3, nv), dtype=np.float64)
        jac_rf_p = np.empty((n, 3, nv), dtype=np.float64)
        jac_rf_r = np.empty((n, 3, nv), dtype=np.float64)
        jac_com = np.empty((n, 3, nv), dtype=np.float64)
        jp_buf = np.zeros((3, nv), dtype=np.float64)
        jr_buf = np.zeros((3, nv), dtype=np.float64)
        jc_buf = np.zeros((3, nv), dtype=np.float64)

    for t in range(n):
        data.qpos[:21] = q_cur[t, :21]
        mujoco.mj_kinematics(model, data)
        mujoco.mj_comPos(model, data)
        foot_pos[t, 0] = data.site_xpos[lf_sid]
        foot_pos[t, 1] = data.site_xpos[rf_sid]
        foot_n[t, 0] = data.site_xmat[lf_sid].reshape(3, 3)[:, 2]
        foot_n[t, 1] = data.site_xmat[rf_sid].reshape(3, 3)[:, 2]
        com_pos[t] = data.subtree_com[0]
        if need_jac:
            mujoco.mj_jacSite(model, data, jp_buf, jr_buf, lf_sid)
            jac_lf_p[t] = jp_buf
            jac_lf_r[t] = jr_buf
            mujoco.mj_jacSite(model, data, jp_buf, jr_buf, rf_sid)
            jac_rf_p[t] = jp_buf
            jac_rf_r[t] = jr_buf
            mujoco.mj_jacSubtreeCom(model, data, jc_buf, 0)
            jac_com[t] = jc_buf

    res_chunks: list[np.ndarray] = []
    if need_jac:
        row_chunks: list[np.ndarray] = []
        col_chunks: list[np.ndarray] = []
        val_chunks: list[np.ndarray] = []
    row_cursor = 0

    def _add_frame_rows(t: int, r_vec: np.ndarray, Jm: np.ndarray | None) -> None:
        nonlocal row_cursor
        m = len(r_vec)
        if m == 0:
            return
        res_chunks.append(r_vec)
        if need_jac and Jm is not None:
            cols = (b_idx[t, :, None] * nv + np.arange(nv, dtype=np.int32)[None, :]).reshape(-1)
            vals = (Jm[:, None, :] * b_val[t, None, :, None]).reshape(m, s_nnz * nv)
            rows = np.repeat(np.arange(row_cursor, row_cursor + m, dtype=np.int32), s_nnz * nv)
            row_chunks.append(rows)
            col_chunks.append(np.tile(cols, m))
            val_chunks.append(vals.reshape(-1))
        row_cursor += m

    def _add_linear_combo_rows(
        frames_and_weights: list[tuple[int, float, np.ndarray]],
        r_vec: np.ndarray,
    ) -> None:
        """Add ``m`` residual rows whose Jacobian is a sum of ``w * Jm @ B[t]`` across frames."""
        nonlocal row_cursor
        m = len(r_vec)
        res_chunks.append(r_vec)
        if need_jac:
            base_rows = np.repeat(np.arange(row_cursor, row_cursor + m, dtype=np.int32), s_nnz * nv)
            j_range = np.arange(nv, dtype=np.int32)[None, :]
            for tf, wf, Jm in frames_and_weights:
                cols = (b_idx[tf, :, None] * nv + j_range).reshape(-1)
                vals = ((wf * Jm)[:, None, :] * b_val[tf, None, :, None]).reshape(m, s_nnz * nv)
                row_chunks.append(base_rows)
                col_chunks.append(np.tile(cols, m))
                val_chunks.append(vals.reshape(-1))
        row_cursor += m

    dq_err = np.zeros(nv, dtype=np.float64)
    w_j_fid = np.full(14, cfg.w_leg_fid, dtype=np.float64)
    w_j_fid[5:9] = cfg.w_head_fid

    for t in range(n):
        r_list: list[float] = []
        j_list: list[np.ndarray] = []

        # 1. Stance pinning (XY + Z + sole flatness) & swing clearance hinge
        for f in (0, 1):
            in_stance = contact[t, f] > 0.5
            jp_t = (jac_lf_p[t] if f == 0 else jac_rf_p[t]) if need_jac else None
            jr_t = (jac_lf_r[t] if f == 0 else jac_rf_r[t]) if need_jac else None
            if in_stance:
                err_xy = foot_pos[t, f, :2] - pin_xy[t, f]
                err_z = foot_pos[t, f, 2] - cfg.sole_height_m
                r_list.extend([cfg.w_pin_xy * err_xy[0], cfg.w_pin_xy * err_xy[1], cfg.w_pin_z * err_z])
                if need_jac and jp_t is not None:
                    j_list.append(cfg.w_pin_xy * jp_t[0])
                    j_list.append(cfg.w_pin_xy * jp_t[1])
                    j_list.append(cfg.w_pin_z * jp_t[2])
                # Sole flatness: normal n = R[:, 2] => n_x = 0, n_y = 0
                nx, ny, nz = foot_n[t, f]
                r_list.extend([cfg.w_sole_flat * nx, cfg.w_sole_flat * ny])
                if need_jac and jr_t is not None:
                    # d(n_x)/d(omega) = [0, nz, -ny], d(n_y)/d(omega) = [-nz, 0, nx]
                    j_list.append(cfg.w_sole_flat * (nz * jr_t[1] - ny * jr_t[2]))
                    j_list.append(cfg.w_sole_flat * (-nz * jr_t[0] + nx * jr_t[2]))
            else:
                z_def = swing_z[t, f] - foot_pos[t, f, 2]
                if z_def > 0.0:
                    r_list.append(-cfg.w_swing_z * z_def)
                    if need_jac and jp_t is not None:
                        j_list.append(cfg.w_swing_z * jp_t[2])

        # 2. CoM horizontal support-polygon containment (Tak & Ko 2005)
        lc = contact[t, 0] > 0.5
        rc = contact[t, 1] > 0.5
        if lc or rc:
            ex_com = _project_support_polygon(
                com_pos[t, :2], foot_pos[t, 0, :2], foot_pos[t, 1, :2], lc, rc, cfg.com_support_margin_m
            )
            if abs(ex_com[0]) > 1e-9 or abs(ex_com[1]) > 1e-9:
                r_list.extend([cfg.w_com * ex_com[0], cfg.w_com * ex_com[1]])
                if need_jac:
                    j_list.append(cfg.w_com * jac_com[t, 0])
                    j_list.append(cfg.w_com * jac_com[t, 1])

        # 3. Minimum-displacement fidelity (importance-weighted: head > root > legs)
        mujoco.mj_differentiatePos(model, dq_err, 1.0, q_orig[t], q_cur[t])
        r_list.extend([
            cfg.w_root_xy * (q_cur[t, 0] - root_xy_tgt[t, 0]),
            cfg.w_root_xy * (q_cur[t, 1] - root_xy_tgt[t, 1]),
            cfg.w_root_z * (q_cur[t, 2] - q_orig[t, 2]),
            cfg.w_root_rot * dq_err[3],
            cfg.w_root_rot * dq_err[4],
            cfg.w_root_rot * dq_err[5],
        ])
        if need_jac:
            # Freejoint translational axes are in world frame for qpos[:3] and root_xy_tgt;
            # mj_jac / mj_integratePos apply dq[:3] directly in world frame!
            for ax, wt in ((0, cfg.w_root_xy), (1, cfg.w_root_xy), (2, cfg.w_root_z)):
                row = np.zeros(nv, dtype=np.float64)
                row[ax] = wt
                j_list.append(row)
            for ax in (3, 4, 5):
                row = np.zeros(nv, dtype=np.float64)
                row[ax] = cfg.w_root_rot
                j_list.append(row)

        # Joint fidelity (14 DOFs)
        j_err = q_cur[t, 7:21] - q_orig[t, 7:21]
        r_list.extend((w_j_fid * j_err).tolist())
        if need_jac:
            jf_block = np.zeros((14, nv), dtype=np.float64)
            jf_block[np.arange(14), np.arange(6, 20)] = w_j_fid
            for r_i in range(14):
                j_list.append(jf_block[r_i])

        # 4. Active-set joint hard-limit hinges
        q14 = q_cur[t, 7:21]
        below = q14 < q_lo
        above = q14 > q_hi
        if np.any(below) or np.any(above):
            for j in np.flatnonzero(below):
                r_list.append(cfg.w_jlim * (q14[j] - q_lo[j]))
                if need_jac:
                    row = np.zeros(nv, dtype=np.float64)
                    row[6 + j] = cfg.w_jlim
                    j_list.append(row)
            for j in np.flatnonzero(above):
                r_list.append(cfg.w_jlim * (q14[j] - q_hi[j]))
                if need_jac:
                    row = np.zeros(nv, dtype=np.float64)
                    row[6 + j] = cfg.w_jlim
                    j_list.append(row)

        _add_frame_rows(t, np.asarray(r_list, dtype=np.float64), np.vstack(j_list) if need_jac else None)

        # 5. LIPM ZMP horizontal support-polygon hinge (couples t-1, t, t+1)
        if 0 < t < n - 1 and (lc or rc):
            zmp_xy = (1.0 + 2.0 * alpha) * com_pos[t, :2] - alpha * com_pos[t - 1, :2] - alpha * com_pos[t + 1, :2]
            ex_zmp = _project_support_polygon(
                zmp_xy, foot_pos[t, 0, :2], foot_pos[t, 1, :2], lc, rc, cfg.zmp_support_margin_m
            )
            if abs(ex_zmp[0]) > 1e-9 or abs(ex_zmp[1]) > 1e-9:
                r_zmp = cfg.w_zmp * ex_zmp
                if need_jac:
                    combos = [
                        (t, cfg.w_zmp * (1.0 + 2.0 * alpha), jac_com[t, :2]),
                        (t - 1, -cfg.w_zmp * alpha, jac_com[t - 1, :2]),
                        (t + 1, -cfg.w_zmp * alpha, jac_com[t + 1, :2]),
                    ]
                    _add_linear_combo_rows(combos, r_zmp)
                else:
                    _add_linear_combo_rows([], r_zmp)

    # 6. Active-set XL330 slew-rate hinges: |q[t+1, 7+j] - q[t, 7+j]| <= max_slew_rad_per_tick
    if n > 1:
        dq_all = q_cur[1:, 7:21] - q_cur[:-1, 7:21]
        ts, js = np.nonzero(np.abs(dq_all) > cfg.max_slew_rad_per_tick)
        if len(ts) > 0:
            excess = dq_all[ts, js] - np.sign(dq_all[ts, js]) * cfg.max_slew_rad_per_tick
            r_slew = cfg.w_slew * excess
            res_chunks.append(r_slew)
            if need_jac:
                m = len(ts)
                r_ids = np.arange(row_cursor, row_cursor + m, dtype=np.int32)
                for sign, frame_arr in ((1.0, ts + 1), (-1.0, ts)):
                    cols = (b_idx[frame_arr] * nv + (6 + js)[:, None]).reshape(-1)
                    vals = (sign * cfg.w_slew * b_val[frame_arr]).reshape(-1)
                    rows = np.repeat(r_ids, s_nnz)
                    row_chunks.append(rows)
                    col_chunks.append(cols)
                    val_chunks.append(vals)
            row_cursor += len(ts)

    # 6b. Active-set root XY step-speed hinges: ||p[t+1,:2] - p[t,:2]|| <= max_root_step_m
    if n > 1 and cfg.w_root_step > 0.0:
        dxy_root = q_cur[1:, :2] - q_cur[:-1, :2]
        r_step = np.linalg.norm(dxy_root, axis=1)
        ts_r = np.flatnonzero(r_step > cfg.max_root_step_m)
        if len(ts_r) > 0:
            scale_ex = (r_step[ts_r] - cfg.max_root_step_m) / r_step[ts_r]
            ex_xy = dxy_root[ts_r] * scale_ex[:, None]
            r_rstep = (cfg.w_root_step * ex_xy).reshape(-1)
            res_chunks.append(r_rstep)
            if need_jac:
                m_t = len(ts_r)
                r_ids_x = np.arange(row_cursor, row_cursor + 2 * m_t, 2, dtype=np.int32)
                r_ids_y = r_ids_x + 1
                for sign, frame_arr in ((1.0, ts_r + 1), (-1.0, ts_r)):
                    vals_b = (sign * cfg.w_root_step * b_val[frame_arr]).reshape(-1)
                    row_chunks.append(np.repeat(r_ids_x, s_nnz))
                    col_chunks.append((b_idx[frame_arr] * nv + 0).reshape(-1))
                    val_chunks.append(vals_b)
                    row_chunks.append(np.repeat(r_ids_y, s_nnz))
                    col_chunks.append((b_idx[frame_arr] * nv + 1).reshape(-1))
                    val_chunks.append(vals_b)
            row_cursor += len(r_rstep)

    # 7. B-spline control-point second-difference smoothness (low-frequency displacement prior)
    if k_ctrl >= 3:
        acc_c = C[2:] - 2.0 * C[1:-1] + C[:-2]  # (K-2, nv)
        # Keep smoothness gentle on root XY/yaw while damping high-frequency joint jitter
        w_acc = np.full(nv, cfg.w_smooth_acc, dtype=np.float64)
        w_acc[:2] = 0.5 * cfg.w_smooth_acc
        w_acc[5] = 0.5 * cfg.w_smooth_acc
        r_acc = (acc_c * w_acc[None, :]).reshape(-1)
        res_chunks.append(r_acc)
        if need_jac:
            ks = np.arange(k_ctrl - 2, dtype=np.int32)
            js_v = np.arange(nv, dtype=np.int32)
            kk, jj = np.meshgrid(ks, js_v, indexing="ij")
            kk = kk.reshape(-1)
            jj = jj.reshape(-1)
            r_ids = np.arange(row_cursor, row_cursor + len(kk), dtype=np.int32)
            w_flat = w_acc[jj]
            for dk, coef in ((0, 1.0), (1, -2.0), (2, 1.0)):
                row_chunks.append(r_ids)
                col_chunks.append((kk + dk) * nv + jj)
                val_chunks.append(coef * w_flat)
        row_cursor += len(r_acc)

    r_all = np.concatenate(res_chunks) if res_chunks else np.zeros(0, dtype=np.float64)
    cost = 0.5 * float(np.dot(r_all, r_all))
    if not need_jac:
        return cost, r_all, None

    J = csc_matrix(
        (np.concatenate(val_chunks), (np.concatenate(row_chunks), np.concatenate(col_chunks))),
        shape=(row_cursor, n_vars),
    )
    return cost, r_all, J


def optimize_clip_spacetime_bspline(
    qpos: np.ndarray,
    *,
    xml_path: Path | str = ROBOT_XML,
    config: SpacetimeBSplineConfig | None = None,
    model: mujoco.MjModel | None = None,
) -> SpacetimeOptimizationResult:
    """Run coarse-to-fine spacetime cubic B-spline displacement optimization on a ``(N, 21)`` clip."""
    t_start = time.perf_counter()
    cfg = config or SpacetimeBSplineConfig()
    if model is None:
        model = _get_cached_model(xml_path)
    data = mujoco.MjData(model)
    tid = int(model.body("trunk_base").id)
    lf_sid = int(model.site("left_foot").id)
    rf_sid = int(model.site("right_foot").id)

    q_orig = np.asarray(qpos, dtype=np.float64)[:, :21].copy()
    n = len(q_orig)
    q_lo = JOINT_LOWER_14.astype(np.float64)
    q_hi = JOINT_UPPER_14.astype(np.float64)

    before_metrics = evaluate_clip_kinematic_quality(q_orig, ref_qpos=q_orig, model=model, config=cfg, max_slew_rad=cfg.eval_slew_limit_rad)
    if n < 2:
        qvel_j, grav_ref, fz_ref, fc_ref, rvel, _, _, _ = _compute_fk_arrays(q_orig, model, data, tid, lf_sid, rf_sid, cfg)
        return SpacetimeOptimizationResult(
            qpos=q_orig.astype(np.float32),
            qvel_j=qvel_j,
            grav_ref=grav_ref,
            foot_z_ref=fz_ref,
            foot_contact_ref=fc_ref,
            root_vel_local=rvel,
            before=before_metrics,
            after=before_metrics,
            solve_time_s=round(time.perf_counter() - t_start, 4),
            passes_run=0,
        )

    anchors = _compute_froude_root_and_stance_anchors(q_orig, model, data, lf_sid, rf_sid, cfg)

    # Despike isolated 1-frame joint glitches for seeding & fidelity target (keep before/after evaluated on q_orig)
    q_fid_ref = q_orig.copy()
    q_fid_ref[:, 7:21] = _despike_isolated_joint_glitches(q_orig[:, 7:21], cfg.dt)

    # Seed with Froude-smoothed root XY and box-clamped despiked joints so LM starts cleanly inside envelope
    q_cur = q_fid_ref.copy()
    q_cur[:, :2] = anchors["root_xy_target"]
    q_cur[:, 7:21] = np.clip(q_cur[:, 7:21], q_lo[None, :], q_hi[None, :])

    # 2-level Lee & Shin (1999) hierarchical coarse-to-fine B-spline optimization
    levels: list[tuple[int, int]] = []
    if n >= 16 and cfg.coarse_iters > 0:
        levels.append((cfg.coarse_knot_stride, cfg.coarse_iters))
    if cfg.fine_iters > 0:
        levels.append((cfg.fine_knot_stride, cfg.fine_iters))

    nv = model.nv
    passes_run = 0
    for stride, max_iters in levels:
        passes_run += 1
        B = build_cubic_bspline_basis(n, stride)
        b_idx, b_val = _evaluate_basis_support(B)
        k_ctrl = B.shape[1]
        C = np.zeros((k_ctrl, nv), dtype=np.float64)
        q_base = q_cur.copy()
        lm = float(cfg.lm_damping)

        cost, r_vec, J = _assemble_residuals_and_jacobian(
            q_cur, q_fid_ref, C, B, b_idx, b_val, anchors, model, data, lf_sid, rf_sid, cfg, q_lo, q_hi, need_jac=True
        )
        assert J is not None

        for _ in range(max_iters):
            JTJ = (J.T @ J).tocsc()
            g = J.T @ r_vec
            diag = JTJ.diagonal()
            accepted = False
            for _bt in range(4):
                damp = csc_matrix(
                    (lm * (diag + 1e-4) + 1e-6, (np.arange(k_ctrl * nv), np.arange(k_ctrl * nv))),
                    shape=JTJ.shape,
                )
                step = spsolve(JTJ + damp, -g)
                if not np.all(np.isfinite(step)):
                    lm = min(lm * 5.0, 1e6)
                    continue
                C_try = C + step.reshape(k_ctrl, nv)
                q_try = _integrate_displacement(q_base, B, C_try, model)
                cost_try, _, _ = _assemble_residuals_and_jacobian(
                    q_try, q_fid_ref, C_try, B, b_idx, b_val, anchors, model, data, lf_sid, rf_sid, cfg, q_lo, q_hi, need_jac=False
                )
                if cost_try < cost * (1.0 - 1e-6):
                    rel_improv = (cost - cost_try) / max(1e-9, cost)
                    C = C_try
                    q_cur = q_try
                    cost = cost_try
                    lm = max(lm * 0.45, 1e-5)
                    accepted = True
                    if rel_improv < 1e-3:
                        # Converged cleanly at this resolution level
                        accepted = False
                        rel_stop = True
                    else:
                        rel_stop = False
                    break
                lm = min(lm * 4.0, 1e6)
                rel_stop = False
            if accepted:
                cost, r_vec, J = _assemble_residuals_and_jacobian(
                    q_cur, q_fid_ref, C, B, b_idx, b_val, anchors, model, data, lf_sid, rf_sid, cfg, q_lo, q_hi, need_jac=True
                )
                assert J is not None
            else:
                break

    # Guaranteed zero-phase hard joint-limit & XL330 slew-rate projection, followed by a
    # coupled post-slew floating-base polish (corrects ONLY q_cur[:, 0:3] so certified
    # <= max_slew_rad_per_tick joint trajectories remain untouched!).
    if cfg.enforce_hard_slew_projection:
        q_cur[:, 7:21] = _project_hard_joint_and_slew_limits(q_cur[:, 7:21], q_lo, q_hi, cfg.max_slew_rad_per_tick)
        ct = anchors["contact"] > 0.5
        anchor_xy = anchors["pin_xy"]
        dxy_corr = np.zeros((n, 2), dtype=np.float64)
        stance_z: list[float] = []
        for t in range(n):
            if ct[t, 0] or ct[t, 1]:
                data.qpos[:21] = q_cur[t, :21]
                mujoco.mj_kinematics(model, data)
                errs_xy: list[np.ndarray] = []
                if ct[t, 0]:
                    stance_z.append(float(data.site_xpos[lf_sid][2]))
                    errs_xy.append(anchor_xy[t, 0] - data.site_xpos[lf_sid][:2])
                if ct[t, 1]:
                    stance_z.append(float(data.site_xpos[rf_sid][2]))
                    errs_xy.append(anchor_xy[t, 1] - data.site_xpos[rf_sid][:2])
                if errs_xy:
                    dxy_corr[t] = np.mean(errs_xy, axis=0)
        # Smooth the tiny post-slew XY correction broadly so root velocity stays C1 and teleport-free
        if np.max(np.abs(dxy_corr)) > 1e-4:
            if n >= 7:
                dxy_corr = gaussian_filter1d(dxy_corr, sigma=5.0, axis=0, mode="nearest")
            q_cur[:, :2] += np.clip(dxy_corr, -0.008, 0.008)
        if stance_z:
            dz_shift = cfg.sole_height_m - float(np.median(stance_z))
            if abs(dz_shift) > 0.001:
                q_cur[:, 2] += dz_shift

    # Compute 100% FK-consistent output arrays
    qvel_j, grav_ref, fz_ref, fc_ref, rvel, _, _, _ = _compute_fk_arrays(q_cur, model, data, tid, lf_sid, rf_sid, cfg)
    after_metrics = evaluate_clip_kinematic_quality(q_cur, ref_qpos=q_orig, model=model, config=cfg, max_slew_rad=cfg.eval_slew_limit_rad)

    return SpacetimeOptimizationResult(
        qpos=q_cur.astype(np.float32),
        qvel_j=qvel_j,
        grav_ref=grav_ref,
        foot_z_ref=fz_ref,
        foot_contact_ref=fc_ref,
        root_vel_local=rvel,
        before=before_metrics,
        after=after_metrics,
        solve_time_s=round(time.perf_counter() - t_start, 4),
        passes_run=passes_run,
    )
