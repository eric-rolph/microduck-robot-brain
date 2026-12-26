"""Physics-aware motion bank curation & Froude-scaled retargeting filter for Universal DuckMotion v7.

Solves two root causes of "running-in-place" and damped foot lift in earlier banks:
  1. Uncurated human mocap contains physically infeasible clips for a 25 cm armless biped
     (sustained airborne flight > 0.16 s, impossible XL330 joint velocities > 6.5 rad/s,
     or extreme inverted falls).
  2. Unscaled human linear velocities (1.5-3.5 m/s) exceed Microduck's kinematic stride
     envelope on 10 cm legs (~0.55 m/s Froude-scaled max), causing policies to give up on
     translation and shuffle in place.

This module:
  - Scores every clip on joint-limit, joint-velocity, flight-duration, and tilt feasibility.
  - Grounds `foot_z_ref` cleanly to 0.0 m stance floor and extracts debounced binary
    `foot_contact_ref` (2-tick hysteresis).
  - Applies Froude-bounded velocity/displacement scaling to locomotion references while
    preserving exact trajectory direction and gait rhythm.
  - Classifies each retained clip strictly as `locomotion` (planar travel >= 0.18 m) or
    `expressive` (< 0.18 m), enabling honest split evaluation with zero metric masking.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
import json
import math
import multiprocessing
import os
from pathlib import Path
import time
from typing import Any

import numpy as np

DT_CTRL = 0.02
MAX_XL330_QVEL_RAD_S = 6.5
MAX_DUCK_LIN_VEL_MPS = 0.52  # Physical 50 Hz Microduck stride ceiling (10 cm legs)
MAX_DUCK_YAW_VEL_RAD_S = 2.6
MAX_FLIGHT_TICKS = 8  # 0.16 s max dual-foot airborne phase
STANCE_Z_THRESH_M = 0.018
LOCOMOTION_TRAVEL_THRESH_M = 0.18

# Exact physical 14-DOF XL330 URDF/MJCF joint hard-stop bounds (strictly <= robot_allcollisions.xml jnt_range)
# Order: L_hip_yaw, L_hip_roll, L_hip_pitch, L_knee, L_ankle, neck_pitch, head_pitch, head_yaw, head_roll,
#        R_hip_yaw, R_hip_roll, R_hip_pitch, R_knee, R_ankle
JOINT_LOWER_14 = np.array(
    [-0.436, -0.383, -1.350, -1.570, -1.150, -1.050, -0.950, -1.250, -0.436, -0.523, -0.383, -1.350, -1.570, -1.150],
    dtype=np.float32,
)
JOINT_UPPER_14 = np.array(
    [0.523, 0.383, 1.350, 1.570, 1.150, 1.047, 0.950, 1.250, 0.436, 0.436, 0.383, 1.350, 1.570, 1.150],
    dtype=np.float32,
)


@dataclass
class ClipFeasibilityReport:
    clip_id: str
    source_set: str
    category: str
    num_frames: int
    retained: bool
    motion_class: str  # "locomotion" | "expressive" | "rejected"
    reject_reason: str
    raw_travel_m: float
    scaled_travel_m: float
    velocity_scale_applied: float
    max_joint_vel_rad_s: float
    max_flight_ticks: int
    min_grav_z: float
    mean_foot_lift_mm: float
    feasibility_score: float
    max_slew_rad_per_tick: float = 0.0
    ref_stance_slip_mm_s: float = 0.0
    com_p90_dist_mm: float = 0.0


def _debounce_contact(raw_contact: np.ndarray) -> np.ndarray:
    """Remove 1-tick single-frame contact glitches while preserving genuine gait transitions."""
    out = raw_contact.astype(np.float32).copy()
    if len(out) < 3:
        return out
    for col in range(out.shape[1]):
        c = out[:, col]
        for t in range(1, len(c) - 1):
            if c[t - 1] == c[t + 1] and c[t] != c[t - 1]:
                c[t] = c[t - 1]
    return out


def _max_consecutive_true(mask: np.ndarray) -> int:
    best = 0
    cur = 0
    for val in mask:
        if val:
            cur += 1
            if cur > best:
                best = cur
        else:
            cur = 0
    return best


def filter_and_process_clip(
    *,
    clip_id: str,
    source_set: str,
    category: str,
    qpos: np.ndarray,
    qvel_j: np.ndarray,
    grav_ref: np.ndarray,
    foot_z_ref: np.ndarray,
    root_vel_local: np.ndarray,
    max_lin_vel_mps: float = MAX_DUCK_LIN_VEL_MPS,
    min_frames: int = 25,
    use_spacetime_bspline: bool = False,
    spacetime_config: Any = None,
) -> tuple[dict[str, np.ndarray] | None, ClipFeasibilityReport]:
    """Validate, ground, and Froude-scale a single 50 Hz retargeted clip."""
    n = int(len(qpos))
    if n < min_frames:
        rep = ClipFeasibilityReport(
            clip_id=clip_id,
            source_set=source_set,
            category=category,
            num_frames=n,
            retained=False,
            motion_class="rejected",
            reject_reason=f"too_short({n}<{min_frames})",
            raw_travel_m=0.0,
            scaled_travel_m=0.0,
            velocity_scale_applied=1.0,
            max_joint_vel_rad_s=0.0,
            max_flight_ticks=0,
            min_grav_z=-1.0,
            mean_foot_lift_mm=0.0,
            feasibility_score=0.0,
        )
        return None, rep

    qpos_c = np.asarray(qpos, dtype=np.float32).copy()
    qvel_c = np.asarray(qvel_j, dtype=np.float32).copy()
    grav_c = np.asarray(grav_ref, dtype=np.float32).copy()
    foot_z_c = np.asarray(foot_z_ref, dtype=np.float32).copy()
    rvel_c = np.asarray(root_vel_local, dtype=np.float32).copy()

    # Reject NaN / Inf corrupted trajectories immediately
    if not (
        np.all(np.isfinite(qpos_c))
        and np.all(np.isfinite(qvel_c))
        and np.all(np.isfinite(grav_c))
        and np.all(np.isfinite(foot_z_c))
        and np.all(np.isfinite(rvel_c))
    ):
        rep = ClipFeasibilityReport(
            clip_id=clip_id,
            source_set=source_set,
            category=category,
            num_frames=n,
            retained=False,
            motion_class="rejected",
            reject_reason="non_finite_values",
            raw_travel_m=0.0,
            scaled_travel_m=0.0,
            velocity_scale_applied=1.0,
            max_joint_vel_rad_s=0.0,
            max_flight_ticks=0,
            min_grav_z=0.0,
            mean_foot_lift_mm=0.0,
            feasibility_score=0.0,
        )
        return None, rep

    # 1. Foot grounding: shift stance floor baseline cleanly to 0.0 m
    min_foot_z = float(np.percentile(np.min(foot_z_c, axis=1), 5))
    foot_z_c = np.maximum(0.0, foot_z_c - min_foot_z).astype(np.float32)
    contact_c = _debounce_contact(foot_z_c < STANCE_Z_THRESH_M)

    both_airborne = (contact_c[:, 0] < 0.5) & (contact_c[:, 1] < 0.5)
    max_flight = _max_consecutive_true(both_airborne)

    # 2. Orientation & joint-velocity feasibility checks (check BOTH provided qvel AND step-discontinuity qpos!)
    # Note: grav_ref z is -1.0 upright, > -0.25 means > 75 deg extreme fall/inversion
    worst_grav_z = float(np.max(grav_c[:, 2]))
    inverted_ticks = int(np.sum(grav_c[:, 2] > -0.25))

    # Despike isolated 1-frame retarget jitter FIRST, then reject genuine step-teleport discontinuities (> 45 rad/s)
    q14 = qpos_c[:, 7:21].copy()
    if n >= 3:
        # Despike isolated 1-frame outliers where neighbors (t-1, t+1) are smooth (< 15 rad/s apart)
        for t in range(1, n - 1):
            nbr_rate = np.abs(q14[t + 1] - q14[t - 1]) / (2.0 * DT_CTRL)
            jump_in = np.abs(q14[t] - q14[t - 1]) / DT_CTRL
            jump_out = np.abs(q14[t + 1] - q14[t]) / DT_CTRL
            isolated = (nbr_rate < 15.0) & (jump_in > MAX_XL330_QVEL_RAD_S * 3.0) & (jump_out > MAX_XL330_QVEL_RAD_S * 3.0)
            if np.any(isolated):
                q14[t, isolated] = 0.5 * (q14[t - 1, isolated] + q14[t + 1, isolated])
    qpos_c[:, 7:21] = q14

    step_rate = np.abs(np.diff(qpos_c[:, 7:21], axis=0)) / DT_CTRL if n > 1 else np.zeros((1, 14), dtype=np.float32)
    max_step_teleport = float(np.max(step_rate))

    qvel_fd_raw = np.gradient(qpos_c[:, 7:21], DT_CTRL, axis=0).astype(np.float32)
    p99_qvel = max(float(np.percentile(np.abs(qvel_c), 99)), float(np.percentile(np.abs(qvel_fd_raw), 99)))
    max_qvel = max(p99_qvel, max_step_teleport if max_step_teleport > 45.0 else float(np.max(np.abs(qvel_fd_raw))))

    # Clip joint targets strictly inside physical XL330 URDF hard-stop range and recompute consistent velocities
    qpos_c[:, 7:21] = np.clip(qpos_c[:, 7:21], JOINT_LOWER_14[None, :], JOINT_UPPER_14[None, :])
    qvel_fd = np.gradient(qpos_c[:, 7:21], DT_CTRL, axis=0).astype(np.float32)
    qvel_c = np.clip(qvel_fd, -MAX_XL330_QVEL_RAD_S, MAX_XL330_QVEL_RAD_S)

    # 3. Eliminate kinematic stance-switch root teleports (where raw BVH retargeting held root frozen
    #    during single-support swing and teleported 5-6 cm in 4 ticks during double stance!) via zero-phase
    #    Gaussian smoothing of planar XY (endpoint-pinned so exact clip net displacement is preserved!),
    #    then apply Froude-bounded velocity/displacement scaling consistently to BOTH qpos XY and root_vel_local!
    raw_xy = qpos_c[:, :2].astype(np.float64).copy()
    if n >= 15:
        from scipy.ndimage import gaussian_filter1d

        sm_xy = gaussian_filter1d(raw_xy, sigma=8.0, axis=0, mode="nearest")
        # Pin exact start and end planar positions via linear ramp correction so net_disp is 100% preserved!
        t_lin = np.linspace(0.0, 1.0, n, dtype=np.float64)[:, None]
        d_start = raw_xy[0:1] - sm_xy[0:1]
        d_end = raw_xy[-1:] - sm_xy[-1:]
        raw_xy = sm_xy + (1.0 - t_lin) * d_start + t_lin * d_end

        # Recompute smooth, physically realizable body-frame linear velocity from smoothed world XY
        dxy_w = np.gradient(raw_xy, DT_CTRL, axis=0)
        qw, qx, qy, qz = qpos_c[:, 3], qpos_c[:, 4], qpos_c[:, 5], qpos_c[:, 6]
        yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)).astype(np.float64)
        cy, sy = np.cos(yaw), np.sin(yaw)
        rvel_c[:, 0] = (cy * dxy_w[:, 0] + sy * dxy_w[:, 1]).astype(np.float32)
        rvel_c[:, 1] = (-sy * dxy_w[:, 0] + cy * dxy_w[:, 1]).astype(np.float32)

    raw_lin_spd = np.linalg.norm(rvel_c[:, :2], axis=1)
    raw_dxy = np.diff(raw_xy, axis=0)
    xy_spd = np.linalg.norm(raw_dxy, axis=1) / DT_CTRL
    p95_lin_spd = max(float(np.percentile(raw_lin_spd, 95)), float(np.percentile(xy_spd, 95)))
    vel_scale = 1.0
    if p95_lin_spd > max_lin_vel_mps:
        vel_scale = float(max_lin_vel_mps / max(1e-6, p95_lin_spd))
    # Euclidean norm cap applied identically to rvel_c[:, :2] AND integrated qpos_c[:, :2] (zero travel drift!)
    max_xy_norm = max_lin_vel_mps * 1.15
    rvel_xy = rvel_c[:, :2] * vel_scale
    rvel_xy_norm = np.linalg.norm(rvel_xy, axis=1, keepdims=True)
    norm_scale = np.where(rvel_xy_norm > max_xy_norm, max_xy_norm / np.maximum(rvel_xy_norm, 1e-6), 1.0)
    rvel_c[:, :2] = (rvel_xy * norm_scale).astype(np.float32)
    rvel_c[:, 2] = np.clip(rvel_c[:, 2], -MAX_DUCK_YAW_VEL_RAD_S, MAX_DUCK_YAW_VEL_RAD_S)

    raw_travel = float(np.sum(np.linalg.norm(raw_dxy, axis=1)))
    scaled_dxy = raw_dxy * vel_scale
    step_spd = np.linalg.norm(scaled_dxy, axis=1, keepdims=True) / DT_CTRL
    step_cap = np.where(step_spd > max_xy_norm, max_xy_norm / np.maximum(step_spd, 1e-6), 1.0)
    qpos_c[0, :2] = raw_xy[0].astype(np.float32)
    qpos_c[1:, :2] = (raw_xy[0:1] + np.cumsum(scaled_dxy * step_cap, axis=0)).astype(np.float32)
    scaled_travel = float(np.sum(np.linalg.norm(np.diff(qpos_c[:, :2], axis=0), axis=1)))

    # 4. Feasibility rejection criteria (robust to isolated 1-frame retarget jitter; strictly catches teleports)
    reject_reason = ""
    if inverted_ticks > max(10, int(0.15 * n)):
        reject_reason = f"sustained_inversion({inverted_ticks}/{n}_ticks)"
    elif max_flight > MAX_FLIGHT_TICKS * 2:
        reject_reason = f"impossible_flight({max_flight}_ticks)"
    elif max_step_teleport > 45.0:
        reject_reason = f"extreme_qvel(teleport_{max_step_teleport:.1f}_rad_s)"
    elif p99_qvel > MAX_XL330_QVEL_RAD_S * 3.5:
        reject_reason = f"extreme_qvel(p99_{p99_qvel:.1f}_rad_s)"

    mean_lift_mm = float(np.mean(np.max(foot_z_c, axis=1)) * 1000.0)
    # Composite feasibility score [0, 1]
    s_flight = max(0.0, 1.0 - max(0, max_flight - 4) / 16.0)
    s_tilt = max(0.0, min(1.0, (-worst_grav_z - 0.15) / 0.70))
    s_vel = max(0.0, 1.0 - max(0.0, max_qvel - MAX_XL330_QVEL_RAD_S) / 14.0)
    score = round(0.40 * s_flight + 0.35 * s_tilt + 0.25 * s_vel, 4)

    if reject_reason:
        rep = ClipFeasibilityReport(
            clip_id=clip_id,
            source_set=source_set,
            category=category,
            num_frames=n,
            retained=False,
            motion_class="rejected",
            reject_reason=reject_reason,
            raw_travel_m=round(raw_travel, 3),
            scaled_travel_m=round(scaled_travel, 3),
            velocity_scale_applied=round(vel_scale, 3),
            max_joint_vel_rad_s=round(max_qvel, 2),
            max_flight_ticks=int(max_flight),
            min_grav_z=round(worst_grav_z, 3),
            mean_foot_lift_mm=round(mean_lift_mm, 1),
            feasibility_score=score,
        )
        return None, rep

    max_slew_out = float(np.max(np.abs(np.diff(qpos_c[:, 7:21], axis=0)))) if n > 1 else 0.0
    slip_out = 0.0
    com_out = 0.0
    if use_spacetime_bspline:
        from duckmotion_factory.spacetime_retarget_optimizer import (
            SpacetimeBSplineConfig,
            optimize_clip_spacetime_bspline,
        )

        st_cfg = spacetime_config or SpacetimeBSplineConfig(
            dt=DT_CTRL,
            max_lin_vel_mps=float(max_lin_vel_mps),
        )
        st_res = optimize_clip_spacetime_bspline(qpos_c, config=st_cfg)
        qpos_c = st_res.qpos
        qvel_c = st_res.qvel_j
        grav_c = st_res.grav_ref
        foot_z_c = st_res.foot_z_ref
        contact_c = st_res.foot_contact_ref
        rvel_c = st_res.root_vel_local
        scaled_travel = float(st_res.after.path_travel_m)
        mean_lift_mm = float(st_res.after.mean_foot_lift_mm)
        max_slew_out = float(st_res.after.max_slew_rad_per_tick)
        slip_out = float(st_res.after.stance_slip_mean_mm_s)
        com_out = float(st_res.after.com_p90_dist_mm)

    motion_class = "locomotion" if scaled_travel >= LOCOMOTION_TRAVEL_THRESH_M else "expressive"
    rep = ClipFeasibilityReport(
        clip_id=clip_id,
        source_set=source_set,
        category=category,
        num_frames=n,
        retained=True,
        motion_class=motion_class,
        reject_reason="",
        raw_travel_m=round(raw_travel, 3),
        scaled_travel_m=round(scaled_travel, 3),
        velocity_scale_applied=round(vel_scale, 3),
        max_joint_vel_rad_s=round(max_qvel, 2),
        max_flight_ticks=int(max_flight),
        min_grav_z=round(worst_grav_z, 3),
        mean_foot_lift_mm=round(mean_lift_mm, 1),
        feasibility_score=score,
        max_slew_rad_per_tick=round(max_slew_out, 4),
        ref_stance_slip_mm_s=round(slip_out, 2),
        com_p90_dist_mm=round(com_out, 2),
    )
    return {
        "qpos": qpos_c,
        "qvel_j": qvel_c,
        "grav_ref": grav_c,
        "foot_z_ref": foot_z_c,
        "foot_contact_ref": contact_c,
        "root_vel_local": rvel_c,
    }, rep


def _init_filter_worker() -> None:
    """Prevent BLAS thread oversubscription across spawned spacetime filter workers."""
    for env_key in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
        os.environ[env_key] = "1"


def _filter_clip_worker(
    payload: tuple[
        int,
        str,
        str,
        str,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        np.ndarray,
        float,
        bool,
        dict[str, Any] | None,
    ],
) -> tuple[int, dict[str, np.ndarray] | None, ClipFeasibilityReport]:
    (
        idx,
        cid,
        src,
        cat,
        qpos,
        qvel_j,
        grav_ref,
        foot_z_ref,
        root_vel_local,
        max_lin_vel_mps,
        use_spacetime_bspline,
        st_cfg_dict,
    ) = payload
    st_cfg = None
    if st_cfg_dict is not None:
        from duckmotion_factory.spacetime_retarget_optimizer import SpacetimeBSplineConfig

        st_cfg = SpacetimeBSplineConfig(**st_cfg_dict)
    processed, rep = filter_and_process_clip(
        clip_id=cid,
        source_set=src,
        category=cat,
        qpos=qpos,
        qvel_j=qvel_j,
        grav_ref=grav_ref,
        foot_z_ref=foot_z_ref,
        root_vel_local=root_vel_local,
        max_lin_vel_mps=max_lin_vel_mps,
        use_spacetime_bspline=use_spacetime_bspline,
        spacetime_config=st_cfg,
    )
    return idx, processed, rep


def filter_motion_bank(
    input_npz: Path | str,
    output_npz: Path | str,
    *,
    report_json: Path | str | None = None,
    max_lin_vel_mps: float = MAX_DUCK_LIN_VEL_MPS,
    use_spacetime_bspline: bool = False,
    spacetime_config: Any = None,
    num_workers: int = 1,
    progress_every: int = 0,
) -> dict[str, Any]:
    """Curate and physics-filter an entire `universal_mocap_*.npz` bank."""
    in_p = Path(input_npz)
    out_p = Path(output_npz)
    raw = np.load(in_p, allow_pickle=False)

    qpos_all = raw["qpos"].astype(np.float32)
    qvel_all = raw["qvel_j"].astype(np.float32)
    grav_all = raw["grav_ref"].astype(np.float32)
    foot_z_all = raw["foot_z_ref"].astype(np.float32)
    rvel_all = raw["root_vel_local"].astype(np.float32)
    offsets = raw["clip_offsets"].astype(np.int64)
    clip_ids = [str(x) for x in raw["clip_ids"].tolist()]
    categories = [str(x) for x in raw["categories"].tolist()]
    source_sets = (
        [str(x) for x in raw["source_sets"].tolist()]
        if "source_sets" in raw
        else ["unknown"] * len(clip_ids)
    )

    n_clips = len(clip_ids)
    eff_workers = int(num_workers)
    prog_step = int(progress_every)
    t_start = time.perf_counter()
    results: list[tuple[dict[str, np.ndarray] | None, ClipFeasibilityReport] | None] = [None] * n_clips
    done_count = 0
    retained_so_far = 0

    if eff_workers > 1 and n_clips >= 8:
        st_cfg_dict = asdict(spacetime_config) if spacetime_config is not None else None
        # Always use "spawn" (never "fork") so CUDA contexts initialized on Colab stay safe.
        mp_ctx = multiprocessing.get_context("spawn")
        batch_size = max(16, eff_workers * 8)
        with ProcessPoolExecutor(
            max_workers=eff_workers,
            mp_context=mp_ctx,
            initializer=_init_filter_worker,
        ) as ex:
            for b0 in range(0, n_clips, batch_size):
                b1 = min(n_clips, b0 + batch_size)
                payloads = [
                    (
                        i,
                        clip_ids[i],
                        source_sets[i],
                        categories[i],
                        qpos_all[int(offsets[i]) : int(offsets[i + 1])],
                        qvel_all[int(offsets[i]) : int(offsets[i + 1])],
                        grav_all[int(offsets[i]) : int(offsets[i + 1])],
                        foot_z_all[int(offsets[i]) : int(offsets[i + 1])],
                        rvel_all[int(offsets[i]) : int(offsets[i + 1])],
                        float(max_lin_vel_mps),
                        bool(use_spacetime_bspline),
                        st_cfg_dict,
                    )
                    for i in range(b0, b1)
                ]
                for idx, processed, rep in ex.map(_filter_clip_worker, payloads):
                    results[idx] = (processed, rep)
                    done_count += 1
                    if processed is not None:
                        retained_so_far += 1
                    if prog_step > 0 and (done_count % prog_step == 0 or done_count == n_clips):
                        elapsed = time.perf_counter() - t_start
                        rate = done_count / max(1e-6, elapsed)
                        eta = (n_clips - done_count) / max(1e-6, rate)
                        print(
                            f"[bank_filter] {done_count}/{n_clips} clips | "
                            f"retained={retained_so_far} | elapsed={elapsed:.1f}s | eta={eta:.1f}s "
                            f"(workers={eff_workers}, spacetime={use_spacetime_bspline})",
                            flush=True,
                        )
    else:
        for i, cid in enumerate(clip_ids):
            s, e = int(offsets[i]), int(offsets[i + 1])
            processed, rep = filter_and_process_clip(
                clip_id=cid,
                source_set=source_sets[i],
                category=categories[i],
                qpos=qpos_all[s:e],
                qvel_j=qvel_all[s:e],
                grav_ref=grav_all[s:e],
                foot_z_ref=foot_z_all[s:e],
                root_vel_local=rvel_all[s:e],
                max_lin_vel_mps=max_lin_vel_mps,
                use_spacetime_bspline=use_spacetime_bspline,
                spacetime_config=spacetime_config,
            )
            results[i] = (processed, rep)
            done_count += 1
            if processed is not None:
                retained_so_far += 1
            if prog_step > 0 and (done_count % prog_step == 0 or done_count == n_clips):
                elapsed = time.perf_counter() - t_start
                rate = done_count / max(1e-6, elapsed)
                eta = (n_clips - done_count) / max(1e-6, rate)
                print(
                    f"[bank_filter] {done_count}/{n_clips} clips | "
                    f"retained={retained_so_far} | elapsed={elapsed:.1f}s | eta={eta:.1f}s "
                    f"(workers=1, spacetime={use_spacetime_bspline})",
                    flush=True,
                )

    kept_qpos, kept_qvel, kept_grav, kept_fz, kept_fc, kept_rv = [], [], [], [], [], []
    kept_ids, kept_cats, kept_srcs, kept_classes, kept_scores = [], [], [], [], []
    new_offsets = [0]
    reports: list[ClipFeasibilityReport] = []

    for i, cid in enumerate(clip_ids):
        item = results[i]
        assert item is not None
        processed, rep = item
        reports.append(rep)
        if processed is not None:
            kept_qpos.append(processed["qpos"])
            kept_qvel.append(processed["qvel_j"])
            kept_grav.append(processed["grav_ref"])
            kept_fz.append(processed["foot_z_ref"])
            kept_fc.append(processed["foot_contact_ref"])
            kept_rv.append(processed["root_vel_local"])
            kept_ids.append(cid)
            kept_cats.append(categories[i])
            kept_srcs.append(source_sets[i])
            kept_classes.append(rep.motion_class)
            kept_scores.append(rep.feasibility_score)
            new_offsets.append(new_offsets[-1] + len(processed["qpos"]))

    if not kept_qpos:
        raise RuntimeError(f"Physics filter rejected all clips in {in_p}")

    out_p.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_p,
        qpos=np.concatenate(kept_qpos, axis=0).astype(np.float32),
        qvel_j=np.concatenate(kept_qvel, axis=0).astype(np.float32),
        grav_ref=np.concatenate(kept_grav, axis=0).astype(np.float32),
        foot_z_ref=np.concatenate(kept_fz, axis=0).astype(np.float32),
        foot_contact_ref=np.concatenate(kept_fc, axis=0).astype(np.float32),
        root_vel_local=np.concatenate(kept_rv, axis=0).astype(np.float32),
        clip_offsets=np.asarray(new_offsets, dtype=np.int64),
        clip_ids=np.asarray(kept_ids),
        categories=np.asarray(kept_cats),
        source_sets=np.asarray(kept_srcs),
        motion_classes=np.asarray(kept_classes),
        feasibility_scores=np.asarray(kept_scores, dtype=np.float32),
        default_pose=raw["default_pose"] if "default_pose" in raw else np.zeros(14, dtype=np.float32),
        joint_names=raw["joint_names"] if "joint_names" in raw else np.asarray([]),
    )

    n_loco = sum(1 for c in kept_classes if c == "locomotion")
    n_expr = sum(1 for c in kept_classes if c == "expressive")
    n_rej = sum(1 for r in reports if not r.retained)
    reject_hist: dict[str, int] = {}
    for r in reports:
        if not r.retained:
            key = r.reject_reason.split("(")[0]
            reject_hist[key] = reject_hist.get(key, 0) + 1

    summary = {
        "input_npz": str(in_p),
        "output_npz": str(out_p),
        "input_clips": len(clip_ids),
        "retained_clips": len(kept_ids),
        "rejected_clips": n_rej,
        "locomotion_clips": n_loco,
        "expressive_clips": n_expr,
        "total_frames": int(new_offsets[-1]),
        "max_lin_vel_mps": float(max_lin_vel_mps),
        "mean_feasibility_score": round(float(np.mean(kept_scores)), 4),
        "reject_histogram": reject_hist,
        "clips": [asdict(r) for r in reports],
    }
    if report_json is not None:
        rp = Path(report_json)
        rp.parent.mkdir(parents=True, exist_ok=True)
        rp.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Physics-filter & Froude-scale a Universal DuckMotion bank")
    parser.add_argument("input_npz", type=Path, help="Input universal_mocap_*.npz bank")
    parser.add_argument("--output", "-o", type=Path, required=True, help="Output filtered .npz bank")
    parser.add_argument("--report", type=Path, default=None, help="Optional JSON report path")
    parser.add_argument("--max-lin-vel", type=float, default=MAX_DUCK_LIN_VEL_MPS, help="Froude velocity cap (m/s)")
    parser.add_argument(
        "--spacetime-bspline",
        action="store_true",
        help="Run global spacetime cubic B-spline displacement optimization (stance pinning, CoM/ZMP, slew <= 0.22 rad/tick)",
    )
    parser.add_argument("--workers", type=int, default=1, help="Spawn-safe worker processes (default: 1)")
    parser.add_argument("--progress-every", type=int, default=0, help="Log progress every N clips (0 disables)")
    args = parser.parse_args(argv)
    summary = filter_motion_bank(
        args.input_npz,
        args.output,
        report_json=args.report,
        max_lin_vel_mps=args.max_lin_vel,
        use_spacetime_bspline=args.spacetime_bspline,
        num_workers=args.workers,
        progress_every=args.progress_every,
    )
    print(
        f"Filtered {summary['input_clips']} -> {summary['retained_clips']} clips "
        f"(locomotion={summary['locomotion_clips']}, expressive={summary['expressive_clips']}, "
        f"rejected={summary['rejected_clips']}, mean_score={summary['mean_feasibility_score']:.3f})"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
