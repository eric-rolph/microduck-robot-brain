"""Universal Multi-Motion DuckMotion Runtime Player (`98-D -> 14-D` v1/r2 AND `120-D -> 14-D` v3 5K).

Executes ANY of the 5,000+ retargeted human mocap clips (Bandai-Namco + Ubisoft LAFAN1 +
exptech/g1-moves) — OR any brand-new unseen `.bvh` file zero-shot — on Microduck 14-DOF
BAM M6 hardware / MuJoCo physics using ONE single ONNX policy!
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UNIVERSAL_V7_PI_ONNX: Path = ROOT / "models" / "universal_duckmotion" / "v7_pi_fast" / "universal_duckmotion_v7_pi_fast.onnx"
DEFAULT_UNIVERSAL_V5_ONNX: Path = ROOT / "models" / "universal_duckmotion" / "v5_expressive" / "universal_duckmotion_v5_expressive.onnx"
DEFAULT_UNIVERSAL_V4_ONNX: Path = ROOT / "models" / "universal_duckmotion" / "v4_mouth_v1" / "universal_duckmotion_v4_mouth_v1.onnx"
DEFAULT_UNIVERSAL_V4_PI_ONNX: Path = ROOT / "models" / "universal_duckmotion" / "v4_mouth_v1" / "universal_duckmotion_v4_pi_fast.onnx"
DEFAULT_UNIVERSAL_V3_ONNX: Path = ROOT / "models" / "universal_duckmotion" / "v3_5k" / "universal_duckmotion_v3_5k.onnx"
DEFAULT_UNIVERSAL_ONNX: Path = (
    DEFAULT_UNIVERSAL_V7_PI_ONNX
    if DEFAULT_UNIVERSAL_V7_PI_ONNX.is_file()
    else (
        DEFAULT_UNIVERSAL_V3_ONNX
        if DEFAULT_UNIVERSAL_V3_ONNX.is_file()
        else ROOT / "models" / "universal_duckmotion" / "v1" / "universal_duckmotion_v1.onnx"
    )
)
MOUTH_V1_Q_MIN_15 = np.array(
    [
        -0.4363, -0.3840, -1.5708, -1.5708, -1.5708,
        -1.5708, -1.5708, -2.9671, -0.4363, -0.0873,
        -0.5236, -0.3840, -1.5708, -1.5708, -1.5708,
    ],
    dtype=np.float64,
)
MOUTH_V1_Q_MAX_15 = np.array(
    [
        0.5236, 0.3840, 1.5708, 1.5708, 1.5708,
        1.0472, 1.5708, 2.9671, 0.4363, 0.5236,
        0.4363, 0.3840, 1.5708, 1.5708, 1.5708,
    ],
    dtype=np.float64,
)
DEFAULT_TRAIN_BANK: Path = ROOT / "data" / "universal_duckmotion" / "universal_mocap_train.npz"
DEFAULT_HELD_OUT_BANK: Path = ROOT / "data" / "universal_duckmotion" / "universal_mocap_held_out.npz"
DEFAULT_HELD_OUT_5K_BANK: Path = ROOT / "models" / "universal_duckmotion" / "v3_5k" / "universal_mocap_5k_held_out.npz"
DEFAULT_HELD_OUT_V7_FILTERED_BANK: Path = (
    ROOT / "models" / "universal_duckmotion" / "v7_pi_fast" / "universal_mocap_5k_held_out_v7_filtered.npz"
)


def prepare_clip_for_v7(
    clip: MotionClipTrajectory,
    *,
    max_lin_vel_mps: float = 0.52,
    use_spacetime_bspline: bool = False,
) -> MotionClipTrajectory:
    """Apply grounding, debounced contact extraction, endpoint-pinned XY smoothing, and Froude scaling on-load.

    Ensures raw unfiltered `.npz` banks and zero-shot `.bvh` retargets match the exact smooth,
    teleport-free, grounded reference distribution that `v7_pi_fast` (330-D) was trained on.
    When ``use_spacetime_bspline=True``, runs the joint MuJoCo spacetime cubic B-spline
    displacement pass instead of root-only Gaussian smoothing (preserving pinned stance feet
    and hard ``<= 0.22 rad/tick`` slew bounds).
    """
    if use_spacetime_bspline and clip.num_frames >= 2:
        from duckmotion_factory.spacetime_retarget_optimizer import (
            SpacetimeBSplineConfig,
            optimize_clip_spacetime_bspline,
        )

        st_res = optimize_clip_spacetime_bspline(
            clip.qpos,
            config=SpacetimeBSplineConfig(max_lin_vel_mps=float(max_lin_vel_mps)),
        )
        return MotionClipTrajectory(
            clip_id=clip.clip_id,
            category=clip.category,
            qpos=st_res.qpos,
            qvel_j=st_res.qvel_j,
            grav_ref=st_res.grav_ref,
            foot_z_ref=st_res.foot_z_ref,
            root_vel_local=st_res.root_vel_local,
            foot_contact_ref=st_res.foot_contact_ref,
        )
    n = clip.num_frames
    if n < 25:
        fc = (
            clip.foot_contact_ref.astype(np.float32)
            if clip.foot_contact_ref is not None
            else (clip.foot_z_ref < 0.018).astype(np.float32)
        )
        return MotionClipTrajectory(
            clip_id=clip.clip_id,
            category=clip.category,
            qpos=clip.qpos.astype(np.float32),
            qvel_j=clip.qvel_j.astype(np.float32),
            grav_ref=clip.grav_ref.astype(np.float32),
            foot_z_ref=clip.foot_z_ref.astype(np.float32),
            root_vel_local=clip.root_vel_local.astype(np.float32),
            foot_contact_ref=fc,
        )

    from duckmotion_factory.bank_physics_filter import (
        DT_CTRL,
        JOINT_LOWER_14,
        JOINT_UPPER_14,
        MAX_DUCK_YAW_VEL_RAD_S,
        MAX_XL330_QVEL_RAD_S,
        STANCE_Z_THRESH_M,
        _debounce_contact,
    )
    from scipy.ndimage import gaussian_filter1d

    qpos_c = np.asarray(clip.qpos, dtype=np.float32).copy()
    grav_c = np.asarray(clip.grav_ref, dtype=np.float32).copy()
    foot_z_c = np.asarray(clip.foot_z_ref, dtype=np.float32).copy()
    rvel_c = np.asarray(clip.root_vel_local, dtype=np.float32).copy()

    min_foot_z = float(np.percentile(np.min(foot_z_c, axis=1), 5))
    foot_z_c = np.maximum(0.0, foot_z_c - min_foot_z).astype(np.float32)
    contact_c = _debounce_contact(foot_z_c < STANCE_Z_THRESH_M)

    q14 = qpos_c[:, 7:21].copy()
    for t in range(1, n - 1):
        nbr_rate = np.abs(q14[t + 1] - q14[t - 1]) / (2.0 * DT_CTRL)
        jump_in = np.abs(q14[t] - q14[t - 1]) / DT_CTRL
        jump_out = np.abs(q14[t + 1] - q14[t]) / DT_CTRL
        isolated = (nbr_rate < 15.0) & (jump_in > MAX_XL330_QVEL_RAD_S * 3.0) & (jump_out > MAX_XL330_QVEL_RAD_S * 3.0)
        if np.any(isolated):
            q14[t, isolated] = 0.5 * (q14[t - 1, isolated] + q14[t + 1, isolated])
    qpos_c[:, 7:21] = np.clip(q14, JOINT_LOWER_14[None, :], JOINT_UPPER_14[None, :])
    qvel_c = np.clip(np.gradient(qpos_c[:, 7:21], DT_CTRL, axis=0).astype(np.float32), -MAX_XL330_QVEL_RAD_S, MAX_XL330_QVEL_RAD_S)

    raw_xy = qpos_c[:, :2].astype(np.float64).copy()
    sm_xy = gaussian_filter1d(raw_xy, sigma=8.0, axis=0, mode="nearest")
    t_lin = np.linspace(0.0, 1.0, n, dtype=np.float64)[:, None]
    raw_xy = sm_xy + (1.0 - t_lin) * (raw_xy[0:1] - sm_xy[0:1]) + t_lin * (raw_xy[-1:] - sm_xy[-1:])
    dxy_w = np.gradient(raw_xy, DT_CTRL, axis=0)
    qw, qx, qy, qz = qpos_c[:, 3], qpos_c[:, 4], qpos_c[:, 5], qpos_c[:, 6]
    yaw = np.arctan2(2.0 * (qw * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz)).astype(np.float64)
    cy, sy = np.cos(yaw), np.sin(yaw)
    rvel_c[:, 0] = (cy * dxy_w[:, 0] + sy * dxy_w[:, 1]).astype(np.float32)
    rvel_c[:, 1] = (-sy * dxy_w[:, 0] + cy * dxy_w[:, 1]).astype(np.float32)

    raw_dxy = np.diff(raw_xy, axis=0)
    p95_lin_spd = max(
        float(np.percentile(np.linalg.norm(rvel_c[:, :2], axis=1), 95)),
        float(np.percentile(np.linalg.norm(raw_dxy, axis=1) / DT_CTRL, 95)),
    )
    vel_scale = float(max_lin_vel_mps / max(1e-6, p95_lin_spd)) if p95_lin_spd > max_lin_vel_mps else 1.0
    max_xy_norm = max_lin_vel_mps * 1.15
    rvel_xy = rvel_c[:, :2] * vel_scale
    rvel_xy_norm = np.linalg.norm(rvel_xy, axis=1, keepdims=True)
    norm_scale = np.where(rvel_xy_norm > max_xy_norm, max_xy_norm / np.maximum(rvel_xy_norm, 1e-6), 1.0)
    rvel_c[:, :2] = (rvel_xy * norm_scale).astype(np.float32)
    rvel_c[:, 2] = np.clip(rvel_c[:, 2], -MAX_DUCK_YAW_VEL_RAD_S, MAX_DUCK_YAW_VEL_RAD_S)

    scaled_dxy = raw_dxy * vel_scale
    step_spd = np.linalg.norm(scaled_dxy, axis=1, keepdims=True) / DT_CTRL
    step_cap = np.where(step_spd > max_xy_norm, max_xy_norm / np.maximum(step_spd, 1e-6), 1.0)
    qpos_c[0, :2] = raw_xy[0].astype(np.float32)
    qpos_c[1:, :2] = (raw_xy[0:1] + np.cumsum(scaled_dxy * step_cap, axis=0)).astype(np.float32)

    return MotionClipTrajectory(
        clip_id=clip.clip_id,
        category=clip.category,
        qpos=qpos_c,
        qvel_j=qvel_c,
        grav_ref=grav_c,
        foot_z_ref=foot_z_c,
        root_vel_local=rvel_c,
        foot_contact_ref=contact_c,
    )


@dataclass
class MotionClipTrajectory:
    """Single 50 Hz retargeted reference clip ready for UniversalDuckMotionPlayer."""

    clip_id: str
    category: str
    qpos: np.ndarray  # (N, 21)
    qvel_j: np.ndarray  # (N, 14)
    grav_ref: np.ndarray  # (N, 3)
    foot_z_ref: np.ndarray  # (N, 2)
    root_vel_local: np.ndarray  # (N, 3)
    foot_contact_ref: np.ndarray | None = None  # (N, 2) debounced binary contacts when available

    @property
    def num_frames(self) -> int:
        return int(len(self.qpos))

    @property
    def duration_s(self) -> float:
        return float(len(self.qpos)) * 0.02


class MotionBankIndex:
    """Fast memory-mapped index over `universal_mocap_*.npz` banks."""

    def __init__(self, npz_path: Path | str) -> None:
        self.npz_path = Path(npz_path)
        raw = np.load(self.npz_path, allow_pickle=False)
        self._qpos = raw["qpos"].astype(np.float32)
        self._qvel_j = raw["qvel_j"].astype(np.float32)
        self._grav = raw["grav_ref"].astype(np.float32)
        self._foot_z = raw["foot_z_ref"].astype(np.float32)
        self._foot_contact = raw["foot_contact_ref"].astype(np.float32) if "foot_contact_ref" in raw else None
        self._rvel = raw["root_vel_local"].astype(np.float32)
        self._offsets = raw["clip_offsets"].astype(np.int64)
        self.clip_ids: list[str] = [str(x) for x in raw["clip_ids"].tolist()]
        self.categories: list[str] = [str(x) for x in raw["categories"].tolist()]
        self.source_sets: list[str] = (
            [str(x) for x in raw["source_sets"].tolist()]
            if "source_sets" in raw
            else ["unknown"] * len(self.clip_ids)
        )
        self._id_to_idx = {cid: i for i, cid in enumerate(self.clip_ids)}

    def __len__(self) -> int:
        return len(self.clip_ids)

    def get_clip(self, clip_id_or_idx: str | int) -> MotionClipTrajectory:
        idx = clip_id_or_idx if isinstance(clip_id_or_idx, int) else self._id_to_idx[clip_id_or_idx]
        s, e = int(self._offsets[idx]), int(self._offsets[idx + 1])
        return MotionClipTrajectory(
            clip_id=self.clip_ids[idx],
            category=self.categories[idx],
            qpos=self._qpos[s:e],
            qvel_j=self._qvel_j[s:e],
            grav_ref=self._grav[s:e],
            foot_z_ref=self._foot_z[s:e],
            root_vel_local=self._rvel[s:e],
            foot_contact_ref=self._foot_contact[s:e] if self._foot_contact is not None else None,
        )

    def list_by_category(self, category: str) -> list[str]:
        return [cid for cid, cat in zip(self.clip_ids, self.categories) if cat == category]


class UniversalDuckMotionPlayer:
    """Closed-loop 50 Hz Universal Multi-Motion DuckMotion controller (`98-D` v1/r2 or `120-D` v3 -> `14-D`)."""

    def __init__(self, onnx_path: Path | str = DEFAULT_UNIVERSAL_ONNX) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"Universal DuckMotion ONNX not found: {self.onnx_path}")

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(str(self.onnx_path), opts, providers=["CPUExecutionProvider"])
        meta = dict(self._sess.get_modelmeta().custom_metadata_map)
        self.schema = str(meta.get("schema", "universal-duckmotion-v1"))
        self.action_scale = float(meta.get("action_scale", "1.0"))
        self.lookahead_steps = tuple(int(x) for x in meta.get("lookahead_steps", "1,5,12").split(","))
        self.far_horizon_step = int(meta["far_horizon_step"]) if "far_horizon_step" in meta else None
        self.closed_loop_yaw_gain = float(meta.get("closed_loop_yaw_gain", "0.0"))
        self.default_max_slew_rad = float(meta.get("default_max_slew_rad", "0.0"))
        self.default_pose = np.array(
            [float(x) for x in meta["default_joint_pos"].split(",")],
            dtype=np.float32,
        )
        self._in_name = self._sess.get_inputs()[0].name
        in_shape = self._sess.get_inputs()[0].shape
        out_shape = self._sess.get_outputs()[0].shape
        self.obs_dim = int(in_shape[-1]) if in_shape and isinstance(in_shape[-1], int) else int(meta.get("obs_dim", "98"))
        self.action_dim = int(out_shape[-1]) if out_shape and isinstance(out_shape[-1], int) else int(meta.get("action_dim", "14"))
        self.history_len = int(meta.get("history_len", "5" if self.obs_dim == 330 else "1"))
        self.has_mouth = (
            (self.action_dim == 15)
            or (self.obs_dim in (124, 126, 330))
            or ("mouth" in self.schema)
            or ("v5" in self.schema)
            or ("v6" in self.schema)
            or ("v7" in self.schema)
        )
        self.has_contact_target = (
            (meta.get("has_contact_target") == "1")
            or (self.obs_dim in (126, 330))
            or ("v5" in self.schema)
            or ("v6" in self.schema)
            or ("v7" in self.schema)
        )
        self.is_dual_horizon = (
            (self.far_horizon_step is not None)
            or (self.obs_dim in (120, 124, 126, 330))
            or ("v3" in self.schema)
            or ("v4" in self.schema)
            or ("v5" in self.schema)
            or ("v6" in self.schema)
            or ("v7" in self.schema)
        )
        if self.is_dual_horizon and self.far_horizon_step is None:
            self.far_horizon_step = 10
        self._clip: MotionClipTrajectory | None = None
        self._cursor: int = 0
        self._last_action = np.zeros(self.action_dim, dtype=np.float32)
        self._proprio_dim = 6 + 3 * self.action_dim  # gyro(3)+grav(3)+q_rel+qd+last_act
        self._proprio_hist = np.zeros((max(1, self.history_len), self._proprio_dim), dtype=np.float32)
        self._hist_primed = False
        self._yaw_est_rad: float = 0.0
        self._ref_yaw0_rad: float = 0.0

    def start(
        self,
        clip: MotionClipTrajectory,
        start_frame: int = 0,
        last_action: np.ndarray | None = None,
        *,
        auto_filter_raw: bool = True,
    ) -> None:
        if auto_filter_raw and (self.obs_dim == 330 or "v7" in self.schema) and clip.foot_contact_ref is None and clip.num_frames >= 25:
            clip = prepare_clip_for_v7(clip)
        self._clip = clip
        self._cursor = max(0, min(int(start_frame), clip.num_frames - 1))
        self._last_action = (
            np.asarray(last_action, dtype=np.float32).reshape(self.action_dim).copy()
            if last_action is not None
            else np.zeros(self.action_dim, dtype=np.float32)
        )
        self._proprio_hist.fill(0.0)
        self._hist_primed = False
        self._yaw_est_rad = 0.0
        q0 = clip.qpos[self._cursor, 3:7]
        self._ref_yaw0_rad = math.atan2(
            2.0 * (float(q0[0]) * float(q0[3]) + float(q0[1]) * float(q0[2])),
            1.0 - 2.0 * (float(q0[2]) * float(q0[2]) + float(q0[3]) * float(q0[3])),
        )

    @property
    def clip(self) -> MotionClipTrajectory:
        assert self._clip is not None, "Call start(clip) before stepping."
        return self._clip

    @property
    def cursor(self) -> int:
        return self._cursor

    def build_obs(
        self,
        gyro: np.ndarray,
        grav: np.ndarray,
        qpos: np.ndarray,
        prev_qvel: np.ndarray,
        *,
        mouth_target: float = 0.0,
        commit_history: bool = False,
    ) -> np.ndarray:
        """Assemble exact 98-D/120-D/124-D/126-D/330-D obs (strictly side-effect-free unless commit_history=True)."""
        clip = self.clip
        q_raw = np.asarray(qpos, dtype=np.float32).reshape(-1)
        qd_raw = np.asarray(prev_qvel, dtype=np.float32).reshape(-1)
        if self.has_mouth:
            if q_raw.size == 14:
                q_full = np.insert(q_raw, 9, 0.0)
                qd_full = np.insert(qd_raw, 9, 0.0) if qd_raw.size == 14 else qd_raw[:15]
            else:
                q_full = q_raw[:15]
                qd_full = qd_raw[:15]
            q_curr14 = np.concatenate([q_full[:9], q_full[10:15]])
            q_mouth = float(q_full[9])
            q_rel = q_full - self.default_pose[:15]
        else:
            q_curr14 = q_raw[:14]
            q_mouth = 0.0
            q_rel = q_curr14 - self.default_pose[:14]
            qd_full = qd_raw[:14]

        N = clip.num_frames
        look = [clip.qpos[min(self._cursor + dh, N - 1), 7:21] - q_curr14 for dh in self.lookahead_steps]
        idx1 = min(self._cursor + 1, N - 1)
        mouth_part = [np.array([float(mouth_target) - q_mouth], dtype=np.float32)] if self.has_mouth else []
        if self.is_dual_horizon:
            idx_far = min(self._cursor + int(self.far_horizon_step or 10), N - 1)
            rvel1 = clip.root_vel_local[idx1].astype(np.float32).copy()
            rvel_far = clip.root_vel_local[idx_far].astype(np.float32).copy()
            if self.closed_loop_yaw_gain > 0.0:
                q1 = clip.qpos[idx1, 3:7]
                ref_yaw1 = math.atan2(
                    2.0 * (float(q1[0]) * float(q1[3]) + float(q1[1]) * float(q1[2])),
                    1.0 - 2.0 * (float(q1[2]) * float(q1[2]) + float(q1[3]) * float(q1[3])),
                )
                ref_dyaw = math.atan2(math.sin(ref_yaw1 - self._ref_yaw0_rad), math.cos(ref_yaw1 - self._ref_yaw0_rad))
                yaw_err = math.atan2(math.sin(self._yaw_est_rad - ref_dyaw), math.cos(self._yaw_est_rad - ref_dyaw))
                c_e, s_e = math.cos(-yaw_err), math.sin(-yaw_err)
                rvel1 = np.array([
                    c_e * float(rvel1[0]) - s_e * float(rvel1[1]),
                    s_e * float(rvel1[0]) + c_e * float(rvel1[1]),
                    float(np.clip(float(rvel1[2]) - self.closed_loop_yaw_gain * yaw_err, -2.2, 2.2)),
                ], dtype=np.float32)
                rvel_far = np.array([
                    c_e * float(rvel_far[0]) - s_e * float(rvel_far[1]),
                    s_e * float(rvel_far[0]) + c_e * float(rvel_far[1]),
                    float(np.clip(float(rvel_far[2]) - 0.5 * self.closed_loop_yaw_gain * yaw_err, -2.2, 2.2)),
                ], dtype=np.float32)
            ref_tail = [
                clip.grav_ref[idx1],
                clip.grav_ref[idx_far],
                rvel1,
                rvel_far,
                clip.foot_z_ref[idx1],
                clip.foot_z_ref[idx_far],
            ]
        else:
            ref_tail = [
                clip.grav_ref[idx1],
                clip.root_vel_local[idx1],
                clip.foot_z_ref[idx1],
            ]
        if self.has_contact_target:
            if clip.foot_contact_ref is not None:
                c_vec = clip.foot_contact_ref[idx1].astype(np.float32)
            else:
                c_vec = (clip.foot_z_ref[idx1] < 0.018).astype(np.float32)
            contact_part = [c_vec]
        else:
            contact_part = []

        proprio_tick = np.concatenate([
            np.asarray(gyro, dtype=np.float32).reshape(3),
            np.asarray(grav, dtype=np.float32).reshape(3),
            q_rel,
            qd_full,
            self._last_action,
        ]).astype(np.float32)
        cmd_tail = np.concatenate([
            *look,
            *mouth_part,
            *ref_tail,
            *contact_part,
        ]).astype(np.float32)

        if commit_history and self.closed_loop_yaw_gain > 0.0:
            # Causal onboard IMU world-vertical yaw integration (zero simulator GT; works on tilted slopes)
            g_arr = np.asarray(grav, dtype=np.float64).reshape(3)
            g_nrm = float(np.linalg.norm(g_arr))
            w_arr = np.asarray(gyro, dtype=np.float64).reshape(3)
            yaw_rate_w = float(-np.dot(w_arr, g_arr / g_nrm)) if g_nrm > 1e-4 else float(w_arr[2])
            self._yaw_est_rad = math.atan2(
                math.sin(self._yaw_est_rad + yaw_rate_w * 0.02),
                math.cos(self._yaw_est_rad + yaw_rate_w * 0.02),
            )
        if self.history_len > 1:
            if not self._hist_primed:
                hist_view = np.broadcast_to(proprio_tick[None, :], (self.history_len, self._proprio_dim)).copy()
                if commit_history:
                    self._proprio_hist[:] = hist_view
                    self._hist_primed = True
            else:
                hist_view = np.empty_like(self._proprio_hist)
                hist_view[:-1] = self._proprio_hist[1:]
                hist_view[-1] = proprio_tick
                if commit_history:
                    self._proprio_hist[:] = hist_view
            return np.concatenate([hist_view.reshape(-1), cmd_tail], axis=0).astype(np.float32)

        return np.concatenate([proprio_tick, cmd_tail], axis=0).astype(np.float32)

    def step(
        self,
        gyro: np.ndarray,
        grav: np.ndarray,
        qpos: np.ndarray,
        prev_qvel: np.ndarray,
        *,
        mouth_target: float = 0.0,
        max_action_slew: Optional[float] = None,
        clamp_joint_limits: bool = False,
    ) -> tuple[bool, np.ndarray, np.ndarray]:
        """Compute one 50 Hz closed-loop step -> (done, target_q, raw_action)."""
        obs = self.build_obs(gyro, grav, qpos, prev_qvel, mouth_target=mouth_target, commit_history=True)
        act = np.asarray(self._sess.run(None, {self._in_name: obs[None, :]})[0][0][: self.action_dim], dtype=np.float32)
        if not np.all(np.isfinite(act)):
            act = np.zeros(self.action_dim, dtype=np.float32)
        eff_slew = (
            float(max_action_slew)
            if (max_action_slew is not None and float(max_action_slew) > 0.0)
            else float(self.default_max_slew_rad)
        )
        if eff_slew > 0.0:
            act = self._last_action + np.clip(act - self._last_action, -eff_slew, eff_slew)
        target_q = (self.default_pose[: self.action_dim] + self.action_scale * act).astype(np.float64)
        if clamp_joint_limits and self.action_dim == 15:
            target_q = np.clip(target_q, MOUTH_V1_Q_MIN_15, MOUTH_V1_Q_MAX_15)
            act = ((target_q - self.default_pose[:15]) / max(1e-6, self.action_scale)).astype(np.float32)
        self._last_action = act.copy()
        self._cursor += 1
        done = self._cursor >= self.clip.num_frames - 1
        return done, target_q, act

    @staticmethod
    def retarget_bvh_zero_shot(bvh_path: Path | str, *, max_dur_s: float = 8.0) -> MotionClipTrajectory:
        """Retarget ANY arbitrary unseen .bvh file on the fly for zero-shot Universal DuckMotion playback."""
        import sys

        rf = str(ROOT / "duckmotion_factory")
        if rf not in sys.path:
            sys.path.insert(0, rf)
        from bvh_batch_retarget import retarget_single_bvh_worker

        p = Path(bvh_path)
        r = retarget_single_bvh_worker({
            "clip_id": f"zeroshot_{p.stem}",
            "bvh_path": str(p),
            "start_s": 0.0,
            "max_dur_s": max_dur_s,
            "category": "zero_shot_bvh",
            "source_set": "user_bvh",
        })
        if not r["ok"]:
            raise RuntimeError(f"Failed to retarget {p}: {r.get('error')}")
        stance_arr = r.get("stance")
        fc_ref = (
            np.asarray(stance_arr, dtype=np.float32)
            if stance_arr is not None
            else (np.asarray(r["foot_z_ref"], dtype=np.float32) < 0.018).astype(np.float32)
        )
        # `retarget_dance` already ran the spacetime cubic B-spline pass (pinned stance feet,
        # grounded foot_z_ref, CoM/ZMP containment, and <= 0.22 rad/tick slew bounds). Return
        # directly without running root-only Gaussian smoothing, which would re-introduce skating.
        return MotionClipTrajectory(
            clip_id=r["clip_id"],
            category=r["category"],
            qpos=r["qpos"],
            qvel_j=r["qvel_j"],
            grav_ref=r["grav_ref"],
            foot_z_ref=r["foot_z_ref"],
            root_vel_local=r["root_vel_local"],
            foot_contact_ref=fc_ref,
        )
