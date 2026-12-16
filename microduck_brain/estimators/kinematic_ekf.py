"""Causal Contact-Gated Leg-Kinematic Kalman Filter + SO(3) Attitude Observer.

Strictly causal — NEVER reads ground-truth simulation base position or velocity.
Maintains an internal kinematics-only `MjData` populated solely from:
  - Measured joint positions `sensor.qpos` & joint velocities `sensor.qvel`
  - SO(3) quaternion complementary attitude observer (gyro integration + tilt-axis
    Rodrigues error rotation toward gravity — zero Euler ±pi wraparound singularities)
  - Floor-contact flags / foot forces `sensor.foot_contacts`

From the leg kinematic chain (`mujoco.mj_kinematics` + `mj_comPos` + `mj_jacSite` on the
private kinematics copy), each stance foot satisfies the zero-slip constraint in world frame:
    v_base_body = -(v_foot_rel_body + omega_body x r_foot_rel_body)
This kinematic velocity & sole-height measurement updates a 6-state Joseph-form Kalman Filter
`[p_w(3), v_w(3)]` predicted forward by IMU specific force `R * a_meas + g_world`.
"""

from __future__ import annotations

import math
from typing import Any, Optional

import mujoco
import numpy as np

from microduck_brain.interfaces import BaseStateEstimate, SensorPacket
from microduck_brain.sim.plant import LEGACY_14_JOINT_NAMES, MOUTH_V1_JOINT_NAMES

GRAVITY_WORLD = np.array([0.0, 0.0, -9.81], dtype=np.float64)


def _quat_normalize(q: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(q))
    if n < 1e-12:
        return np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
    return q / n


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1
    w2, x2, y2, z2 = q2
    return np.array(
        [
            w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
            w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
            w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
            w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
        ],
        dtype=np.float64,
    )


def _quat_from_rotvec(rotvec: np.ndarray) -> np.ndarray:
    angle = float(np.linalg.norm(rotvec))
    if angle < 1e-10:
        return np.array([1.0, 0.5 * rotvec[0], 0.5 * rotvec[1], 0.5 * rotvec[2]], dtype=np.float64)
    axis = rotvec / angle
    half = 0.5 * angle
    s = math.sin(half)
    return _quat_normalize(np.array([math.cos(half), axis[0] * s, axis[1] * s, axis[2] * s], dtype=np.float64))


def _quat_to_rotmat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = _quat_normalize(q)
    return np.array(
        [
            [1.0 - 2.0 * (y * y + z * z), 2.0 * (x * y - w * z), 2.0 * (x * z + w * y)],
            [2.0 * (x * y + w * z), 1.0 - 2.0 * (x * x + z * z), 2.0 * (y * z - w * x)],
            [2.0 * (x * z - w * y), 2.0 * (y * z + w * x), 1.0 - 2.0 * (x * x + y * y)],
        ],
        dtype=np.float64,
    )


class ContactGatedKinematicEKF:
    """Causal leg-kinematic 6-state Linear Kalman Filter + SO(3) quaternion attitude observer."""

    def __init__(
        self,
        model: mujoco.MjModel,
        *,
        joint_names: Optional[tuple[str, ...]] = None,
        process_accel_std: float = 0.60,
        kinematic_vel_std: float = 0.045,
        attitude_gain: float = 0.12,
        sole_height_m: Optional[float] = None,
    ) -> None:
        self._model = model
        self._kin_data = mujoco.MjData(model)
        self._trunk_body_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
        if self._trunk_body_id < 0:
            self._trunk_body_id = 1
        self._trunk_jnt_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
        self._trunk_qadr = int(model.jnt_qposadr[self._trunk_jnt_id]) if self._trunk_jnt_id >= 0 else 0
        self._trunk_dadr = int(model.jnt_dofadr[self._trunk_jnt_id]) if self._trunk_jnt_id >= 0 else 0

        if joint_names is None:
            cand = MOUTH_V1_JOINT_NAMES if model.nu >= 15 else LEGACY_14_JOINT_NAMES
            joint_names = tuple(
                jn for jn in cand if mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn) >= 0
            )
        self._joint_names = joint_names
        jids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, jn) for jn in joint_names]
        self._qadr = np.array([int(model.jnt_qposadr[j]) for j in jids], dtype=np.int32)
        self._dadr = np.array([int(model.jnt_dofadr[j]) for j in jids], dtype=np.int32)

        self._lf_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
        self._rf_site_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, "right_foot")

        self._q_accel = float(process_accel_std) ** 2
        self._r_vel = float(kinematic_vel_std) ** 2
        self._att_gain = float(attitude_gain)
        # Foot site sits on the sole contact plane (z ≈ 0.000 m on flat ground for mouth-v1 & legacy_14)
        self._sole_height_m = float(sole_height_m) if sole_height_m is not None else 0.0

        self._x = np.zeros(6, dtype=np.float64)
        self._P = np.diag([1e-4, 1e-4, 1e-4, 1e-3, 1e-3, 1e-3]).astype(np.float64)
        self._quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
        self._roll = 0.0
        self._pitch = 0.0
        self._yaw = 0.0
        self._jacp_buf = np.zeros((3, model.nv), dtype=np.float64)

    @property
    def name(self) -> str:
        return "contact_gated_kinematic_kf_so3"

    def reset(
        self,
        init_pos_xyz: Optional[np.ndarray] = None,
        init_quat_wxyz: Optional[np.ndarray] = None,
    ) -> None:
        self._x[:] = 0.0
        if init_pos_xyz is not None:
            self._x[:3] = np.asarray(init_pos_xyz, dtype=np.float64)[:3]
        else:
            self._x[2] = 0.118
        self._P = np.diag([1e-4, 1e-4, 1e-4, 1e-3, 1e-3, 1e-3]).astype(np.float64)
        if init_quat_wxyz is not None:
            self._quat = _quat_normalize(np.asarray(init_quat_wxyz, dtype=np.float64)[:4])
            R = _quat_to_rotmat(self._quat)
            self._yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
            g_b = R.T @ np.array([0.0, 0.0, -1.0])
            self._roll = math.atan2(float(g_b[1]), float(-g_b[2]))
            self._pitch = math.atan2(float(-g_b[0]), math.hypot(float(g_b[1]), float(g_b[2])))
        else:
            self._quat = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float64)
            self._roll = 0.0
            self._pitch = 0.0
            self._yaw = 0.0

    def _prepare_kinematics_body_frame(self, qpos: np.ndarray, qvel: np.ndarray) -> None:
        """Compute body-frame forward kinematics once per tick via fast `mj_kinematics` + `mj_comPos`."""
        self._kin_data.qpos[:] = 0.0
        self._kin_data.qvel[:] = 0.0
        self._kin_data.qpos[self._trunk_qadr + 3] = 1.0  # identity trunk quaternion [1, 0, 0, 0]
        n_j = min(len(self._qadr), len(qpos))
        self._kin_data.qpos[self._qadr[:n_j]] = qpos[:n_j]
        self._kin_data.qvel[self._dadr[:n_j]] = qvel[:n_j]
        mujoco.mj_kinematics(self._model, self._kin_data)
        mujoco.mj_comPos(self._model, self._kin_data)

    def _query_foot_site_body_frame(self, site_id: int) -> tuple[np.ndarray, np.ndarray]:
        r_foot_body = self._kin_data.site_xpos[site_id].copy()
        self._jacp_buf[:] = 0.0
        mujoco.mj_jacSite(self._model, self._kin_data, self._jacp_buf, None, site_id)
        v_foot_body = self._jacp_buf @ self._kin_data.qvel
        return r_foot_body, v_foot_body

    def update(
        self,
        sensor: SensorPacket,
        dt: float,
        *,
        model: Any = None,
        data: Any = None,
    ) -> BaseStateEstimate:
        """Advance causal kinematic filter by one control step using ONLY `sensor`."""
        dt = max(1e-4, float(dt))
        gyro = np.asarray(sensor.gyro, dtype=np.float64)
        accel = np.asarray(sensor.accel, dtype=np.float64)
        grav = np.asarray(sensor.grav, dtype=np.float64)

        # 1. Singularity-free SO(3) quaternion complementary attitude update
        dq_gyro = _quat_from_rotvec(gyro * dt)
        self._quat = _quat_normalize(_quat_mul(self._quat, dq_gyro))

        gn = float(np.linalg.norm(grav))
        if gn > 1e-4:
            g_meas_b = grav / gn
            R_pred = _quat_to_rotmat(self._quat)
            g_pred_b = R_pred.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
            # Tilt error axis in body frame rotating g_pred_b toward g_meas_b (preserves yaw!)
            err_axis = np.cross(g_meas_b, g_pred_b)
            sin_ang = float(np.linalg.norm(err_axis))
            cos_ang = float(np.clip(np.dot(g_meas_b, g_pred_b), -1.0, 1.0))
            if sin_ang > 1e-8:
                ang = math.atan2(sin_ang, cos_ang)
                rotvec_corr = (err_axis / sin_ang) * (self._att_gain * ang)
                self._quat = _quat_normalize(_quat_mul(self._quat, _quat_from_rotvec(rotvec_corr)))

        R = _quat_to_rotmat(self._quat)
        self._yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        g_est = R.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
        self._roll = math.atan2(float(g_est[1]), float(-g_est[2]))
        self._pitch = math.atan2(float(-g_est[0]), math.hypot(float(g_est[1]), float(g_est[2])))

        # 2. Kalman Filter Prediction step (IMU specific force in world frame)
        a_world = np.clip(R @ accel + GRAVITY_WORLD, -25.0, 25.0)
        F = np.eye(6, dtype=np.float64)
        F[0, 3] = dt
        F[1, 4] = dt
        F[2, 5] = dt

        x_pred = F @ self._x
        x_pred[:3] += 0.5 * (dt * dt) * a_world
        x_pred[3:6] += dt * a_world

        dt2 = dt * dt
        dt3 = dt2 * dt
        dt4 = dt2 * dt2
        Q = np.zeros((6, 6), dtype=np.float64)
        for i in range(3):
            Q[i, i] = 0.25 * dt4 * self._q_accel
            Q[i, i + 3] = 0.5 * dt3 * self._q_accel
            Q[i + 3, i] = 0.5 * dt3 * self._q_accel
            Q[i + 3, i + 3] = dt2 * self._q_accel

        P_pred = F @ self._P @ F.T + Q

        # 3. Contact-Gated Leg-Kinematic Measurement Update (single FK pass per tick!)
        lf_c, rf_c = sensor.foot_contacts
        lf_f, rf_f = sensor.foot_forces_n
        v_meas_list: list[tuple[np.ndarray, float]] = []
        z_meas_list: list[float] = []

        if lf_c or rf_c:
            self._prepare_kinematics_body_frame(sensor.qpos, sensor.qvel)
            for active, force_n, sid in ((lf_c, lf_f, self._lf_site_id), (rf_c, rf_f, self._rf_site_id)):
                if not active or sid < 0:
                    continue
                r_fb, v_fb = self._query_foot_site_body_frame(sid)
                v_base_body = -(v_fb + np.cross(gyro, r_fb))
                v_base_world = R @ v_base_body
                r_fw = R @ r_fb
                z_base_meas = self._sole_height_m - float(r_fw[2])
                v_meas_list.append((v_base_world, max(0.5, float(force_n))))
                z_meas_list.append(z_base_meas)

        if v_meas_list:
            w_sum = sum(w for _, w in v_meas_list)
            v_kin_world = sum(v * (w / w_sum) for v, w in v_meas_list)
            z_kin_world = float(np.mean(z_meas_list))

            H = np.zeros((4, 6), dtype=np.float64)
            H[0, 2] = 1.0
            H[1, 3] = 1.0
            H[2, 4] = 1.0
            H[3, 5] = 1.0

            r_scale = 0.65 if (lf_c and rf_c) else 1.25
            R_meas = np.diag([1.5e-4, self._r_vel * r_scale, self._r_vel * r_scale, self._r_vel * r_scale])
            y = np.array([z_kin_world, v_kin_world[0], v_kin_world[1], v_kin_world[2]], dtype=np.float64)
            innov = y - H @ x_pred
            S = H @ P_pred @ H.T + R_meas
            K = P_pred @ H.T @ np.linalg.inv(S)
            self._x = x_pred + K @ innov
            I_KH = np.eye(6, dtype=np.float64) - K @ H
            self._P = I_KH @ P_pred @ I_KH.T + K @ R_meas @ K.T
        else:
            self._x = x_pred
            self._P = P_pred

        vel_body = R.T @ self._x[3:6]
        return BaseStateEstimate(
            timestamp_s=float(sensor.timestamp_s),
            pos_xyz=self._x[:3].copy(),
            vel_xyz=self._x[3:6].copy(),
            vel_body_xyz=vel_body.copy(),
            quat_wxyz=self._quat.copy(),
            roll_rad=self._roll,
            pitch_rad=self._pitch,
            yaw_rad=self._yaw,
            pos_cov_diag=np.diag(self._P)[:3].copy(),
            vel_cov_diag=np.diag(self._P)[3:6].copy(),
            contact_flags=(lf_c, rf_c),
            estimator_name=self.name,
        )
