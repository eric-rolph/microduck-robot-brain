"""Reference pluggable `LowLevelController` implementations for Microduck.

Includes:
  1. `OnnxPolicyController`: wraps any 15-DOF (`65->15`) or 14-DOF (`61->14`) ONNX locomotion policy.
  2. `CapturePointBalanceController`: analytical LIPM / Capture-Point + Ankle/Hip PD controller
     for standing balance and disturbance rejection (zero neural weights; ideal teaching baseline).
  3. `TorchPolicyController`: wraps any PyTorch `nn.Module` mapping obs -> delta action.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Optional

import numpy as np
import onnxruntime as ort

from microduck_brain.duckmotion_onnx_compiler import inspect_pollen_policy_contract
from microduck_brain.interfaces import BaseStateEstimate, ControlCommand, SensorPacket


class OnnxPolicyController:
    """Drop-in `LowLevelController` wrapping any Microduck velocity ONNX policy."""

    def __init__(
        self,
        onnx_path: str | Path,
        *,
        action_scale: float = 1.0,
        name: Optional[str] = None,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self._name = name or f"onnx:{self.onnx_path.stem}"
        self.action_scale = float(action_scale)
        contract = inspect_pollen_policy_contract(self.onnx_path)
        meta = contract.get("metadata", {})
        if "default_joint_pos" in meta:
            self.default_qpos = np.array(
                [float(x) for x in meta["default_joint_pos"].split(",")],
                dtype=np.float64,
            )
        else:
            self.default_qpos = None

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.session = ort.InferenceSession(str(self.onnx_path), opts, providers=["CPUExecutionProvider"])
        self.input_name = self.session.get_inputs()[0].name
        self.obs_dim = int(self.session.get_inputs()[0].shape[-1])
        self.action_dim = int(self.session.get_outputs()[0].shape[-1])
        self._last_action = np.zeros(self.action_dim, dtype=np.float32)

    @property
    def name(self) -> str:
        return self._name

    def reset(self, default_qpos: np.ndarray) -> None:
        if self.default_qpos is None or len(self.default_qpos) != len(default_qpos):
            self.default_qpos = np.asarray(default_qpos, dtype=np.float64).copy()
        self._last_action = np.zeros(self.action_dim, dtype=np.float32)

    def compute_control(
        self,
        sensor: SensorPacket,
        velocity_cmd: np.ndarray,
        state_estimate: Optional[BaseStateEstimate] = None,
    ) -> ControlCommand:
        if self.default_qpos is None:
            self.default_qpos = np.zeros(self.action_dim, dtype=np.float64)
        qpos = sensor.qpos[: self.action_dim]
        qvel = sensor.qvel[: self.action_dim]
        base = np.concatenate([
            sensor.gyro.astype(np.float32),
            sensor.grav.astype(np.float32),
            (qpos - self.default_qpos).astype(np.float32),
            qvel.astype(np.float32),
            self._last_action.astype(np.float32),
        ])
        cmd_dim = max(0, self.obs_dim - len(base))
        cmd = np.zeros(cmd_dim, dtype=np.float32)
        vcmd = np.asarray(velocity_cmd, dtype=np.float32).reshape(-1)
        n_copy = min(len(vcmd), cmd_dim)
        cmd[:n_copy] = vcmd[:n_copy]
        obs = np.concatenate([base, cmd])[: self.obs_dim].astype(np.float32)

        raw_act = self.session.run(None, {self.input_name: obs[None, :]})[0][0].astype(np.float32)
        self._last_action = raw_act.copy()
        target_q = self.default_qpos + self.action_scale * raw_act.astype(np.float64)
        if sensor.dof > self.action_dim:
            full_t = np.zeros(sensor.dof, dtype=np.float64)
            full_t[: self.action_dim] = target_q
            target_q = full_t
        return ControlCommand(
            target_qpos=target_q,
            raw_action=raw_act.astype(np.float64),
            controller_name=self.name,
        )


class CapturePointBalanceController:
    """Analytical LIPM / Capture-Point + Ankle/Hip Strategy PD standing controller.

    Zero learned weights — uses causal IMU orientation/rate and estimated body velocity
    (when provided by `ContactGatedKinematicEKF`) to compute ankle-pitch, hip-pitch, and
    hip-roll balance torques/offsets around the nominal standing pose.
    """

    def __init__(
        self,
        *,
        kp_pitch: float = 1.35,
        kd_pitch: float = 0.22,
        kp_roll: float = 0.70,
        kd_roll: float = 0.16,
        k_icp_x: float = 0.55,
        k_icp_y: float = 0.55,
        ankle_pitch_trim_rad: float = 0.060,
        com_height_m: float = 0.145,
    ) -> None:
        self.kp_pitch = float(kp_pitch)
        self.kd_pitch = float(kd_pitch)
        self.kp_roll = float(kp_roll)
        self.kd_roll = float(kd_roll)
        self.k_icp_x = float(k_icp_x)
        self.k_icp_y = float(k_icp_y)
        self.ankle_pitch_trim_rad = float(ankle_pitch_trim_rad)
        self.omega0 = math.sqrt(9.81 / max(0.06, float(com_height_m)))
        self._default_qpos: Optional[np.ndarray] = None

    @property
    def name(self) -> str:
        return "analytical_icp_pd"

    def reset(self, default_qpos: np.ndarray) -> None:
        self._default_qpos = np.asarray(default_qpos, dtype=np.float64).copy()

    def compute_control(
        self,
        sensor: SensorPacket,
        velocity_cmd: np.ndarray,
        state_estimate: Optional[BaseStateEstimate] = None,
    ) -> ControlCommand:
        if self._default_qpos is None:
            self._default_qpos = sensor.qpos.copy()

        # Estimate roll & pitch strictly from causal gravity vector
        gx, gy, gz = float(sensor.grav[0]), float(sensor.grav[1]), float(sensor.grav[2])
        roll = math.atan2(gy, -gz) if (abs(gz) > 1e-4 or abs(gy) > 1e-4) else 0.0
        pitch = math.atan2(-gx, math.hypot(gy, gz)) if (abs(gy) > 1e-4 or abs(gz) > 1e-4) else 0.0
        wx, wy = float(sensor.gyro[0]), float(sensor.gyro[1])

        vx_est = float(state_estimate.vel_body_xyz[0]) if state_estimate is not None else 0.0
        vy_est = float(state_estimate.vel_body_xyz[1]) if state_estimate is not None else 0.0

        # Instantaneous Capture Point velocity offset in body frame
        icp_err_x = vx_est / self.omega0
        icp_err_y = vy_est / self.omega0

        # Negative feedback: +u_pitch pitches trunk forward (+left_ankle, -right_ankle)
        u_pitch = float(
            np.clip(
                self.ankle_pitch_trim_rad - self.kp_pitch * pitch - self.kd_pitch * wy - self.k_icp_x * icp_err_x,
                -0.42,
                0.42,
            )
        )
        u_roll = float(np.clip(-self.kp_roll * roll - self.kd_roll * wx - self.k_icp_y * icp_err_y, -0.30, 0.30))

        delta = np.zeros_like(self._default_qpos)
        n = len(delta)
        # Left leg: [0:hip_yaw, 1:hip_roll, 2:hip_pitch, 3:knee, 4:ankle]
        delta[1] = u_roll
        delta[4] = +1.00 * u_pitch
        # Right leg starts at index 10 for 15-DOF mouth_v1, index 9 for 14-DOF legacy
        r0 = 10 if n >= 15 else 9
        if r0 + 4 < n:
            delta[r0 + 1] = u_roll
            delta[r0 + 4] = -1.00 * u_pitch

        target_q = self._default_qpos + delta
        return ControlCommand(
            target_qpos=target_q,
            raw_action=delta,
            controller_name=self.name,
            metadata={"u_pitch": round(u_pitch, 4), "u_roll": round(u_roll, 4)},
        )


class TorchPolicyController:
    """Drop-in `LowLevelController` wrapping any PyTorch `nn.Module(obs) -> delta_action`."""

    def __init__(
        self,
        module: Any,
        *,
        obs_dim: int = 65,
        action_dim: int = 15,
        action_scale: float = 1.0,
        device: str = "cpu",
        name: str = "torch_policy",
    ) -> None:
        self.module = module
        self.obs_dim = int(obs_dim)
        self.action_dim = int(action_dim)
        self.action_scale = float(action_scale)
        self.device = device
        self._name = name
        self._default_qpos: Optional[np.ndarray] = None
        self._last_action = np.zeros(self.action_dim, dtype=np.float32)

    @property
    def name(self) -> str:
        return self._name

    def reset(self, default_qpos: np.ndarray) -> None:
        self._default_qpos = np.asarray(default_qpos, dtype=np.float64).copy()
        self._last_action = np.zeros(self.action_dim, dtype=np.float32)

    def compute_control(
        self,
        sensor: SensorPacket,
        velocity_cmd: np.ndarray,
        state_estimate: Optional[BaseStateEstimate] = None,
    ) -> ControlCommand:
        import torch

        if self._default_qpos is None:
            self._default_qpos = np.zeros(self.action_dim, dtype=np.float64)
        base = np.concatenate([
            sensor.gyro.astype(np.float32),
            sensor.grav.astype(np.float32),
            (sensor.qpos[: self.action_dim] - self._default_qpos[: self.action_dim]).astype(np.float32),
            sensor.qvel[: self.action_dim].astype(np.float32),
            self._last_action.astype(np.float32),
        ])
        cmd_dim = max(0, self.obs_dim - len(base))
        cmd = np.zeros(cmd_dim, dtype=np.float32)
        vcmd = np.asarray(velocity_cmd, dtype=np.float32).reshape(-1)
        cmd[: min(len(vcmd), cmd_dim)] = vcmd[: min(len(vcmd), cmd_dim)]
        obs = np.concatenate([base, cmd])[: self.obs_dim].astype(np.float32)

        with torch.inference_mode():
            t_in = torch.from_numpy(obs[None, :]).to(self.device)
            raw_act = self.module(t_in)[0].detach().cpu().numpy().astype(np.float32)
        self._last_action = raw_act.copy()
        target_q = self._default_qpos[: self.action_dim] + self.action_scale * raw_act.astype(np.float64)
        return ControlCommand(
            target_qpos=target_q,
            raw_action=raw_act.astype(np.float64),
            controller_name=self.name,
        )
