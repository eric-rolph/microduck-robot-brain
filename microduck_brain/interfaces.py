"""Pluggable robotics interfaces (Protocols & typed contracts) for Microduck.

Designed for clean separation of concerns in research and teaching:
  - `LowLevelController`: drop-in ONNX RL policy, analytical LIPM/Capture-Point/PD baseline,
    MPC, or custom PyTorch policy.
  - `StateEstimator`: drop-in contact-gated leg-kinematic EKF/InEKF or custom filter.
  - `HighLevelPlanner`: waypoint/velocity planner producing base velocity commands.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Optional, Protocol, runtime_checkable

import numpy as np


@dataclass
class SensorPacket:
    """Standardized 50 Hz sensor measurement bundle (no privileged ground-truth base velocity)."""

    timestamp_s: float
    qpos: np.ndarray  # (N_dof,) joint angles [rad]
    qvel: np.ndarray  # (N_dof,) joint velocities [rad/s]
    gyro: np.ndarray  # (3,) body-frame angular velocity [rad/s]
    accel: np.ndarray  # (3,) body-frame specific force (accelerometer) [m/s^2]
    grav: np.ndarray  # (3,) body-frame projected unit gravity (~[0, 0, -1] upright)
    foot_forces_n: tuple[float, float] = (0.0, 0.0)  # (left_N, right_N)
    foot_contacts: tuple[bool, bool] = (False, False)  # (left_stance, right_stance)
    battery_v: float = 7.4
    battery_current_a: float = 0.4
    joint_torques_nm: Optional[np.ndarray] = None  # (N_dof,) applied actuator torques [N*m]

    @property
    def dof(self) -> int:
        return int(self.qpos.shape[0])


@dataclass
class BaseStateEstimate:
    """Estimated floating-base pose and velocity (strictly from causal sensors, never oracle)."""

    timestamp_s: float
    pos_xyz: np.ndarray  # (3,) world-frame base position [m]
    vel_xyz: np.ndarray  # (3,) world-frame base linear velocity [m/s]
    vel_body_xyz: np.ndarray  # (3,) body-frame base linear velocity [m/s]
    quat_wxyz: np.ndarray  # (4,) world-frame orientation quaternion [w, x, y, z]
    roll_rad: float
    pitch_rad: float
    yaw_rad: float
    pos_cov_diag: np.ndarray = field(default_factory=lambda: np.full(3, 1e-4, dtype=np.float64))
    vel_cov_diag: np.ndarray = field(default_factory=lambda: np.full(3, 1e-3, dtype=np.float64))
    contact_flags: tuple[bool, bool] = (False, False)
    estimator_name: str = "kinematic_ekf"


@dataclass
class ControlCommand:
    """Unified actuator target produced by any `LowLevelController` at 50 Hz."""

    target_qpos: np.ndarray  # (N_dof,) desired joint positions [rad]
    raw_action: np.ndarray  # (N_dof,) normalized/delta policy output
    feedforward_torque: Optional[np.ndarray] = None  # Optional (N_dof,) [N*m]
    controller_name: str = "custom"
    metadata: dict[str, Any] = field(default_factory=dict)


@runtime_checkable
class LowLevelController(Protocol):
    """Protocol for any 50 Hz Microduck controller (ONNX RL, PyTorch, MPC, analytical PD/ICP)."""

    @property
    def name(self) -> str:
        ...

    def reset(self, default_qpos: np.ndarray) -> None:
        ...

    def compute_control(
        self,
        sensor: SensorPacket,
        velocity_cmd: np.ndarray,
        state_estimate: Optional[BaseStateEstimate] = None,
    ) -> ControlCommand:
        ...


@runtime_checkable
class StateEstimator(Protocol):
    """Protocol for causal floating-base state estimators (leg-kinematic EKF / InEKF)."""

    @property
    def name(self) -> str:
        ...

    def reset(
        self,
        init_pos_xyz: Optional[np.ndarray] = None,
        init_quat_wxyz: Optional[np.ndarray] = None,
    ) -> None:
        ...

    def update(
        self,
        sensor: SensorPacket,
        dt: float,
        *,
        model: Any = None,
        data: Any = None,
    ) -> BaseStateEstimate:
        ...


@runtime_checkable
class HighLevelPlanner(Protocol):
    """Protocol for high-level navigation / task planners producing [vx, vy, vyaw] commands."""

    @property
    def name(self) -> str:
        ...

    def reset(self) -> None:
        ...

    def plan_velocity(
        self,
        state: BaseStateEstimate,
        goal_xy: np.ndarray,
    ) -> np.ndarray:
        ...
