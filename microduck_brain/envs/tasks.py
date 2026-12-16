"""Standard `gymnasium.Env` benchmark tasks on the canonical 50 Hz `MicroduckPlant`.

All environments conform strictly to the Gymnasium v1 API:
  - Deterministic seeding via `reset(seed=...)`
  - Well-defined `observation_space` and `action_space`
  - Zero silent teleport fall-recovery (falls terminate cleanly with `terminated=True`)
  - Verified against `gymnasium.utils.env_checker.check_env` and `SyncVectorEnv`
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any, Literal, Optional

import gymnasium as gym
from gymnasium import spaces
import numpy as np

from microduck_brain.estimators.kinematic_ekf import ContactGatedKinematicEKF
from microduck_brain.interfaces import SensorPacket
from microduck_brain.metrics.locomotion import LocomotionMetricsComputer
from microduck_brain.sim.exact_bam_plant import CONTROL_DT_S
from microduck_brain.sim.plant import DomainRandomizationConfig, MicroduckPlant


class _BaseMicroduckEnv(gym.Env):
    """Shared base class for canonical 50 Hz BAM M6 Microduck Gymnasium tasks."""

    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(
        self,
        *,
        robot_variant: Literal["mouth_v1", "legacy_14"] = "mouth_v1",
        max_episode_steps: int = 500,
        action_scale: float = 2.0,
        dr_intensity: float = 0.0,
        dr_config: Optional[DomainRandomizationConfig] = None,
        include_soccer_arena: bool = False,
        render_mode: Optional[str] = None,
        render_size: tuple[int, int] = (320, 240),
    ) -> None:
        super().__init__()
        self.robot_variant = robot_variant
        self.max_episode_steps = int(max_episode_steps)
        self.action_scale = float(action_scale)
        self.dr_intensity = float(dr_intensity)
        self._fixed_dr_config = dr_config
        self.render_mode = render_mode
        self.render_size = render_size

        self.plant = MicroduckPlant(
            robot_variant=robot_variant,
            dr_config=dr_config or DomainRandomizationConfig.nominal(),
            seed=0,
            include_soccer_arena=include_soccer_arena,
        )
        self.n_dof = self.plant.n_dof
        self.action_space = spaces.Box(
            low=-1.0,
            high=1.0,
            shape=(self.n_dof,),
            dtype=np.float32,
        )
        self._step_idx = 0
        self._last_sensor: Optional[SensorPacket] = None

    @property
    def last_sensor(self) -> SensorPacket:
        if self._last_sensor is None:
            self._last_sensor = self.plant.get_sensor_packet()
        return self._last_sensor

    def _draw_episode_dr(self) -> DomainRandomizationConfig:
        if self._fixed_dr_config is not None:
            return self._fixed_dr_config
        if self.dr_intensity > 0.0:
            return DomainRandomizationConfig.draw_dr(self.np_random, intensity=self.dr_intensity)
        return DomainRandomizationConfig.nominal()

    def render(self) -> Optional[np.ndarray]:
        if self.render_mode == "rgb_array":
            return self.plant.render_camera("head_camera", width=self.render_size[0], height=self.render_size[1])
        return None

    def close(self) -> None:
        self.plant.close()


class MicroduckVelocityEnv(_BaseMicroduckEnv):
    """50 Hz velocity tracking (`vx, vy, vyaw`) on canonical 15-DOF/14-DOF BAM M6 physics.

    Observation matches `velocity_mouth_v1.onnx` (`65-D` for 15-DOF, `61-D` for 14-DOF):
    `[gyro(3), grav(3), qpos_rel(N), qvel(N), last_action(N), cmd(14 or 13)]`.
    """

    def __init__(
        self,
        *,
        cmd_vel: Optional[tuple[float, float, float]] = None,
        cmd_ranges: tuple[tuple[float, float], tuple[float, float], tuple[float, float]] = (
            (-0.15, 0.35),
            (-0.15, 0.15),
            (-0.75, 0.75),
        ),
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        self._fixed_cmd = np.asarray(cmd_vel, dtype=np.float32) if cmd_vel is not None else None
        self.cmd_ranges = cmd_ranges
        self.cmd_vel = np.zeros(3, dtype=np.float32)
        obs_dim = 65 if self.n_dof == 15 else 61
        self.observation_space = spaces.Box(low=-100.0, high=100.0, shape=(obs_dim,), dtype=np.float32)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        dr = options.get("dr_config") or self._draw_episode_dr()
        ep_seed = int(self.np_random.integers(0, 2**31 - 1))
        sensor = self.plant.reset(seed=ep_seed, dr_config=dr)
        self._last_sensor = sensor
        self._step_idx = 0

        if "cmd_vel" in options:
            self.cmd_vel = np.asarray(options["cmd_vel"], dtype=np.float32)[:3].copy()
        elif self._fixed_cmd is not None:
            self.cmd_vel = self._fixed_cmd.copy()
        else:
            self.cmd_vel = np.array(
                [
                    float(self.np_random.uniform(*self.cmd_ranges[0])),
                    float(self.np_random.uniform(*self.cmd_ranges[1])),
                    float(self.np_random.uniform(*self.cmd_ranges[2])),
                ],
                dtype=np.float32,
            )

        obs = np.clip(
            self.plant.build_velocity_obs(sensor, self.cmd_vel[0], self.cmd_vel[1], self.cmd_vel[2]),
            -100.0,
            100.0,
        )
        gt = self.plant.get_ground_truth_base_state()
        return obs, {"cmd_vel": self.cmd_vel.copy(), "gt_base": gt}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act_norm = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        act_rad = self.action_scale * act_norm
        target_q = self.plant.default_qpos + act_rad
        sensor = self.plant.step(target_q, raw_action=act_rad)
        self._last_sensor = sensor
        self._step_idx += 1

        gt = self.plant.get_ground_truth_base_state()
        vx, vy = float(gt["vel_body_xyz"][0]), float(gt["vel_body_xyz"][1])
        wz = float(self.plant.data.qvel[self.plant.trunk_dadr + 5])

        lin_err_sq = (vx - float(self.cmd_vel[0])) ** 2 + (vy - float(self.cmd_vel[1])) ** 2
        yaw_err_sq = (wz - float(self.cmd_vel[2])) ** 2
        r_lin = math.exp(-lin_err_sq / 0.04)
        r_yaw = 0.5 * math.exp(-yaw_err_sq / 0.25)
        r_upright = 0.25 * math.exp(-((math.radians(gt["tilt_deg"])) ** 2) / 0.12)
        r_effort = -0.002 * float(np.sum(np.square(self.plant.last_torques_nm)))
        reward = float(r_lin + r_yaw + r_upright + r_effort)

        terminated = bool(gt["is_fallen"])
        if terminated:
            reward -= 5.0
        truncated = bool(self._step_idx >= self.max_episode_steps)
        obs = np.clip(
            self.plant.build_velocity_obs(sensor, self.cmd_vel[0], self.cmd_vel[1], self.cmd_vel[2]),
            -100.0,
            100.0,
        )
        info = {
            "cmd_vel": self.cmd_vel.copy(),
            "vel_body_xyz": gt["vel_body_xyz"].copy(),
            "yaw_rate_rad_s": wz,
            "lin_vel_err_mps": math.sqrt(lin_err_sq),
            "tilt_deg": gt["tilt_deg"],
            "is_fallen": terminated,
            "battery_v": sensor.battery_v,
            "gt_base": gt,
        }
        return obs, reward, terminated, truncated, info


class MicroduckPushRecoveryEnv(MicroduckVelocityEnv):
    """Standing/walking disturbance rejection under seeded impulsive trunk pushes."""

    def __init__(
        self,
        *,
        push_interval_steps: int = 80,
        push_dv_range_mps: tuple[float, float] = (0.15, 0.45),
        **kwargs: Any,
    ) -> None:
        kwargs.setdefault("cmd_vel", (0.0, 0.0, 0.0))
        kwargs.setdefault("max_episode_steps", 250)
        super().__init__(**kwargs)
        self.push_interval_steps = max(10, int(push_interval_steps))
        self.push_dv_range_mps = push_dv_range_mps
        self._last_push_dv = np.zeros(3, dtype=np.float64)
        self._push_count = 0

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = super().reset(seed=seed, options=options)
        self._last_push_dv = np.zeros(3, dtype=np.float64)
        self._push_count = 0
        info["push_count"] = 0
        return obs, info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        pushed = False
        if self._step_idx > 0 and self._step_idx % self.push_interval_steps == 0:
            mag = float(self.np_random.uniform(*self.push_dv_range_mps))
            ang = float(self.np_random.uniform(-math.pi, math.pi))
            dv = np.array([mag * math.cos(ang), mag * math.sin(ang), 0.0], dtype=np.float64)
            self.plant.apply_impulse_dv(dv)
            self._last_push_dv = dv
            self._push_count += 1
            pushed = True
        obs, reward, terminated, truncated, info = super().step(action)
        info["pushed_this_step"] = pushed
        info["last_push_dv"] = self._last_push_dv.copy()
        info["push_count"] = self._push_count
        return obs, reward, terminated, truncated, info


class MicroduckMotionTrackEnv(_BaseMicroduckEnv):
    """50 Hz zero-shot motion-clip tracking (`124-D` lookahead obs -> `15-D` action)."""

    def __init__(
        self,
        *,
        bank_path: Optional[str | Path] = None,
        clip_index: Optional[int] = None,
        **kwargs: Any,
    ) -> None:
        super().__init__(**kwargs)
        from microduck_brain.universal_duckmotion_player import DEFAULT_HELD_OUT_5K_BANK, MotionBankIndex

        self.bank_path = Path(bank_path) if bank_path is not None else DEFAULT_HELD_OUT_5K_BANK
        self.bank = MotionBankIndex(self.bank_path) if self.bank_path.is_file() else None
        self._fixed_clip_idx = clip_index
        self._clip = None
        self._frame_idx = 0
        # 6 (gyro+grav) + 3*n_dof (qrel, qvel, last_act) + 4*n_dof (4 lookahead frames) + 13 (grav/vel/foot ref)
        self._obs_dim = 6 + 7 * self.n_dof + 13
        self.observation_space = spaces.Box(low=-100.0, high=100.0, shape=(self._obs_dim,), dtype=np.float32)

    def _ref_pose_at(self, idx: int) -> np.ndarray:
        """Extract canonical joint angles from `MotionClipTrajectory.qpos` (`[root_xyz(3), quat(4), joints(14|15)]`)."""
        if self._clip is None:
            return self.plant.default_qpos.copy()
        clamped = max(0, min(self._clip.num_frames - 1, int(idx)))
        q_raw = np.asarray(self._clip.qpos[clamped], dtype=np.float64)
        # Motion bank clips store full floating-base qpos: [xyz(3), quat(4), joints(14 or 15)]
        if len(q_raw) >= 21:
            j_raw = q_raw[7:]
        else:
            j_raw = q_raw

        if self.n_dof == 15:
            if len(j_raw) >= 15:
                return j_raw[:15].copy()
            q15 = self.plant.default_qpos.copy()
            q15[:9] = j_raw[:9]
            q15[9] = 0.0
            q15[10:15] = j_raw[9:14]
            return q15
        return j_raw[: self.n_dof].copy()

    def _build_obs(self, sensor: SensorPacket) -> np.ndarray:
        lookaheads = np.concatenate([
            (self._ref_pose_at(self._frame_idx + k) - self.plant.default_qpos).astype(np.float32)
            for k in (1, 3, 6, 10)
        ])
        if self._clip is not None:
            c0 = max(0, min(self._clip.num_frames - 1, self._frame_idx))
            c1 = max(0, min(self._clip.num_frames - 1, self._frame_idx + 5))
            g0 = np.asarray(self._clip.grav_ref[c0], dtype=np.float32).reshape(-1)[:3]
            g1 = np.asarray(self._clip.grav_ref[c1], dtype=np.float32).reshape(-1)[:3]
            v0 = np.asarray(self._clip.root_vel_local[c0], dtype=np.float32).reshape(-1)[:3]
            f0 = np.asarray(self._clip.foot_z_ref[c0], dtype=np.float32).reshape(-1)[:2]
            f1 = np.asarray(self._clip.foot_z_ref[c1], dtype=np.float32).reshape(-1)[:2]
            ref_extra = np.concatenate([g0, g1, v0, f0, f1]).astype(np.float32)
        else:
            ref_extra = np.zeros(13, dtype=np.float32)
        return np.clip(
            np.concatenate([
                sensor.gyro.astype(np.float32),
                sensor.grav.astype(np.float32),
                (sensor.qpos - self.plant.default_qpos).astype(np.float32),
                sensor.qvel.astype(np.float32),
                self.plant.last_action.astype(np.float32),
                lookaheads,
                ref_extra,
            ]).astype(np.float32),
            -100.0,
            100.0,
        )

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        if self.bank is not None and len(self.bank.clip_ids) > 0:
            cidx = options.get("clip_index", self._fixed_clip_idx)
            if cidx is None:
                cidx = int(self.np_random.integers(0, len(self.bank.clip_ids)))
            self._clip = self.bank.get_clip(int(cidx) % len(self.bank.clip_ids))
        else:
            self._clip = None
        self._frame_idx = 0
        self._step_idx = 0
        dr = options.get("dr_config") or self._draw_episode_dr()
        ep_seed = int(self.np_random.integers(0, 2**31 - 1))
        sensor = self.plant.reset(seed=ep_seed, dr_config=dr, init_qpos=self._ref_pose_at(0))
        self._last_sensor = sensor
        return self._build_obs(sensor), {"clip_id": self._clip.clip_id if self._clip else "nominal"}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act_norm = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        act_rad = self.action_scale * act_norm
        target_q = self.plant.default_qpos + act_rad
        sensor = self.plant.step(target_q, raw_action=act_rad)
        self._last_sensor = sensor
        self._step_idx += 1
        self._frame_idx += 1

        ref_q = self._ref_pose_at(self._frame_idx)
        q_err_rad = float(np.sqrt(np.mean(np.square(sensor.qpos - ref_q))))
        gt = self.plant.get_ground_truth_base_state()
        reward = float(math.exp(-(q_err_rad ** 2) / 0.10) - 0.002 * float(np.sum(np.square(self.plant.last_torques_nm))))

        terminated = bool(gt["is_fallen"])
        clip_len = self._clip.num_frames - 1 if self._clip is not None else self.max_episode_steps
        truncated = bool(self._step_idx >= min(self.max_episode_steps, max(10, clip_len)))
        return self._build_obs(sensor), reward, terminated, truncated, {
            "joint_rmse_deg": math.degrees(q_err_rad),
            "tilt_deg": gt["tilt_deg"],
            "is_fallen": terminated,
            "gt_base": gt,
        }


class MicroduckSoccerEnv(_BaseMicroduckEnv):
    """50 Hz canonical red-ball soccer environment (`71-D` proprio + ego ball/goal -> `15-D`)."""

    GOAL_X = 1.25
    GOAL_HALF_Y = 0.28

    def __init__(self, **kwargs: Any) -> None:
        kwargs["include_soccer_arena"] = True
        kwargs.setdefault("max_episode_steps", 400)
        super().__init__(**kwargs)
        base_dim = 65 if self.n_dof == 15 else 61
        self.observation_space = spaces.Box(low=-100.0, high=100.0, shape=(base_dim + 6,), dtype=np.float32)
        self._prev_ball_goal_dist = 0.0

    def _ego_ball_goal_features(self) -> tuple[np.ndarray, float, float, bool]:
        gt = self.plant.get_ground_truth_base_state()
        dpos = gt["pos_xyz"]
        yaw = float(gt["yaw_rad"])
        c, s = math.cos(-yaw), math.sin(-yaw)
        bpos = self.plant.data.qpos[self.plant.ball_qadr : self.plant.ball_qadr + 3]

        dx_b, dy_b = float(bpos[0] - dpos[0]), float(bpos[1] - dpos[1])
        bx_ego = c * dx_b - s * dy_b
        by_ego = s * dx_b + c * dy_b

        dx_g, dy_g = self.GOAL_X - float(dpos[0]), -float(dpos[1])
        gx_ego = c * dx_g - s * dy_g
        gy_ego = s * dx_g + c * dy_g

        dist_db = math.hypot(dx_b, dy_b)
        dist_bg = math.hypot(self.GOAL_X - float(bpos[0]), float(bpos[1]))
        scored = bool(float(bpos[0]) >= self.GOAL_X - 0.04 and abs(float(bpos[1])) <= self.GOAL_HALF_Y)
        feats = np.array([bx_ego, by_ego, dist_db, gx_ego, gy_ego, dist_bg], dtype=np.float32)
        return feats, dist_db, dist_bg, scored

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        options: Optional[dict[str, Any]] = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        options = options or {}
        dr = options.get("dr_config") or self._draw_episode_dr()
        ep_seed = int(self.np_random.integers(0, 2**31 - 1))
        bx = float(options.get("ball_x", self.np_random.uniform(0.45, 0.72)))
        by = float(options.get("ball_y", self.np_random.uniform(-0.22, 0.22)))
        sensor = self.plant.reset(seed=ep_seed, dr_config=dr, ball_xy=(bx, by))
        self._last_sensor = sensor
        self._step_idx = 0
        feats, dist_db, dist_bg, _ = self._ego_ball_goal_features()
        self._prev_ball_goal_dist = dist_bg
        obs = np.clip(
            np.concatenate([self.plant.build_velocity_obs(sensor, 0.0, 0.0, 0.0), feats]).astype(np.float32),
            -100.0,
            100.0,
        )
        return obs, {"ball_dist_m": dist_db, "ball_goal_dist_m": dist_bg}

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act_norm = np.clip(np.asarray(action, dtype=np.float64), -1.0, 1.0)
        act_rad = self.action_scale * act_norm
        target_q = self.plant.default_qpos + act_rad
        sensor = self.plant.step(target_q, raw_action=act_rad)
        self._last_sensor = sensor
        self._step_idx += 1

        gt = self.plant.get_ground_truth_base_state()
        feats, dist_db, dist_bg, scored = self._ego_ball_goal_features()
        progress = self._prev_ball_goal_dist - dist_bg
        self._prev_ball_goal_dist = dist_bg
        reward = float(0.4 * math.exp(-dist_db / 0.45) + 4.0 * progress + (20.0 if scored else 0.0))

        fell = bool(gt["is_fallen"])
        if fell:
            reward -= 5.0
        terminated = bool(fell or scored)
        truncated = bool(self._step_idx >= self.max_episode_steps)
        obs = np.clip(
            np.concatenate([self.plant.build_velocity_obs(sensor, 0.0, 0.0, 0.0), feats]).astype(np.float32),
            -100.0,
            100.0,
        )
        return obs, reward, terminated, truncated, {
            "ball_dist_m": dist_db,
            "ball_goal_dist_m": dist_bg,
            "scored": scored,
            "is_fallen": fell,
            "tilt_deg": gt["tilt_deg"],
            "gt_base": gt,
        }


class LocomotionMetricsWrapper(gym.Wrapper):
    """Gymnasium wrapper computing whole-body CoM/ZMP/ICP/CoT & causal kinematic EKF ATE."""

    def __init__(self, env: gym.Env, *, enable_ekf: bool = True) -> None:
        super().__init__(env)
        plant: MicroduckPlant = self.unwrapped.plant
        self.metrics = LocomotionMetricsComputer(plant.model, joint_dadr=plant.dadr, dt_ctrl=CONTROL_DT_S)
        self.ekf = ContactGatedKinematicEKF(plant.model, joint_names=plant.joint_names) if enable_ekf else None
        self._ate_errors: list[float] = []

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        self.metrics.reset()
        self._ate_errors.clear()
        plant: MicroduckPlant = self.unwrapped.plant
        gt = plant.get_ground_truth_base_state()
        if self.ekf is not None:
            self.ekf.reset(init_pos_xyz=gt["pos_xyz"], init_quat_wxyz=gt["quat_wxyz"])
        sensor: SensorPacket = self.unwrapped.last_sensor
        step_m = self.metrics.compute_step(
            plant.data,
            timestamp_s=sensor.timestamp_s,
            joint_torques_nm=sensor.joint_torques_nm,
            battery_v=sensor.battery_v,
            battery_current_a=sensor.battery_current_a,
            substep_grf_impulse_ns=plant.last_substep_grf_impulse_ns,
        )
        info["locomotion"] = step_m.to_dict()
        self.last_step_metrics = step_m
        self.last_state_estimate = None
        return obs, info

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)
        plant: MicroduckPlant = self.unwrapped.plant
        sensor: SensorPacket = self.unwrapped.last_sensor
        step_m = self.metrics.compute_step(
            plant.data,
            timestamp_s=sensor.timestamp_s,
            joint_torques_nm=sensor.joint_torques_nm,
            battery_v=sensor.battery_v,
            battery_current_a=sensor.battery_current_a,
            substep_grf_impulse_ns=plant.last_substep_grf_impulse_ns,
        )
        self.last_step_metrics = step_m
        info["locomotion"] = step_m.to_dict()
        if self.ekf is not None:
            est = self.ekf.update(sensor, CONTROL_DT_S)
            self.last_state_estimate = est
            gt = info.get("gt_base") or plant.get_ground_truth_base_state()
            ate = float(np.linalg.norm(est.pos_xyz[:2] - gt["pos_xyz"][:2]))
            self._ate_errors.append(ate)
            info["ekf_pos_xyz"] = est.pos_xyz.copy()
            info["ekf_vel_body_xyz"] = est.vel_body_xyz.copy()
            info["ekf_ate_m"] = ate
        if terminated or truncated:
            info["locomotion_summary"] = self.metrics.summarize().to_dict()
            if self._ate_errors:
                info["ekf_mean_ate_m"] = float(np.mean(self._ate_errors))
                info["ekf_final_ate_m"] = float(self._ate_errors[-1])
        return obs, reward, terminated, truncated, info
