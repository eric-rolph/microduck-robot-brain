"""Universal DuckMotion v4 (`124-D -> 15-D`, Dec 2026 `mouth-v1` + Real Servo Backlash + Push-Hardened).

Built on Pollen Robotics' Dec 2026 `pollen-robotics/microduck_rl` (`main`):
  1. True 15-DOF actuated robot (`14` legs+head + `mouth` at index 9) with expressive
     energy-coupled beak/mouth tracking (`mouth_ref` in `[0.0, 0.38]` rad).
  2. Real Hardware Sim-to-Real Physics (`MICRODUCK_WALK_BACKLASH_ROBOT_CFG`):
     - `±1°` serial gear backlash on every servo (`BacklashEncoderBamActuatorCfg`)
     - Metal-gear XL330-M288-T + 1 A current limit + battery voltage sag (`6.5-8.2 V`)
     - Firmware action lag (`3-6` steps = `15-30 ms`) + IMU lag (`0-2` steps)
     - Slippery/rough floor friction DR (`0.45-1.40`), CoM jitter (`±6 mm`), encoder bias (`±0.018 rad`)
     - Ramped external push perturbations (`push_by_setting_velocity`: `±0.05 -> ±0.18 -> ±0.28 m/s` XY)
  3. Observation space (`124-D`):
     - `51-D` exact Dec 2026 `mouth-v1` backlash-encoder proprio (`3` gyro + `3` grav + `15` q_rel + `15` qvel + `15` last_act)
     - `73-D` 4-horizon lookahead (`4*14=56` leg/head deltas at `t+1,4,10,20` + `1` mouth target delta +
       dual-horizon `t+1, t+10` grav `6`, root_vel `6`, foot_z `4`).
"""

from __future__ import annotations

import math
import os
from copy import deepcopy
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
from mjlab.envs.mdp import dr
from mjlab.envs.mdp.actions import JointPositionActionCfg
from mjlab.managers import (
    CommandTerm,
    CommandTermCfg,
    CurriculumTermCfg,
    EventTermCfg,
    ObservationGroupCfg,
    ObservationTermCfg,
    RewardTermCfg,
    TerminationTermCfg,
)
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.rl import RslRlModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg
from mjlab.sensor import ContactMatch, ContactSensorCfg
from mjlab.tasks.velocity import mdp
from mjlab.tasks.velocity.velocity_env_cfg import make_velocity_env_cfg
from mjlab.utils.noise import UniformNoiseCfg as Unoise

from mjlab_microduck.robot.microduck_constants import MICRODUCK_WALK_BACKLASH_ROBOT_CFG
from mjlab_microduck.tasks import mdp as microduck_mdp
from mjlab_microduck.tasks.backlash import make_backlash_variant

NUM_STEPS_PER_ENV = 24
ACTUATED_JOINT_NAMES_14 = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
)
ACTUATED_JOINT_NAMES_15 = (
    "left_hip_yaw",
    "left_hip_roll",
    "left_hip_pitch",
    "left_knee",
    "left_ankle",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
    "mouth",
    "right_hip_yaw",
    "right_hip_roll",
    "right_hip_pitch",
    "right_knee",
    "right_ankle",
)
LOOKAHEAD_STEPS_V4 = (1, 4, 10, 20)
FAR_HORIZON_STEP = 10
HEAD_SLICE = slice(5, 9)
LEG_INDICES = (0, 1, 2, 3, 4, 9, 10, 11, 12, 13)


class MotionBankCommandV4Mouth(CommandTerm):
    """GPU-resident 5,000+ clip bank with 15-DOF mouth-v1 target & dual-signal PHC hard-clip sampling."""

    cfg: "MotionBankCommandV4MouthCfg"

    def __init__(self, cfg: "MotionBankCommandV4MouthCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        self.act14_jids = torch.tensor(
            [self.robot.joint_names.index(n) for n in ACTUATED_JOINT_NAMES_14],
            dtype=torch.long,
            device=self.device,
        )
        self.mouth_jid = self.robot.joint_names.index("mouth")
        self.lf_sid = self.robot.site_names.index("left_foot")
        self.rf_sid = self.robot.site_names.index("right_foot")

        bank_path = Path(cfg.bank_npz_path)
        assert bank_path.is_file(), f"Missing 5k motion bank: {bank_path}"
        raw = np.load(bank_path, allow_pickle=False)
        self.qpos_bank = torch.from_numpy(raw["qpos"].astype(np.float32)).to(self.device)
        self.qvel_bank = torch.from_numpy(raw["qvel_j"].astype(np.float32)).to(self.device)
        self.grav_bank = torch.from_numpy(raw["grav_ref"].astype(np.float32)).to(self.device)
        self.foot_z_bank = torch.from_numpy(raw["foot_z_ref"].astype(np.float32)).to(self.device)
        self.rvel_bank = torch.from_numpy(raw["root_vel_local"].astype(np.float32)).to(self.device)

        # Synthesize expressive, smooth energy-coupled beak/mouth reference (0.0 .. 0.36 rad)
        # so the 15th mouth DOF learns crisp, balanced opening/closing synced to head/motion energy!
        head_spd = torch.linalg.vector_norm(self.qvel_bank[:, 5:9], dim=-1)
        self.mouth_energy_bank = torch.clamp(head_spd * 0.09, 0.0, 0.36)

        offsets = raw["clip_offsets"].astype(np.int64)
        self.clip_starts = torch.from_numpy(offsets[:-1]).to(self.device)
        self.clip_ends = torch.from_numpy(offsets[1:]).to(self.device)
        self.clip_lens = self.clip_ends - self.clip_starts
        self.num_clips = int(len(self.clip_starts))

        self.env_clip = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.env_frame = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.env_start_frame = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.env_clip_end = torch.ones(self.num_envs, dtype=torch.long, device=self.device)
        self.env_mouth_gain = torch.ones(self.num_envs, dtype=torch.float32, device=self.device)
        self.env_mouth_bias = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.env_err_acc = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
        self.env_steps = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

        self.clip_ema_completion = torch.full((self.num_clips,), 0.5, dtype=torch.float32, device=self.device)
        self.clip_ema_err = torch.full((self.num_clips,), 0.25, dtype=torch.float32, device=self.device)
        self._cmd_buf = torch.zeros((self.num_envs, 73), dtype=torch.float32, device=self.device)

        self._resample_command(torch.arange(self.num_envs, device=self.device))

    @property
    def command(self) -> torch.Tensor:
        return self._cmd_buf

    def current_mouth_target(self) -> torch.Tensor:
        base = self.mouth_energy_bank[self.env_frame]
        return torch.clamp(self.env_mouth_bias + self.env_mouth_gain * base, 0.0, 0.38)

    def _update_metrics(self) -> None:
        q_curr = self.robot.data.joint_pos[:, self.act14_jids]
        q_ref = self.qpos_bank[self.env_frame, 7:21]
        err = torch.linalg.vector_norm(q_curr - q_ref, dim=-1) / math.sqrt(14.0)
        self.env_err_acc += err
        self.env_steps += 1.0
        self.metrics["joint_err_rad"] = err
        self.metrics["mean_clip_completion"] = self.clip_ema_completion.mean().expand(self.num_envs)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0:
            return
        prev_clips = self.env_clip[env_ids]
        prev_lens = torch.clamp(self.clip_lens[prev_clips].float(), min=1.0)
        prev_prog = torch.clamp((self.env_frame[env_ids] - self.env_start_frame[env_ids]).float() / prev_lens, 0.0, 1.0)
        prev_err = torch.clamp(self.env_err_acc[env_ids] / torch.clamp(self.env_steps[env_ids], min=1.0), 0.0, 1.0)

        self.clip_ema_completion.index_put_(
            (prev_clips,), 0.92 * self.clip_ema_completion[prev_clips] + 0.08 * prev_prog, accumulate=False
        )
        self.clip_ema_err.index_put_(
            (prev_clips,), 0.92 * self.clip_ema_err[prev_clips] + 0.08 * prev_err, accumulate=False
        )

        weights = torch.pow(torch.clamp(1.06 - self.clip_ema_completion, min=0.06), 1.6) + 0.65 * self.clip_ema_err
        probs = weights / weights.sum()
        sampled_clips = torch.multinomial(probs, n, replacement=True)

        starts = self.clip_starts[sampled_clips]
        ends = self.clip_ends[sampled_clips]
        lens = self.clip_lens[sampled_clips]

        max_offset = torch.clamp(lens - 30, min=1)
        rand_off = (torch.rand(n, device=self.device) * max_offset.float()).long()
        start_from_zero = torch.rand(n, device=self.device) < 0.25
        frame_off = torch.where(start_from_zero, torch.zeros_like(rand_off), rand_off)

        self.env_clip[env_ids] = sampled_clips
        self.env_start_frame[env_ids] = starts + frame_off
        self.env_frame[env_ids] = starts + frame_off
        self.env_clip_end[env_ids] = ends - 1
        # Mix quiet-beak (30%), energy-coupled expressive beak (50%), and explicit open-beak (20%)
        r = torch.rand(n, device=self.device)
        self.env_mouth_gain[env_ids] = torch.where(r < 0.30, torch.zeros_like(r), torch.ones_like(r))
        self.env_mouth_bias[env_ids] = torch.where(r > 0.80, torch.rand(n, device=self.device) * 0.32, torch.zeros_like(r))
        self.env_err_acc[env_ids] = 0.0
        self.env_steps[env_ids] = 0.0
        self._refresh_cmd_buf()

    def _update_command(self) -> None:
        self.env_frame = torch.minimum(self.env_frame + 1, self.env_clip_end)
        self._refresh_cmd_buf()

    def _refresh_cmd_buf(self) -> None:
        q_curr = self.robot.data.joint_pos[:, self.act14_jids]
        q_mouth = self.robot.data.joint_pos[:, self.mouth_jid : self.mouth_jid + 1]
        parts = []
        for dh in LOOKAHEAD_STEPS_V4:
            idx = torch.minimum(self.env_frame + dh, self.env_clip_end)
            parts.append(self.qpos_bank[idx, 7:21] - q_curr)
        idx1 = torch.minimum(self.env_frame + 1, self.env_clip_end)
        idx10 = torch.minimum(self.env_frame + FAR_HORIZON_STEP, self.env_clip_end)
        m_tgt = torch.clamp(self.env_mouth_bias + self.env_mouth_gain * self.mouth_energy_bank[idx1], 0.0, 0.38).unsqueeze(-1)
        parts.extend([
            m_tgt - q_mouth,
            self.grav_bank[idx1],
            self.grav_bank[idx10],
            self.rvel_bank[idx1],
            self.rvel_bank[idx10],
            self.foot_z_bank[idx1],
            self.foot_z_bank[idx10],
        ])
        self._cmd_buf = torch.cat(parts, dim=-1)  # 4*14 + 1 + 6 + 6 + 4 = 73-D!


@dataclass(kw_only=True)
class MotionBankCommandV4MouthCfg(CommandTermCfg):
    class_type: type[CommandTerm] = MotionBankCommandV4Mouth
    bank_npz_path: str = "/content/universal_mocap_5k/universal_mocap_5k_train.npz"
    resampling_time_range: tuple[float, float] = (1e6, 1e6)

    def build(self, env: ManagerBasedRlEnv) -> MotionBankCommandV4Mouth:
        return MotionBankCommandV4Mouth(self, env)


def reset_to_motion_bank_rsi_v4(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0:
        return
    cmd: MotionBankCommandV4Mouth = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    robot = env.scene["robot"]
    frames = cmd.env_frame[env_ids]

    ref_qpos = cmd.qpos_bank[frames]
    ref_qvel_j = cmd.qvel_bank[frames]

    root_pos = env.scene.env_origins[env_ids].clone()
    root_pos[:, 2] = torch.clamp(ref_qpos[:, 2], min=0.105, max=0.20)
    root_quat = ref_qpos[:, 3:7].clone()
    root_vel = torch.zeros((len(env_ids), 6), dtype=torch.float32, device=env.device)

    rvel_l = cmd.rvel_bank[frames]
    w, qx, qy, qz = root_quat.unbind(-1)
    yaw = torch.atan2(2.0 * (w * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    c, s = torch.cos(yaw), torch.sin(yaw)
    root_vel[:, 0] = c * rvel_l[:, 0] - s * rvel_l[:, 1]
    root_vel[:, 1] = s * rvel_l[:, 0] + c * rvel_l[:, 1]
    root_vel[:, 5] = rvel_l[:, 2]

    robot.write_root_state_to_sim(torch.cat([root_pos, root_quat, root_vel], dim=-1), env_ids=env_ids)

    jpos = robot.data.default_joint_pos[env_ids].clone()
    jvel = torch.zeros_like(jpos)
    jitter = (torch.rand((len(env_ids), 14), device=env.device) - 0.5) * 0.04
    jpos[:, cmd.act14_jids] = ref_qpos[:, 7:21] + jitter
    jpos[:, cmd.mouth_jid] = cmd.current_mouth_target()[env_ids]
    jvel[:, cmd.act14_jids] = ref_qvel_j * 0.5
    robot.write_joint_state_to_sim(jpos, jvel, env_ids=env_ids)


def rew_track_leg_joints(env: ManagerBasedRlEnv, std: float = 0.20) -> torch.Tensor:
    cmd: MotionBankCommandV4Mouth = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    q_curr = env.scene["robot"].data.joint_pos[:, cmd.act14_jids]
    q_ref = cmd.qpos_bank[cmd.env_frame, 7:21]
    err_sq = torch.mean((q_curr[:, LEG_INDICES] - q_ref[:, LEG_INDICES]) ** 2, dim=-1)
    return torch.exp(-err_sq / (std * std))


def rew_track_head_joints(env: ManagerBasedRlEnv, std: float = 0.24) -> torch.Tensor:
    cmd: MotionBankCommandV4Mouth = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    q_curr = env.scene["robot"].data.joint_pos[:, cmd.act14_jids]
    q_ref = cmd.qpos_bank[cmd.env_frame, 7:21]
    err_sq = torch.mean((q_curr[:, HEAD_SLICE] - q_ref[:, HEAD_SLICE]) ** 2, dim=-1)
    return torch.exp(-err_sq / (std * std))


def rew_track_mouth_joint(env: ManagerBasedRlEnv, std: float = 0.12) -> torch.Tensor:
    cmd: MotionBankCommandV4Mouth = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    q_m = env.scene["robot"].data.joint_pos[:, cmd.mouth_jid]
    m_ref = cmd.current_mouth_target()
    return torch.exp(-((q_m - m_ref) ** 2) / (std * std))


def rew_track_joint_vel(env: ManagerBasedRlEnv, std: float = 1.9) -> torch.Tensor:
    cmd: MotionBankCommandV4Mouth = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    qd_curr = env.scene["robot"].data.joint_vel[:, cmd.act14_jids]
    qd_ref = cmd.qvel_bank[cmd.env_frame]
    err_sq = torch.mean((qd_curr - qd_ref) ** 2, dim=-1)
    return torch.exp(-err_sq / (std * std))


def rew_track_projected_gravity(env: ManagerBasedRlEnv, std: float = 0.15) -> torch.Tensor:
    cmd: MotionBankCommandV4Mouth = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    g_curr = env.scene["robot"].data.projected_gravity_b
    g_ref = cmd.grav_bank[cmd.env_frame]
    return torch.exp(-torch.sum((g_curr - g_ref) ** 2, dim=-1) / (std * std))


def rew_track_root_vel(env: ManagerBasedRlEnv, std: float = 0.24) -> torch.Tensor:
    cmd: MotionBankCommandV4Mouth = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    robot = env.scene["robot"]
    v_curr = torch.cat([robot.data.root_link_lin_vel_b[:, :2], robot.data.root_link_ang_vel_b[:, 2:3]], dim=-1)
    v_ref = cmd.rvel_bank[cmd.env_frame]
    return torch.exp(-torch.sum((v_curr - v_ref) ** 2, dim=-1) / (std * std))


def rew_track_foot_height(env: ManagerBasedRlEnv, std: float = 0.022) -> torch.Tensor:
    cmd: MotionBankCommandV4Mouth = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    site_z = env.scene["robot"].data.site_pos_w[:, [cmd.lf_sid, cmd.rf_sid], 2]
    ref_z = cmd.foot_z_bank[cmd.env_frame]
    return torch.exp(-torch.mean((site_z - ref_z) ** 2, dim=-1) / (std * std))


def term_clip_finished(env: ManagerBasedRlEnv) -> torch.Tensor:
    cmd: MotionBankCommandV4Mouth = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    return cmd.env_frame >= cmd.env_clip_end


def term_fallen_or_diverged(env: ManagerBasedRlEnv, max_grav_z: float = -0.35, max_q_err: float = 2.2) -> torch.Tensor:
    cmd: MotionBankCommandV4Mouth = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    robot = env.scene["robot"]
    gz = robot.data.projected_gravity_b[:, 2]
    q_curr = robot.data.joint_pos[:, cmd.act14_jids]
    q_ref = cmd.qpos_bank[cmd.env_frame, 7:21]
    q_err = torch.max(torch.abs(q_curr - q_ref), dim=-1).values
    return (gz > max_grav_z) | (q_err > max_q_err)


def obs_mocap_lookahead(env: ManagerBasedRlEnv) -> torch.Tensor:
    cmd: MotionBankCommandV4Mouth = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    return cmd.command


def obs_critic_qvel_ref(env: ManagerBasedRlEnv) -> torch.Tensor:
    cmd: MotionBankCommandV4Mouth = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    return cmd.qvel_bank[cmd.env_frame]


def make_universal_duckmotion_v4_mouth_env_cfg(
    bank_npz_path: str | None = None,
    *,
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    npz = bank_npz_path or os.environ.get("UNIVERSAL_MOCAP_BANK", "/content/universal_mocap_5k/universal_mocap_5k_train.npz")

    self_collision_cfg = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )

    cfg = make_velocity_env_cfg()
    cfg.episode_length_s = 10.0
    cfg.scene.sensors = (self_collision_cfg,)
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.viewer.body_name = "trunk_base"

    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = 1.0
    joint_pos_action.actuator_names = (r"^(?!passive_).*",)

    cfg.commands = {"mocap": MotionBankCommandV4MouthCfg(bank_npz_path=npz)}

    passive_excluded = SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",))
    actor_terms = {
        "base_ang_vel": ObservationTermCfg(
            func=microduck_mdp.base_ang_vel_imu_misaligned,
            params={"max_angle_deg": 5.0},
            noise=Unoise(n_min=-0.04, n_max=0.04),
            delay_min_lag=0,
            delay_max_lag=2,  # 0..40ms IMU jitter!
            delay_update_period=48,
        ),
        "projected_gravity": ObservationTermCfg(
            func=microduck_mdp.projected_gravity_imu_misaligned,
            params={"max_angle_deg": 5.0},
            noise=Unoise(n_min=-0.015, n_max=0.015),
            delay_min_lag=0,
            delay_max_lag=2,
            delay_update_period=48,
        ),
        "joint_pos": ObservationTermCfg(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": deepcopy(passive_excluded), "biased": True},
            noise=Unoise(n_min=-0.004, n_max=0.004),
        ),
        "joint_vel": ObservationTermCfg(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": deepcopy(passive_excluded)},
            noise=Unoise(n_min=-0.25, n_max=0.25),
            delay_min_lag=1,
            delay_max_lag=2,
            delay_update_period=48,
        ),
        "actions": ObservationTermCfg(func=mdp.last_action),
        "mocap_lookahead": ObservationTermCfg(func=obs_mocap_lookahead),
    }
    critic_terms = {
        "base_lin_vel": ObservationTermCfg(func=mdp.base_lin_vel),
        "base_ang_vel": ObservationTermCfg(func=mdp.base_ang_vel),
        "projected_gravity": ObservationTermCfg(func=mdp.projected_gravity),
        "joint_pos": ObservationTermCfg(func=mdp.joint_pos_rel, params={"asset_cfg": deepcopy(passive_excluded), "biased": False}),
        "joint_vel": ObservationTermCfg(func=mdp.joint_vel_rel, params={"asset_cfg": deepcopy(passive_excluded)}),
        "actions": ObservationTermCfg(func=mdp.last_action),
        "mocap_lookahead": ObservationTermCfg(func=obs_mocap_lookahead),
        "ref_qvel": ObservationTermCfg(func=obs_critic_qvel_ref),
    }
    cfg.observations = {
        "actor": ObservationGroupCfg(terms=actor_terms, enable_corruption=not play),
        "critic": ObservationGroupCfg(terms=critic_terms, enable_corruption=False),
    }

    cfg.rewards = {
        "track_leg_joints": RewardTermCfg(func=rew_track_leg_joints, weight=5.5, params={"std": 0.20}),
        "track_head_joints": RewardTermCfg(func=rew_track_head_joints, weight=3.2, params={"std": 0.22}),
        "track_mouth_joint": RewardTermCfg(func=rew_track_mouth_joint, weight=1.2, params={"std": 0.12}),
        "track_joint_vel": RewardTermCfg(func=rew_track_joint_vel, weight=1.8, params={"std": 1.9}),
        "track_gravity": RewardTermCfg(func=rew_track_projected_gravity, weight=4.2, params={"std": 0.15}),
        "track_root_vel": RewardTermCfg(func=rew_track_root_vel, weight=3.5, params={"std": 0.24}),
        "track_foot_height": RewardTermCfg(func=rew_track_foot_height, weight=2.8, params={"std": 0.022}),
        "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.06),
        "dof_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-1.0),
        "self_collisions": RewardTermCfg(func=mdp.self_collision_cost, weight=-1.0, params={"sensor_name": "self_collision"}),
        "body_ang_vel": RewardTermCfg(
            func=mdp.body_angular_velocity_penalty,
            weight=-0.025,
            params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",))},
        ),
    }

    cfg.terminations = {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "clip_finished": TerminationTermCfg(func=term_clip_finished, time_out=True),
        "fallen_or_diverged": TerminationTermCfg(func=term_fallen_or_diverged, time_out=False, params={"max_grav_z": -0.35, "max_q_err": 2.2}),
        "nan_state": TerminationTermCfg(func=microduck_mdp.robot_state_is_nan, time_out=False, params={"sensor_names": ()}),
    }

    cfg.events = {
        "expand_bam_friction_fields": EventTermCfg(func=microduck_mdp.expand_bam_friction_fields, mode="startup"),
        "encoder_bias": EventTermCfg(
            func=microduck_mdp.encoder_bias if hasattr(microduck_mdp, "encoder_bias") else cfg.events["encoder_bias"].func,
            mode="startup",
            params={"bias_range": (-0.018, 0.018), "asset_cfg": SceneEntityCfg("robot")},
        ),
        "reset_rsi": EventTermCfg(func=reset_to_motion_bank_rsi_v4, mode="reset"),
        "reset_action_history": EventTermCfg(func=microduck_mdp.reset_action_history, mode="reset"),
        "foot_friction": EventTermCfg(
            func=dr.geom_friction,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=("left_foot_collision", "right_foot_collision")),
                "operation": "abs",
                "ranges": (0.45, 1.40),  # Slippery tile to grippy rubber mat!
            },
        ),
        "randomize_com": EventTermCfg(
            func=dr.body_ipos,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)), "operation": "add", "ranges": (-0.006, 0.006)},
        ),
        "randomize_bam_friction": EventTermCfg(
            func=microduck_mdp.randomize_bam_friction,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot"), "scale_range": (0.85, 1.15)},
        ),
        "push_robot": EventTermCfg(
            func=mdp.push_by_setting_velocity,
            mode="interval",
            interval_range_s=(2.5, 5.0),
            params={"velocity_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05)}},
        ),
    }

    cfg.curriculum = {
        "push_magnitude": CurriculumTermCfg(
            func=microduck_mdp.push_curriculum,
            params={
                "event_name": "push_robot",
                "push_stages": [
                    {"step": 0, "velocity_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05)}},
                    {"step": 800 * NUM_STEPS_PER_ENV, "velocity_range": {"x": (-0.18, 0.18), "y": (-0.18, 0.18)}},
                    {"step": 1800 * NUM_STEPS_PER_ENV, "velocity_range": {"x": (-0.28, 0.28), "y": (-0.28, 0.28)}},
                ],
            },
        ),
        "action_rate_weight": CurriculumTermCfg(
            func=microduck_mdp.reward_weight,
            params={
                "reward_name": "action_rate_l2",
                "weight_stages": [
                    {"step": 0, "weight": -0.06},
                    {"step": 1000 * NUM_STEPS_PER_ENV, "weight": -0.18},
                    {"step": 2200 * NUM_STEPS_PER_ENV, "weight": -0.35},
                ],
            },
        ),
        "leg_tracking_tighten": CurriculumTermCfg(
            func=microduck_mdp.reward_weight,
            params={
                "reward_name": "track_leg_joints",
                "weight_stages": [
                    {"step": 0, "weight": 5.5},
                    {"step": 1400 * NUM_STEPS_PER_ENV, "weight": 6.8},
                    {"step": 2600 * NUM_STEPS_PER_ENV, "weight": 7.5},
                ],
            },
        ),
    }

    # Activate official Dec 2026 15-DOF mouth-v1 + ±1° serial servo backlash + metal-gear XL330 + voltage sag!
    cfg = make_backlash_variant(cfg, robot_cfg=MICRODUCK_WALK_BACKLASH_ROBOT_CFG)
    return cfg


def make_universal_duckmotion_v4_rl_cfg() -> RslRlOnPolicyRunnerCfg:
    return RslRlOnPolicyRunnerCfg(
        seed=42,
        num_steps_per_env=NUM_STEPS_PER_ENV,
        max_iterations=3500,
        save_interval=1000,
        experiment_name="universal_duckmotion_v4_mouth_v1",
        run_name="v4_mouth_v1_backlash_push",
        logger="tensorboard",
        obs_groups={"actor": ("actor",), "critic": ("critic",)},
        actor=RslRlModelCfg(
            hidden_dims=(1024, 768, 512),
            activation="elu",
            obs_normalization=True,
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.55},
        ),
        critic=RslRlModelCfg(
            hidden_dims=(1024, 768, 512),
            activation="elu",
            obs_normalization=True,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.004,
            num_learning_epochs=5,
            num_mini_batches=4,
            learning_rate=1.0e-3,
            schedule="adaptive",
            gamma=0.99,
            lam=0.95,
            desired_kl=0.01,
            max_grad_norm=1.0,
        ),
    )
