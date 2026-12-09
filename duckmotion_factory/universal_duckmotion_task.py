"""Universal Multi-Motion DuckMotion Task for mjlab / mujoco-warp (4,096 GPU envs, 14-DOF BAM M6).

Trains ONE universal motion-tracking policy (`universal_duckmotion.onnx`: 98-D -> 14-D) across
hundreds of retargeted human mocap clips (`universal_mocap_train.npz`) simultaneously using:
  1. GPU-resident zero-copy reference motion bank (438 clips / 157,975 frames)
  2. Reference State Initialization (RSI) at random valid frames across all clips
  3. Prioritized Hard-Clip Sampling (PHC-style adaptive weights toward struggling clips)
  4. Exact 50 Hz BAM M6 48-D proprioception + 50-D multi-horizon future reference lookahead:
       [gyro(3), grav(3), q_rel(14), prev_qvel(14), last_action(14),
        q_ref(t+1)-q(t)(14), q_ref(t+5)-q(t)(14), q_ref(t+12)-q(t)(14),
        grav_ref(t+1)(3), root_vel_ref(t+1)(3), foot_z_ref(t+1)(2)]  ==> 98-D -> 14-D
  5. Multi-term DeepMimic/BeyondMimic tracking rewards + early divergence termination
"""

from __future__ import annotations

import math
import os
from copy import deepcopy
from dataclasses import dataclass, field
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

from mjlab_microduck.robot.microduck_constants import MICRODUCK_WALK_ROBOT_CFG
from mjlab_microduck.tasks import mdp as microduck_mdp

NUM_STEPS_PER_ENV = 24
ACTUATED_JOINT_NAMES = (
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
LOOKAHEAD_STEPS = (1, 5, 12)
HEAD_SLICE = slice(5, 9)
LEG_INDICES = (0, 1, 2, 3, 4, 9, 10, 11, 12, 13)


class MotionBankCommand(CommandTerm):
    """GPU-resident multi-clip motion bank with RSI + PHC prioritized hard-clip sampling."""

    cfg: "MotionBankCommandCfg"

    def __init__(self, cfg: "MotionBankCommandCfg", env: ManagerBasedRlEnv):
        super().__init__(cfg, env)
        self.robot = env.scene["robot"]
        self.act_jids = torch.tensor(
            [self.robot.joint_names.index(n) for n in ACTUATED_JOINT_NAMES],
            dtype=torch.long,
            device=self.device,
        )
        self.lf_sid = self.robot.site_names.index("left_foot")
        self.rf_sid = self.robot.site_names.index("right_foot")

        # Load motion bank into GPU VRAM (~25 MB)
        bank_path = Path(cfg.bank_npz_path)
        assert bank_path.is_file(), f"Missing motion bank: {bank_path}"
        raw = np.load(bank_path, allow_pickle=False)
        self.qpos_bank = torch.from_numpy(raw["qpos"].astype(np.float32)).to(self.device)  # (M, 21)
        self.qvel_bank = torch.from_numpy(raw["qvel_j"].astype(np.float32)).to(self.device)  # (M, 14)
        self.grav_bank = torch.from_numpy(raw["grav_ref"].astype(np.float32)).to(self.device)  # (M, 3)
        self.foot_z_bank = torch.from_numpy(raw["foot_z_ref"].astype(np.float32)).to(self.device)  # (M, 2)
        self.rvel_bank = torch.from_numpy(raw["root_vel_local"].astype(np.float32)).to(self.device)  # (M, 3)

        offsets = raw["clip_offsets"].astype(np.int64)
        self.clip_starts = torch.from_numpy(offsets[:-1]).to(self.device)  # (C,)
        self.clip_ends = torch.from_numpy(offsets[1:]).to(self.device)  # (C,)
        self.clip_lens = self.clip_ends - self.clip_starts  # (C,)
        self.num_clips = int(len(self.clip_starts))

        # Per-env active clip & frame cursor
        self.env_clip = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.env_frame = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.env_start_frame = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self.env_clip_end = torch.ones(self.num_envs, dtype=torch.long, device=self.device)

        # Prioritized Hard-Clip Sampling EMA completion ratio per clip
        self.clip_ema_completion = torch.full((self.num_clips,), 0.5, dtype=torch.float32, device=self.device)
        self._cmd_buf = torch.zeros((self.num_envs, 50), dtype=torch.float32, device=self.device)

        # Initialize all envs
        self._resample_command(torch.arange(self.num_envs, device=self.device))

    @property
    def command(self) -> torch.Tensor:
        return self._cmd_buf

    def _update_metrics(self) -> None:
        q_curr = self.robot.data.joint_pos[:, self.act_jids]
        q_ref = self.qpos_bank[self.env_frame, 7:21]
        self.metrics["joint_err_rad"] = torch.linalg.vector_norm(q_curr - q_ref, dim=-1) / math.sqrt(14.0)
        self.metrics["mean_clip_completion"] = self.clip_ema_completion.mean().expand(self.num_envs)

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        n = len(env_ids)
        if n == 0:
            return
        # Update EMA completion for finished clips
        prev_clips = self.env_clip[env_ids]
        prev_lens = torch.clamp(self.clip_lens[prev_clips].float(), min=1.0)
        prev_prog = torch.clamp((self.env_frame[env_ids] - self.env_start_frame[env_ids]).float() / prev_lens, 0.0, 1.0)
        # Scatter mean-ish EMA update
        self.clip_ema_completion.index_put_(
            (prev_clips,),
            0.92 * self.clip_ema_completion[prev_clips] + 0.08 * prev_prog,
            accumulate=False,
        )

        # PHC-style prioritized sampling: hard clips sampled more often, uniform floor guarantees coverage
        weights = torch.pow(torch.clamp(1.08 - self.clip_ema_completion, min=0.08), 1.4)
        probs = weights / weights.sum()
        sampled_clips = torch.multinomial(probs, n, replacement=True)

        starts = self.clip_starts[sampled_clips]
        ends = self.clip_ends[sampled_clips]
        lens = self.clip_lens[sampled_clips]

        # 20% start at clip beginning (clean full-clip rollout), 80% RSI random interior frame
        max_offset = torch.clamp(lens - 30, min=1)
        rand_off = (torch.rand(n, device=self.device) * max_offset.float()).long()
        start_from_zero = torch.rand(n, device=self.device) < 0.20
        frame_off = torch.where(start_from_zero, torch.zeros_like(rand_off), rand_off)

        self.env_clip[env_ids] = sampled_clips
        self.env_start_frame[env_ids] = starts + frame_off
        self.env_frame[env_ids] = starts + frame_off
        self.env_clip_end[env_ids] = ends - 1
        self._refresh_cmd_buf()

    def _update_command(self) -> None:
        # Advance cursor by 1 control tick (50 Hz), clamped at clip end
        self.env_frame = torch.minimum(self.env_frame + 1, self.env_clip_end)
        self._refresh_cmd_buf()

    def _refresh_cmd_buf(self) -> None:
        q_curr = self.robot.data.joint_pos[:, self.act_jids]
        parts = []
        for dh in LOOKAHEAD_STEPS:
            idx = torch.minimum(self.env_frame + dh, self.env_clip_end)
            parts.append(self.qpos_bank[idx, 7:21] - q_curr)
        idx1 = torch.minimum(self.env_frame + 1, self.env_clip_end)
        parts.append(self.grav_bank[idx1])
        parts.append(self.rvel_bank[idx1])
        parts.append(self.foot_z_bank[idx1])
        self._cmd_buf = torch.cat(parts, dim=-1)


@dataclass(kw_only=True)
class MotionBankCommandCfg(CommandTermCfg):
    class_type: type[CommandTerm] = MotionBankCommand
    bank_npz_path: str = "/content/universal_mocap_train.npz"
    resampling_time_range: tuple[float, float] = (1e6, 1e6)

    def build(self, env: ManagerBasedRlEnv) -> MotionBankCommand:
        return MotionBankCommand(self, env)


# ==============================================================================
# RSI Reset Event: initialize robot directly at the sampled reference frame!
# ==============================================================================
def reset_to_motion_bank_rsi(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0:
        return
    cmd: MotionBankCommand = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    robot = env.scene["robot"]
    frames = cmd.env_frame[env_ids]

    ref_qpos = cmd.qpos_bank[frames]  # (n, 21)
    ref_qvel_j = cmd.qvel_bank[frames]  # (n, 14)

    # Place root at env origin + reference z + reference orientation (+ tiny noise for robustness)
    root_pos = env.scene.env_origins[env_ids].clone()
    root_pos[:, 2] = torch.clamp(ref_qpos[:, 2], min=0.105, max=0.20)
    root_quat = ref_qpos[:, 3:7].clone()
    root_vel = torch.zeros((len(env_ids), 6), dtype=torch.float32, device=env.device)

    # Rotate local ref linear velocity into world frame using ref yaw
    rvel_l = cmd.rvel_bank[frames]
    w, qx, qy, qz = root_quat.unbind(-1)
    yaw = torch.atan2(2.0 * (w * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
    c, s = torch.cos(yaw), torch.sin(yaw)
    root_vel[:, 0] = c * rvel_l[:, 0] - s * rvel_l[:, 1]
    root_vel[:, 1] = s * rvel_l[:, 0] + c * rvel_l[:, 1]
    root_vel[:, 5] = rvel_l[:, 2]

    root_state = torch.cat([root_pos, root_quat, root_vel], dim=-1)
    robot.write_root_state_to_sim(root_state, env_ids=env_ids)

    # Set actuated 14 joints to reference pose + tiny jitter, passive joints to default
    jpos = robot.data.default_joint_pos[env_ids].clone()
    jvel = torch.zeros_like(jpos)
    jitter = (torch.rand((len(env_ids), 14), device=env.device) - 0.5) * 0.04
    jpos[:, cmd.act_jids] = ref_qpos[:, 7:21] + jitter
    jvel[:, cmd.act_jids] = ref_qvel_j * 0.5
    robot.write_joint_state_to_sim(jpos, jvel, env_ids=env_ids)


# ==============================================================================
# Multi-Term DeepMimic / BeyondMimic Tracking Rewards & Early Termination
# ==============================================================================
def rew_track_leg_joints(env: ManagerBasedRlEnv, std: float = 0.25) -> torch.Tensor:
    cmd: MotionBankCommand = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    q_curr = env.scene["robot"].data.joint_pos[:, cmd.act_jids]
    q_ref = cmd.qpos_bank[cmd.env_frame, 7:21]
    err_sq = torch.mean((q_curr[:, LEG_INDICES] - q_ref[:, LEG_INDICES]) ** 2, dim=-1)
    return torch.exp(-err_sq / (std * std))


def rew_track_head_joints(env: ManagerBasedRlEnv, std: float = 0.30) -> torch.Tensor:
    cmd: MotionBankCommand = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    q_curr = env.scene["robot"].data.joint_pos[:, cmd.act_jids]
    q_ref = cmd.qpos_bank[cmd.env_frame, 7:21]
    err_sq = torch.mean((q_curr[:, HEAD_SLICE] - q_ref[:, HEAD_SLICE]) ** 2, dim=-1)
    return torch.exp(-err_sq / (std * std))


def rew_track_joint_vel(env: ManagerBasedRlEnv, std: float = 2.0) -> torch.Tensor:
    cmd: MotionBankCommand = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    qd_curr = env.scene["robot"].data.joint_vel[:, cmd.act_jids]
    qd_ref = cmd.qvel_bank[cmd.env_frame]
    err_sq = torch.mean((qd_curr - qd_ref) ** 2, dim=-1)
    return torch.exp(-err_sq / (std * std))


def rew_track_projected_gravity(env: ManagerBasedRlEnv, std: float = 0.18) -> torch.Tensor:
    cmd: MotionBankCommand = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    g_curr = env.scene["robot"].data.projected_gravity_b
    g_ref = cmd.grav_bank[cmd.env_frame]
    err_sq = torch.sum((g_curr - g_ref) ** 2, dim=-1)
    return torch.exp(-err_sq / (std * std))


def rew_track_root_vel(env: ManagerBasedRlEnv, std: float = 0.28) -> torch.Tensor:
    cmd: MotionBankCommand = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    robot = env.scene["robot"]
    v_lin = robot.data.root_link_lin_vel_b[:, :2]
    v_yaw = robot.data.root_link_ang_vel_b[:, 2:3]
    v_curr = torch.cat([v_lin, v_yaw], dim=-1)
    v_ref = cmd.rvel_bank[cmd.env_frame]
    err_sq = torch.sum((v_curr - v_ref) ** 2, dim=-1)
    return torch.exp(-err_sq / (std * std))


def rew_track_foot_height(env: ManagerBasedRlEnv, std: float = 0.025) -> torch.Tensor:
    cmd: MotionBankCommand = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    site_z = env.scene["robot"].data.site_pos_w[:, [cmd.lf_sid, cmd.rf_sid], 2]
    ref_z = cmd.foot_z_bank[cmd.env_frame]
    err_sq = torch.mean((site_z - ref_z) ** 2, dim=-1)
    return torch.exp(-err_sq / (std * std))


def term_clip_finished(env: ManagerBasedRlEnv) -> torch.Tensor:
    cmd: MotionBankCommand = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    return cmd.env_frame >= cmd.env_clip_end


def term_fallen_or_diverged(env: ManagerBasedRlEnv, max_grav_z: float = -0.35, max_q_err: float = 2.0) -> torch.Tensor:
    cmd: MotionBankCommand = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    robot = env.scene["robot"]
    gz = robot.data.projected_gravity_b[:, 2]
    q_curr = robot.data.joint_pos[:, cmd.act_jids]
    q_ref = cmd.qpos_bank[cmd.env_frame, 7:21]
    q_err = torch.max(torch.abs(q_curr - q_ref), dim=-1).values
    return (gz > max_grav_z) | (q_err > max_q_err)


def obs_mocap_lookahead(env: ManagerBasedRlEnv) -> torch.Tensor:
    cmd: MotionBankCommand = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    return cmd.command


def obs_critic_qvel_ref(env: ManagerBasedRlEnv) -> torch.Tensor:
    cmd: MotionBankCommand = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    return cmd.qvel_bank[cmd.env_frame]


def make_universal_duckmotion_env_cfg(
    bank_npz_path: str | None = None,
    *,
    play: bool = False,
    r2_polish: bool = False,
) -> ManagerBasedRlEnvCfg:
    """Build the 14-DOF BAM M6 Universal Multi-Motion Tracker environment config."""
    npz = bank_npz_path or os.environ.get("UNIVERSAL_MOCAP_BANK", "/content/universal_mocap_train.npz")

    self_collision_cfg = ContactSensorCfg(
        name="self_collision",
        primary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        secondary=ContactMatch(mode="subtree", pattern="trunk_base", entity="robot"),
        fields=("found",),
        reduce="none",
        num_slots=1,
    )

    cfg = make_velocity_env_cfg()
    cfg.episode_length_s = 12.0
    cfg.scene.entities = {"robot": MICRODUCK_WALK_ROBOT_CFG}
    cfg.scene.sensors = (self_collision_cfg,)
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.viewer.body_name = "trunk_base"

    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = 1.0

    # Replace commands with GPU MotionBankCommand
    cfg.commands = {"mocap": MotionBankCommandCfg(bank_npz_path=npz)}

    # Clean observations: exact 48-D BAM M6 proprio + 50-D multi-horizon mocap lookahead = 98-D!
    passive_excluded = SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",))
    actor_terms = {
        "base_ang_vel": ObservationTermCfg(
            func=microduck_mdp.base_ang_vel_imu_misaligned,
            params={"max_angle_deg": 4.0},
            noise=Unoise(n_min=-0.03, n_max=0.03),
            delay_min_lag=0,
            delay_max_lag=1,
            delay_update_period=64,
        ),
        "projected_gravity": ObservationTermCfg(
            func=microduck_mdp.projected_gravity_imu_misaligned,
            params={"max_angle_deg": 4.0},
            noise=Unoise(n_min=-0.01, n_max=0.01),
            delay_min_lag=0,
            delay_max_lag=1,
            delay_update_period=64,
        ),
        "joint_pos": ObservationTermCfg(
            func=mdp.joint_pos_rel,
            params={"asset_cfg": deepcopy(passive_excluded), "biased": True},
            noise=Unoise(n_min=-0.002, n_max=0.002),
        ),
        "joint_vel": ObservationTermCfg(
            func=mdp.joint_vel_rel,
            params={"asset_cfg": deepcopy(passive_excluded)},
            noise=Unoise(n_min=-0.20, n_max=0.20),
            delay_min_lag=1,
            delay_max_lag=1,
            delay_update_period=0,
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

    # DeepMimic / BeyondMimic Universal Tracking Rewards
    if r2_polish:
        # RSI Round 2 Hypothesis: tighter leg std (0.16) + boosted joint_vel (2.5) + root_vel (4.0)
        # fixes the 2 extreme `bn_dash` falls and cuts high-speed `bn_run`/`g1_karate` RMSE!
        cfg.rewards = {
            "track_leg_joints": RewardTermCfg(func=rew_track_leg_joints, weight=6.5, params={"std": 0.16}),
            "track_head_joints": RewardTermCfg(func=rew_track_head_joints, weight=3.5, params={"std": 0.20}),
            "track_joint_vel": RewardTermCfg(func=rew_track_joint_vel, weight=2.5, params={"std": 1.8}),
            "track_gravity": RewardTermCfg(func=rew_track_projected_gravity, weight=4.0, params={"std": 0.14}),
            "track_root_vel": RewardTermCfg(func=rew_track_root_vel, weight=4.0, params={"std": 0.22}),
            "track_foot_height": RewardTermCfg(func=rew_track_foot_height, weight=3.0, params={"std": 0.020}),
            "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.35),
            "dof_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-1.0),
            "self_collisions": RewardTermCfg(func=mdp.self_collision_cost, weight=-1.0, params={"sensor_name": "self_collision"}),
            "body_ang_vel": RewardTermCfg(
                func=mdp.body_angular_velocity_penalty,
                weight=-0.02,
                params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",))},
            ),
        }
    else:
        cfg.rewards = {
            "track_leg_joints": RewardTermCfg(func=rew_track_leg_joints, weight=5.0, params={"std": 0.25}),
            "track_head_joints": RewardTermCfg(func=rew_track_head_joints, weight=3.0, params={"std": 0.28}),
            "track_joint_vel": RewardTermCfg(func=rew_track_joint_vel, weight=1.5, params={"std": 2.2}),
            "track_gravity": RewardTermCfg(func=rew_track_projected_gravity, weight=3.5, params={"std": 0.16}),
            "track_root_vel": RewardTermCfg(func=rew_track_root_vel, weight=3.0, params={"std": 0.28}),
            "track_foot_height": RewardTermCfg(func=rew_track_foot_height, weight=2.5, params={"std": 0.024}),
            "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.05),
            "dof_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-1.0),
            "self_collisions": RewardTermCfg(func=mdp.self_collision_cost, weight=-1.0, params={"sensor_name": "self_collision"}),
            "body_ang_vel": RewardTermCfg(
                func=mdp.body_angular_velocity_penalty,
                weight=-0.02,
                params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",))},
            ),
        }

    # Terminations
    cfg.terminations = {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "clip_finished": TerminationTermCfg(func=term_clip_finished, time_out=True),
        "fallen_or_diverged": TerminationTermCfg(func=term_fallen_or_diverged, time_out=False, params={"max_grav_z": -0.35, "max_q_err": 2.2}),
        "nan_state": TerminationTermCfg(func=microduck_mdp.robot_state_is_nan, time_out=False, params={"sensor_names": ()}),
    }

    # Events: BAM friction expansion + RSI reset + moderate sim-to-real DR
    cfg.events = {
        "expand_bam_friction_fields": EventTermCfg(func=microduck_mdp.expand_bam_friction_fields, mode="startup"),
        "encoder_bias": EventTermCfg(
            func=microduck_mdp.encoder_bias if hasattr(microduck_mdp, "encoder_bias") else cfg.events["encoder_bias"].func,
            mode="startup",
            params={"bias_range": (-0.012, 0.012), "asset_cfg": SceneEntityCfg("robot")},
        ),
        "reset_rsi": EventTermCfg(func=reset_to_motion_bank_rsi, mode="reset"),
        "reset_action_history": EventTermCfg(func=microduck_mdp.reset_action_history, mode="reset"),
        "foot_friction": EventTermCfg(
            func=dr.geom_friction,
            mode="reset",
            params={
                "asset_cfg": SceneEntityCfg("robot", geom_names=("left_foot_collision", "right_foot_collision")),
                "operation": "abs",
                "ranges": (0.7, 1.3),
            },
        ),
        "randomize_com": EventTermCfg(
            func=dr.body_ipos,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)), "operation": "add", "ranges": (-0.004, 0.004)},
        ),
        "randomize_bam_friction": EventTermCfg(
            func=microduck_mdp.randomize_bam_friction,
            mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot"), "scale_range": (0.9, 1.1)},
        ),
    }

    # Smoothness curriculum: let tracking converge fast, then polish servo smoothness
    cfg.curriculum = {
        "action_rate_weight": CurriculumTermCfg(
            func=microduck_mdp.reward_weight,
            params={
                "reward_name": "action_rate_l2",
                "weight_stages": [
                    {"step": 0, "weight": -0.05},
                    {"step": 800 * NUM_STEPS_PER_ENV, "weight": -0.15},
                    {"step": 1500 * NUM_STEPS_PER_ENV, "weight": -0.30},
                    {"step": 2200 * NUM_STEPS_PER_ENV, "weight": -0.45},
                ],
            },
        ),
    }
    return cfg


def make_universal_duckmotion_rl_cfg() -> RslRlOnPolicyRunnerCfg:
    """High-capacity 768->512->256 MLP PPO policy for 438+ multi-motion tracking."""
    return RslRlOnPolicyRunnerCfg(
        seed=42,
        num_steps_per_env=NUM_STEPS_PER_ENV,
        max_iterations=3000,
        save_interval=500,
        experiment_name="universal_duckmotion",
        run_name="universal_duckmotion_v1",
        logger="tensorboard",
        obs_groups={"actor": ("actor",), "critic": ("critic",)},
        actor=RslRlModelCfg(
            hidden_dims=(768, 512, 256),
            activation="elu",
            obs_normalization=True,
            distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.6},
        ),
        critic=RslRlModelCfg(
            hidden_dims=(768, 512, 256),
            activation="elu",
            obs_normalization=True,
        ),
        algorithm=RslRlPpoAlgorithmCfg(
            value_loss_coef=1.0,
            use_clipped_value_loss=True,
            clip_param=0.2,
            entropy_coef=0.005,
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
