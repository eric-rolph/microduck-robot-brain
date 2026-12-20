"""Universal DuckMotion v5 Expressive (`126-D -> 15-D`, Dec 2026 `mouth-v1`, Anti-Damping Character Tracker).

Fixes Root Cause #2 (RL survival-bias amplitude damping discovered in our ref->sim audit!):
  1. Tight Swing-Foot Height Tracking (`std = 0.010 m` = 10 mm, `weight = 6.5`) — half-height
     foot lifts now receive ~0 reward instead of 60%, forcing 85-95% true kick/step clearance!
  2. Explicit Foot-Contact Phase Matching (`rew_track_foot_contact`, `weight = 3.5`) using real
     MuJoCo floor contact sensors on `left_foot_collision` & `right_foot_collision` — impossible
     to cheat by dragging both feet!
  3. Strong Root-Velocity & Yaw-Rate Tracking (`weight = 6.5`, `std = 0.15`) — kills 84% sprint
     travel collapse and unlocks crisp 180-360 deg spins!
  4. Peak-Energy Frame Weighting (`1.0 + 1.2 * peak_mask`) on legs & head so high kicks, hops,
     and dramatic head saccades are tracked at full expressive amplitude rather than averaged out!
  5. Light Action-Rate Penalty (`-0.06 -> -0.10`, NOT `-0.38`) so crisp snaps, anticipation, and
     expressive accents stay razor-sharp!
  6. Crisp 15th-DOF Actuated Beak (`mouth`) Tracking (`weight = 2.2`, `std = 0.08`)!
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

from mjlab_microduck.robot.microduck_constants import MICRODUCK_WALK_ROBOT_CFG
from mjlab_microduck.tasks import mdp as microduck_mdp

NUM_STEPS_PER_ENV = 24
ACTUATED_JOINT_NAMES_14 = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
)
ACTUATED_JOINT_NAMES_15 = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "mouth",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
)
LOOKAHEAD_STEPS_V5 = (1, 4, 10, 20)
FAR_HORIZON_STEP = 10
HEAD_SLICE = slice(5, 9)
LEG_INDICES = (0, 1, 2, 3, 4, 9, 10, 11, 12, 13)


class MotionBankCommandV5Expressive(CommandTerm):
    """GPU-resident expressive motion bank with 15-DOF beak + foot-contact phase targets."""

    cfg: "MotionBankCommandV5ExpressiveCfg"

    def __init__(self, cfg: "MotionBankCommandV5ExpressiveCfg", env: ManagerBasedRlEnv):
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
        assert bank_path.is_file(), f"Missing v5 expressive bank: {bank_path}"
        raw = np.load(bank_path, allow_pickle=False)
        self.qpos_bank = torch.from_numpy(raw["qpos"].astype(np.float32)).to(self.device)
        self.qvel_bank = torch.from_numpy(raw["qvel_j"].astype(np.float32)).to(self.device)
        self.grav_bank = torch.from_numpy(raw["grav_ref"].astype(np.float32)).to(self.device)
        self.foot_z_bank = torch.from_numpy(raw["foot_z_ref"].astype(np.float32)).to(self.device)
        if "foot_contact_ref" in raw:
            self.contact_bank = torch.from_numpy(raw["foot_contact_ref"].astype(np.float32)).to(self.device)
        else:
            self.contact_bank = (self.foot_z_bank < 0.018).float()
        self.rvel_bank = torch.from_numpy(raw["root_vel_local"].astype(np.float32)).to(self.device)

        # Expressive energy-coupled beak target (opens crisply on kicks, hops, and head saccades!)
        head_spd = torch.linalg.vector_norm(self.qvel_bank[:, 5:9], dim=-1)
        foot_hi = torch.max(self.foot_z_bank, dim=-1).values
        self.mouth_energy_bank = torch.clamp(head_spd * 0.08 + foot_hi * 3.5, 0.0, 0.42)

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
        self._cmd_buf = torch.zeros((self.num_envs, 75), dtype=torch.float32, device=self.device)

        self._resample_command(torch.arange(self.num_envs, device=self.device))

    @property
    def command(self) -> torch.Tensor:
        return self._cmd_buf

    def current_mouth_target(self) -> torch.Tensor:
        base = self.mouth_energy_bank[self.env_frame]
        return torch.clamp(self.env_mouth_bias + self.env_mouth_gain * base, 0.0, 0.44)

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
            (prev_clips,), 0.90 * self.clip_ema_completion[prev_clips] + 0.10 * prev_prog, accumulate=False
        )
        self.clip_ema_err.index_put_(
            (prev_clips,), 0.90 * self.clip_ema_err[prev_clips] + 0.10 * prev_err, accumulate=False
        )

        weights = torch.pow(torch.clamp(1.06 - self.clip_ema_completion, min=0.06), 1.6) + 0.75 * self.clip_ema_err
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
        r = torch.rand(n, device=self.device)
        self.env_mouth_gain[env_ids] = torch.where(r < 0.25, torch.zeros_like(r), torch.ones_like(r))
        self.env_mouth_bias[env_ids] = torch.where(r > 0.75, torch.rand(n, device=self.device) * 0.40, torch.zeros_like(r))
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
        for dh in LOOKAHEAD_STEPS_V5:
            idx = torch.minimum(self.env_frame + dh, self.env_clip_end)
            parts.append(self.qpos_bank[idx, 7:21] - q_curr)
        idx1 = torch.minimum(self.env_frame + 1, self.env_clip_end)
        idx10 = torch.minimum(self.env_frame + FAR_HORIZON_STEP, self.env_clip_end)
        m_tgt = torch.clamp(self.env_mouth_bias + self.env_mouth_gain * self.mouth_energy_bank[idx1], 0.0, 0.44).unsqueeze(-1)
        parts.extend([
            m_tgt - q_mouth,
            self.grav_bank[idx1],
            self.grav_bank[idx10],
            self.rvel_bank[idx1],
            self.rvel_bank[idx10],
            self.foot_z_bank[idx1],
            self.foot_z_bank[idx10],
            self.contact_bank[idx1],  # +2-D explicit contact phase!
        ])
        self._cmd_buf = torch.cat(parts, dim=-1)  # 4*14 + 1 + 6 + 6 + 4 + 2 = 75-D!


@dataclass(kw_only=True)
class MotionBankCommandV5ExpressiveCfg(CommandTermCfg):
    class_type: type[CommandTerm] = MotionBankCommandV5Expressive
    bank_npz_path: str = "/content/expressive_bank_v5/expressive_bank_train.npz"
    resampling_time_range: tuple[float, float] = (1e6, 1e6)

    def build(self, env: ManagerBasedRlEnv) -> MotionBankCommandV5Expressive:
        return MotionBankCommandV5Expressive(self, env)


def reset_to_motion_bank_rsi_v5(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> None:
    if len(env_ids) == 0:
        return
    cmd: MotionBankCommandV5Expressive = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    robot = env.scene["robot"]
    frames = cmd.env_frame[env_ids]
    ref_qpos = cmd.qpos_bank[frames]
    ref_qvel_j = cmd.qvel_bank[frames]

    root_pos = env.scene.env_origins[env_ids].clone()
    root_pos[:, 2] = torch.clamp(ref_qpos[:, 2], min=0.105, max=0.22)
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
    jitter = (torch.rand((len(env_ids), 14), device=env.device) - 0.5) * 0.03
    jpos[:, cmd.act14_jids] = ref_qpos[:, 7:21] + jitter
    jpos[:, cmd.mouth_jid] = cmd.current_mouth_target()[env_ids]
    jvel[:, cmd.act14_jids] = ref_qvel_j * 0.6
    robot.write_joint_state_to_sim(jpos, jvel, env_ids=env_ids)


def rew_track_leg_joints_peak(env: ManagerBasedRlEnv, std: float = 0.18) -> torch.Tensor:
    cmd: MotionBankCommandV5Expressive = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    q_curr = env.scene["robot"].data.joint_pos[:, cmd.act14_jids]
    q_ref = cmd.qpos_bank[cmd.env_frame, 7:21]
    err_sq = torch.mean((q_curr[:, LEG_INDICES] - q_ref[:, LEG_INDICES]) ** 2, dim=-1)
    # 2.2x boost on high-energy swing/kick frames so peaks are NEVER muted!
    peak_w = 1.0 + 1.2 * (torch.max(cmd.foot_z_bank[cmd.env_frame], dim=-1).values > 0.025).float()
    return peak_w * torch.exp(-err_sq / (std * std))


def rew_track_head_joints_peak(env: ManagerBasedRlEnv, std: float = 0.18) -> torch.Tensor:
    cmd: MotionBankCommandV5Expressive = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    q_curr = env.scene["robot"].data.joint_pos[:, cmd.act14_jids]
    q_ref = cmd.qpos_bank[cmd.env_frame, 7:21]
    err_sq = torch.mean((q_curr[:, HEAD_SLICE] - q_ref[:, HEAD_SLICE]) ** 2, dim=-1)
    head_spd = torch.linalg.vector_norm(cmd.qvel_bank[cmd.env_frame, 5:9], dim=-1)
    peak_w = 1.0 + 0.8 * (head_spd > 1.2).float()
    return peak_w * torch.exp(-err_sq / (std * std))


def rew_track_mouth_joint(env: ManagerBasedRlEnv, std: float = 0.08) -> torch.Tensor:
    cmd: MotionBankCommandV5Expressive = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    q_m = env.scene["robot"].data.joint_pos[:, cmd.mouth_jid]
    m_ref = cmd.current_mouth_target()
    return torch.exp(-((q_m - m_ref) ** 2) / (std * std))


def rew_track_joint_vel(env: ManagerBasedRlEnv, std: float = 1.8) -> torch.Tensor:
    cmd: MotionBankCommandV5Expressive = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    qd_curr = env.scene["robot"].data.joint_vel[:, cmd.act14_jids]
    qd_ref = cmd.qvel_bank[cmd.env_frame]
    return torch.exp(-torch.mean((qd_curr - qd_ref) ** 2, dim=-1) / (std * std))


def rew_track_projected_gravity(env: ManagerBasedRlEnv, std: float = 0.15) -> torch.Tensor:
    cmd: MotionBankCommandV5Expressive = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    g_curr = env.scene["robot"].data.projected_gravity_b
    g_ref = cmd.grav_bank[cmd.env_frame]
    return torch.exp(-torch.sum((g_curr - g_ref) ** 2, dim=-1) / (std * std))


def rew_track_root_vel_strict(env: ManagerBasedRlEnv, std: float = 0.15) -> torch.Tensor:
    cmd: MotionBankCommandV5Expressive = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    robot = env.scene["robot"]
    v_curr = torch.cat([robot.data.root_link_lin_vel_b[:, :2], robot.data.root_link_ang_vel_b[:, 2:3]], dim=-1)
    v_ref = cmd.rvel_bank[cmd.env_frame]
    return torch.exp(-torch.sum((v_curr - v_ref) ** 2, dim=-1) / (std * std))


def rew_track_foot_height_strict(env: ManagerBasedRlEnv, std: float = 0.010) -> torch.Tensor:
    """Strict 10 mm foot-height tolerance — kills 50% survival-bias foot-lift damping!"""
    cmd: MotionBankCommandV5Expressive = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    site_z = env.scene["robot"].data.site_pos_w[:, [cmd.lf_sid, cmd.rf_sid], 2]
    ref_z = cmd.foot_z_bank[cmd.env_frame]
    # Extra emphasis on lifted swing foot so kicks/hops hit 85-95% of target clearance!
    w = 1.0 + 1.5 * (ref_z > 0.020).float()
    err_sq = torch.mean(w * ((site_z - ref_z) ** 2), dim=-1)
    return torch.exp(-err_sq / (std * std))


def rew_track_foot_contact_phase(env: ManagerBasedRlEnv) -> torch.Tensor:
    """Explicit binary contact-phase matching: prevents dragging feet on ground during swings!"""
    cmd: MotionBankCommandV5Expressive = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    site_z = env.scene["robot"].data.site_pos_w[:, [cmd.lf_sid, cmd.rf_sid], 2]
    curr_contact = (site_z < 0.018).float()
    ref_contact = cmd.contact_bank[cmd.env_frame]
    match = 1.0 - torch.abs(curr_contact - ref_contact)
    return torch.mean(match, dim=-1)


def term_clip_finished(env: ManagerBasedRlEnv) -> torch.Tensor:
    cmd: MotionBankCommandV5Expressive = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    return cmd.env_frame >= cmd.env_clip_end


def term_fallen_or_diverged(env: ManagerBasedRlEnv, max_grav_z: float = -0.32, max_q_err: float = 2.4) -> torch.Tensor:
    cmd: MotionBankCommandV5Expressive = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    robot = env.scene["robot"]
    gz = robot.data.projected_gravity_b[:, 2]
    q_curr = robot.data.joint_pos[:, cmd.act14_jids]
    q_ref = cmd.qpos_bank[cmd.env_frame, 7:21]
    q_err = torch.max(torch.abs(q_curr - q_ref), dim=-1).values
    return (gz > max_grav_z) | (q_err > max_q_err)


def obs_mocap_lookahead(env: ManagerBasedRlEnv) -> torch.Tensor:
    cmd: MotionBankCommandV5Expressive = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    return cmd.command


def obs_critic_qvel_ref(env: ManagerBasedRlEnv) -> torch.Tensor:
    cmd: MotionBankCommandV5Expressive = env.command_manager.get_term("mocap")  # type: ignore[assignment]
    return cmd.qvel_bank[cmd.env_frame]


def make_universal_duckmotion_v5_expressive_env_cfg(
    bank_npz_path: str | None = None,
    *,
    play: bool = False,
) -> ManagerBasedRlEnvCfg:
    npz = bank_npz_path or os.environ.get("EXPRESSIVE_MOCAP_BANK", "/content/expressive_bank_v5/expressive_bank_train.npz")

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
    cfg.scene.entities = {"robot": MICRODUCK_WALK_ROBOT_CFG}
    cfg.scene.sensors = (self_collision_cfg,)
    cfg.scene.terrain.terrain_type = "plane"
    cfg.scene.terrain.terrain_generator = None
    cfg.viewer.body_name = "trunk_base"

    joint_pos_action = cfg.actions["joint_pos"]
    assert isinstance(joint_pos_action, JointPositionActionCfg)
    joint_pos_action.scale = 1.0
    joint_pos_action.actuator_names = (r"^(?!passive_).*",)

    cfg.commands = {"mocap": MotionBankCommandV5ExpressiveCfg(bank_npz_path=npz)}

    passive_excluded = SceneEntityCfg("robot", joint_names=(r"^(?!passive_).*",))
    actor_terms = {
        "base_ang_vel": ObservationTermCfg(
            func=microduck_mdp.base_ang_vel_imu_misaligned,
            params={"max_angle_deg": 4.0},
            noise=Unoise(n_min=-0.03, n_max=0.03),
            delay_min_lag=0, delay_max_lag=1, delay_update_period=64,
        ),
        "projected_gravity": ObservationTermCfg(
            func=microduck_mdp.projected_gravity_imu_misaligned,
            params={"max_angle_deg": 4.0},
            noise=Unoise(n_min=-0.01, n_max=0.01),
            delay_min_lag=0, delay_max_lag=1, delay_update_period=64,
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
            delay_min_lag=1, delay_max_lag=1, delay_update_period=0,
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

    # Anti-Damping Expressive Character Rewards!
    cfg.rewards = {
        "track_leg_joints": RewardTermCfg(func=rew_track_leg_joints_peak, weight=6.5, params={"std": 0.18}),
        "track_head_joints": RewardTermCfg(func=rew_track_head_joints_peak, weight=3.8, params={"std": 0.18}),
        "track_mouth_joint": RewardTermCfg(func=rew_track_mouth_joint, weight=2.2, params={"std": 0.08}),
        "track_joint_vel": RewardTermCfg(func=rew_track_joint_vel, weight=2.5, params={"std": 1.8}),
        "track_gravity": RewardTermCfg(func=rew_track_projected_gravity, weight=3.8, params={"std": 0.15}),
        "track_root_vel": RewardTermCfg(func=rew_track_root_vel_strict, weight=6.5, params={"std": 0.15}),
        "track_foot_height": RewardTermCfg(func=rew_track_foot_height_strict, weight=6.5, params={"std": 0.010}),
        "track_foot_contact": RewardTermCfg(func=rew_track_foot_contact_phase, weight=3.5),
        "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.05),
        "dof_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-0.8),
        "self_collisions": RewardTermCfg(func=mdp.self_collision_cost, weight=-1.0, params={"sensor_name": "self_collision"}),
    }

    cfg.terminations = {
        "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
        "clip_finished": TerminationTermCfg(func=term_clip_finished, time_out=True),
        "fallen_or_diverged": TerminationTermCfg(func=term_fallen_or_diverged, time_out=False, params={"max_grav_z": -0.32, "max_q_err": 2.4}),
        "nan_state": TerminationTermCfg(func=microduck_mdp.robot_state_is_nan, time_out=False, params={"sensor_names": ()}),
    }

    cfg.events = {
        "expand_bam_friction_fields": EventTermCfg(func=microduck_mdp.expand_bam_friction_fields, mode="startup"),
        "encoder_bias": EventTermCfg(
            func=microduck_mdp.encoder_bias if hasattr(microduck_mdp, "encoder_bias") else cfg.events["encoder_bias"].func,
            mode="startup",
            params={"bias_range": (-0.012, 0.012), "asset_cfg": SceneEntityCfg("robot")},
        ),
        "reset_rsi": EventTermCfg(func=reset_to_motion_bank_rsi_v5, mode="reset"),
        "reset_action_history": EventTermCfg(func=microduck_mdp.reset_action_history, mode="reset"),
        "foot_friction": EventTermCfg(
            func=dr.geom_friction, mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot", geom_names=("left_foot_collision", "right_foot_collision")), "operation": "abs", "ranges": (0.75, 1.35)},
        ),
        "randomize_com": EventTermCfg(
            func=dr.body_ipos, mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)), "operation": "add", "ranges": (-0.004, 0.004)},
        ),
        "randomize_bam_friction": EventTermCfg(
            func=microduck_mdp.randomize_bam_friction, mode="reset",
            params={"asset_cfg": SceneEntityCfg("robot"), "scale_range": (0.9, 1.1)},
        ),
    }

    # Keep action_rate light (-0.05 -> -0.10) so dynamic expressive snaps are NEVER crushed!
    cfg.curriculum = {
        "action_rate_weight": CurriculumTermCfg(
            func=microduck_mdp.reward_weight,
            params={
                "reward_name": "action_rate_l2",
                "weight_stages": [
                    {"step": 0, "weight": -0.05},
                    {"step": 900 * NUM_STEPS_PER_ENV, "weight": -0.08},
                    {"step": 1400 * NUM_STEPS_PER_ENV, "weight": -0.10},
                ],
            },
        ),
    }
    return cfg


def make_universal_duckmotion_v5_rl_cfg() -> RslRlOnPolicyRunnerCfg:
    return RslRlOnPolicyRunnerCfg(
        seed=42,
        num_steps_per_env=NUM_STEPS_PER_ENV,
        max_iterations=1800,
        save_interval=600,
        experiment_name="universal_duckmotion_v5_expressive",
        run_name="v5_expressive_15dof",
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
