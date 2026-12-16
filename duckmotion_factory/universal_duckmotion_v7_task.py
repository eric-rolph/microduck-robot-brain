"""Universal DuckMotion v7 (`330-D -> 15-D`, History-Conditioned + Root-Drift Termination).

Directly fixes the failure modes exposed in our v4/v5 physics audit:
  1. Kills "running-in-place" (`15.3%` locomotion travel in v5) via:
     - World-frame cumulative planar root-anchor tracking (`rew_track_root_pos_anchor`)
     - Hard root-drift early termination (`term_fallen_or_root_drift`: ||sim_xy - ref_xy|| > 0.22 m)
     - Strong body-frame linear/yaw velocity tracking (`rew_track_root_vel_strict`, std=0.12)
     - Explicit stance-foot horizontal slip penalty (`rew_stance_foot_slip` via finite-differenced `site_pos_w`)
  2. Eliminates stateless hesitation under backlash/latency/friction DR via:
     - 5-tick proprioception history buffer (`HISTORY_LEN = 5`, 5 * 51-D = 255-D)
       paired with 75-D dual-horizon mocap + 2-D foot-contact lookahead = 330-D actor obs.
     - Strictly idempotent read-only `obs_proprio_history_v7` (history updates occur ONCE per
       physics step inside `MotionBankCommandV7Universal._update_command` + on reset — never
       double-pushed between `actor` and `critic`!).
  3. Full v6-grade sim-to-real DR (backlash, foot friction, CoM, BAM friction, encoder bias,
     push curriculum, action-rate curriculum, `nan_state` termination).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import os
from pathlib import Path
from typing import Any

import numpy as np
import torch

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

HISTORY_LEN_V7 = 5
PROPRIO_DIM_V7 = 51  # gyro(3) + grav(3) + qpos_rel(15) + qvel(15) + last_act(15)
CMD_DIM_V7 = 75      # 4*14 lookahead_q + mouth_delta(1) + grav(6) + rvel(6) + fz(4) + contact(2)
OBS_DIM_V7 = HISTORY_LEN_V7 * PROPRIO_DIM_V7 + CMD_DIM_V7  # 330-D
ACT_DIM_V7 = 15

LOOKAHEAD_STEPS_V7 = (1, 4, 10, 20)
FAR_HORIZON_STEP = 10
HEAD_SLICE = slice(5, 9)
LEG_INDICES = (0, 1, 2, 3, 4, 9, 10, 11, 12, 13)
ROOT_DRIFT_TERMINATION_M = 0.22
ROOT_DRIFT_WARMUP_TICKS = 15
DT_CTRL = 0.02


class ProprioHistoryBuffer:
    """Pure-PyTorch idempotent ring buffer shared by unit tests & `MotionBankCommandV7Universal`.

    Invariant: reading (`flattened()`) NEVER mutates state; only explicit `reset_envs(...)`
    or `push_tick(...)` (called strictly once per control step) advances history.
    """

    def __init__(self, num_envs: int, history_len: int = HISTORY_LEN_V7, proprio_dim: int = PROPRIO_DIM_V7, device: str | torch.device = "cpu") -> None:
        self.num_envs = int(num_envs)
        self.history_len = int(history_len)
        self.proprio_dim = int(proprio_dim)
        self.buf = torch.zeros((self.num_envs, self.history_len, self.proprio_dim), dtype=torch.float32, device=device)

    def reset_envs(self, env_ids: torch.Tensor, init_proprio: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        self.buf[env_ids] = init_proprio.unsqueeze(1).expand(-1, self.history_len, -1).clone()

    def push_tick(self, proprio_tick: torch.Tensor) -> None:
        self.buf = torch.roll(self.buf, shifts=-1, dims=1)
        self.buf[:, -1, :] = proprio_tick

    def flattened(self) -> torch.Tensor:
        """Strictly read-only flattened `(num_envs, history_len * proprio_dim)` view."""
        return self.buf.reshape(self.num_envs, self.history_len * self.proprio_dim)


def build_v7_observation_numpy(
    proprio_history: np.ndarray,
    cmd_75: np.ndarray,
) -> np.ndarray:
    """Pure-NumPy canonical v7 330-D observation packer (shared by Python player & golden tests)."""
    hist = np.asarray(proprio_history, dtype=np.float32).reshape(HISTORY_LEN_V7, PROPRIO_DIM_V7)
    cmd = np.asarray(cmd_75, dtype=np.float32).reshape(CMD_DIM_V7)
    return np.concatenate([hist.reshape(-1), cmd], axis=0).astype(np.float32)


def compute_root_drift_m(
    sim_xy: np.ndarray,
    sim_origin_xy: np.ndarray,
    ref_xy: np.ndarray,
    ref_origin_xy: np.ndarray,
    init_yaw_delta_rad: float = 0.0,
) -> float:
    """Compute world-aligned planar drift between simulated robot travel and reference clip travel."""
    d_sim = np.asarray(sim_xy, dtype=np.float64) - np.asarray(sim_origin_xy, dtype=np.float64)
    d_ref = np.asarray(ref_xy, dtype=np.float64) - np.asarray(ref_origin_xy, dtype=np.float64)
    c, s = math.cos(init_yaw_delta_rad), math.sin(init_yaw_delta_rad)
    rot_ref = np.array([c * d_ref[0] - s * d_ref[1], s * d_ref[0] + c * d_ref[1]], dtype=np.float64)
    return float(np.linalg.norm(d_sim - rot_ref))


# Optional mjlab training stack (available on Colab GPU / mjlab installs; gracefully deferred locally)
try:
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

    _HAS_MJLAB = True
except Exception:
    _HAS_MJLAB = False


if _HAS_MJLAB:

    class MotionBankCommandV7Universal(CommandTerm):
        """GPU-resident physics-filtered bank with cumulative root-anchor tracking & single-push 5-tick history."""

        cfg: "MotionBankCommandV7UniversalCfg"

        def __init__(self, cfg: "MotionBankCommandV7UniversalCfg", env: ManagerBasedRlEnv):
            super().__init__(cfg, env)
            self.robot = env.scene["robot"]
            self.enable_obs_noise = bool(cfg.enable_obs_noise)
            self.max_imu_misalign_rad = math.radians(float(cfg.max_imu_misalign_deg))
            self.act14_jids = torch.tensor(
                [self.robot.joint_names.index(n) for n in ACTUATED_JOINT_NAMES_14],
                dtype=torch.long,
                device=self.device,
            )
            self.act15_jids = torch.tensor(
                [self.robot.joint_names.index(n) for n in ACTUATED_JOINT_NAMES_15],
                dtype=torch.long,
                device=self.device,
            )
            self.mouth_jid = self.robot.joint_names.index("mouth")
            self.lf_sid = self.robot.site_names.index("left_foot")
            self.rf_sid = self.robot.site_names.index("right_foot")

            bank_path = Path(cfg.bank_npz_path)
            assert bank_path.is_file(), f"Missing v7 motion bank: {bank_path}"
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

            head_spd = torch.linalg.vector_norm(self.qvel_bank[:, 5:9], dim=-1)
            foot_hi = torch.max(self.foot_z_bank, dim=-1).values
            self.mouth_energy_bank = torch.clamp(head_spd * 0.08 + foot_hi * 3.2, 0.0, 0.42)

            offsets = raw["clip_offsets"].astype(np.int64)
            self.clip_starts = torch.from_numpy(offsets[:-1]).to(self.device)
            self.clip_ends = torch.from_numpy(offsets[1:]).to(self.device)
            self.num_clips = int(len(self.clip_starts))

            if "motion_classes" in raw:
                is_loco = np.array([str(c) == "locomotion" for c in raw["motion_classes"]], dtype=np.float32)
            else:
                is_loco = np.ones(self.num_clips, dtype=np.float32)
            self.clip_loco_boost = torch.from_numpy(1.0 + 0.85 * is_loco).to(self.device)

            self.env_clip = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self.env_frame = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self.env_start_frame = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self.env_clip_end = torch.ones(self.num_envs, dtype=torch.long, device=self.device)
            self.env_mouth_gain = torch.ones(self.num_envs, dtype=torch.float32, device=self.device)
            self.env_mouth_bias = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
            self.env_err_acc = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
            self.env_steps = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

            self.env_sim_origin_xy = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)
            self.env_ref_origin_xy = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)
            self.env_ep_ticks = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self._just_reset = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)

            # Per-env randomized IMU misalignment (roll/pitch/yaw <= 5 deg) & 0-2 tick sensor lag
            self.imu_rot_dr = torch.eye(3, dtype=torch.float32, device=self.device).unsqueeze(0).repeat(self.num_envs, 1, 1)
            self._raw_imu_qvel_ring = torch.zeros((self.num_envs, 3, 21), dtype=torch.float32, device=self.device)
            self._imu_lag_ticks = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self._qvel_lag_ticks = torch.ones(self.num_envs, dtype=torch.long, device=self.device)

            # Previous foot site world XY for temporally-synchronized stance slip computation
            self.prev_foot_xy = torch.zeros((self.num_envs, 2, 2), dtype=torch.float32, device=self.device)
            self.curr_foot_slip_spd = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)

            # Single-push idempotent 5-tick proprioception history buffers (noisy actor + clean critic)
            self.history = ProprioHistoryBuffer(self.num_envs, HISTORY_LEN_V7, PROPRIO_DIM_V7, device=self.device)
            self.clean_history = ProprioHistoryBuffer(self.num_envs, HISTORY_LEN_V7, PROPRIO_DIM_V7, device=self.device)

            self.clip_ema_completion = torch.full((self.num_clips,), 0.5, dtype=torch.float32, device=self.device)
            self.clip_ema_err = torch.full((self.num_clips,), 0.25, dtype=torch.float32, device=self.device)
            self._cmd_buf = torch.zeros((self.num_envs, CMD_DIM_V7), dtype=torch.float32, device=self.device)
            self._resample_command(torch.arange(self.num_envs, device=self.device))

        @property
        def command(self) -> torch.Tensor:
            return self._cmd_buf

        def _sample_imu_dr(self, env_ids: torch.Tensor) -> None:
            if len(env_ids) == 0:
                return
            if not self.enable_obs_noise or self.max_imu_misalign_rad <= 0.0:
                eye = torch.eye(3, dtype=torch.float32, device=self.device).unsqueeze(0).expand(len(env_ids), -1, -1)
                self.imu_rot_dr[env_ids] = eye
                self._imu_lag_ticks[env_ids] = 0
                self._qvel_lag_ticks[env_ids] = 1
                return
            ang = (torch.rand((len(env_ids), 3), device=self.device) * 2.0 - 1.0) * self.max_imu_misalign_rad
            cr, sr = torch.cos(ang[:, 0]), torch.sin(ang[:, 0])
            cp, sp = torch.cos(ang[:, 1]), torch.sin(ang[:, 1])
            cy, sy = torch.cos(ang[:, 2]), torch.sin(ang[:, 2])
            r = torch.zeros((len(env_ids), 3, 3), dtype=torch.float32, device=self.device)
            r[:, 0, 0] = cy * cp
            r[:, 0, 1] = cy * sp * sr - sy * cr
            r[:, 0, 2] = cy * sp * cr + sy * sr
            r[:, 1, 0] = sy * cp
            r[:, 1, 1] = sy * sp * sr + cy * cr
            r[:, 1, 2] = sy * sp * cr - cy * sr
            r[:, 2, 0] = -sp
            r[:, 2, 1] = cp * sr
            r[:, 2, 2] = cp * cr
            self.imu_rot_dr[env_ids] = r
            self._imu_lag_ticks[env_ids] = torch.randint(0, 3, (len(env_ids),), device=self.device)
            self._qvel_lag_ticks[env_ids] = torch.randint(1, 3, (len(env_ids),), device=self.device)

        def current_proprio_51(
            self,
            env_ids: torch.Tensor | None = None,
            *,
            noisy: bool = False,
            update_delay_ring: bool = False,
        ) -> torch.Tensor:
            robot = self.robot
            enc_bias = getattr(robot.data, "encoder_bias", None)
            if env_ids is None:
                gyro_clean = robot.data.root_link_ang_vel_b
                grav_clean = robot.data.projected_gravity_b
                q_rel = robot.data.joint_pos[:, self.act15_jids] - robot.data.default_joint_pos[:, self.act15_jids]
                qd_clean = robot.data.joint_vel[:, self.act15_jids]
                last_act = self._env.action_manager.action[:, :15]
                if update_delay_ring:
                    cur_pack = torch.cat([gyro_clean, grav_clean, qd_clean], dim=-1)
                    self._raw_imu_qvel_ring = torch.roll(self._raw_imu_qvel_ring, shifts=1, dims=1)
                    self._raw_imu_qvel_ring[:, 0, :] = cur_pack
                if noisy and self.enable_obs_noise:
                    ar = torch.arange(self.num_envs, device=self.device)
                    imu_delayed = self._raw_imu_qvel_ring[ar, self._imu_lag_ticks, :6]
                    qd_delayed = self._raw_imu_qvel_ring[ar, self._qvel_lag_ticks, 6:21]
                    gyro = torch.bmm(self.imu_rot_dr, imu_delayed[:, :3].unsqueeze(-1)).squeeze(-1)
                    grav = torch.bmm(self.imu_rot_dr, imu_delayed[:, 3:6].unsqueeze(-1)).squeeze(-1)
                    if enc_bias is not None:
                        q_rel = q_rel + enc_bias[:, self.act15_jids]
                    # Per-channel calibrated sim-to-real noise matching v6 (NEVER corrupts last_act!)
                    gyro = gyro + (torch.rand_like(gyro) * 2.0 - 1.0) * 0.04
                    grav = grav + (torch.rand_like(grav) * 2.0 - 1.0) * 0.015
                    q_rel = q_rel + (torch.rand_like(q_rel) * 2.0 - 1.0) * 0.004
                    qd = qd_delayed + (torch.rand_like(qd_delayed) * 2.0 - 1.0) * 0.25
                else:
                    gyro, grav, qd = gyro_clean, grav_clean, qd_clean
            else:
                gyro_clean = robot.data.root_link_ang_vel_b[env_ids]
                grav_clean = robot.data.projected_gravity_b[env_ids]
                q_rel = robot.data.joint_pos[env_ids][:, self.act15_jids] - robot.data.default_joint_pos[env_ids][:, self.act15_jids]
                qd_clean = robot.data.joint_vel[env_ids][:, self.act15_jids]
                last_act = torch.zeros((len(env_ids), 15), dtype=torch.float32, device=self.device)
                if update_delay_ring:
                    cur_pack = torch.cat([gyro_clean, grav_clean, qd_clean], dim=-1)
                    self._raw_imu_qvel_ring[env_ids] = cur_pack.unsqueeze(1).expand(-1, 3, -1).clone()
                if noisy and self.enable_obs_noise:
                    r_sub = self.imu_rot_dr[env_ids]
                    gyro = torch.bmm(r_sub, gyro_clean.unsqueeze(-1)).squeeze(-1)
                    grav = torch.bmm(r_sub, grav_clean.unsqueeze(-1)).squeeze(-1)
                    if enc_bias is not None:
                        q_rel = q_rel + enc_bias[env_ids][:, self.act15_jids]
                    gyro = gyro + (torch.rand_like(gyro) * 2.0 - 1.0) * 0.04
                    grav = grav + (torch.rand_like(grav) * 2.0 - 1.0) * 0.015
                    q_rel = q_rel + (torch.rand_like(q_rel) * 2.0 - 1.0) * 0.004
                    qd = qd_clean + (torch.rand_like(qd_clean) * 2.0 - 1.0) * 0.25
                else:
                    gyro, grav, qd = gyro_clean, grav_clean, qd_clean
            return torch.cat([gyro, grav, q_rel, qd, last_act], dim=-1)

        def compute_current_foot_slip(self) -> torch.Tensor:
            """Synchronously compute stance foot horizontal speed (m/s) for reward evaluation."""
            curr_xy = self.robot.data.site_pos_w[:, [self.lf_sid, self.rf_sid], :2]
            raw_slip = torch.linalg.vector_norm(curr_xy - self.prev_foot_xy, dim=-1) / DT_CTRL
            first_tick = ((self.env_ep_ticks == 0) | self._just_reset).unsqueeze(-1)
            return torch.where(first_tick, torch.zeros_like(raw_slip), raw_slip)

        def current_mouth_target(self) -> torch.Tensor:
            base = self.mouth_energy_bank[self.env_frame]
            return torch.clamp(self.env_mouth_bias + self.env_mouth_gain * base, 0.0, 0.44)

        def current_root_drift_m(self) -> torch.Tensor:
            sim_dxy = self.robot.data.root_link_pos_w[:, :2] - self.env_sim_origin_xy
            ref_dxy = self.qpos_bank[self.env_frame, :2] - self.env_ref_origin_xy
            return torch.linalg.vector_norm(sim_dxy - ref_dxy, dim=-1)

        def _update_metrics(self) -> None:
            q_curr = self.robot.data.joint_pos[:, self.act14_jids]
            q_ref = self.qpos_bank[self.env_frame, 7:21]
            err = torch.linalg.vector_norm(q_curr - q_ref, dim=-1) / math.sqrt(14.0)
            drift = self.current_root_drift_m()
            self.env_err_acc += err + 0.8 * drift
            self.env_steps += 1.0
            self.metrics["joint_err_rad"] = err
            self.metrics["root_drift_m"] = drift

        def _resample_command(self, env_ids: torch.Tensor) -> None:
            if len(env_ids) == 0:
                return
            done_steps = self.env_steps[env_ids]
            valid = done_steps > 5.0
            if torch.any(valid):
                v_ids = env_ids[valid]
                c_old = self.env_clip[v_ids]
                rem = torch.clamp(self.clip_ends[c_old] - 1 - self.env_start_frame[v_ids], min=1).float()
                comp = torch.clamp((self.env_frame[v_ids] - self.env_start_frame[v_ids]).float() / rem, 0.0, 1.0)
                mean_e = self.env_err_acc[v_ids] / torch.clamp(self.env_steps[v_ids], min=1.0)
                self.clip_ema_completion[c_old] = 0.90 * self.clip_ema_completion[c_old] + 0.10 * comp
                self.clip_ema_err[c_old] = 0.90 * self.clip_ema_err[c_old] + 0.10 * mean_e

            weights = self.clip_loco_boost * (
                (1.15 - self.clip_ema_completion) ** 1.6 + 0.65 * torch.clamp(self.clip_ema_err, 0.0, 0.8) + 0.08
            )
            probs = weights / torch.sum(weights)
            chosen = torch.multinomial(probs, len(env_ids), replacement=True)

            starts = self.clip_starts[chosen]
            ends = self.clip_ends[chosen]
            lens = torch.clamp(ends - starts - 24, min=1)
            rand_off = (torch.rand(len(env_ids), device=self.device) * lens.float()).long()
            zero_mask = torch.rand(len(env_ids), device=self.device) < 0.30
            rand_off = torch.where(zero_mask, torch.zeros_like(rand_off), rand_off)

            self.env_clip[env_ids] = chosen
            self.env_start_frame[env_ids] = starts + rand_off
            self.env_frame[env_ids] = starts + rand_off
            self.env_clip_end[env_ids] = ends - 1
            self.env_mouth_gain[env_ids] = 0.75 + 0.55 * torch.rand(len(env_ids), device=self.device)
            self.env_mouth_bias[env_ids] = 0.04 * torch.rand(len(env_ids), device=self.device)
            self.env_err_acc[env_ids] = 0.0
            self.env_steps[env_ids] = 0.0
            self.env_ep_ticks[env_ids] = 0
            self.env_sim_origin_xy[env_ids] = self._env.scene.env_origins[env_ids, :2]
            self.env_ref_origin_xy[env_ids] = self.qpos_bank[self.env_frame[env_ids], :2]
            self._refresh_cmd_buf()

        def _update_command(self) -> None:
            # Advance ONLY non-just-reset envs (prevents double-push and frame-0 skip on reset!)
            curr_xy = self.robot.data.site_pos_w[:, [self.lf_sid, self.rf_sid], :2]
            self.curr_foot_slip_spd = self.compute_current_foot_slip()
            self.prev_foot_xy = curr_xy.clone()

            active_mask = ~self._just_reset
            if torch.any(active_mask):
                p_clean = self.current_proprio_51(noisy=False, update_delay_ring=True)
                p_noisy = self.current_proprio_51(noisy=True, update_delay_ring=False)
                # Push only active envs (leave just-reset envs at their freshly initialized history!)
                if torch.all(active_mask):
                    self.clean_history.push_tick(p_clean)
                    self.history.push_tick(p_noisy)
                else:
                    a_ids = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
                    self.clean_history.buf[a_ids] = torch.roll(self.clean_history.buf[a_ids], shifts=-1, dims=1)
                    self.clean_history.buf[a_ids, -1, :] = p_clean[a_ids]
                    self.history.buf[a_ids] = torch.roll(self.history.buf[a_ids], shifts=-1, dims=1)
                    self.history.buf[a_ids, -1, :] = p_noisy[a_ids]
                self.env_frame = torch.where(active_mask, torch.minimum(self.env_frame + 1, self.env_clip_end), self.env_frame)
                self.env_ep_ticks = torch.where(active_mask, self.env_ep_ticks + 1, self.env_ep_ticks)

            self._just_reset[:] = False
            self._refresh_cmd_buf()

        def _refresh_cmd_buf(self) -> None:
            q_curr = self.robot.data.joint_pos[:, self.act14_jids]
            q_mouth = self.robot.data.joint_pos[:, self.mouth_jid : self.mouth_jid + 1]
            parts = [
                self.qpos_bank[torch.minimum(self.env_frame + dh, self.env_clip_end), 7:21] - q_curr
                for dh in LOOKAHEAD_STEPS_V7
            ]
            idx1 = torch.minimum(self.env_frame + 1, self.env_clip_end)
            idx10 = torch.minimum(self.env_frame + FAR_HORIZON_STEP, self.env_clip_end)
            mouth_delta = self.current_mouth_target().unsqueeze(-1) - q_mouth
            parts.extend([
                mouth_delta,
                self.grav_bank[idx1],
                self.grav_bank[idx10],
                self.rvel_bank[idx1],
                self.rvel_bank[idx10],
                self.foot_z_bank[idx1],
                self.foot_z_bank[idx10],
                self.contact_bank[idx1],
            ])
            self._cmd_buf = torch.cat(parts, dim=-1)

    @dataclass(kw_only=True)
    class MotionBankCommandV7UniversalCfg(CommandTermCfg):
        class_type: type[CommandTerm] = MotionBankCommandV7Universal
        bank_npz_path: str = "/content/universal_mocap_5k/universal_mocap_5k_train_v7_filtered.npz"
        resampling_time_range: tuple[float, float] = (1e6, 1e6)
        enable_obs_noise: bool = True
        max_imu_misalign_deg: float = 5.0

        def build(self, env: ManagerBasedRlEnv) -> MotionBankCommandV7Universal:
            return MotionBankCommandV7Universal(self, env)

    def reset_to_motion_bank_rsi_v7(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> None:
        if len(env_ids) == 0:
            return
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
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
        jvel[:, cmd.act14_jids] = ref_qvel_j * 0.65
        robot.write_joint_state_to_sim(jpos, jvel, env_ids=env_ids)

        cmd.env_sim_origin_xy[env_ids] = root_pos[:, :2]
        cmd.env_ref_origin_xy[env_ids] = ref_qpos[:, :2]
        cmd.env_ep_ticks[env_ids] = 0
        cmd._just_reset[env_ids] = True
        cmd._sample_imu_dr(env_ids)
        cmd.prev_foot_xy[env_ids] = robot.data.site_pos_w[env_ids][:, [cmd.lf_sid, cmd.rf_sid], :2].clone()
        cmd.curr_foot_slip_spd[env_ids] = 0.0
        p0_clean = cmd.current_proprio_51(env_ids, noisy=False, update_delay_ring=True)
        p0_noisy = cmd.current_proprio_51(env_ids, noisy=True, update_delay_ring=False)
        cmd.clean_history.reset_envs(env_ids, p0_clean)
        cmd.history.reset_envs(env_ids, p0_noisy)
        cmd._refresh_cmd_buf()

    def rew_track_root_pos_anchor(env: ManagerBasedRlEnv, std: float = 0.08) -> torch.Tensor:
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        drift = cmd.current_root_drift_m()
        return torch.exp(-(drift * drift) / (std * std))

    def rew_track_root_vel_strict(env: ManagerBasedRlEnv, std: float = 0.12) -> torch.Tensor:
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        robot = env.scene["robot"]
        v_curr = torch.cat([robot.data.root_link_lin_vel_b[:, :2], robot.data.root_link_ang_vel_b[:, 2:3]], dim=-1)
        return torch.exp(-torch.sum((v_curr - cmd.rvel_bank[cmd.env_frame]) ** 2, dim=-1) / (std * std))

    def rew_stance_foot_slip(env: ManagerBasedRlEnv) -> torch.Tensor:
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        site_z = env.scene["robot"].data.site_pos_w[:, [cmd.lf_sid, cmd.rf_sid], 2]
        in_stance = (site_z < 0.020).float()
        return torch.mean(in_stance * cmd.compute_current_foot_slip(), dim=-1)

    def rew_track_joint_vel(env: ManagerBasedRlEnv, std: float = 1.8) -> torch.Tensor:
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        qd_curr = env.scene["robot"].data.joint_vel[:, cmd.act14_jids]
        return torch.exp(-torch.mean((qd_curr - cmd.qvel_bank[cmd.env_frame]) ** 2, dim=-1) / (std * std))

    def rew_track_foot_height_strict(env: ManagerBasedRlEnv, std: float = 0.010) -> torch.Tensor:
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        site_z = env.scene["robot"].data.site_pos_w[:, [cmd.lf_sid, cmd.rf_sid], 2]
        ref_z = cmd.foot_z_bank[cmd.env_frame]
        w = 1.0 + 1.8 * (ref_z > 0.020).float()
        return torch.exp(-torch.mean(w * ((site_z - ref_z) ** 2), dim=-1) / (std * std))

    def rew_track_foot_contact_phase(env: ManagerBasedRlEnv) -> torch.Tensor:
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        site_z = env.scene["robot"].data.site_pos_w[:, [cmd.lf_sid, cmd.rf_sid], 2]
        curr_contact = (site_z < 0.018).float()
        return torch.mean(1.0 - torch.abs(curr_contact - cmd.contact_bank[cmd.env_frame]), dim=-1)

    def rew_track_leg_joints_peak(env: ManagerBasedRlEnv, std: float = 0.16) -> torch.Tensor:
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        q_curr = env.scene["robot"].data.joint_pos[:, cmd.act14_jids]
        q_ref = cmd.qpos_bank[cmd.env_frame, 7:21]
        err_sq = torch.mean((q_curr[:, LEG_INDICES] - q_ref[:, LEG_INDICES]) ** 2, dim=-1)
        peak_w = 1.0 + 1.2 * (torch.max(cmd.foot_z_bank[cmd.env_frame], dim=-1).values > 0.024).float()
        return peak_w * torch.exp(-err_sq / (std * std))

    def rew_track_head_joints_peak(env: ManagerBasedRlEnv, std: float = 0.18) -> torch.Tensor:
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        q_curr = env.scene["robot"].data.joint_pos[:, cmd.act14_jids]
        q_ref = cmd.qpos_bank[cmd.env_frame, 7:21]
        err_sq = torch.mean((q_curr[:, HEAD_SLICE] - q_ref[:, HEAD_SLICE]) ** 2, dim=-1)
        return torch.exp(-err_sq / (std * std))

    def rew_track_mouth_joint(env: ManagerBasedRlEnv, std: float = 0.08) -> torch.Tensor:
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        q_m = env.scene["robot"].data.joint_pos[:, cmd.mouth_jid]
        return torch.exp(-((q_m - cmd.current_mouth_target()) ** 2) / (std * std))

    def rew_track_projected_gravity(env: ManagerBasedRlEnv, std: float = 0.14) -> torch.Tensor:
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        return torch.exp(
            -torch.sum((env.scene["robot"].data.projected_gravity_b - cmd.grav_bank[cmd.env_frame]) ** 2, dim=-1)
            / (std * std)
        )

    def term_clip_finished(env: ManagerBasedRlEnv) -> torch.Tensor:
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        return cmd.env_frame >= cmd.env_clip_end

    def term_fallen_or_root_drift(
        env: ManagerBasedRlEnv,
        max_grav_z: float = -0.34,
        max_q_err: float = 2.2,
        max_root_drift_m: float = ROOT_DRIFT_TERMINATION_M,
    ) -> torch.Tensor:
        """Terminate on fall, severe joint divergence, OR planar root-travel lag (> 0.22 m)."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        robot = env.scene["robot"]
        gz = robot.data.projected_gravity_b[:, 2]
        q_err = torch.max(torch.abs(robot.data.joint_pos[:, cmd.act14_jids] - cmd.qpos_bank[cmd.env_frame, 7:21]), dim=-1).values
        drift = cmd.current_root_drift_m()
        drift_bad = (cmd.env_ep_ticks >= ROOT_DRIFT_WARMUP_TICKS) & (drift > max_root_drift_m)
        return (gz > max_grav_z) | (q_err > max_q_err) | drift_bad

    def obs_proprio_history_v7(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Strictly read-only idempotent accessor for noisy+delayed actor proprioception history."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        return cmd.history.flattened()

    def obs_proprio_history_v7_clean(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Strictly read-only idempotent accessor for noiseless privileged critic proprioception history."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        return cmd.clean_history.flattened()

    def obs_mocap_lookahead(env: ManagerBasedRlEnv) -> torch.Tensor:
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        return cmd.command

    def make_universal_duckmotion_v7_env_cfg(
        bank_npz_path: str | None = None,
        *,
        play: bool = False,
        max_iterations: int = 3000,
    ) -> ManagerBasedRlEnvCfg:
        npz = bank_npz_path or os.environ.get(
            "UNIVERSAL_MOCAP_BANK_V7", "/content/universal_mocap_5k/universal_mocap_5k_train_v7_filtered.npz"
        )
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

        cfg.commands = {
            "mocap": MotionBankCommandV7UniversalCfg(
                bank_npz_path=npz,
                enable_obs_noise=not play,
                max_imu_misalign_deg=0.0 if play else 5.0,
            )
        }
        # Per-channel sensor noise, IMU misalignment, and lag are injected causally ONCE at push time
        # inside MotionBankCommandV7Universal (never resampled over historical ticks or applied to last_action!).
        actor_terms = {
            "proprio_history_5": ObservationTermCfg(func=obs_proprio_history_v7),
            "mocap_lookahead": ObservationTermCfg(func=obs_mocap_lookahead),
        }
        critic_terms = {
            "proprio_history_5": ObservationTermCfg(func=obs_proprio_history_v7_clean),
            "mocap_lookahead": ObservationTermCfg(func=obs_mocap_lookahead),
            "base_lin_vel": ObservationTermCfg(func=mdp.base_lin_vel),
        }
        cfg.observations = {
            "actor": ObservationGroupCfg(terms=actor_terms, concatenate_terms=True, enable_corruption=False),
            "critic": ObservationGroupCfg(terms=critic_terms, concatenate_terms=True, enable_corruption=False),
        }

        cfg.rewards = {
            "track_root_pos_anchor": RewardTermCfg(func=rew_track_root_pos_anchor, weight=3.5),
            "track_root_vel_strict": RewardTermCfg(func=rew_track_root_vel_strict, weight=3.0),
            "track_foot_height_strict": RewardTermCfg(func=rew_track_foot_height_strict, weight=2.5),
            "track_foot_contact_phase": RewardTermCfg(func=rew_track_foot_contact_phase, weight=2.0),
            "track_leg_joints_peak": RewardTermCfg(func=rew_track_leg_joints_peak, weight=2.8),
            "track_head_joints_peak": RewardTermCfg(func=rew_track_head_joints_peak, weight=1.6),
            "track_mouth_joint": RewardTermCfg(func=rew_track_mouth_joint, weight=1.0),
            "track_joint_vel": RewardTermCfg(func=rew_track_joint_vel, weight=1.5),
            "track_projected_gravity": RewardTermCfg(func=rew_track_projected_gravity, weight=2.0),
            "stance_foot_slip": RewardTermCfg(func=rew_stance_foot_slip, weight=-1.5),
            "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.06),
            "dof_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-1.0),
            "self_collisions": RewardTermCfg(
                func=mdp.self_collision_cost, weight=-2.0, params={"sensor_name": "self_collision"}
            ),
            "body_ang_vel": RewardTermCfg(
                func=mdp.body_angular_velocity_penalty,
                weight=-0.020,
                params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",))},
            ),
        }
        cfg.terminations = {
            "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
            "clip_finished": TerminationTermCfg(func=term_clip_finished, time_out=True),
            "fallen_or_drift": TerminationTermCfg(func=term_fallen_or_root_drift, time_out=False),
            "nan_state": TerminationTermCfg(func=microduck_mdp.robot_state_is_nan, time_out=False, params={"sensor_names": ()}),
        }
        orig_enc_event = cfg.events.get("encoder_bias") if isinstance(cfg.events, dict) else None
        enc_bias_fn = getattr(microduck_mdp, "encoder_bias", None) or (orig_enc_event.func if orig_enc_event is not None else None)
        events_dict: dict[str, EventTermCfg] = {
            "expand_bam_friction_fields": EventTermCfg(func=microduck_mdp.expand_bam_friction_fields, mode="startup"),
            "reset_rsi": EventTermCfg(func=reset_to_motion_bank_rsi_v7, mode="reset"),
            "reset_action_history": EventTermCfg(func=microduck_mdp.reset_action_history, mode="reset"),
            "foot_friction": EventTermCfg(
                func=dr.geom_friction,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg("robot", geom_names=("left_foot_collision", "right_foot_collision")),
                    "operation": "abs",
                    "ranges": (0.45, 1.40),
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
        if enc_bias_fn is not None:
            events_dict["encoder_bias"] = EventTermCfg(
                func=enc_bias_fn,
                mode="startup",
                params={"bias_range": (-0.018, 0.018), "asset_cfg": SceneEntityCfg("robot")},
            )
        cfg.events = events_dict
        p1 = max(1, int(max_iterations * 0.25)) * NUM_STEPS_PER_ENV
        p2 = max(2, int(max_iterations * 0.55)) * NUM_STEPS_PER_ENV
        a1 = max(1, int(max_iterations * 0.35)) * NUM_STEPS_PER_ENV
        a2 = max(2, int(max_iterations * 0.70)) * NUM_STEPS_PER_ENV
        cfg.curriculum = {
            "push_magnitude": CurriculumTermCfg(
                func=microduck_mdp.push_curriculum,
                params={
                    "event_name": "push_robot",
                    "push_stages": [
                        {"step": 0, "velocity_range": {"x": (-0.05, 0.05), "y": (-0.05, 0.05)}},
                        {"step": p1, "velocity_range": {"x": (-0.18, 0.18), "y": (-0.18, 0.18)}},
                        {"step": p2, "velocity_range": {"x": (-0.28, 0.28), "y": (-0.28, 0.28)}},
                    ],
                },
            ),
            "action_rate_weight": CurriculumTermCfg(
                func=microduck_mdp.reward_weight,
                params={
                    "reward_name": "action_rate_l2",
                    "weight_stages": [
                        {"step": 0, "weight": -0.06},
                        {"step": a1, "weight": -0.10},
                        {"step": a2, "weight": -0.14},
                    ],
                },
            ),
        }
        cfg = make_backlash_variant(cfg, robot_cfg=MICRODUCK_WALK_BACKLASH_ROBOT_CFG)
        return cfg

    def make_universal_duckmotion_v7_rl_cfg(max_iterations: int = 3000) -> RslRlOnPolicyRunnerCfg:
        return RslRlOnPolicyRunnerCfg(
            seed=77,
            num_steps_per_env=NUM_STEPS_PER_ENV,
            max_iterations=max_iterations,
            save_interval=600,
            experiment_name="universal_duckmotion_v7_pi_fast",
            run_name="v7_root_anchor_history5",
            logger="tensorboard",
            obs_groups={"actor": ("actor",), "critic": ("critic",)},
            actor=RslRlModelCfg(
                hidden_dims=(1024, 768, 512),
                activation="elu",
                obs_normalization=True,
                distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.55},
            ),
            critic=RslRlModelCfg(hidden_dims=(1024, 768, 512), activation="elu", obs_normalization=True),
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
