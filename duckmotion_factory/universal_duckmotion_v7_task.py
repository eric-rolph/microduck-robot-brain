"""Universal DuckMotion v7 (`330-D -> 15-D`, History-Conditioned + Root-Drift Termination).

Directly fixes the failure modes exposed in our v4/v5 physics audit:
  1. Kills "running-in-place" (`15.3%` locomotion travel in v5) via:
     - World-frame cumulative planar root-anchor tracking (`rew_track_root_pos_anchor`)
     - Hard root-drift early termination (`term_fallen_or_root_drift`: ||sim_xy - ref_xy|| > 0.28 m after 50-tick warmup)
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
ROOT_DRIFT_TERMINATION_M = 0.28
ROOT_DRIFT_WARMUP_TICKS = 50
DT_CTRL = 0.02
SWING_Z_THRESH_M = 0.018
REST_SITE_Z_FLOOR_M = -0.002  # Local/Colab Microduck resting foot site sits at -1.1 mm; anchor ramp below rest for ZERO dead zone!
SWING_CLEARANCE_MARGIN_M = 0.008
SWING_TARGET_MIN_M = 0.027
CRITIC_PRIV_DIM_V7 = 12  # root_drift_xy(2) + feet_dxy(2) + ref_dxy(2) + foot_air_time(2) + feet_in_contact(2) + yaw_err_sc(2)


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
            self.stateless_ablation = bool(cfg.stateless_ablation)
            self.slope_ramp_steps = max(1, int(cfg.slope_ramp_steps))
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
            # Exact physical 15-DOF XL330 URDF/MJCF joint hard-stop limits (matches robot_allcollisions.xml)
            self.act15_lo = torch.tensor(
                [-0.436, -0.384, -1.571, -1.571, -1.571, -1.571, -1.571, -2.967, -0.436, -0.087, -0.524, -0.384, -1.571, -1.571, -1.571],
                dtype=torch.float32,
                device=self.device,
            )
            self.act15_hi = torch.tensor(
                [0.524, 0.384, 1.571, 1.571, 1.571, 1.047, 1.571, 2.967, 0.436, 0.524, 0.436, 0.384, 1.571, 1.571, 1.571],
                dtype=torch.float32,
                device=self.device,
            )
            # Output-side backlash encoder mapping (matches Pollen BacklashEncoderBamActuator & real XL330!)
            name_to_jid = {n: i for i, n in enumerate(self.robot.joint_names)}
            bl15_ids, bl15_mask = [], []
            for n in ACTUATED_JOINT_NAMES_15:
                bl = name_to_jid.get(f"passive_{n}_backlash")
                bl15_ids.append(0 if bl is None else bl)
                bl15_mask.append(0.0 if bl is None else 1.0)
            self.backlash15_jids = torch.tensor(bl15_ids, dtype=torch.long, device=self.device)
            self.backlash15_mask = torch.tensor(bl15_mask, dtype=torch.float32, device=self.device)
            self.act14_in_15 = torch.tensor(
                [0, 1, 2, 3, 4, 5, 6, 7, 8, 10, 11, 12, 13, 14],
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
                self.contact_bank = (self.foot_z_bank < SWING_Z_THRESH_M).float()
            self.rvel_bank = torch.from_numpy(raw["root_vel_local"].astype(np.float32)).to(self.device)

            head_spd = torch.linalg.vector_norm(self.qvel_bank[:, 5:9], dim=-1)
            foot_hi = torch.max(self.foot_z_bank, dim=-1).values
            self.mouth_energy_bank = torch.clamp(head_spd * 0.08 + foot_hi * 3.2, 0.0, 0.42)

            offsets = raw["clip_offsets"].astype(np.int64)
            self.clip_starts = torch.from_numpy(offsets[:-1]).to(self.device)
            self.clip_ends = torch.from_numpy(offsets[1:]).to(self.device)
            self.num_clips = int(len(self.clip_starts))

            # Locomotion + high-swing oversampling (~50-60% active stepping instead of 89% double stance!)
            if "motion_classes" in raw:
                is_loco = np.array([str(c) == "locomotion" for c in raw["motion_classes"]], dtype=np.float32)
            else:
                is_loco = np.ones(self.num_clips, dtype=np.float32)
            swing_any = (self.contact_bank[:, 0] < 0.5) | (self.contact_bank[:, 1] < 0.5)
            boost_arr = np.ones(self.num_clips, dtype=np.float32)
            # Precompute per-clip first active swing frame so random-offset locomotion starts hit stepping immediately!
            first_sw_off = np.zeros(self.num_clips, dtype=np.int64)
            for ci in range(self.num_clips):
                s_i, e_i = int(offsets[ci]), int(offsets[ci + 1])
                clen = max(1, e_i - s_i)
                sw_slice = swing_any[s_i:e_i]
                sw_frac = float(sw_slice.float().mean().item()) if clen > 0 else 0.0
                net_d = float(torch.linalg.vector_norm(self.qpos_bank[max(s_i, e_i - 1), :2] - self.qpos_bank[s_i, :2]).item())
                if is_loco[ci] > 0.5:
                    if sw_frac >= 0.18 and net_d >= 0.18:
                        boost_arr[ci] = 8.0
                    elif sw_frac >= 0.08:
                        boost_arr[ci] = 4.5
                    else:
                        boost_arr[ci] = 2.0
                nz = torch.nonzero(sw_slice, as_tuple=False)
                if len(nz) > 0:
                    first_sw_off[ci] = max(0, int(nz[0].item()) - 8)
            self.clip_loco_boost = torch.from_numpy(boost_arr).to(self.device)
            self.clip_is_loco = torch.from_numpy(is_loco > 0.5).to(self.device)
            self.clip_first_sw_off = torch.from_numpy(first_sw_off).to(self.device)

            # Per-episode running-average telemetry accumulators (eliminates reset-tick fall-spike artifact!)
            self._ep_sw_z_sum = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
            self._ep_sw_hit_sum = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
            self._ep_sw_break_sum = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
            self._ep_sw_cnt = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
            self._ep_vel_rat_sum = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
            self._ep_vel_cnt = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
            self._ep_head_err_sum = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

            self.env_clip = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self.env_frame = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self.env_start_frame = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self.env_clip_end = torch.ones(self.num_envs, dtype=torch.long, device=self.device)
            self.env_mouth_gain = torch.ones(self.num_envs, dtype=torch.float32, device=self.device)
            self.env_mouth_bias = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
            self.env_err_acc = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
            self.env_steps = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)

            self.env_sim_origin_xy = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)
            self.env_feet_origin_xy = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)
            self.env_ref_origin_xy = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)
            self.env_sim_origin_yaw = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
            self.env_ref_origin_yaw = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
            self.env_slope_force_xy = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)
            self.env_ep_ticks = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self._just_reset = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            # 5-tick ring buffer of feet-midpoint XY + per-foot air-time tracker (Pollen cyclic gait kickstart!)
            self.feet_mid_ring = torch.zeros((self.num_envs, 5, 2), dtype=torch.float32, device=self.device)
            self.foot_air_time = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)
            self.last_touchdown_air_time = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)
            local_trunk = (
                self.robot.body_names.index("trunk_base")
                if "trunk_base" in self.robot.body_names
                else 0
            )
            if hasattr(self.robot, "indexing") and hasattr(self.robot.indexing, "body_ids"):
                self._trunk_bid = int(self.robot.indexing.body_ids[local_trunk].item())
            else:
                self._trunk_bid = local_trunk + 1  # MuJoCo body 0 is worldbody; robot root starts at >= 1
            print(f"[v7 DR] slope xfrc target global body_id={self._trunk_bid} (local={local_trunk})", flush=True)
            # Exact Pollen Microduck CAD total mass (~0.80 kg) for calibrated tangential slope force
            self._total_robot_mass_kg = 0.80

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
            self._cmd_buf_clean = torch.zeros((self.num_envs, CMD_DIM_V7), dtype=torch.float32, device=self.device)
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

        def _encoder_qpos_15(self, env_ids: torch.Tensor | None = None, *, biased: bool = False) -> torch.Tensor:
            """Output-side encoder joint position: q_servo + q_backlash (matching real XL330 & MicroduckPlant)."""
            robot = self.robot
            jpos_src = (
                getattr(robot.data, "joint_pos_biased", robot.data.joint_pos)
                if biased
                else robot.data.joint_pos
            )
            raw_jpos = robot.data.joint_pos
            if env_ids is None:
                return jpos_src[:, self.act15_jids] + raw_jpos[:, self.backlash15_jids] * self.backlash15_mask
            return (
                jpos_src[env_ids][:, self.act15_jids]
                + raw_jpos[env_ids][:, self.backlash15_jids] * self.backlash15_mask
            )

        def _encoder_qvel_15(self, env_ids: torch.Tensor | None = None) -> torch.Tensor:
            """Output-side encoder joint velocity: qvel_servo + qvel_backlash."""
            raw_jvel = self.robot.data.joint_vel
            if env_ids is None:
                return raw_jvel[:, self.act15_jids] + raw_jvel[:, self.backlash15_jids] * self.backlash15_mask
            return (
                raw_jvel[env_ids][:, self.act15_jids]
                + raw_jvel[env_ids][:, self.backlash15_jids] * self.backlash15_mask
            )

        def current_proprio_51(
            self,
            env_ids: torch.Tensor | None = None,
            *,
            noisy: bool = False,
            update_delay_ring: bool = False,
        ) -> torch.Tensor:
            robot = self.robot
            use_bias = bool(noisy and self.enable_obs_noise)
            if env_ids is None:
                gyro_clean = robot.data.root_link_ang_vel_b
                grav_clean = robot.data.projected_gravity_b
                q_rel = self._encoder_qpos_15(biased=use_bias) - robot.data.default_joint_pos[:, self.act15_jids]
                qd_clean = self._encoder_qvel_15()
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
                q_rel = self._encoder_qpos_15(env_ids, biased=use_bias) - robot.data.default_joint_pos[env_ids][:, self.act15_jids]
                qd_clean = self._encoder_qvel_15(env_ids)
                last_act = torch.zeros((len(env_ids), 15), dtype=torch.float32, device=self.device)
                if update_delay_ring:
                    cur_pack = torch.cat([gyro_clean, grav_clean, qd_clean], dim=-1)
                    self._raw_imu_qvel_ring[env_ids] = cur_pack.unsqueeze(1).expand(-1, 3, -1).clone()
                if noisy and self.enable_obs_noise:
                    r_sub = self.imu_rot_dr[env_ids]
                    gyro = torch.bmm(r_sub, gyro_clean.unsqueeze(-1)).squeeze(-1)
                    grav = torch.bmm(r_sub, grav_clean.unsqueeze(-1)).squeeze(-1)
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

        @staticmethod
        def _quat_yaw(quat_wxyz: torch.Tensor) -> torch.Tensor:
            w, qx, qy, qz = quat_wxyz.unbind(-1)
            return torch.atan2(2.0 * (w * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))

        def current_yaw_error_rad(self) -> torch.Tensor:
            sim_yaw = self._quat_yaw(self.robot.data.root_link_quat_w) - self.env_sim_origin_yaw
            ref_yaw = self._quat_yaw(self.qpos_bank[self.env_frame, 3:7]) - self.env_ref_origin_yaw
            err = sim_yaw - ref_yaw
            return torch.atan2(torch.sin(err), torch.cos(err))

        def current_root_drift_xy(self) -> torch.Tensor:
            sim_dxy = self.robot.data.root_link_pos_w[:, :2] - self.env_sim_origin_xy
            ref_dxy = self.qpos_bank[self.env_frame, :2] - self.env_ref_origin_xy
            return sim_dxy - ref_dxy

        def current_root_drift_m(self) -> torch.Tensor:
            return torch.linalg.vector_norm(self.current_root_drift_xy(), dim=-1)

        def critic_privileged_state(self) -> torch.Tensor:
            """12-D privileged state making all history/drift/air-time rewards & terminations 100% Markov for the critic."""
            drift_xy = torch.clamp(self.current_root_drift_xy(), -1.0, 1.0)
            feet_dxy = torch.clamp(self.current_feet_dxy(), -3.0, 3.0)
            ref_dxy = torch.clamp(self.current_ref_dxy(), -3.0, 3.0)
            air_t = torch.clamp(self.foot_air_time, 0.0, 1.0)
            in_c = self._feet_in_contact_2().float()
            y_err = self.current_yaw_error_rad()
            y_sc = torch.stack([torch.sin(y_err), torch.cos(y_err)], dim=-1)
            return torch.cat([drift_xy, feet_dxy, ref_dxy, air_t, in_c, y_sc], dim=-1)

        def current_feet_mid_xy(self) -> torch.Tensor:
            """World XY midpoint of left & right feet (100% immune to in-place trunk-rocking!)."""
            return 0.5 * (
                self.robot.data.site_pos_w[:, self.lf_sid, :2]
                + self.robot.data.site_pos_w[:, self.rf_sid, :2]
            )

        def current_feet_dxy(self) -> torch.Tensor:
            return self.current_feet_mid_xy() - self.env_feet_origin_xy

        def current_ref_dxy(self) -> torch.Tensor:
            return self.qpos_bank[self.env_frame, :2] - self.env_ref_origin_xy

        def current_feet_vel_5tick(self) -> torch.Tensor:
            """5-tick smoothed world XY velocity of feet midpoint (0.0 under trunk rocking!)."""
            return (self.current_feet_mid_xy() - self.feet_mid_ring[:, 0, :]) / (4.0 * DT_CTRL)

        def current_ref_vel_window_w(self, horizon: int = 12) -> torch.Tensor:
            """Smooth 0.24s window-averaged world XY reference stride velocity (eliminates mocap spike noise!)."""
            f_now = self.env_frame
            f_fut = torch.minimum(f_now + horizon, self.env_clip_end)
            dt_w = torch.clamp((f_fut - f_now).float() * DT_CTRL, min=DT_CTRL)
            return (self.qpos_bank[f_fut, :2] - self.qpos_bank[f_now, :2]) / dt_w.unsqueeze(-1)

        def _feet_in_contact_2(self) -> torch.Tensor:
            """Exact MuJoCo foot-ground contact sensor boolean `(N, 2)` [left, right] (ZERO floor dead-zone!)."""
            if "feet_ground_contact" in self._env.scene.sensors:
                found = self._env.scene.sensors["feet_ground_contact"].data.found
                return found.reshape(self.num_envs, -1)[:, :2] > 0
            site_z = self.robot.data.site_pos_w[:, [self.lf_sid, self.rf_sid], 2]
            return site_z < 0.004

        def _update_metrics(self) -> None:
            q_enc15 = self._encoder_qpos_15(biased=False)
            q_curr = q_enc15[:, self.act14_in_15]
            q_ref = self.qpos_bank[self.env_frame, 7:21]
            err = torch.linalg.vector_norm(q_curr - q_ref, dim=-1) / math.sqrt(14.0)
            head_err = torch.linalg.vector_norm(q_curr[:, HEAD_SLICE] - q_ref[:, HEAD_SLICE], dim=-1) / 2.0
            drift = self.current_root_drift_m()
            self.env_err_acc += err + 0.8 * drift
            self.env_steps += 1.0
            self._ep_head_err_sum += head_err

            # True episode-averaged swing clearance, contact-break, and UNHACKABLE feet net-displacement ratio!
            upright = self.robot.data.projected_gravity_b[:, 2] < -0.75
            site_z = self.robot.data.site_pos_w[:, [self.lf_sid, self.rf_sid], 2]
            in_contact = self._feet_in_contact_2()
            is_sw = self.contact_bank[self.env_frame] < 0.5
            sw_cnt_step = (is_sw & upright.unsqueeze(-1)).float().sum(dim=-1)
            self._ep_sw_z_sum += ((site_z * 1000.0) * (is_sw & upright.unsqueeze(-1)).float()).sum(dim=-1)
            self._ep_sw_hit_sum += (((site_z >= SWING_Z_THRESH_M) & is_sw & upright.unsqueeze(-1)).float()).sum(dim=-1)
            self._ep_sw_break_sum += (((~in_contact) & is_sw & upright.unsqueeze(-1)).float()).sum(dim=-1)
            self._ep_sw_cnt += sw_cnt_step

            ref_dxy = self.current_ref_dxy()
            ref_dist = torch.linalg.vector_norm(ref_dxy, dim=-1)
            feet_dxy = self.current_feet_dxy()
            feet_along = torch.sum(feet_dxy * ref_dxy, dim=-1) / torch.clamp(ref_dist, min=1e-4)
            moved_ref = (ref_dist > 0.03) & upright
            net_disp_rat = torch.where(
                moved_ref,
                torch.clamp(feet_along / torch.clamp(ref_dist, min=1e-4), -0.5, 1.5),
                torch.zeros_like(ref_dist),
            )
            self._ep_vel_rat_sum += net_disp_rat
            self._ep_vel_cnt += moved_ref.float()

            self.metrics["joint_err_rad"] = err
            self.metrics["ep_head_err_rad"] = self._ep_head_err_sum / torch.clamp(self.env_steps, min=1.0)
            self.metrics["root_drift_m"] = drift
            self.metrics["ep_swing_z_mm"] = torch.where(
                self._ep_sw_cnt > 0.5,
                self._ep_sw_z_sum / torch.clamp(self._ep_sw_cnt, min=1.0),
                torch.zeros_like(self._ep_sw_cnt),
            )
            self.metrics["ep_swing_hit_rate"] = torch.where(
                self._ep_sw_cnt > 0.5,
                self._ep_sw_hit_sum / torch.clamp(self._ep_sw_cnt, min=1.0),
                torch.zeros_like(self._ep_sw_cnt),
            )
            self.metrics["ep_contact_break_rate"] = torch.where(
                self._ep_sw_cnt > 0.5,
                self._ep_sw_break_sum / torch.clamp(self._ep_sw_cnt, min=1.0),
                torch.zeros_like(self._ep_sw_cnt),
            )
            self.metrics["ep_feet_net_disp_ratio"] = torch.where(
                self._ep_vel_cnt > 0.5,
                self._ep_vel_rat_sum / torch.clamp(self._ep_vel_cnt, min=1.0),
                torch.zeros_like(self._ep_vel_cnt),
            )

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
            # 30% start from frame 0 (matching hardware/audit); 35% of locomotion starts jump right into active stepping!
            u_mode = torch.rand(len(env_ids), device=self.device)
            zero_mask = u_mode < 0.30
            sw_jump_mask = (~zero_mask) & (u_mode < 0.65) & self.clip_is_loco[chosen]
            sw_off = torch.minimum(self.clip_first_sw_off[chosen], lens - 1)
            rand_off = torch.where(zero_mask, torch.zeros_like(rand_off), rand_off)
            rand_off = torch.where(sw_jump_mask, sw_off, rand_off)

            self.env_clip[env_ids] = chosen
            self.env_start_frame[env_ids] = starts + rand_off
            self.env_frame[env_ids] = starts + rand_off
            self.env_clip_end[env_ids] = ends - 1
            self.env_mouth_gain[env_ids] = 0.75 + 0.55 * torch.rand(len(env_ids), device=self.device)
            self.env_mouth_bias[env_ids] = 0.04 * torch.rand(len(env_ids), device=self.device)
            self.env_err_acc[env_ids] = 0.0
            self.env_steps[env_ids] = 0.0
            self.env_ep_ticks[env_ids] = 0
            self._ep_sw_z_sum[env_ids] = 0.0
            self._ep_sw_hit_sum[env_ids] = 0.0
            self._ep_sw_break_sum[env_ids] = 0.0
            self._ep_sw_cnt[env_ids] = 0.0
            self._ep_vel_rat_sum[env_ids] = 0.0
            self._ep_vel_cnt[env_ids] = 0.0
            self._ep_head_err_sum[env_ids] = 0.0
            self.env_sim_origin_xy[env_ids] = self._env.scene.env_origins[env_ids, :2]
            self.env_feet_origin_xy[env_ids] = self._env.scene.env_origins[env_ids, :2]
            self.feet_mid_ring[env_ids] = self._env.scene.env_origins[env_ids, :2].unsqueeze(1).expand(-1, 5, -1).clone()
            self.foot_air_time[env_ids] = 0.0
            self.last_touchdown_air_time[env_ids] = 0.0
            self.env_ref_origin_xy[env_ids] = self.qpos_bank[self.env_frame[env_ids], :2]
            self._refresh_cmd_buf()

        def _update_command(self) -> None:
            # Advance ONLY non-just-reset envs (prevents double-push and frame-0 skip on reset!)
            curr_xy = self.robot.data.site_pos_w[:, [self.lf_sid, self.rf_sid], :2]
            feet_mid = 0.5 * (curr_xy[:, 0, :] + curr_xy[:, 1, :])
            self.curr_foot_slip_spd = self.compute_current_foot_slip()
            self.prev_foot_xy = curr_xy.clone()

            # Update per-foot air-time & first-contact touchdown duration (Pollen cyclic stepping signal!)
            in_contact = self._feet_in_contact_2()
            first_contact = in_contact & (self.foot_air_time > 0.0)
            self.last_touchdown_air_time = torch.where(first_contact, self.foot_air_time, torch.zeros_like(self.foot_air_time))
            self.foot_air_time = torch.where(in_contact, torch.zeros_like(self.foot_air_time), self.foot_air_time + DT_CTRL)

            # Pin exact post-forward feet-midpoint origin on reset tick (0.000 mm offset!)
            if torch.any(self._just_reset):
                r_ids = torch.nonzero(self._just_reset, as_tuple=False).squeeze(-1)
                self.env_feet_origin_xy[r_ids] = feet_mid[r_ids]
                self.feet_mid_ring[r_ids] = feet_mid[r_ids].unsqueeze(1).expand(-1, 5, -1).clone()
                self.foot_air_time[r_ids] = 0.0
                self.last_touchdown_air_time[r_ids] = 0.0

            active_mask = ~self._just_reset
            if torch.any(active_mask):
                p_clean = self.current_proprio_51(noisy=False, update_delay_ring=True)
                p_noisy = self.current_proprio_51(noisy=True, update_delay_ring=False)
                # Push only active envs (leave just-reset envs at their freshly initialized history!)
                if torch.all(active_mask):
                    self.clean_history.push_tick(p_clean)
                    self.history.push_tick(p_noisy)
                    self.feet_mid_ring = torch.roll(self.feet_mid_ring, shifts=-1, dims=1)
                    self.feet_mid_ring[:, -1, :] = feet_mid
                else:
                    a_ids = torch.nonzero(active_mask, as_tuple=False).squeeze(-1)
                    self.clean_history.buf[a_ids] = torch.roll(self.clean_history.buf[a_ids], shifts=-1, dims=1)
                    self.clean_history.buf[a_ids, -1, :] = p_clean[a_ids]
                    self.history.buf[a_ids] = torch.roll(self.history.buf[a_ids], shifts=-1, dims=1)
                    self.history.buf[a_ids, -1, :] = p_noisy[a_ids]
                    self.feet_mid_ring[a_ids] = torch.roll(self.feet_mid_ring[a_ids], shifts=-1, dims=1)
                    self.feet_mid_ring[a_ids, -1, :] = feet_mid[a_ids]
                self.env_frame = torch.where(active_mask, torch.minimum(self.env_frame + 1, self.env_clip_end), self.env_frame)
                self.env_ep_ticks = torch.where(active_mask, self.env_ep_ticks + 1, self.env_ep_ticks)

            self._just_reset[:] = False
            self._refresh_cmd_buf()
            self.apply_slope_gravity_wrench()

        def _build_cmd_tensor(self, *, biased: bool) -> torch.Tensor:
            q_enc15 = self._encoder_qpos_15(biased=biased)
            q_curr = q_enc15[:, self.act14_in_15]
            q_mouth = q_enc15[:, 9:10]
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
            return torch.cat(parts, dim=-1)

        def _refresh_cmd_buf(self) -> None:
            self._cmd_buf = self._build_cmd_tensor(biased=self.enable_obs_noise)
            self._cmd_buf_clean = self._build_cmd_tensor(biased=False)

        def apply_slope_gravity_wrench(self) -> None:
            """Apply per-env world-frame persistent tangential slope gravity force onto trunk_base (matches +/-4 deg pitch, +/-3 deg roll)."""
            if not self.enable_obs_noise:
                return
            try:
                xfrc = getattr(self._env.sim.data, "xfrc_applied", None)
                if xfrc is not None and xfrc.ndim == 3 and 0 < self._trunk_bid < xfrc.shape[1]:
                    xfrc[:, self._trunk_bid, 0] = self.env_slope_force_xy[:, 0]
                    xfrc[:, self._trunk_bid, 1] = self.env_slope_force_xy[:, 1]
                    xfrc[:, self._trunk_bid, 2] = 0.0
                    xfrc[:, self._trunk_bid, 3:6] = 0.0
            except Exception:
                pass

    @dataclass(kw_only=True)
    class MotionBankCommandV7UniversalCfg(CommandTermCfg):
        class_type: type[CommandTerm] = MotionBankCommandV7Universal
        bank_npz_path: str = "/content/universal_mocap_5k/universal_mocap_5k_train_v7_filtered.npz"
        resampling_time_range: tuple[float, float] = (1e6, 1e6)
        enable_obs_noise: bool = True
        max_imu_misalign_deg: float = 5.0
        stateless_ablation: bool = False
        slope_ramp_steps: int = 240 * NUM_STEPS_PER_ENV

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

        # 75% of frame-0 resets (22.5% of all episodes) start from neutral standing pose (matching motion_audit & real hardware!)
        at_start = frames == cmd.clip_starts[cmd.env_clip[env_ids]]
        neutral_mask = at_start & (torch.rand(len(env_ids), device=env.device) < 0.75)

        root_pos = env.scene.env_origins[env_ids].clone()
        rsi_z = torch.clamp(ref_qpos[:, 2], min=0.108, max=0.22)
        root_pos[:, 2] = torch.where(neutral_mask, torch.full_like(rsi_z, 0.119), rsi_z)

        ref_quat = ref_qpos[:, 3:7].clone()
        w, qx, qy, qz = ref_quat.unbind(-1)
        yaw = torch.atan2(2.0 * (w * qz + qx * qy), 1.0 - 2.0 * (qy * qy + qz * qz))
        # Upright yaw-only quaternion for neutral standing start (zero tilt, aligned heading!)
        upright_quat = torch.stack(
            [torch.cos(0.5 * yaw), torch.zeros_like(yaw), torch.zeros_like(yaw), torch.sin(0.5 * yaw)],
            dim=-1,
        )
        root_quat = torch.where(neutral_mask.unsqueeze(-1), upright_quat, ref_quat)

        root_vel = torch.zeros((len(env_ids), 6), dtype=torch.float32, device=env.device)
        rvel_l = cmd.rvel_bank[frames]
        c, s = torch.cos(yaw), torch.sin(yaw)
        rsi_vx = c * rvel_l[:, 0] - s * rvel_l[:, 1]
        rsi_vy = s * rvel_l[:, 0] + c * rvel_l[:, 1]
        root_vel[:, 0] = torch.where(neutral_mask, torch.zeros_like(rsi_vx), rsi_vx)
        root_vel[:, 1] = torch.where(neutral_mask, torch.zeros_like(rsi_vy), rsi_vy)
        root_vel[:, 5] = torch.where(neutral_mask, torch.zeros_like(rvel_l[:, 2]), rvel_l[:, 2])
        robot.write_root_state_to_sim(torch.cat([root_pos, root_quat, root_vel], dim=-1), env_ids=env_ids)

        jpos = robot.data.default_joint_pos[env_ids].clone()
        jvel = torch.zeros_like(jpos)
        jitter = (torch.rand((len(env_ids), 14), device=env.device) - 0.5) * 0.03
        rsi_jpos = ref_qpos[:, 7:21] + jitter
        def_jpos14 = jpos[:, cmd.act14_jids]
        jpos[:, cmd.act14_jids] = torch.where(neutral_mask.unsqueeze(-1), def_jpos14, rsi_jpos)
        jpos[:, cmd.mouth_jid] = torch.where(
            neutral_mask,
            torch.zeros_like(cmd.current_mouth_target()[env_ids]),
            cmd.current_mouth_target()[env_ids],
        )
        jvel[:, cmd.act14_jids] = torch.where(
            neutral_mask.unsqueeze(-1),
            torch.zeros_like(ref_qvel_j),
            ref_qvel_j * 0.65,
        )
        robot.write_joint_state_to_sim(jpos, jvel, env_ids=env_ids)
        # Forward kinematics/dynamics BEFORE reading foot sites, gravity, or initializing history!
        env.sim.forward()

        cmd.env_sim_origin_xy[env_ids] = root_pos[:, :2]
        cmd.env_ref_origin_xy[env_ids] = ref_qpos[:, :2]
        cmd.env_sim_origin_yaw[env_ids] = cmd._quat_yaw(robot.data.root_link_quat_w[env_ids])
        cmd.env_ref_origin_yaw[env_ids] = cmd._quat_yaw(ref_quat)
        cmd.env_ep_ticks[env_ids] = 0
        cmd._just_reset[env_ids] = True
        cmd._sample_imu_dr(env_ids)

        # Smooth sloped-floor tangential gravity DR curriculum (starts at 0.60 from v7_r9_full_dr -> 1.00 over first 20% of iters!)
        if cmd.enable_obs_noise:
            n_r = len(env_ids)
            step_now = float(getattr(env, "common_step_counter", 0))
            ramp = min(1.0, max(0.60, 0.60 + 0.40 * (step_now / float(cmd.slope_ramp_steps))))
            sloped = torch.rand(n_r, device=env.device) < (0.35 * ramp)
            sp = (torch.rand(n_r, device=env.device) * 2.0 - 1.0) * math.radians(4.0 * ramp)
            sr = (torch.rand(n_r, device=env.device) * 2.0 - 1.0) * math.radians(3.0 * ramp)
            mg = float(cmd._total_robot_mass_kg) * 9.81
            fx = torch.where(sloped, mg * torch.sin(sp), torch.zeros_like(sp))
            fy = torch.where(sloped, -mg * torch.sin(sr), torch.zeros_like(sr))
            cmd.env_slope_force_xy[env_ids, 0] = fx
            cmd.env_slope_force_xy[env_ids, 1] = fy
        else:
            cmd.env_slope_force_xy[env_ids] = 0.0
        cmd.apply_slope_gravity_wrench()

        foot_xy_post = robot.data.site_pos_w[env_ids][:, [cmd.lf_sid, cmd.rf_sid], :2].clone()
        cmd.prev_foot_xy[env_ids] = foot_xy_post
        cmd.env_feet_origin_xy[env_ids] = 0.5 * (foot_xy_post[:, 0, :] + foot_xy_post[:, 1, :])
        cmd.curr_foot_slip_spd[env_ids] = 0.0
        p0_clean = cmd.current_proprio_51(env_ids, noisy=False, update_delay_ring=True)
        p0_noisy = cmd.current_proprio_51(env_ids, noisy=True, update_delay_ring=False)
        cmd.clean_history.reset_envs(env_ids, p0_clean)
        cmd.history.reset_envs(env_ids, p0_noisy)
        cmd._refresh_cmd_buf()

    def rew_track_root_lin_vel(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Zero-floor-subtracted Markov velocity tracking on smooth, teleport-free rvel_bank (v=0 pays EXACTLY 0.0!)."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        v_curr = env.scene["robot"].data.root_link_lin_vel_b[:, :2]
        v_ref = cmd.rvel_bank[cmd.env_frame, :2]
        v_ref_mag = torch.linalg.vector_norm(v_ref, dim=-1)
        sigma = torch.clamp(0.65 * v_ref_mag, min=0.07, max=0.22)
        err_sq = torch.sum((v_curr - v_ref) ** 2, dim=-1)
        raw = torch.exp(-err_sq / (sigma * sigma))
        zero_floor = torch.exp(-(v_ref_mag * v_ref_mag) / (sigma * sigma))
        moving = v_ref_mag > 0.035
        normed = torch.clamp((raw - zero_floor) / torch.clamp(1.0 - zero_floor, min=0.15), 0.0, 1.0)
        return torch.where(moving, normed, 0.15 * raw)

    def rew_root_travel_progress(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Linear Markov directional progress on smooth, teleport-free rvel_bank (0.0 for standing still!)."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        v_curr = env.scene["robot"].data.root_link_lin_vel_b[:, :2]
        v_ref = cmd.rvel_bank[cmd.env_frame, :2]
        v_mag = torch.linalg.vector_norm(v_ref, dim=-1)
        moving = v_mag > 0.035
        safe_mag = torch.clamp(v_mag, min=1e-4)
        u_ref = v_ref / safe_mag.unsqueeze(-1)
        v_along = torch.sum(v_curr * u_ref, dim=-1)
        v_perp = torch.linalg.vector_norm(v_curr - v_along.unsqueeze(-1) * u_ref, dim=-1)
        prog = torch.clamp(v_along / safe_mag, -0.40, 1.20) - 0.35 * torch.clamp(v_perp / safe_mag, 0.0, 1.5)
        return torch.where(moving, prog, torch.zeros_like(prog))

    def rew_feet_net_progress(env: ManagerBasedRlEnv) -> torch.Tensor:
        """UNHACKABLE cumulative feet-midpoint net displacement ratio along commanded travel (0.0 for standing still!)."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        feet_dxy = cmd.current_feet_dxy()
        ref_dxy = cmd.current_ref_dxy()
        ref_dist = torch.linalg.vector_norm(ref_dxy, dim=-1)
        moving = ref_dist > 0.025
        safe_d = torch.clamp(ref_dist, min=1e-4)
        u_dir = ref_dxy / safe_d.unsqueeze(-1)
        feet_along = torch.sum(feet_dxy * u_dir, dim=-1)
        feet_perp = torch.linalg.vector_norm(feet_dxy - feet_along.unsqueeze(-1) * u_dir, dim=-1)
        prog = torch.clamp(feet_along / safe_d, -0.30, 1.15) - 0.35 * torch.clamp(feet_perp / safe_d, 0.0, 1.5)
        return torch.where(moving, prog, torch.zeros_like(prog))

    def rew_feet_air_time_loco(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Pollen-proven cyclic bipedal air-time reward ([0.10, 0.30] s) active during moving/swing locomotion!"""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        upright = (env.scene["robot"].data.projected_gravity_b[:, 2] < -0.75).float()
        v_mag = torch.linalg.vector_norm(cmd.rvel_bank[cmd.env_frame, :2], dim=-1)
        any_sw = (cmd.contact_bank[cmd.env_frame, 0] < 0.5) | (cmd.contact_bank[cmd.env_frame, 1] < 0.5)
        active = ((v_mag > 0.035) | any_sw).float()
        # Dense in-air progress up to 0.25s + crisp touchdown bonus in [0.10, 0.30]s window
        td = cmd.last_touchdown_air_time
        td_bonus = torch.sum(torch.clamp(td - 0.08, 0.0, 0.24) / 0.24, dim=-1) * 4.0
        # Reward single-support air time (strictly 1 foot airborne, NOT dual-foot jumping!)
        in_air = (~cmd._feet_in_contact_2()).float()
        single_support = (in_air.sum(dim=-1) == 1.0).float()
        air_dense = single_support * torch.sum(torch.clamp(cmd.foot_air_time, 0.0, 0.24) / 0.24, dim=-1) * 0.35
        return upright * active * (td_bonus + air_dense)

    def rew_track_root_pos_anchor(env: ManagerBasedRlEnv, std: float = 0.08) -> torch.Tensor:
        """Expressive-only root anchor (ZERO free standing points on moving clips!)."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        drift = cmd.current_root_drift_m()
        ref_dist = torch.linalg.vector_norm(cmd.current_ref_dxy(), dim=-1)
        stationary = ref_dist <= 0.025
        return torch.where(stationary, torch.exp(-(drift * drift) / (std * std)), torch.zeros_like(drift))

    def rew_track_root_ang_vel(env: ManagerBasedRlEnv, std: float = 0.28) -> torch.Tensor:
        """Yaw angular-velocity tracking active BOTH on turns (zero-floor-subtracted) AND straight walks (0.80 weight prevents veering!)."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        wz_curr = env.scene["robot"].data.root_link_ang_vel_b[:, 2]
        wz_ref = cmd.rvel_bank[cmd.env_frame, 2]
        wz_mag = torch.abs(wz_ref)
        raw = torch.exp(-((wz_curr - wz_ref) ** 2) / (std * std))
        zero_floor = torch.exp(-(wz_mag * wz_mag) / (std * std))
        turning = wz_mag > 0.08
        normed = torch.clamp((raw - zero_floor) / torch.clamp(1.0 - zero_floor, min=0.15), 0.0, 1.0)
        return torch.where(turning, normed, 0.80 * raw)

    def rew_track_root_yaw_align(env: ManagerBasedRlEnv, std: float = 0.28) -> torch.Tensor:
        """Bounded positive heading-yaw alignment active BOTH on turns AND straight walks (eliminates veering and turn lag!)."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        yaw_err = cmd.current_yaw_error_rad()
        ref_dyaw = cmd._quat_yaw(cmd.qpos_bank[cmd.env_frame, 3:7]) - cmd.env_ref_origin_yaw
        ref_dyaw = torch.atan2(torch.sin(ref_dyaw), torch.cos(ref_dyaw))
        raw = torch.exp(-(yaw_err * yaw_err) / (std * std))
        zero_floor = torch.exp(-(ref_dyaw * ref_dyaw) / (std * std))
        turned = torch.abs(ref_dyaw) > 0.14
        normed = torch.clamp((raw - zero_floor) / torch.clamp(1.0 - zero_floor, min=0.15), 0.0, 1.0)
        return torch.where(turned, normed, 0.85 * raw)

    def rew_root_yaw_drift_penalty(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Bounded squared heading-yaw drift cost (0.0 at 0 deg)."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        yaw_err = cmd.current_yaw_error_rad()
        return torch.clamp(yaw_err * yaw_err, 0.0, 2.0)

    def rew_joint_torque_limit_margin(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Eliminate URDF hard-stop stalling (e.g. beak servo) AND extreme (>92%) XL330 dynamic back-EMF saturation without choking leg swing lifts."""
        robot = env.scene["robot"]
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        tgt_q = robot.data.default_joint_pos[:, cmd.act15_jids] + env.action_manager.action[:, :15]
        over_lim = torch.clamp(tgt_q - cmd.act15_hi, min=0.0) + torch.clamp(cmd.act15_lo - tgt_q, min=0.0)
        lim_pen = torch.sum(over_lim * over_lim, dim=-1) * 3.0 + torch.sum(over_lim, dim=-1) * 0.45
        tau = getattr(robot.data, "applied_torque", None)
        if tau is None:
            tau = getattr(robot.data, "computed_torque", None)
        if tau is None:
            tau = getattr(robot.data, "actuator_force", None)
        if tau is not None and tau.shape[-1] >= int(cmd.act15_jids.max().item()) + 1:
            t15 = tau[:, cmd.act15_jids]
            qd15 = cmd._encoder_qvel_15()
            kt, r_ohm = 0.3660135, 2.8113924
            # Dynamic 7.0 V back-EMF motoring ceiling * 0.92 margin (stops envelope violations without choking brisk 23mm swing lifts!)
            is_braking = (t15 * qd15) < 0.0
            v_eff = torch.where(is_braking, 7.0 + kt * torch.abs(qd15), torch.clamp(7.0 - kt * torch.abs(qd15), min=0.5))
            dyn_lim = (kt / r_ohm) * v_eff * 0.92
            over_env = torch.clamp(torch.abs(t15) - dyn_lim, min=0.0)
            return lim_pen + torch.sum(over_env * over_env, dim=-1) * 4.5
        return lim_pen

    def rew_swing_foot_clearance(env: ManagerBasedRlEnv) -> torch.Tensor:
        """2-tick anticipatory swing clearance compensating 40ms latency+XL330 rise lag so achieved swing z matches 22.9mm reference on-phase."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        upright = (env.scene["robot"].data.projected_gravity_b[:, 2] < -0.75).float()
        site_z = env.scene["robot"].data.site_pos_w[:, [cmd.lf_sid, cmd.rf_sid], 2]
        not_in_contact = (~cmd._feet_in_contact_2()).float()
        idx1 = torch.minimum(cmd.env_frame + 1, cmd.env_clip_end)
        idx2 = torch.minimum(cmd.env_frame + 2, cmd.env_clip_end)
        ref_z = torch.maximum(
            torch.maximum(cmd.foot_z_bank[cmd.env_frame], cmd.foot_z_bank[idx1]),
            cmd.foot_z_bank[idx2],
        )
        is_sw = (
            (cmd.contact_bank[cmd.env_frame] < 0.5)
            | (cmd.contact_bank[idx1] < 0.5)
            | (cmd.contact_bank[idx2] < 0.5)
        ).float()
        tgt_z = torch.clamp(ref_z + 0.006, min=SWING_TARGET_MIN_M, max=0.042)
        r_lin = torch.clamp((site_z - REST_SITE_Z_FLOOR_M) / (tgt_z - REST_SITE_Z_FLOOR_M), 0.0, 1.03)
        r_clear = torch.sigmoid((site_z - (SWING_Z_THRESH_M + 0.002)) / 0.0025)
        over_z = torch.clamp(site_z - (tgt_z + SWING_CLEARANCE_MARGIN_M), min=0.0)
        cap_decay = torch.exp(-((over_z / 0.012) ** 2))
        return upright * torch.sum(is_sw * cap_decay * (0.16 * not_in_contact + 0.39 * r_lin + 0.45 * r_clear), dim=-1)

    def rew_swing_phase_f1_shaping(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Zero-conflict swing F1 shaping: enforces >=24mm swing clearance and clean interior stance (2-tick liftoff + 1-tick landing grace!)."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        site_z = env.scene["robot"].data.site_pos_w[:, [cmd.lf_sid, cmd.rf_sid], 2]
        in_contact = cmd._feet_in_contact_2().float()
        idx1 = torch.minimum(cmd.env_frame + 1, cmd.env_clip_end)
        idx2 = torch.minimum(cmd.env_frame + 2, cmd.env_clip_end)
        idx_prev = torch.maximum(cmd.env_frame - 1, cmd.clip_starts[cmd.env_clip])
        ref_z = cmd.foot_z_bank[cmd.env_frame]
        tgt_z = torch.clamp(ref_z + 0.006, min=SWING_TARGET_MIN_M, max=0.042)
        is_sw = (cmd.contact_bank[cmd.env_frame] < 0.5).float()
        # Strict interior stance: 2-tick grace before liftoff & 1-tick after touchdown prevents ANY conflict with anticipatory pre-lift!
        strict_st = (
            (cmd.contact_bank[cmd.env_frame] > 0.5)
            & (cmd.contact_bank[idx1] > 0.5)
            & (cmd.contact_bank[idx2] > 0.5)
            & (cmd.contact_bank[idx_prev] > 0.5)
        ).float()
        fn_drag = is_sw * (0.22 * in_contact + 0.78 * torch.clamp((0.024 - site_z) / 0.024, 0.0, 1.0))
        fp_hover = 0.65 * strict_st * (0.35 * (1.0 - in_contact) + 0.65 * torch.clamp((site_z - 0.0155) / 0.014, 0.0, 1.0))
        over_lift = 0.90 * torch.clamp((site_z - (tgt_z + SWING_CLEARANCE_MARGIN_M)) / 0.015, 0.0, 2.5)
        return torch.sum(fn_drag + fp_hover + over_lift, dim=-1)

    def rew_stance_foot_slip(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Weak stance-only foot slip cost (Pollen recipe: never penalize liftoff/swing!)."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        in_stance = (cmd._feet_in_contact_2() & (cmd.contact_bank[cmd.env_frame] > 0.5)).float()
        return torch.mean(in_stance * cmd.compute_current_foot_slip(), dim=-1)

    def rew_track_joint_vel(env: ManagerBasedRlEnv, std: float = 2.2) -> torch.Tensor:
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        qd_curr = cmd._encoder_qvel_15()[:, cmd.act14_in_15]
        return torch.exp(-torch.mean((qd_curr - cmd.qvel_bank[cmd.env_frame]) ** 2, dim=-1) / (std * std))

    def rew_track_foot_height_strict(env: ManagerBasedRlEnv, std: float = 0.0085) -> torch.Tensor:
        """Distortion-free exact foot-height parabola tracking (NO +5mm override; 3x weighted on rising/swing arcs!)."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        site_z = env.scene["robot"].data.site_pos_w[:, [cmd.lf_sid, cmd.rf_sid], 2]
        ref_z = cmd.foot_z_bank[cmd.env_frame]
        rising_or_sw = (ref_z > 0.006) | (cmd.contact_bank[cmd.env_frame] < 0.5)
        w = 1.0 + 2.0 * rising_or_sw.float()
        return torch.exp(-torch.mean(w * ((site_z - ref_z) ** 2), dim=-1) / (std * std))

    def rew_track_leg_joints_peak(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Locomotion-adaptive leg tracking: tight on expressive stance (<5 deg), compliant during active swing so feet clear 22mm."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        q_curr = cmd._encoder_qpos_15(biased=False)[:, cmd.act14_in_15]
        q_ref = cmd.qpos_bank[cmd.env_frame, 7:21]
        err_sq = torch.mean((q_curr[:, LEG_INDICES] - q_ref[:, LEG_INDICES]) ** 2, dim=-1)
        any_sw = (cmd.contact_bank[cmd.env_frame, 0] < 0.5) | (cmd.contact_bank[cmd.env_frame, 1] < 0.5)
        moving = torch.linalg.vector_norm(cmd.rvel_bank[cmd.env_frame, :2], dim=-1) > 0.05
        in_step = any_sw | moving
        r_expr = 0.65 * torch.exp(-err_sq / (0.14 * 0.14)) + 0.35 * torch.exp(-err_sq / (0.38 * 0.38))
        r_loco = 0.68 * (0.45 * torch.exp(-err_sq / (0.26 * 0.26)) + 0.55 * torch.exp(-err_sq / (0.50 * 0.50)))
        return torch.where(in_step, r_loco, r_expr)

    def rew_track_head_joints_peak(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Double-scale head/neck tracking preventing DC gravity-counterweight droop collapse."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        q_curr = cmd._encoder_qpos_15(biased=False)[:, cmd.act14_in_15]
        q_ref = cmd.qpos_bank[cmd.env_frame, 7:21]
        err_sq = torch.mean((q_curr[:, HEAD_SLICE] - q_ref[:, HEAD_SLICE]) ** 2, dim=-1)
        return 0.50 * torch.exp(-err_sq / (0.18 * 0.18)) + 0.50 * torch.exp(-err_sq / (0.55 * 0.55))

    def rew_head_l1_penalty(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Pure L1 linear head/neck error cost (never-vanishing restoring force against 38%-mass head droop)."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        q_curr = cmd._encoder_qpos_15(biased=False)[:, cmd.act14_in_15]
        q_ref = cmd.qpos_bank[cmd.env_frame, 7:21]
        return torch.mean(torch.abs(q_curr[:, HEAD_SLICE] - q_ref[:, HEAD_SLICE]), dim=-1)

    def rew_track_mouth_joint(env: ManagerBasedRlEnv, std: float = 0.12) -> torch.Tensor:
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        q_m = cmd._encoder_qpos_15(biased=False)[:, 9]
        return torch.exp(-((q_m - cmd.current_mouth_target()) ** 2) / (std * std))

    def rew_track_projected_gravity(env: ManagerBasedRlEnv, std: float = 0.24) -> torch.Tensor:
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
        """Terminate on fall, severe joint divergence, OR planar root-travel lag (> 0.28 m after 50-tick warmup)."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        robot = env.scene["robot"]
        gz = robot.data.projected_gravity_b[:, 2]
        q_curr = cmd._encoder_qpos_15(biased=False)[:, cmd.act14_in_15]
        q_err = torch.max(torch.abs(q_curr - cmd.qpos_bank[cmd.env_frame, 7:21]), dim=-1).values
        drift = cmd.current_root_drift_m()
        drift_bad = (cmd.env_ep_ticks >= ROOT_DRIFT_WARMUP_TICKS) & (drift > max_root_drift_m)
        return (gz > max_grav_z) | (q_err > max_q_err) | drift_bad

    def obs_proprio_history_v7(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Strictly read-only idempotent accessor for noisy+delayed actor proprioception history (supports stateless H1 ablation)."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        if cmd.stateless_ablation:
            cur = cmd.history.buf[:, -1:, :].expand(-1, HISTORY_LEN_V7, -1)
            return cur.reshape(cmd.num_envs, HISTORY_LEN_V7 * PROPRIO_DIM_V7)
        return cmd.history.flattened()

    def obs_proprio_history_v7_clean(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Strictly read-only idempotent accessor for noiseless privileged critic proprioception history."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        return cmd.clean_history.flattened()

    def obs_mocap_lookahead(env: ManagerBasedRlEnv) -> torch.Tensor:
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        return cmd.command

    def obs_mocap_lookahead_clean(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Unbiased mocap lookahead for privileged critic (prevents encoder_bias leakage into value function)."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        return cmd._cmd_buf_clean

    def obs_critic_privileged_v7(env: ManagerBasedRlEnv) -> torch.Tensor:
        """12-D privileged state restoring strict Markov observability for critic value estimation."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        return cmd.critic_privileged_state()

    def make_universal_duckmotion_v7_env_cfg(
        bank_npz_path: str | None = None,
        *,
        play: bool = False,
        max_iterations: int = 2400,
    ) -> ManagerBasedRlEnvCfg:
        npz = bank_npz_path or os.environ.get(
            "UNIVERSAL_MOCAP_BANK_V7", "/content/universal_mocap_5k/universal_mocap_5k_train_v7_filtered.npz"
        )
        feet_ground_cfg = ContactSensorCfg(
            name="feet_ground_contact",
            primary=ContactMatch(
                mode="geom",
                pattern=r"^(left_foot_collision|right_foot_collision)$",
                entity="robot",
            ),
            secondary=ContactMatch(mode="body", pattern="terrain"),
            fields=("found", "force"),
            reduce="netforce",
            num_slots=1,
            track_air_time=True,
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
        cfg.scene.sensors = (feet_ground_cfg, self_collision_cfg)
        cfg.scene.terrain.terrain_type = "plane"
        cfg.scene.terrain.terrain_generator = None
        cfg.viewer.body_name = "trunk_base"

        joint_pos_action = cfg.actions["joint_pos"]
        assert isinstance(joint_pos_action, JointPositionActionCfg)
        joint_pos_action.scale = 1.0
        joint_pos_action.actuator_names = (r"^(?!passive_).*",)

        stateless_ablation = os.environ.get("V7_STATELESS_ABLATION", "0").strip() == "1"
        cfg.commands = {
            "mocap": MotionBankCommandV7UniversalCfg(
                bank_npz_path=npz,
                enable_obs_noise=not play,
                max_imu_misalign_deg=0.0 if play else 5.0,
                stateless_ablation=stateless_ablation,
                slope_ramp_steps=max(1, int(max_iterations * 0.20)) * NUM_STEPS_PER_ENV,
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
            "mocap_lookahead": ObservationTermCfg(func=obs_mocap_lookahead_clean),
            "base_lin_vel": ObservationTermCfg(func=mdp.base_lin_vel),
            "critic_privileged": ObservationTermCfg(func=obs_critic_privileged_v7),
        }
        cfg.observations = {
            "actor": ObservationGroupCfg(terms=actor_terms, concatenate_terms=True, enable_corruption=False),
            "critic": ObservationGroupCfg(terms=critic_terms, concatenate_terms=True, enable_corruption=False),
        }

        cfg.rewards = {
            "track_root_lin_vel": RewardTermCfg(func=rew_track_root_lin_vel, weight=12.5),
            "root_travel_progress": RewardTermCfg(func=rew_root_travel_progress, weight=10.5),
            "feet_net_progress": RewardTermCfg(func=rew_feet_net_progress, weight=8.0),
            "feet_air_time_loco": RewardTermCfg(func=rew_feet_air_time_loco, weight=4.0),
            "track_root_pos_anchor": RewardTermCfg(func=rew_track_root_pos_anchor, weight=2.0),
            "track_root_ang_vel": RewardTermCfg(func=rew_track_root_ang_vel, weight=6.0),
            "track_root_yaw_align": RewardTermCfg(func=rew_track_root_yaw_align, weight=5.0),
            "root_yaw_drift_penalty": RewardTermCfg(func=rew_root_yaw_drift_penalty, weight=-1.8),
            "swing_foot_clearance": RewardTermCfg(func=rew_swing_foot_clearance, weight=20.0),
            "swing_phase_f1_shaping": RewardTermCfg(func=rew_swing_phase_f1_shaping, weight=-6.0),
            "track_foot_height_strict": RewardTermCfg(func=rew_track_foot_height_strict, weight=3.0),
            "track_leg_joints_peak": RewardTermCfg(func=rew_track_leg_joints_peak, weight=6.2),
            "track_head_joints_peak": RewardTermCfg(func=rew_track_head_joints_peak, weight=5.0),
            "head_l1_penalty": RewardTermCfg(func=rew_head_l1_penalty, weight=-1.6),
            "track_mouth_joint": RewardTermCfg(func=rew_track_mouth_joint, weight=1.5),
            "track_joint_vel": RewardTermCfg(func=rew_track_joint_vel, weight=0.9),
            "track_projected_gravity": RewardTermCfg(func=rew_track_projected_gravity, weight=3.2),
            "stance_foot_slip": RewardTermCfg(func=rew_stance_foot_slip, weight=-0.16),
            "joint_torque_margin": RewardTermCfg(func=rew_joint_torque_limit_margin, weight=-0.25),
            "action_rate_l2": RewardTermCfg(func=mdp.action_rate_l2, weight=-0.028),
            "dof_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-1.2),
            "self_collisions": RewardTermCfg(
                func=mdp.self_collision_cost, weight=-1.5, params={"sensor_name": "self_collision"}
            ),
            "body_ang_vel": RewardTermCfg(
                func=mdp.body_angular_velocity_penalty,
                weight=-0.025,
                params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",))},
            ),
        }
        cfg.terminations = {
            "time_out": TerminationTermCfg(func=mdp.time_out, time_out=True),
            "clip_finished": TerminationTermCfg(func=term_clip_finished, time_out=True),
            "fallen_or_drift": TerminationTermCfg(func=term_fallen_or_root_drift, time_out=False),
            "nan_state": TerminationTermCfg(
                func=microduck_mdp.robot_state_is_nan,
                time_out=False,
                params={"sensor_names": ("feet_ground_contact",)},
            ),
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
                    "ranges": (0.45, 1.45),
                },
            ),
            "randomize_com": EventTermCfg(
                func=dr.body_ipos,
                mode="reset",
                params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)), "operation": "add", "ranges": (-0.011, 0.011)},
            ),
            "randomize_bam_friction": EventTermCfg(
                func=microduck_mdp.randomize_bam_friction,
                mode="reset",
                params={"asset_cfg": SceneEntityCfg("robot"), "scale_range": (0.70, 1.30)},
            ),
            "push_robot": EventTermCfg(
                func=mdp.push_by_setting_velocity,
                mode="interval",
                interval_range_s=(2.8, 5.2),
                params={"velocity_range": {"x": (-0.08, 0.08), "y": (-0.08, 0.08)}},
            ),
        }
        if hasattr(dr, "body_mass"):
            # True +/-15% total robot mass DR across ALL 16 robot bodies (matches MicroduckPlant.draw_dr(1.0)!)
            events_dict["randomize_body_mass"] = EventTermCfg(
                func=dr.body_mass,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names=(".*",)),
                    "operation": "scale",
                    "ranges": (0.85, 1.15),
                },
            )
        if enc_bias_fn is not None:
            events_dict["encoder_bias"] = EventTermCfg(
                func=enc_bias_fn,
                mode="startup",
                params={"bias_range": (-0.015, 0.015), "asset_cfg": SceneEntityCfg("robot")},
            )

            def _resample_enc_bias_safe(
                env: ManagerBasedRlEnv,
                env_ids: torch.Tensor,
                bias_range: tuple[float, float] = (-0.015, 0.015),
                asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
            ) -> None:
                if len(env_ids) == 0:
                    return
                try:
                    enc_bias_fn(env, env_ids, bias_range=bias_range, asset_cfg=asset_cfg)
                except Exception:
                    pass

            events_dict["encoder_bias_reset"] = EventTermCfg(
                func=_resample_enc_bias_safe,
                mode="reset",
                params={"bias_range": (-0.015, 0.015), "asset_cfg": SceneEntityCfg("robot")},
            )
        cfg.events = events_dict
        p1 = max(1, int(max_iterations * 0.25)) * NUM_STEPS_PER_ENV
        p2 = max(2, int(max_iterations * 0.60)) * NUM_STEPS_PER_ENV
        a1 = max(1, int(max_iterations * 0.35)) * NUM_STEPS_PER_ENV
        a2 = max(2, int(max_iterations * 0.70)) * NUM_STEPS_PER_ENV
        cfg.curriculum = {
            "push_magnitude": CurriculumTermCfg(
                func=microduck_mdp.push_curriculum,
                params={
                    "event_name": "push_robot",
                    "push_stages": [
                        {"step": 0, "velocity_range": {"x": (-0.08, 0.08), "y": (-0.08, 0.08)}},
                        {"step": p1, "velocity_range": {"x": (-0.15, 0.15), "y": (-0.15, 0.15)}},
                        {"step": p2, "velocity_range": {"x": (-0.22, 0.22), "y": (-0.22, 0.22)}},
                    ],
                },
            ),
            "action_rate_weight": CurriculumTermCfg(
                func=microduck_mdp.reward_weight,
                params={
                    "reward_name": "action_rate_l2",
                    "weight_stages": [
                        {"step": 0, "weight": -0.028},
                        {"step": a1, "weight": -0.036},
                        {"step": a2, "weight": -0.044},
                    ],
                },
            ),
        }
        cfg = make_backlash_variant(cfg, robot_cfg=MICRODUCK_WALK_BACKLASH_ROBOT_CFG)
        return cfg

    def make_universal_duckmotion_v7_rl_cfg(max_iterations: int = 500) -> RslRlOnPolicyRunnerCfg:
        return RslRlOnPolicyRunnerCfg(
            seed=77,
            num_steps_per_env=NUM_STEPS_PER_ENV,
            max_iterations=max_iterations,
            save_interval=250,
            experiment_name="universal_duckmotion_v7_pi_fast",
            run_name="v7_r16_unified",
            logger="tensorboard",
            obs_groups={"actor": ("actor",), "critic": ("critic",)},
            actor=RslRlModelCfg(
                hidden_dims=(1024, 768, 512),
                activation="elu",
                obs_normalization=True,
                distribution_cfg={"class_name": "GaussianDistribution", "init_std": 0.22},
            ),
            critic=RslRlModelCfg(hidden_dims=(1024, 768, 512), activation="elu", obs_normalization=True),
            algorithm=RslRlPpoAlgorithmCfg(
                value_loss_coef=1.0,
                use_clipped_value_loss=True,
                clip_param=0.2,
                entropy_coef=0.0005,
                num_learning_epochs=5,
                num_mini_batches=4,
                learning_rate=3.0e-4,
                schedule="adaptive",
                gamma=0.99,
                lam=0.95,
                desired_kl=0.01,
                max_grad_norm=1.0,
            ),
        )
