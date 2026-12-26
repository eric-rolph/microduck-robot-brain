"""Universal DuckMotion v7 (`330-D -> 15-D`, History-Conditioned + Root-Drift Termination).

Directly fixes the failure modes exposed in our v4/v5 physics audit:
  1. Kills "running-in-place" (`15.3%` locomotion travel in v5) via:
     - World-frame cumulative planar root-anchor tracking (`rew_track_root_pos_anchor`)
     - Hard root-drift early termination (`term_fallen_or_root_drift`: ||sim_xy - ref_xy|| > 0.36 m after 50-tick warmup)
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

from copy import deepcopy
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
OBS_DIM_V7_STATELESS = PROPRIO_DIM_V7 + CMD_DIM_V7  # 126-D true stateless H-1 ablation
ACT_DIM_V7 = 15

LOOKAHEAD_STEPS_V7 = (1, 4, 10, 20)
FAR_HORIZON_STEP = 10
HEAD_SLICE = slice(5, 9)
LEG_INDICES = (0, 1, 2, 3, 4, 9, 10, 11, 12, 13)
MG_INDICES_15 = (2, 3, 5, 12, 13)  # left/right hip_pitch, knee, neck_pitch (1.0 A V4 limit)
ROOT_DRIFT_TERMINATION_M = 0.36
ROOT_DRIFT_WARMUP_TICKS = 50
DT_CTRL = 0.02
SWING_Z_THRESH_M = 0.018
REST_SITE_Z_FLOOR_M = -0.002
SWING_CLEARANCE_MARGIN_M = 0.006
SWING_TARGET_MIN_M = 0.028
MAX_ACTION_SLEW_RAD_V7 = 0.24  # Exact match to C++20 robotd default --max-slew 0.24 rad/tick
LPF_ALPHA_V7 = 0.78            # Snappier causal EMA (cuts phase lag ~45% for swing liftoff & 60 ms lag margin)
SLEW_TANH_MAX_V7 = 0.224       # Smooth-by-construction tanh slew ceiling (< 0.24 rad/tick robotd limit, zero clipping shock!)
RESIDUAL_SCALE_V7 = 1.0        # Direct action head (no flat-ground q_ref injection fighting +/-8 deg slopes or 34 rad/s head whips!)
LEAD_W1_V7 = 0.45              # Kept for backwards-compatible imports
LEAD_W4_V7 = 0.55              # Kept for backwards-compatible imports
MOUTH_V1_DEFAULT_15_V7 = (
    0.000, -0.087, -0.458, -0.005, 0.453,
    0.349,  0.349,  0.000,  0.000, 0.000,
    0.000,  0.087,  0.458,  0.005, -0.453,
)
MOUTH_V1_Q_LO_15_V7 = (
    -0.436, -0.384, -1.571, -1.571, -1.571,
    -1.571, -1.571, -2.967, -0.436, -0.087,
    -0.524, -0.384, -1.571, -1.571, -1.571,
)
MOUTH_V1_Q_HI_15_V7 = (
     0.524,  0.384,  1.571,  1.571,  1.571,
     1.047,  1.571,  2.967,  0.436,  0.524,
     0.436,  0.384,  1.571,  1.571,  1.571,
)
CLOSED_LOOP_YAW_GAIN_V7 = 1.8  # Matched to v7_r39_direct_anneal causal onboard IMU heading-error feedback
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
    import mujoco as _mujoco
    import mjlab.terrains as terrain_gen
    from mjlab.terrains.terrain_generator import (
        SubTerrainCfg,
        TerrainGeneratorCfg,
        TerrainGeometry,
        TerrainOutput,
    )
    from mjlab.envs import ManagerBasedRlEnv, ManagerBasedRlEnvCfg
    from mjlab.envs.mdp import dr
    from mjlab.envs.mdp.actions import JointPositionAction, JointPositionActionCfg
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
    from mjlab.sensor import (
        ContactMatch,
        ContactSensorCfg,
        ObjRef,
        RingPatternCfg,
        TerrainHeightSensorCfg,
    )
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

    @dataclass(kw_only=True)
    class TiltedPlaneTerrainCfg(SubTerrainCfg):
        """True inclined rigid box plane with real tilted contact normals (up to +/-9 deg pitch, +/-7 deg roll)."""

        pitch_range_deg: tuple[float, float] = (1.5, 9.0)
        roll_range_deg: tuple[float, float] = (0.0, 1.5)
        pitch_sign: int = 0  # +1 explicit downhill, -1 explicit uphill, 0 random +/-
        thickness: float = 0.5

        def function(self, difficulty: float, spec: _mujoco.MjSpec, rng: Any) -> TerrainOutput:
            d = float(np.clip(difficulty, 0.0, 1.0))
            p_deg = self.pitch_range_deg[0] + d * (self.pitch_range_deg[1] - self.pitch_range_deg[0])
            r_deg = self.roll_range_deg[0] + d * (self.roll_range_deg[1] - self.roll_range_deg[0])
            ps = float(self.pitch_sign) if self.pitch_sign != 0 else (1.0 if rng.random() >= 0.5 else -1.0)
            pitch = math.radians(p_deg) * ps
            roll = math.radians(r_deg) * (1.0 if rng.random() >= 0.5 else -1.0)
            cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
            cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
            qw, qx, qy, qz = cr * cp, sr * cp, cr * sp, -sr * sp
            # Third column of R(q) is the box's top-face surface normal
            nx = 2.0 * (qx * qz + qw * qy)
            ny = 2.0 * (qy * qz - qw * qx)
            nz = 1.0 - 2.0 * (qx * qx + qy * qy)
            cx = float(self.size[0]) * 0.5
            cy = float(self.size[1]) * 0.5
            t = float(self.thickness)
            body = spec.body("terrain")
            box = body.add_geom(
                type=_mujoco.mjtGeom.mjGEOM_BOX,
                size=(float(self.size[0]) * 0.495, float(self.size[1]) * 0.495, t * 0.5),
                pos=(cx - 0.5 * t * nx, cy - 0.5 * t * ny, -0.5 * t * nz),
                quat=(qw, qx, qy, qz),
            )
            return TerrainOutput(
                origin=np.array([cx, cy, 0.0], dtype=np.float64),
                geometries=[TerrainGeometry(geom=box, color=(0.48, 0.56, 0.68, 1.0))],
            )

    def _soften_v7_terrain_contacts(spec: _mujoco.MjSpec) -> None:
        """Soften terrain box contacts (Pollen rough-terrain recipe preventing edge-contact NaNs)."""
        body = spec.body("terrain")
        for geom in body.geoms:
            geom.solref = [0.04, 1.0]
            geom.solimp = [0.85, 0.95, 0.001, 0.5, 2.0]

    MICRODUCK_V7_SLOPE_TERRAINS_CFG = TerrainGeneratorCfg(
        size=(8.0, 8.0),
        border_width=20.0,
        num_rows=8,
        num_cols=20,
        curriculum=False,
        sub_terrains={
            "flat": terrain_gen.BoxFlatTerrainCfg(proportion=0.20),
            "tilted_pitch_down": TiltedPlaneTerrainCfg(
                proportion=0.28,
                pitch_range_deg=(4.0, 9.0),
                roll_range_deg=(0.0, 1.0),
                pitch_sign=1,
            ),
            "tilted_pitch_up": TiltedPlaneTerrainCfg(
                proportion=0.26,
                pitch_range_deg=(4.0, 9.0),
                roll_range_deg=(0.0, 1.0),
                pitch_sign=-1,
            ),
            "tilted_roll": TiltedPlaneTerrainCfg(
                proportion=0.22,
                pitch_range_deg=(0.0, 1.0),
                roll_range_deg=(3.0, 7.0),
                pitch_sign=0,
            ),
            "micro_rough": terrain_gen.BoxRandomGridTerrainCfg(
                proportion=0.04,
                grid_width=0.50,
                grid_height_range=(0.0, 0.003),
                platform_width=1.8,
            ),
        },
        add_lights=False,
    )

    class SlewCappedJointPositionAction(JointPositionAction):
        """Smooth-by-construction direct tanh slew-bounded JointPositionAction.

        Maps unconstrained PPO target `u` to smooth hardware-safe joint offset `a_t`:
            a_raw = clamp(u, q_lo_rel, q_hi_rel)
            a_lpf = (1 - LPF_ALPHA_V7) * a_{t-1} + LPF_ALPHA_V7 * a_raw
            a_t   = clamp(a_{t-1} + SLEW_TANH_MAX_V7 * tanh((a_lpf - a_{t-1}) / SLEW_TANH_MAX_V7), q_lo_rel, q_hi_rel)
        Guarantees |a_t - a_{t-1}| <= 0.224 rad/tick (< 0.24 rad/tick robotd limit) on every joint/tick
        while keeping PPO 100% on-policy in unconstrained `u`-space (zero off-policy clipping collapse!).
        """

        def __init__(self, cfg: "SlewCappedJointPositionActionCfg", env: ManagerBasedRlEnv):
            super().__init__(cfg, env)
            self.max_slew_rad = float(cfg.max_slew_rad)
            self.lpf_alpha = float(cfg.lpf_alpha)
            self.residual_scale = float(cfg.residual_scale)
            n_envs = int(env.num_envs)
            a_dim = int(self.action_dim)
            dev = env.device
            self._prev_applied_actions = torch.zeros((n_envs, a_dim), dtype=torch.float32, device=dev)
            self._prev2_applied_actions = torch.zeros((n_envs, a_dim), dtype=torch.float32, device=dev)
            self._prev_raw_actions = torch.zeros((n_envs, a_dim), dtype=torch.float32, device=dev)
            self._prev2_raw_actions = torch.zeros((n_envs, a_dim), dtype=torch.float32, device=dev)
            self.last_action_delta = torch.zeros((n_envs, a_dim), dtype=torch.float32, device=dev)
            self.last_action_accel = torch.zeros((n_envs, a_dim), dtype=torch.float32, device=dev)
            self.last_slew_excess = torch.zeros((n_envs, a_dim), dtype=torch.float32, device=dev)
            self.last_raw_u = torch.zeros((n_envs, a_dim), dtype=torch.float32, device=dev)
            self._just_reset_mask = torch.ones(n_envs, dtype=torch.bool, device=dev)
            self._q_lo = torch.tensor(MOUTH_V1_Q_LO_15_V7, dtype=torch.float32, device=dev)
            self._q_hi = torch.tensor(MOUTH_V1_Q_HI_15_V7, dtype=torch.float32, device=dev)
            self._q_def = torch.tensor(MOUTH_V1_DEFAULT_15_V7, dtype=torch.float32, device=dev)
            self._q_lo_rel = self._q_lo - self._q_def
            self._q_hi_rel = self._q_hi - self._q_def

        def reset(self, env_ids: torch.Tensor | slice | None = None) -> None:
            super().reset(env_ids)
            if env_ids is None:
                self._prev_applied_actions.zero_()
                self._prev2_applied_actions.zero_()
                self._prev_raw_actions.zero_()
                self._prev2_raw_actions.zero_()
                self.last_action_delta.zero_()
                self.last_action_accel.zero_()
                self.last_slew_excess.zero_()
                self.last_raw_u.zero_()
                self._just_reset_mask.fill_(True)
            else:
                self._prev_applied_actions[env_ids] = 0.0
                self._prev2_applied_actions[env_ids] = 0.0
                self._prev_raw_actions[env_ids] = 0.0
                self._prev2_raw_actions[env_ids] = 0.0
                self.last_action_delta[env_ids] = 0.0
                self.last_action_accel[env_ids] = 0.0
                self.last_slew_excess[env_ids] = 0.0
                self.last_raw_u[env_ids] = 0.0
                self._just_reset_mask[env_ids] = True

        def sync_initial_action(self, env_ids: torch.Tensor, init_act: torch.Tensor) -> None:
            if len(env_ids) == 0:
                return
            a0 = init_act[:, : self.action_dim].clone()
            self._prev_applied_actions[env_ids] = a0
            self._prev2_applied_actions[env_ids] = a0
            self._prev_raw_actions[env_ids] = a0
            self._prev2_raw_actions[env_ids] = a0
            self._just_reset_mask[env_ids] = True

        def process_actions(self, actions: torch.Tensor) -> None:
            # CRITICAL: Snapshot previous applied actions BEFORE super() mutates self._raw_actions[:] in-place,
            # and NEVER alias self._prev_applied_actions to self._raw_actions (use .copy_() into dedicated buffers!).
            prev_a = self._prev_applied_actions.clone()
            prev2_a = self._prev2_applied_actions.clone()
            u = actions.clone()  # unconstrained PPO residual action (detached from self._raw_actions buffer!)
            super().process_actions(actions)
            self.last_raw_u.copy_(u)

            # Direct smooth-by-construction action head: MLP directly outputs target joint offset `u` (no flat-ground q_ref
            # injection fighting +/-8 deg slopes or whipping 34 rad/s head spikes!), filtered through causal EMA + tanh slew!
            a_raw = torch.clamp(u, self._q_lo_rel.unsqueeze(0), self._q_hi_rel.unsqueeze(0))
            alpha = float(self.lpf_alpha)
            a_lpf = (1.0 - alpha) * prev_a + alpha * a_raw
            slew_max = max(0.05, float(self.max_slew_rad))
            step_delta = slew_max * torch.tanh((a_lpf - prev_a) / slew_max)
            applied = torch.clamp(prev_a + step_delta, self._q_lo_rel.unsqueeze(0), self._q_hi_rel.unsqueeze(0))

            if torch.any(self._just_reset_mask):
                rm = self._just_reset_mask
                prev_a = torch.where(rm.unsqueeze(-1), applied, prev_a)
                prev2_a = torch.where(rm.unsqueeze(-1), applied, prev2_a)
                self._just_reset_mask.fill_(False)

            self.last_action_delta.copy_(applied - prev_a)
            self.last_action_accel.copy_(applied - 2.0 * prev_a + prev2_a)
            self.last_slew_excess.copy_(torch.clamp(torch.abs(self.last_action_delta) - 0.185, min=0.0))
            self._prev2_applied_actions.copy_(prev_a)
            self._prev_applied_actions.copy_(applied)
            self._prev2_raw_actions.copy_(prev_a)
            self._prev_raw_actions.copy_(applied)
            self._raw_actions.copy_(applied)
            self._processed_actions.copy_(applied + self._offset)

    @dataclass(kw_only=True)
    class SlewCappedJointPositionActionCfg(JointPositionActionCfg):
        max_slew_rad: float = SLEW_TANH_MAX_V7
        lpf_alpha: float = LPF_ALPHA_V7
        residual_scale: float = RESIDUAL_SCALE_V7

        def build(self, env: ManagerBasedRlEnv) -> SlewCappedJointPositionAction:
            return SlewCappedJointPositionAction(self, env)

    class MotionBankCommandV7Universal(CommandTerm):
        """GPU-resident physics-filtered bank with cumulative root-anchor tracking & single-push 5-tick history."""

        cfg: "MotionBankCommandV7UniversalCfg"

        def __init__(self, cfg: "MotionBankCommandV7UniversalCfg", env: ManagerBasedRlEnv):
            super().__init__(cfg, env)
            self.robot = env.scene["robot"]
            self.enable_obs_noise = bool(cfg.enable_obs_noise)
            self.max_imu_misalign_rad = math.radians(float(cfg.max_imu_misalign_deg))
            self.stateless_ablation = bool(cfg.stateless_ablation)
            self.true_stateless_126 = bool(cfg.true_stateless_126)
            self.closed_loop_yaw_gain = float(cfg.closed_loop_yaw_gain)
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
            # Map actuator tensor indices cleanly (handles 15-col actuator_force when joint_names has 25+ backlash joints!)
            act_names = list(getattr(self.robot, "actuator_names", ()) or ())
            if len(act_names) >= 15:
                aids: list[int] = []
                for jn in ACTUATED_JOINT_NAMES_15:
                    if jn in act_names:
                        aids.append(act_names.index(jn))
                    else:
                        match = next((i for i, an in enumerate(act_names) if jn in an), len(aids))
                        aids.append(match)
                self.act15_aids = torch.tensor(aids, dtype=torch.long, device=self.device)
            else:
                self.act15_aids = torch.arange(15, dtype=torch.long, device=self.device)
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
                        boost_arr[ci] = 5.0
                    elif sw_frac >= 0.08:
                        boost_arr[ci] = 3.2
                    else:
                        boost_arr[ci] = 1.6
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
            self.env_yaw_est = torch.zeros(self.num_envs, dtype=torch.float32, device=self.device)
            self.env_ep_ticks = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self._just_reset = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
            # 5-tick ring buffer of feet-midpoint XY + per-foot air-time & previous torque tracker
            self.feet_mid_ring = torch.zeros((self.num_envs, 5, 2), dtype=torch.float32, device=self.device)
            self.foot_air_time = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)
            self.last_touchdown_air_time = torch.zeros((self.num_envs, 2), dtype=torch.float32, device=self.device)
            self.prev_tau_15 = torch.zeros((self.num_envs, 15), dtype=torch.float32, device=self.device)
            self.mg_indices_15 = torch.tensor(MG_INDICES_15, dtype=torch.long, device=self.device)

            # Per-env randomized IMU misalignment (roll/pitch/yaw <= 5 deg), constant gyro bias (+/-0.02 rad/s), & 0-2 tick sensor lag
            self.imu_rot_dr = torch.eye(3, dtype=torch.float32, device=self.device).unsqueeze(0).repeat(self.num_envs, 1, 1)
            self.imu_gyro_bias_dr = torch.zeros((self.num_envs, 3), dtype=torch.float32, device=self.device)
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
                self.imu_gyro_bias_dr[env_ids] = 0.0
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
            self.imu_gyro_bias_dr[env_ids] = (torch.rand((len(env_ids), 3), device=self.device) * 2.0 - 1.0) * 0.02
            # 40% 0ms / 60% 20ms IMU lag so stress_1a_2deg_40ms & stress_lag_60ms are heavily drilled!
            self._imu_lag_ticks[env_ids] = (torch.rand(len(env_ids), device=self.device) < 0.60).long()
            self._qvel_lag_ticks[env_ids] = 1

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
                j_act = self._env.action_manager.get_term("joint_pos")
                last_act = getattr(j_act, "_prev_applied_actions", self._env.action_manager.action)[:, :15]
                if update_delay_ring:
                    cur_pack = torch.cat([gyro_clean, grav_clean, qd_clean], dim=-1)
                    self._raw_imu_qvel_ring = torch.roll(self._raw_imu_qvel_ring, shifts=1, dims=1)
                    self._raw_imu_qvel_ring[:, 0, :] = cur_pack
                if noisy and self.enable_obs_noise:
                    ar = torch.arange(self.num_envs, device=self.device)
                    imu_delayed = self._raw_imu_qvel_ring[ar, self._imu_lag_ticks, :6]
                    qd_delayed = self._raw_imu_qvel_ring[ar, self._qvel_lag_ticks, 6:21]
                    gyro = torch.bmm(self.imu_rot_dr, imu_delayed[:, :3].unsqueeze(-1)).squeeze(-1) + self.imu_gyro_bias_dr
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
                j_act = self._env.action_manager.get_term("joint_pos")
                if hasattr(j_act, "_prev_applied_actions"):
                    last_act = j_act._prev_applied_actions[env_ids, :15].clone()
                else:
                    last_act = torch.zeros((len(env_ids), 15), dtype=torch.float32, device=self.device)
                if update_delay_ring:
                    cur_pack = torch.cat([gyro_clean, grav_clean, qd_clean], dim=-1)
                    self._raw_imu_qvel_ring[env_ids] = cur_pack.unsqueeze(1).expand(-1, 3, -1).clone()
                if noisy and self.enable_obs_noise:
                    r_sub = self.imu_rot_dr[env_ids]
                    gyro = torch.bmm(r_sub, gyro_clean.unsqueeze(-1)).squeeze(-1) + self.imu_gyro_bias_dr[env_ids]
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

        def _local_foot_height_2(self) -> torch.Tensor:
            """Terrain-relative local foot height `(N, 2)` [left, right] above sloped/rough ground."""
            if "foot_height_scan" in self._env.scene.sensors:
                try:
                    h = microduck_mdp.foot_height_safe(self._env, "foot_height_scan")
                    if h.ndim == 2 and h.shape[-1] >= 2:
                        return torch.clamp(h[:, :2], -0.02, 0.25)
                except Exception:
                    pass
            return self.robot.data.site_pos_w[:, [self.lf_sid, self.rf_sid], 2] - self._env.scene.env_origins[:, 2:3]

        def _feet_in_contact_2(self) -> torch.Tensor:
            """Exact MuJoCo foot-ground contact sensor boolean `(N, 2)` [left, right] (ZERO floor dead-zone!)."""
            if "feet_ground_contact" in self._env.scene.sensors:
                found = self._env.scene.sensors["feet_ground_contact"].data.found
                return found.reshape(self.num_envs, -1)[:, :2] > 0
            return self._local_foot_height_2() < 0.004

        def _current_tau_15(self) -> torch.Tensor | None:
            robot = self.robot
            for attr in ("actuator_force", "applied_torque", "computed_torque", "generalized_force"):
                tau = getattr(robot.data, attr, None)
                if tau is None:
                    continue
                if tau.shape[-1] == 15:
                    return tau[:, self.act15_aids]
                if tau.shape[-1] >= int(self.act15_jids.max().item()) + 1:
                    return tau[:, self.act15_jids]
                if tau.shape[-1] > int(self.act15_aids.max().item()):
                    return tau[:, self.act15_aids]
            return None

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
            site_z = self._local_foot_height_2()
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
            # 50% start from frame 0 (matching hardware/audit neutral start on slopes); 25% jump into active stepping!
            u_mode = torch.rand(len(env_ids), device=self.device)
            zero_mask = u_mode < 0.50
            sw_jump_mask = (~zero_mask) & (u_mode < 0.75) & self.clip_is_loco[chosen]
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
                # Causal onboard IMU world-vertical yaw integration (zero GT; works on tilted slopes)
                gyro_n = p_noisy[:, 0:3]
                grav_n = p_noisy[:, 3:6]
                g_norm = torch.clamp(torch.linalg.vector_norm(grav_n, dim=-1, keepdim=True), min=1e-4)
                yaw_rate_w = -torch.sum(gyro_n * (grav_n / g_norm), dim=-1)
                next_yaw = self.env_yaw_est + yaw_rate_w * DT_CTRL
                next_yaw = torch.atan2(torch.sin(next_yaw), torch.cos(next_yaw))
                self.env_yaw_est = torch.where(active_mask, next_yaw, self.env_yaw_est)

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

            tau_now = self._current_tau_15()
            if tau_now is not None:
                self.prev_tau_15 = tau_now.detach().clone()
            self._just_reset[:] = False
            self._refresh_cmd_buf()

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
            rvel1 = self.rvel_bank[idx1].clone()
            rvel10 = self.rvel_bank[idx10].clone()
            if self.closed_loop_yaw_gain > 0.0:
                ref_dyaw = self._quat_yaw(self.qpos_bank[idx1, 3:7]) - self.env_ref_origin_yaw
                ref_dyaw = torch.atan2(torch.sin(ref_dyaw), torch.cos(ref_dyaw))
                if biased:
                    y_err = self.env_yaw_est - ref_dyaw
                    y_err = torch.atan2(torch.sin(y_err), torch.cos(y_err))
                else:
                    y_err = self.current_yaw_error_rad()
                c_e, s_e = torch.cos(-y_err), torch.sin(-y_err)
                r1x = c_e * rvel1[:, 0] - s_e * rvel1[:, 1]
                r1y = s_e * rvel1[:, 0] + c_e * rvel1[:, 1]
                r1w = torch.clamp(rvel1[:, 2] - self.closed_loop_yaw_gain * y_err, -2.2, 2.2)
                rvel1 = torch.stack([r1x, r1y, r1w], dim=-1)
                r10x = c_e * rvel10[:, 0] - s_e * rvel10[:, 1]
                r10y = s_e * rvel10[:, 0] + c_e * rvel10[:, 1]
                r10w = torch.clamp(rvel10[:, 2] - 0.5 * self.closed_loop_yaw_gain * y_err, -2.2, 2.2)
                rvel10 = torch.stack([r10x, r10y, r10w], dim=-1)
            parts.extend([
                mouth_delta,
                self.grav_bank[idx1],
                self.grav_bank[idx10],
                rvel1,
                rvel10,
                self.foot_z_bank[idx1],
                self.foot_z_bank[idx10],
                self.contact_bank[idx1],
            ])
            return torch.cat(parts, dim=-1)

        def _refresh_cmd_buf(self) -> None:
            self._cmd_buf = self._build_cmd_tensor(biased=self.enable_obs_noise)
            self._cmd_buf_clean = self._build_cmd_tensor(biased=False)

    @dataclass(kw_only=True)
    class MotionBankCommandV7UniversalCfg(CommandTermCfg):
        class_type: type[CommandTerm] = MotionBankCommandV7Universal
        bank_npz_path: str = "/content/universal_mocap_5k/universal_mocap_5k_train_v7_filtered.npz"
        resampling_time_range: tuple[float, float] = (1e6, 1e6)
        enable_obs_noise: bool = True
        max_imu_misalign_deg: float = 5.0
        stateless_ablation: bool = False
        true_stateless_126: bool = False
        closed_loop_yaw_gain: float = CLOSED_LOOP_YAW_GAIN_V7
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

        # 90% of frame-0 resets (45% of all episodes) start from neutral standing pose (drills real t=0 slope starts!)
        at_start = frames == cmd.clip_starts[cmd.env_clip[env_ids]]
        neutral_mask = at_start & (torch.rand(len(env_ids), device=env.device) < 0.90)

        root_pos = env.scene.env_origins[env_ids].clone()
        rsi_z = torch.clamp(ref_qpos[:, 2], min=0.122, max=0.22)
        # Preserve env_origins[:, 2] + 18 mm cushion so uphill feet never spawn buried in 8.5 deg tilted boxes!
        root_pos[:, 2] = root_pos[:, 2] + torch.where(neutral_mask, torch.full_like(rsi_z, 0.140), rsi_z + 0.018)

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
        # Synchronize slew-capped action baseline to initial pose so tick 0 never hits artificial slew wall
        j_act = env.action_manager.get_term("joint_pos")
        if hasattr(j_act, "sync_initial_action"):
            init_act15 = jpos[:, cmd.act15_jids] - robot.data.default_joint_pos[env_ids][:, cmd.act15_jids]
            j_act.sync_initial_action(env_ids, init_act15)
        # Forward kinematics/dynamics BEFORE reading foot sites, gravity, or initializing history!
        env.sim.forward()

        cmd.env_sim_origin_xy[env_ids] = root_pos[:, :2]
        cmd.env_ref_origin_xy[env_ids] = ref_qpos[:, :2]
        cmd.env_sim_origin_yaw[env_ids] = cmd._quat_yaw(robot.data.root_link_quat_w[env_ids])
        cmd.env_ref_origin_yaw[env_ids] = cmd._quat_yaw(ref_quat)
        cmd.env_yaw_est[env_ids] = 0.0
        cmd.prev_tau_15[env_ids] = 0.0
        cmd.env_ep_ticks[env_ids] = 0
        cmd._just_reset[env_ids] = True
        cmd._sample_imu_dr(env_ids)

        foot_xy_post = robot.data.site_pos_w[env_ids][:, [cmd.lf_sid, cmd.rf_sid], :2].clone()
        cmd.prev_foot_xy[env_ids] = foot_xy_post
        cmd.env_feet_origin_xy[env_ids] = 0.5 * (foot_xy_post[:, 0, :] + foot_xy_post[:, 1, :])
        cmd.curr_foot_slip_spd[env_ids] = 0.0
        p0_clean = cmd.current_proprio_51(env_ids, noisy=False, update_delay_ring=True)
        p0_noisy = cmd.current_proprio_51(env_ids, noisy=True, update_delay_ring=False)
        cmd.clean_history.reset_envs(env_ids, p0_clean)
        cmd.history.reset_envs(env_ids, p0_noisy)
        cmd._refresh_cmd_buf()

    def push_by_adding_velocity_v7(
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor,
        velocity_range: dict[str, tuple[float, float]],
    ) -> None:
        """True additive planar velocity impulse (unlike push_by_setting_velocity which overwrites gait velocity!)."""
        if len(env_ids) == 0:
            return
        robot = env.scene["robot"]
        vel = robot.data.root_link_vel_w[env_ids].clone()
        lo_x, hi_x = velocity_range.get("x", (-0.1, 0.1))
        lo_y, hi_y = velocity_range.get("y", (-0.1, 0.1))
        vel[:, 0] += lo_x + (hi_x - lo_x) * torch.rand(len(env_ids), device=env.device)
        vel[:, 1] += lo_y + (hi_y - lo_y) * torch.rand(len(env_ids), device=env.device)
        robot.write_root_link_velocity_to_sim(vel, env_ids=env_ids)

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
        """Strictly-positive multi-scale heading-yaw alignment (strong gradient at ALL angles, zero negative suicide tax!)."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        yaw_err = cmd.current_yaw_error_rad()
        return 0.55 * torch.exp(-(yaw_err * yaw_err) / (0.16 * 0.16)) + 0.45 * torch.exp(-(yaw_err * yaw_err) / (0.55 * 0.55))

    def rew_root_yaw_drift_penalty(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Bounded squared heading-yaw drift cost (0.0 at 0 deg)."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        yaw_err = cmd.current_yaw_error_rad()
        return torch.clamp(yaw_err * yaw_err, 0.0, 2.0)

    def rew_alive_upright_bonus(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Bounded upright survival floor preventing PPO negative-reward early-termination collapse."""
        return (env.scene["robot"].data.projected_gravity_b[:, 2] < -0.68).float()

    def rew_joint_torque_limit_margin(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Bounded URDF joint-limit + XL330 V4 1.0 A supply-current / 0.42 N*m torque envelope margin."""
        robot = env.scene["robot"]
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        tgt_q = robot.data.default_joint_pos[:, cmd.act15_jids] + env.action_manager.action[:, :15]
        over_lim = torch.clamp(
            torch.clamp(tgt_q - cmd.act15_hi, min=0.0) + torch.clamp(cmd.act15_lo - tgt_q, min=0.0),
            0.0,
            0.50,
        )
        lim_pen = torch.clamp(torch.sum(over_lim * over_lim, dim=-1) * 1.8 + torch.sum(over_lim, dim=-1) * 0.35, 0.0, 2.0)
        t15 = cmd._current_tau_15()
        if t15 is not None:
            # Enforce uniform 1.0 A XL330 safety margin (<= 0.33 N*m < 0.366 N*m) across ALL 15 joints!
            over_all = torch.clamp(torch.abs(t15) - 0.33, 0.0, 0.60)
            over_mg = torch.clamp(torch.abs(t15[:, cmd.mg_indices_15]) - 0.31, 0.0, 0.60)
            tau_pen = torch.clamp(
                torch.sum(over_all * over_all, dim=-1) * 6.0 + torch.sum(over_mg * over_mg, dim=-1) * 6.0,
                0.0,
                3.0,
            )
            return lim_pen + tau_pen
        return lim_pen

    def rew_applied_action_rate_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Bounded 1st-order applied action-rate penalty ||a_t - a_{t-1}||^2 driving mean ||da||_2 <= 0.24."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        j_act = env.action_manager.get_term("joint_pos")
        da = getattr(j_act, "last_action_delta", None)
        if da is None:
            return torch.zeros(cmd.num_envs, dtype=torch.float32, device=env.device)
        valid = (cmd.env_ep_ticks >= 1).float()
        return valid * torch.clamp(torch.sum(da * da, dim=-1), 0.0, 4.0)

    def rew_residual_u_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Gentle residual L2 prior ||u||^2 keeping gait natural around mocap reference (low RMSE & CoT)."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        j_act = env.action_manager.get_term("joint_pos")
        u = getattr(j_act, "last_raw_u", None)
        if u is None:
            return torch.zeros(cmd.num_envs, dtype=torch.float32, device=env.device)
        return torch.clamp(torch.mean(u * u, dim=-1), 0.0, 4.0)

    def rew_action_accel_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Bounded 2nd-order action acceleration penalty ||a_t - 2*a_{t-1} + a_{t-2}||^2 killing 25 Hz chatter."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        j_act = env.action_manager.get_term("joint_pos")
        acc = getattr(j_act, "last_action_accel", None)
        if acc is None:
            return torch.zeros(cmd.num_envs, dtype=torch.float32, device=env.device)
        valid = (cmd.env_ep_ticks >= 2).float()
        return valid * torch.clamp(torch.sum(acc * acc, dim=-1), 0.0, 12.0)

    def rew_action_slew_excess(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Bounded slew-excess penalty driving raw ONNX policy natively below 0.24 rad/tick without suicide spikes."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        j_act = env.action_manager.get_term("joint_pos")
        exc = getattr(j_act, "last_slew_excess", None)
        if exc is None:
            return torch.zeros(cmd.num_envs, dtype=torch.float32, device=env.device)
        valid = (cmd.env_ep_ticks >= 1).float()
        exc_c = torch.clamp(exc, 0.0, 0.45)
        return valid * torch.clamp(torch.sum(exc_c * exc_c, dim=-1) * 4.0 + torch.sum(exc_c, dim=-1) * 0.65, 0.0, 3.0)

    def rew_torque_rate_l2(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Bounded joint torque-rate penalty ||tau_t - tau_{t-1}||^2 protecting XL330 gears."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        t15 = cmd._current_tau_15()
        if t15 is None:
            return torch.zeros(cmd.num_envs, dtype=torch.float32, device=env.device)
        valid = (cmd.env_ep_ticks >= 1).float()
        dtau = t15 - cmd.prev_tau_15
        return valid * torch.clamp(torch.sum(dtau * dtau, dim=-1), 0.0, 6.0)

    def rew_mech_power_cot(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Bounded mechanical power / CoT regularization sum(|tau * qvel|) keeping gait efficient (CoT <= 3.5)."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        t15 = cmd._current_tau_15()
        if t15 is None:
            return torch.zeros(cmd.num_envs, dtype=torch.float32, device=env.device)
        qd15 = cmd._encoder_qvel_15()
        power_w = torch.sum(torch.abs(t15 * qd15), dim=-1)
        return torch.clamp(power_w / 10.0, 0.0, 3.0)

    def slew_cap_curriculum_v7(
        env: ManagerBasedRlEnv,
        env_ids: torch.Tensor,
        slew_stages: list[dict[str, float]],
    ) -> float:
        """Smoothly anneal hardware slew-cap ceiling & causal EMA alpha so warm-start from v7_r16 never shocks."""
        step = int(env.common_step_counter)
        val = float(slew_stages[0]["max_slew_rad"])
        alpha_val = slew_stages[0].get("lpf_alpha")
        for st in slew_stages:
            if step >= int(st["step"]):
                val = float(st["max_slew_rad"])
                if "lpf_alpha" in st:
                    alpha_val = float(st["lpf_alpha"])
        j_act = env.action_manager.get_term("joint_pos")
        if hasattr(j_act, "max_slew_rad"):
            j_act.max_slew_rad = val
        if alpha_val is not None and hasattr(j_act, "lpf_alpha"):
            j_act.lpf_alpha = float(alpha_val)
        return val

    def terrain_levels_v7(env: ManagerBasedRlEnv, env_ids: torch.Tensor) -> torch.Tensor:
        """Auto-advancing slope curriculum: boot cleanly in-phase on 0-1 deg, then climb smoothly to +/-9 deg pitch & +/-7 deg roll!"""
        terrain = env.scene.terrain
        if terrain is None or terrain.cfg.terrain_generator is None or len(env_ids) == 0:
            return torch.tensor(0.0, device=env.device)
        ep_len = env.episode_length_buf[env_ids]
        not_fell = ~env.termination_manager.terminated[env_ids]
        move_up = not_fell | (ep_len >= 120)
        move_down = (~not_fell) & (ep_len < 50)
        terrain.update_env_origins(env_ids, move_up, move_down)
        return torch.mean(terrain.terrain_levels.float())

    def rew_upright_icp_margin(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Progress-gated upright stability margin on slopes (zero free statue reward when refusing to walk!)."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        g_b = env.scene["robot"].data.projected_gravity_b
        g_ref = cmd.grav_bank[cmd.env_frame]
        err_xy = torch.sum((g_b[:, :2] - g_ref[:, :2]) ** 2, dim=-1)
        base = torch.exp(-err_xy / (0.14 * 0.14))
        v_ref = cmd.rvel_bank[cmd.env_frame, :2]
        v_ref_mag = torch.linalg.vector_norm(v_ref, dim=-1)
        v_curr = env.scene["robot"].data.root_link_lin_vel_b[:, :2]
        v_along = torch.sum(v_curr * v_ref, dim=-1) / torch.clamp(v_ref_mag, min=1e-4)
        mov_gate = torch.where(
            v_ref_mag > 0.05,
            torch.clamp(v_along / torch.clamp(v_ref_mag, min=0.05), 0.10, 1.0),
            torch.ones_like(v_ref_mag),
        )
        return base * mov_gate

    def rew_swing_foot_clearance(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Terrain-relative exact reference parabola swing clearance with non-vanishing liftoff gradient (NO stomping bias!)."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        upright = (env.scene["robot"].data.projected_gravity_b[:, 2] < -0.75).float()
        site_z = cmd._local_foot_height_2()
        not_in_contact = (~cmd._feet_in_contact_2()).float()
        idx1 = torch.minimum(cmd.env_frame + 1, cmd.env_clip_end)
        ref_z = torch.maximum(cmd.foot_z_bank[cmd.env_frame], cmd.foot_z_bank[idx1])
        is_sw = ((cmd.contact_bank[cmd.env_frame] < 0.5) | (cmd.contact_bank[idx1] < 0.5)).float()
        tgt_z = torch.clamp(ref_z, min=SWING_TARGET_MIN_M, max=0.038)
        # Non-vanishing linear liftoff ramp (0 mm -> tgt_z) + symmetric peak + threshold clearance, capped against stomping!
        r_ramp = torch.clamp(site_z / torch.clamp(tgt_z, min=0.015), 0.0, 1.0)
        r_peak = torch.exp(-(((site_z - tgt_z) / 0.008) ** 2))
        r_clear = torch.sigmoid((site_z - (SWING_Z_THRESH_M + 0.002)) / 0.0022)
        over_z = torch.clamp(site_z - (tgt_z + SWING_CLEARANCE_MARGIN_M), min=0.0)
        cap_decay = torch.exp(-((over_z / 0.007) ** 2))
        return upright * torch.sum(
            is_sw * cap_decay * (0.20 * not_in_contact + 0.35 * r_ramp + 0.25 * r_peak + 0.20 * r_clear), dim=-1
        )

    def rew_swing_phase_f1_shaping(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Terrain-relative zero-conflict swing F1 shaping with crisp symmetric over-lift suppression."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        site_z = cmd._local_foot_height_2()
        in_contact = cmd._feet_in_contact_2().float()
        idx1 = torch.minimum(cmd.env_frame + 1, cmd.env_clip_end)
        idx_prev = torch.maximum(cmd.env_frame - 1, cmd.clip_starts[cmd.env_clip])
        ref_z = cmd.foot_z_bank[cmd.env_frame]
        tgt_z = torch.clamp(ref_z, min=SWING_TARGET_MIN_M, max=0.038)
        is_sw = (cmd.contact_bank[cmd.env_frame] < 0.5).float()
        strict_st = (
            (cmd.contact_bank[cmd.env_frame] > 0.5)
            & (cmd.contact_bank[idx1] > 0.5)
            & (cmd.contact_bank[idx_prev] > 0.5)
        ).float()
        fn_drag = is_sw * (0.30 * in_contact + 0.70 * torch.clamp((0.025 - site_z) / 0.025, 0.0, 1.0))
        fp_hover = 0.75 * strict_st * (0.40 * (1.0 - in_contact) + 0.60 * torch.clamp((site_z - 0.014) / 0.012, 0.0, 1.0))
        over_lift = 0.90 * torch.clamp((site_z - (tgt_z + SWING_CLEARANCE_MARGIN_M)) / 0.010, 0.0, 2.5)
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

    def rew_track_foot_height_strict(env: ManagerBasedRlEnv, std: float = 0.0075) -> torch.Tensor:
        """Terrain-relative distortion-free exact foot-height parabola tracking (3x weighted on rising/swing arcs!)."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        site_z = cmd._local_foot_height_2()
        ref_z = cmd.foot_z_bank[cmd.env_frame]
        rising_or_sw = (ref_z > 0.006) | (cmd.contact_bank[cmd.env_frame] < 0.5)
        w = 1.0 + 2.0 * rising_or_sw.float()
        return torch.exp(-torch.mean(w * ((site_z - ref_z) ** 2), dim=-1) / (std * std))

    def rew_track_leg_joints_peak(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Strictly-positive 3-scale leg tracking (tight 0.10/0.22/0.50 rad scales locking in-phase legs <= 9.5 deg!)."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        q_curr = cmd._encoder_qpos_15(biased=False)[:, cmd.act14_in_15]
        q_ref = cmd.qpos_bank[cmd.env_frame, 7:21]
        err_sq = torch.mean((q_curr[:, LEG_INDICES] - q_ref[:, LEG_INDICES]) ** 2, dim=-1)
        return (
            0.45 * torch.exp(-err_sq / (0.10 * 0.10))
            + 0.35 * torch.exp(-err_sq / (0.22 * 0.22))
            + 0.20 * torch.exp(-err_sq / (0.50 * 0.50))
        )

    def rew_track_head_joints_peak(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Strictly-positive 3-scale head/neck tracking preventing droop without negative suicide tax."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        q_curr = cmd._encoder_qpos_15(biased=False)[:, cmd.act14_in_15]
        q_ref = cmd.qpos_bank[cmd.env_frame, 7:21]
        err_sq = torch.mean((q_curr[:, HEAD_SLICE] - q_ref[:, HEAD_SLICE]) ** 2, dim=-1)
        return (
            0.45 * torch.exp(-err_sq / (0.12 * 0.12))
            + 0.35 * torch.exp(-err_sq / (0.28 * 0.28))
            + 0.20 * torch.exp(-err_sq / (0.60 * 0.60))
        )

    def rew_leg_l1_penalty(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Pure L1 linear leg error cost (never-vanishing gradient pulling 19 deg leg RMSE straight below 10 deg!)."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        q_curr = cmd._encoder_qpos_15(biased=False)[:, cmd.act14_in_15]
        q_ref = cmd.qpos_bank[cmd.env_frame, 7:21]
        return torch.mean(torch.abs(q_curr[:, LEG_INDICES] - q_ref[:, LEG_INDICES]), dim=-1)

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

    def rew_fallen_or_drift_penalty(env: ManagerBasedRlEnv) -> torch.Tensor:
        """ETH legged_gym termination penalty: returns 1.0 on fallen_or_drift (0.0 on clip_finished/time_out)."""
        return term_fallen_or_root_drift(env).float()

    def obs_proprio_history_v7(env: ManagerBasedRlEnv) -> torch.Tensor:
        """Strictly read-only idempotent accessor for noisy+delayed actor proprioception history (supports true 126-D H-1 ablation)."""
        cmd: MotionBankCommandV7Universal = env.command_manager.get_term("mocap")  # type: ignore[assignment]
        if cmd.true_stateless_126:
            return cmd.history.buf[:, -1, :]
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
        foot_height_scan_cfg = TerrainHeightSensorCfg(
            name="foot_height_scan",
            frame=tuple(ObjRef(type="site", name=s, entity="robot") for s in ("left_foot", "right_foot")),
            pattern=RingPatternCfg.single_ring(radius=0.04, num_samples=2),
            ray_alignment="yaw",
            max_distance=1.0,
            exclude_parent_body=True,
            include_geom_groups=(0,),
            debug_vis=False,
        )
        cfg = make_velocity_env_cfg()
        cfg.episode_length_s = 10.0
        cfg.scene.sensors = (feet_ground_cfg, self_collision_cfg, foot_height_scan_cfg)
        if play:
            cfg.scene.terrain.terrain_type = "plane"
            cfg.scene.terrain.terrain_generator = None
        else:
            cfg.scene.terrain.terrain_type = "generator"
            cfg.scene.terrain.terrain_generator = deepcopy(MICRODUCK_V7_SLOPE_TERRAINS_CFG)
            cfg.scene.terrain.max_init_terrain_level = None
            # Keep standard rigid MuJoCo [0.02, 1.0] ground stiffness (exact 1:1 parity with MicroduckPlant!)
            cfg.sim.nconmax = 200
            cfg.sim.mujoco.iterations = 30
            cfg.sim.mujoco.ls_iterations = 50
        cfg.viewer.body_name = "trunk_base"

        base_action = cfg.actions["joint_pos"]
        assert isinstance(base_action, JointPositionActionCfg)
        cfg.actions["joint_pos"] = SlewCappedJointPositionActionCfg(
            entity_name=base_action.entity_name,
            actuator_names=(r"^(?!passive_).*",),
            scale=1.0,
            use_default_offset=True,
            max_slew_rad=SLEW_TANH_MAX_V7,
            lpf_alpha=LPF_ALPHA_V7,
            residual_scale=RESIDUAL_SCALE_V7,
        )

        stateless_ablation = os.environ.get("V7_STATELESS_ABLATION", "0").strip() == "1"
        true_stateless_126 = os.environ.get("V7_TRUE_STATELESS_126", "0").strip() == "1"
        cfg.commands = {
            "mocap": MotionBankCommandV7UniversalCfg(
                bank_npz_path=npz,
                enable_obs_noise=not play,
                max_imu_misalign_deg=0.0 if play else 5.0,
                stateless_ablation=stateless_ablation,
                true_stateless_126=true_stateless_126,
                closed_loop_yaw_gain=CLOSED_LOOP_YAW_GAIN_V7,
                slope_ramp_steps=max(1, int(max_iterations * 0.20)) * NUM_STEPS_PER_ENV,
            )
        }
        # Per-channel sensor noise, IMU misalignment, gyro bias, and lag are injected causally ONCE at push time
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
            "track_root_lin_vel": RewardTermCfg(func=rew_track_root_lin_vel, weight=26.0),
            "root_travel_progress": RewardTermCfg(func=rew_root_travel_progress, weight=25.0),
            "feet_net_progress": RewardTermCfg(func=rew_feet_net_progress, weight=24.0),
            "feet_air_time_loco": RewardTermCfg(func=rew_feet_air_time_loco, weight=9.0),
            "track_root_pos_anchor": RewardTermCfg(func=rew_track_root_pos_anchor, weight=3.5),
            "track_root_ang_vel": RewardTermCfg(func=rew_track_root_ang_vel, weight=8.0),
            "track_root_yaw_align": RewardTermCfg(func=rew_track_root_yaw_align, weight=26.0),
            "swing_foot_clearance": RewardTermCfg(func=rew_swing_foot_clearance, weight=44.0),
            "swing_phase_f1_shaping": RewardTermCfg(func=rew_swing_phase_f1_shaping, weight=-2.2),
            "track_foot_height_strict": RewardTermCfg(func=rew_track_foot_height_strict, weight=12.0),
            "track_leg_joints_peak": RewardTermCfg(func=rew_track_leg_joints_peak, weight=36.0),
            "track_head_joints_peak": RewardTermCfg(func=rew_track_head_joints_peak, weight=11.0),
            "track_mouth_joint": RewardTermCfg(func=rew_track_mouth_joint, weight=1.5),
            "track_joint_vel": RewardTermCfg(func=rew_track_joint_vel, weight=2.0),
            "track_projected_gravity": RewardTermCfg(func=rew_track_projected_gravity, weight=5.5),
            "upright_icp_margin": RewardTermCfg(func=rew_upright_icp_margin, weight=6.5),
            "fallen_or_drift_penalty": RewardTermCfg(func=rew_fallen_or_drift_penalty, weight=-250.0),
            "stance_foot_slip": RewardTermCfg(func=rew_stance_foot_slip, weight=-0.16),
            "joint_torque_margin": RewardTermCfg(func=rew_joint_torque_limit_margin, weight=-0.65),
            "action_rate_l2": RewardTermCfg(func=rew_applied_action_rate_l2, weight=-0.35),
            "action_accel_l2": RewardTermCfg(func=rew_action_accel_l2, weight=-0.60),
            "action_slew_excess": RewardTermCfg(func=rew_action_slew_excess, weight=-0.30),
            "torque_rate_l2": RewardTermCfg(func=rew_torque_rate_l2, weight=-0.08),
            "mech_power_cot": RewardTermCfg(func=rew_mech_power_cot, weight=-0.14),
            "dof_pos_limits": RewardTermCfg(func=mdp.joint_pos_limits, weight=-1.2),
            "self_collisions": RewardTermCfg(
                func=mdp.self_collision_cost, weight=-1.5, params={"sensor_name": "self_collision"}
            ),
            "body_ang_vel": RewardTermCfg(
                func=mdp.body_angular_velocity_penalty,
                weight=-0.03,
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
                    "ranges": (0.35, 1.45),
                },
            ),
            "randomize_com": EventTermCfg(
                func=dr.body_ipos,
                mode="reset",
                params={"asset_cfg": SceneEntityCfg("robot", body_names=("trunk_base",)), "operation": "add", "ranges": (-0.012, 0.012)},
            ),
            "randomize_head_com": EventTermCfg(
                func=dr.body_ipos,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg("robot", body_names=("cable_guide", "neck_pitch", "yaw_bearing_surface", "bottom_head_shell", "jaw")),
                    "operation": "add",
                    "ranges": (-0.005, 0.005),
                },
            ),
            "randomize_bam_friction": EventTermCfg(
                func=microduck_mdp.randomize_bam_friction,
                mode="reset",
                params={"asset_cfg": SceneEntityCfg("robot"), "scale_range": (0.70, 1.30)},
            ),
            "randomize_motor_gains": EventTermCfg(
                func=microduck_mdp.randomize_delayed_actuator_gains,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg("robot"),
                    "operation": "scale",
                    "kp_range": (0.82, 1.18),
                    "kd_range": (0.80, 1.20),
                },
            ),
            "push_robot": EventTermCfg(
                func=push_by_adding_velocity_v7,
                mode="interval",
                interval_range_s=(2.8, 5.2),
                params={"velocity_range": {"x": (-0.10, 0.10), "y": (-0.10, 0.10)}},
            ),
        }
        if hasattr(dr, "joint_armature"):
            events_dict["randomize_armature"] = EventTermCfg(
                func=dr.joint_armature,
                mode="reset",
                params={
                    "asset_cfg": SceneEntityCfg("robot", joint_names=(r".*",)),
                    "operation": "scale",
                    "ranges": (0.88, 1.12),
                },
            )
        if hasattr(dr, "body_mass"):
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
        a1 = max(1, int(max_iterations * 0.30)) * NUM_STEPS_PER_ENV
        a2 = max(2, int(max_iterations * 0.65)) * NUM_STEPS_PER_ENV
        cfg.curriculum = {
            "slew_cap_ceiling": CurriculumTermCfg(
                func=slew_cap_curriculum_v7,
                params={
                    # Already inside hardware-safe envelope (0.214 rad/tick, LPF 0.66) from iter 0!
                    "slew_stages": [
                        {"step": 0, "max_slew_rad": SLEW_TANH_MAX_V7, "lpf_alpha": LPF_ALPHA_V7},
                    ],
                },
            ),
            "push_magnitude": CurriculumTermCfg(
                func=microduck_mdp.push_curriculum,
                params={
                    "event_name": "push_robot",
                    "push_stages": [
                        {"step": 0, "velocity_range": {"x": (-0.12, 0.12), "y": (-0.12, 0.12)}},
                        {"step": p1, "velocity_range": {"x": (-0.22, 0.22), "y": (-0.22, 0.22)}},
                        {"step": p2, "velocity_range": {"x": (-0.30, 0.30), "y": (-0.30, 0.30)}},
                    ],
                },
            ),
            "action_rate_weight": CurriculumTermCfg(
                func=microduck_mdp.reward_weight,
                params={
                    "reward_name": "action_rate_l2",
                    "weight_stages": [
                        {"step": 0, "weight": -0.35},
                        {"step": a1, "weight": -0.55},
                        {"step": a2, "weight": -0.75},
                    ],
                },
            ),
            "action_accel_weight": CurriculumTermCfg(
                func=microduck_mdp.reward_weight,
                params={
                    "reward_name": "action_accel_l2",
                    "weight_stages": [
                        {"step": 0, "weight": -0.60},
                        {"step": a1, "weight": -0.95},
                        {"step": a2, "weight": -1.30},
                    ],
                },
            ),
            "slew_excess_weight": CurriculumTermCfg(
                func=microduck_mdp.reward_weight,
                params={
                    "reward_name": "action_slew_excess",
                    "weight_stages": [
                        {"step": 0, "weight": -0.30},
                        {"step": a1, "weight": -0.45},
                        {"step": a2, "weight": -0.60},
                    ],
                },
            ),
            "torque_margin_weight": CurriculumTermCfg(
                func=microduck_mdp.reward_weight,
                params={
                    "reward_name": "joint_torque_margin",
                    "weight_stages": [
                        {"step": 0, "weight": -0.65},
                        {"step": a1, "weight": -1.00},
                        {"step": a2, "weight": -1.40},
                    ],
                },
            ),
            "mech_power_weight": CurriculumTermCfg(
                func=microduck_mdp.reward_weight,
                params={
                    "reward_name": "mech_power_cot",
                    "weight_stages": [
                        {"step": 0, "weight": -0.14},
                        {"step": a1, "weight": -0.20},
                        {"step": a2, "weight": -0.26},
                    ],
                },
            ),
        }
        # Clone backlash robot config with uniform ALL-15 1.0 A V4 current limit + 15-75 ms actuator delay DR!
        robot_cfg_v7 = deepcopy(MICRODUCK_WALK_BACKLASH_ROBOT_CFG)
        if getattr(robot_cfg_v7, "articulation", None) is not None and getattr(robot_cfg_v7.articulation, "actuators", None):
            for _act_cfg in robot_cfg_v7.articulation.actuators:
                if hasattr(_act_cfg, "per_joint_motors"):
                    _act_cfg.per_joint_motors = ((r"^(?!passive_).*", "xl330m288t-MG"),)
                if hasattr(_act_cfg, "delay_min_lag"):
                    _act_cfg.delay_min_lag = 3
                if hasattr(_act_cfg, "delay_max_lag"):
                    _act_cfg.delay_max_lag = 16
        cfg = make_backlash_variant(cfg, robot_cfg=robot_cfg_v7)
        return cfg

    def make_universal_duckmotion_v7_rl_cfg(
        max_iterations: int = 500,
        *,
        seed: int = 77,
        from_scratch: bool = True,
    ) -> RslRlOnPolicyRunnerCfg:
        init_std = 0.35 if from_scratch else 0.24
        lr_val = 8.0e-4 if from_scratch else 1.5e-4
        ent_val = 0.00030 if from_scratch else 0.00020
        h_dims = (1024, 768, 512)
        return RslRlOnPolicyRunnerCfg(
            seed=int(seed),
            num_steps_per_env=NUM_STEPS_PER_ENV,
            max_iterations=max_iterations,
            save_interval=250,
            experiment_name="universal_duckmotion_v7_pi_fast",
            run_name="v7_r41_spacetime_unified",
            logger="tensorboard",
            obs_groups={"actor": ("actor",), "critic": ("critic",)},
            actor=RslRlModelCfg(
                hidden_dims=h_dims,
                activation="elu",
                obs_normalization=True,
                distribution_cfg={"class_name": "GaussianDistribution", "init_std": init_std},
            ),
            critic=RslRlModelCfg(hidden_dims=h_dims, activation="elu", obs_normalization=True),
            algorithm=RslRlPpoAlgorithmCfg(
                value_loss_coef=1.0,
                use_clipped_value_loss=True,
                clip_param=0.2,
                entropy_coef=ent_val,
                num_learning_epochs=5,
                num_mini_batches=4,
                learning_rate=lr_val,
                schedule="adaptive",
                gamma=0.99,
                lam=0.95,
                desired_kl=0.012,
                max_grad_norm=1.0,
            ),
        )
