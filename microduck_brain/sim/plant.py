"""Single Canonical 50 Hz MuJoCo BAM M6 Physics Plant for Pollen Microduck.

Unifies the simulator stack across 15-DOF `mouth-v1` (default) and 14-DOF legacy models:
  - Exact XL330 M6 Stribeck + quadratic load-dependent gearbox friction solved IMPLICITLY
    via MuJoCo's `dof_frictionloss` & `dof_damping` constraint solver (matching `ExactBamPlant`
    with backdriving sign asymmetry and zero explicit Coulomb limit-cycle jitter)
  - Real electrical bus voltage sag (`V_bus = clip(V_oc - I_discharge * R_int, V_min, V_oc)`)
    counting motoring discharge current cleanly (not regenerative braking)
  - True physical output-side gear backlash free-play between motor shaft and output link
  - Configurable `0..3` control-step transport latency FIFO queue
  - Floor-only foot contact force filtering (prevents self-collision or mid-air ball hits
    from spoofing ground stance GRF)
  - Exact IMU-site specific force including lever-arm centripetal & Euler accelerations
  - Physically settled reset (`ncon > 0`, `|vz| < 0.005 m/s` at `t = 0`), deterministic
    `np.random.Generator` seeding, and ZERO silent fall teleportation
"""

from __future__ import annotations

from collections import deque
import copy
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Literal, Optional

import mujoco
import numpy as np

from microduck_brain.interfaces import SensorPacket
from microduck_brain.sim.exact_bam_plant import (
    BAM_STIFF_SOLIMP_FRICTION,
    BAM_STIFF_SOLREF_FRICTION,
    CONTROL_DT_S,
    PHYSICS_DT_S,
    STEPS_PER_CONTROL,
    XL330_M6_PARAMS,
)

ROOT = Path(__file__).resolve().parents[2]
MJCF_DIR = Path(__file__).resolve().parent / "mjcf"
XML_MOUTH_V1 = MJCF_DIR / "v2026_12" / "robot_allcollisions.xml"
XML_LEGACY_14 = MJCF_DIR / "microduck_walk.xml"

WORLD_DOWN = np.array([0.0, 0.0, -1.0], dtype=np.float64)
GRAVITY_MAG = 9.81

MOUTH_V1_JOINT_NAMES: tuple[str, ...] = (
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

LEGACY_14_JOINT_NAMES: tuple[str, ...] = (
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

# Canonical neutral standing pose matching Pollen Dec 2026 mouth-v1 policy metadata
DEFAULT_Q_MOUTH_V1 = np.array(
    [
        0.000, -0.087, -0.458, -0.005, 0.453,
        0.349, 0.349, 0.000, 0.000, 0.000,
        0.000, 0.087, 0.458, 0.005, -0.453,
    ],
    dtype=np.float64,
)

DEFAULT_Q_LEGACY_14 = np.array(
    [
        0.002, 0.053, -0.63, 1.368, -0.784,
        0.0, 0.0, 0.0, 0.0,
        -0.003, -0.065, 0.635, 1.379, -0.796,
    ],
    dtype=np.float64,
)


# Canonical XL330 hardware mechanical joint limits (rad) matching robot_allcollisions.xml
MOUTH_V1_Q_MIN = np.array(
    [
        -0.4363, -0.3840, -1.5708, -1.5708, -1.5708,
        -1.5708, -1.5708, -2.9671, -0.4363, -0.0873,
        -0.5236, -0.3840, -1.5708, -1.5708, -1.5708,
    ],
    dtype=np.float64,
)
MOUTH_V1_Q_MAX = np.array(
    [
        0.5236, 0.3840, 1.5708, 1.5708, 1.5708,
        1.0472, 1.5708, 2.9671, 0.4363, 0.5236,
        0.4363, 0.3840, 1.5708, 1.5708, 1.5708,
    ],
    dtype=np.float64,
)
# Metal-gear XL330-M288-T joints enforcing ROBOTIS V4 1.0 A supply current limit (matches Pollen microduck_constants.py)
METAL_GEAR_JOINT_NAMES: tuple[str, ...] = (
    "left_hip_pitch",
    "left_knee",
    "neck_pitch",
    "right_hip_pitch",
    "right_knee",
)


@dataclass
class DomainRandomizationConfig:
    """Comprehensive sim-to-real domain randomization & hardware perturbation profile."""

    friction_scale: float = 1.0
    kp_scale: float = 1.0
    viscous_scale: float = 1.0
    mass_scale: float = 1.0
    com_offset_xyz_m: tuple[float, float, float] = (0.0, 0.0, 0.0)
    backlash_deg: float = 0.0  # Total peak-to-peak gear free-play (deg), i.e. +/- (backlash_deg / 2) half-deadband
    latency_ticks: int = 1
    imu_latency_ticks: int = 0  # Causal IMU delay (0..2 control ticks)
    enforce_v4_current_limit: bool = True  # ROBOTIS V4 1.0 A supply-current limit on MG joints (or all 15 joints)
    metal_gear_current_limit_a: float = 1.0
    v4_current_limit_all_joints: bool = False  # If True, apply ROBOTIS V4 H-bridge supply-current limit to all 15 joints
    current_limit_a: Optional[float] = None  # Optional hard winding-current cap (A)
    battery_v_oc: float = 7.4
    battery_r_int: float = 0.14
    battery_quiescent_a: float = 0.35
    imu_roll_bias_rad: float = 0.0
    imu_pitch_bias_rad: float = 0.0
    imu_gyro_bias_rad_s: tuple[float, float, float] = (0.0, 0.0, 0.0)
    sensor_noise_scale: float = 0.0
    gyro_noise_rad_s: float = 0.04
    accel_noise_mps2: float = 0.12
    gravity_noise: float = 0.015
    qpos_noise_rad: float = 0.008
    qvel_noise_rad_s: float = 0.10
    floor_slope_pitch_rad: float = 0.0
    floor_slope_roll_rad: float = 0.0

    @classmethod
    def nominal(cls) -> DomainRandomizationConfig:
        return cls()

    @classmethod
    def draw_dr(
        cls,
        rng: np.random.Generator,
        *,
        intensity: float = 1.0,
        include_slope: bool = False,
    ) -> DomainRandomizationConfig:
        s = max(0.0, float(intensity))
        return cls(
            friction_scale=float(rng.uniform(max(0.25, 1.0 - 0.40 * s), 1.0 + 0.40 * s)),
            kp_scale=float(rng.uniform(max(0.55, 1.0 - 0.18 * s), 1.0 + 0.18 * s)),
            viscous_scale=float(rng.uniform(max(0.50, 1.0 - 0.25 * s), 1.0 + 0.25 * s)),
            mass_scale=float(rng.uniform(max(0.75, 1.0 - 0.15 * s), 1.0 + 0.15 * s)),
            com_offset_xyz_m=(
                float(rng.uniform(-0.012 * s, 0.012 * s)),
                float(rng.uniform(-0.010 * s, 0.010 * s)),
                float(rng.uniform(-0.008 * s, 0.008 * s)),
            ),
            backlash_deg=float(rng.uniform(0.0, 2.0 * s)),
            latency_ticks=int(rng.integers(0, max(1, int(round(2 * s)) + 1))),
            imu_latency_ticks=int(rng.integers(0, max(1, int(round(1 * s)) + 1))),
            enforce_v4_current_limit=True,
            metal_gear_current_limit_a=1.0,
            battery_v_oc=float(rng.uniform(max(6.7, 7.4 - 0.55 * s), min(8.4, 7.4 + 0.65 * s))),
            battery_r_int=float(rng.uniform(0.08, 0.14 + 0.12 * s)),
            imu_roll_bias_rad=math.radians(float(rng.uniform(-2.0 * s, 2.0 * s))),
            imu_pitch_bias_rad=math.radians(float(rng.uniform(-2.0 * s, 2.0 * s))),
            imu_gyro_bias_rad_s=tuple(float(x) for x in rng.uniform(-0.02 * s, 0.02 * s, size=3)),
            sensor_noise_scale=min(1.5, s),
            floor_slope_pitch_rad=math.radians(float(rng.uniform(-5.0 * s, 5.0 * s))) if include_slope else 0.0,
            floor_slope_roll_rad=math.radians(float(rng.uniform(-4.0 * s, 4.0 * s))) if include_slope else 0.0,
        )


def _euler_xyz_to_rotmat(roll: float, pitch: float, yaw: float = 0.0) -> np.ndarray:
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cy, sy = math.cos(yaw), math.sin(yaw)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return rz @ ry @ rx


def _imu_bias_rotmat(roll: float, pitch: float) -> np.ndarray:
    """Forward IMU mounting bias rotation `R_x(roll) @ R_y(pitch)`.

    Exact inverse of `HardwareCalibration.apply_to_gravity` (`R_y(-pitch) @ R_x(-roll)`)
    and C++ `HardwareCalibrationData::apply_imu_bias`.
    """
    cr, sr = math.cos(roll), math.sin(roll)
    cp, sp = math.cos(pitch), math.sin(pitch)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cr, -sr], [0.0, sr, cr]], dtype=np.float64)
    ry = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
    return rx @ ry


def _euler_rp_to_quat_wxyz(roll: float, pitch: float) -> np.ndarray:
    cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
    cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
    return np.array([cr * cp, sr * cp, cr * sp, -sr * sp], dtype=np.float64)


_BASE_SPEC_MODEL_CACHE: dict[tuple[str, bool], mujoco.MjModel] = {}


def _compile_base_model(variant: Literal["mouth_v1", "legacy_14"], include_soccer_arena: bool) -> mujoco.MjModel:
    key = (variant, include_soccer_arena)
    cached = _BASE_SPEC_MODEL_CACHE.get(key)
    if cached is not None:
        return copy.copy(cached)

    xml_path = XML_MOUTH_V1 if variant == "mouth_v1" else XML_LEGACY_14
    spec = mujoco.MjSpec.from_file(str(xml_path))
    spec.option.timestep = PHYSICS_DT_S
    spec.visual.global_.offwidth = 1280
    spec.visual.global_.offheight = 720

    # Ensure a physical ground plane exists (robot_allcollisions.xml is a robot-only MJCF)
    has_floor = any(
        int(g.type) == int(mujoco.mjtGeom.mjGEOM_PLANE)
        for g in spec.worldbody.geoms
    )
    if not has_floor:
        tex = spec.add_texture()
        tex.name = "canonical_floor_tex"
        tex.type = mujoco.mjtTexture.mjTEXTURE_2D
        tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
        tex.rgb1 = [0.22, 0.25, 0.30]
        tex.rgb2 = [0.28, 0.31, 0.36]
        tex.width = 512
        tex.height = 512
        mat = spec.add_material()
        mat.name = "canonical_floor_mat"
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "canonical_floor_tex"
        mat.texrepeat = [12.0, 12.0]
        mat.reflectance = 0.08
        fg = spec.worldbody.add_geom()
        fg.name = "floor"
        fg.type = mujoco.mjtGeom.mjGEOM_PLANE
        fg.size = [10.0, 10.0, 0.1]
        fg.material = "canonical_floor_mat"
        fg.friction = [0.90, 0.005, 0.0001]
        fg.condim = 4
        fg.contype = 1
        fg.conaffinity = 1
        light = spec.worldbody.add_light()
        light.pos = [0.0, 0.0, 3.0]
        light.dir = [0.0, 0.0, -1.0]
        light.diffuse = [0.75, 0.75, 0.75]

    # Convert all actuated joints to torque motors governed by implicit XL330 M6 BAM physics
    max_torque_bound = 8.4 * XL330_M6_PARAMS["kt"] / XL330_M6_PARAMS["R"]
    for act in spec.actuators:
        tgt = act.target
        tgt_name = tgt.name if hasattr(tgt, "name") else str(tgt)
        if tgt_name.startswith("passive_"):
            continue
        act.set_to_motor()
        act.forcelimited = True
        act.forcerange = (-max_torque_bound, max_torque_bound)
        act.ctrllimited = False
        act.gear = [1.0, 0.0, 0.0, 0.0, 0.0, 0.0]
        for joint in spec.joints:
            if joint.name == tgt_name:
                joint.damping = np.zeros((3, 1))
                joint.frictionloss = 0.0
                joint.solref_friction = BAM_STIFF_SOLREF_FRICTION
                joint.solimp_friction = BAM_STIFF_SOLIMP_FRICTION
                break

    if include_soccer_arena:
        ball_body = spec.worldbody.add_body()
        ball_body.name = "red_ball"
        ball_body.pos = [0.55, 0.0, 0.042]
        bfj = ball_body.add_freejoint()
        bfj.name = "red_ball_freejoint"
        bg = ball_body.add_geom()
        bg.name = "red_ball_geom"
        bg.type = mujoco.mjtGeom.mjGEOM_SPHERE
        bg.size = [0.042, 0.0, 0.0]
        bg.mass = 0.045
        bg.rgba = [0.90, 0.16, 0.14, 1.0]
        bg.friction = [0.45, 0.004, 0.001]

        for post_name, py in (("goal_post_left", 0.28), ("goal_post_right", -0.28)):
            pg = spec.worldbody.add_geom()
            pg.name = post_name
            pg.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            pg.pos = [1.25, py, 0.16]
            pg.size = [0.025, 0.16, 0.0]
            pg.rgba = [0.95, 0.95, 0.95, 1.0]

    model = spec.compile()
    _BASE_SPEC_MODEL_CACHE[key] = copy.copy(model)
    return model


class MicroduckPlant:
    """Canonical 50 Hz MuJoCo BAM M6 simulator for Microduck research, RL, and SysID."""

    def __init__(
        self,
        *,
        robot_variant: Literal["mouth_v1", "legacy_14"] = "mouth_v1",
        dr_config: Optional[DomainRandomizationConfig] = None,
        seed: int = 0,
        include_soccer_arena: bool = False,
        spawn_height_m: Optional[float] = None,
    ) -> None:
        self.robot_variant: Literal["mouth_v1", "legacy_14"] = robot_variant
        self.include_soccer_arena = bool(include_soccer_arena)
        self.joint_names: tuple[str, ...] = (
            MOUTH_V1_JOINT_NAMES if robot_variant == "mouth_v1" else LEGACY_14_JOINT_NAMES
        )
        self.n_dof: int = len(self.joint_names)
        self.default_qpos: np.ndarray = (
            DEFAULT_Q_MOUTH_V1.copy() if robot_variant == "mouth_v1" else DEFAULT_Q_LEGACY_14.copy()
        )
        # Nominal settled trunk height: ~0.118 m for mouth-v1, ~0.145 m for legacy 14-DOF
        self.spawn_height_m = float(
            spawn_height_m if spawn_height_m is not None else (0.118 if robot_variant == "mouth_v1" else 0.145)
        )

        self.model: mujoco.MjModel = _compile_base_model(robot_variant, include_soccer_arena)
        self.data: mujoco.MjData = mujoco.MjData(self.model)
        self._nominal_body_mass = self.model.body_mass.copy()
        self._nominal_body_inertia = self.model.body_inertia.copy()
        self._nominal_body_ipos = self.model.body_ipos.copy()
        self._nominal_geom_friction = self.model.geom_friction.copy()
        self._nominal_geom_quat = self.model.geom_quat.copy()

        # Resolve canonical IDs
        self.trunk_body_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "trunk_base")
        self.trunk_jnt_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "trunk_base_freejoint")
        self.trunk_qadr = int(self.model.jnt_qposadr[self.trunk_jnt_id])
        self.trunk_dadr = int(self.model.jnt_dofadr[self.trunk_jnt_id])

        self.jnt_ids = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, jn) for jn in self.joint_names],
            dtype=np.int32,
        )
        self.qadr = np.array([int(self.model.jnt_qposadr[j]) for j in self.jnt_ids], dtype=np.int32)
        self.dadr = np.array([int(self.model.jnt_dofadr[j]) for j in self.jnt_ids], dtype=np.int32)
        self.act_ids = np.array(
            [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_ACTUATOR, jn) for jn in self.joint_names],
            dtype=np.int32,
        )
        self._friction_dof_type = int(mujoco.mjtConstraint.mjCNSTR_FRICTION_DOF)
        self._dof_lookup = np.full(int(self.model.nv), -1, dtype=np.int32)
        self._dof_lookup[self.dadr] = np.arange(self.n_dof, dtype=np.int32)

        self.left_foot_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "left_foot_collision")
        self.right_foot_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "right_foot_collision")
        self.left_foot_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
        self.right_foot_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
        self.imu_site_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_SITE, "imu")
        self.floor_geom_id = mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_GEOM, "floor")
        if self.floor_geom_id < 0:
            for gid in range(self.model.ngeom):
                if int(self.model.geom_type[gid]) == int(mujoco.mjtGeom.mjGEOM_PLANE):
                    self.floor_geom_id = gid
                    break
        if self.floor_geom_id >= 0:
            self._flat_floor_sameframe = int(self.model.geom_sameframe[self.floor_geom_id])

        self.ball_body_id = (
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, "red_ball") if include_soccer_arena else -1
        )
        self.ball_jnt_id = (
            mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_JOINT, "red_ball_freejoint")
            if include_soccer_arena
            else -1
        )
        self.ball_qadr = int(self.model.jnt_qposadr[self.ball_jnt_id]) if self.ball_jnt_id >= 0 else -1

        self.p = dict(XL330_M6_PARAMS)
        self.dr = dr_config or DomainRandomizationConfig.nominal()
        self.rng = np.random.default_rng(seed)

        # Dynamic plant state
        self.sim_time_s: float = 0.0
        self.step_count: int = 0
        self.battery_v: float = self.dr.battery_v_oc
        self.battery_current_a: float = self.dr.battery_quiescent_a
        self.last_torques_nm = np.zeros(self.n_dof, dtype=np.float64)
        self.last_action = np.zeros(self.n_dof, dtype=np.float64)
        self.last_substep_grf_impulse_ns: tuple[float, float] = (0.0, 0.0)
        self._prev_qvel = np.zeros(self.n_dof, dtype=np.float64)
        self._gear_center_q = self.default_qpos.copy()
        self._gear_motor_vel = np.zeros(self.n_dof, dtype=np.float64)
        self._mg_joint_mask = np.array(
            [jn in METAL_GEAR_JOINT_NAMES for jn in self.joint_names],
            dtype=bool,
        )
        self._cmd_queue: deque[np.ndarray] = deque()
        self._imu_queue: deque[tuple[np.ndarray, np.ndarray, np.ndarray]] = deque()
        self._renderer: Optional[mujoco.Renderer] = None

        self.apply_domain_randomization(self.dr)
        self.reset(seed=seed)

    def apply_domain_randomization(self, dr: DomainRandomizationConfig) -> None:
        """Apply physical domain randomization parameters cleanly onto `MjModel`."""
        roll, pitch = dr.floor_slope_roll_rad, dr.floor_slope_pitch_rad
        if not (math.isfinite(roll) and math.isfinite(pitch)):
            raise ValueError("Floor angles must be finite")
        if self.floor_geom_id < 0 and (roll or pitch):
            raise RuntimeError("Cannot apply a slope without a floor")
        self.dr = dr
        self.model.body_mass[:] = self._nominal_body_mass * dr.mass_scale
        self.model.body_inertia[:] = self._nominal_body_inertia * dr.mass_scale
        self.model.body_ipos[:] = self._nominal_body_ipos
        self.model.body_ipos[self.trunk_body_id] += np.asarray(dr.com_offset_xyz_m, dtype=np.float64)

        self.model.geom_friction[:] = self._nominal_geom_friction
        for gid in (self.left_foot_geom_id, self.right_foot_geom_id):
            if gid >= 0:
                self.model.geom_friction[gid, 0] = self._nominal_geom_friction[gid, 0] * dr.friction_scale
                self.model.geom_condim[gid] = 4
        if self.floor_geom_id >= 0:
            self.model.geom_friction[self.floor_geom_id, 0] = (
                self._nominal_geom_friction[self.floor_geom_id, 0] * dr.friction_scale
            )
            self.model.geom_condim[self.floor_geom_id] = 4
            self.model.geom_quat[self.floor_geom_id] = _euler_rp_to_quat_wxyz(
                roll, pitch
            )
            # MuJoCo 3.10 retains the compiled world-frame shortcut across
            # mj_setConst. A tilted plane must use its own rotation.
            self.model.geom_sameframe[self.floor_geom_id] = (
                mujoco.mjtSameFrame.mjSAMEFRAME_NONE if roll or pitch else self._flat_floor_sameframe
            )

        self.p = dict(XL330_M6_PARAMS)
        self.p["kp_fw"] = XL330_M6_PARAMS["kp_fw"] * dr.kp_scale
        self.p["friction_viscous"] = XL330_M6_PARAMS["friction_viscous"] * dr.viscous_scale
        self.p["vin"] = dr.battery_v_oc

        self.model.dof_armature[self.dadr] = self.p["armature"]
        self.model.dof_damping[self.dadr] = self.p["friction_viscous"]
        self.model.dof_frictionloss[self.dadr] = self.p["friction_base"]
        # Recompute MuJoCo precomputed static kinematics/mass constants (world floor geom_quat, body_mass, body_ipos!)
        mujoco.mj_setConst(self.model, self.data)

    def get_floor_height_at(self, x: float, y: float) -> float:
        """Compute exact world-Z height of the floor plane at `(x, y)` from `floor_geom_id` normal."""
        if self.floor_geom_id < 0:
            return 0.0
        p0 = self.data.geom_xpos[self.floor_geom_id]
        n = self.data.geom_xmat[self.floor_geom_id].reshape(3, 3)[:, 2]
        nz = float(n[2])
        if abs(nz) < 1e-6:
            return float(p0[2])
        return float(p0[2] - (float(n[0]) * (x - float(p0[0])) + float(n[1]) * (y - float(p0[1]))) / nz)

    def reset(
        self,
        *,
        seed: Optional[int] = None,
        dr_config: Optional[DomainRandomizationConfig] = None,
        init_qpos: Optional[np.ndarray] = None,
        init_xy: tuple[float, float] = (0.0, 0.0),
        init_yaw_rad: float = 0.0,
        ball_xy: Optional[tuple[float, float]] = None,
        settle_steps: int = 320,
    ) -> SensorPacket:
        """Deterministically reset plant state and physically settle feet onto the ground plane."""
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        if dr_config is not None:
            self.apply_domain_randomization(dr_config)

        mujoco.mj_resetData(self.model, self.data)
        q0 = self.default_qpos.copy() if init_qpos is None else np.asarray(init_qpos, dtype=np.float64).copy()
        q_init = q0.copy()

        self.data.qpos[self.trunk_qadr : self.trunk_qadr + 3] = [init_xy[0], init_xy[1], self.spawn_height_m]
        cy, sy = math.cos(init_yaw_rad * 0.5), math.sin(init_yaw_rad * 0.5)
        self.data.qpos[self.trunk_qadr + 3 : self.trunk_qadr + 7] = [cy, 0.0, 0.0, sy]
        self.data.qpos[self.qadr] = q_init
        self.data.qvel[:] = 0.0

        if self.ball_qadr >= 0:
            bx, by = ball_xy if ball_xy is not None else (0.55, 0.0)
            self.data.qpos[self.ball_qadr : self.ball_qadr + 3] = [bx, by, 0.042]
            self.data.qpos[self.ball_qadr + 3 : self.ball_qadr + 7] = [1.0, 0.0, 0.0, 0.0]

        mujoco.mj_forward(self.model, self.data)
        if self.floor_geom_id >= 0:
            roll, pitch = self.dr.floor_slope_roll_rad, self.dr.floor_slope_pitch_rad
            expected = (math.sin(pitch) * math.cos(roll), -math.sin(roll), math.cos(pitch) * math.cos(roll))
            normal = self.data.geom_xmat[self.floor_geom_id].reshape(3, 3)[:, 2]
            if not np.allclose(normal, expected, rtol=0, atol=1e-9):
                raise RuntimeError(
                    f"MuJoCo {mujoco.__version__} floor normal mismatch after reset: "
                    f"expected {expected}, measured {normal.tolist()}"
                )
        # Adapt initial foot orientation to match sloped floor in the robot's yaw heading
        pitch_loc = 0.0
        roll_loc = 0.0
        if init_qpos is None and self.robot_variant == "mouth_v1" and self.floor_geom_id >= 0:
            n_w = self.data.geom_xmat[self.floor_geom_id].reshape(3, 3)[:, 2].copy()
            if n_w[2] < 0.0:
                n_w = -n_w
            cy_w, sy_w = math.cos(init_yaw_rad), math.sin(init_yaw_rad)
            nx_loc = cy_w * float(n_w[0]) + sy_w * float(n_w[1])
            ny_loc = -sy_w * float(n_w[0]) + cy_w * float(n_w[1])
            pitch_loc = math.asin(max(-0.5, min(0.5, nx_loc)))
            roll_loc = math.asin(max(-0.5, min(0.5, -ny_loc)))
            if abs(pitch_loc) > 1e-6 or abs(roll_loc) > 1e-6:
                q_init[4] += pitch_loc
                q_init[14] -= pitch_loc
                q_init[1] += roll_loc
                q_init[11] += roll_loc
                self.data.qpos[self.qadr] = q_init
                mujoco.mj_forward(self.model, self.data)

        if self.ball_qadr >= 0:
            bx, by = ball_xy if ball_xy is not None else (0.55, 0.0)
            self.data.qpos[self.ball_qadr + 2] = self.get_floor_height_at(bx, by) + 0.042

        # Snap trunk z so the lowest foot site sits flush on the (possibly sloped) floor plane
        if self.left_foot_site_id >= 0 and self.right_foot_site_id >= 0:
            lf_p = self.data.site_xpos[self.left_foot_site_id]
            rf_p = self.data.site_xpos[self.right_foot_site_id]
            gap_l = float(lf_p[2]) - self.get_floor_height_at(float(lf_p[0]), float(lf_p[1]))
            gap_r = float(rf_p[2]) - self.get_floor_height_at(float(rf_p[0]), float(rf_p[1]))
            min_gap = min(gap_l, gap_r)
            if abs(min_gap) > 1e-4:
                self.data.qpos[self.trunk_qadr + 2] -= min_gap
        mujoco.mj_forward(self.model, self.data)

        self._cmd_queue.clear()
        for _ in range(max(0, int(self.dr.latency_ticks)) + 1):
            self._cmd_queue.append(q0.copy())
        self._imu_queue.clear()

        self.battery_v = float(self.dr.battery_v_oc)
        self.battery_current_a = float(self.dr.battery_quiescent_a)
        self.last_torques_nm = np.zeros(self.n_dof, dtype=np.float64)
        self.last_action = np.zeros(self.n_dof, dtype=np.float64)
        self.last_substep_grf_impulse_ns = (0.0, 0.0)
        self._prev_qvel = np.zeros(self.n_dof, dtype=np.float64)
        self._gear_center_q = q_init.copy()
        self._gear_motor_vel = np.zeros(self.n_dof, dtype=np.float64)
        self.sim_time_s = 0.0
        self.step_count = 0

        robot_mass_kg = float(np.sum(self.model.body_mass))
        if self.ball_body_id >= 0:
            robot_mass_kg -= float(self.model.body_mass[self.ball_body_id])
        mg = robot_mass_kg * GRAVITY_MAG

        n_settle = max(0, int(settle_steps))
        if n_settle > 0 and init_qpos is None and self.robot_variant == "mouth_v1":
            # Two-phase critically damped equilibrium settle:
            # Phase 1: gentle gravity-aligned & L/R GRF trim to equalize left/right soles
            # Phase 2: hold settled trim with static joint friction & damping until |GRF-mg|<=5% and max|qvel|<1e-3
            phase1_steps = min(60, max(10, n_settle // 4))
            u_pitch_i = pitch_loc
            u_roll_i = -0.0045 + roll_loc
            qt_fixed = q_init.copy()
            self.model.dof_armature[self.dadr] = self.p["armature"]
            self.model.dof_damping[self.trunk_dadr : self.trunk_dadr + 3] = 4.0
            self.model.dof_damping[self.trunk_dadr + 3 : self.trunk_dadr + 6] = 0.25
            self.model.dof_damping[self.dadr] = 0.08
            for st in range(n_settle):
                if st < phase1_steps:
                    qt = q0.copy()
                    rot = self.data.xmat[self.trunk_body_id].reshape(3, 3)
                    gb = rot.T @ WORLD_DOWN
                    roll = math.atan2(float(gb[1]), float(-gb[2]))
                    pitch = math.atan2(float(-gb[0]), math.hypot(float(gb[1]), float(gb[2])))
                    lf_tmp, rf_tmp = self.get_foot_normal_forces()
                    lr_err = (lf_tmp - rf_tmp) / max(1.0, mg)
                    u_pitch_i = float(np.clip(u_pitch_i - 0.006 * pitch, -0.25, 0.25))
                    u_roll_i = float(np.clip(u_roll_i - 0.006 * roll - 0.004 * lr_err, -0.20, 0.20))
                    qt[4] += u_pitch_i
                    qt[14] -= u_pitch_i
                    qt[1] += u_roll_i
                    qt[11] += u_roll_i
                    qt_fixed = qt.copy()
                    self.model.dof_frictionloss[self.dadr] = 0.0
                else:
                    qt = qt_fixed
                    self.model.dof_frictionloss[self.dadr] = 0.045
                q_j = self.data.qpos[self.qadr]
                self.data.ctrl[self.act_ids] = np.clip(14.0 * (qt - q_j), -1.0, 1.0)
                mujoco.mj_step(self.model, self.data)
                lf_n, rf_n = self.get_foot_normal_forces()
                max_qv = float(np.max(np.abs(self.data.qvel)))
                grf_err = abs((lf_n + rf_n) - mg) / max(1e-6, mg)
                if st >= phase1_steps and lf_n > 1.0 and rf_n > 1.0 and grf_err <= 0.05 and max_qv < 1e-3:
                    break
            self.model.dof_damping[self.trunk_dadr : self.trunk_dadr + 6] = 0.0
            self.model.dof_damping[self.dadr] = self.p["friction_viscous"]
            self.model.dof_frictionloss[self.dadr] = self.p["friction_base"]
        else:
            q_settle = q0.copy()
            if init_qpos is None and self.n_dof >= 15:
                q_settle[4] += 0.035
                q_settle[14] -= 0.035
            for _ in range(min(n_settle, 24)):
                self._step_bam_substep(q_settle)
                lf_n, rf_n = self.get_foot_normal_forces()
                max_qv = float(np.max(np.abs(self.data.qvel)))
                grf_err = abs((lf_n + rf_n) - mg) / max(1e-6, mg)
                if lf_n > 1.0 and rf_n > 1.0 and grf_err <= 0.05 and max_qv < 1e-3:
                    break

        self.data.qvel[self.trunk_dadr : self.trunk_dadr + 6] = 0.0
        self.data.qvel[self.dadr] = 0.0
        self._prev_qvel = np.zeros(self.n_dof, dtype=np.float64)
        half_db = math.radians(max(0.0, float(self.dr.backlash_deg)) * 0.5)
        q_settled = self.data.qpos[self.qadr].copy()
        if half_db > 1e-9:
            tau_hold = self.data.ctrl[self.act_ids]
            f_thresh = float(self.p["friction_base"])
            self._gear_center_q = np.where(
                tau_hold > f_thresh,
                q_settled + half_db,
                np.where(tau_hold < -f_thresh, q_settled - half_db, q_settled),
            )
        else:
            self._gear_center_q = q_settled
        self._gear_motor_vel = np.zeros(self.n_dof, dtype=np.float64)
        self._imu_queue.clear()
        self.battery_v = float(self.dr.battery_v_oc)
        self.battery_current_a = float(self.dr.battery_quiescent_a)
        self.sim_time_s = 0.0
        self.step_count = 0
        mujoco.mj_forward(self.model, self.data)
        return self.get_sensor_packet()

    def _step_bam_substep(self, target_qpos: np.ndarray) -> tuple[float, float]:
        """Execute ONE 200 Hz substep with implicit XL330 M6 Stribeck + output-side backlash + bus sag."""
        p = self.p
        kt = p["kt"]
        R = p["R"]
        kp_fw = p["kp_fw"]
        err_gain = p["error_gain"]
        max_pwm = p["max_pwm"]

        q_joint = self.data.qpos[self.qadr].copy()
        qd_joint = self.data.qvel[self.dadr].copy()

        # True stateful serial output-side gear backlash free-play with rotor-inertia ODE dynamics:
        # `backlash_deg` is total peak-to-peak play (half-deadband `hb = radians(backlash_deg * 0.5)`).
        # The internal motor shaft `_gear_center_q` must physically traverse the lash band
        # `[q_joint - hb, q_joint + hb]` before re-engaging the opposite gear tooth face.
        # While disengaged (`|q_m - q_joint| < hb`), output link moves freely under external forces
        # and motor rotor accelerates inside the deadband driven by actual firmware PWM and rotor inertia.
        half_deadband = math.radians(max(0.0, float(self.dr.backlash_deg)) * 0.5)
        vin_eff = max(p["vin_min"], float(self.battery_v))
        if half_deadband > 1e-9:
            # Output-side AS5601 magnetic encoder on XL330 reads `q_joint` (matches Pollen BacklashEncoderBamActuator)
            pwm_free = np.clip((target_qpos - q_joint) * kp_fw * err_gain, -max_pwm, max_pwm)
            tau_drive = (kt / R) * (pwm_free * vin_eff)
            c_damp = (kt * kt) / R + p["friction_viscous"]
            j_rotor = p["armature"]
            omega_m_next = (j_rotor * self._gear_motor_vel + PHYSICS_DT_S * tau_drive) / (
                j_rotor + PHYSICS_DT_S * c_damp
            )
            q_m_next = self._gear_center_q + omega_m_next * PHYSICS_DT_S
            q_joint_est = q_joint + qd_joint * PHYSICS_DT_S
            # Clamp motor shaft against moving output gear teeth [q_joint_est - hb, q_joint_est + hb]
            engaged_hi = q_m_next >= (q_joint_est + half_deadband)
            engaged_lo = q_m_next <= (q_joint_est - half_deadband)
            in_contact_mask = (engaged_hi | engaged_lo).astype(np.float64)
            q_m_clamped = np.clip(q_m_next, q_joint - half_deadband, q_joint + half_deadband)
            # Engaged tooth transmits torque from output-side magnetic encoder tracking error `(target_qpos - q_joint)`
            eff_err = np.where(
                engaged_hi,
                np.maximum(0.0, target_qpos - q_joint),
                np.where(engaged_lo, np.minimum(0.0, target_qpos - q_joint), 0.0),
            )
        else:
            engaged_hi = np.zeros(self.n_dof, dtype=bool)
            engaged_lo = np.zeros(self.n_dof, dtype=bool)
            omega_m_next = qd_joint.copy()
            q_m_clamped = q_joint.copy()
            eff_err = target_qpos - q_joint
            in_contact_mask = np.ones(self.n_dof, dtype=np.float64)

        # XL330 firmware position-to-PWM controller with real bus voltage sag & ROBOTIS V4 1.0 A supply-current limit
        # Matches Pollen `bam` `xl330m288t-MG`: H-bridge buck supply current I_supply = |D| * I_motor <= I_limit
        # Solving V_in * |D|^2 - (sign(D) * kt * qd) * |D| - R * I_limit <= 0 when motoring (exact to 1e-15).
        pwm = np.clip(eff_err * kp_fw * err_gain, -max_pwm, max_pwm)
        if self.dr.enforce_v4_current_limit and float(self.dr.metal_gear_current_limit_a) > 0.0:
            i_sup_lim = float(self.dr.metal_gear_current_limit_a)
            sgn_d = np.sign(pwm)
            emf_along = sgn_d * kt * qd_joint
            disc = np.maximum(0.0, emf_along * emf_along + 4.0 * vin_eff * R * i_sup_lim)
            d_cap = np.clip((emf_along + np.sqrt(disc)) / (2.0 * vin_eff), 0.0, max_pwm)
            if self.dr.v4_current_limit_all_joints:
                pwm = np.clip(pwm, -d_cap, d_cap)
            else:
                pwm = np.where(self._mg_joint_mask, np.clip(pwm, -d_cap, d_cap), pwm)
        i_driver_limit = float(p.get("max_current", 2.8))
        i_limit = min(vin_eff / R, i_driver_limit)
        if self.dr.current_limit_a is not None and float(self.dr.current_limit_a) > 0.0:
            i_limit = min(i_limit, float(self.dr.current_limit_a))
        motor_currents = np.clip(
            ((pwm * vin_eff - kt * qd_joint) / R) * in_contact_mask,
            -i_limit,
            i_limit,
        )
        tau_motor = kt * motor_currents

        # Couple real H-bridge supply discharge current (|D| * I_motor when motoring) into 2S LiPo bus voltage.
        # First-order RC bus-capacitance filter (tau = 10 ms) damps 200 Hz voltage-sag ping-pong.
        supply_currents = np.maximum(0.0, np.abs(pwm) * motor_currents * np.sign(pwm))
        total_current_a = float(self.dr.battery_quiescent_a + np.sum(supply_currents))
        self.battery_current_a = total_current_a
        v_target = float(
            np.clip(
                self.dr.battery_v_oc - total_current_a * self.dr.battery_r_int,
                p["vin_min"],
                self.dr.battery_v_oc,
            )
        )
        tau_bus_s = 0.010
        alpha_bus = 1.0 - math.exp(-PHYSICS_DT_S / tau_bus_s)
        self.battery_v = float(
            np.clip(
                self.battery_v + alpha_bus * (v_target - self.battery_v),
                p["vin_min"],
                self.dr.battery_v_oc,
            )
        )

        # Exact XL330 M6 implicit Stribeck + load-dependent quadratic gearbox friction
        # Matches Pollen `FastBamUpdate` / `ExactBamPlant` bit-for-bit (subtracting prior DOF friction
        # constraint forces `ff` from `qfrc_constraint` so friction never feeds back into itself!)
        te = -self.data.qfrc_bias[self.dadr] + self.data.qfrc_constraint[self.dadr]
        ff = np.zeros(self.n_dof, dtype=np.float64)
        if len(self.data.efc_id):
            rows = np.flatnonzero(self.data.efc_type == self._friction_dof_type)
            if len(rows):
                ids = self.data.efc_id[rows]
                ok = ids < len(self._dof_lookup)
                which = self._dof_lookup[ids[ok]]
                sel = which >= 0
                np.add.at(ff, which[sel], self.data.efc_force[rows[ok][sel]])
        et = te - ff
        mt = self.data.qfrc_actuator[self.dadr]

        gt = np.abs(et * p["load_friction_external"] - mt * p["load_friction_motor"])
        gts = np.abs(et * p["load_friction_external_stribeck"] - mt * p["load_friction_motor_stribeck"])
        sc = np.exp(-np.power(np.abs(qd_joint) / p["dtheta_stribeck"], p["alpha"]))
        fl = p["friction_base"] + gt + sc * p["friction_stribeck"] + gts * sc
        eq = np.sign(et) != np.sign(mt)
        dm = np.abs(et) < np.abs(mt)
        de = np.abs(et) > np.abs(mt)
        g2m = p["load_friction_external_quad"] * (np.abs(et) ** 2)
        g2e = p["load_friction_motor_quad"] * (np.abs(mt) ** 2)
        fl = fl + sc * (dm * g2m + de * g2e) * eq

        # Apply friction & reflected rotor inertia IMPLICITLY via MuJoCo constraint solver,
        # decoupling 90% of reflected rotor armature (retaining ~10% output-horn/final-stage inertia
        # so the 200 Hz mass matrix stays well-conditioned), 100% of gearbox Stribeck friction, and
        # gearbox viscous drag whenever teeth are disengaged inside the serial backlash band.
        self.model.dof_armature[self.dadr] = np.where(in_contact_mask > 0.5, p["armature"], 0.10 * p["armature"])
        self.model.dof_frictionloss[self.dadr] = fl * in_contact_mask
        self.model.dof_damping[self.dadr] = np.where(in_contact_mask > 0.5, p["friction_viscous"], 5e-4)

        stall_lim = vin_eff * kt / R
        tau_cmd = np.clip(tau_motor, -stall_lim, stall_lim)
        self.data.ctrl[self.act_ids] = tau_cmd
        self.last_torques_nm = tau_cmd.copy()
        mujoco.mj_step(self.model, self.data)

        if half_deadband > 1e-9:
            q_post = self.data.qpos[self.qadr]
            qd_post = self.data.qvel[self.dadr]
            keep_hi = engaged_hi & ((tau_cmd > 0.0) | (q_post <= q_joint))
            keep_lo = engaged_lo & ((tau_cmd < 0.0) | (q_post >= q_joint))
            self._gear_center_q = np.where(
                keep_hi,
                q_post + half_deadband,
                np.where(
                    keep_lo,
                    q_post - half_deadband,
                    np.clip(q_m_clamped, q_post - half_deadband, q_post + half_deadband),
                ),
            )
            self._gear_motor_vel = np.where(keep_hi | keep_lo, qd_post, omega_m_next)
        else:
            self._gear_center_q = self.data.qpos[self.qadr].copy()
            self._gear_motor_vel = self.data.qvel[self.dadr].copy()

        return self.get_foot_normal_forces()

    def step(
        self,
        target_qpos: np.ndarray,
        *,
        raw_action: Optional[np.ndarray] = None,
    ) -> SensorPacket:
        """Advance plant by ONE 50 Hz control tick (4 x 200 Hz BAM M6 substeps)."""
        tgt = np.asarray(target_qpos, dtype=np.float64)
        if tgt.shape != (self.n_dof,):
            raise ValueError(f"Expected target_qpos shape ({self.n_dof},), got {tgt.shape}")

        self._prev_qvel = self.data.qvel[self.dadr].copy()
        if raw_action is not None:
            self.last_action = np.asarray(raw_action, dtype=np.float64).copy()
        else:
            self.last_action = (tgt - self.default_qpos).copy()

        self._cmd_queue.append(tgt.copy())
        desired_len = max(1, int(self.dr.latency_ticks) + 1)
        while len(self._cmd_queue) > desired_len:
            self._cmd_queue.popleft()
        delayed_tgt = self._cmd_queue[0]

        lf_imp = 0.0
        rf_imp = 0.0
        for _ in range(STEPS_PER_CONTROL):
            lf_n, rf_n = self._step_bam_substep(delayed_tgt)
            lf_imp += lf_n * PHYSICS_DT_S
            rf_imp += rf_n * PHYSICS_DT_S
        self.last_substep_grf_impulse_ns = (lf_imp, rf_imp)

        # Synchronize derived kinematics, qacc, cacc/cfrc_ext, and imu_accel to the post-step (qpos, qvel) state
        mujoco.mj_forward(self.model, self.data)
        mujoco.mj_rnePostConstraint(self.model, self.data)

        self.sim_time_s += CONTROL_DT_S
        self.step_count += 1
        return self.get_sensor_packet()

    def apply_impulse_dv(self, dv_xyz: np.ndarray) -> None:
        """Inject an instantaneous world-frame linear velocity impulse (m/s) onto trunk_base."""
        dv = np.asarray(dv_xyz, dtype=np.float64)
        self.data.qvel[self.trunk_dadr : self.trunk_dadr + 3] += dv

    def apply_external_wrench(
        self,
        force_xyz: np.ndarray,
        torque_xyz: Optional[np.ndarray] = None,
    ) -> None:
        """Apply a sustained external force/torque wrench (N, N*m) on trunk_base."""
        self.data.xfrc_applied[self.trunk_body_id, :3] = np.asarray(force_xyz, dtype=np.float64)
        if torque_xyz is not None:
            self.data.xfrc_applied[self.trunk_body_id, 3:6] = np.asarray(torque_xyz, dtype=np.float64)
        else:
            self.data.xfrc_applied[self.trunk_body_id, 3:6] = 0.0

    def clear_external_wrench(self) -> None:
        self.data.xfrc_applied[self.trunk_body_id, :] = 0.0

    def get_foot_normal_forces(self) -> tuple[float, float]:
        """Compute exact left/right foot-vs-FLOOR normal GRFs (N), filtering out self/prop contacts."""
        lf_n = 0.0
        rf_n = 0.0
        buf = np.zeros(6, dtype=np.float64)
        floor_id = self.floor_geom_id
        for ci in range(int(self.data.ncon)):
            con = self.data.contact[ci]
            g1, g2 = int(con.geom1), int(con.geom2)
            # Strictly require the opposing geom to be the ground floor plane!
            is_lf_floor = (g1 == self.left_foot_geom_id and g2 == floor_id) or (
                g2 == self.left_foot_geom_id and g1 == floor_id
            )
            is_rf_floor = (g1 == self.right_foot_geom_id and g2 == floor_id) or (
                g2 == self.right_foot_geom_id and g1 == floor_id
            )
            if is_lf_floor:
                mujoco.mj_contactForce(self.model, self.data, ci, buf)
                lf_n += abs(float(buf[0]))
            if is_rf_floor:
                mujoco.mj_contactForce(self.model, self.data, ci, buf)
                rf_n += abs(float(buf[0]))
        return lf_n, rf_n

    def get_sensor_packet(self) -> SensorPacket:
        """Build causal 50 Hz sensor packet with IMU-site lever-arm kinematics, bias & seeded noise."""
        rot = self.data.xmat[self.trunk_body_id].reshape(3, 3)
        bias_rot = _imu_bias_rotmat(self.dr.imu_roll_bias_rad, self.dr.imu_pitch_bias_rad)

        grav_true = rot.T @ WORLD_DOWN
        gyro_true = self.data.qvel[self.trunk_dadr + 3 : self.trunk_dadr + 6].copy()

        # Specific force at the actual IMU site (includes lever-arm alpha x r + omega x (omega x r))
        lin_acc_world = self.data.qacc[self.trunk_dadr : self.trunk_dadr + 3].copy()
        if self.imu_site_id >= 0:
            ang_acc_body = self.data.qacc[self.trunk_dadr + 3 : self.trunk_dadr + 6]
            r_imu_world = self.data.site_xpos[self.imu_site_id] - self.data.xpos[self.trunk_body_id]
            omega_world = rot @ gyro_true
            alpha_world = rot @ ang_acc_body
            lin_acc_world = lin_acc_world + np.cross(alpha_world, r_imu_world) + np.cross(
                omega_world, np.cross(omega_world, r_imu_world)
            )
        accel_true = rot.T @ (lin_acc_world - np.array([0.0, 0.0, -GRAVITY_MAG]))

        grav_meas = bias_rot @ grav_true
        accel_meas = bias_rot @ accel_true
        gyro_meas = bias_rot @ gyro_true + np.asarray(self.dr.imu_gyro_bias_rad_s, dtype=np.float64)

        imu_lag = max(0, int(self.dr.imu_latency_ticks))
        if imu_lag > 0:
            if not self._imu_queue:
                for _ in range(imu_lag + 1):
                    self._imu_queue.append((gyro_meas.copy(), accel_meas.copy(), grav_meas.copy()))
            else:
                self._imu_queue.append((gyro_meas.copy(), accel_meas.copy(), grav_meas.copy()))
                while len(self._imu_queue) > imu_lag + 1:
                    self._imu_queue.popleft()
            gyro_meas, accel_meas, grav_meas = [x.copy() for x in self._imu_queue[0]]

        qpos_meas = self.data.qpos[self.qadr].copy()
        qvel_meas = self._prev_qvel.copy()

        ns = float(self.dr.sensor_noise_scale)
        if ns > 0.0:
            gyro_meas = gyro_meas + self.rng.normal(0.0, self.dr.gyro_noise_rad_s * ns, size=3)
            accel_meas = accel_meas + self.rng.normal(0.0, self.dr.accel_noise_mps2 * ns, size=3)
            grav_meas = grav_meas + self.rng.normal(0.0, self.dr.gravity_noise * ns, size=3)
            nrm = float(np.linalg.norm(grav_meas))
            if nrm > 1e-6:
                grav_meas = grav_meas / nrm
            qpos_meas = qpos_meas + self.rng.normal(0.0, self.dr.qpos_noise_rad * ns, size=self.n_dof)
            qvel_meas = qvel_meas + self.rng.normal(0.0, self.dr.qvel_noise_rad_s * ns, size=self.n_dof)

        lf_n, rf_n = self.get_foot_normal_forces()
        return SensorPacket(
            timestamp_s=float(self.sim_time_s),
            qpos=qpos_meas,
            qvel=qvel_meas,
            gyro=gyro_meas,
            accel=accel_meas,
            grav=grav_meas,
            foot_forces_n=(lf_n, rf_n),
            foot_contacts=(lf_n > 0.35, rf_n > 0.35),
            battery_v=float(self.battery_v),
            battery_current_a=float(self.battery_current_a),
            joint_torques_nm=self.last_torques_nm.copy(),
        )

    def get_ground_truth_base_state(self) -> dict[str, Any]:
        """Return exact privileged ground-truth base pose/velocity (for evaluation ONLY, never control)."""
        pos = self.data.qpos[self.trunk_qadr : self.trunk_qadr + 3].copy()
        quat = self.data.qpos[self.trunk_qadr + 3 : self.trunk_qadr + 7].copy()
        vel_w = self.data.qvel[self.trunk_dadr : self.trunk_dadr + 3].copy()
        rot = self.data.xmat[self.trunk_body_id].reshape(3, 3)
        vel_b = rot.T @ vel_w
        grav_b = rot.T @ WORLD_DOWN
        roll = math.atan2(float(grav_b[1]), float(-grav_b[2]))
        pitch = math.atan2(float(-grav_b[0]), math.hypot(float(grav_b[1]), float(grav_b[2])))
        yaw = math.atan2(float(rot[1, 0]), float(rot[0, 0]))
        tilt_rad = math.acos(max(-1.0, min(1.0, float(-grav_b[2]))))
        floor_z = self.get_floor_height_at(float(pos[0]), float(pos[1]))
        height_above_floor = float(pos[2]) - floor_z
        return {
            "pos_xyz": pos,
            "quat_wxyz": quat,
            "vel_world_xyz": vel_w,
            "vel_body_xyz": vel_b,
            "roll_rad": roll,
            "pitch_rad": pitch,
            "yaw_rad": yaw,
            "tilt_deg": math.degrees(tilt_rad),
            "floor_z_m": floor_z,
            "height_above_floor_m": height_above_floor,
            "is_fallen": bool(tilt_rad > math.radians(58.0) or height_above_floor < 0.055),
        }

    def build_velocity_obs(
        self,
        sensor: SensorPacket,
        cmd_vx: float = 0.0,
        cmd_vy: float = 0.0,
        cmd_vyaw: float = 0.0,
    ) -> np.ndarray:
        """Build canonical `65-D` (`mouth_v1`) or `61-D` (`legacy_14`) policy observation vector."""
        base = np.concatenate([
            sensor.gyro.astype(np.float32),
            sensor.grav.astype(np.float32),
            (sensor.qpos - self.default_qpos).astype(np.float32),
            sensor.qvel.astype(np.float32),
            self.last_action.astype(np.float32),
        ])
        cmd_len = 14 if self.n_dof == 15 else 13
        cmd = np.zeros(cmd_len, dtype=np.float32)
        cmd[0] = float(cmd_vx)
        cmd[1] = float(cmd_vy)
        cmd[2] = float(cmd_vyaw)
        return np.concatenate([base, cmd]).astype(np.float32)

    def render_camera(
        self,
        camera: str | mujoco.MjvCamera = "head_camera",
        width: int = 320,
        height: int = 240,
    ) -> np.ndarray:
        if self._renderer is None or self._renderer.width != width or self._renderer.height != height:
            if self._renderer is not None:
                self._renderer.close()
            self.model.vis.global_.offwidth = max(int(self.model.vis.global_.offwidth), int(width))
            self.model.vis.global_.offheight = max(int(self.model.vis.global_.offheight), int(height))
            self._renderer = mujoco.Renderer(self.model, height=height, width=width)
        self._renderer.update_scene(self.data, camera=camera)
        return self._renderer.render().copy()

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None
