"""Unit and real-physics integration tests for the DuckMotion + Brain Executive."""

from __future__ import annotations

import math
from pathlib import Path
import sys

import mujoco
import numpy as np
import pytest

from microduck_brain.duckmotion_brain_executive import DuckMotionBrainExecutive, ExecutiveConfig

ROOT = Path(__file__).resolve().parents[1]
_ARENA_DIR = ROOT / "external" / "pollen" / "microduck-arena"
if _ARENA_DIR.is_dir() and str(_ARENA_DIR) not in sys.path:
    sys.path.insert(0, str(_ARENA_DIR))

try:
    from arena.actuator import ARMATURE, FORCE_LIMIT, SOLIMP_FRICTION, SOLREF_FRICTION, Servos
    from arena.assets import ASSET_ROOT
    from arena.constants import ACTION_SCALE, DECIMATION, DEFAULT_POSE, JOINT_NAMES, TIMESTEP
    from arena.course import SPAWN_HEIGHT_M

    _ARENA_IMPORT_ERROR: Exception | None = None
except ModuleNotFoundError as exc:  # external/pollen/microduck-arena is gitignored in CI
    _ARENA_IMPORT_ERROR = exc

requires_pollen_arena = pytest.mark.skipif(
    _ARENA_IMPORT_ERROR is not None,
    reason=f"Requires local external/pollen/microduck-arena checkout ({_ARENA_IMPORT_ERROR})",
)

WORLD_DOWN = np.array([0.0, 0.0, -1.0], dtype=np.float64)


def _load_validated_config() -> ExecutiveConfig:
    return ExecutiveConfig(
        walk_brake_ticks=20,
        blend_entry_frames=15,
        entry_ramp_frames=0,
        exit_ramp_frames=10,
        exit_settle_ticks=18,
        enable_handover_state=True,
        enable_push_abort=True,
        abort_tilt_gz=-0.70,
        abort_gyro_rad_s=6.5,
        abort_disturbance_score=0.64,
        recover_stable_ticks=25,
        max_retries=2,
        use_v2_colab_skills=True,
        use_extended_aliases=True,
        walk_cmd_gain=1.45,
        max_action_slew=0.48,
    )


class _BamPhysicsPlant:
    """Authentic 50 Hz BAM M6 MuJoCo plant for DuckMotion + Brain closed-loop verification."""

    def __init__(self, seed: int) -> None:
        spec = mujoco.MjSpec.from_file(str(ASSET_ROOT / "robot/legs/robot_allcollisions.xml"))
        spec.option.timestep = TIMESTEP
        fl = spec.worldbody.add_geom()
        fl.name = "floor"
        fl.type = mujoco.mjtGeom.mjGEOM_PLANE
        fl.size = [12, 12, 0.05]
        fl.friction = [1.0, 0.005, 0.0001]

        for act in spec.actuators:
            act.set_to_motor()
            act.forcelimited = True
            act.forcerange = (-FORCE_LIMIT, FORCE_LIMIT)
            act.ctrllimited = False
            act.gear = [1.0, 0, 0, 0, 0, 0]
        for j in spec.joints:
            if j.name in JOINT_NAMES:
                j.armature = ARMATURE
                j.damping = np.zeros((3, 1))
                j.frictionloss = 0.0
                j.solref_friction = SOLREF_FRICTION
                j.solimp_friction = SOLIMP_FRICTION

        self.model = spec.compile()
        self.model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        self.model.opt.iterations = 10
        self.model.opt.ls_iterations = 20
        self.data = mujoco.MjData(self.model)

        self.qadr = np.array([int(self.model.joint(n).qposadr[0]) for n in JOINT_NAMES])
        self.dadr = np.array([int(self.model.joint(n).dofadr[0]) for n in JOINT_NAMES])
        self.aadr = np.array([int(self.model.actuator(n).id) for n in JOINT_NAMES])
        self.gadr = int(self.model.sensor("imu_ang_vel").adr[0])
        self.tid = int(self.model.body("trunk_base").id)
        self.fadr = int(self.model.jnt_qposadr[self.model.body_jntadr[self.tid]])
        self.fdof = int(self.model.jnt_dofadr[self.model.body_jntadr[self.tid]])
        self.foot_sites = [int(self.model.site("left_foot").id), int(self.model.site("right_foot").id)]

        self.rng = np.random.default_rng(seed)
        self.data.qpos[self.fadr : self.fadr + 3] = [0.0, 0.0, SPAWN_HEIGHT_M]
        yaw0 = float(self.rng.uniform(-0.035, 0.035))
        self.data.qpos[self.fadr + 3 : self.fadr + 7] = [math.cos(yaw0 / 2), 0.0, 0.0, math.sin(yaw0 / 2)]
        self.data.qpos[self.qadr] = DEFAULT_POSE + self.rng.uniform(-0.01, 0.01, size=14)
        mujoco.mj_forward(self.model, self.data)

        self.servos = Servos(self.model, self.dadr, self.aadr, self.rng)
        self.servos.drive(self.data, np.zeros(14, dtype=np.float64))
        mujoco.mj_forward(self.model, self.data)
        self.last_act = np.zeros(14, dtype=np.float32)
        self.prev_vel = self.data.qvel[self.dadr].copy()
        self.peak_action_delta = 0.0

    def gyro(self) -> np.ndarray:
        return self.data.sensordata[self.gadr : self.gadr + 3].copy()

    def grav(self) -> np.ndarray:
        return (self.data.xmat[self.tid].reshape(3, 3).T @ WORLD_DOWN).copy()

    def qpos(self) -> np.ndarray:
        return self.data.qpos[self.qadr].copy()

    def qvel(self) -> np.ndarray:
        return self.data.qvel[self.dadr].copy()

    def trunk_xy(self) -> tuple[float, float]:
        return float(self.data.xpos[self.tid][0]), float(self.data.xpos[self.tid][1])

    def yaw(self) -> float:
        r = self.data.xmat[self.tid].reshape(3, 3)
        return float(math.atan2(r[1, 0], r[0, 0]))

    def is_fallen(self) -> bool:
        return bool(self.grav()[2] > -0.45)

    def max_foot_z_mm(self) -> float:
        return float(max(self.data.site_xpos[s][2] for s in self.foot_sites) * 1000.0)

    def has_ball(self) -> bool:
        return False

    def apply_trunk_push(self, vx: float, vy: float, wz: float) -> None:
        self.data.qvel[self.fdof + 0] += vx
        self.data.qvel[self.fdof + 1] += vy
        self.data.qvel[self.fdof + 5] += wz

    def step_action(self, act: np.ndarray) -> None:
        act = np.asarray(act, dtype=np.float32).reshape(14)
        self.peak_action_delta = max(self.peak_action_delta, float(np.max(np.abs(act - self.last_act))))
        self.prev_vel = self.data.qvel[self.dadr].copy()
        self.last_act = act.copy()
        tgt = DEFAULT_POSE + ACTION_SCALE * act.astype(np.float64)
        for _ in range(DECIMATION):
            self.servos.drive(self.data, tgt)
            mujoco.mj_step(self.model, self.data)
        self.servos.drive(self.data, tgt)
        mujoco.mj_forward(self.model, self.data)

    def step_target_q(self, target_q: np.ndarray, *, last_act_equiv: np.ndarray) -> None:
        act_eq = np.asarray(last_act_equiv, dtype=np.float32).reshape(14)
        self.peak_action_delta = max(self.peak_action_delta, float(np.max(np.abs(act_eq - self.last_act))))
        self.prev_vel = self.data.qvel[self.dadr].copy()
        self.last_act = act_eq.copy()
        tgt = np.asarray(target_q, dtype=np.float64).reshape(14)
        for _ in range(DECIMATION):
            self.servos.drive(self.data, tgt)
            mujoco.mj_step(self.model, self.data)
        self.servos.drive(self.data, tgt)
        mujoco.mj_forward(self.model, self.data)


def test_validated_nl_and_chained_mission_routing() -> None:
    cfg = _load_validated_config()
    executive = DuckMotionBrainExecutive(cfg)
    single_cases = [
        ("Ducky, bow politely to the guests", "SKILL", "bow"),
        ("Wave hello to everyone", "SKILL", "wave"),
        ("Beckon them over with a call gesture", "SKILL", "call"),
        ("Do a high kick now", "SKILL", "kick"),
        ("Do a forward somersault roulade", "SKILL", "roulade"),
        ("Kick the soccer ball into the goal", "SKILL", "ball_kick_left"),
        ("Freeze right there! Stop!", "STOP", None),
        ("Sit down and take a rest", "SIT", None),
    ]
    for text, exp_act, exp_tgt in single_cases:
        parsed = executive.parse_command(text)
        assert parsed.action == exp_act
        if exp_tgt is not None:
            assert parsed.target == exp_tgt

    steps = executive.parse_mission_steps("Walk to the ball, kick the ball, do a somersault, then bow and wave")
    assert [(s.kind, s.target) for s in steps] == [
        ("APPROACH_BALL", "ball"),
        ("SKILL", "ball_kick_left"),
        ("SKILL", "roulade"),
        ("SKILL", "bow"),
        ("SKILL", "wave"),
    ]


@requires_pollen_arena
def test_validated_walk_wave_walk_and_slew_limit() -> None:
    cfg = _load_validated_config()
    executive = DuckMotionBrainExecutive(cfg)
    sim = _BamPhysicsPlant(seed=77)
    res = executive.execute_walk_skill_walk(sim, "wave")
    assert res["fell"] is False
    assert res["completed"] is True
    assert res["aborts"] == 0
    assert res["max_head_ptp_rad"] >= 0.50
    assert res["post_walk_m"] >= 0.25
    assert sim.peak_action_delta <= cfg.max_action_slew + 1e-4


@requires_pollen_arena
def test_validated_push_abort_and_recovery() -> None:
    cfg = _load_validated_config()
    executive = DuckMotionBrainExecutive(cfg)
    sim = _BamPhysicsPlant(seed=88)
    res = executive.execute_walk_skill_walk(sim, "bow", push_at_skill_tick=45, push_vel=(0.38, 0.18, 1.4))
    assert res["fell"] is False
    assert res["completed"] is True
    assert res["aborts"] >= 1
    assert res["post_walk_m"] >= 0.20
