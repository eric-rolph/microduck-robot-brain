"""Conformant Robocurve Inspect Robots embodiments for Pollen Robotics Microduck."""

from __future__ import annotations

import math
import sys
from pathlib import Path
from typing import Any

import numpy as np

from inspect_robots.embodiment import (
    AUTO_RESET,
    PRIVILEGED_SUCCESS,
    RENDERABLE,
    RESETTABLE,
    SEEDABLE,
    SELF_PACED,
    EmbodimentBase,
    EmbodimentInfo,
    HealthCheck,
    HealthReport,
    Readiness,
)
from inspect_robots.scene import Scene
from inspect_robots.spaces import (
    ActionSemantics,
    Box,
    CameraSpec,
    ObservationSpace,
    StateField,
    StateSpec,
)
from inspect_robots.task import Task
from inspect_robots.types import Action, ActionChunk, Observation, StepResult

from microduck_brain.pollen_bridge import PollenRobotdClient, parse_pollen_robot_state

_ROOT = Path(__file__).resolve().parents[2]
_ARENA_ROOT = _ROOT / "external" / "pollen" / "microduck-arena"
_POL_DIR = _ROOT / "models" / "official_pollen"

# High-level 7-D command space: base twist (vx, vy, vyaw) + 4-D head deltas.
CMD_DIM_LABELS: tuple[str, ...] = (
    "vx",
    "vy",
    "vyaw",
    "neck_pitch",
    "head_pitch",
    "head_yaw",
    "head_roll",
)
CMD_LOW = np.array([-0.35, -0.25, -1.0, -0.5, -0.5, -1.2, -0.4], dtype=np.float64)
CMD_HIGH = np.array([0.60, 0.25, 1.0, 0.6, 0.6, 1.2, 0.4], dtype=np.float64)

MICRODUCK_DOCS = (
    "Pollen Robotics Microduck 14-DOF biped driven through a 50 Hz BAM M6 locomotion "
    "policy (velstand.onnx) at 10 Hz high-level command cadence. Action vector is 7-D "
    "base-frame velocity + head pose targets: (vx [m/s], vy [m/s], vyaw [rad/s], "
    "neck_pitch [rad], head_pitch [rad], head_yaw [rad], head_roll [rad]). "
    "+x is forward along the beak, +y is left, +z is up. Stay upright (projected gravity z < -0.5)."
)


def _ensure_arena_on_path() -> None:
    if _ARENA_ROOT.exists() and str(_ARENA_ROOT) not in sys.path:
        sys.path.insert(0, str(_ARENA_ROOT))


class MicroduckSimEmbodiment(EmbodimentBase):
    """Real-physics 50 Hz BAM M6 MuJoCo simulator embodiment for Inspect Robots.

    Exposes a 10 Hz high-level twist+head command interface (5 physics control ticks per
    ``step()``) backed by Pollen's official ``velstand.onnx`` (and automatic kick trigger
    when inside the ball kick pocket during soccer benchmarks).
    """

    def __init__(
        self,
        *,
        policy_path: str | Path | None = None,
        kick_policy_path: str | Path | None = None,
        camera_height: int = 120,
        camera_width: int = 160,
        render_cameras: bool = True,
        goal_x: float = 1.50,
    ) -> None:
        self._policy_path = Path(policy_path) if policy_path else _POL_DIR / "velstand.onnx"
        self._kick_policy_path = (
            Path(kick_policy_path) if kick_policy_path else _POL_DIR / "ball_kick_left.onnx"
        )
        self._cam_h = int(camera_height)
        self._cam_w = int(camera_width)
        self._render_cameras = bool(render_cameras)
        self._goal_x = float(goal_x)

        cameras = (
            (
                CameraSpec(name="overhead", height=self._cam_h, width=self._cam_w, channels=3),
            )
            if self._render_cameras
            else ()
        )

        state_spec = StateSpec(
            fields=(
                StateField(key="joint_pos", shape=(14,), unit="rad"),
                StateField(key="joint_vel", shape=(14,), unit="rad/s"),
                StateField(key="trunk_pos", shape=(3,), unit="m"),
                StateField(key="trunk_yaw", shape=(1,), unit="rad"),
                StateField(key="projected_gravity", shape=(3,), unit="unit"),
                StateField(key="ball_pos", shape=(3,), unit="m"),
            )
        )

        self.info = EmbodimentInfo(
            name="microduck-sim-vel",
            action_space=Box(
                shape=(7,),
                low=CMD_LOW.copy(),
                high=CMD_HIGH.copy(),
                semantics=ActionSemantics(
                    control_mode="joint_vel",
                    rotation_repr="none",
                    gripper="none",
                    frame="base",
                    dim_labels=CMD_DIM_LABELS,
                ),
            ),
            observation_space=ObservationSpace(
                cameras=cameras,
                state_keys=state_spec.keys,
                state=state_spec,
            ),
            control_hz=10.0,
            is_simulated=True,
            capabilities=frozenset(
                {SEEDABLE, RESETTABLE, AUTO_RESET, PRIVILEGED_SUCCESS, RENDERABLE}
            ),
            docs=MICRODUCK_DOCS,
            environment_id="microduck-bam-m6-mujoco",
            environment_revision="pollen-2026-12",
            morphology="pollen-microduck-14dof",
        )

        self._model: Any = None
        self._data: Any = None
        self._renderer: Any = None
        self._cam: Any = None
        self._servos: Any = None
        self._velstand: Any = None
        self._kick_left: Any = None
        self._last_action = np.zeros(14, dtype=np.float32)
        self._prev_vel = np.zeros(14, dtype=np.float64)
        self._step_count = 0
        self._kicking = False
        self._kick_ticks = 0
        self._goal_scored = False
        self._qpos_adr: np.ndarray | None = None
        self._dof_adr: np.ndarray | None = None
        self._act_adr: np.ndarray | None = None
        self._gyro_adr = 0
        self._trunk_id = 0
        self._free_adr = 0
        self._ball_id = 0

    def health(self) -> HealthReport:
        checks = [
            HealthCheck(
                name="velstand_policy",
                ok=self._policy_path.exists(),
                detail=str(self._policy_path),
            ),
            HealthCheck(
                name="arena_assets",
                ok=_ARENA_ROOT.exists(),
                detail=str(_ARENA_ROOT),
            ),
        ]
        return HealthReport(checks=tuple(checks))

    def prepare_trial(self, scene: Scene) -> Readiness:
        rep = self.health()
        if not rep.ok:
            return Readiness(ready=False, reason=rep.summary())
        return Readiness(ready=True)

    def _lazy_init(self) -> None:
        if self._model is not None:
            return
        import mujoco

        _ensure_arena_on_path()
        from arena.actuator import ARMATURE, FORCE_LIMIT, SOLIMP_FRICTION, SOLREF_FRICTION
        from arena.assets import ASSET_ROOT
        from arena.constants import JOINT_NAMES, TIMESTEP
        from arena.policy import load_policy

        robot_xml = ASSET_ROOT / "robot/legs/robot_allcollisions.xml"
        spec = mujoco.MjSpec.from_file(str(robot_xml))
        spec.option.timestep = TIMESTEP
        spec.visual.global_.offwidth = max(self._cam_w, 320)
        spec.visual.global_.offheight = max(self._cam_h, 240)

        floor = spec.worldbody.add_geom()
        floor.name = "floor"
        floor.type = mujoco.mjtGeom.mjGEOM_PLANE
        floor.size = [10, 10, 0.05]
        floor.rgba = [0.20, 0.44, 0.22, 1.0]
        floor.friction = [1.0, 0.005, 0.0001]

        bbody = spec.worldbody.add_body()
        bbody.name = "soccer_ball"
        bbody.pos = [0.55, 0.06, 0.036]
        bj = bbody.add_joint()
        bj.name = "ball_free"
        bj.type = mujoco.mjtJoint.mjJNT_FREE
        bgeom = bbody.add_geom()
        bgeom.name = "ball_geom"
        bgeom.type = mujoco.mjtGeom.mjGEOM_SPHERE
        bgeom.size = [0.035, 0, 0]
        bgeom.mass = 0.015
        bgeom.rgba = [1.0, 0.42, 0.06, 1.0]
        bgeom.friction = [0.4, 0.002, 0.0001]
        bgeom.solref = [0.015, 0.8]

        for act in spec.actuators:
            act.set_to_motor()
            act.forcelimited = True
            act.forcerange = (-FORCE_LIMIT, FORCE_LIMIT)
            act.ctrllimited = False
            act.gear = [1.0, 0, 0, 0, 0, 0]
        for joint in spec.joints:
            if joint.name in JOINT_NAMES:
                joint.armature = ARMATURE
                joint.damping = np.zeros((3, 1))
                joint.frictionloss = 0.0
                joint.solref_friction = SOLREF_FRICTION
                joint.solimp_friction = SOLIMP_FRICTION

        model = spec.compile()
        model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        model.opt.iterations = 10
        model.opt.ls_iterations = 20

        self._model = model
        self._data = mujoco.MjData(model)
        self._qpos_adr = np.array([int(model.joint(n).qposadr[0]) for n in JOINT_NAMES])
        self._dof_adr = np.array([int(model.joint(n).dofadr[0]) for n in JOINT_NAMES])
        self._act_adr = np.array([int(model.actuator(n).id) for n in JOINT_NAMES])
        self._gyro_adr = int(model.sensor("imu_ang_vel").adr[0])
        self._trunk_id = int(model.body("trunk_base").id)
        self._free_adr = int(model.jnt_qposadr[model.body_jntadr[self._trunk_id]])
        self._ball_id = int(model.body("soccer_ball").id)
        self._velstand = load_policy(self._policy_path)
        self._kick_left = (
            load_policy(self._kick_policy_path) if self._kick_policy_path.exists() else None
        )
        if self._render_cameras:
            self._renderer = mujoco.Renderer(model, height=self._cam_h, width=self._cam_w)
            self._cam = mujoco.MjvCamera()
            self._cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            self._cam.distance = 1.25
            self._cam.azimuth = 120.0
            self._cam.elevation = -22.0

    def _sim_tick_50hz(self, policy: Any, cmd13: np.ndarray) -> None:
        import mujoco

        _ensure_arena_on_path()
        from arena.constants import ACTION_SCALE, DECIMATION, DEFAULT_POSE, OBS_SIZE

        assert self._qpos_adr is not None and self._dof_adr is not None
        obs = np.empty(OBS_SIZE, dtype=np.float32)
        obs[0:3] = self._data.sensordata[self._gyro_adr : self._gyro_adr + 3]
        rot = self._data.xmat[self._trunk_id].reshape(3, 3)
        obs[3:6] = rot.T @ np.array([0.0, 0.0, -1.0])
        obs[6:20] = self._data.qpos[self._qpos_adr] - DEFAULT_POSE
        obs[20:34] = self._prev_vel
        obs[34:48] = self._last_action
        obs[48:61] = cmd13
        self._prev_vel = self._data.qvel[self._dof_adr].copy()
        action = policy.act(obs)
        self._last_action = action.astype(np.float32)
        target = DEFAULT_POSE + ACTION_SCALE * action
        for _ in range(DECIMATION):
            self._servos.drive(self._data, target)
            mujoco.mj_step(self._model, self._data)
        self._servos.drive(self._data, target)
        mujoco.mj_forward(self._model, self._data)

    def reset(self, scene: Scene, *, seed: int | None = None) -> Observation:
        import mujoco

        self._lazy_init()
        _ensure_arena_on_path()
        from arena.actuator import Servos
        from arena.constants import DEFAULT_POSE
        from arena.course import SPAWN_HEIGHT_M

        assert self._qpos_adr is not None and self._dof_adr is not None and self._act_adr is not None
        rng = np.random.default_rng(seed if seed is not None else 0)
        mujoco.mj_resetData(self._model, self._data)
        self._data.qpos[self._free_adr : self._free_adr + 3] = [0.0, 0.0, SPAWN_HEIGHT_M]
        self._data.qpos[self._free_adr + 3 : self._free_adr + 7] = [1.0, 0.0, 0.0, 0.0]
        self._data.qpos[self._qpos_adr] = DEFAULT_POSE

        ball_qadr = int(self._model.jnt_qposadr[self._model.body_jntadr[self._ball_id]])
        ball_x = 0.50 + float(rng.uniform(-0.04, 0.06))
        ball_y = 0.05 + float(rng.uniform(-0.04, 0.04))
        self._data.qpos[ball_qadr : ball_qadr + 3] = [ball_x, ball_y, 0.036]
        self._data.qpos[ball_qadr + 3 : ball_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        mujoco.mj_forward(self._model, self._data)

        self._servos = Servos(self._model, self._dof_adr, self._act_adr, rng)
        self._servos.drive(self._data, np.zeros(14, dtype=np.float64))
        mujoco.mj_forward(self._model, self._data)
        self._last_action = np.zeros(14, dtype=np.float32)
        self._prev_vel = self._data.qvel[self._dof_adr].copy()
        self._step_count = 0
        self._kicking = False
        self._kick_ticks = 0
        self._goal_scored = False

        # Untimed 0.4s stand settle
        zero13 = np.zeros(13, dtype=np.float32)
        for _ in range(20):
            self._sim_tick_50hz(self._velstand, zero13)

        return self._observe(scene.instruction)

    def step(self, action: Action) -> StepResult:
        self._step_count += 1
        vec = np.clip(np.asarray(action.data, dtype=np.float64).reshape(7), CMD_LOW, CMD_HIGH)
        cmd13 = np.zeros(13, dtype=np.float32)
        cmd13[0:3] = vec[0:3].astype(np.float32)
        cmd13[3:7] = vec[3:7].astype(np.float32)

        # Auto-kick trigger if robot has lined up in the official left-foot ball pocket
        tx, ty, _ = self._data.xpos[self._trunk_id]
        bx, by, _ = self._data.xpos[self._ball_id]
        rot = self._data.xmat[self._trunk_id].reshape(3, 3)
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        pocket_err = math.hypot((bx - 0.092) - tx, (by - 0.042) - ty)
        if not self._kicking and self._kick_left is not None and pocket_err < 0.03 and abs(yaw) < 0.16:
            # Plant stance foot cleanly for 0.36s before hot-swapping into ball_kick_left.onnx
            zero13 = np.zeros(13, dtype=np.float32)
            for _ in range(18):
                self._sim_tick_50hz(self._velstand, zero13)
            self._kicking = True
            self._kick_ticks = 0

        # Execute 5 control steps at 50 Hz (= 100 ms = 10 Hz high-level step)
        for _ in range(5):
            if self._kicking and self._kick_left is not None:
                self._sim_tick_50hz(self._kick_left, np.zeros(13, dtype=np.float32))
                self._kick_ticks += 1
                if self._kick_ticks >= 110:
                    self._kicking = False
            else:
                self._sim_tick_50hz(self._velstand, cmd13)

        rot = self._data.xmat[self._trunk_id].reshape(3, 3)
        gz = float((rot.T @ np.array([0.0, 0.0, -1.0]))[2])
        fell = gz > -0.45
        bx, by, _ = self._data.xpos[self._ball_id]
        if bx >= self._goal_x:
            self._goal_scored = True

        terminated = bool(self._goal_scored or fell)
        reason = "success" if self._goal_scored else ("fell" if fell else None)
        return StepResult(
            observation=self._observe(None),
            reward=float(bx - 0.5) + (10.0 if self._goal_scored else (-5.0 if fell else 0.0)),
            terminated=terminated,
            termination_reason=reason,
            truncated=False,
            info={
                "success": self._goal_scored,
                "fell": fell,
                "ball_x": float(bx),
                "gravity_z": gz,
                "kicking": self._kicking,
            },
        )

    def _observe(self, instruction: str | None) -> Observation:
        assert self._qpos_adr is not None and self._dof_adr is not None
        rot = self._data.xmat[self._trunk_id].reshape(3, 3)
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        grav = (rot.T @ np.array([0.0, 0.0, -1.0])).astype(np.float64)

        images: dict[str, np.ndarray] = {}
        if self._render_cameras and self._renderer is not None and self._cam is not None:
            tx, ty, _ = self._data.xpos[self._trunk_id]
            bx, by, _ = self._data.xpos[self._ball_id]
            self._cam.lookat = [0.5 * (tx + bx), 0.5 * (ty + by), 0.14]
            self._renderer.update_scene(self._data, camera=self._cam)
            images["overhead"] = self._renderer.render()

        return Observation(
            images=images,
            state={
                "joint_pos": self._data.qpos[self._qpos_adr].astype(np.float64).copy(),
                "joint_vel": self._data.qvel[self._dof_adr].astype(np.float64).copy(),
                "trunk_pos": self._data.xpos[self._trunk_id].astype(np.float64).copy(),
                "trunk_yaw": np.array([yaw], dtype=np.float64),
                "projected_gravity": grav,
                "ball_pos": self._data.xpos[self._ball_id].astype(np.float64).copy(),
            },
            instruction=instruction,
        )

    def park(self) -> None:
        if self._model is not None and self._velstand is not None:
            zero13 = np.zeros(13, dtype=np.float32)
            for _ in range(5):
                self._sim_tick_50hz(self._velstand, zero13)

    def close(self) -> None:
        if self._renderer is not None:
            self._renderer.close()
            self._renderer = None


class MicroduckRobotdEmbodiment(EmbodimentBase):
    """Physical Pollen Microduck embodiment wrapping daemon-v0.24+ ``PollenRobotdClient``.

    Implements pre-flight health checks (``robot.health`` + ``robot.modelApi``), human
    gamepad yield safety (``is_pad_driving``), and safe ``park()`` / ``close()`` cleanup.
    """

    def __init__(self, *, endpoint: str = "/run/robotd.sock", client_name: str = "inspect-robots") -> None:
        self._client = PollenRobotdClient(endpoint=endpoint)
        self._client_name = client_name

        state_spec = StateSpec(
            fields=(
                StateField(key="joint_pos", shape=(14,), unit="rad"),
                StateField(key="joint_vel", shape=(14,), unit="rad/s"),
                StateField(key="projected_gravity", shape=(3,), unit="unit"),
            )
        )

        self.info = EmbodimentInfo(
            name="microduck-robotd",
            action_space=Box(
                shape=(7,),
                low=CMD_LOW.copy(),
                high=CMD_HIGH.copy(),
                semantics=ActionSemantics(
                    control_mode="joint_vel",
                    rotation_repr="none",
                    gripper="none",
                    frame="base",
                    dim_labels=CMD_DIM_LABELS,
                ),
            ),
            observation_space=ObservationSpace(
                cameras=(),
                state_keys=state_spec.keys,
                state=state_spec,
            ),
            control_hz=10.0,
            is_simulated=False,
            capabilities=frozenset({SELF_PACED}),
            docs=MICRODUCK_DOCS,
            environment_id=f"pollen-robotd:{endpoint}",
            environment_revision="daemon-v0.24.1",
            morphology="pollen-microduck-14dof",
        )

    def health(self) -> HealthReport:
        connected = self._client.is_connected or self._client.connect(timeout=1.0)
        checks = [HealthCheck(name="robotd_socket", ok=connected, detail=self._client.endpoint)]
        if connected:
            api = self._client.get_model_api()
            checks.append(HealthCheck(name="robotd_model_api", ok=(api is not None), detail=f"api={api}"))
        return HealthReport(checks=tuple(checks))

    def reset(self, scene: Scene, *, seed: int | None = None) -> Observation:
        if not self._client.is_connected:
            self._client.connect(timeout=2.0)
        self._client.hello(self._client_name)
        self._client.enable(True)
        self._client.stop()
        return self._observe(scene.instruction)

    def step(self, action: Action) -> StepResult:
        vec = np.clip(np.asarray(action.data, dtype=np.float64).reshape(7), CMD_LOW, CMD_HIGH)
        yielded = self._client.is_pad_driving()
        if not yielded:
            self._client.move(float(vec[0]), float(vec[1]), float(vec[2]))
            self._client.head(float(vec[3]), float(vec[4]), float(vec[5]), float(vec[6]))
        return StepResult(
            observation=self._observe(None),
            reward=0.0,
            terminated=False,
            truncated=False,
            info={"pad_yielded": yielded},
        )

    def _observe(self, instruction: str | None) -> Observation:
        st = self._client.last_state or {}
        parsed = parse_pollen_robot_state(st)
        raw_q = parsed["joint_positions"]
        raw_dq = parsed["joint_velocities"]
        if raw_q is not None and len(raw_q) >= 14:
            qpos = np.asarray(raw_q[:14], dtype=np.float64)
        else:
            qpos = np.asarray(st.get("joint_pos", np.zeros(14)), dtype=np.float64)[:14]
        if raw_dq is not None and len(raw_dq) >= 14:
            qvel = np.asarray(raw_dq[:14], dtype=np.float64)
        else:
            qvel = np.asarray(st.get("joint_vel", np.zeros(14)), dtype=np.float64)[:14]
        grav = np.asarray(parsed["gravity"], dtype=np.float64)[:3]
        return Observation(
            images={},
            state={
                "joint_pos": qpos,
                "joint_vel": qvel,
                "projected_gravity": grav,
            },
            instruction=instruction,
        )

    def park(self) -> None:
        if self._client.is_connected:
            self._client.stop()

    def close(self) -> None:
        self.park()
        self._client.close()


class MicroduckSoccerPolicy:
    """Closed-loop DuckBrain soccer policy compatible with ``inspect_robots.eval``."""

    name = "duckbrain-soccer"

    def __init__(self) -> None:
        from inspect_robots.policy import PolicyConfig, PolicyInfo

        self.config = PolicyConfig()
        self.info = PolicyInfo(
            name=self.name,
            action_space=Box(
                shape=(7,),
                low=CMD_LOW.copy(),
                high=CMD_HIGH.copy(),
                semantics=ActionSemantics(
                    control_mode="joint_vel",
                    rotation_repr="none",
                    gripper="none",
                    frame="base",
                    dim_labels=CMD_DIM_LABELS,
                ),
            ),
            observation_space=ObservationSpace(
                state_keys=frozenset({"trunk_pos", "trunk_yaw", "ball_pos"}),
            ),
        )

    def reset(self, instruction: str | None = None) -> None:
        return None

    def act(self, obs: Observation) -> ActionChunk:
        tx, ty, _ = obs.state["trunk_pos"]
        yaw = float(obs.state["trunk_yaw"][0])
        bx, by, _ = obs.state["ball_pos"]

        dx = (bx - 0.092) - tx
        dy = (by - 0.042) - ty
        c, s = math.cos(yaw), math.sin(yaw)
        err_fwd = c * dx + s * dy
        err_lat = -s * dx + c * dy
        dist = math.hypot(dx, dy)
        des_yaw = 0.0 if dist < 0.12 else math.atan2(dy, dx)
        err_yaw = math.atan2(math.sin(des_yaw - yaw), math.cos(des_yaw - yaw))
        head_yaw = float(np.clip(math.atan2(by - ty, bx - tx) - yaw, -0.8, 0.8))

        cmd = np.array(
            [
                float(np.clip(2.4 * err_fwd, -0.35, 0.50)),
                float(np.clip(2.0 * err_lat, -0.25, 0.25)),
                float(np.clip(2.2 * err_yaw, -0.8, 0.8)),
                0.0,
                0.25,
                head_yaw,
                0.0,
            ],
            dtype=np.float64,
        )
        return ActionChunk(actions=(Action(data=cmd),))


def make_microduck_soccer_task(max_steps: int = 80) -> Task:
    """Create a reproducible Inspect Robots Task for the Microduck real-physics soccer goal."""
    return Task(
        name="microduck-soccer-goal",
        scenes=(
            Scene(
                id="microduck-soccer-pitch",
                instruction="Walk to the orange soccer ball, align your left foot, and kick it past x=1.50m.",
            ),
        ),
        scorer="success_at_end",
        max_steps=max_steps,
    )
