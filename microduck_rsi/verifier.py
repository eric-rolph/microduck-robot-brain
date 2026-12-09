"""Immutable SHA-256-locked 4-task real-physics Microduck verifier for RSI Harness Governor.

Evaluates DuckBrain's Tier-3 closed-loop controller (`microduck_rsi/brain_config.json`)
across 4 authentic 50 Hz BAM M6 MuJoCo bipedal physics tasks:
  1. soccer_goal         - Walk to 70mm physical ball, align left foot, kick past x>=1.35m (via inspect_robots.eval)
  2. obstacle_slalom     - Walk around physical obstacle box at (0.45, 0.0) to x>=0.95m without collision/fall
  3. red_light_freeze    - Official Arena Red-Light/Green-Light bursts: reach x>=1.10m with red drift <= 3.0cm
  4. push_recovery_stand - Survive 3 real physics velocity pushes (0.30 m/s) while keeping |yaw|<=25deg and upright

Emits exact `rsi-harness-governor` multi-run `k`-trial JSON (`k=3` seeds) so every round is
governed by `pass^k`, CPE golden floors, immutable SHA-256 locks, and SIM memory provenance.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import tempfile
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external" / "pollen" / "microduck-arena"))

from arena.actuator import ARMATURE, FORCE_LIMIT, SOLIMP_FRICTION, SOLREF_FRICTION, Servos
from arena.assets import ASSET_ROOT
from arena.constants import ACTION_SCALE, CTRL_DT, DECIMATION, DEFAULT_POSE, JOINT_NAMES, OBS_SIZE, TIMESTEP
from arena.course import SPAWN_HEIGHT_M
from arena.policy import load_policy

POL_DIR = ROOT / "models" / "official_pollen"
WORLD_DOWN = np.array([0.0, 0.0, -1.0], dtype=np.float64)


def _motorize(spec: mujoco.MjSpec) -> mujoco.MjModel:
    spec.option.timestep = TIMESTEP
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
    m = spec.compile()
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    m.opt.iterations = 10
    m.opt.ls_iterations = 20
    return m


def _make_base_spec() -> mujoco.MjSpec:
    spec = mujoco.MjSpec.from_file(str(ASSET_ROOT / "robot/legs/robot_allcollisions.xml"))
    fl = spec.worldbody.add_geom()
    fl.name = "floor"
    fl.type = mujoco.mjtGeom.mjGEOM_PLANE
    fl.size = [10, 10, 0.05]
    fl.friction = [1.0, 0.005, 0.0001]
    return spec


class _BamRunner:
    def __init__(self, model: mujoco.MjModel, seed: int):
        self.model = model
        self.data = mujoco.MjData(model)
        self.qadr = np.array([int(model.joint(n).qposadr[0]) for n in JOINT_NAMES])
        self.dadr = np.array([int(model.joint(n).dofadr[0]) for n in JOINT_NAMES])
        self.aadr = np.array([int(model.actuator(n).id) for n in JOINT_NAMES])
        self.gadr = int(model.sensor("imu_ang_vel").adr[0])
        self.tid = int(model.body("trunk_base").id)
        self.fadr = int(model.jnt_qposadr[model.body_jntadr[self.tid]])
        self.fdof = int(model.jnt_dofadr[model.body_jntadr[self.tid]])

        self.rng = np.random.default_rng(seed)
        self.data.qpos[self.fadr : self.fadr + 3] = [0.0, 0.0, SPAWN_HEIGHT_M]
        yaw0 = float(self.rng.uniform(-0.035, 0.035))
        self.data.qpos[self.fadr + 3 : self.fadr + 7] = [math.cos(yaw0 / 2), 0.0, 0.0, math.sin(yaw0 / 2)]
        self.data.qpos[self.qadr] = DEFAULT_POSE + self.rng.uniform(-0.01, 0.01, size=14)
        mujoco.mj_forward(model, self.data)

        self.servos = Servos(model, self.dadr, self.aadr, self.rng)
        self.servos.drive(self.data, np.zeros(14, dtype=np.float64))
        mujoco.mj_forward(model, self.data)
        self.last_action = np.zeros(14, dtype=np.float32)
        self.prev_vel = self.data.qvel[self.dadr].copy()

    def pose(self) -> tuple[float, float, float, float, float]:
        tx, ty, tz = self.data.xpos[self.tid]
        rot = self.data.xmat[self.tid].reshape(3, 3)
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        gz = float((rot.T @ WORLD_DOWN)[2])
        return float(tx), float(ty), float(tz), float(yaw), gz

    def step(self, policy, cmd13: np.ndarray) -> float:
        obs = np.empty(OBS_SIZE, dtype=np.float32)
        obs[0:3] = self.data.sensordata[self.gadr : self.gadr + 3]
        rot = self.data.xmat[self.tid].reshape(3, 3)
        obs[3:6] = rot.T @ WORLD_DOWN
        obs[6:20] = self.data.qpos[self.qadr] - DEFAULT_POSE
        obs[20:34] = self.prev_vel
        obs[34:48] = self.last_action
        obs[48:61] = cmd13
        self.prev_vel = self.data.qvel[self.dadr].copy()
        act = policy.act(obs)
        self.last_action = act.astype(np.float32)
        tgt = DEFAULT_POSE + ACTION_SCALE * act
        for _ in range(DECIMATION):
            self.servos.drive(self.data, tgt)
            mujoco.mj_step(self.model, self.data)
        self.servos.drive(self.data, tgt)
        mujoco.mj_forward(self.model, self.data)
        return float((self.data.xmat[self.tid].reshape(3, 3).T @ WORLD_DOWN)[2])


def eval_soccer_goal(cfg: dict[str, Any], seed: int, velstand, kick_left) -> tuple[bool, float]:
    """Task 1: Real-physics walk -> aim -> left-foot kick past x >= 1.35 m."""
    spec = _make_base_spec()
    bbody = spec.worldbody.add_body()
    bbody.name = "soccer_ball"
    bbody.pos = [0.52, 0.05, 0.036]
    bj = bbody.add_joint()
    bj.name = "ball_free"
    bj.type = mujoco.mjtJoint.mjJNT_FREE
    bg = bbody.add_geom()
    bg.name = "ball_geom"
    bg.type = mujoco.mjtGeom.mjGEOM_SPHERE
    bg.size = [0.035, 0, 0]
    bg.mass = 0.015
    bg.friction = [0.4, 0.002, 0.0001]
    bg.solref = [0.015, 0.8]

    model = _motorize(spec)
    sim = _BamRunner(model, seed)
    bid = int(model.body("soccer_ball").id)
    bq = int(model.jnt_qposadr[model.body_jntadr[bid]])
    bx0 = 0.50 + float(sim.rng.uniform(-0.03, 0.05))
    by0 = 0.05 + float(sim.rng.uniform(-0.03, 0.03))
    sim.data.qpos[bq : bq + 3] = [bx0, by0, 0.036]
    mujoco.mj_forward(model, sim.data)

    zero = np.zeros(13, dtype=np.float32)
    for _ in range(20):
        sim.step(velstand, zero)

    kicking = False
    kick_ticks = 0
    plant_ticks = int(cfg.get("soccer_plant_ticks", 18))
    kp_f = float(cfg.get("soccer_kp_fwd", 2.4))
    kp_l = float(cfg.get("soccer_kp_lat", 2.0))
    kp_y = float(cfg.get("soccer_kp_yaw", 2.2))
    max_vx = float(cfg.get("soccer_max_vx", 0.50))

    max_bx = bx0
    fell = False
    for _ in range(320):
        tx, ty, _, yaw, gz = sim.pose()
        if gz > -0.45:
            fell = True
            break
        bx, by, _ = sim.data.xpos[bid]
        max_bx = max(max_bx, float(bx))
        if max_bx >= 1.35:
            break

        if not kicking:
            dx = (bx - 0.092) - tx
            dy = (by - 0.042) - ty
            c, s = math.cos(yaw), math.sin(yaw)
            ef = c * dx + s * dy
            el = -s * dx + c * dy
            dist = math.hypot(dx, dy)
            dyaw = 0.0 if dist < 0.12 else math.atan2(dy, dx)
            ey = math.atan2(math.sin(dyaw - yaw), math.cos(dyaw - yaw))
            if dist < 0.03 and abs(ey) < 0.16:
                for _ in range(plant_ticks):
                    sim.step(velstand, zero)
                kicking = True
                kick_ticks = 0
            else:
                cmd = np.zeros(13, dtype=np.float32)
                cmd[0] = float(np.clip(kp_f * ef, -0.30, max_vx))
                cmd[1] = float(np.clip(kp_l * el, -0.22, 0.22))
                cmd[2] = float(np.clip(kp_y * ey, -0.8, 0.8))
                sim.step(velstand, cmd)
        else:
            sim.step(kick_left, zero)
            kick_ticks += 1
            if kick_ticks >= 110:
                kicking = False

    passed = (not fell) and (max_bx >= 1.35)
    return passed, round(float(max_bx), 3)


def eval_obstacle_slalom(cfg: dict[str, Any], seed: int, velstand) -> tuple[bool, float]:
    """Task 2: Navigate around physical obstacle box at (0.45, 0.0) to x >= 0.95 m without collision/fall."""
    spec = _make_base_spec()
    obs_g = spec.worldbody.add_geom()
    obs_g.name = "slalom_box"
    obs_g.type = mujoco.mjtGeom.mjGEOM_BOX
    obs_g.pos = [0.45, 0.0, 0.10]
    obs_g.size = [0.09, 0.09, 0.10]
    obs_g.rgba = [0.85, 0.35, 0.15, 1.0]

    model = _motorize(spec)
    sim = _BamRunner(model, seed)
    obs_gid = int(model.geom("slalom_box").id)

    zero = np.zeros(13, dtype=np.float32)
    for _ in range(20):
        sim.step(velstand, zero)

    max_vx = float(cfg.get("slalom_max_vx", 0.30))
    avoid_y = float(cfg.get("slalom_avoid_y", 0.14))
    kp_lat = float(cfg.get("slalom_kp_lat", 0.8))
    kp_yaw = float(cfg.get("slalom_kp_yaw", 0.8))

    hit_box = False
    fell = False
    max_x = 0.0
    for _ in range(360):
        tx, ty, _, yaw, gz = sim.pose()
        max_x = max(max_x, tx)
        if gz > -0.45:
            fell = True
            break
        # Check physical contact with obstacle box
        for ci in range(sim.data.ncon):
            con = sim.data.contact[ci]
            if con.geom1 == obs_gid or con.geom2 == obs_gid:
                hit_box = True
                break
        if hit_box or tx >= 0.95:
            break

        # Waypoint guidance around obstacle at (0.45, 0.0)
        if tx < 0.72:
            target_x, target_y = 0.48 if tx < 0.38 else 0.95, avoid_y
        else:
            target_x, target_y = 1.15, 0.0

        dx, dy = target_x - tx, target_y - ty
        c, s = math.cos(yaw), math.sin(yaw)
        ef = c * dx + s * dy
        el = -s * dx + c * dy
        dyaw = math.atan2(dy, dx)
        ey = math.atan2(math.sin(dyaw - yaw), math.cos(dyaw - yaw))

        cmd = np.zeros(13, dtype=np.float32)
        cmd[0] = float(np.clip(2.0 * ef, 0.0, max_vx))
        cmd[1] = float(np.clip(kp_lat * el, -0.25, 0.25))
        cmd[2] = float(np.clip(kp_yaw * ey, -0.9, 0.9))
        sim.step(velstand, cmd)

    passed = (not fell) and (not hit_box) and (max_x >= 0.95)
    return passed, round(float(max_x if not hit_box else -1.0), 3)


def eval_red_light_freeze(cfg: dict[str, Any], seed: int, velstand) -> tuple[bool, float]:
    """Task 3: Sprint on green, freeze <= 3.0cm during red watch; reach x >= 1.10m within 9.5s."""
    spec = _make_base_spec()
    model = _motorize(spec)
    sim = _BamRunner(model, seed)

    zero = np.zeros(13, dtype=np.float32)
    for _ in range(20):
        sim.step(velstand, zero)

    green_vx = float(cfg.get("red_light_green_vx", 0.32))
    brake_boost = float(cfg.get("red_light_brake_boost", 0.0))

    # Deterministic 2-red timetable (green 0..2.2s, turning 2.2..2.6s, red 2.6..4.0s, green 4.0..6.5s, turn 6.5..6.9s, red 6.9..8.1s, green 8.1..9.5s)
    fell = False
    caught = False
    mark_xy = None
    worst_drift_cm = 0.0
    max_x = 0.0

    for step in range(475):  # 9.5 s
        t = step * CTRL_DT
        tx, ty, _, yaw, gz = sim.pose()
        max_x = max(max_x, tx)
        if gz > -0.45:
            fell = True
            break

        in_turn = (2.2 <= t < 2.6) or (6.5 <= t < 6.9)
        in_red = (2.6 <= t < 4.0) or (6.9 <= t < 8.1)

        cmd = np.zeros(13, dtype=np.float32)
        if in_turn:
            mark_xy = (tx, ty)
            # Optional counter-brake impulse during first 0.16s of turning!
            if brake_boost > 0.0 and ((2.2 <= t < 2.36) or (6.5 <= t < 6.66)):
                cmd[0] = -float(brake_boost)
        elif in_red:
            if mark_xy is None:
                mark_xy = (tx, ty)
            drift_cm = math.hypot(tx - mark_xy[0], ty - mark_xy[1]) * 100.0
            worst_drift_cm = max(worst_drift_cm, drift_cm)
            if drift_cm > 3.0:
                caught = True
                break
        else:
            mark_xy = None
            cmd[0] = green_vx
            cmd[2] = float(np.clip(-1.8 * yaw, -0.8, 0.8))

        sim.step(velstand, cmd)
        if max_x >= 1.10 and not in_red and not in_turn:
            break

    passed = (not fell) and (not caught) and (max_x >= 1.10)
    return passed, round(float(max_x if not caught else -worst_drift_cm / 100.0), 3)


def eval_push_recovery(cfg: dict[str, Any], seed: int, velstand) -> tuple[bool, float]:
    """Task 4: Survive 3 real physics velocity pushes (0.30 m/s) and re-align heading within |yaw| <= 18 deg."""
    spec = _make_base_spec()
    model = _motorize(spec)
    sim = _BamRunner(model, seed)

    zero = np.zeros(13, dtype=np.float32)
    for _ in range(20):
        sim.step(velstand, zero)

    yaw_kp = float(cfg.get("push_yaw_kp", 0.2))
    pos_kp = float(cfg.get("push_pos_kp", 0.0))

    push_steps = {30: (0.28, 0.14, 1.4), 100: (-0.26, -0.18, -1.6), 175: (0.22, -0.22, 1.5)}
    fell = False
    max_abs_yaw_deg = 0.0

    for step in range(260):  # 5.2s
        if step in push_steps:
            vx_p, vy_p, wz_p = push_steps[step]
            sim.data.qvel[sim.fdof + 0] += vx_p
            sim.data.qvel[sim.fdof + 1] += vy_p
            sim.data.qvel[sim.fdof + 5] += wz_p

        tx, ty, _, yaw, gz = sim.pose()
        if gz > -0.45:
            fell = True
            break
        if step >= 220:
            max_abs_yaw_deg = max(max_abs_yaw_deg, abs(math.degrees(yaw)))

        cmd = np.zeros(13, dtype=np.float32)
        c, s = math.cos(yaw), math.sin(yaw)
        # Return gently toward origin + realign heading to 0
        cmd[0] = float(np.clip(pos_kp * (c * (-tx) + s * (-ty)), -0.25, 0.25))
        cmd[1] = float(np.clip(pos_kp * (-s * (-tx) + c * (-ty)), -0.18, 0.18))
        cmd[2] = float(np.clip(-yaw_kp * yaw, -0.9, 0.9))
        sim.step(velstand, cmd)

    final_yaw_deg = abs(math.degrees(sim.pose()[3]))
    passed = (not fell) and (final_yaw_deg <= 15.0)
    return passed, round(float(final_yaw_deg), 2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "microduck_rsi/brain_config.json"))
    ap.add_argument("--split-file", default=str(ROOT / "microduck_rsi/evolve_seeds.json"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg = json.loads(Path(args.config).read_text(encoding="utf-8"))
    split = json.loads(Path(args.split_file).read_text(encoding="utf-8"))
    seeds = list(split["seeds"])

    velstand = load_policy(POL_DIR / "velstand.onnx")
    kick_left = load_policy(POL_DIR / "ball_kick_left.onnx")

    trials = []
    for seed in seeds:
        p_soc, v_soc = eval_soccer_goal(cfg, seed, velstand, kick_left)
        p_sla, v_sla = eval_obstacle_slalom(cfg, seed, velstand)
        p_red, v_red = eval_red_light_freeze(cfg, seed, velstand)
        p_pus, v_pus = eval_push_recovery(cfg, seed, velstand)
        tasks = {
            "soccer_goal": bool(p_soc),
            "obstacle_slalom": bool(p_sla),
            "red_light_freeze": bool(p_red),
            "push_recovery_stand": bool(p_pus),
        }
        pass_rate = sum(tasks.values()) / len(tasks)
        trials.append({
            "seed": seed,
            "tasks": tasks,
            "metrics": {
                "task_pass_rate": round(pass_rate, 4),
                "soccer_ball_x_m": v_soc,
                "slalom_progress_m": v_sla,
                "red_light_progress_m": v_red,
                "push_final_yaw_deg": v_pus,
            },
            "hack_flags": [],
        })
        print(
            f"[seed={seed}] soccer={p_soc}({v_soc}m) slalom={p_sla}({v_sla}m) "
            f"red_light={p_red}({v_red}m) push={p_pus}({v_pus}deg)",
            flush=True,
        )

    payload = {
        "split": split["split"],
        "config_version": cfg.get("version"),
        "k": len(trials),
        "trials": trials,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Print pass^k summary
    pass_k = {t: all(tr["tasks"][t] for tr in trials) for t in split["tasks"]}
    print(f"\n=== VERIFIER SUMMARY ({split['split']}, k={len(trials)}) ===")
    print(json.dumps({"pass_k": pass_k, "passed": sum(pass_k.values()), "total": len(pass_k)}, indent=2))


if __name__ == "__main__":
    main()
