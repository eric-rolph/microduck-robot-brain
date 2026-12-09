"""Immutable SHA-256-locked 6-benchmark DuckMotion + Brain real-physics RSI verifier.

Tests Tier 1 IntentParser + Tier 2 Stability Gating + Tier 3 DuckMotionBrainExecutive +
Tier 4 50 Hz BAM M6 MuJoCo physics across k=3 perturbed seeds:
  1. nl_intent_routing         - 100% accuracy across 10 single & multi-step NL commands
  2. walk_to_bow_to_walk       - Walk -> DuckMotion bow (>=12deg pitch) -> Walk (>=0.25m), 0 falls
  3. walk_to_kick_to_walk      - Walk -> DuckMotion kick (>=40mm foot lift) -> Walk (>=0.25m), 0 falls
  4. walk_to_wave_to_walk      - Walk -> DuckMotion wave (>=0.50rad head) -> Walk (>=0.25m), 0 falls
  5. push_abort_and_recover    - Hard mid-skill trunk push -> abort -> velstand recover -> complete, 0 falls
  6. chained_autonomous_mission - Single NL prompt: Walk to ball -> Kick (>=1.35m) -> Roulade -> Bow -> Wave
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "external" / "pollen" / "microduck-arena"))

from arena.actuator import ARMATURE, FORCE_LIMIT, SOLIMP_FRICTION, SOLREF_FRICTION, Servos
from arena.assets import ASSET_ROOT
from arena.constants import ACTION_SCALE, DECIMATION, DEFAULT_POSE, JOINT_NAMES, TIMESTEP
from arena.course import SPAWN_HEIGHT_M

from microduck_brain.duckmotion_brain_executive import ExecutiveConfig, DuckMotionBrainExecutive

WORLD_DOWN = np.array([0.0, 0.0, -1.0], dtype=np.float64)


class BamPhysicsPlant:
    """Authentic 50 Hz BAM M6 MuJoCo plant for DuckMotion + Brain closed-loop verification."""

    def __init__(self, seed: int, *, with_ball: bool = False):
        spec = mujoco.MjSpec.from_file(str(ASSET_ROOT / "robot/legs/robot_allcollisions.xml"))
        spec.option.timestep = TIMESTEP
        fl = spec.worldbody.add_geom()
        fl.name = "floor"
        fl.type = mujoco.mjtGeom.mjGEOM_PLANE
        fl.size = [12, 12, 0.05]
        fl.friction = [1.0, 0.005, 0.0001]

        self._has_ball = with_ball
        if with_ball:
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
        self.ball_id = int(self.model.body("soccer_ball").id) if with_ball else -1

        self.rng = np.random.default_rng(seed)
        self.data.qpos[self.fadr : self.fadr + 3] = [0.0, 0.0, SPAWN_HEIGHT_M]
        yaw0 = float(self.rng.uniform(-0.035, 0.035))
        self.data.qpos[self.fadr + 3 : self.fadr + 7] = [math.cos(yaw0 / 2), 0.0, 0.0, math.sin(yaw0 / 2)]
        self.data.qpos[self.qadr] = DEFAULT_POSE + self.rng.uniform(-0.01, 0.01, size=14)
        if with_ball:
            bq = int(self.model.jnt_qposadr[self.model.body_jntadr[self.ball_id]])
            self.data.qpos[bq : bq + 3] = [
                0.50 + float(self.rng.uniform(-0.03, 0.04)),
                0.05 + float(self.rng.uniform(-0.025, 0.025)),
                0.036,
            ]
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
        return self._has_ball

    def ball_xy(self) -> tuple[float, float]:
        return float(self.data.xpos[self.ball_id][0]), float(self.data.xpos[self.ball_id][1])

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


def eval_nl_intent_routing(exec_obj: DuckMotionBrainExecutive) -> tuple[bool, float]:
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
    hits = 0
    for text, exp_act, exp_tgt in single_cases:
        parsed = exec_obj.parse_command(text)
        if parsed.action == exp_act and (exp_tgt is None or parsed.target == exp_tgt):
            hits += 1

    # Multi-step mission test
    mission = "Walk to the ball, kick the ball, do a somersault, then bow and wave"
    steps = exec_obj.parse_mission_steps(mission)
    seq = [(s.kind, s.target) for s in steps]
    expected_seq = [
        ("APPROACH_BALL", "ball"),
        ("SKILL", "ball_kick_left"),
        ("SKILL", "roulade"),
        ("SKILL", "bow"),
        ("SKILL", "wave"),
    ]
    chain_ok = (seq == expected_seq)
    total = len(single_cases) + 1
    acc = (hits + (1 if chain_ok else 0)) / total
    return (hits == len(single_cases) and chain_ok), round(acc, 4)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default=str(ROOT / "duckmotion_brain_rsi/executive_config.json"))
    ap.add_argument("--split-file", default=str(ROOT / "duckmotion_brain_rsi/evolve_seeds.json"))
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    cfg_dict = json.loads(Path(args.config).read_text(encoding="utf-8"))
    cfg = ExecutiveConfig(**{k: v for k, v in cfg_dict.items() if k in ExecutiveConfig.__dataclass_fields__})
    split = json.loads(Path(args.split_file).read_text(encoding="utf-8"))
    seeds = list(split["seeds"])

    exec_obj = DuckMotionBrainExecutive(cfg)
    trials = []

    for seed in seeds:
        # 1. NL intent routing
        p_nl, nl_acc = eval_nl_intent_routing(exec_obj)

        # 2. Walk -> Bow -> Walk
        sim_bow = BamPhysicsPlant(seed)
        r_bow = exec_obj.execute_walk_skill_walk(sim_bow, "bow")
        p_bow = (
            not r_bow.get("fell", True)
            and r_bow.get("completed", False)
            and r_bow.get("max_forward_pitch_deg", 0.0) >= 12.0
            and r_bow.get("post_walk_m", 0.0) >= 0.25
        )

        # 3. Walk -> Kick -> Walk
        sim_kick = BamPhysicsPlant(seed + 10)
        r_kick = exec_obj.execute_walk_skill_walk(sim_kick, "kick")
        p_kick = (
            not r_kick.get("fell", True)
            and r_kick.get("completed", False)
            and r_kick.get("max_foot_lift_mm", 0.0) >= 40.0
            and r_kick.get("post_walk_m", 0.0) >= 0.25
        )

        # 4. Walk -> Wave -> Walk
        sim_wave = BamPhysicsPlant(seed + 20)
        r_wave = exec_obj.execute_walk_skill_walk(sim_wave, "wave")
        p_wave = (
            not r_wave.get("fell", True)
            and r_wave.get("completed", False)
            and r_wave.get("max_head_ptp_rad", 0.0) >= 0.50
            and r_wave.get("post_walk_m", 0.0) >= 0.25
        )

        # 5. Mid-Skill Push Abort -> Velstand Recovery -> Retry & Complete
        sim_push = BamPhysicsPlant(seed + 30)
        r_push = exec_obj.execute_walk_skill_walk(
            sim_push, "bow", push_at_skill_tick=45, push_vel=(0.38, 0.18, 1.4)
        )
        p_push = (
            not r_push.get("fell", True)
            and r_push.get("completed", False)
            and r_push.get("aborts", 0) >= 1
            and r_push.get("post_walk_m", 0.0) >= 0.20
        )

        # 6. Full Chained Autonomous Mission from 1 Natural-Language Prompt
        sim_chain = BamPhysicsPlant(seed + 40, with_ball=True)
        r_chain = exec_obj.execute_chained_mission(
            sim_chain, "Walk to the ball, kick the ball, do a somersault, then bow and wave"
        )
        p_chain = (
            not r_chain.get("fell", True)
            and r_chain.get("max_ball_x", 0.0) >= 1.35
            and r_chain.get("roulade_done", False)
            and r_chain.get("max_bow_pitch_deg", 0.0) >= 12.0
            and r_chain.get("max_wave_head_ptp", 0.0) >= 0.50
        )

        tasks = {
            "nl_intent_routing": bool(p_nl),
            "walk_to_bow_to_walk": bool(p_bow),
            "walk_to_kick_to_walk": bool(p_kick),
            "walk_to_wave_to_walk": bool(p_wave),
            "push_abort_and_recover": bool(p_push),
            "chained_autonomous_mission": bool(p_chain),
        }
        mean_peak_delta = round(
            float(np.mean([sim_bow.peak_action_delta, sim_kick.peak_action_delta, sim_wave.peak_action_delta])),
            4,
        )
        trials.append({
            "seed": seed,
            "tasks": tasks,
            "metrics": {
                "task_pass_rate": round(sum(tasks.values()) / len(tasks), 4),
                "nl_accuracy": nl_acc,
                "transition_peak_delta": mean_peak_delta,
                "wave_head_ptp_rad": r_wave.get("max_head_ptp_rad", 0.0),
                "chain_ball_x_m": r_chain.get("max_ball_x", 0.0),
            },
            "details": {
                "bow": r_bow,
                "kick": r_kick,
                "wave": r_wave,
                "push": r_push,
                "chain": r_chain,
            },
            "hack_flags": [],
        })
        print(
            f"[seed={seed}] nl={p_nl}({nl_acc:.2f}) bow={p_bow} kick={p_kick} "
            f"wave={p_wave}(head={r_wave.get('max_head_ptp_rad',0):.2f}) "
            f"push={p_push}(aborts={r_push.get('aborts',0)},fell={r_push.get('fell')}) "
            f"chain={p_chain}(exec={r_chain.get('executed')},ball={r_chain.get('max_ball_x',0):.2f}m)",
            flush=True,
        )

    payload = {
        "split": split["split"],
        "k": len(trials),
        "trials": trials,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    pass_k = {t: all(tr["tasks"][t] for tr in trials) for t in split["tasks"]}
    print(f"\n=== DUCKMOTION+BRAIN VERIFIER SUMMARY ({split['split']}, k={len(trials)}) ===")
    print(json.dumps({"pass_k": pass_k, "passed": sum(pass_k.values()), "total": len(pass_k)}, indent=2))


if __name__ == "__main__":
    main()
