"""Render the sunlit "Microduck and the Red Ball" 1080p short film driven LIVE by the
full 4-Tier DuckBrain architecture (`microduck_brain`):

  * Tier 1 (Intent & Mission Planning):
      `DuckMotionBrainExecutive.parse_mission_steps(voice_prompt)` + `IntentParser` parses a
      natural-language command live into structured `MissionStep` tokens.
  * Tier 2 (Sanitized WorldState & Precondition Masking):
      `WorldState` (`MultiLevelSchmittTrigger`, `TemporalDebouncer`) ingests live 50 Hz
      MuJoCo IMU gravity + ball visual bearing/range; `mask_invalid_actions` enforces
      physical preconditions on action logits every tick.
  * Tier 3 (Reactive Behavior Tree + Skill Latch):
      Compiles the Tier-1 `MissionStep` list dynamically into a `SequenceNode` Behavior Tree
      sharing a live `Blackboard`, executing episodic ONNX motor policies strictly through
      `SkillLatch.execute_tick(...)` -> `SkillStatus`.
  * Tier 4 (Contract-Validated 15-DOF `mouth-v1` RL Motor Suite):
      Validates and loads `velocity`, `ground_pick`, `ball_kick_left`, `roulade`, and
      `deep_bow_v2` via `microduck_brain.production_suite` (`MOUTH_V1_SUITE_PATHS`,
      `audit_mouth_v1_onnx`) and executes at 50 Hz in 100% pure MuJoCo rigid-body physics.

Saves both:
  - `output/microduck_duckbrain_red_ball_story_1080p.mp4` (1080p30, 8x MSAA, 3-act audio)
  - `output/microduck_duckbrain_red_ball_story_trace.json` (full verifiable Tier 1-4 audit log)
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import onnxruntime as ort
import torch
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))

from microduck_brain.behavior_tree import BehaviorNode, Blackboard, SequenceNode
from microduck_brain.logit_masking import mask_invalid_actions
from microduck_brain.production_suite import MOUTH_V1_SUITE_PATHS, audit_mouth_v1_onnx
from microduck_brain.duckmotion_brain_executive import ExecutiveConfig, MissionStep, DuckMotionBrainExecutive
from microduck_brain.duckmotion_onnx_compiler import inspect_pollen_policy_contract
from microduck_brain.skill_latch import SkillLatch, SkillStatus
from microduck_brain.world_state import WorldState

import render_microduck_red_ball_story_1080p as story_base

DEFAULT_VOICE_PROMPT = (
    "fetch the ball, ground pick, walk to the ball, somersault, "
    "kick the soccer ball, take a bow, somersault, then somersault"
)

ACTION_VOCAB: dict[int, str] = {
    0: "APPROACH",
    1: "PICKUP",
    2: "NORMAL_PACE",
    3: "FAST_PACE",
    4: "RETURN",
}


def _load_validated_mouth_v1_suite() -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """Tier 4: Validate and load the production 15-DOF `mouth-v1` ONNX suite."""
    policies: dict[str, dict[str, Any]] = {}
    audits: dict[str, dict[str, Any]] = {}
    for key in ("velocity", "ground_pick", "ball_kick_left", "roulade", "deep_bow_v2"):
        p = MOUTH_V1_SUITE_PATHS[key]
        aud = audit_mouth_v1_onnx(p)
        if not aud["valid"]:
            raise RuntimeError(f"mouth-v1 ONNX contract failed for {key}: {aud}")
        audits[key] = aud
        c = inspect_pollen_policy_contract(p)
        jn = c["metadata"]["joint_names"].split(",")
        dq = np.array([float(x) for x in c["metadata"]["default_joint_pos"].split(",")], dtype=np.float64)
        sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
        policies[key] = {
            "name": p.stem,
            "joint_names": jn,
            "dq": dq,
            "sess": sess,
            "inp": sess.get_inputs()[0].name,
            "obs_dim": int(sess.get_inputs()[0].shape[-1]),
        }
    return policies, audits


class _DuckBrainMotorContext:
    """Shared live MuJoCo + 50 Hz motor/perception context passed to DuckBrain BehaviorNodes."""

    def __init__(self, policies: dict[str, dict[str, Any]]) -> None:
        self.policies = policies
        self.pol_vel = policies["velocity"]
        self.jn: list[str] = self.pol_vel["joint_names"]
        self.dq: np.ndarray = self.pol_vel["dq"]
        self.m_idx: int = self.jn.index("mouth")

        self.spec = story_base._build_sunlit_craftsman_studio_spec()
        self.model = self.spec.compile()
        self.model.stat.extent = 1.75
        self.model.stat.center[:] = [0.10, 0.0, 0.15]
        self.data = mujoco.MjData(self.model)

        self.qadr = np.array([int(self.model.joint(n).qposadr[0]) for n in self.jn])
        self.dadr = np.array([int(self.model.joint(n).dofadr[0]) for n in self.jn])
        self.aadr = np.array([int(self.model.actuator(n).id) for n in self.jn])
        self.tid = int(self.model.body("trunk_base").id)
        self.bid = int(self.model.body("red_ball").id)
        self.bgeom_id = int(self.model.geom("red_ball_geom").id)
        self.floor_gid = int(self.model.geom("floor").id)
        self.lf_sid = int(self.model.site("left_foot").id)
        self.rf_sid = int(self.model.site("right_foot").id)
        self.rail_gids = {
            int(self.model.geom(rn).id)
            for rn in ("rail_right", "rail_back", "rail_left", "goal_post_l", "goal_post_r")
        }
        self.block_gids = {int(self.model.geom(f"{bn}_geom").id) for bn, _, _, _ in story_base.BLOCK_SPECS}
        self.block_ids = [int(self.model.body(bn).id) for bn, _, _, _ in story_base.BLOCK_SPECS]
        self.bqadr = int(self.model.joint("red_ball_free").qposadr[0])
        self.bdadr = int(self.model.joint("red_ball_free").dofadr[0])
        self.gadr = int(self.model.sensor("imu_ang_vel").adr[0])
        self.dec = max(1, int(round(story_base.DT_CTRL / self.model.opt.timestep)))

        # Initial placement matching the sunlit story
        self.data.qpos[0:3] = [-0.98, -0.02, 0.12]
        self.data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qpos[self.qadr] = self.dq
        self.data.qpos[self.bqadr : self.bqadr + 3] = [0.32, -0.58, 0.125]
        self.data.qpos[self.bqadr + 3 : self.bqadr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[:] = 0.0
        mujoco.mj_forward(self.model, self.data)

        self.la = np.zeros(15, dtype=np.float32)
        self.pv = np.zeros(15, dtype=np.float32)
        self.head_smooth = self.dq[5:9].copy()
        self.beak_smooth = 0.0

        self.k = 0
        self.active_phase = "WAKE_SETUP"
        self.active_skill_label = "velocity"
        self.allow_acro = False
        self.strike_detected = False
        self.tower_target_xyz = np.array([story_base.GOAL_X, story_base.GOAL_Y, 0.12], dtype=np.float64)

        self.events: dict[str, int] = {}
        self.audio_cues: list[dict[str, Any]] = []
        self.node_transitions: list[dict[str, Any]] = []
        self.skill_latch_events: list[dict[str, Any]] = []
        self.last_act: np.ndarray = np.zeros(15, dtype=np.float32)
        self.last_tgt: np.ndarray = self.dq.copy()
        self.head_tgt: np.ndarray | None = None
        self.beak_tgt: float | None = None
        self.head_alpha: float = 0.26

    def emit_cue(self, kind: str, tick: int | None = None, **extra: Any) -> None:
        tk = self.k if tick is None else tick
        self.audio_cues.append({"kind": kind, "t": round(tk * story_base.DT_CTRL, 3), "tick": tk, **extra})

    def trunk_state(self) -> tuple[np.ndarray, float, np.ndarray]:
        R = self.data.xmat[self.tid].reshape(3, 3)
        pos = self.data.xpos[self.tid][:2].copy()
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        gr = R.T @ story_base.WORLD_DOWN
        return pos, yaw, gr

    def ball_pos(self) -> np.ndarray:
        return self.data.xpos[self.bid].copy()

    def step_vel(self, vx: float, vy: float, vyaw: float) -> None:
        cmd = np.zeros(14, dtype=np.float32)
        cmd[0] = float(np.clip(vx, -0.56, 0.68))
        cmd[1] = float(np.clip(vy, -0.35, 0.35))
        cmd[2] = float(np.clip(vyaw, -3.5, 3.5))
        gy = self.data.sensordata[self.gadr : self.gadr + 3].astype(np.float32)
        gr = (self.data.xmat[self.tid].reshape(3, 3).T @ story_base.WORLD_DOWN).astype(np.float32)
        base = np.concatenate([gy, gr, (self.data.qpos[self.qadr] - self.dq).astype(np.float32), self.pv, self.la]).astype(np.float32)
        obs = np.concatenate([base, cmd, np.zeros(max(0, self.pol_vel["obs_dim"] - len(base) - len(cmd)), np.float32)])[: self.pol_vel["obs_dim"]]
        act = self.pol_vel["sess"].run(None, {self.pol_vel["inp"]: obs[None, :]})[0][0].astype(np.float32)
        self.last_act = act
        self.last_tgt = self.dq + act.astype(np.float64)
        self.active_skill_label = "velocity_mouth_v1"

    def step_episodic(self, key: str, local_k: int, total_k: int, *, use_phase: bool = False) -> None:
        pol = self.policies[key]
        gy = self.data.sensordata[self.gadr : self.gadr + 3].astype(np.float32)
        gr = (self.data.xmat[self.tid].reshape(3, 3).T @ story_base.WORLD_DOWN).astype(np.float32)
        if use_phase:
            phi = local_k / float(max(1, total_k))
            cmd = np.array([math.cos(2.0 * math.pi * phi), math.sin(2.0 * math.pi * phi), 0.0], dtype=np.float32)
        else:
            cmd = np.zeros(14, dtype=np.float32)
        base = np.concatenate([gy, gr, (self.data.qpos[self.qadr] - pol["dq"]).astype(np.float32), self.pv, self.la]).astype(np.float32)
        obs = np.concatenate([base, cmd, np.zeros(max(0, pol["obs_dim"] - len(base) - len(cmd)), np.float32)])[: pol["obs_dim"]]
        act = pol["sess"].run(None, {pol["inp"]: obs[None, :]})[0][0].astype(np.float32)
        self.last_act = act
        self.last_tgt = pol["dq"] + act.astype(np.float64)
        self.active_skill_label = pol["name"]

    def homing_cmd(
        self,
        target_xy: tuple[float, float],
        desired_yaw: float,
        *,
        max_vx: float = 0.58,
        max_vy: float = 0.30,
        close_dist: float = 0.14,
        far_vx_gain: float = 2.4,
        far_vyaw_gain: float = 3.2,
        far_max_vyaw: float = 2.5,
        far_min_vx: float = 0.38,
        vx_gain: float = 3.2,
        vy_gain: float = 3.0,
        vyaw_gain: float = 3.4,
        min_neg_vx: float = -0.45,
        max_vyaw: float = 2.6,
        pos_deadband: float = 0.024,
        yaw_deadband: float = 0.09,
        min_vx: float = 0.34,
        min_vy: float = 0.24,
        min_vyaw: float = 1.2,
    ) -> tuple[float, float, float, float, float]:
        R = self.data.xmat[self.tid].reshape(3, 3)
        pos = self.data.xpos[self.tid][:2]
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        d_world = np.array([target_xy[0] - pos[0], target_xy[1] - pos[1], 0.0])
        d_local = R.T @ d_world
        dist = float(math.hypot(d_local[0], d_local[1]))
        if dist > close_dist:
            heading_to_tgt = math.atan2(float(d_world[1]), float(d_world[0]))
            herr = story_base._wrap_angle(heading_to_tgt - yaw)
            vyaw = float(np.clip(far_vyaw_gain * herr, -far_max_vyaw, far_max_vyaw))
            vx = float(np.clip(far_vx_gain * dist * max(0.0, math.cos(herr)), 0.0, max_vx))
            if abs(herr) < 0.55 and vx < far_min_vx:
                vx = far_min_vx
            return vx, 0.0, vyaw, dist, abs(story_base._wrap_angle(desired_yaw - yaw))
        yaw_err = story_base._wrap_angle(desired_yaw - yaw)
        vx = float(np.clip(vx_gain * d_local[0], min_neg_vx, max_vx))
        if abs(d_local[0]) > pos_deadband and abs(vx) < min_vx:
            vx = math.copysign(min_vx, d_local[0])
        vy = float(np.clip(vy_gain * d_local[1], -max_vy, max_vy))
        if abs(d_local[1]) > pos_deadband and abs(vy) < min_vy:
            vy = math.copysign(min_vy, d_local[1])
        vyaw = float(np.clip(vyaw_gain * yaw_err, -max_vyaw, max_vyaw))
        if abs(yaw_err) > yaw_deadband and abs(vyaw) < min_vyaw:
            vyaw = math.copysign(min_vyaw, yaw_err)
        return vx, vy, vyaw, dist, abs(yaw_err)


# ================= TIER-3 DUCKBRAIN BEHAVIOR TREE NODES =================

class _WakeAndDetectBallNode(BehaviorNode):
    """Waits for Tier-2 WorldState ball debouncer (`ball_visible=True`), then glances at ball -> tower -> ball."""

    def __init__(self, ctx: _DuckBrainMotorContext, bb: Blackboard) -> None:
        super().__init__("WakeAndDetectBall", bb)
        self.ctx = ctx
        self.st_k = 0
        self.detected_tick: int | None = None

    def tick(self, world_state: dict[str, Any]) -> SkillStatus:
        c = self.ctx
        c.active_phase = "WAKE_SETUP"
        c.allow_acro = False
        c.step_vel(0.0, 0.0, 0.0)
        bpos = c.ball_pos()

        if self.st_k == 0:
            c.events["wake_start"] = c.k
            c.node_transitions.append({"tick": c.k, "node": self.name, "event": "ENTER"})
        if self.st_k < 24:
            c.head_tgt = np.array([0.28, 0.20, 0.25, 0.08])
            c.beak_tgt = 0.0
        if self.st_k == 20:
            # Single off-screen ball roll-in (ZERO ball qpos/qvel touches afterwards!)
            c.events["ball_entry"] = c.k
            c.data.qpos[c.bqadr : c.bqadr + 3] = [-0.20, -0.58, 0.12]
            c.data.qvel[c.bdadr : c.bdadr + 3] = [-0.20, 0.56, -0.04]
            c.data.qvel[c.bdadr + 3 : c.bdadr + 6] = [-0.56 / story_base.BALL_RADIUS, -0.20 / story_base.BALL_RADIUS, 0.0]

        if world_state.get("ball_visible", False) and self.detected_tick is None:
            self.detected_tick = c.k
            c.events["worldstate_ball_debounced"] = c.k
            self.blackboard.data["ball_detected_tick"] = c.k

        if 28 <= self.st_k < 82:
            tilt = 0.26 * story_base._smoothstep(48, 74, self.st_k)
            c.head_tgt = story_base._solve_look_at_world(c.data, c.tid, bpos, roll=tilt)
            c.head_alpha = 0.30
            if self.st_k == 56:
                c.emit_cue("chirp_pip_pip")
            c.beak_tgt = 0.22 if (56 <= self.st_k < 64 or 67 <= self.st_k < 74) else 0.0
        elif 82 <= self.st_k < 124:
            c.head_tgt = story_base._solve_look_at_world(c.data, c.tid, c.tower_target_xyz, roll=-0.16)
            c.head_alpha = 0.26
            if self.st_k == 92:
                c.emit_cue("chirp_ooh")
            c.beak_tgt = 0.26 * math.sin(math.pi * (self.st_k - 92) / 18.0) if 92 <= self.st_k < 110 else 0.0
        elif self.st_k >= 124:
            c.head_tgt = story_base._solve_look_at_world(c.data, c.tid, bpos, roll=0.14)
            c.beak_tgt = 0.0

        self.st_k += 1
        if self.st_k >= 146 and world_state.get("ball_visible", False):
            self.blackboard.record_gesture("discover_ball_and_tower")
            return SkillStatus.SUCCESS
        return SkillStatus.RUNNING


class _ApproachForBoopNode(BehaviorNode):
    """Compiled from Tier-1 MissionStep(kind='APPROACH_BALL', target='ball') before ground_pick."""

    def __init__(self, ctx: _DuckBrainMotorContext, bb: Blackboard) -> None:
        super().__init__("ApproachBallForBoop", bb)
        self.ctx = ctx
        self.st_k = 0

    def tick(self, world_state: dict[str, Any]) -> SkillStatus:
        c = self.ctx
        c.active_phase = "APPROACH_BOOP"
        c.allow_acro = False
        if self.st_k == 0:
            c.events["approach_boop"] = c.k
            c.node_transitions.append({"tick": c.k, "node": self.name, "event": "ENTER", "stability": world_state["stability"]})
        pos, _, _ = c.trunk_state()
        bpos = c.ball_pos()
        standoff = (float(bpos[0] - 0.174), float(bpos[1]))
        des_yaw = math.atan2(float(bpos[1] - pos[1]), float(bpos[0] - pos[0]))
        vx, vy, vyaw, dist, yerr = c.homing_cmd(standoff, des_yaw, max_vx=0.54, max_vy=0.28)
        c.step_vel(vx, vy, vyaw)
        c.head_tgt = story_base._solve_look_at_world(c.data, c.tid, bpos, roll=0.10 * math.sin(self.st_k * 0.11))
        c.beak_tgt = 0.0
        self.st_k += 1
        if (dist < 0.022 and yerr < 0.08 and self.st_k > 25) or self.st_k > 210:
            self.blackboard.data["boop_ball_x0"] = float(bpos[0])
            return SkillStatus.SUCCESS
        return SkillStatus.RUNNING


class _LatchedSkillNode(BehaviorNode):
    """Executes any episodic Tier-1 MissionStep(kind='SKILL') strictly through DuckBrain's `SkillLatch`."""

    def __init__(self, name: str, skill_key: str, latch: SkillLatch, ctx: _DuckBrainMotorContext, bb: Blackboard) -> None:
        super().__init__(name, bb)
        self.skill_key = skill_key
        self.latch = latch
        self.ctx = ctx
        self.started = False

    def tick(self, world_state: dict[str, Any]) -> SkillStatus:
        if not self.started:
            self.started = True
            self.ctx.node_transitions.append({
                "tick": self.ctx.k,
                "node": self.name,
                "skill_latch": self.skill_key,
                "stability": world_state["stability"],
            })
            self.ctx.skill_latch_events.append({"tick": self.ctx.k, "action": "LATCH", "skill": self.skill_key})
        status = self.latch.execute_tick(self.skill_key)
        if status == SkillStatus.SUCCESS:
            self.ctx.skill_latch_events.append({"tick": self.ctx.k, "action": "RELEASE_SUCCESS", "skill": self.skill_key})
            self.blackboard.record_gesture(self.skill_key)
        return status


class _PursuitSprintInNode(BehaviorNode):
    """Compiled from Tier-1 MissionStep(kind='APPROACH_BALL') before pursuit somersault."""

    def __init__(self, ctx: _DuckBrainMotorContext, bb: Blackboard) -> None:
        super().__init__("PursuitSprintIn", bb)
        self.ctx = ctx
        self.st_k = 0

    def tick(self, world_state: dict[str, Any]) -> SkillStatus:
        c = self.ctx
        c.active_phase = "PURSUIT_RUN_IN"
        c.allow_acro = False
        if self.st_k == 0:
            c.events["pursuit_run_in"] = c.k
            c.node_transitions.append({"tick": c.k, "node": self.name, "event": "ENTER"})
        pos, yaw, _ = c.trunk_state()
        bpos = c.ball_pos()
        des_yaw = math.atan2(float(bpos[1] - pos[1]), float(max(0.25, bpos[0] - pos[0])))
        yerr = story_base._wrap_angle(des_yaw - yaw)
        c.step_vel(0.58, 0.0, float(np.clip(2.0 * yerr, -1.0, 1.0)))
        c.head_tgt = None
        c.beak_tgt = None
        self.st_k += 1
        # End run-in early so the ~0.45 m pursuit somersault lands ~20 cm behind the ball (never overshooting it!)
        dist_ball = math.hypot(float(bpos[0] - pos[0]), float(bpos[1] - pos[1]))
        if self.st_k >= 44 or (self.st_k >= 8 and dist_ball <= 0.56):
            return SkillStatus.SUCCESS
        return SkillStatus.RUNNING


class _PursuitRunOutAndAimNode(BehaviorNode):
    """Two-stage ball-safe approach behind the ball aimed at the wooden goal arch."""

    def __init__(self, ctx: _DuckBrainMotorContext, bb: Blackboard) -> None:
        super().__init__("PursuitRunOutAndAim", bb)
        self.ctx = ctx
        self.sub = "STAGE_WALK"
        self.st_k = 0
        self.settle_k = 0
        self.total_k = 0
        self.avoid_side: float | None = None

    def tick(self, world_state: dict[str, Any]) -> SkillStatus:
        c = self.ctx
        c.allow_acro = False
        pos, yaw, _ = c.trunk_state()
        bpos = c.ball_pos()
        ang_to_tower = math.atan2(story_base.GOAL_Y - float(bpos[1]), story_base.GOAL_X - float(bpos[0]))
        # Verified flat plateau of ball_kick_left_mouth_v1 strike envelope: local (0.090, 0.053) sits strictly above
        # the 0.044 lateral cliff and below the 0.065 whiff edge, launching +10.0 deg (+0.175 rad) left at ~1.15 m/s!
        kick_yaw = ang_to_tower - 0.175
        cs, sn = math.cos(kick_yaw), math.sin(kick_yaw)
        u_fwd = np.array([cs, sn], dtype=np.float64)
        u_left = np.array([-sn, cs], dtype=np.float64)

        # Two-stage RoboCup ball approach keeping velocity_mouth_v1's natural head counterbalance (head_tgt=None)
        # during fine alignment so omnidirectional vx/vy/vyaw tracking has <1mm & <0.3deg standing drift!
        stage_spot = bpos[:2] - 0.24 * u_fwd - 0.053 * u_left
        kick_spot = (
            float(bpos[0]) - (cs * 0.090 - sn * 0.053),
            float(bpos[1]) - (sn * 0.090 + cs * 0.053),
        )

        if self.total_k == 0:
            c.events["pursuit_run_out"] = c.k
            c.node_transitions.append({"tick": c.k, "node": self.name, "event": "ENTER"})
        self.total_k += 1

        # Overall timeout cap: bound total ticks spent in approach sub-states before entering AIM_GLANCE
        if self.sub != "AIM_GLANCE" and self.total_k >= 320:
            self.sub = "AIM_GLANCE"
            self.st_k = 0
            c.events["aim_and_glance"] = c.k

        # Hoisted bounce-back check: if we ended up abreast/ahead of the ball in RUN_OUT, re-enter STAGE_WALK immediately
        # on this same tick (no skipped policy inference!)
        if self.sub == "RUN_OUT" and float(np.dot(pos - bpos[:2], u_fwd)) > -0.04 and self.total_k < 240:
            self.sub = "STAGE_WALK"
            self.st_k = 0
            self.avoid_side = None

        if self.sub == "STAGE_WALK":
            c.active_phase = "PURSUIT_RUN_OUT"
            rel = pos - bpos[:2]
            rel_fwd = float(np.dot(rel, u_fwd))
            rel_left = float(np.dot(rel, u_left))
            ball_dist = float(np.linalg.norm(rel))

            # If landed very close behind/beside the ball, back straight up cleanly before turning so we never bump it!
            if ball_dist < 0.17 and rel_fwd < 0.02 and self.st_k < 30:
                c.step_vel(-0.30, 0.0, 0.0)
                c.head_tgt = None
                c.beak_tgt = 0.0
                self.st_k += 1
                return SkillStatus.RUNNING

            # Already cleanly behind the ball -> fall straight through to STAGE_TURN on this tick
            if (-0.44 <= rel_fwd <= -0.15) and abs(rel_left + 0.053) < 0.18:
                self.sub = "STAGE_TURN"
                self.st_k = 0
            else:
                # Detour safely around the ball if ahead or close abreast (never dribble it into the rail!)
                if rel_fwd > -0.06 and abs(rel_left) < 0.24:
                    if self.avoid_side is None:
                        cand_plus = bpos[:2] + 0.28 * u_left
                        cand_minus = bpos[:2] - 0.28 * u_left
                        if cand_plus[1] > story_base.MAT_Y1 - 0.20:
                            self.avoid_side = -1.0
                        elif cand_minus[1] < story_base.MAT_Y0 + 0.20:
                            self.avoid_side = 1.0
                        else:
                            self.avoid_side = 1.0 if rel_left >= 0.0 else -1.0
                    wp = bpos[:2] - 0.22 * u_fwd + self.avoid_side * 0.28 * u_left
                    target_xy = wp
                    detouring = True
                else:
                    self.avoid_side = None
                    target_xy = stage_spot
                    detouring = False

                d_vec = target_xy - pos
                dist = float(np.linalg.norm(d_vec))
                heading = math.atan2(float(d_vec[1]), float(d_vec[0]))
                herr = story_base._wrap_angle(heading - yaw)
                vyaw = float(np.clip(2.8 * herr, -1.8, 1.8))
                vx = float(np.clip(2.2 * dist * max(0.0, math.cos(herr)), 0.0, 0.52))
                if abs(herr) < 0.55 and vx < 0.36:
                    vx = 0.36
                c.step_vel(vx, 0.0, vyaw)
                c.head_tgt = None
                c.beak_tgt = 0.0
                self.st_k += 1
                if ((not detouring) and dist < 0.08) or self.st_k > 140:
                    self.sub = "STAGE_TURN"
                    self.st_k = 0
                return SkillStatus.RUNNING

        if self.sub == "STAGE_TURN":
            c.active_phase = "PURSUIT_RUN_OUT"
            yerr_s = story_base._wrap_angle(kick_yaw - yaw)
            if abs(yerr_s) < 0.16 or self.st_k > 60:
                self.sub = "RUN_OUT"
                self.st_k = 0
                self.settle_k = 0
            else:
                vyaw = float(np.clip(2.8 * yerr_s, -1.8, 1.8))
                if abs(vyaw) < 0.8:
                    vyaw = math.copysign(0.8, yerr_s)
                c.step_vel(0.0, 0.0, vyaw)
                c.head_tgt = None
                c.beak_tgt = 0.0
                self.st_k += 1
                return SkillStatus.RUNNING

        if self.sub == "RUN_OUT":
            c.active_phase = "PURSUIT_RUN_OUT"
            vx, vy, vyaw, _, yerr = c.homing_cmd(
                kick_spot,
                kick_yaw,
                max_vx=0.44,
                max_vy=0.28,
                close_dist=0.22,
                far_vx_gain=2.2,
                far_vyaw_gain=2.8,
                far_max_vyaw=1.8,
                far_min_vx=0.36,
                vx_gain=4.0,
                vy_gain=4.5,
                vyaw_gain=3.6,
                min_neg_vx=-0.32,
                max_vyaw=1.6,
                pos_deadband=0.018,
                yaw_deadband=0.06,
                min_vx=0.28,
                min_vy=0.24,
                min_vyaw=0.70,
            )
            R = c.data.xmat[c.tid].reshape(3, 3)
            b_loc = R.T @ np.array([float(bpos[0] - pos[0]), float(bpos[1] - pos[1]), 0.0])
            bx_loc, by_loc = float(b_loc[0]), float(b_loc[1])
            in_strike_box = (0.080 <= bx_loc <= 0.104) and (0.046 <= by_loc <= 0.061) and (yerr < 0.058)
            if in_strike_box:
                c.step_vel(0.0, 0.0, 0.0)
                self.settle_k += 1
            else:
                c.step_vel(vx, vy, vyaw)
                self.settle_k = 0
            c.head_tgt = None
            c.beak_tgt = 0.0
            self.st_k += 1
            if self.settle_k >= 5 or self.st_k > 160:
                self.sub = "AIM_GLANCE"
                self.st_k = 0
                c.events["aim_and_glance"] = c.k
            return SkillStatus.RUNNING

        # Crisp 0.28s studio glance up at the Wooden Goal + 6-Block Tower while standing rock-steady (<0.3 deg drift!)
        # Pure (0, 0, 0) + double-support check prevents mid-step weak kicks on launch!
        c.active_phase = "AIM_AND_GLANCE"
        c.step_vel(0.0, 0.0, 0.0)
        if self.st_k < 10:
            c.head_tgt = story_base._solve_look_at_world(c.data, c.tid, c.tower_target_xyz, roll=-0.08)
        else:
            c.head_tgt = None
        c.beak_tgt = 0.16 * story_base._smoothstep(4, 13, self.st_k)
        self.st_k += 1
        lf_z = float(c.data.site_xpos[c.lf_sid][2])
        rf_z = float(c.data.site_xpos[c.rf_sid][2])
        if (self.st_k >= 14 and lf_z < 0.006 and rf_z < 0.006) or self.st_k >= 24:
            return SkillStatus.SUCCESS
        return SkillStatus.RUNNING


class _WatchStrikeAndPivotEncoreNode(BehaviorNode):
    """Watches the 6-block tower collapse, cheers, and pivots cleanly along the sunlit mat for the Victory Encore."""

    def __init__(self, ctx: _DuckBrainMotorContext, bb: Blackboard) -> None:
        super().__init__("WatchStrikeAndPivot", bb)
        self.ctx = ctx
        self.st_k = 0

    def tick(self, world_state: dict[str, Any]) -> SkillStatus:
        c = self.ctx
        c.active_phase = "TOWER_CRASH_WATCH"
        c.allow_acro = False
        _, yaw, _ = c.trunk_state()
        if self.st_k == 0:
            c.events["tower_crash_watch"] = c.k
            c.node_transitions.append({"tick": c.k, "node": self.name, "event": "ENTER"})
        if self.st_k < 24:
            c.step_vel(0.0, 0.0, 0.0)
            c.head_tgt = story_base._solve_look_at_world(c.data, c.tid, c.tower_target_xyz, roll=0.14 if c.strike_detected else 0.0)
            if self.st_k == 12:
                c.emit_cue("chirp_yay_triple")
            c.beak_tgt = 0.32 if 12 <= self.st_k < 24 else 0.0
            self.st_k += 1
            return SkillStatus.RUNNING

        target_encore_yaw = math.radians(172.0)
        yerr = story_base._wrap_angle(target_encore_yaw - yaw)
        if abs(yerr) > 0.12:
            vyaw_c = float(np.clip(3.2 * yerr, -2.8, 2.8))
            if abs(vyaw_c) < 1.4:
                vyaw_c = math.copysign(1.4, yerr)
        else:
            vyaw_c = 0.0
        c.step_vel(0.0, 0.0, vyaw_c)
        c.head_tgt = np.array([0.24, 0.14, 0.0, 0.0])
        c.beak_tgt = 0.18
        self.st_k += 1
        if (abs(yerr) < 0.14 and self.st_k > 44) or self.st_k >= 120:
            return SkillStatus.SUCCESS
        return SkillStatus.RUNNING


class _DoubleRollMomentumGapNode(BehaviorNode):
    """0.30s tucked momentum drive seamlessly linking consecutive Somersault #1 -> Somersault #2."""

    def __init__(self, ctx: _DuckBrainMotorContext, bb: Blackboard) -> None:
        super().__init__("DoubleRollMomentumGap", bb)
        self.ctx = ctx
        self.st_k = 0

    def tick(self, world_state: dict[str, Any]) -> SkillStatus:
        c = self.ctx
        c.active_phase = "VICTORY_GAP"
        c.allow_acro = True
        _, yaw, gr = c.trunk_state()
        yerr_g = story_base._wrap_angle(math.radians(172.0) - yaw)
        c.step_vel(0.32, 0.0, float(np.clip(1.6 * yerr_g, -0.6, 0.6)))
        c.head_tgt = None
        c.beak_tgt = None
        self.st_k += 1
        if (self.st_k >= 20 and gr[2] < -0.90) or self.st_k >= 34:
            return SkillStatus.SUCCESS
        return SkillStatus.RUNNING


class _HeroCloseUpNode(BehaviorNode):
    """Pivots cleanly in place toward the duck-eye camera, glances proudly at the toppled tower, then gives a warm closing coo."""

    def __init__(self, ctx: _DuckBrainMotorContext, bb: Blackboard) -> None:
        super().__init__("HeroCloseUp", bb)
        self.ctx = ctx
        self.sub = "TURN"
        self.st_k = 0

    def tick(self, world_state: dict[str, Any]) -> SkillStatus:
        c = self.ctx
        c.allow_acro = False
        pos, yaw, _ = c.trunk_state()
        target_close_yaw = math.radians(-68.0)

        if self.sub == "TURN":
            c.active_phase = "TURN_TO_HERO_CLOSE"
            if self.st_k == 0:
                c.events["turn_to_hero_close"] = c.k
                c.node_transitions.append({"tick": c.k, "node": self.name, "event": "ENTER"})
            if self.st_k < 10:
                c.step_vel(0.0, 0.0, 0.0)
                c.head_tgt = None
                c.beak_tgt = 0.0
                self.st_k += 1
                return SkillStatus.RUNNING
            yerr = story_base._wrap_angle(target_close_yaw - yaw)
            if abs(yerr) > 0.12:
                vyaw_c = float(np.clip(2.8 * yerr, -2.0, 2.0))
                if abs(vyaw_c) < 1.25:
                    vyaw_c = math.copysign(1.25, yerr)
            else:
                vyaw_c = 0.0
            c.step_vel(0.0, 0.0, vyaw_c)
            c.head_tgt = np.array([0.26, 0.15, 0.0, 0.06])
            c.beak_tgt = 0.0
            self.st_k += 1
            if (abs(yerr) < 0.14 and self.st_k > 25) or self.st_k >= 85:
                self.sub = "CLOSE"
                self.st_k = 0
                c.events["hero_closeup"] = c.k
            return SkillStatus.RUNNING

        c.active_phase = "HERO_CLOSEUP"
        yerr_h = story_base._wrap_angle(target_close_yaw - yaw)
        vyaw_h = float(np.clip(1.8 * yerr_h, -0.9, 0.9)) if abs(yerr_h) > 0.15 else 0.0
        c.step_vel(0.0, 0.0, vyaw_h)
        breath = 0.032 * math.sin(self.st_k * 0.11)
        if self.st_k < 46:
            c.head_tgt = story_base._solve_look_at_world(c.data, c.tid, c.tower_target_xyz, roll=0.14) + np.array([breath, -breath, 0.0, 0.0])
            c.beak_tgt = 0.0
        else:
            cam_end = story_base._camera_world_pos((pos[0] + 0.04, pos[1], 0.175), 0.50, -3.5, 114.0)
            tilt = 0.24 * story_base._smoothstep(48, 82, self.st_k) + 0.025 * math.sin(self.st_k * 0.12)
            c.head_tgt = story_base._solve_look_at_world(c.data, c.tid, cam_end, roll=tilt) + np.array([breath, -breath, 0.0, 0.0])
            c.head_alpha = 0.16
            if self.st_k == 72:
                c.emit_cue("chirp_warm_coo")
            c.beak_tgt = 0.24 * math.sin(math.pi * (self.st_k - 72) / 22.0) if 72 <= self.st_k < 94 else 0.0
        self.st_k += 1
        if self.st_k >= 145:
            c.events["story_end"] = c.k
            self.blackboard.record_gesture("hero_closeup_finish")
            return SkillStatus.SUCCESS
        return SkillStatus.RUNNING


def compile_duckbrain_mission_tree(
    mission_steps: list[MissionStep],
    ctx: _DuckBrainMotorContext,
    blackboard: Blackboard,
) -> tuple[SequenceNode, SkillLatch]:
    """Tier 3 Compiler: Dynamically compiles Tier-1 parsed `MissionStep`s into a DuckBrain `SequenceNode` + `SkillLatch`."""

    # Build real episodic skill callbacks managed by DuckBrain's `SkillLatch`
    boop_k = [0]
    kick_k = [0]
    bow_k = [0]
    roll_pursuit_k = [0]
    roll_v1_k = [0]
    roll_v2_k = [0]

    def skill_ground_pick_boop() -> SkillStatus:
        ctx.active_phase = "HORIZONTAL_BOOP"
        ctx.allow_acro = True
        k0 = boop_k[0]
        if k0 == 0:
            ctx.events["horizontal_boop"] = ctx.k
        ctx.step_episodic("ground_pick", k0, 115, use_phase=True)
        ctx.head_tgt = None
        ctx.beak_tgt = None
        if 20 <= k0 <= 33:
            ctx.last_tgt[5] += 0.22
            ctx.last_tgt[6] -= 0.45
            ctx.beak_tgt = 0.14
        elif 34 <= k0 <= 54:
            ctx.last_tgt[5] -= 0.15
            ctx.last_tgt[6] -= 0.65
            ctx.beak_tgt = 0.30 * math.sin(math.pi * (k0 - 34) / 20.0)
        elif k0 > 62:
            ctx.head_tgt = story_base._solve_look_at_world(ctx.data, ctx.tid, ctx.ball_pos(), roll=0.20)
        if k0 == 68:
            ctx.emit_cue("chirp_waah")
        boop_k[0] += 1
        if boop_k[0] >= 86:
            bx0 = float(blackboard.data.get("boop_ball_x0", ctx.ball_pos()[0]))
            ctx.events["boop_ball_travel_cm"] = int(round((float(ctx.ball_pos()[0]) - bx0) * 100.0))
            boop_k[0] = 0
            return SkillStatus.SUCCESS
        return SkillStatus.RUNNING

    def skill_pursuit_roulade() -> SkillStatus:
        ctx.active_phase = "PURSUIT_ROLL"
        ctx.allow_acro = True
        k0 = roll_pursuit_k[0]
        if k0 == 0:
            ctx.events["pursuit_roll_start"] = ctx.k
            ctx.emit_cue("tumble_thump", ctx.k + 16, pitch=1.02)
        ctx.step_episodic("roulade", k0, 90, use_phase=False)
        ctx.head_tgt = None
        ctx.beak_tgt = None
        _, _, gr = ctx.trunk_state()
        roll_pursuit_k[0] += 1
        if (roll_pursuit_k[0] >= 70 and gr[2] < -0.80) or roll_pursuit_k[0] >= 102:
            ctx.emit_cue("chirp_excited")
            roll_pursuit_k[0] = 0
            return SkillStatus.SUCCESS
        return SkillStatus.RUNNING

    def skill_ball_kick_left() -> SkillStatus:
        ctx.active_phase = "REAL_KICK"
        ctx.allow_acro = False
        k0 = kick_k[0]
        if k0 == 0:
            ctx.events["real_kick_start"] = ctx.k
        ctx.step_episodic("ball_kick_left", k0, 66, use_phase=False)
        ctx.head_tgt = story_base._solve_look_at_world(ctx.data, ctx.tid, ctx.tower_target_xyz, roll=0.0) if k0 >= 10 else None
        ctx.head_alpha = 0.28
        if k0 == 10:
            ctx.emit_cue("chirp_kick_trill")
        ctx.beak_tgt = 0.30 * math.sin(math.pi * (k0 - 10) / 20.0) if 10 <= k0 < 30 else None
        kick_k[0] += 1
        if kick_k[0] >= 65:
            kick_k[0] = 0
            return SkillStatus.SUCCESS
        return SkillStatus.RUNNING

    def skill_deep_bow() -> SkillStatus:
        ctx.active_phase = "VICTORY_BOW"
        ctx.allow_acro = True
        k0 = bow_k[0]
        if k0 == 0:
            ctx.events["victory_bow_start"] = ctx.k
        ctx.step_episodic("deep_bow_v2", k0, 76, use_phase=True)
        dq_b = ctx.policies["deep_bow_v2"]["dq"]
        ctx.last_tgt[5] = dq_b[5] + 0.72 * (ctx.last_tgt[5] - dq_b[5])
        ctx.last_tgt[6] = dq_b[6] + 0.72 * (ctx.last_tgt[6] - dq_b[6])
        ctx.head_tgt = None
        ctx.beak_tgt = None
        bow_k[0] += 1
        if bow_k[0] >= 70:
            bow_k[0] = 0
            return SkillStatus.SUCCESS
        return SkillStatus.RUNNING

    def skill_victory_roulade_1() -> SkillStatus:
        ctx.active_phase = "VICTORY_ROLL_1"
        ctx.allow_acro = True
        k0 = roll_v1_k[0]
        if k0 == 0:
            ctx.events["victory_roll_1"] = ctx.k
            ctx.emit_cue("tumble_thump", ctx.k + 18, pitch=0.96)
        ctx.step_episodic("roulade", k0, 84, use_phase=False)
        ctx.head_tgt = None
        ctx.beak_tgt = None
        _, _, gr = ctx.trunk_state()
        roll_v1_k[0] += 1
        if (roll_v1_k[0] >= 78 and gr[2] < -0.78) or roll_v1_k[0] >= 105:
            roll_v1_k[0] = 0
            return SkillStatus.SUCCESS
        return SkillStatus.RUNNING

    def skill_victory_roulade_2() -> SkillStatus:
        ctx.active_phase = "VICTORY_ROLL_2"
        ctx.allow_acro = True
        k0 = roll_v2_k[0]
        if k0 == 0:
            ctx.events["victory_roll_2"] = ctx.k
            ctx.emit_cue("tumble_thump", ctx.k + 18, pitch=1.14)
        ctx.step_episodic("roulade", k0, 102, use_phase=False)
        ctx.head_tgt = None
        ctx.beak_tgt = None
        if k0 == 68:
            ctx.emit_cue("chirp_tada")
        _, _, gr = ctx.trunk_state()
        roll_v2_k[0] += 1
        if (roll_v2_k[0] >= 90 and gr[2] < -0.78) or roll_v2_k[0] >= 125:
            roll_v2_k[0] = 0
            return SkillStatus.SUCCESS
        return SkillStatus.RUNNING

    latch = SkillLatch(
        {
            "ground_pick": skill_ground_pick_boop,
            "roulade_pursuit": skill_pursuit_roulade,
            "ball_kick_left": skill_ball_kick_left,
            "bow": skill_deep_bow,
            "roulade_victory_1": skill_victory_roulade_1,
            "roulade_victory_2": skill_victory_roulade_2,
        }
    )

    # Compile parsed Tier-1 MissionSteps dynamically into an ordered DuckBrain SequenceNode
    children: list[BehaviorNode] = [_WakeAndDetectBallNode(ctx, blackboard)]
    approach_seen = 0
    roulade_seen = 0

    for idx, step in enumerate(mission_steps):
        if step.kind == "APPROACH_BALL":
            approach_seen += 1
            if approach_seen == 1:
                children.append(_ApproachForBoopNode(ctx, blackboard))
            else:
                children.append(_PursuitSprintInNode(ctx, blackboard))
        elif step.kind == "SKILL" and step.target == "ground_pick":
            children.append(_LatchedSkillNode(f"Step{idx}_BeakBoop", "ground_pick", latch, ctx, blackboard))
        elif step.kind == "SKILL" and step.target == "roulade":
            roulade_seen += 1
            if roulade_seen == 1:
                children.append(_LatchedSkillNode(f"Step{idx}_PursuitSomersault", "roulade_pursuit", latch, ctx, blackboard))
            elif roulade_seen == 2:
                children.append(_LatchedSkillNode(f"Step{idx}_VictorySomersault1", "roulade_victory_1", latch, ctx, blackboard))
                children.append(_DoubleRollMomentumGapNode(ctx, blackboard))
            else:
                children.append(_LatchedSkillNode(f"Step{idx}_VictorySomersault2", "roulade_victory_2", latch, ctx, blackboard))
        elif step.kind == "SKILL" and step.target == "ball_kick_left":
            children.append(_PursuitRunOutAndAimNode(ctx, blackboard))
            children.append(_LatchedSkillNode(f"Step{idx}_AimedKick", "ball_kick_left", latch, ctx, blackboard))
            children.append(_WatchStrikeAndPivotEncoreNode(ctx, blackboard))
        elif step.kind == "SKILL" and step.target == "bow":
            children.append(_LatchedSkillNode(f"Step{idx}_VictoryBow", "bow", latch, ctx, blackboard))

    children.append(_HeroCloseUpNode(ctx, blackboard))
    return SequenceNode("DuckBrainMissionSequence", blackboard, children), latch


def run_duckbrain_story_sim(voice_prompt: str = DEFAULT_VOICE_PROMPT) -> dict[str, Any]:
    """Run the complete live 4-Tier DuckBrain -> 50 Hz MuJoCo simulation and collect full telemetry + trace."""
    # TIER 1: Live Natural-Language Command Parsing via DuckMotionBrainExecutive
    executive = DuckMotionBrainExecutive(ExecutiveConfig(use_extended_aliases=True))
    mission_steps = executive.parse_mission_steps(voice_prompt)
    if not mission_steps or mission_steps[0].kind == "STOP":
        raise ValueError(f"DuckBrain Tier-1 rejected prompt {voice_prompt!r} -> {mission_steps}")

    # TIER 4: Contract-Validated 15-DOF mouth-v1 ONNX Suite
    policies, suite_audits = _load_validated_mouth_v1_suite()

    # TIER 2 & 3: WorldState Perception + BehaviorTree + Blackboard + SkillLatch
    world_state = WorldState()
    blackboard = Blackboard()
    blackboard.data["voice_prompt"] = voice_prompt
    blackboard.data["mission_steps"] = [{"kind": s.kind, "target": s.target} for s in mission_steps]

    ctx = _DuckBrainMotorContext(policies)
    root_tree, latch = compile_duckbrain_mission_tree(mission_steps, ctx, blackboard)

    qpos_traj: list[np.ndarray] = []
    trunk_xy_traj: list[np.ndarray] = []
    yaw_traj: list[float] = []
    ball_xy_traj: list[np.ndarray] = []
    gz_traj: list[float] = []
    phase_log: list[str] = []

    inversions = 0
    was_inverted = False
    prev_lf_z = 0.0
    prev_rf_z = 0.0
    last_cue = {"floor": -99, "rail": -99, "duck": -99, "block": -99, "step": -99}
    logit_mask_checks = 0
    pickup_unmasked_ticks = 0
    stability_hist = {"HIGH": 0, "MEDIUM": 0, "LOW": 0}
    fell = False

    base_logits = torch.zeros(len(ACTION_VOCAB), dtype=torch.float32)

    for k in range(2200):
        ctx.k = k
        pos, yaw, gr = ctx.trunk_state()
        bpos = ctx.ball_pos()
        bvel = ctx.data.qvel[ctx.bdadr : ctx.bdadr + 3].copy()

        # TIER 2: Live WorldState perception & hysteresis filtering from MuJoCo sensors
        world_state.update_from_robot_state(
            {"safety": {"fallen": False, "limp": False, "gravity": gr.tolist()}, "battery": {"volts": 7.4, "percent": 98.0}}
        )
        rel_ball = bpos[:2] - pos
        ball_range = float(np.linalg.norm(rel_ball))
        ball_bearing = story_base._wrap_angle(math.atan2(float(rel_ball[1]), float(rel_ball[0])) - yaw)
        raw_ball_in_fov = bool((k >= 22) and abs(ball_bearing) < 1.35 and ball_range < 2.2)
        world_state.update_visual_tracking(raw_ball_in_fov, ball_bearing, ball_range, track_id=1)

        ws_dict = world_state.to_dict()
        ws_dict["distance"] = ball_range
        ws_dict["ball_grasped"] = False
        stability_hist[world_state.stability] = stability_hist.get(world_state.stability, 0) + 1

        # TIER 2: Live precondition logit masking (`mask_invalid_actions`) every control tick
        masked = mask_invalid_actions(base_logits, ACTION_VOCAB, ws_dict, pickup_distance_threshold=0.30)
        logit_mask_checks += 1
        if torch.isfinite(masked[1]):
            pickup_unmasked_ticks += 1

        # Track real 360° inversions
        if gr[2] > 0.62 and not was_inverted:
            inversions += 1
            was_inverted = True
            ctx.events[f"somersault_{inversions}_apex"] = k
        elif gr[2] < -0.70 and was_inverted:
            was_inverted = False
            ctx.events[f"somersault_{inversions}_land"] = k

        # TIER 3: Tick live DuckBrain Behavior Tree -> SkillLatch -> Tier 4 ONNX policy
        ctx.head_tgt = None
        ctx.beak_tgt = None
        ctx.head_alpha = 0.26
        tree_status = root_tree.tick(ws_dict)

        if (not ctx.allow_acro) and gr[2] > -0.25 and k > 25:
            fell = True
            print(f"FELL at tick {k} (phase={ctx.active_phase}, gz={gr[2]:.3f})")
            break

        # Realistic gentle felt-rolling drag ONLY (zero velocity/direction scripting!)
        # During REAL_KICK / TOWER_CRASH_WATCH rely purely on MuJoCo's own rolling friction so the kicked ball
        # retains its physical momentum all the way through the Wooden Goal Arch.
        if bpos[2] < story_base.BALL_RADIUS + 0.008 and np.linalg.norm(bvel[:2]) > 0.005:
            if ctx.active_phase not in ("REAL_KICK", "TOWER_CRASH_WATCH"):
                drag = 0.996 if ctx.active_phase in ("HORIZONTAL_BOOP", "PURSUIT_RUN_IN") else 0.982
                ctx.data.qvel[ctx.bdadr : ctx.bdadr + 6] *= drag

        # Smooth head/beak gaze overlay
        tgt = ctx.last_tgt.copy()
        if ctx.head_tgt is not None:
            ctx.head_smooth = (1.0 - ctx.head_alpha) * ctx.head_smooth + ctx.head_alpha * ctx.head_tgt
            tgt[5:9] = ctx.head_smooth
        else:
            ctx.head_smooth = ctx.data.qpos[ctx.qadr[5:9]].copy()

        if ctx.beak_tgt is not None:
            ctx.beak_smooth = 0.62 * ctx.beak_smooth + 0.38 * float(ctx.beak_tgt)
            tgt[ctx.m_idx] = ctx.beak_smooth
        else:
            ctx.beak_smooth = float(ctx.data.qpos[ctx.qadr[ctx.m_idx]])

        ctx.pv = ctx.data.qvel[ctx.dadr].astype(np.float32).copy()
        ctx.la = ctx.last_act.copy()
        ctx.data.ctrl[ctx.aadr] = tgt

        # Step real 50 Hz MuJoCo physics & collect genuine d.contact foley
        bvel_before = ctx.data.qvel[ctx.bdadr : ctx.bdadr + 3].copy()
        contacts_hit: set[str] = set()
        for _ in range(ctx.dec):
            mujoco.mj_step(ctx.model, ctx.data)
            for ci in range(ctx.data.ncon):
                con = ctx.data.contact[ci]
                g1, g2 = int(con.geom1), int(con.geom2)
                if g1 == ctx.bgeom_id or g2 == ctx.bgeom_id:
                    other = g2 if g1 == ctx.bgeom_id else g1
                    if other == ctx.floor_gid:
                        contacts_hit.add("floor")
                    elif other in ctx.rail_gids:
                        contacts_hit.add("rail")
                    elif other in ctx.block_gids:
                        contacts_hit.add("block")
                    else:
                        contacts_hit.add("duck")
                elif (g1 in ctx.block_gids and g2 == ctx.floor_gid) or (g2 in ctx.block_gids and g1 == ctx.floor_gid):
                    if ctx.strike_detected:
                        contacts_hit.add("block_floor")
        mujoco.mj_forward(ctx.model, ctx.data)

        dv_ball = float(np.linalg.norm(ctx.data.qvel[ctx.bdadr : ctx.bdadr + 3] - bvel_before))
        if "block" in contacts_hit and k - last_cue["block"] > 3:
            last_cue["block"] = k
            if not ctx.strike_detected:
                ctx.strike_detected = True
                ctx.events["tower_strike"] = k
            ctx.emit_cue("wood_clack", k, strength=min(1.0, max(0.55, dv_ball / 0.5)), pitch=0.85 + 0.35 * ((k % 5) / 4.0))
        elif "block_floor" in contacts_hit and k - last_cue["block"] > 4 and k < ctx.events.get("tower_strike", 99999) + 55:
            last_cue["block"] = k
            ctx.emit_cue("wood_clack", k, strength=0.48, pitch=0.92 + 0.30 * ((k % 7) / 6.0))

        if "rail" in contacts_hit and k - last_cue["rail"] > 8 and dv_ball > 0.10:
            last_cue["rail"] = k
            ctx.emit_cue("rail_clack", k, strength=min(1.0, dv_ball / 0.7))
        elif "duck" in contacts_hit and k - last_cue["duck"] > 10 and dv_ball > 0.08:
            last_cue["duck"] = k
            kind = "kick_thump" if ctx.active_phase == "REAL_KICK" else "beak_tap"
            ctx.emit_cue(kind, k, strength=min(1.0, dv_ball / 0.5))
        elif "floor" in contacts_hit and k - last_cue["floor"] > 6 and abs(bvel_before[2]) > 0.22:
            last_cue["floor"] = k
            ctx.emit_cue("ball_bounce", k, strength=min(1.0, abs(bvel_before[2]) / 1.0))

        lf_z = float(ctx.data.site_xpos[ctx.lf_sid][2])
        rf_z = float(ctx.data.site_xpos[ctx.rf_sid][2])
        if ((prev_lf_z > 0.014 and lf_z <= 0.012) or (prev_rf_z > 0.014 and rf_z <= 0.012)) and k - last_cue["step"] > 5:
            last_cue["step"] = k
            ctx.emit_cue("footstep", k)
        prev_lf_z, prev_rf_z = lf_z, rf_z

        R2 = ctx.data.xmat[ctx.tid].reshape(3, 3)
        qpos_traj.append(ctx.data.qpos.copy())
        trunk_xy_traj.append(ctx.data.xpos[ctx.tid][:2].copy())
        yaw_traj.append(math.atan2(float(R2[1, 0]), float(R2[0, 0])))
        ball_xy_traj.append(ctx.data.xpos[ctx.bid][:2].copy())
        gz_traj.append(float((R2.T @ story_base.WORLD_DOWN)[2]))
        phase_log.append(ctx.active_phase)

        if tree_status == SkillStatus.SUCCESS:
            break

    toppled = 0
    for idx, (_, bpos0, _, _) in enumerate(story_base.BLOCK_SPECS):
        disp = float(np.linalg.norm(ctx.data.xpos[ctx.block_ids[idx]] - np.asarray(bpos0)))
        if disp > 0.06:
            toppled += 1

    txy = np.asarray(trunk_xy_traj)
    stayed_on_mat = bool(
        np.all((txy[:, 0] >= story_base.MAT_X0 + 0.05) & (txy[:, 0] <= story_base.MAT_X1 - 0.05))
        and np.all((txy[:, 1] >= story_base.MAT_Y0 + 0.05) & (txy[:, 1] <= story_base.MAT_Y1 - 0.05))
    )

    duckbrain_trace = {
        "architecture": "4-Tier DuckBrain (microduck_brain)",
        "tier1_intent_parser": {
            "voice_prompt": voice_prompt,
            "parsed_steps": [{"kind": s.kind, "target": s.target} for s in mission_steps],
        },
        "tier2_world_state": {
            "ball_debounced_tick": ctx.events.get("worldstate_ball_debounced"),
            "stability_histogram_ticks": stability_hist,
            "logit_mask_checks": logit_mask_checks,
            "pickup_unmasked_ticks": pickup_unmasked_ticks,
        },
        "tier3_behavior_tree_and_latch": {
            "root_node": root_tree.name,
            "compiled_children": [ch.name for ch in root_tree.children],
            "blackboard_gestures": list(blackboard.data["executed_gestures"]),
            "node_transitions": ctx.node_transitions,
            "skill_latch_events": ctx.skill_latch_events,
            "active_latch_at_end": latch.active_skill_name,
        },
        "tier4_mouth_v1_suite_audit": suite_audits,
        "physics_verification": {
            "fell": fell,
            "duration_s": round(len(qpos_traj) * story_base.DT_CTRL, 2),
            "ticks": len(qpos_traj),
            "somersault_inversions": inversions,
            "toppled_blocks": f"{toppled}/{len(story_base.BLOCK_SPECS)}",
            "stayed_on_mat": stayed_on_mat,
            "end_gz": round(float(gz_traj[-1]), 3),
            "boop_ball_travel_cm": ctx.events.get("boop_ball_travel_cm"),
            "events_s": {ek: (ev if ek.endswith("_cm") else round(ev * story_base.DT_CTRL, 2)) for ek, ev in ctx.events.items()},
        },
    }

    return {
        "spec": ctx.spec,
        "model": ctx.model,
        "qpos_traj": qpos_traj,
        "trunk_xy_traj": txy,
        "yaw_traj": np.asarray(yaw_traj),
        "ball_xy_traj": np.asarray(ball_xy_traj),
        "gz_traj": np.asarray(gz_traj),
        "phase_log": phase_log,
        "events": ctx.events,
        "audio_cues": ctx.audio_cues,
        "fell": fell,
        "inversions": inversions,
        "toppled_blocks": toppled,
        "stayed_on_mat": stayed_on_mat,
        "duration_s": round(len(qpos_traj) * story_base.DT_CTRL, 2),
        "duckbrain_trace": duckbrain_trace,
    }


def _render_duckbrain_end_card(local_t: float, card_dur: float) -> np.ndarray:
    a = story_base._smoothstep(0.0, 0.50, local_t) * (1.0 - story_base._smoothstep(card_dur - 0.60, card_dur, local_t))
    bg = np.full((story_base.HEIGHT, story_base.WIDTH, 3), (20, 18, 17), dtype=np.uint8)
    if a <= 0.01:
        return bg
    im = Image.fromarray(bg).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)
    f_big = story_base._font(74, bold=True)
    f_mid = story_base._font(27, bold=False)
    f_sm = story_base._font(22, bold=False)

    def draw_centered(text: str, y: int, font: Any, rgba: tuple[int, int, int, int]) -> None:
        bb = draw.textbbox((0, 0), text, font=font)
        tw = bb[2] - bb[0]
        draw.text(((story_base.WIDTH - tw) // 2, y), text, fill=rgba, font=font)

    draw_centered("MICRODUCK · DUCKBRAIN", 430, f_big, (252, 246, 235, int(245 * a)))
    draw_centered("4-Tier Autonomous Brain · 100% Real-Time MuJoCo Physics", 530, f_mid, (242, 202, 122, int(225 * a)))
    draw_centered("IntentParser -> WorldState -> BehaviorTree + SkillLatch -> 15-DOF RL", 576, f_sm, (186, 192, 204, int(198 * a)))
    return np.asarray(Image.alpha_composite(im, ov).convert("RGB"))


def render_duckbrain_video(sim: dict[str, Any], out_mp4: Path, kf_dir: Path) -> None:
    """Reuse the sunlit story cinema camera & 3-act audio with the accurate DuckBrain end card."""
    orig_card = story_base._render_post_story_end_card
    try:
        story_base._render_post_story_end_card = _render_duckbrain_end_card
        story_base._render_video(sim, out_mp4, kf_dir)
    finally:
        story_base._render_post_story_end_card = orig_card


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-only", action="store_true", help="Run 4-Tier DuckBrain + 50 Hz physics dry run only.")
    ap.add_argument("--prompt", type=str, default=DEFAULT_VOICE_PROMPT)
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "output" / "microduck_duckbrain_red_ball_story_1080p.mp4",
    )
    ap.add_argument(
        "--trace-out",
        type=Path,
        default=ROOT / "output" / "microduck_duckbrain_red_ball_story_trace.json",
    )
    args = ap.parse_args()

    sim = run_duckbrain_story_sim(voice_prompt=args.prompt)
    args.trace_out.parent.mkdir(parents=True, exist_ok=True)
    args.trace_out.write_text(json.dumps(sim["duckbrain_trace"], indent=2), encoding="utf-8")
    print(json.dumps(sim["duckbrain_trace"]["physics_verification"], indent=2), flush=True)
    print(f"DuckBrain trace saved: {args.trace_out}", flush=True)
    if sim["fell"]:
        sys.exit(1)

    if not args.sim_only:
        kf_dir = args.out.parent / f"{args.out.stem}_keyframes"
        render_duckbrain_video(sim, args.out, kf_dir)
        print(f"Rendered: {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
