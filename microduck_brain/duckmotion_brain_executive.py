"""Unified DuckMotion + DuckBrain Executive Runtime for Microduck 14-DOF Biped.

Bridges:
  * Tier 1: Natural-language single & multi-step command routing (`parse_mission_steps`)
  * Tier 2: Schmitt-trigger IMU stability gating & external push preemption
  * Tier 3: Seamless Walk <-> DuckMotion Skill <-> Walk handover state machine
  * Tier 4: 50 Hz BAM M6 61-D unified observation execution across:
      - Locomotion: `velstand.onnx`
      - DuckMotion expressive/dynamic skills: `bow`, `wave`, `call`, `kick`
      - Pollen episodic/acrobatic skills: `ball_kick_left`, `roulade`, `alpha_sitstand`
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Mapping, Optional, Sequence

import numpy as np

from .intent_parser import IntentParser, ParsedIntent, parse_voice_command_stateless
from .mocap_engine import DuckMotionSkillPlayer
from .duckmotion_onnx_compiler import OFFICIAL_DEFAULT_POSE
from .world_state import SchmittTrigger

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"
OFFICIAL_DIR = MODELS_DIR / "official_pollen"
WORLD_DOWN = np.array([0.0, 0.0, -1.0], dtype=np.float64)


@dataclass
class ExecutiveConfig:
    """Tunable parameters for DuckMotion <-> Brain closed-loop safety and handover transitions."""

    walk_brake_ticks: int = 0
    blend_entry_frames: int = 0
    entry_ramp_frames: int = 0
    exit_ramp_frames: int = 0
    exit_settle_ticks: int = 0
    enable_handover_state: bool = False
    enable_push_abort: bool = False
    abort_tilt_gz: float = -0.70
    abort_gyro_rad_s: float = 6.5
    abort_disturbance_score: float = 0.64
    recover_stable_ticks: int = 25
    max_retries: int = 2
    use_v2_colab_skills: bool = False
    use_extended_aliases: bool = False
    walk_cmd_gain: float = 1.0
    max_action_slew: float = 0.0


@dataclass
class MissionStep:
    kind: str  # "WALK", "APPROACH_BALL", "SKILL", "STOP"
    target: Optional[str] = None
    duration_s: float = 1.5
    vx: float = 0.35


DEFAULT_SKILL_MAP_V1: dict[str, Path] = {
    "bow": MODELS_DIR / "bow.onnx",
    "wave": MODELS_DIR / "wave.onnx",
    "byebye": MODELS_DIR / "wave.onnx",
    "call": MODELS_DIR / "call.onnx",
    "kick": MODELS_DIR / "kick.onnx",
    "ball_kick_left": OFFICIAL_DIR / "ball_kick_left.onnx",
    "ball_kick_right": OFFICIAL_DIR / "ball_kick_right.onnx",
    "roulade": OFFICIAL_DIR / "roulade.onnx",
    "sitstand": OFFICIAL_DIR / "alpha_sitstand.onnx",
    "ground_pick": OFFICIAL_DIR / "alpha_ground_pick.onnx",
}

DEFAULT_SKILL_MAP_V2: dict[str, Path] = {
    **DEFAULT_SKILL_MAP_V1,
    "wave": MODELS_DIR / "wave_v2_colab.onnx",
    "byebye": MODELS_DIR / "wave_v2_colab.onnx",
    "call": MODELS_DIR / "call_v2_colab.onnx",
}


class DuckMotionBrainExecutive:
    """Closed-loop 50 Hz coordinator executing Brain intents + DuckMotion skills on BAM physics."""

    def __init__(self, config: Optional[ExecutiveConfig] = None) -> None:
        self.cfg = config if config is not None else ExecutiveConfig()
        self.parser = IntentParser()
        self.stability_trigger = SchmittTrigger(low_threshold=0.35, high_threshold=0.65, initial_state="LOW")
        self._skill_map = DEFAULT_SKILL_MAP_V2 if self.cfg.use_v2_colab_skills else DEFAULT_SKILL_MAP_V1
        self._players: dict[str, DuckMotionSkillPlayer] = {}
        self._ep_sessions: dict[str, Any] = {}
        self._velstand: Any = None
        self._load_locomotion()

    def _load_locomotion(self) -> None:
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        p = OFFICIAL_DIR / "velstand.onnx"
        self._velstand = ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"])
        self._velstand_in = self._velstand.get_inputs()[0].name

    def _get_episodic_session(self, skill_name: str) -> Any:
        if skill_name not in self._ep_sessions:
            import onnxruntime as ort

            opts = ort.SessionOptions()
            opts.intra_op_num_threads = 1
            opts.inter_op_num_threads = 1
            sess = ort.InferenceSession(str(self._skill_map[skill_name]), opts, providers=["CPUExecutionProvider"])
            self._ep_sessions[skill_name] = (sess, sess.get_inputs()[0].name)
        return self._ep_sessions[skill_name]

    def _get_duckmotion_player(self, skill_name: str) -> DuckMotionSkillPlayer:
        if skill_name not in self._players:
            self._players[skill_name] = DuckMotionSkillPlayer(
                self._skill_map[skill_name],
                blend_entry_frames=self.cfg.blend_entry_frames,
                entry_ramp_frames=self.cfg.entry_ramp_frames,
                exit_ramp_frames=self.cfg.exit_ramp_frames,
            )
        return self._players[skill_name]

    def parse_command(self, text: str) -> ParsedIntent:
        """Route a single natural-language command to canonical ParsedIntent."""
        if self.cfg.use_extended_aliases and re.search(r"\bkick\b.*\bball\b", text, re.I):
            return ParsedIntent(action="SKILL", target="ball_kick_left", urgency="MEDIUM")
        return parse_voice_command_stateless(self.parser.model, self.parser.tokenizer, text)

    def parse_mission_steps(self, text: str) -> list[MissionStep]:
        """Split a multi-step natural-language command into ordered MissionSteps."""
        parts = [p.strip() for p in re.split(r"(?:\bthen\b|\band then\b|,|\band\b)", text, flags=re.I) if p.strip()]
        steps: list[MissionStep] = []
        for part in parts:
            intent = self.parse_command(part)
            if intent.action == "STOP":
                return [MissionStep(kind="STOP")]
            if intent.action == "SKILL" and intent.target:
                steps.append(MissionStep(kind="SKILL", target=intent.target))
            elif intent.action in ("GO_TO", "FETCH") and intent.target == "ball":
                steps.append(MissionStep(kind="APPROACH_BALL", target="ball"))
            elif intent.action in ("GO_TO", "PATROL", "FOLLOW"):
                steps.append(MissionStep(kind="WALK", duration_s=1.8, vx=0.35))
        return steps

    def _run_velstand(
        self,
        gyro: np.ndarray,
        grav: np.ndarray,
        qpos: np.ndarray,
        prev_vel: np.ndarray,
        last_action: np.ndarray,
        cmd13: np.ndarray,
    ) -> np.ndarray:
        obs = np.concatenate([
            gyro.astype(np.float32),
            grav.astype(np.float32),
            (qpos - OFFICIAL_DEFAULT_POSE).astype(np.float32),
            prev_vel.astype(np.float32),
            last_action.astype(np.float32),
            cmd13.astype(np.float32),
        ]).astype(np.float32)
        return np.asarray(self._velstand.run(None, {self._velstand_in: obs[None, :]})[0][0][:14], dtype=np.float32)

    def _run_episodic(
        self,
        skill_name: str,
        gyro: np.ndarray,
        grav: np.ndarray,
        qpos: np.ndarray,
        prev_vel: np.ndarray,
        last_action: np.ndarray,
        cmd13: np.ndarray,
    ) -> np.ndarray:
        sess, in_name = self._get_episodic_session(skill_name)
        obs = np.concatenate([
            gyro.astype(np.float32),
            grav.astype(np.float32),
            (qpos - OFFICIAL_DEFAULT_POSE).astype(np.float32),
            prev_vel.astype(np.float32),
            last_action.astype(np.float32),
            cmd13.astype(np.float32),
        ]).astype(np.float32)
        return np.asarray(sess.run(None, {in_name: obs[None, :]})[0][0][:14], dtype=np.float32)

    def _step_act(self, sim: Any, act: np.ndarray) -> None:
        act = np.asarray(act, dtype=np.float32).reshape(14)
        if self.cfg.max_action_slew > 0.0:
            delta = np.clip(act - sim.last_act, -self.cfg.max_action_slew, self.cfg.max_action_slew)
            act = (sim.last_act + delta).astype(np.float32)
        sim.step_action(act)

    def _step_duckmotion_q(self, sim: Any, target_q: np.ndarray, applied_act: np.ndarray) -> None:
        act_eq = (np.asarray(applied_act, dtype=np.float32).reshape(14) / 0.5).astype(np.float32)
        if self.cfg.max_action_slew > 0.0:
            delta = np.clip(act_eq - sim.last_act, -self.cfg.max_action_slew, self.cfg.max_action_slew)
            act_eq = (sim.last_act + delta).astype(np.float32)
            target_q = OFFICIAL_DEFAULT_POSE.astype(np.float64) + 0.5 * act_eq.astype(np.float64)
        sim.step_target_q(target_q, last_act_equiv=act_eq)

    def execute_walk_skill_walk(
        self,
        sim: Any,
        skill_name: str,
        *,
        pre_walk_ticks: int = 80,
        post_walk_ticks: int = 80,
        walk_vx: float = 0.35,
        push_at_skill_tick: Optional[int] = None,
        push_vel: tuple[float, float, float] = (0.36, 0.16, 1.2),
    ) -> dict[str, Any]:
        """Run a full 100% real-physics Walk -> Skill -> Walk episode with optional mid-skill push."""
        zero_cmd = np.zeros(13, dtype=np.float32)
        walk_cmd = np.zeros(13, dtype=np.float32)
        walk_cmd[0] = float(min(walk_vx * self.cfg.walk_cmd_gain, 0.70))

        # Initial stand settle (0.5s)
        for _ in range(25):
            act = self._run_velstand(sim.gyro(), sim.grav(), sim.qpos(), sim.prev_vel, sim.last_act, zero_cmd)
            self._step_act(sim, act)

        x_start = sim.trunk_xy()[0]
        # 1. Pre-walk phase
        for _ in range(pre_walk_ticks):
            if sim.is_fallen():
                return {"fell": True, "phase": "pre_walk", "completed": False}
            yaw = sim.yaw()
            c = walk_cmd.copy()
            c[2] = float(np.clip(-1.6 * yaw, -0.7, 0.7))
            act = self._run_velstand(sim.gyro(), sim.grav(), sim.qpos(), sim.prev_vel, sim.last_act, c)
            self._step_act(sim, act)

        # 2. Optional walk-brake deceleration before DuckMotion skill entry
        for _ in range(self.cfg.walk_brake_ticks):
            if sim.is_fallen():
                return {"fell": True, "phase": "brake", "completed": False}
            act = self._run_velstand(sim.gyro(), sim.grav(), sim.qpos(), sim.prev_vel, sim.last_act, zero_cmd)
            self._step_act(sim, act)

        # 3. Execute DuckMotion skill (with optional push-abort & recovery retry loop!)
        player = self._get_duckmotion_player(skill_name)
        retries = 0
        aborts = 0
        skill_completed = False
        qs_skill: list[np.ndarray] = []
        pitches_deg: list[float] = []
        max_foot_z_mm = 0.0
        push_fired = False

        while retries <= self.cfg.max_retries and not skill_completed:
            if self.cfg.enable_handover_state:
                player.start(
                    current_robot_pose=sim.qpos(),
                    entry_action=sim.last_act * 0.5,
                    initial_joint_vel=sim.prev_vel,
                )
            else:
                player.start()

            aborted = False
            prev_gyro = sim.gyro()
            leg_idx = (0, 1, 2, 3, 4, 9, 10, 11, 12, 13)
            for k in range(player.control_steps):
                if push_at_skill_tick is not None and not push_fired and k == push_at_skill_tick:
                    sim.apply_trunk_push(*push_vel)
                    push_fired = True

                if sim.is_fallen():
                    return {
                        "fell": True,
                        "phase": "skill",
                        "completed": False,
                        "aborts": aborts,
                        "retries": retries,
                    }

                g = sim.grav()
                gyro = sim.gyro()
                gyro_norm = float(np.linalg.norm(gyro))
                dg_norm = float(np.linalg.norm(gyro - prev_gyro))
                prev_gyro = gyro.copy()
                leg_vel_norm = float(np.linalg.norm(sim.qvel()[list(leg_idx)]))
                disturbance = dg_norm / (1.0 + 1.5 * leg_vel_norm)
                stab_alarm = self.stability_trigger.update(disturbance) == "HIGH"
                if self.cfg.enable_push_abort and (
                    g[2] > self.cfg.abort_tilt_gz
                    or gyro_norm > self.cfg.abort_gyro_rad_s
                    or disturbance > self.cfg.abort_disturbance_score
                    or stab_alarm
                ):
                    aborted = True
                    aborts += 1
                    break

                done, target_q, applied_act = player.step_closed_loop(gyro, g, sim.qpos(), sim.qvel())
                # DuckMotionSkillPlayer outputs default-relative target_q = DEFAULT_POSE + applied_act;
                # BAM runner expects action scaled by ACTION_SCALE=0.5 (target = DEFAULT_POSE + 0.5 * act)
                self._step_duckmotion_q(sim, target_q, applied_act)

                qs_skill.append(sim.qpos().copy())
                pitches_deg.append(float(np.degrees(np.arctan2(-g[0], np.hypot(g[1], g[2])))))
                max_foot_z_mm = max(max_foot_z_mm, sim.max_foot_z_mm())
                if done:
                    skill_completed = True
                    break

            if aborted:
                retries += 1
                # Recover balance with velstand.onnx until upright & calm!
                stable_streak = 0
                for _ in range(150):
                    if sim.is_fallen():
                        return {"fell": True, "phase": "push_recovery", "completed": False, "aborts": aborts}
                    g = sim.grav()
                    gyro_norm = float(np.linalg.norm(sim.gyro()))
                    act = self._run_velstand(sim.gyro(), g, sim.qpos(), sim.prev_vel, sim.last_act, zero_cmd)
                    self._step_act(sim, act)
                    if g[2] < -0.92 and gyro_norm < 0.8:
                        stable_streak += 1
                        if stable_streak >= self.cfg.recover_stable_ticks:
                            break
                    else:
                        stable_streak = 0

        # 4. Exit settle into velstand with optional smooth handover blend
        exit_start_act = sim.last_act.copy()
        for j in range(self.cfg.exit_settle_ticks):
            if sim.is_fallen():
                return {"fell": True, "phase": "exit_settle", "completed": False, "aborts": aborts}
            act = self._run_velstand(sim.gyro(), sim.grav(), sim.qpos(), sim.prev_vel, sim.last_act, zero_cmd)
            if self.cfg.exit_ramp_frames > 0 and j < self.cfg.exit_ramp_frames:
                alpha = float(j + 1) / float(self.cfg.exit_ramp_frames)
                act = ((1.0 - alpha) * exit_start_act + alpha * act).astype(np.float32)
            self._step_act(sim, act)

        x_post_start = sim.trunk_xy()[0]
        # 5. Post-skill walk resumption
        for _ in range(post_walk_ticks):
            if sim.is_fallen():
                return {"fell": True, "phase": "post_walk", "completed": False, "aborts": aborts}
            yaw = sim.yaw()
            c = walk_cmd.copy()
            c[2] = float(np.clip(-1.6 * yaw, -0.7, 0.7))
            act = self._run_velstand(sim.gyro(), sim.grav(), sim.qpos(), sim.prev_vel, sim.last_act, c)
            self._step_act(sim, act)

        x_end = sim.trunk_xy()[0]
        q_arr = np.asarray(qs_skill, dtype=np.float64)
        q_ptp = np.ptp(q_arr, axis=0) if len(q_arr) > 1 else np.zeros(14)
        return {
            "fell": False,
            "completed": skill_completed,
            "aborts": aborts,
            "retries": retries,
            "max_forward_pitch_deg": round(float(-min(pitches_deg, default=0.0)), 2),
            "max_foot_lift_mm": round(float(max_foot_z_mm), 2),
            "max_head_ptp_rad": round(float(np.max(q_ptp[5:9])), 4),
            "pre_walk_m": round(float(x_post_start - x_start), 3),
            "post_walk_m": round(float(x_end - x_post_start), 3),
        }

    def execute_chained_mission(self, sim: Any, prompt: str) -> dict[str, Any]:
        """Run a full natural-language chained Brain + DuckMotion + Pollen mission in real BAM physics."""
        steps = self.parse_mission_steps(prompt)
        zero_cmd = np.zeros(13, dtype=np.float32)

        for _ in range(25):
            act = self._run_velstand(sim.gyro(), sim.grav(), sim.qpos(), sim.prev_vel, sim.last_act, zero_cmd)
            sim.step_action(act)

        executed: list[str] = []
        max_ball_x = float(sim.ball_xy()[0]) if sim.has_ball() else 0.0
        max_bow_pitch = 0.0
        max_wave_head = 0.0
        roulade_done = False

        for step in steps:
            if sim.is_fallen():
                return {"fell": True, "executed": executed, "max_ball_x": max_ball_x}

            if step.kind == "APPROACH_BALL" and sim.has_ball():
                for _ in range(220):
                    if sim.is_fallen():
                        return {"fell": True, "executed": executed, "max_ball_x": max_ball_x}
                    tx, ty = sim.trunk_xy()
                    bx, by = sim.ball_xy()
                    yaw = sim.yaw()
                    dx, dy = (bx - 0.092) - tx, (by - 0.042) - ty
                    c, s = math.cos(yaw), math.sin(yaw)
                    ef, el = c * dx + s * dy, -s * dx + c * dy
                    dist = math.hypot(dx, dy)
                    dyaw = 0.0 if dist < 0.12 else math.atan2(dy, dx)
                    ey = math.atan2(math.sin(dyaw - yaw), math.cos(dyaw - yaw))
                    if dist < 0.03 and abs(ey) < 0.15:
                        for _ in range(max(18, self.cfg.walk_brake_ticks)):
                            act = self._run_velstand(sim.gyro(), sim.grav(), sim.qpos(), sim.prev_vel, sim.last_act, zero_cmd)
                            sim.step_action(act)
                        executed.append("APPROACH_BALL")
                        break
                    cmd = np.zeros(13, dtype=np.float32)
                    cmd[0] = float(np.clip(2.4 * ef, -0.30, 0.50))
                    cmd[1] = float(np.clip(2.0 * el, -0.22, 0.22))
                    cmd[2] = float(np.clip(2.2 * ey, -0.8, 0.8))
                    act = self._run_velstand(sim.gyro(), sim.grav(), sim.qpos(), sim.prev_vel, sim.last_act, cmd)
                    sim.step_action(act)

            elif step.kind == "SKILL" and step.target in ("ball_kick_left", "ball_kick_right", "roulade"):
                dur = 115
                for _ in range(dur):
                    act = self._run_episodic(step.target, sim.gyro(), sim.grav(), sim.qpos(), sim.prev_vel, sim.last_act, zero_cmd)
                    sim.step_action(act)
                    if sim.has_ball():
                        max_ball_x = max(max_ball_x, float(sim.ball_xy()[0]))
                for _ in range(max(20, self.cfg.exit_settle_ticks)):
                    act = self._run_velstand(sim.gyro(), sim.grav(), sim.qpos(), sim.prev_vel, sim.last_act, zero_cmd)
                    sim.step_action(act)
                    if sim.has_ball():
                        max_ball_x = max(max_ball_x, float(sim.ball_xy()[0]))
                if step.target == "roulade" and not sim.is_fallen():
                    roulade_done = True
                executed.append(step.target)

            elif step.kind == "SKILL" and step.target in self._skill_map:
                for _ in range(self.cfg.walk_brake_ticks):
                    act = self._run_velstand(sim.gyro(), sim.grav(), sim.qpos(), sim.prev_vel, sim.last_act, zero_cmd)
                    sim.step_action(act)
                player = self._get_duckmotion_player(step.target)
                if self.cfg.enable_handover_state:
                    player.start(current_robot_pose=sim.qpos(), entry_action=sim.last_act * 0.5, initial_joint_vel=sim.prev_vel)
                else:
                    player.start()
                qs = []
                for _ in range(player.control_steps):
                    if sim.is_fallen():
                        return {"fell": True, "executed": executed, "max_ball_x": max_ball_x}
                    g = sim.grav()
                    done, target_q, applied_act = player.step_closed_loop(sim.gyro(), g, sim.qpos(), sim.qvel())
                    sim.step_target_q(target_q, last_act_equiv=applied_act / 0.5)
                    qs.append(sim.qpos().copy())
                    if step.target == "bow":
                        max_bow_pitch = max(max_bow_pitch, float(-np.degrees(np.arctan2(-g[0], np.hypot(g[1], g[2])))))
                    if done:
                        break
                if step.target in ("wave", "byebye") and len(qs) > 1:
                    max_wave_head = max(max_wave_head, float(np.max(np.ptp(np.asarray(qs), axis=0)[5:9])))
                for _ in range(self.cfg.exit_settle_ticks):
                    act = self._run_velstand(sim.gyro(), sim.grav(), sim.qpos(), sim.prev_vel, sim.last_act, zero_cmd)
                    sim.step_action(act)
                executed.append(step.target)

        return {
            "fell": sim.is_fallen(),
            "executed": executed,
            "max_ball_x": round(max_ball_x, 3),
            "roulade_done": roulade_done,
            "max_bow_pitch_deg": round(max_bow_pitch, 2),
            "max_wave_head_ptp": round(max_wave_head, 4),
        }
