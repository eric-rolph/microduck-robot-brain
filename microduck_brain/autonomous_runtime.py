"""Unified 50 Hz Autonomous Microduck Runtime (MuJoCo Simulation & Real Hardware).

Wires together:
  - Tier 1: `VerbalMissionProcessor` + `LiveAudioInteractionBus` (live mic / WAV / dashboard voice commands & Q&A)
  - Tier 2: `WorldState` (IMU stability, battery voltage, servo thermal hysteresis, 8x8 ToF obstacle/cliff, vision)
  - Tier 3: `AutonomousDuckMind` (dynamic priority weighing, intrinsic drives, mood, reactive mind-changing,
            and meta-cognitive self-awareness of current + planned next actions)
  - Tier 4: 50 Hz 15-DOF `mouth-v1` ONNX skill suite + `UniversalDuckMotionPlayer` emotional mocap repertoire
            with smooth cosine action cross-fading across every transition.

Supports both:
  * In-process MuJoCo physics evaluation (`step_tick(...)`)
  * Real physical Microduck deployment over Pollen's `PollenRobotdClient` + `tofd` (`run_physical_loop(...)`)
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
import time
from typing import Any, Callable, Optional

import numpy as np
import onnxruntime as ort

from .audio.live_audio_io import LiveAudioInteractionBus, VerbalMissionProcessor, VerbalParseResult
from .autonomous_mind import AutonomousDuckMind, BehaviorStep, MindDecision
from .duckmotion_onnx_compiler import inspect_pollen_policy_contract
from .hardware_calibration import HardwareCalibration
from .production_suite import MOUTH_V1_SUITE_PATHS
from .sim.plant import MOUTH_V1_Q_MAX, MOUTH_V1_Q_MIN
from .skill_latch import SkillLatch
from .universal_duckmotion_player import (
    DEFAULT_HELD_OUT_5K_BANK,
    DEFAULT_UNIVERSAL_V4_ONNX,
    DEFAULT_UNIVERSAL_V7_PI_ONNX,
    MotionBankIndex,
    MotionClipTrajectory,
    UniversalDuckMotionPlayer,
)
from .world_state import WorldState

ROOT = Path(__file__).resolve().parents[1]
DT_CTRL = 0.02  # 50 Hz
WORLD_DOWN = np.array([0.0, 0.0, -1.0], dtype=np.float64)

TRAIN_BANK_PATH = ROOT / "data" / "universal_duckmotion" / "universal_mocap_train.npz"
EXPRESSIVE_HELD_OUT_BANK = ROOT / "models" / "universal_duckmotion" / "v5_expressive" / "expressive_bank_held_out.npz"

# Emotionally coherent Bandai-Namco clips mapped by mood name -> (bank_path, clip_id, start_frame, num_frames)
DUCKMOTION_MOOD_REPERTOIRE: dict[str, tuple[Path, str, int, int]] = {
    "shy": (TRAIN_BANK_PATH, "bn_dataset-1_bow_not-confident_001", 44, 126),
    "disappointed": (DEFAULT_HELD_OUT_5K_BANK, "bn_dataset-1_bow_tired_001", 68, 130),
    "tired": (DEFAULT_HELD_OUT_5K_BANK, "bn_dataset-1_bow_tired_001", 68, 130),
    "excited": (TRAIN_BANK_PATH, "bn_dataset-1_bow_proud_001", 32, 115),
    "proud_strut": (TRAIN_BANK_PATH, "bn_dataset-1_walk_proud_001", 42, 130),
    "bow": (TRAIN_BANK_PATH, "bn_dataset-1_bow_proud_001", 48, 128),
    "proud_bow": (TRAIN_BANK_PATH, "bn_dataset-1_bow_proud_001", 48, 128),
}


@dataclass
class RobotObservation:
    """Hardware-agnostic 50 Hz sensor snapshot (from MuJoCo OR Pollen robotd)."""

    qpos_15: np.ndarray  # 15-DOF joint positions in Pollen mouth-v1 order
    qvel_15: np.ndarray  # 15-DOF joint velocities
    gyro_3: np.ndarray  # body-frame angular velocity (rad/s)
    grav_3: np.ndarray  # body-frame gravity unit vector (upright ~ [0, 0, -1])
    now_s: float
    in_stance: bool = True  # Foot contact gating for onboard kinematic odometry
    body_vel_xy: Optional[tuple[float, float]] = None  # Optional leg-kinematic body velocity (vx, vy) m/s
    ekf_yaw_rad: Optional[float] = None  # Optional SO(3) quaternion-integrated yaw from ContactGatedKinematicEKF


@dataclass
class RuntimeTickResult:
    """Output of one 50 Hz control + reasoning cycle."""

    ctrl_target_15: np.ndarray
    decision: MindDecision
    step_completed: bool
    verbal_replies: list[VerbalParseResult]
    is_blending: bool
    active_policy_name: str = "Locomotion RL"
    active_policy_model: str = "velocity_mouth_v1 · 50 Hz"
    step_outcome: Optional[str] = None
    balance_arrest_active: bool = False


class _LoadedSkillPolicy:
    """Thin CPU ONNXRuntime wrapper for Pollen Dec 2026 `mouth-v1` (65->15) skills."""

    def __init__(self, path: Path) -> None:
        contract = inspect_pollen_policy_contract(path)
        self.joint_names: list[str] = contract["metadata"]["joint_names"].split(",")
        self.default_q: np.ndarray = np.array(
            [float(x) for x in contract["metadata"]["default_joint_pos"].split(",")],
            dtype=np.float64,
        )
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self.sess = ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])
        self.inp_name = self.sess.get_inputs()[0].name
        self.obs_dim = int(self.sess.get_inputs()[0].shape[-1])

    def infer(
        self,
        obs: RobotObservation,
        prev_qvel: np.ndarray,
        last_action: np.ndarray,
        cmd: np.ndarray,
    ) -> tuple[np.ndarray, np.ndarray]:
        base = np.concatenate([
            obs.gyro_3.astype(np.float32),
            obs.grav_3.astype(np.float32),
            (obs.qpos_15 - self.default_q).astype(np.float32),
            prev_qvel.astype(np.float32),
            last_action.astype(np.float32),
        ]).astype(np.float32)
        pad = max(0, self.obs_dim - len(base) - len(cmd))
        vec = np.concatenate([base, cmd.astype(np.float32), np.zeros(pad, dtype=np.float32)])[: self.obs_dim]
        act = self.sess.run(None, {self.inp_name: vec[None, :]})[0][0].astype(np.float32)
        return act, self.default_q + act.astype(np.float64)


class AutonomousMicroduckRuntime:
    """50 Hz closed-loop autonomous brain + fluid motor executor for sim or physical Microduck."""

    def __init__(
        self,
        *,
        mind: Optional[AutonomousDuckMind] = None,
        world: Optional[WorldState] = None,
        verbal: Optional[VerbalMissionProcessor] = None,
        audio_bus: Optional[LiveAudioInteractionBus] = None,
        enable_duckmotion: bool = True,
        think_every_ticks: int = 5,
        on_verbal_reply: Optional[Callable[[VerbalParseResult], None]] = None,
        calibration: Optional[HardwareCalibration] = None,
    ) -> None:
        self.world = world if world is not None else WorldState()
        self.mind = mind if mind is not None else AutonomousDuckMind(now_s=0.0)
        self.verbal = verbal if verbal is not None else VerbalMissionProcessor(enable_asr=False)
        self.audio_bus = audio_bus if audio_bus is not None else LiveAudioInteractionBus(self.verbal)
        self.think_every_ticks = max(1, int(think_every_ticks))
        self.on_verbal_reply = on_verbal_reply
        self.calibration = calibration

        # Load official 15-DOF mouth-v1 ONNX skills
        self._skills: dict[str, _LoadedSkillPolicy] = {
            name: _LoadedSkillPolicy(path)
            for name, path in MOUTH_V1_SUITE_PATHS.items()
            if path.is_file()
        }
        assert "velocity" in self._skills, "velocity_mouth_v1.onnx is required."
        self.joint_names: list[str] = self._skills["velocity"].joint_names
        self.default_q: np.ndarray = self._skills["velocity"].default_q.copy()

        # Load Universal DuckMotion player (prefer v7_pi_fast 330-D, fallback to v4) & emotional clips
        self._dm_player: Optional[UniversalDuckMotionPlayer] = None
        self._dm_clips: dict[str, MotionClipTrajectory] = {}
        dm_onnx = DEFAULT_UNIVERSAL_V7_PI_ONNX if DEFAULT_UNIVERSAL_V7_PI_ONNX.is_file() else DEFAULT_UNIVERSAL_V4_ONNX
        if enable_duckmotion and dm_onnx.is_file():
            self._dm_player = UniversalDuckMotionPlayer(dm_onnx)
            bank_cache: dict[Path, MotionBankIndex] = {}
            for mood_key, (bpath, cid, start_f, n_f) in DUCKMOTION_MOOD_REPERTOIRE.items():
                if not bpath.is_file():
                    continue
                if bpath not in bank_cache:
                    bank_cache[bpath] = MotionBankIndex(bpath)
                if cid in bank_cache[bpath].clip_ids:
                    full = bank_cache[bpath].get_clip(cid)
                    s = max(0, min(start_f, full.num_frames - 12))
                    e = min(full.num_frames, s + n_f)
                    self._dm_clips[mood_key] = MotionClipTrajectory(
                        clip_id=full.clip_id,
                        category=full.category,
                        qpos=full.qpos[s:e].copy(),
                        qvel_j=full.qvel_j[s:e].copy(),
                        grav_ref=full.grav_ref[s:e].copy(),
                        foot_z_ref=full.foot_z_ref[s:e].copy(),
                        root_vel_local=full.root_vel_local[s:e].copy(),
                    )

        # Control loop state
        self._tick: int = 0
        self._step_ticks: int = 0
        self._active_step_sig: tuple[str, str, int, int] = ("", "", -1, -1)
        self._last_decision: Optional[MindDecision] = None
        self._last_action = np.zeros(15, dtype=np.float32)
        self._prev_qvel = np.zeros(15, dtype=np.float32)
        self._last_cmd_vel = (0.0, 0.0)
        self._last_cmd_vyaw: float = 0.0
        self._last_cmd_twist: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.skill_latch = SkillLatch(skills={}, max_ticks=120)
        self._step_min_ball_range_m: Optional[float] = None
        self._approach_grace_ticks: int = 0
        self._kick_settle_ticks: int = 0
        self._kick_staged: bool = False

        # Smooth cosine cross-fade state across every skill / DuckMotion transition
        self._prev_applied_tgt = self.default_q.copy()
        self._blend_from_tgt = self.default_q.copy()
        self._blend_rem = 0
        self._blend_total = 10
        self._step_start_ball_range_m: Optional[float] = None
        self._step_ever_saw_ball: bool = False

        self.reply_history: list[dict[str, Any]] = []

    def inject_verbal_text(self, text: str) -> None:
        """Thread-safe verbal command/query injection (processed on the very next 50 Hz tick)."""
        self.audio_bus.push_text(text)

    def inject_verbal_wav(self, wav_path: str | Path) -> str:
        """Transcribe a WAV file and queue it for the next 50 Hz tick."""
        return self.audio_bus.push_wav(wav_path)

    def _begin_step_transition(self, obs: RobotObservation, step: BehaviorStep, *, blend_ticks: int = 10) -> None:
        self._step_ticks = 0
        self._step_start_ball_range_m = float(self.world.visual_range_m) if self.world.ball_visible else None
        self._step_min_ball_range_m = self._step_start_ball_range_m
        self._approach_grace_ticks = 0
        self._kick_settle_ticks = 0
        self._kick_staged = False
        self._step_ever_saw_ball = bool(self.world.ball_visible)
        self._blend_from_tgt = self._prev_applied_tgt.copy()
        self._blend_total = max(1, blend_ticks)
        self._blend_rem = self._blend_total

        if step.kind == "DUCKMOTION_MOOD" and self._dm_player is not None:
            mood_key = (step.target or "bow").lower()
            clip = self._dm_clips.get(mood_key) or self._dm_clips.get("bow") or next(iter(self._dm_clips.values()), None)
            if clip is not None:
                self._dm_player.start(clip)
                self._dm_player._last_action = np.clip(
                    (obs.qpos_15 - self._dm_player.default_pose[:15]) / max(1e-4, self._dm_player.action_scale),
                    -2.0,
                    2.0,
                ).astype(np.float32)

    def _step_velocity(self, obs: RobotObservation, vx: float, vy: float, vyaw: float) -> tuple[np.ndarray, np.ndarray]:
        cmd = np.zeros(14, dtype=np.float32)
        cmd[0] = float(np.clip(vx, -0.45, 0.56))
        cmd[1] = float(np.clip(vy, -0.28, 0.28))
        cmd[2] = float(np.clip(vyaw, -2.5, 2.5))
        self._last_cmd_vel = (float(cmd[0]), float(cmd[1]))
        self._last_cmd_vyaw = float(cmd[2])
        self._last_cmd_twist = (float(cmd[0]), float(cmd[1]), float(cmd[2]))
        return self._skills["velocity"].infer(obs, self._prev_qvel, self._last_action, cmd)

    def _step_episodic(
        self, skill_key: str, obs: RobotObservation, local_k: int, total_k: int, *, use_phase: bool
    ) -> tuple[np.ndarray, np.ndarray]:
        self._last_cmd_twist = (0.0, 0.0, 0.0)
        pol = self._skills[skill_key]
        if use_phase:
            phi = local_k / float(max(1, total_k))
            cmd = np.array([math.cos(2.0 * math.pi * phi), math.sin(2.0 * math.pi * phi), 0.0], dtype=np.float32)
        else:
            cmd = np.zeros(14, dtype=np.float32)
        return pol.infer(obs, self._prev_qvel, self._last_action, cmd)

    def step_tick(self, obs: RobotObservation) -> RuntimeTickResult:
        """Execute ONE deterministic 50 Hz sense -> reason -> act cycle."""
        # 0. Apply optional physical hardware calibration (IMU alignment, gyro bias, servo zero offsets)
        if self.calibration is not None:
            obs = RobotObservation(
                qpos_15=self.calibration.apply_to_qpos(obs.qpos_15),
                qvel_15=obs.qvel_15,
                gyro_3=self.calibration.apply_to_gyro(obs.gyro_3),
                grav_3=self.calibration.apply_to_gravity(obs.grav_3),
                now_s=obs.now_s,
                in_stance=obs.in_stance,
                body_vel_xy=obs.body_vel_xy,
                ekf_yaw_rad=obs.ekf_yaw_rad,
            )

        # 1. Update WorldState orientation (including gyro norm) + integrate SO(3)/IMU odometry!
        gx, gy, gz = float(obs.grav_3[0]), float(obs.grav_3[1]), float(obs.grav_3[2])
        roll = math.atan2(gy, -gz) if abs(gz) > 1e-4 or abs(gy) > 1e-4 else 0.0
        norm_yz = math.sqrt(gy * gy + gz * gz)
        pitch = math.atan2(-gx, norm_yz) if norm_yz > 1e-4 or abs(gx) > 1e-4 else 0.0
        gyro_norm = float(np.linalg.norm(obs.gyro_3))
        self.world.update_orientation(roll, pitch, gyro_norm_rad_s=gyro_norm)
        # During an intentional forward-pitch ballistic somersault (frames 0..72), planned 360-deg pitch
        # inversion is NOT an accidental fall unless body-frame lateral gravity |gy| >= 0.85 (sideways crash).
        if self.mind.ballistic_flight_active and abs(float(gy)) < 0.85:
            self.world.is_fallen = False
        # Causal onboard odometry: trust ContactGatedKinematicEKF velocity across flight ticks;
        # only gate open-loop velocity fallback by stance contact!
        if obs.body_vel_xy is not None:
            vx_odom, vy_odom = float(obs.body_vel_xy[0]), float(obs.body_vel_xy[1])
        elif obs.in_stance:
            vx_odom, vy_odom = self._last_cmd_vel[0] * 0.68, self._last_cmd_vel[1] * 0.68
        else:
            vx_odom, vy_odom = 0.0, 0.0
        self.world.integrate_motion(
            vx_odom,
            vy_odom,
            float(obs.gyro_3[2]) * DT_CTRL,
            DT_CTRL,
            now_s=obs.now_s,
            yaw_rad=obs.ekf_yaw_rad,
        )

        # 2. Drain any incoming verbal utterances non-blockingly
        #    Run cognitive think BEFORE answering pure STATUS_QUERY so introspection reflects freshest sensors!
        verbal_replies: list[VerbalParseResult] = []
        incoming = self.audio_bus.poll_utterances()
        if incoming:
            # Apply mission/control utterances first, then refresh mind, then answer status queries
            pending_queries: list[str] = []
            for utt in incoming:
                preview = self.verbal.parse_utterance(utt)
                if preview.kind == "STATUS_QUERY":
                    pending_queries.append(utt)
                else:
                    res = self.verbal.apply_to_mind(utt, self.mind, self.world, now_s=obs.now_s)
                    verbal_replies.append(res)
            decision = self.mind.think(self.world, now_s=obs.now_s)
            self._last_decision = decision
            for q_utt in pending_queries:
                res = self.verbal.apply_to_mind(q_utt, self.mind, self.world, now_s=obs.now_s)
                verbal_replies.append(res)
            for res in verbal_replies:
                self.reply_history.append({
                    "t_s": round(obs.now_s, 2),
                    "heard": res.raw_text,
                    "kind": res.kind,
                    "reply": res.reply_text,
                    "voice_cue": res.duck_voice_cue,
                })
                if self.on_verbal_reply is not None:
                    self.on_verbal_reply(res)
        elif self._last_decision is None or (self._tick % self.think_every_ticks == 0):
            decision = self.mind.think(self.world, now_s=obs.now_s)
            self._last_decision = decision
        else:
            prev_d = self._last_decision
            decision = MindDecision(
                active_objective=prev_d.active_objective,
                active_step=prev_d.active_step,
                switched_mind=False,
                switch_reason=None,
                mood=prev_d.mood,
                voice_cue=None,
                thermal_adapted=prev_d.thermal_adapted,
                priority_board=prev_d.priority_board,
                spatial_repositioned=False,
                active_policy_name=prev_d.active_policy_name,
                active_policy_model=prev_d.active_policy_model,
            )

        step = decision.active_step
        # Include `step.retries` so every closed-loop retry cleanly resets `_step_ticks`!
        sig = (decision.active_objective.objective_id, step.kind, decision.active_objective.step_index, step.retries)
        if sig != self._active_step_sig:
            blend_n = 4 if step.kind in ("KICK_BALL", "SOMERSAULT", "STOP") else 10
            self._begin_step_transition(obs, step, blend_ticks=blend_n)
            self._active_step_sig = sig

        # 4. Compute 15-DOF target joint angles from the active skill / DuckMotion controller
        #    with active Balance-First Near-Fall Arrest & Closed-Loop Outcome Verification!
        step_done = False
        step_outcome: str = "SUCCESS"
        outcome_detail: str = ""
        balance_arrest = bool(
            self.world.is_near_fall
            and step.kind not in ("SOMERSAULT", "KICK_BALL", "FALL_RECOVER", "DUCKMOTION_MOOD", "STOP", "SAFE_SLEEP")
        )
        max_step_ticks = max(15, int(round(step.duration_s / DT_CTRL)))
        act = self._last_action.copy()
        tgt = self.default_q.copy()

        def _safe_vel(vx_in: float, vy_in: float, vyaw_in: float) -> tuple[np.ndarray, np.ndarray]:
            if balance_arrest:
                return self._step_velocity(obs, 0.0, 0.0, 0.0)
            return self._step_velocity(obs, vx_in, vy_in, vyaw_in)

        if step.kind in ("STOP", "SAFE_SLEEP"):
            self.skill_latch.abort_active(reason=f"preempted_by_{step.kind}")
            self.mind.ballistic_flight_active = False
            act, tgt = self._step_velocity(obs, 0.0, 0.0, 0.0)
            if step.kind == "SAFE_SLEEP":
                # Gentle sleepy head-droop & slow breathing posture (rock-solid upright balance)
                breath = 0.03 * math.sin(self._step_ticks * 0.06)
                tgt[5] = 0.14 + breath
                tgt[6] = 0.72 - breath
        elif step.kind == "STABILIZE_UPRIGHT":
            # Active zero-velocity balance damping until tilt <= 14 deg and gyro calm before acrobatics!
            act, tgt = self._step_velocity(obs, 0.0, 0.0, 0.0)
            settled = (self.world.tilt_deg <= 14.0 and self.world.gyro_norm_rad_s <= 0.9 and self._step_ticks >= 12)
            if settled:
                step_done = True
                step_outcome = "SUCCESS"
            elif self._step_ticks >= max_step_ticks:
                step_done = True
                if self.world.tilt_deg > 18.0 or self.world.is_near_fall:
                    step_outcome = "FAILURE"
                    outcome_detail = f"stabilize_timeout_tilt_{self.world.tilt_deg:.1f}deg"
        elif step.kind == "REST_CROUCH":
            act, tgt = self._step_velocity(obs, 0.0, 0.0, 0.0)
            # Gentle balanced rest posture (keep head CoM centered over support polygon so biped never nose-dives!)
            tgt[5] = 0.08 + 0.02 * math.sin(self._step_ticks * 0.08)
            tgt[6] = 0.14
            step_done = self._step_ticks >= max_step_ticks
        elif step.kind == "SCAN_ROOM":
            # Panoramic body + head yaw scan so 8x8 ToF maps nearby obstacles before frontier patrol
            act, tgt = _safe_vel(0.0, 0.0, 0.95)
            tgt[7] = 0.35 * math.sin(self._step_ticks * 0.12)
            tgt[8] = 0.10 * math.sin(self._step_ticks * 0.06)
            step_done = self._step_ticks >= max_step_ticks
        elif step.kind == "PATROL":
            # A*-guided frontier spatial exploration with multi-sector ToF clearance guard
            sm = self.world.spatial_map
            if self.world.obstacle_close or self.world.forward_clearance_m < 0.62:
                turn_dir = self.world.best_open_turn_direction()
                act, tgt = _safe_vel(0.0, 0.0, 1.30 * turn_dir)
                tgt[7] = 0.0  # Keep head-mounted ToF aligned forward toward obstacles
            elif min(self.world.tof_left_clearance_m, self.world.tof_right_clearance_m) < 0.48:
                turn_dir = self.world.best_open_turn_direction()
                act, tgt = _safe_vel(0.06, 0.0, 1.25 * turn_dir)
                tgt[7] = 0.0
            else:
                f_bearing, f_dist, f_xy = sm.suggest_frontier_bearing()
                nav_bearing = f_bearing
                if f_xy is not None and f_dist > 0.35:
                    ok_astar, astar_b, _, _ = sm.next_waypoint_bearing_checked(float(f_xy[0]), float(f_xy[1]))
                    if ok_astar:
                        nav_bearing = astar_b
                vyaw = float(np.clip(1.65 * nav_bearing, -1.35, 1.35))
                vx = 0.34 if abs(nav_bearing) < 0.65 else 0.14
                act, tgt = _safe_vel(vx, 0.0, vyaw)
                tgt[7] = float(np.clip(0.20 * nav_bearing, -0.18, 0.18))  # Gentle gaze keeping forward ToF centered
            step_done = self._step_ticks >= max_step_ticks
        elif step.kind == "AVOID_OBSTACLE":
            # Steer smoothly away from obstacle without aggressive backward reversal that can trip on pylons
            turn_dir = self.world.best_open_turn_direction()
            act, tgt = _safe_vel(-0.04, 0.0, 1.15 * turn_dir)
            step_done = (not self.world.obstacle_close and not self.world.cliff_detected and self._step_ticks > 25) or (
                self._step_ticks >= max_step_ticks
            )
        elif step.kind == "REPOSITION_OPEN_SPACE":
            # Turn cleanly into the widest open ToF sector and step forward into clear runway before flipping!
            turn_dir = float(step.params.get("turn_dir", self.world.best_open_turn_direction()))
            min_clear = float(step.params.get("min_clearance_m", 1.15))
            if (self.world.forward_clearance_m < min_clear or self.world.cliff_detected) and self._step_ticks < int(
                max_step_ticks * 0.72
            ):
                act, tgt = _safe_vel(0.0, 0.0, 1.45 * turn_dir)
            else:
                fwd_v = 0.32 if (self.world.forward_clearance_m >= 0.75 and not self.world.cliff_detected) else 0.0
                act, tgt = _safe_vel(fwd_v, 0.0, 0.0)
            if self.world.forward_clearance_m >= min_clear and (not self.world.cliff_detected) and self._step_ticks >= 32:
                step_done = True
                step_outcome = "SUCCESS"
            elif self._step_ticks >= max_step_ticks:
                step_done = True
                if self.world.forward_clearance_m < min_clear or self.world.cliff_detected:
                    step_outcome = "FAILURE"
                    outcome_detail = f"insufficient_clearance_{self.world.forward_clearance_m:.2f}m"
        elif step.kind == "TURN_TO_SOUND":
            bearing = float(step.params.get("bearing_rad", 0.0))
            vyaw = float(np.clip(2.0 * bearing, -1.8, 1.8)) if self._step_ticks < 45 else 0.0
            act, tgt = _safe_vel(0.0, 0.0, vyaw)
            step_done = self._step_ticks >= max_step_ticks
        elif step.kind == "GREET_HUMAN":
            if self.world.person_visible:
                bearing = self.world.person_bearing_rad
            else:
                mem_p = self.world.remembered_bearing("person", obs.now_s)
                bearing = mem_p[0] if mem_p is not None else 0.0
            vyaw = float(np.clip(1.8 * bearing, -1.6, 1.6)) if abs(bearing) > 0.08 else 0.0
            act, tgt = _safe_vel(0.0, 0.0, vyaw)
            tgt[8] = 0.22 * math.sin(self._step_ticks * 0.16)  # friendly head tilt
            tgt[9] = 0.24 * max(0.0, math.sin(self._step_ticks * 0.25))  # happy beak chirp
            step_done = self._step_ticks >= max_step_ticks
        elif step.kind == "NAVIGATE_TO":
            # Fail-closed A* obstacle-avoiding waypoint navigation on the 2D Occupancy SLAM Map!
            gx = float(step.params.get("x", 0.0))
            gy = float(step.params.get("y", 0.0))
            reachable, wp_bearing, goal_dist, _ = self.world.spatial_map.next_waypoint_bearing_checked(gx, gy)
            if goal_dist <= 0.22:
                act, tgt = _safe_vel(0.0, 0.0, 0.0)
                step_done = True
                step_outcome = "SUCCESS"
            elif not reachable:
                act, tgt = _safe_vel(0.0, 0.0, 0.0)
                step_done = True
                step_outcome = "FAILURE"
                outcome_detail = f"nav_unreachable_goal_{gx:.2f}_{gy:.2f}"
            elif self.world.obstacle_close and self.world.forward_clearance_m < 0.28 and abs(wp_bearing) < 0.7:
                turn_dir = self.world.best_open_turn_direction()
                act, tgt = _safe_vel(-0.10, 0.0, 1.35 * turn_dir)
            else:
                vyaw = float(np.clip(1.9 * wp_bearing, -1.55, 1.55))
                vx = float(np.clip(0.42 * max(0.0, math.cos(wp_bearing)), 0.0, 0.44))
                if goal_dist > 0.26 and abs(wp_bearing) < 0.55 and vx < 0.26:
                    vx = 0.26
                act, tgt = _safe_vel(vx, 0.0, vyaw)
                tgt[7] = float(np.clip(0.55 * wp_bearing, -0.45, 0.45))
            if (not step_done) and self._step_ticks >= max_step_ticks:
                step_done = True
                if goal_dist > 0.42:
                    step_outcome = "FAILURE"
                    outcome_detail = f"nav_timeout_dist_{goal_dist:.2f}m"
        elif step.kind == "APPROACH_BALL":
            upcoming_kick = any(s.kind == "KICK_BALL" for s in decision.active_objective.remaining_steps[:1])
            goal_lm = self.world.spatial_map.landmarks.get("goal") if upcoming_kick else None
            ball_lm = self.world.spatial_map.landmarks.get("red_ball")

            # Double-support stabilization phase right before firing high-momentum left-foot kick!
            if self._kick_settle_ticks > 0:
                act, tgt = _safe_vel(0.0, 0.0, 0.0)
                self._kick_settle_ticks += 1
                if self._kick_settle_ticks >= 16:
                    step_done = True
                    step_outcome = "SUCCESS"
            else:
                use_kick_pose = False
                if upcoming_kick and goal_lm is not None and ball_lm is not None:
                    dx_bg = goal_lm.x - ball_lm.x
                    dy_bg = goal_lm.y - ball_lm.y
                    if math.hypot(dx_bg, dy_bg) > 0.22:
                        # Verified 2-stage ball_kick_left_mouth_v1 striker alignment:
                        # Stage 26 cm behind the ball first so the toe NEVER accidentally dribbles the ball,
                        # then step to exact left-foot strike spot (9.9 cm behind, 4.55 cm right, yaw +0.072 rad)
                        # + 16-tick double-support settle for dead-center power strikes!
                        ang_to_goal = math.atan2(dy_bg, dx_bg)
                        yb = float(getattr(self, "kick_yaw_bias", -0.02))
                        bm = float(getattr(self, "kick_back_m", 0.090))
                        rm = float(getattr(self, "kick_right_m", 0.054))
                        kick_yaw = (ang_to_goal + yb + math.pi) % (2.0 * math.pi) - math.pi
                        cs, sn = math.cos(kick_yaw), math.sin(kick_yaw)
                        stage_x = float(np.clip(ball_lm.x - cs * 0.26, -1.36, 1.36))
                        stage_y = float(np.clip(ball_lm.y - sn * 0.26, -1.30, 1.30))
                        spot_x = float(np.clip(ball_lm.x - (cs * bm - sn * rm), -1.36, 1.36))
                        spot_y = float(np.clip(ball_lm.y - (sn * bm + cs * rm), -1.30, 1.30))
                        sm = self.world.spatial_map
                        dx_st = stage_x - sm.pose_x
                        dy_st = stage_y - sm.pose_y
                        stage_d = math.hypot(dx_st, dy_st)
                        dx_s = spot_x - sm.pose_x
                        dy_s = spot_y - sm.pose_y
                        spot_d = math.hypot(dx_s, dy_s)
                        yaw_err = (kick_yaw - sm.pose_yaw + math.pi) % (2.0 * math.pi) - math.pi
                        # Already behind the ball on the correct side -> skip staging directly to final step-in
                        ball_rel_x = (ball_lm.x - sm.pose_x) * cs + (ball_lm.y - sm.pose_y) * sn
                        ball_rel_y = -(ball_lm.x - sm.pose_x) * sn + (ball_lm.y - sm.pose_y) * cs
                        if stage_d <= 0.12 or (0.08 <= ball_rel_x <= 0.38 and abs(ball_rel_y) <= 0.14):
                            self._kick_staged = True
                        use_kick_pose = True
                        if self.world.ball_visible:
                            self._step_ever_saw_ball = True
                        if not self._kick_staged:
                            st_b = (math.atan2(dy_st, dx_st) - sm.pose_yaw + math.pi) % (2.0 * math.pi) - math.pi
                            vyaw = float(np.clip(2.2 * st_b, -1.7, 1.7))
                            vx = float(np.clip(1.6 * stage_d * max(0.0, math.cos(st_b)), 0.0, 0.42))
                            if stage_d > 0.09 and abs(st_b) < 0.55 and vx < 0.24:
                                vx = 0.24
                            act, tgt = _safe_vel(vx, 0.0, vyaw)
                            tgt[5] = 0.32
                            tgt[6] = 0.58
                        elif spot_d <= 0.022 and abs(yaw_err) <= 0.065:
                            act, tgt = _safe_vel(0.0, 0.0, 0.0)
                            self._kick_settle_ticks = 1
                        elif spot_d <= 0.15:
                            # Precision omnidirectional striker micro-alignment (vx + vy lateral strafe + yaw)
                            # so the left foot aligns to within ±1 cm of ball center-line for dead-straight kicks!
                            c_p, s_p = math.cos(sm.pose_yaw), math.sin(sm.pose_yaw)
                            dx_loc = c_p * dx_s + s_p * dy_s
                            dy_loc = -s_p * dx_s + c_p * dy_s
                            vx = float(np.clip(2.8 * dx_loc, -0.24, 0.28))
                            vy = float(np.clip(2.8 * dy_loc, -0.22, 0.22))
                            vyaw = float(np.clip(2.6 * yaw_err, -1.6, 1.6))
                            if abs(dx_loc) > 0.014 and abs(vx) < 0.18:
                                vx = math.copysign(0.18, dx_loc)
                            if abs(dy_loc) > 0.014 and abs(vy) < 0.16:
                                vy = math.copysign(0.16, dy_loc)
                            if abs(yaw_err) > 0.065 and abs(vyaw) < 0.90:
                                vyaw = math.copysign(0.90, yaw_err)
                            act, tgt = _safe_vel(vx, vy, vyaw)
                            tgt[5] = 0.40
                            tgt[6] = 0.70
                        else:
                            # Smoothly decelerate into strike setup spot behind the ball (zero overshoot!)
                            spot_b = (math.atan2(dy_s, dx_s) - sm.pose_yaw + math.pi) % (2.0 * math.pi) - math.pi
                            vyaw = float(np.clip(2.2 * spot_b, -1.7, 1.7))
                            vx = float(np.clip(1.6 * spot_d * max(0.0, math.cos(spot_b)), 0.0, 0.34))
                            if spot_d > 0.048 and abs(spot_b) < 0.55 and vx < 0.22:
                                vx = 0.22
                            act, tgt = _safe_vel(vx, 0.0, vyaw)
                            tgt[5] = 0.42
                            tgt[6] = 0.72

                if not use_kick_pose:
                    if self.world.ball_visible:
                        self._step_ever_saw_ball = True
                        cur_r = float(self.world.visual_range_m)
                        if self._step_min_ball_range_m is None or cur_r < self._step_min_ball_range_m:
                            self._step_min_ball_range_m = cur_r
                        dist = max(0.0, cur_r - 0.170)
                        bearing = self.world.visual_bearing_rad
                        vx = float(np.clip(2.0 * dist * max(0.0, math.cos(bearing)), 0.0, 0.50))
                        if dist > 0.035 and abs(bearing) < 0.45 and vx < 0.34:
                            vx = 0.34
                        vyaw = float(np.clip(2.8 * bearing, -2.2, 2.2))
                        act, tgt = _safe_vel(vx, 0.0, vyaw)
                        tgt[5] = 0.34
                        tgt[6] = 0.62
                        tgt[7] = float(np.clip(0.8 * bearing, -0.45, 0.45))
                        if cur_r <= 0.215 and abs(bearing) < 0.20 and self._step_ticks > 12:
                            if upcoming_kick:
                                self._kick_settle_ticks = 1
                            else:
                                step_done = True
                                step_outcome = "SUCCESS"
                    else:
                        mem_b = self.world.remembered_bearing("red_ball", obs.now_s)
                        if mem_b is not None:
                            b_rad, b_dist, _ = mem_b
                            vyaw = float(np.clip(1.9 * b_rad, -1.6, 1.6))
                            vx = 0.24 if (abs(b_rad) < 0.40 and b_dist > 0.45 and not self.world.obstacle_close) else 0.0
                            act, tgt = _safe_vel(vx, 0.0, vyaw)
                        else:
                            act, tgt = _safe_vel(0.0, 0.0, 1.15)
            # Progress-aware grace: if Microduck actively closed significant distance and is nearly in strike range,
            # extend budget smoothly instead of aborting right at the finish line!
            effective_max_ticks = max_step_ticks + self._approach_grace_ticks
            if (
                not step_done
                and self._step_ticks >= effective_max_ticks
                and self._approach_grace_ticks < 85
                and self.world.ball_visible
                and self.world.visual_range_m < 0.52
                and self._step_start_ball_range_m is not None
                and (self._step_start_ball_range_m - self.world.visual_range_m) >= 0.14
            ):
                self._approach_grace_ticks += 55
                effective_max_ticks = max_step_ticks + self._approach_grace_ticks
            if (not step_done) and self._step_ticks >= effective_max_ticks:
                step_done = True
                if not self.world.ball_visible and not self._step_ever_saw_ball:
                    step_outcome = "FAILURE"
                    outcome_detail = "ball_not_visible"
                elif self.world.ball_visible and self.world.visual_range_m > 0.30:
                    step_outcome = "FAILURE"
                    outcome_detail = f"ball_still_far_{self.world.visual_range_m:.2f}m"
        elif step.kind == "BEAK_BOOP":
            # 100% UPRIGHT BALANCED PLAYFUL NUDGE (replaces faceplanting ground_pick — safe on real hardware!)
            bearing = self.world.visual_bearing_rad if self.world.ball_visible else 0.0
            vx_nudge = 0.44 if 6 <= self._step_ticks < 34 else 0.0
            vyaw_nudge = float(np.clip(2.0 * bearing, -1.2, 1.2))
            act, tgt = _safe_vel(vx_nudge, 0.0, vyaw_nudge)
            bob = 0.10 * math.sin(math.pi * max(0.0, min(1.0, (self._step_ticks - 6) / 26.0)))
            tgt[5] = float(self.default_q[5]) + 0.10 + bob
            tgt[6] = float(self.default_q[6]) + 0.34
            tgt[9] = 0.26 * math.sin(math.pi * (self._step_ticks - 12) / 22.0) if 12 <= self._step_ticks < 34 else 0.0
            if self._step_ticks >= 48:
                step_done = True
                # Verify ball range increased or moved if tracked both before & after
                if (
                    self._step_start_ball_range_m is not None
                    and self.world.ball_visible
                    and abs(self.world.visual_range_m - self._step_start_ball_range_m) < 0.015
                    and self.world.visual_range_m > 0.28
                ):
                    step_outcome = "FAILURE"
                    outcome_detail = "boop_no_contact"
        elif step.kind == "KICK_BALL" and "ball_kick_left" in self._skills:
            act, tgt = self._step_episodic("ball_kick_left", obs, self._step_ticks, 66, use_phase=False)
            if self._step_ticks >= 65:
                step_done = True
                if (
                    self._step_start_ball_range_m is not None
                    and self.world.ball_visible
                    and abs(self.world.visual_range_m - self._step_start_ball_range_m) < 0.02
                    and self.world.visual_range_m > 0.26
                ):
                    step_outcome = "FAILURE"
                    outcome_detail = "kick_missed_target"
        elif step.kind == "SOMERSAULT" and "roulade" in self._skills:
            # Keep ballistic flight latch active through the entire somersault landing so head-tucked ToF rays
            # pointing at the floor/knees never trigger a phantom obstacle spin right into landing momentum.
            act, tgt = self._step_episodic("roulade", obs, self._step_ticks, 90, use_phase=False)
            step_done = (self._step_ticks >= 70 and gz < -0.78) or self._step_ticks >= 98
            self.mind.ballistic_flight_active = not step_done
            if step_done:
                self.world.obstacle_debouncer.reset()
                self.world.obstacle_close = False
                self.world.cliff_debouncer.reset()
                self.world.cliff_detected = False
        elif step.kind == "DEEP_BOW" and "deep_bow_v2" in self._skills:
            act, tgt = self._step_episodic("deep_bow_v2", obs, self._step_ticks, 80, use_phase=True)
            step_done = self._step_ticks >= 76
        elif step.kind == "SPIN" and "spin" in self._skills:
            act, tgt = self._step_episodic("spin", obs, self._step_ticks, 90, use_phase=False)
            step_done = self._step_ticks >= 85
        elif step.kind == "FALL_RECOVER" and "roulade" in self._skills:
            # Tucked roll-to-stand recovery attempt with closed-loop upright verification!
            act, tgt = self._step_episodic("roulade", obs, self._step_ticks, 95, use_phase=False)
            if self._step_ticks >= 40 and gz < -0.78:
                self.world.is_fallen = False
                step_done = True
                step_outcome = "SUCCESS"
            elif self._step_ticks >= max_step_ticks:
                step_done = True
                if gz >= -0.65:
                    step_outcome = "FAILURE"
                    outcome_detail = f"still_tilted_gz_{gz:.2f}"
        elif step.kind == "DUCKMOTION_MOOD" and self._dm_player is not None and self._dm_clips:
            mood_target = (step.target or "bow").lower()
            is_locomotive_mood = mood_target in ("proud_strut",)
            if is_locomotive_mood and (self.world.obstacle_close or self.world.forward_clearance_m < 0.36):
                act, tgt = _safe_vel(0.0, 0.0, 0.0)
                step_done = True
            else:
                done_dm, tgt, act = self._dm_player.step(
                    obs.gyro_3, obs.grav_3, obs.qpos_15, self._prev_qvel, mouth_target=0.04, max_action_slew=None
                )
                step_done = done_dm or (self._step_ticks >= max_step_ticks)
        else:
            act, tgt = _safe_vel(0.0, 0.0, 0.0)
            step_done = self._step_ticks >= max_step_ticks

        # 5. Smooth cosine cross-fade across transitions + thermal-aware servo slew protection
        is_blending = self._blend_rem > 0
        if is_blending:
            prog = (self._blend_total - self._blend_rem + 1) / float(self._blend_total)
            w = 0.5 * (1.0 - math.cos(math.pi * prog))
            applied_tgt = (1.0 - w) * self._blend_from_tgt + w * tgt
            self._blend_rem -= 1
        else:
            applied_tgt = tgt.copy()

        # Protect physical servos against sudden torque spikes when warm (never throttles latched acrobatics)
        if self.world.is_thermal_warn and step.kind not in ("SOMERSAULT", "KICK_BALL", "FALL_RECOVER"):
            max_delta = 0.22
            applied_tgt = self._prev_applied_tgt + np.clip(applied_tgt - self._prev_applied_tgt, -max_delta, max_delta)

        self._prev_applied_tgt = applied_tgt.copy()
        self._last_action = act.copy()
        self._prev_qvel = obs.qvel_15.astype(np.float32).copy()
        self._tick += 1
        self._step_ticks += 1

        if step.kind != "SOMERSAULT":
            self.mind.ballistic_flight_active = False

        if step_done:
            self.mind.report_step_outcome(
                step_outcome,  # type: ignore[arg-type]
                detail=outcome_detail,
                now_s=obs.now_s,
                executed_step_kind=step.kind,
            )
            # Re-evaluate immediately next tick so there is zero dead air!
            self._last_decision = None

        out_target = (
            self.calibration.apply_to_targets(applied_tgt)
            if self.calibration is not None
            else applied_tgt
        )
        # Hard XL330 safety target clamp: strict URDF limits on locomotion/stand/bow;
        # controlled PD-torque headroom (+1.10 rad, within physical XL330 1.0 A current limit)
        # ONLY for frozen official Pollen `roulade` tuck impulse (`neck_pitch` tuck needs +2.06 rad PD setpoint)
        if step.kind in ("SOMERSAULT", "FALL_RECOVER", "KICK_BALL", "DUCKMOTION_MOOD"):
            out_target = np.clip(out_target, MOUTH_V1_Q_MIN - 1.10, MOUTH_V1_Q_MAX + 1.10)
        else:
            out_target = np.clip(out_target, MOUTH_V1_Q_MIN, MOUTH_V1_Q_MAX)

        return RuntimeTickResult(
            ctrl_target_15=out_target,
            decision=decision,
            step_completed=step_done,
            verbal_replies=verbal_replies,
            is_blending=is_blending,
            active_policy_name=decision.active_policy_name,
            active_policy_model=decision.active_policy_model,
            step_outcome=step_outcome if step_done else None,
            balance_arrest_active=balance_arrest,
        )

    def get_dashboard_snapshot(self) -> dict[str, Any]:
        """Export full live telemetry + cognitive reasoning state + active 50 Hz policy for `dashboard.py`."""
        mental = self.mind.describe_mental_state(self.world)
        ws = self.world.to_dict()
        pol_name = self._last_decision.active_policy_name if self._last_decision is not None else "Locomotion RL"
        pol_model = self._last_decision.active_policy_model if self._last_decision is not None else "velocity_mouth_v1 · 50 Hz"
        return {
            **ws,
            "mental_state": mental,
            "active_policy_name": pol_name,
            "active_policy_model": pol_model,
            "tier1_intent": mental["current_activity"],
            "tier2_world": f"mood={mental['mood']} | batt={self.world.battery_percent:.0f}% | temp={self.world.servo_max_temp_c:.0f}C",
            "tier3_plan": ", ".join(mental["remaining_steps_in_current"]) or (
                mental["planned_next_candidates"][0]["title"] if mental["planned_next_candidates"] else "Autonomous"
            ),
            "tier4_policy": f"{pol_name} ({pol_model})",
            "calibration_active": self.calibration is not None,
            "calibration_robot_id": self.calibration.robot_id if self.calibration is not None else None,
            "recent_replies": self.reply_history[-5:],
        }

    def run_physical_loop(
        self,
        *,
        robotd_endpoint: str = "/run/robotd.sock",
        tofd_endpoint: str = "/run/tofd/tof.sock",
        enable_mic: bool = True,
        max_duration_s: Optional[float] = None,
        camera_hook: Optional[Callable[[], Optional[np.ndarray]]] = None,
        vision_detector: Optional[Any] = None,
        robotd_client: Optional[Any] = None,
        tofd_client: Optional[Any] = None,
    ) -> dict[str, Any]:
        """Run the 50 Hz autonomous life loop live on a physical Pollen Microduck via real JSON-RPCs."""
        from .pollen_bridge import PollenRobotdClient, PollenTofClient, parse_pollen_robot_state

        robotd = robotd_client if robotd_client is not None else PollenRobotdClient(robotd_endpoint)
        tofd = tofd_client if tofd_client is not None else PollenTofClient(tofd_endpoint)
        if not robotd.connect():
            raise ConnectionError(f"Could not connect to Pollen robotd at {robotd_endpoint}")
        if hasattr(robotd, "hello"):
            robotd.hello("duckbrain")
        if hasattr(robotd, "get_health") and hasattr(self.world, "update_from_health"):
            h_resp = robotd.get_health()
            if isinstance(h_resp, dict) and isinstance(h_resp.get("result"), dict):
                self.world.update_from_health(h_resp["result"])
        if hasattr(robotd, "subscribe_state"):
            robotd.subscribe_state(lambda st: self.world.update_from_robot_state(st), hz=50)
        tofd.connect()  # Optional: gracefully degrades if ToF daemon not present

        if enable_mic:
            self.audio_bus.start_microphone_listener()

        _SKILL_RPC_MAP: dict[str, str] = {
            "SOMERSAULT": "roulade",
            "FALL_RECOVER": "roulade",
            "KICK_BALL": "kick_left",
            "DEEP_BOW": "bow",
            "SPIN": "spin",
        }
        last_dispatched_skill_sig: Optional[tuple[str, str, int, int]] = None
        stop_sent = False
        ticks_run = 0
        rpc_calls = 0
        t0 = time.monotonic()
        try:
            while True:
                tick_start = time.monotonic()
                elapsed = tick_start - t0
                if max_duration_s is not None and elapsed >= max_duration_s:
                    break

                rstate = getattr(robotd, "last_state", None) or {}
                if ticks_run > 0 and ticks_run % 50 == 0 and hasattr(robotd, "get_health") and hasattr(self.world, "update_from_health"):
                    h_resp = robotd.get_health()
                    if isinstance(h_resp, dict) and isinstance(h_resp.get("result"), dict):
                        self.world.update_from_health(h_resp["result"])
                if rstate:
                    self.world.update_from_robot_state(rstate)
                tof_frame = getattr(tofd, "last_tof_frame", None) or {}
                if tof_frame:
                    self.world.update_from_tof_frame(tof_frame)

                # Optional live head-camera capture + ONNX/RKNN vision detector -> WorldState
                if camera_hook is not None and vision_detector is not None and (ticks_run % 5 == 0):
                    frame_rgb = camera_hook()
                    if frame_rgb is not None:
                        dets = vision_detector.detect(frame_rgb)
                        ball_det = next((d for d in dets if getattr(d, "label", "") in ("red_ball", "ball")), None)
                        if ball_det is not None:
                            h_img, w_img = frame_rgb.shape[:2]
                            cx = 0.5 * (ball_det.bbox_xyxy[0] + ball_det.bbox_xyxy[2])
                            bw = max(6.0, float(ball_det.bbox_xyxy[2] - ball_det.bbox_xyxy[0]))
                            focal = (0.5 * h_img) / math.tan(math.radians(76.0) * 0.5)
                            bearing = -math.atan2(cx - 0.5 * w_img, focal)
                            rng = float(np.clip((0.084 * focal) / bw, 0.12, 2.8))
                            self.world.update_visual_tracking(True, bearing, rng, now_s=elapsed)
                        else:
                            self.world.update_visual_tracking(False, 0.0, 1.0, now_s=elapsed)
                        person_det = next((d for d in dets if getattr(d, "label", "") == "person"), None)
                        if person_det is not None:
                            h_img, w_img = frame_rgb.shape[:2]
                            cx = 0.5 * (person_det.bbox_xyxy[0] + person_det.bbox_xyxy[2])
                            bh = max(12.0, float(person_det.bbox_xyxy[3] - person_det.bbox_xyxy[1]))
                            focal = (0.5 * h_img) / math.tan(math.radians(76.0) * 0.5)
                            pb = -math.atan2(cx - 0.5 * w_img, focal)
                            pr = float(np.clip((1.55 * focal) / bh, 0.4, 3.5))
                            self.world.update_person_sighting(True, pb, pr, waving=False, now_s=elapsed)
                        else:
                            self.world.update_person_sighting(False, now_s=elapsed)

                parsed_state = parse_pollen_robot_state(rstate)
                raw_qpos = parsed_state["joint_positions"]
                if raw_qpos is not None:
                    qpos_arr = np.asarray(raw_qpos, dtype=np.float64).reshape(-1)
                    if qpos_arr.size == 14:
                        qpos = np.insert(qpos_arr, 9, float(self.default_q[9]))
                    elif qpos_arr.size >= 15:
                        qpos = qpos_arr[:15]
                    else:
                        qpos = self.default_q.copy()
                        qpos[: qpos_arr.size] = qpos_arr
                else:
                    qpos = self.default_q.copy()

                raw_qvel = parsed_state["joint_velocities"]
                if raw_qvel is not None:
                    qvel_arr = np.asarray(raw_qvel, dtype=np.float64).reshape(-1)
                    if qvel_arr.size == 14:
                        qvel = np.insert(qvel_arr, 9, 0.0)
                    elif qvel_arr.size >= 15:
                        qvel = qvel_arr[:15]
                    else:
                        qvel = np.zeros(15, dtype=np.float64)
                        qvel[: qvel_arr.size] = qvel_arr
                else:
                    qvel = np.zeros(15, dtype=np.float64)

                gyro = np.asarray(parsed_state["gyro"], dtype=np.float64)[:3]
                grav = np.asarray(parsed_state["gravity"], dtype=np.float64)[:3]

                res = self.step_tick(RobotObservation(qpos_15=qpos, qvel_15=qvel, gyro_3=gyro, grav_3=grav, now_s=elapsed))
                ticks_run += 1
                if res.decision.voice_cue:
                    self.audio_bus.play_duck_chirp_async(res.decision.voice_cue)

                step_kind = res.decision.active_step.kind
                safety_halt = (
                    self.world.is_brownout_risk
                    or self.world.is_fallen
                    or res.balance_arrest_active
                    or step_kind in ("STOP", "SAFE_SLEEP")
                )
                if safety_halt:
                    if not stop_sent:
                        robotd.stop()
                        stop_sent = True
                        rpc_calls += 1
                    else:
                        robotd.move(0.0, 0.0, 0.0)
                        rpc_calls += 1
                elif hasattr(robotd, "is_pad_driving") and robotd.is_pad_driving():
                    stop_sent = False
                elif step_kind in _SKILL_RPC_MAP or step_kind == "DUCKMOTION_MOOD":
                    stop_sent = False
                    if self._active_step_sig != last_dispatched_skill_sig:
                        if step_kind == "DUCKMOTION_MOOD":
                            skill_name = (res.decision.active_step.target or "bow").replace("proud_bow", "bow")
                        else:
                            skill_name = _SKILL_RPC_MAP[step_kind]
                        robotd.do_skill(skill_name)
                        last_dispatched_skill_sig = self._active_step_sig
                        rpc_calls += 1
                else:
                    stop_sent = False
                    vx, vy, vyaw = self._last_cmd_twist
                    robotd.move(float(vx), float(vy), float(vyaw))
                    head_cmd = res.ctrl_target_15[5:9] - self.default_q[5:9]
                    robotd.head(
                        float(head_cmd[0]),
                        float(head_cmd[1]),
                        float(head_cmd[2]),
                        float(head_cmd[3]),
                    )
                    mouth_open = float(np.clip((res.ctrl_target_15[9] - self.default_q[9]) / 0.44, 0.0, 1.0))
                    robotd.mouth(mouth_open)
                    rpc_calls += 3

                sleep_s = DT_CTRL - (time.monotonic() - tick_start)
                if sleep_s > 0.0:
                    time.sleep(sleep_s)
        finally:
            try:
                robotd.stop()
            except Exception:
                pass
            self.audio_bus.stop_microphone_listener()
            tofd.close()
            robotd.close()
        return {"ticks_run": ticks_run, "rpc_calls": rpc_calls}
