"""Autonomous Cognitive Reasoning Engine for Microduck (`AutonomousDuckMind`).

Gives Microduck an open-ended, self-preserving autonomous life loop capable of:
  1. Intrinsic drives & mood dynamics (curiosity, playfulness, social_affection, fatigue, caution).
  2. Unified priority weighing across:
       - Tier 0: Non-negotiable survival reflexes (E-STOP, fall recovery, cliff/obstacle, thermal/battery safe-sleep)
       - Tier 1: Urgent & normal on-the-fly verbal missions injected via live audio
       - Tier 2: Salient perceptual events (red ball entering FOV, waving human, sudden sound, novel object)
       - Tier 3: Intrinsic autonomous behaviors (explore/patrol, play, expressive DuckMotion mood, rest/cool down)
  3. Reactive mind-changing with hysteresis & safe skill latching (prevents jitter, resumes interrupted missions,
     and allows verbal cancellation / replanning mid-flight).
  4. Meta-cognitive self-awareness (`describe_mental_state()`, `answer_status_query()`): can articulate what it is
     currently doing, why it chose it over competing candidates, and what it plans/wants to do next.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Literal, Optional
import uuid

from .cognitive_memory import EpisodicMemory, ObjectiveTelemetryLedger, _atomic_write_json
from .logit_masking import mask_invalid_actions
from .world_state import WorldState

ObjectiveSource = Literal["SAFETY", "VERBAL_COMMAND", "PERCEPTION_EVENT", "INTRINSIC_DRIVE"]
MoodName = Literal[
    "CURIOUS",
    "PLAYFUL",
    "SHY",
    "EXCITED",
    "PROUD",
    "DISAPPOINTED",
    "TIRED",
    "CAUTIOUS",
    "ATTENTIVE",
]

# High-torque acrobatic steps that must be throttled when servos are warm or battery is low
HIGH_TORQUE_STEPS: set[str] = {"SOMERSAULT", "KICK_BALL", "SPIN"}
# Physically non-interruptible steps (only ballistic flight may defer non-ESTOP/non-FALL safety!)
LATCHED_STEPS: set[str] = {"SOMERSAULT", "KICK_BALL", "FALL_RECOVER"}
# Closed-loop retryable motor steps (re-attempt on verified miss before abandoning)
RETRYABLE_STEPS: set[str] = {"APPROACH_BALL", "KICK_BALL", "BEAK_BOOP", "FALL_RECOVER", "REPOSITION_OPEN_SPACE"}
SOMERSAULT_MIN_CLEARANCE_M: float = 1.15
ACROBATIC_MAX_LAUNCH_TILT_DEG: float = 18.0
ACROBATIC_MAX_LAUNCH_GYRO_RAD_S: float = 1.2

# Canonical action vocabulary for `mask_invalid_actions` safety-mask enforcement
_STEP_TO_MASK_ACTION: dict[str, str] = {
    "STOP": "STOP",
    "SAFE_SLEEP": "SIT",
    "REST_CROUCH": "SIT",
    "STABILIZE_UPRIGHT": "STOP",
    "SOMERSAULT": "SOMERSAULT",
    "KICK_BALL": "KICK",
    "SPIN": "SPIN",
    "PATROL": "WALK",
    "NAVIGATE_TO": "WALK",
    "APPROACH_BALL": "WALK",
    "AVOID_OBSTACLE": "AVOID",
    "REPOSITION_OPEN_SPACE": "TURN",
    "GREET_HUMAN": "GREET",
    "SCAN_ROOM": "SCAN",
    "DEEP_BOW": "BOW",
    "DUCKMOTION_MOOD": "MOOD",
    "BEAK_BOOP": "BOOP",
    "FALL_RECOVER": "RECOVER",
    "TURN_TO_SOUND": "TURN",
}
_MASK_VOCAB: list[str] = sorted(set(_STEP_TO_MASK_ACTION.values()))


def active_policy_for_step(step: "BehaviorStep") -> tuple[str, str]:
    """Return human-readable `(policy_name, model_subtitle)` for the active 50 Hz ONNX policy."""
    if step.kind == "SOMERSAULT" or step.kind == "FALL_RECOVER":
        return ("Somersault RL", "roulade_mouth_v1 · 50 Hz")
    if step.kind == "KICK_BALL":
        return ("Ball Kick RL", "ball_kick_left · 50 Hz")
    if step.kind == "DEEP_BOW":
        return ("Deep Bow RL", "deep_bow_v2 · 50 Hz")
    if step.kind == "SPIN":
        return ("Spin RL", "spin_mouth_v1 · 50 Hz")
    if step.kind == "DUCKMOTION_MOOD":
        mood_label = (step.target or "bow").replace("proud_bow", "bow").replace("_", " ").title()
        return (f"DuckMotion {mood_label}", "universal_v7_pi_fast · 50 Hz")
    return ("Locomotion RL", "velocity_mouth_v1 · 50 Hz")


@dataclass
class BehaviorStep:
    """Single executable motor or expressive step inside an Objective."""

    kind: str  # e.g. SCAN_ROOM, PATROL, APPROACH_BALL, BEAK_BOOP, KICK_BALL, REPOSITION_OPEN_SPACE, SOMERSAULT, DUCKMOTION_MOOD
    target: Optional[str] = None
    duration_s: float = 2.5
    voice_cue: Optional[str] = None
    params: dict[str, Any] = field(default_factory=dict)
    retries: int = 0
    max_retries: int = 2

    def describe(self) -> str:
        if self.kind == "REPOSITION_OPEN_SPACE":
            return "line up on the open floor"
        if self.kind == "STABILIZE_UPRIGHT":
            return "steady my balance upright"
        if self.kind == "NAVIGATE_TO":
            gx = float(self.params.get("x", 0.0))
            gy = float(self.params.get("y", 0.0))
            return f"navigate via A* to ({gx:+.2f}, {gy:+.2f}) m"
        if self.kind == "GREET_HUMAN":
            return "turn and greet you"
        if self.kind == "APPROACH_BALL":
            return "line up on the red ball"
        if self.kind == "KICK_BALL":
            return "kick the red ball"
        if self.kind == "BEAK_BOOP":
            return "boop the red ball"
        if self.kind == "DUCKMOTION_MOOD" and self.target:
            mood_nice = self.target.replace("proud_bow", "bow").replace("_", " ")
            return "take a bow" if mood_nice == "bow" else f"{mood_nice} expression"
        nice_kind = self.kind.lower().replace("_", " ")
        if self.target:
            tgt_nice = self.target.replace("_", " ")
            return f"{nice_kind} with the {tgt_nice}"
        return nice_kind

    def to_dict(self) -> dict[str, Any]:
        return {
            "kind": self.kind,
            "target": self.target,
            "duration_s": self.duration_s,
            "voice_cue": self.voice_cue,
            "params": dict(self.params),
        }


@dataclass
class Objective:
    """A structured autonomous or verbally-injected mission with multi-step plan and priority metadata."""

    title: str
    source: ObjectiveSource
    steps: list[BehaviorStep]
    base_priority: float
    reason: str = ""
    objective_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    created_ts: float = 0.0
    step_index: int = 0
    step_started_ts: float = 0.0
    resumable: bool = True
    urgent: bool = False
    completed: bool = False
    cancelled: bool = False
    expires_at_ts: Optional[float] = None
    dedup_key: Optional[str] = None

    @property
    def current_step(self) -> Optional[BehaviorStep]:
        if 0 <= self.step_index < len(self.steps):
            return self.steps[self.step_index]
        return None

    @property
    def remaining_steps(self) -> list[BehaviorStep]:
        return self.steps[self.step_index + 1 :] if self.step_index + 1 < len(self.steps) else []

    def is_latched_step(self) -> bool:
        st = self.current_step
        return st is not None and st.kind in LATCHED_STEPS

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.objective_id,
            "title": self.title,
            "source": self.source,
            "base_priority": round(self.base_priority, 1),
            "reason": self.reason,
            "step_index": self.step_index,
            "total_steps": len(self.steps),
            "current_step": self.current_step.to_dict() if self.current_step else None,
            "remaining_steps": [s.describe() for s in self.remaining_steps],
            "urgent": self.urgent,
        }


@dataclass
class DriveState:
    """Continuous internal motivations (0.0 to 1.0) governing autonomous personality & endurance."""

    curiosity: float = 0.55
    playfulness: float = 0.50
    social_affection: float = 0.45
    fatigue: float = 0.10
    caution: float = 0.15
    satisfaction: float = 0.50

    def clamp(self) -> None:
        self.curiosity = max(0.0, min(1.0, self.curiosity))
        self.playfulness = max(0.0, min(1.0, self.playfulness))
        self.social_affection = max(0.0, min(1.0, self.social_affection))
        self.fatigue = max(0.0, min(1.0, self.fatigue))
        self.caution = max(0.0, min(1.0, self.caution))
        self.satisfaction = max(0.0, min(1.0, self.satisfaction))

    def to_dict(self) -> dict[str, float]:
        return {
            "curiosity": round(self.curiosity, 3),
            "playfulness": round(self.playfulness, 3),
            "social_affection": round(self.social_affection, 3),
            "fatigue": round(self.fatigue, 3),
            "caution": round(self.caution, 3),
            "satisfaction": round(self.satisfaction, 3),
        }


@dataclass
class MindDecision:
    """Output of one cognitive reasoning tick."""

    active_objective: Objective
    active_step: BehaviorStep
    switched_mind: bool
    switch_reason: Optional[str]
    mood: MoodName
    voice_cue: Optional[str]
    thermal_adapted: bool
    priority_board: list[dict[str, Any]]
    spatial_repositioned: bool = False
    active_policy_name: str = "Locomotion RL"
    active_policy_model: str = "velocity_mouth_v1 · 50 Hz"


class AutonomousDuckMind:
    """Self-aware, priority-weighing autonomous brain for full-battery Microduck life loops."""

    COMMITMENT_HYSTERESIS = 8.0
    LATCH_BONUS = 14.0

    def __init__(self, *, now_s: float = 0.0) -> None:
        self.now_s: float = float(now_s)
        self.drives = DriveState()
        self.mood: MoodName = "CURIOUS"

        self.active_objective: Optional[Objective] = None
        self.mission_queue: list[Objective] = []  # Verbal + paused resumable missions
        self.estop_active: bool = False
        self.ballistic_flight_active: bool = False  # True ONLY during airborne SOMERSAULT frames 0..65
        self.last_refusal_message: Optional[str] = None
        self.last_priority_board: list[dict[str, Any]] = []

        self.mind_change_log: deque[dict[str, Any]] = deque(maxlen=40)
        self.completed_log: deque[dict[str, Any]] = deque(maxlen=30)
        self.episodic_memory = EpisodicMemory()
        self.telemetry_ledger = ObjectiveTelemetryLedger()
        self._last_coverage_pct: float = 0.0
        self._last_pose_xy: tuple[float, float] = (0.0, 0.0)

        # Cooldowns so Microduck doesn't spam the exact same perceptual trigger endlessly
        self._last_ball_play_ts: float = -999.0
        self._last_human_greet_ts: float = -999.0
        self._last_sound_turn_ts: float = -999.0
        self._last_novel_ts: float = -999.0
        self._last_mood_express_ts: float = -999.0
        self._last_hazard_avoid_ts: float = -999.0

    # ------------------------------------------------------------------
    # External Mission Injection, Cancellation, & Emergency Control
    # ------------------------------------------------------------------

    def inject_objective(
        self,
        objective: Objective,
        *,
        cancel_existing_verbal: bool = False,
        now_s: Optional[float] = None,
    ) -> None:
        """Inject a new objective on the fly (from verbal audio, dashboard, or planner)."""
        t = self.now_s if now_s is None else float(now_s)
        objective.created_ts = t
        if objective.source == "VERBAL_COMMAND":
            # Clear E-STOP if user explicitly gives a new non-stop command
            if objective.steps and objective.steps[0].kind != "STOP":
                self.estop_active = False

        if cancel_existing_verbal:
            self.cancel_verbal_missions(reason=f"Replaced by new verbal mission '{objective.title}'", now_s=t)

        # Deduplicate perceptual/safety objectives with identical dedup_key
        if objective.dedup_key:
            self.mission_queue = [o for o in self.mission_queue if o.dedup_key != objective.dedup_key]

        self.mission_queue.append(objective)
        self.drives.social_affection = min(1.0, self.drives.social_affection + 0.12)
        self.drives.curiosity = min(1.0, self.drives.curiosity + 0.08)

    def cancel_verbal_missions(self, reason: str = "Cancelled by user", *, now_s: Optional[float] = None) -> int:
        """Cancel active and queued verbal missions ("never mind / cancel that")."""
        t = self.now_s if now_s is None else float(now_s)
        removed = 0
        kept: list[Objective] = []
        for obj in self.mission_queue:
            if obj.source == "VERBAL_COMMAND":
                obj.cancelled = True
                removed += 1
            else:
                kept.append(obj)
        self.mission_queue = kept

        if self.active_objective is not None and self.active_objective.source == "VERBAL_COMMAND":
            old_title = self.active_objective.title
            self.active_objective.cancelled = True
            self.active_objective = None
            removed += 1
            self._log_mind_change(t, old_title, "RE-EVALUATE", f"Cancelled: {reason}")
        return removed

    def trigger_estop(self, reason: str = "Verbal or operator emergency stop", *, now_s: Optional[float] = None) -> None:
        t = self.now_s if now_s is None else float(now_s)
        self.estop_active = True
        self.cancel_verbal_missions(reason=reason, now_s=t)
        self.active_objective = Objective(
            title="Emergency Stop",
            source="SAFETY",
            steps=[BehaviorStep(kind="STOP", duration_s=9999.0, voice_cue="alert")],
            base_priority=100.0,
            reason=reason,
            created_ts=t,
            step_started_ts=t,
            resumable=False,
            urgent=True,
            dedup_key="safety_estop",
        )
        self._log_mind_change(t, "ANY", "Emergency Stop", reason)

    def clear_estop(self, *, now_s: Optional[float] = None) -> None:
        t = self.now_s if now_s is None else float(now_s)
        if self.estop_active:
            self.estop_active = False
            if self.active_objective and self.active_objective.dedup_key == "safety_estop":
                self.active_objective = None
            self._log_mind_change(t, "Emergency Stop", "AUTONOMOUS_RESUME", "E-STOP cleared")

    # ------------------------------------------------------------------
    # Step Completion & Failure Reporting from Motor Executor
    # ------------------------------------------------------------------

    def report_step_outcome(
        self,
        outcome: Literal["SUCCESS", "FAILURE"],
        *,
        detail: str = "",
        now_s: Optional[float] = None,
        executed_step_kind: Optional[str] = None,
    ) -> None:
        """Inform the cognitive mind that the active motor step finished or failed."""
        t = self.now_s if now_s is None else float(now_s)
        obj = self.active_objective
        if obj is None:
            return
        step = obj.current_step
        actual_kind = executed_step_kind or (step.kind if step is not None else "")
        adapted_from = step.params.get("adapted_from") if (step is not None and isinstance(step.params, dict)) else None
        if outcome == "SUCCESS":
            self.drives.satisfaction = min(1.0, self.drives.satisfaction + 0.14)
            if actual_kind in ("BEAK_BOOP", "KICK_BALL"):
                self._last_ball_play_ts = t
                self.drives.playfulness = max(0.15, self.drives.playfulness - 0.18)
            elif actual_kind == "GREET_HUMAN":
                self._last_human_greet_ts = t
            elif actual_kind == "AVOID_OBSTACLE":
                self._last_hazard_avoid_ts = t
            elif actual_kind == "REST_CROUCH":
                self.drives.fatigue = max(0.05, self.drives.fatigue - 0.35)
            elif actual_kind == "DUCKMOTION_MOOD":
                self._last_mood_express_ts = t
            elif actual_kind == "SOMERSAULT" and adapted_from is None:
                # Autonomous showmanship: after sticking a real (non-thermally-downgraded) somersault,
                # Microduck decides on its own to take a bow!
                has_upcoming_mood = any(s.kind in ("DUCKMOTION_MOOD", "DEEP_BOW") for s in obj.remaining_steps)
                if (not has_upcoming_mood) and self.drives.fatigue < 0.70:
                    obj.steps.insert(
                        obj.step_index + 1,
                        BehaviorStep(
                            kind="DUCKMOTION_MOOD",
                            target="bow",
                            duration_s=2.4,
                            voice_cue="coo",
                            params={"autonomous_showmanship": True, "thought": "Nailed it — time to take a bow!"},
                        ),
                    )
                    self._log_mind_change(t, obj.title, obj.title, "Autonomous showmanship: decided to take a bow after somersault")

            self.telemetry_ledger.on_step_succeeded(obj.objective_id)
            if step is not None:
                ep_detail = detail or (f"adapted_from_{adapted_from}" if adapted_from else actual_kind)
                self.episodic_memory.record_episode(
                    t_s=t,
                    kind="STEP_DONE",
                    title=obj.title,
                    outcome="SUCCESS",
                    location_xy=self._last_pose_xy,
                    target=step.target,
                    detail=ep_detail,
                    mood=self.mood,
                    skill_key=actual_kind,
                )

            obj.step_index += 1
            obj.step_started_ts = t
            if obj.step_index >= len(obj.steps):
                obj.completed = True
                self.completed_log.append({
                    "t_s": round(t, 2),
                    "title": obj.title,
                    "source": obj.source,
                    "detail": detail or "completed",
                })
                self.telemetry_ledger.on_objective_finished(
                    objective_id=obj.objective_id,
                    outcome="SUCCESS",
                    now_s=t,
                    coverage_pct=self._last_coverage_pct,
                )
                self.episodic_memory.record_episode(
                    t_s=t,
                    kind="OBJECTIVE_DONE",
                    title=obj.title,
                    outcome="SUCCESS",
                    location_xy=self._last_pose_xy,
                    target=step.target if step else None,
                    detail=detail or "completed",
                    mood=self.mood,
                )
                self.active_objective = None
        else:
            # Closed-loop retry for recoverable motor misses BEFORE abandoning the objective!
            if step is not None and step.kind in RETRYABLE_STEPS and step.retries < step.max_retries:
                step.retries += 1
                self.telemetry_ledger.on_step_retried(obj.objective_id, reason=detail or f"{step.kind}_retry")
                self.drives.caution = min(1.0, self.drives.caution + 0.06)
                if step.kind in ("KICK_BALL", "BEAK_BOOP"):
                    # Re-approach the ball cleanly at its new physics position before retrying!
                    if obj.step_index > 0 and obj.steps[obj.step_index - 1].kind == "APPROACH_BALL":
                        obj.step_index -= 1
                        obj.steps[obj.step_index].retries = 0
                    else:
                        obj.steps.insert(
                            obj.step_index,
                            BehaviorStep(kind="APPROACH_BALL", target=step.target or "red_ball", duration_s=3.6, voice_cue="inquire"),
                        )
                elif step.kind == "APPROACH_BALL" and detail == "ball_not_visible":
                    # Insert a short targeted scan before retrying approach so we re-acquire the landmark
                    step.duration_s = max(step.duration_s, 4.0)
                elif step.kind == "REPOSITION_OPEN_SPACE":
                    # Continue sweeping around the compass in the same direction instead of reversing back toward the wall!
                    step.duration_s = max(step.duration_s, 3.2)
                obj.step_started_ts = t
                self._log_mind_change(
                    t,
                    obj.title,
                    obj.title,
                    f"Closed-loop retry {step.retries}/{step.max_retries} after {step.kind} miss ({detail or 'unverified'})",
                )
                return

            # Exhausted retries or non-retryable failure -> record disappointment & refusal if clearance blocked
            if step is not None and (
                detail.startswith("insufficient_clearance") or step.kind == "REPOSITION_OPEN_SPACE"
            ):
                self.last_refusal_message = (
                    f"I cannot safely complete '{obj.title}' here — insufficient open floor clearance "
                    f"({detail or 'blocked'})."
                )
            self.drives.satisfaction = max(0.0, self.drives.satisfaction - 0.18)
            self.drives.caution = min(1.0, self.drives.caution + 0.15)
            self.telemetry_ledger.on_objective_finished(
                objective_id=obj.objective_id,
                outcome="FAILURE",
                now_s=t,
                coverage_pct=self._last_coverage_pct,
                failure_reason=detail or (step.kind if step else "aborted"),
            )
            self.episodic_memory.record_episode(
                t_s=t,
                kind="OBJECTIVE_FAIL",
                title=obj.title,
                outcome="FAILURE",
                location_xy=self._last_pose_xy,
                target=step.target if step else None,
                detail=detail or (step.kind if step else "aborted"),
                mood=self.mood,
                skill_key=step.kind if step else None,
            )
            self._log_mind_change(
                t,
                obj.title,
                "REPLAN_AFTER_FAILURE",
                f"Step {step.kind if step else '?'} failed ({detail or 'aborted'})",
            )
            obj.cancelled = True
            self.active_objective = None

    # ------------------------------------------------------------------
    # Internal Drives & Mood Update
    # ------------------------------------------------------------------

    def _update_drives_and_mood(self, world: WorldState, dt_s: float) -> None:
        dt = max(0.0, min(2.0, dt_s))
        active_kind = self.active_objective.current_step.kind if (self.active_objective and self.active_objective.current_step) else "IDLE"

        # Fatigue dynamics: high-torque skills & warm servos drain energy; rest restores it
        if active_kind in HIGH_TORQUE_STEPS:
            self.drives.fatigue += 0.045 * dt
        elif active_kind in ("PATROL", "APPROACH_BALL", "SCAN_ROOM", "DUCKMOTION_MOOD"):
            self.drives.fatigue += 0.012 * dt
        elif active_kind in ("REST_CROUCH", "SAFE_SLEEP", "STOP"):
            self.drives.fatigue -= 0.060 * dt
        else:
            self.drives.fatigue += 0.004 * dt

        if world.is_thermal_warn:
            self.drives.fatigue += 0.04 * dt
        if world.battery_percent < 30.0:
            self.drives.fatigue += 0.03 * dt

        # Curiosity adapts dynamically to REAL spatial map coverage (avoids permanent 1.00 peg!)
        cov = world.spatial_map.coverage_pct
        self._last_coverage_pct = cov
        self._last_pose_xy = (world.spatial_map.pose_x, world.spatial_map.pose_y)
        if active_kind in ("PATROL", "SCAN_ROOM", "IDLE"):
            if cov < 40.0:
                self.drives.curiosity += 0.014 * dt
            elif cov > 55.0:
                self.drives.curiosity -= 0.028 * dt
            else:
                self.drives.curiosity -= 0.006 * dt
        elif cov > 45.0:
            self.drives.curiosity -= 0.010 * dt
        if world.ball_visible or world.novel_object_label:
            self.drives.curiosity += 0.015 * dt
            self.drives.playfulness += 0.028 * dt
        else:
            self.drives.playfulness += 0.006 * dt

        if world.person_visible:
            self.drives.social_affection += (0.045 if world.person_waving else 0.018) * dt
        else:
            self.drives.social_affection -= 0.010 * dt

        # Caution spikes sharply on real falls/cliffs, gently on close obstacles, and relaxes cleanly when safe
        if world.is_fallen or world.is_near_fall or world.cliff_detected:
            self.drives.caution += 0.28 * dt
        elif world.obstacle_close:
            self.drives.caution += 0.08 * dt
        else:
            self.drives.caution -= 0.14 * dt

        self.drives.clamp()

        # Derive coherent expressive mood from drives & world state
        if world.is_brownout_risk or world.is_thermal_critical or self.drives.fatigue >= 0.72:
            self.mood = "TIRED"
        elif world.is_near_fall or world.cliff_detected or self.drives.caution >= 0.65:
            self.mood = "CAUTIOUS"
        elif self.active_objective and self.active_objective.source == "VERBAL_COMMAND":
            self.mood = "ATTENTIVE"
        elif self.drives.satisfaction >= 0.78 and self.completed_log:
            self.mood = "PROUD"
        elif world.ball_visible and self.drives.playfulness >= 0.55:
            self.mood = "EXCITED"
        elif world.person_visible and self.drives.social_affection >= 0.55:
            self.mood = "PLAYFUL"
        elif self.drives.satisfaction <= 0.30:
            self.mood = "DISAPPOINTED"
        elif self.drives.caution >= 0.42:
            self.mood = "SHY"
        else:
            self.mood = "CURIOUS"

    # ------------------------------------------------------------------
    # Candidate Generation & Dynamic Priority Scoring
    # ------------------------------------------------------------------

    def _generate_reflex_candidates(self, world: WorldState, now_s: float) -> list[Objective]:
        cands: list[Objective] = []
        if self.estop_active:
            cands.append(Objective(
                title="Emergency Stop",
                source="SAFETY",
                steps=[BehaviorStep(kind="STOP", duration_s=9999.0)],
                base_priority=100.0,
                reason="Operator E-STOP active",
                created_ts=now_s,
                resumable=False,
                urgent=True,
                dedup_key="safety_estop",
            ))
            return cands

        if world.is_fallen:
            cands.append(Objective(
                title="Recover From Fall",
                source="SAFETY",
                steps=[BehaviorStep(kind="FALL_RECOVER", duration_s=3.0, voice_cue="alert")],
                base_priority=98.0,
                reason=f"Fall detected (tilt={world.tilt_deg:.1f} deg)",
                created_ts=now_s,
                resumable=False,
                urgent=True,
                dedup_key="safety_fall",
            ))

        # Suppress obstacle avoidance when deliberately closing on the target red ball (prevents Striker Drill preemption!)
        active_step_kind = (
            self.active_objective.current_step.kind
            if (self.active_objective is not None and self.active_objective.current_step is not None)
            else ""
        )
        closing_on_ball = active_step_kind in ("APPROACH_BALL", "KICK_BALL", "BEAK_BOOP")
        hazard_cooldown_ok = (now_s - self._last_hazard_avoid_ts) >= 1.8
        close_wall = world.obstacle_close and world.forward_clearance_m < (0.10 if closing_on_ball else 0.25)
        if world.cliff_detected or (close_wall and hazard_cooldown_ok):
            why = "Table edge/cliff detected by ToF" if world.cliff_detected else f"Obstacle {world.forward_clearance_m:.2f}m ahead"
            cands.append(Objective(
                title="Avoid Hazard",
                source="SAFETY",
                steps=[BehaviorStep(kind="AVOID_OBSTACLE", duration_s=1.4, voice_cue="inquire")],
                base_priority=96.0,
                reason=why,
                created_ts=now_s,
                resumable=False,
                urgent=True,
                dedup_key="safety_hazard",
            ))

        if world.is_brownout_risk or world.is_thermal_critical:
            why = (
                f"Critical battery ({world.battery_volts:.2f}V / {world.battery_percent:.0f}%)"
                if world.is_brownout_risk
                else f"Critical servo temperature ({world.servo_max_temp_c:.1f}C)"
            )
            cands.append(Objective(
                title="Safe Power-Down Crouch",
                source="SAFETY",
                steps=[
                    BehaviorStep(kind="DUCKMOTION_MOOD", target="tired", duration_s=2.4, voice_cue="sigh"),
                    BehaviorStep(kind="SAFE_SLEEP", duration_s=9999.0, voice_cue="coo"),
                ],
                base_priority=95.0,
                reason=why,
                created_ts=now_s,
                resumable=False,
                urgent=True,
                dedup_key="safety_sleep",
            ))
        return cands

    def _generate_perceptual_candidates(self, world: WorldState, now_s: float) -> list[Objective]:
        cands: list[Objective] = []

        # 1. Human waving or approaching nearby
        if world.person_visible and (now_s - self._last_human_greet_ts > 12.0):
            base = 72.0 if world.person_waving else 58.0
            cands.append(Objective(
                title="Greet Human",
                source="PERCEPTION_EVENT",
                steps=[
                    BehaviorStep(kind="GREET_HUMAN", target="person", duration_s=1.8, voice_cue="greet"),
                    BehaviorStep(kind="DUCKMOTION_MOOD", target="proud_bow", duration_s=2.4, voice_cue="coo"),
                ],
                base_priority=base,
                reason="Human waving nearby" if world.person_waving else f"Human spotted at {world.person_range_m:.1f}m",
                created_ts=now_s,
                resumable=False,
                dedup_key="percept_human",
            ))

        # 2. Ball spotted in camera FOV -> reactive curiosity/play!
        if world.ball_visible and (now_s - self._last_ball_play_ts > 10.0):
            play_steps = [
                BehaviorStep(kind="APPROACH_BALL", target="red_ball", duration_s=3.5, voice_cue="chirp"),
                BehaviorStep(kind="BEAK_BOOP", target="red_ball", duration_s=1.8, voice_cue="wheee"),
            ]
            # Add triumphant bow if feeling playful & cool
            if not world.is_thermal_warn and world.battery_percent > 25.0:
                play_steps.append(BehaviorStep(kind="DUCKMOTION_MOOD", target="excited", duration_s=2.2))
            cands.append(Objective(
                title="Investigate & Play With Red Ball",
                source="PERCEPTION_EVENT",
                steps=play_steps,
                base_priority=64.0,
                reason=f"Red ball entered vision at {world.visual_range_m:.2f}m",
                created_ts=now_s,
                resumable=True,
                expires_at_ts=now_s + 45.0,
                dedup_key="percept_ball",
            ))

        # 3. Novel object spotted
        if world.novel_object_label and (now_s - self._last_novel_ts > 14.0):
            cands.append(Objective(
                title=f"Inspect {world.novel_object_label}",
                source="PERCEPTION_EVENT",
                steps=[
                    BehaviorStep(kind="DUCKMOTION_MOOD", target="shy", duration_s=2.2, voice_cue="inquire"),
                    BehaviorStep(kind="SCAN_ROOM", target=world.novel_object_label, duration_s=2.0),
                ],
                base_priority=60.0,
                reason=f"Novel object '{world.novel_object_label}' spotted at {world.novel_object_range_m:.1f}m",
                created_ts=now_s,
                resumable=False,
                dedup_key=f"percept_novel_{world.novel_object_label}",
            ))

        # 4. Sudden localized sound
        if world.heard_sound_bearing_rad is not None and (now_s - self._last_sound_turn_ts > 8.0):
            cands.append(Objective(
                title="Turn Toward Sound",
                source="PERCEPTION_EVENT",
                steps=[
                    BehaviorStep(
                        kind="TURN_TO_SOUND",
                        duration_s=1.4,
                        voice_cue="inquire",
                        params={"bearing_rad": world.heard_sound_bearing_rad},
                    )
                ],
                base_priority=62.0,
                reason=f"Localized sound at {world.heard_sound_bearing_rad:+.2f} rad",
                created_ts=now_s,
                resumable=False,
                dedup_key="percept_sound",
            ))
        return cands

    def _generate_intrinsic_candidates(self, world: WorldState, now_s: float) -> list[Objective]:
        cands: list[Objective] = []

        # 1. Rest & cool down (scales dynamically with fatigue, servo heat, and low battery!)
        rest_prio = 18.0 + 48.0 * self.drives.fatigue
        if world.is_thermal_warn:
            rest_prio += 24.0
        if world.battery_percent < 25.0:
            rest_prio += 22.0
        cands.append(Objective(
            title="Rest & Cool Servos",
            source="INTRINSIC_DRIVE",
            steps=[
                BehaviorStep(kind="REST_CROUCH", duration_s=4.5, voice_cue="sigh"),
            ],
            base_priority=min(88.0, rest_prio),
            reason=f"Fatigue={self.drives.fatigue:.2f}, temp={world.servo_max_temp_c:.1f}C, batt={world.battery_percent:.0f}%",
            created_ts=now_s,
            resumable=False,
            dedup_key="drive_rest",
        ))

        # 2. Curious exploration & patrol
        explore_prio = 26.0 + 26.0 * self.drives.curiosity - 16.0 * self.drives.fatigue
        cands.append(Objective(
            title="Explore & Scan Environment",
            source="INTRINSIC_DRIVE",
            steps=[
                BehaviorStep(kind="SCAN_ROOM", duration_s=2.2, voice_cue="inquire"),
                BehaviorStep(kind="PATROL", duration_s=4.0),
            ],
            base_priority=max(10.0, explore_prio),
            reason=f"Intrinsic curiosity ({self.drives.curiosity:.2f})",
            created_ts=now_s,
            resumable=False,
            dedup_key="drive_explore",
        ))

        # 3. Expressive DuckMotion mood flourish when well-rested AND in open floor space
        if (
            (now_s - self._last_mood_express_ts > 16.0)
            and self.drives.fatigue < 0.60
            and not world.obstacle_close
            and world.forward_clearance_m > 0.65
            and min(world.tof_left_clearance_m, world.tof_right_clearance_m) > 0.55
        ):
            dm_mood = "proud_strut" if self.mood == "PROUD" else ("shy" if self.mood == "SHY" else "excited")
            cands.append(Objective(
                title=f"Express {self.mood.title()} Mood",
                source="INTRINSIC_DRIVE",
                steps=[BehaviorStep(kind="DUCKMOTION_MOOD", target=dm_mood, duration_s=2.5, voice_cue="chirp")],
                base_priority=24.0 + 22.0 * self.drives.playfulness,
                reason=f"Feeling {self.mood.lower()} (playfulness={self.drives.playfulness:.2f})",
                created_ts=now_s,
                resumable=False,
                dedup_key="drive_mood",
            ))
        return cands

    def _objective_tier(self, obj: Objective, *, is_active: bool = False) -> int:
        """Strict lexicographic arbitration tier (higher tier ALWAYS preempts lower tier):
          4 = SAFETY E-STOP
          3 = SAFETY (FALL > CLIFF/HAZARD > BROWNOUT/THERMAL_CRIT) — and mid-air ballistic SOMERSAULT only
          2 = URGENT VERBAL_COMMAND
          1 = NORMAL VERBAL_COMMAND
          0 = PERCEPTION_EVENT & INTRINSIC_DRIVE
        """
        if obj.source == "SAFETY":
            return 4 if obj.dedup_key == "safety_estop" else 3
        # ONLY genuinely airborne ballistic SOMERSAULT (frames 0..65) may defer non-ESTOP/non-FALL safety
        st = obj.current_step
        if is_active and self.ballistic_flight_active and st is not None and st.kind == "SOMERSAULT":
            return 3
        if obj.source == "VERBAL_COMMAND":
            return 2 if obj.urgent else 1
        return 0

    def rank_objective(self, obj: Objective, world: WorldState, *, is_active: bool = False) -> tuple[int, float, float]:
        """Compute strict lexicographic rank `(tier_rank, sub_score, recency_tiebreak)`."""
        tier = self._objective_tier(obj, is_active=is_active)
        if obj.source == "SAFETY":
            # Strict safety hierarchy: ESTOP (100) > FALL (98) > CLIFF/HAZARD (96) > BROWNOUT/THERMAL (95)
            return (tier, round(float(obj.base_priority), 2), float(obj.created_ts))
        st = obj.current_step
        if tier == 3 and is_active and self.ballistic_flight_active and st is not None and st.kind == "SOMERSAULT":
            # Above cliff/thermal (96/95) so landing finishes safely, strictly BELOW FALL (98) and ESTOP (Tier 4)!
            return (3, 97.0, float(obj.created_ts))

        score = float(obj.base_priority)
        if obj.source == "PERCEPTION_EVENT":
            if obj.dedup_key == "percept_ball":
                score += 12.0 * self.drives.playfulness + 8.0 * self.drives.curiosity - 18.0 * self.drives.fatigue
            elif obj.dedup_key == "percept_human":
                score += 14.0 * self.drives.social_affection
            elif obj.dedup_key == "percept_sound":
                score += 8.0 * self.drives.curiosity + 6.0 * self.drives.caution
        elif obj.source == "VERBAL_COMMAND":
            if obj.urgent:
                score = max(score, 90.0)

        # Causal episodic memory feedback: downweight repeatedly failing autonomous actions & raise caution
        if st is not None and obj.source in ("PERCEPTION_EVENT", "INTRINSIC_DRIVE"):
            recent_fails = self.episodic_memory.recent_failures(st.kind, now_s=self.now_s, window_s=60.0)
            if recent_fails > 0:
                score -= 10.0 * min(3, recent_fails)

        # Penalize high-torque objectives if servos are warm or battery is low
        if st and st.kind in HIGH_TORQUE_STEPS and (world.is_thermal_warn or world.battery_percent < 20.0):
            score -= 22.0

        # Commitment hysteresis applies ONLY within the same lexicographic tier (never crosses into SAFETY!)
        if is_active:
            score += self.COMMITMENT_HYSTERESIS
            if obj.is_latched_step():
                score += self.LATCH_BONUS

        return (tier, round(score, 2), float(obj.created_ts))

    def score_objective(self, obj: Objective, world: WorldState, *, is_active: bool = False) -> float:
        """Compute scalar display priority score consistent with strict lexicographic tier ranking."""
        tier, sub_score, _ = self.rank_objective(obj, world, is_active=is_active)
        return round(tier * 100.0 + sub_score, 2)

    # ------------------------------------------------------------------
    # Main Cognitive Tick
    # ------------------------------------------------------------------

    def think(self, world: WorldState, *, now_s: float) -> MindDecision:
        """Run one cognitive cycle: update drives, weigh all candidates, decide or switch mind."""
        dt_s = max(0.0, float(now_s) - self.now_s)
        self.now_s = float(now_s)
        self._update_drives_and_mood(world, dt_s)

        # Prune expired/completed/cancelled queued objectives
        self.mission_queue = [
            o
            for o in self.mission_queue
            if (not o.completed)
            and (not o.cancelled)
            and (o.current_step is not None)
            and (o.expires_at_ts is None or now_s < o.expires_at_ts)
        ]

        # Build complete candidate pool (Safety + Queued Missions + Perceptual Events + Intrinsic Drives)
        pool: list[Objective] = []
        seen_keys: set[str] = set()

        def _add(o: Objective) -> None:
            if o.dedup_key:
                if o.dedup_key in seen_keys:
                    return
                seen_keys.add(o.dedup_key)
            pool.append(o)

        if self.active_objective is not None and not self.active_objective.completed and not self.active_objective.cancelled:
            _add(self.active_objective)

        for o in self._generate_reflex_candidates(world, now_s):
            _add(o)
        for o in self.mission_queue:
            _add(o)
        for o in self._generate_perceptual_candidates(world, now_s):
            _add(o)
        for o in self._generate_intrinsic_candidates(world, now_s):
            _add(o)

        # Rank every candidate using strict lexicographic tiers: SAFETY > URGENT_VERBAL > VERBAL > PERCEPT/INTRINSIC
        ranked: list[tuple[tuple[int, float, float], Objective]] = [
            (self.rank_objective(o, world, is_active=(o is self.active_objective)), o)
            for o in pool
        ]
        ranked.sort(key=lambda pair: pair[0], reverse=True)

        self.last_priority_board = [
            {
                "title": o.title,
                "source": o.source,
                "tier": rk[0],
                "score": rk[1],
                "active": o is self.active_objective,
                "reason": o.reason,
            }
            for rk, o in ranked[:6]
        ]

        best_rank, best_obj = ranked[0]
        best_score = best_rank[1]
        switched = False
        switch_reason: Optional[str] = None
        voice_cue: Optional[str] = None

        if best_obj is not self.active_objective:
            prev = self.active_objective
            prev_title = prev.title if prev is not None else "IDLE"
            prev_score = self.rank_objective(prev, world, is_active=True)[1] if prev is not None else 0.0

            # Preserve interrupted resumable verbal OR salient perceptual missions in working memory!
            if (
                prev is not None
                and prev.resumable
                and prev.source in ("VERBAL_COMMAND", "PERCEPTION_EVENT")
                and not prev.completed
                and not prev.cancelled
            ):
                if prev not in self.mission_queue:
                    self.mission_queue.insert(0, prev)

            # Remove chosen objective from mission_queue if it came from there
            if best_obj in self.mission_queue:
                self.mission_queue.remove(best_obj)

            self.active_objective = best_obj
            best_obj.step_started_ts = now_s
            self.telemetry_ledger.on_objective_started(
                objective_id=best_obj.objective_id,
                title=best_obj.title,
                source=best_obj.source,
                now_s=now_s,
                coverage_pct=world.spatial_map.coverage_pct,
                steps_planned=len(best_obj.steps),
            )
            switched = True
            switch_reason = (
                f"Switched '{prev_title}' ({prev_score:.1f}) -> '{best_obj.title}' ({best_score:.1f}): {best_obj.reason}"
            )
            self._log_mind_change(now_s, prev_title, best_obj.title, switch_reason)
            if best_obj.dedup_key == "percept_sound":
                self._last_sound_turn_ts = now_s
                world.heard_sound_bearing_rad = None
            elif best_obj.dedup_key and best_obj.dedup_key.startswith("percept_novel_"):
                self._last_novel_ts = now_s

        assert self.active_objective is not None
        step = self.active_objective.current_step
        assert step is not None

        # Thermal / low-battery safe adaptation, causal episodic caution, and launch-tick safety preconditions
        thermal_adapted = False
        spatial_repositioned = False
        exec_step = step

        # 1. Causal episodic memory caution flag for recently-failed motor steps
        if exec_step.kind in ("APPROACH_BALL", "KICK_BALL", "BEAK_BOOP"):
            if self.episodic_memory.recent_failures(exec_step.kind, now_s=now_s, window_s=60.0) >= 1:
                exec_step.params["cautious_alignment"] = True

        # 2. Thermal / low-battery guard (in-place replacement so report_step_outcome logs the ACTUAL executed step!)
        if step.kind in HIGH_TORQUE_STEPS and (world.is_thermal_warn or world.battery_percent < 20.0):
            thermal_adapted = True
            adapted_kind = "DEEP_BOW" if step.kind != "KICK_BALL" else "BEAK_BOOP"
            adapted_step = BehaviorStep(
                kind=adapted_kind,
                target=step.target,
                duration_s=2.0,
                voice_cue="chirp",
                params={"adapted_from": step.kind, "reason": "thermal_or_battery_guard"},
            )
            self.active_objective.steps[self.active_objective.step_index] = adapted_step
            exec_step = adapted_step
        # 3. Launch-tick stability precondition before ANY acrobatic skill (not mid-flight!)
        elif (
            step.kind in HIGH_TORQUE_STEPS
            and not self.ballistic_flight_active
            and (
                world.is_near_fall
                or world.stability != "HIGH"
                or world.tilt_deg > ACROBATIC_MAX_LAUNCH_TILT_DEG
                or world.gyro_norm_rad_s > ACROBATIC_MAX_LAUNCH_GYRO_RAD_S
            )
        ):
            stab_step = BehaviorStep(
                kind="STABILIZE_UPRIGHT",
                duration_s=1.2,
                voice_cue="inquire",
                params={
                    "reason": "pre_acrobatic_stabilize",
                    "tilt_deg": round(world.tilt_deg, 1),
                    "gyro_norm": round(world.gyro_norm_rad_s, 2),
                },
            )
            self.active_objective.steps.insert(self.active_objective.step_index, stab_step)
            exec_step = stab_step
            self._log_mind_change(
                now_s,
                self.active_objective.title,
                self.active_objective.title,
                f"Stability guard: tilt={world.tilt_deg:.1f} deg, stability={world.stability} -> stabilizing upright before {step.kind}",
            )
        # 4. Launch-tick spatial clearance precondition on EVERY SOMERSAULT launch (zero stale-flag bypass!)
        elif (
            step.kind == "SOMERSAULT"
            and not self.ballistic_flight_active
            and (world.forward_clearance_m < SOMERSAULT_MIN_CLEARANCE_M or world.cliff_detected)
        ):
            attempts = int(step.params.get("reposition_attempts", 0))
            if attempts >= step.max_retries:
                # Boxed-in corner or cliff persists after max retries -> REFUSE safely instead of flipping into wall!
                self.last_refusal_message = (
                    f"I can't safely somersault here — forward clearance is only {world.forward_clearance_m:.2f} m "
                    f"(need {SOMERSAULT_MIN_CLEARANCE_M:.2f} m)."
                )
                self.report_step_outcome(
                    "FAILURE",
                    detail=f"insufficient_clearance_{world.forward_clearance_m:.2f}m",
                    now_s=now_s,
                    executed_step_kind="SOMERSAULT",
                )
                return self.think(world, now_s=now_s)

            step.params["reposition_attempts"] = attempts + 1
            turn_dir = world.best_open_turn_direction() * (1.0 if attempts % 2 == 0 else -1.0)
            reposition_step = BehaviorStep(
                kind="REPOSITION_OPEN_SPACE",
                duration_s=3.2,
                voice_cue="inquire",
                params={
                    "turn_dir": turn_dir,
                    "clearance_before_m": round(world.forward_clearance_m, 2),
                    "min_clearance_m": SOMERSAULT_MIN_CLEARANCE_M,
                },
            )
            self.active_objective.steps.insert(self.active_objective.step_index, reposition_step)
            exec_step = reposition_step
            spatial_repositioned = True
            self._log_mind_change(
                now_s,
                self.active_objective.title,
                self.active_objective.title,
                f"Launch-tick spatial guard: clearance {world.forward_clearance_m:.2f}m < {SOMERSAULT_MIN_CLEARANCE_M:.2f}m -> repositioning (attempt {attempts + 1})",
            )

        # 5. Unified Tier-3 safety action mask verification (`logit_masking.py` wired into the live executive!)
        if self.active_objective.source != "SAFETY" and not self.ballistic_flight_active:
            act_token = _STEP_TO_MASK_ACTION.get(exec_step.kind, "STOP")
            token_to_action = dict(enumerate(_MASK_VOCAB))
            logits_arr = [1.0 if a == act_token else 0.0 for a in _MASK_VOCAB]
            masked = mask_invalid_actions(logits_arr, token_to_action, world.to_dict())
            act_idx = _MASK_VOCAB.index(act_token)
            if float(masked[act_idx]) < -1e6:
                exec_step = BehaviorStep(
                    kind="STOP" if not world.is_brownout_risk else "SAFE_SLEEP",
                    duration_s=1.0,
                    voice_cue="inquire",
                    params={"masked_from": exec_step.kind, "reason": "logit_mask_safety_gate"},
                )

        if (switched or spatial_repositioned) and exec_step.voice_cue:
            voice_cue = exec_step.voice_cue

        pol_name, pol_model = active_policy_for_step(exec_step)
        return MindDecision(
            active_objective=self.active_objective,
            active_step=exec_step,
            switched_mind=switched,
            switch_reason=switch_reason,
            mood=self.mood,
            voice_cue=voice_cue,
            thermal_adapted=thermal_adapted,
            priority_board=list(self.last_priority_board),
            spatial_repositioned=spatial_repositioned,
            active_policy_name=pol_name,
            active_policy_model=pol_model,
        )

    # ------------------------------------------------------------------
    # Meta-Cognitive Self-Awareness & Introspection
    # ------------------------------------------------------------------

    def describe_mental_state(self, world: Optional[WorldState] = None) -> dict[str, Any]:
        """Return a structured introspective snapshot: what I'm doing now, why, and what I want next."""
        obj = self.active_objective
        current_desc = (
            f"{obj.title} — {obj.current_step.describe()}"
            if (obj is not None and obj.current_step is not None)
            else "Idle / ready"
        )
        next_steps = [s.describe() for s in obj.remaining_steps] if obj is not None else []
        upcoming_objs = [
            {"title": o["title"], "source": o["source"], "score": o["score"], "reason": o["reason"]}
            for o in self.last_priority_board
            if not o["active"]
        ][:3]
        queued_verbal = [o.title for o in self.mission_queue if o.source == "VERBAL_COMMAND"]

        snap: dict[str, Any] = {
            "timestamp_s": round(self.now_s, 2),
            "mood": self.mood,
            "estop_active": self.estop_active,
            "current_activity": current_desc,
            "current_objective": obj.to_dict() if obj is not None else None,
            "reason_for_current": obj.reason if obj is not None else "No active objective",
            "remaining_steps_in_current": next_steps,
            "queued_verbal_missions": queued_verbal,
            "planned_next_candidates": upcoming_objs,
            "drives": self.drives.to_dict(),
            "recent_mind_changes": list(self.mind_change_log)[-5:],
            "recent_completions": list(self.completed_log)[-5:],
            "episodic_memory": self.episodic_memory.snapshot(),
            "telemetry_summary": self.telemetry_ledger.summary(),
        }
        if world is not None:
            snap["survival"] = {
                "battery_volts": round(world.battery_volts, 2),
                "battery_percent": round(world.battery_percent, 1),
                "servo_max_temp_c": round(world.servo_max_temp_c, 1),
                "is_thermal_warn": world.is_thermal_warn,
                "is_brownout_risk": world.is_brownout_risk,
                "stability": world.stability,
                "forward_clearance_m": round(world.forward_clearance_m, 2),
                "map_coverage_pct": world.spatial_map.coverage_pct,
                "known_landmarks": sorted(world.spatial_map.landmarks.keys()),
            }
        return snap

    def answer_status_query(self, query_text: str, world: Optional[WorldState] = None) -> str:
        """Generate a concise natural-language introspective reply about current & upcoming intent."""
        snap = self.describe_mental_state(world)
        low = query_text.lower()

        parts: list[str] = []
        # Always clear on what it's currently doing
        if snap["current_objective"] is not None:
            parts.append(f"Right now I'm doing {snap['current_activity']}.")
        else:
            parts.append("Right now I'm standing ready and watching the room.")

        # What it will do or wants to do next
        if snap["remaining_steps_in_current"]:
            parts.append(f"Next I will {', then '.join(snap['remaining_steps_in_current'])}.")
        elif snap["queued_verbal_missions"]:
            parts.append(f"After this I'll start {snap['queued_verbal_missions'][0]}.")
        elif snap["planned_next_candidates"]:
            top_next = snap["planned_next_candidates"][0]
            parts.append(f"Next I want to {top_next['title'].lower()}.")

        # Spatial & episodic memory awareness when asked about memory/map/where/history
        if world is not None and any(w in low for w in ("memory", "remember", "map", "where", "room", "explore")):
            cov = world.spatial_map.coverage_pct
            lms = list(world.spatial_map.landmarks.keys())
            lm_str = f" and I remember {', '.join(lms)}" if lms else ""
            parts.append(f"I've mapped {cov:.0f}% of this room{lm_str}.")

        skill_stats = self.episodic_memory.skill_success_rates()
        if skill_stats and any(w in low for w in ("memory", "remember", "history", "fail", "miss", "score", "did you", "how did")):
            summary_bits = [
                f"{k.lower().replace('_', ' ')} ({v['success']}/{v['attempts']})"
                for k, v in list(skill_stats.items())[:3]
            ]
            parts.append(f"From my episodic memory, my recent track record is {', '.join(summary_bits)}.")

        if self.last_refusal_message and any(w in low for w in ("why", "can't", "refuse", "somersault", "mind")):
            parts.append(self.last_refusal_message)

        # Health / feeling details if asked or noteworthy
        if any(w in low for w in ("feel", "mood", "battery", "health", "temp", "tired", "status", "how are")):
            mood_s = f"I'm feeling {snap['mood'].lower()}"
            if "survival" in snap:
                sv = snap["survival"]
                mood_s += f", battery is at {sv['battery_percent']:.0f} percent, and servos are {sv['servo_max_temp_c']:.0f} degrees"
            parts.append(mood_s + ".")

        if any(w in low for w in ("why", "change", "mind")) and snap["recent_mind_changes"]:
            last_ch = snap["recent_mind_changes"][-1]
            parts.append(f"My latest decision was: {last_ch['reason']}.")

        return " ".join(parts)

    def _log_mind_change(self, t_s: float, from_title: str, to_title: str, reason: str) -> None:
        self.mind_change_log.append({
            "t_s": round(t_s, 2),
            "from": from_title,
            "to": to_title,
            "reason": reason,
        })

    # ------------------------------------------------------------------
    # Crash-Safe Atomic Disk Persistence Across Restarts
    # ------------------------------------------------------------------

    def save_state(self, path: str | Path, *, world: Optional[WorldState] = None) -> None:
        """Atomically persist drives, mood, episodic memory, telemetry ledger, and optional 2D spatial map."""
        payload: dict[str, Any] = {
            "schema": "microduck_mind_state_v1",
            "now_s": round(self.now_s, 3),
            "mood": self.mood,
            "drives": self.drives.to_dict(),
            "completed_log": list(self.completed_log),
            "mind_change_log": list(self.mind_change_log),
            "episodic_memory": self.episodic_memory.to_persist_dict(),
            "telemetry_ledger": self.telemetry_ledger.to_persist_dict(),
        }
        if world is not None:
            payload["spatial_map"] = world.spatial_map.to_persist_dict()
        _atomic_write_json(Path(path), payload)

    def load_state(self, path: str | Path, *, world: Optional[WorldState] = None) -> bool:
        """Restore persisted drives, episodic memory, telemetry ledger, and optional 2D spatial map."""
        p = Path(path)
        if not p.is_file():
            return False
        data = json.loads(p.read_text(encoding="utf-8"))
        self.now_s = float(data.get("now_s", self.now_s))
        mood = str(data.get("mood", self.mood))
        if mood in ("CURIOUS", "PLAYFUL", "SHY", "EXCITED", "PROUD", "DISAPPOINTED", "TIRED", "CAUTIOUS", "ATTENTIVE"):
            self.mood = mood  # type: ignore[assignment]
        drv = data.get("drives")
        if isinstance(drv, dict):
            for k in ("curiosity", "playfulness", "social_affection", "fatigue", "caution", "satisfaction"):
                if k in drv:
                    setattr(self.drives, k, float(drv[k]))
            self.drives.clamp()
        self.completed_log.clear()
        for c in data.get("completed_log") or []:
            if isinstance(c, dict):
                self.completed_log.append(dict(c))
        self.mind_change_log.clear()
        for m in data.get("mind_change_log") or []:
            if isinstance(m, dict):
                self.mind_change_log.append(dict(m))
        if isinstance(data.get("episodic_memory"), dict):
            self.episodic_memory.load_persist_dict(data["episodic_memory"])
        if isinstance(data.get("telemetry_ledger"), dict):
            self.telemetry_ledger.load_persist_dict(data["telemetry_ledger"])
        if world is not None and isinstance(data.get("spatial_map"), dict):
            world.spatial_map.load_persist_dict(data["spatial_map"])
        return True
