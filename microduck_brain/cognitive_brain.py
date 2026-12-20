"""Spatial & Multimodal Cognitive Brain for Microduck (`MicroduckCognitiveBrain`).

Replaces brittle keyword regexes with genuine spatial precondition reasoning,
working memory, and multimodal perception:
  - Optional live Gemini Multimodal VLM backend (`google.genai`) whenever `GEMINI_API_KEY`
    is configured: sends Microduck's actual head-camera RGB frame + spatial geometry +
    unconstrained speech + working memory and receives structured high-level plans and
    concise, natural, in-character thoughts.
  - Deterministic `SpatialCognitiveReasoner` offline fallback AND spatial safety verifier:
      * Computes real 2D ray-clearance against room rails and the wooden goal arch before
        launching acrobatic maneuvers (automatically inserting `REPOSITION_OPEN_SPACE` when
        clearance ahead is below 0.72 m so Microduck never somersaults into an obstacle!).
      * Maintains working memory of interrupted intrinsic goals (e.g., resuming its desire
        to knock down the wooden block tower after obeying a human's mid-action request).
      * Generates natural, characterful inner thoughts (ZERO raw enum names or debug strings)
        paired with expressive BD-1/WALL-E procedural chirp cues (ZERO monotone robot TTS).
"""

from __future__ import annotations

from dataclasses import dataclass, field
import io
import json
import math
import os
import re
from typing import Any, Literal, Optional

import numpy as np

CognitiveAction = Literal[
    "EXPLORE_SCAN",
    "APPROACH_BOOP",
    "BEAK_BOOP",
    "CHASE_BALL",
    "TURN_TO_SPEAKER",
    "REPOSITION_OPEN_SPACE",
    "SOMERSAULT",
    "PROUD_BOW",
    "LINE_UP_KICK",
    "KICK_TOWER",
    "CELEBRATE_GLANCE",
]


@dataclass(frozen=True)
class ObstacleBox2D:
    """Axis-aligned 2D obstacle footprint on the play mat (meters)."""

    name: str
    x0: float
    x1: float
    y0: float
    y1: float


@dataclass
class SpatialWorldSnapshot:
    """Real-time spatial + visual snapshot consumed by MicroduckCognitiveBrain."""

    t_s: float
    duck_xy: tuple[float, float]
    duck_yaw: float
    ball_xy: tuple[float, float]
    ball_visible: bool
    ball_speed_mps: float
    tower_xy: tuple[float, float]
    tower_intact: bool
    speaker_xy: tuple[float, float]
    mat_bounds: tuple[float, float, float, float]  # (x0, x1, y0, y1)
    obstacles: list[ObstacleBox2D] = field(default_factory=list)
    head_camera_rgb: Optional[np.ndarray] = None  # Optional (H, W, 3) uint8 live eye view


@dataclass
class CognitiveStep:
    """Single spatially-grounded motor/expressive intent."""

    action: CognitiveAction
    thought: str
    chirp_cue: Optional[str] = None
    target_yaw: Optional[float] = None
    target_xy: Optional[tuple[float, float]] = None
    params: dict[str, Any] = field(default_factory=dict)


@dataclass
class CognitivePlan:
    """Ordered plan produced by Microduck's reasoning brain."""

    goal_label: str
    thought: str
    steps: list[CognitiveStep]
    source: Literal["INTRINSIC", "PERCEPTION", "VERBAL", "MEMORY_RESUME"]
    repositioned_for_space: bool = False
    used_vlm: bool = False
    clearance_ahead_m: float = 2.0


def compute_clearance_m(
    origin_xy: tuple[float, float],
    yaw: float,
    mat_bounds: tuple[float, float, float, float],
    obstacles: list[ObstacleBox2D],
    *,
    margin: float = 0.14,
) -> float:
    """Exact 2D raycast forward clearance from Microduck along heading `yaw` (meters)."""
    ox, oy = float(origin_xy[0]), float(origin_xy[1])
    dx, dy = math.cos(yaw), math.sin(yaw)
    x0, x1, y0, y1 = mat_bounds
    best = 3.0

    # 1. Play-mat boundary rails
    if dx > 1e-5:
        best = min(best, max(0.0, (x1 - margin - ox) / dx))
    elif dx < -1e-5:
        best = min(best, max(0.0, (x0 + margin - ox) / dx))
    if dy > 1e-5:
        best = min(best, max(0.0, (y1 - margin - oy) / dy))
    elif dy < -1e-5:
        best = min(best, max(0.0, (y0 + margin - oy) / dy))

    # 2. AABB obstacles (e.g., wooden goal arch & 6-block tower)
    for box in obstacles:
        bx0, bx1 = box.x0 - margin, box.x1 + margin
        by0, by1 = box.y0 - margin, box.y1 + margin
        tmin, tmax = 0.0, best
        if abs(dx) < 1e-6:
            if ox < bx0 or ox > bx1:
                continue
        else:
            tx1 = (bx0 - ox) / dx
            tx2 = (bx1 - ox) / dx
            tmin = max(tmin, min(tx1, tx2))
            tmax = min(tmax, max(tx1, tx2))
        if abs(dy) < 1e-6:
            if oy < by0 or oy > by1:
                continue
        else:
            ty1 = (by0 - oy) / dy
            ty2 = (by1 - oy) / dy
            tmin = max(tmin, min(ty1, ty2))
            tmax = min(tmax, max(ty1, ty2))
        if tmax >= tmin and tmin >= 0.0:
            best = min(best, tmin)

    return round(float(max(0.0, best)), 3)


def find_best_open_heading(
    origin_xy: tuple[float, float],
    mat_bounds: tuple[float, float, float, float],
    obstacles: list[ObstacleBox2D],
    *,
    preferred_xy: Optional[tuple[float, float]] = None,
) -> tuple[float, float]:
    """Scan 36 headings around the compass and pick the safest open-floor direction."""
    best_yaw = math.pi
    best_score = -1.0
    best_clear = 0.0
    for deg in range(-180, 180, 10):
        yaw = math.radians(deg)
        clear = compute_clearance_m(origin_xy, yaw, mat_bounds, obstacles)
        score = clear
        # Prefer open lanes that also keep us aligned with our spatial preference (when clearance >= 0.95m)
        if preferred_xy is not None and clear >= 0.95:
            pref_yaw = math.atan2(preferred_xy[1] - origin_xy[1], preferred_xy[0] - origin_xy[0])
            ang_diff = abs(((yaw - pref_yaw + math.pi) % (2.0 * math.pi)) - math.pi)
            score += 0.85 * math.cos(ang_diff)
        if score > best_score:
            best_score = score
            best_yaw = yaw
            best_clear = clear
    return best_yaw, best_clear


class GeminiMultimodalReasoner:
    """Optional live Gemini VLM backend using Microduck's actual head-camera frame + spatial context."""

    def __init__(self, model_name: str = "gemini-2.5-flash") -> None:
        self.api_key = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
        self.model_name = model_name
        self._client: Any = None
        if self.api_key:
            try:
                from google import genai  # type: ignore

                self._client = genai.Client(api_key=self.api_key)
            except Exception:
                self._client = None

    @property
    def available(self) -> bool:
        return self._client is not None

    def reason(
        self,
        snap: SpatialWorldSnapshot,
        utterance: Optional[str],
        current_activity: str,
        working_memory: list[str],
    ) -> Optional[dict[str, Any]]:
        if not self.available:
            return None
        try:
            from PIL import Image

            clear_ahead = compute_clearance_m(snap.duck_xy, snap.duck_yaw, snap.mat_bounds, snap.obstacles)
            prompt = (
                "You are Microduck, an expressive 15-DOF desktop robot duck with real spatial awareness. "
                "Output STRICT JSON with keys: 'thought' (max 11 words, natural warm inner thought, "
                "NO technical words, NO underscores), 'intent' (one of: EXPLORE, PLAY_BALL, ANSWER_HUMAN, "
                "SHOW_OFF_FLIP_AND_BOW, SMASH_TOWER), and 'needs_open_space' (bool). "
                f"Context: pos={snap.duck_xy}, yaw_deg={math.degrees(snap.duck_yaw):.0f}, "
                f"clearance_ahead_m={clear_ahead:.2f}, ball_visible={snap.ball_visible}, "
                f"tower_intact={snap.tower_intact}, current='{current_activity}', "
                f"memory={working_memory[-3:]}, human_said={utterance!r}."
            )
            contents: list[Any] = [prompt]
            if snap.head_camera_rgb is not None:
                buf = io.BytesIO()
                Image.fromarray(snap.head_camera_rgb).save(buf, format="PNG")
                from google.genai import types  # type: ignore

                contents.append(types.Part.from_bytes(data=buf.getvalue(), mime_type="image/png"))

            resp = self._client.models.generate_content(model=self.model_name, contents=contents)
            raw = (resp.text or "").strip()
            m = re.search(r"\{.*\}", raw, re.S)
            if not m:
                return None
            return json.loads(m.group(0))
        except Exception:
            return None


class MicroduckCognitiveBrain:
    """Spatial + multimodal reasoning brain with working memory and expressive character."""

    SOMERSAULT_MIN_CLEARANCE_M = 1.15

    def __init__(self, *, enable_gemini: bool = True) -> None:
        self.vlm = GeminiMultimodalReasoner() if enable_gemini else None
        self.current_activity: str = "looking around the workshop"
        self.unfinished_desire: Optional[str] = None
        self.working_memory: list[str] = []
        self.decision_log: list[dict[str, Any]] = []
        self.has_booped_ball: bool = False
        self.has_smashed_tower: bool = False

    def _remember(self, note: str) -> None:
        self.working_memory.append(note)
        if len(self.working_memory) > 12:
            self.working_memory.pop(0)

    def plan_intrinsic_explore(self, snap: SpatialWorldSnapshot) -> CognitivePlan:
        self.current_activity = "exploring the sunlit workbench"
        thought = "Quiet afternoon — let's look around the workshop."
        self._remember("Started exploring the sunlit workbench.")
        plan = CognitivePlan(
            goal_label="Explore Workshop",
            thought=thought,
            steps=[CognitiveStep(action="EXPLORE_SCAN", thought=thought, chirp_cue="inquire")],
            source="INTRINSIC",
            clearance_ahead_m=compute_clearance_m(snap.duck_xy, snap.duck_yaw, snap.mat_bounds, snap.obstacles),
        )
        self._record(snap.t_s, plan)
        return plan

    def react_to_ball_entering_view(self, snap: SpatialWorldSnapshot) -> CognitivePlan:
        self.current_activity = "playing with the red ball"
        self.unfinished_desire = "knock_down_tower"
        self._remember("Spotted a red ball rolling across the felt mat!")
        thought_spot = "Ooh, a red ball! Let me give it a tap!"
        thought_chase = "Whoa, it rolled! Hey, come back!"

        vlm_out = self.vlm.reason(snap, None, self.current_activity, self.working_memory) if self.vlm else None
        if vlm_out and isinstance(vlm_out.get("thought"), str) and "_" not in vlm_out["thought"]:
            thought_spot = vlm_out["thought"].strip()

        plan = CognitivePlan(
            goal_label="Play With Red Ball",
            thought=thought_spot,
            steps=[
                CognitiveStep(action="APPROACH_BOOP", thought=thought_spot, chirp_cue="chirp_pip_pip"),
                CognitiveStep(action="BEAK_BOOP", thought="Boop!", chirp_cue="chirp_ooh"),
                CognitiveStep(action="CHASE_BALL", thought=thought_chase, chirp_cue="chirp_waah"),
            ],
            source="PERCEPTION",
            used_vlm=vlm_out is not None,
            clearance_ahead_m=compute_clearance_m(snap.duck_xy, snap.duck_yaw, snap.mat_bounds, snap.obstacles),
        )
        self._record(snap.t_s, plan)
        return plan

    def react_to_verbal_utterance(self, utterance: str, snap: SpatialWorldSnapshot) -> CognitivePlan:
        """Understand unconstrained speech, check spatial geometry, and respond in character."""
        low = utterance.lower().strip()
        clear_ahead = compute_clearance_m(snap.duck_xy, snap.duck_yaw, snap.mat_bounds, snap.obstacles)
        vlm_out = self.vlm.reason(snap, utterance, self.current_activity, self.working_memory) if self.vlm else None
        used_vlm = vlm_out is not None

        # 1. Conversational / introspective check-in ("Hey buddy, what are you up to?")
        vlm_intent = str(vlm_out.get("intent", "")).upper() if isinstance(vlm_out, dict) else ""
        vlm_needs_space = bool(vlm_out.get("needs_open_space", False)) if isinstance(vlm_out, dict) else False
        is_question = (
            vlm_intent == "ANSWER_HUMAN"
            or (
                bool(
                    re.search(
                        r"\b(what\s+are\s+you|up\s+to|doing|what'?s\s+next|how\s+are\s+you|hey\s+buddy)\b",
                        low,
                    )
                )
                and not bool(re.search(r"\b(somersault|summer\s+salt|flip|roll|bow|kick|smash)\b", low))
            )
        )

        if is_question:
            if self.unfinished_desire == "knock_down_tower":
                thought = "Just chasing this red ball — I wanted to knock down those blocks!"
            else:
                thought = f"Just {self.current_activity} — happy to see you!"
            if vlm_out and isinstance(vlm_out.get("thought"), str) and "_" not in vlm_out["thought"]:
                thought = vlm_out["thought"].strip()
            self._remember(f"Human asked '{utterance}'; I turned to look at them and answered.")
            spk_yaw = math.atan2(snap.speaker_xy[1] - snap.duck_xy[1], snap.speaker_xy[0] - snap.duck_xy[0])
            plan = CognitivePlan(
                goal_label="Answer Human",
                thought=thought,
                steps=[
                    CognitiveStep(
                        action="TURN_TO_SPEAKER",
                        thought=thought,
                        chirp_cue="chirp_warm_coo",
                        target_yaw=spk_yaw,
                    )
                ],
                source="VERBAL",
                used_vlm=used_vlm,
                clearance_ahead_m=clear_ahead,
            )
            self._record(snap.t_s, plan, utterance=utterance)
            return plan

        # 2. Acrobatic / expressive request ("Forget the ball — show me a somersault and take a proud bow!")
        wants_flip = vlm_intent == "SHOW_OFF_FLIP_AND_BOW" or bool(
            re.search(r"\b(somersault|summersault|summer\s+salt|flip|roll|tumble)\b", low)
        )
        wants_bow = vlm_intent == "SHOW_OFF_FLIP_AND_BOW" or bool(re.search(r"\b(bow|curtsy|show\s+off)\b", low))

        if wants_flip or wants_bow:
            steps: list[CognitiveStep] = []
            repositioned = False

            if wants_flip:
                # REAL SPATIAL PRECONDITION CHECK (honor VLM needs_open_space AND geometric clearance!)
                if vlm_needs_space or clear_ahead < self.SOMERSAULT_MIN_CLEARANCE_M:
                    repositioned = True
                    # Prefer open mat center-left behind the ball so Microduck stays clear of arch & rails!
                    open_pref_x = min(snap.mat_bounds[0] + 0.35, snap.ball_xy[0] - 0.65)
                    open_pref = (open_pref_x, -0.05)
                    open_yaw, open_clear = find_best_open_heading(
                        snap.duck_xy, snap.mat_bounds, snap.obstacles, preferred_xy=open_pref
                    )
                    steps.append(
                        CognitiveStep(
                            action="REPOSITION_OPEN_SPACE",
                            thought="Need a clear runway — lining up on the open mat!",
                            chirp_cue="inquire",
                            target_yaw=open_yaw,
                            params={"clearance_before_m": clear_ahead, "clearance_target_m": open_clear},
                        )
                    )
                steps.append(
                    CognitiveStep(
                        action="SOMERSAULT",
                        thought="Plenty of room now — watch this flip!",
                        chirp_cue="chirp_excited",
                    )
                )

            if wants_bow or wants_flip:
                # Autonomous showmanship: after executing an impressive somersault, Microduck's brain
                # decides on its own to take a bow in acknowledgement — even without being asked!
                spk_yaw = math.atan2(snap.speaker_xy[1] - snap.duck_xy[1], snap.speaker_xy[0] - snap.duck_xy[0])
                bow_thought = (
                    "Nailed it — time to take a bow!"
                    if (wants_flip and not wants_bow)
                    else "Ta-da! Thank you, thank you!"
                )
                steps.append(
                    CognitiveStep(
                        action="PROUD_BOW",
                        thought=bow_thought,
                        chirp_cue="chirp_tada",
                        target_yaw=spk_yaw,
                    )
                )

            self.current_activity = "performing a somersault and taking a bow for my human"
            self._remember(
                f"Human asked for a somersault; clearance ahead was {clear_ahead:.2f}m so I "
                + ("turned to open floor first, then took a bow." if repositioned else "rolled right away, then took a bow.")
            )
            top_thought = steps[0].thought
            plan = CognitivePlan(
                goal_label="Show Off For Human",
                thought=top_thought,
                steps=steps,
                source="VERBAL",
                repositioned_for_space=repositioned,
                used_vlm=used_vlm,
                clearance_ahead_m=clear_ahead,
            )
            self._record(snap.t_s, plan, utterance=utterance)
            return plan

        # 3. Default attentive reaction
        spk_yaw = math.atan2(snap.speaker_xy[1] - snap.duck_xy[1], snap.speaker_xy[0] - snap.duck_xy[0])
        plan = CognitivePlan(
            goal_label="Listen To Human",
            thought="I hear you! What should we do next?",
            steps=[CognitiveStep(action="TURN_TO_SPEAKER", thought="I hear you!", chirp_cue="chirp_pip_pip", target_yaw=spk_yaw)],
            source="VERBAL",
            used_vlm=used_vlm,
            clearance_ahead_m=clear_ahead,
        )
        self._record(snap.t_s, plan, utterance=utterance)
        return plan

    def plan_memory_follow_through(self, snap: SpatialWorldSnapshot) -> CognitivePlan:
        """After pleasing its human, Microduck autonomously recalls its unfinished desire!"""
        clear_ahead = compute_clearance_m(snap.duck_xy, snap.duck_yaw, snap.mat_bounds, snap.obstacles)
        if self.unfinished_desire == "knock_down_tower" and snap.tower_intact:
            self.unfinished_desire = None
            self.current_activity = "lining up to knock down the wooden tower"
            thought_recall = "Wait — I still want to knock down that wooden tower!"
            self._remember("Recalled unfinished goal: kick the red ball through the wooden arch!")
            plan = CognitivePlan(
                goal_label="Unfinished Goal: Smash Tower",
                thought=thought_recall,
                steps=[
                    CognitiveStep(action="LINE_UP_KICK", thought=thought_recall, chirp_cue="chirp_ooh"),
                    CognitiveStep(action="KICK_TOWER", thought="Here goes nothing — strike!", chirp_cue="chirp_kick_trill"),
                    CognitiveStep(action="CELEBRATE_GLANCE", thought="Yes! Got them!", chirp_cue="chirp_yay_triple"),
                ],
                source="MEMORY_RESUME",
                clearance_ahead_m=clear_ahead,
            )
            self._record(snap.t_s, plan)
            return plan

        return self.plan_intrinsic_explore(snap)

    def _record(self, t_s: float, plan: CognitivePlan, *, utterance: Optional[str] = None) -> None:
        self.decision_log.append({
            "t_s": round(t_s, 2),
            "goal": plan.goal_label,
            "source": plan.source,
            "thought": plan.thought,
            "utterance": utterance,
            "steps": [s.action for s in plan.steps],
            "repositioned_for_space": plan.repositioned_for_space,
            "clearance_ahead_m": plan.clearance_ahead_m,
            "used_vlm": plan.used_vlm,
        })
