"""Interactive LLM-Driven Human Scene Partner & Training Coach for Microduck Studio.

Provides an embodied, toggleable human character inside the MuJoCo arena who:
  1. Observes Microduck's live physical & cognitive state (mood, active objective, spatial map
     coverage %, ball range, tower blocks toppled, failures/retries, and Microduck's last reply).
  2. Reasons via a pluggable LLM backend:
       - Gemini API (`google-genai`, via `GEMINI_API_KEY` env var or runtime Studio key)
       - Local OpenAI-compatible / Ollama endpoint (`llm_base_url`, e.g. `http://localhost:11434/v1`)
       - Stateful built-in Drama/Comedy/Coach Improv Director (zero-key offline default)
  3. Generates back-and-forth conversational dialogue + physical human actions (`wave`, `walk_to`,
     `roll_ball`, `cheer`, `facepalm`, `dramatic_gasp`) + optional verbal instructions to Microduck.
  4. Never blocks the 50 Hz MuJoCo control loop (LLM calls execute on a background worker thread).
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import json
import math
import os
import random
import threading
import time
from typing import Any, Literal, Optional
import urllib.request

StoryMode = Literal["coach", "comedy", "drama", "random_mix"]
BackendMode = Literal["auto", "gemini", "openai_compat", "local_improv"]


@dataclass
class HumanAvatarState:
    """Physical kinematic state of the embodied Human Scene Partner in MuJoCo."""

    enabled: bool = False
    x: float = 0.85
    y: float = 0.78
    yaw: float = -2.35
    target_x: float = 0.85
    target_y: float = 0.78
    gesture: str = "wave"  # idle | wave | point_ball | cheer | facepalm | dramatic_gasp | toss_ball
    gesture_until_s: float = 0.0
    walk_phase: float = 0.0

    def is_waving(self, now_s: float) -> bool:
        return self.enabled and now_s <= self.gesture_until_s and self.gesture in ("wave", "cheer", "point_ball")

    def step_kinematics(self, dt_s: float, duck_x: float, duck_y: float, now_s: float) -> None:
        """Move smoothly toward target waypoint while staying clear of Microduck and always facing him."""
        if not self.enabled:
            return
        dx = self.target_x - self.x
        dy = self.target_y - self.y
        dist = math.hypot(dx, dy)
        if dist > 0.03:
            step = min(dist, 0.58 * dt_s)
            nx = self.x + (dx / dist) * step
            ny = self.y + (dy / dist) * step
            # Keep polite 0.52 m personal space around Microduck
            if math.hypot(nx - duck_x, ny - duck_y) >= 0.48:
                self.x, self.y = nx, ny
            self.walk_phase += dt_s * 6.5
        else:
            self.walk_phase *= 0.90

        desired_yaw = math.atan2(duck_y - self.y, duck_x - self.x)
        err = (desired_yaw - self.yaw + math.pi) % (2.0 * math.pi) - math.pi
        self.yaw += float(max(-2.4 * dt_s, min(2.4 * dt_s, err * 3.0 * dt_s)))

        if now_s > self.gesture_until_s and self.gesture != "idle":
            self.gesture = "idle"

    def to_dict(self, now_s: float) -> dict[str, Any]:
        return {
            "enabled": self.enabled,
            "x": round(self.x, 3),
            "y": round(self.y, 3),
            "yaw": round(self.yaw, 3),
            "gesture": self.gesture,
            "waving": self.is_waving(now_s),
        }


@dataclass
class HumanTurnDirective:
    """Structured turn produced by the AI Human reasoning engine."""

    utterance: str
    duck_command: Optional[str] = None  # Text routed into Microduck's verbal brain (defaults to utterance)
    human_action: str = "wave"  # wave | walk_closer | walk_flank | roll_ball | cheer | facepalm | dramatic_gasp
    tone_tag: str = "coach"  # coach | comedy | drama | heartfelt | twist
    story_beat: str = "Setup"
    stage_direction: str = ""
    backend_used: str = "local_improv"


_STORY_PREMISES: dict[str, list[dict[str, str]]] = {
    "coach": [
        {"title": "Precision Agility Certification", "hook": "Coach Alex is running Microduck through live spatial-navigation and striker drills."},
        {"title": "Explorer Mapping Trial", "hook": "Coach Alex is grading Microduck's 2D cognitive map coverage and recovery speed."},
    ],
    "comedy": [
        {"title": "The Overconfident Stunt Duck", "hook": "Director Sam hired Microduck for a low-budget action movie, and the duck thinks he's an A-list star."},
        {"title": "Micro-Sports Live Broadcast", "hook": "Host Sam is narrating a deadpan sports broadcast of one tiny duck vs. six stacked blocks."},
        {"title": "Tech Support For A Sassy Biped", "hook": "Engineer Sam is trying to run a serious calibration while Microduck insists on showing off."},
    ],
    "drama": [
        {"title": "The Citadel of Six Blocks", "hook": "Commander Elena needs Microduck to breach the Crimson Orb defenses before sunset."},
        {"title": "The Last Acrobat of Sector 4", "hook": "With obstacles closing in, Elena urges Microduck to prove his balance under pressure."},
        {"title": "Betrayal of the Rolling Sphere", "hook": "Elena gasps as the rogue Red Ball threatens the arena's peace — only Microduck can stop it."},
    ],
    "random_mix": [
        {"title": "Noir Detective & The Goofy Sidekick", "hook": "A gritty detective monologue keeps colliding with Microduck's absurdly enthusiastic duck energy."},
        {"title": "Rivals Turned Best Friends", "hook": "Starting with playful trash-talk, escalating into dramatic peril, ending in a triumphant bow."},
        {"title": "Stunt Lab Improv Showdown", "hook": "Unpredictable dramedy twists driven by real 50 Hz physics outcomes in the arena."},
    ],
}

_ENV_PREMISE_OVERRIDES: dict[str, dict[str, str]] = {
    "living_room": {"title": "Space Opera On A Living Room Rug", "hook": "Epic sci-fi stakes collide with coffee-table obstacle course physics in a wild dramedy improv."},
    "soccer_pitch": {"title": "Cup Final At Mini Stadium", "hook": "High-drama championship commentary meets slapstick duck striker antics on the green pitch."},
    "slalom": {"title": "Obstacle Course Auditions", "hook": "Weaving through agility pylons and arches while trading deadpan banter with the director."},
    "workshop": {"title": "Midnight In The Robotics Workshop", "hook": "A late-night lab test turns into an improvised buddy comedy between engineer and biped."},
}

_LLM_SYSTEM_PROMPT = """You are an embodied AI Human Scene Partner inside a real-time 50 Hz MuJoCo robotics arena interacting with Microduck, an autonomous bipedal robot duck with a 2D spatial cognitive map, episodic memory, mood, and physical RL skills.

Respond ONLY with a valid JSON object matching this exact schema:
{
  "utterance": "1-2 vivid, conversational sentences spoken directly to Microduck (staying in the requested genre: coach, comedy, drama, or random_mix).",
  "duck_command": "A short natural-language instruction or question Microduck can act on or answer (e.g. 'kick the ball', 'do a somersault', 'explore the room', 'take a bow', 'spin around', 'what are you doing and what have you mapped?', 'greet me', or null for pure banter).",
  "human_action": "One of: wave, walk_closer, walk_flank, roll_ball, cheer, facepalm, dramatic_gasp",
  "tone_tag": "One of: coach, comedy, drama, heartfelt, twist",
  "story_beat": "Short 2-4 word beat label (e.g. 'Act II: Rising Stakes')",
  "stage_direction": "Brief physical action note (e.g. 'rolls the red ball toward Microduck with a grin')"
}

Ground your line in Microduck's REAL live state (blocks toppled, misses/retries, mood, spatial coverage %, and Microduck's last reply). Keep it punchy, reactive, and genuinely entertaining."""


class AIHumanScenePartner:
    """Async, non-blocking LLM/Improv Human Scene Partner controlling an avatar and story loop."""

    def __init__(self, *, seed: Optional[int] = None) -> None:
        self._rng = random.Random(seed if seed is not None else int(time.time() * 1000) % 100000)
        self.avatar = HumanAvatarState(enabled=False)
        self.mode: StoryMode = "random_mix"
        self.backend_pref: BackendMode = "auto"
        self.gemini_model: str = "gemini-2.5-flash"
        self.api_key: str = os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY") or ""
        self.llm_base_url: str = os.environ.get("MICRODUCK_HUMAN_LLM_URL", "")
        self.llm_model: str = os.environ.get("MICRODUCK_HUMAN_LLM_MODEL", "llama3.2")

        self.turn_interval_s: float = 8.0
        self._last_turn_s: float = -999.0
        self._turn_count: int = 0
        self._env_key: str = "workshop"
        self._premise: dict[str, str] = self._pick_premise(self.mode, self._env_key)
        self._toppled_celebrated: bool = False
        self._last_utterance: str = ""
        self._pending_directive: Optional[HumanTurnDirective] = None
        self._thinking: bool = False
        self._thinking_started_mono: float = 0.0
        self._last_backend_used: str = "local_improv"
        self._last_error: str = ""
        self._lock = threading.RLock()
        self.transcript: deque[dict[str, Any]] = deque(maxlen=40)

    def _pick_premise(self, mode: StoryMode, env_key: str = "workshop") -> dict[str, str]:
        if mode == "random_mix" and env_key in _ENV_PREMISE_OVERRIDES:
            return dict(_ENV_PREMISE_OVERRIDES[env_key])
        choices = _STORY_PREMISES.get(mode, _STORY_PREMISES["random_mix"])
        return dict(self._rng.choice(choices))

    def configure(
        self,
        *,
        enabled: Optional[bool] = None,
        mode: Optional[str] = None,
        backend: Optional[str] = None,
        api_key: Optional[str] = None,
        llm_base_url: Optional[str] = None,
        llm_model: Optional[str] = None,
        turn_interval_s: Optional[float] = None,
        now_s: float = 0.0,
    ) -> dict[str, Any]:
        with self._lock:
            if mode in ("coach", "comedy", "drama", "random_mix"):
                if mode != self.mode:
                    self.mode = mode  # type: ignore[assignment]
                    self._premise = self._pick_premise(self.mode, self._env_key)
                    self._turn_count = 0
                    self._toppled_celebrated = False
            if backend in ("auto", "gemini", "openai_compat", "local_improv"):
                self.backend_pref = backend  # type: ignore[assignment]
            if api_key is not None:
                self.api_key = api_key.strip()
            if llm_base_url is not None:
                self.llm_base_url = llm_base_url.strip()
            if llm_model is not None and llm_model.strip():
                self.llm_model = llm_model.strip()
            if turn_interval_s is not None:
                self.turn_interval_s = max(3.5, min(25.0, float(turn_interval_s)))
            if enabled is not None:
                was_enabled = self.avatar.enabled
                self.avatar.enabled = bool(enabled)
                if self.avatar.enabled and not was_enabled:
                    # Spawn cleanly on the far (-X, +Y) backdrop relative to default azimuth=132 deg camera (never occludes duck!)
                    self.avatar.x, self.avatar.y = 0.22, 0.96
                    self.avatar.target_x, self.avatar.target_y = 0.28, 0.88
                    self.avatar.gesture = "wave"
                    self.avatar.gesture_until_s = now_s + 3.0
                    self._last_turn_s = now_s - self.turn_interval_s + 1.2
                    self._premise = self._pick_premise(self.mode, self._env_key)
            return self.get_state_snapshot(now_s)

    def reset_story(self, *, now_s: float = 0.0, env_key: Optional[str] = None) -> None:
        with self._lock:
            if env_key is not None:
                self._env_key = env_key
            self._turn_count = 0
            self._toppled_celebrated = False
            self._last_utterance = ""
            self._premise = self._pick_premise(self.mode, self._env_key)
            self.transcript.clear()
            self._last_turn_s = now_s - self.turn_interval_s + 1.0
            self._pending_directive = None

    def record_duck_reply(self, text: str, mood: str, now_s: float) -> None:
        """Append Microduck's reply into the shared two-way story transcript."""
        if not text:
            return
        with self._lock:
            self.transcript.append({
                "t_s": round(now_s, 2),
                "speaker": "MICRODUCK",
                "text": text,
                "tone": mood.lower(),
                "stage_direction": "",
                "story_beat": "",
            })

    def maybe_schedule_turn(self, context: dict[str, Any], *, now_s: float, force: bool = False) -> None:
        """Non-blockingly trigger the next AI Human turn when due (never stalls 50 Hz loop)."""
        with self._lock:
            if not self.avatar.enabled:
                return
            # Watchdog: recover automatically if a network LLM call hangs > 14 s
            if self._thinking:
                if (time.monotonic() - self._thinking_started_mono) > 14.0:
                    self._thinking = False
                    self._last_error = "LLM request watchdog timeout (>14s); fell back to local_improv"
                else:
                    return
            if not force and (now_s - self._last_turn_s) < self.turn_interval_s:
                return
            # Avoid interrupting Microduck mid-somersault/kick unless forced
            active_step = str(context.get("active_step_kind", ""))
            if not force and active_step in ("SOMERSAULT", "KICK_BALL", "FALL_RECOVER"):
                return
            self._thinking = True
            self._thinking_started_mono = time.monotonic()
            self._last_turn_s = now_s
            ctx_copy = dict(context)
            turn_idx = self._turn_count + 1

        def _worker() -> None:
            err_msg = ""
            try:
                directive = self._reason_turn(ctx_copy, turn_idx)
            except Exception as exc:
                err_msg = str(exc)[:180]
                directive = self._local_improv_turn(ctx_copy, turn_idx)
            with self._lock:
                if err_msg:
                    self._last_error = err_msg
                self._pending_directive = directive
                self._last_backend_used = directive.backend_used
                self._thinking = False

        threading.Thread(target=_worker, name="ai-human-reasoner", daemon=True).start()

    def pop_ready_directive(self, now_s: float) -> Optional[HumanTurnDirective]:
        """Consume a completed AI Human turn on the main simulation thread."""
        with self._lock:
            d = self._pending_directive
            if d is None:
                return None
            self._pending_directive = None
            self._turn_count += 1
            self.transcript.append({
                "t_s": round(now_s, 2),
                "speaker": "HUMAN",
                "text": d.utterance,
                "tone": d.tone_tag,
                "stage_direction": d.stage_direction,
                "story_beat": d.story_beat,
                "duck_command": d.duck_command,
                "human_action": d.human_action,
                "backend": d.backend_used,
            })
            return d

    def apply_human_action(
        self,
        action: str,
        duck_x: float,
        duck_y: float,
        now_s: float,
        *,
        cam_azimuth_deg: float = 132.0,
    ) -> bool:
        """Execute physical avatar movement/gesture on the camera's far backdrop side (zero occlusion!)."""
        roll_ball = False
        self.avatar.gesture_until_s = now_s + 2.8
        # In MuJoCo MjvCamera, camera sits in direction (-cos(az), -sin(az)) from lookat;
        # the unoccluded backdrop opposite the camera is (+cos(az), +sin(az))!
        az = math.radians(cam_azimuth_deg)
        back_x, back_y = math.cos(az), math.sin(az)
        side_x, side_y = -back_y, back_x

        if action == "walk_closer":
            tx = duck_x + 0.72 * back_x + 0.28 * side_x
            ty = duck_y + 0.72 * back_y + 0.28 * side_y
            self.avatar.target_x = float(max(-1.25, min(1.25, tx)))
            self.avatar.target_y = float(max(-1.15, min(1.18, ty)))
            self.avatar.gesture = "wave"
        elif action == "walk_flank":
            flank_sign = self._rng.choice([-1.0, 1.0])
            tx = duck_x + 0.82 * back_x + flank_sign * 0.52 * side_x
            ty = duck_y + 0.82 * back_y + flank_sign * 0.52 * side_y
            self.avatar.target_x = float(max(-1.25, min(1.25, tx)))
            self.avatar.target_y = float(max(-1.15, min(1.18, ty)))
            self.avatar.gesture = "point_ball"
        elif action == "roll_ball":
            self.avatar.gesture = "toss_ball"
            roll_ball = True
        elif action in ("cheer", "facepalm", "dramatic_gasp", "wave"):
            self.avatar.gesture = action
        else:
            self.avatar.gesture = "wave"
        return roll_ball

    def _effective_backend(self) -> str:
        if self.backend_pref == "local_improv":
            return "local_improv"
        if self.backend_pref == "gemini":
            return "gemini" if self.api_key else "local_improv"
        if self.backend_pref == "openai_compat":
            return "openai_compat" if self.llm_base_url else "local_improv"
        # auto priority: Gemini API -> local OpenAI-compat -> local_improv
        if self.api_key:
            return "gemini"
        if self.llm_base_url:
            return "openai_compat"
        return "local_improv"

    def _build_user_prompt(self, ctx: dict[str, Any], turn_idx: int) -> str:
        recent = list(self.transcript)[-6:]
        hist_lines = [f"{r['speaker']} ({r.get('tone', '')}): {r['text']}" for r in recent]
        payload = {
            "mode": self.mode,
            "story_premise": self._premise,
            "turn_number": turn_idx,
            "environment": ctx.get("environment_label", "Sunlit Workshop"),
            "microduck_state": {
                "mood": ctx.get("mood", "CURIOUS"),
                "current_activity": ctx.get("current_activity", "Idle"),
                "ball_visible": ctx.get("ball_visible", False),
                "ball_range_m": ctx.get("ball_range_m", 1.0),
                "blocks_toppled": ctx.get("blocks_toppled", 0),
                "map_coverage_pct": ctx.get("map_coverage_pct", 0.0),
                "completion_rate_pct": ctx.get("completion_rate_pct", 100.0),
                "recent_failure": ctx.get("recent_failure", ""),
                "is_fallen": ctx.get("is_fallen", False),
            },
            "recent_dialogue": hist_lines,
        }
        return json.dumps(payload, indent=2)

    def _parse_llm_json(self, raw: str, backend_name: str) -> HumanTurnDirective:
        text = raw.strip()
        if text.startswith("```"):
            text = text.strip("`")
            if text.lower().startswith("json"):
                text = text[4:].strip()
        start = text.find("{")
        end = text.rfind("}")
        if start >= 0 and end > start:
            text = text[start : end + 1]
        data = json.loads(text)
        utterance = str(data.get("utterance", "")).strip()
        if not utterance:
            raise ValueError("Empty LLM utterance")
        duck_cmd = data.get("duck_command")
        if duck_cmd is not None:
            duck_cmd = str(duck_cmd).strip() or None
        return HumanTurnDirective(
            utterance=utterance,
            duck_command=duck_cmd,
            human_action=str(data.get("human_action", "wave")),
            tone_tag=str(data.get("tone_tag", self.mode)),
            story_beat=str(data.get("story_beat", f"Turn {self._turn_count + 1}")),
            stage_direction=str(data.get("stage_direction", "")),
            backend_used=backend_name,
        )

    def _reason_turn(self, ctx: dict[str, Any], turn_idx: int) -> HumanTurnDirective:
        backend = self._effective_backend()
        if backend == "gemini":
            return self._call_gemini(ctx, turn_idx)
        if backend == "openai_compat":
            return self._call_openai_compat(ctx, turn_idx)
        return self._local_improv_turn(ctx, turn_idx)

    def _call_gemini(self, ctx: dict[str, Any], turn_idx: int) -> HumanTurnDirective:
        from google import genai
        from google.genai import types

        http_opts = types.HttpOptions(timeout=10000)  # 10 s hard timeout prevents hung _thinking lock!
        client = genai.Client(api_key=self.api_key, http_options=http_opts)
        resp = client.models.generate_content(
            model=self.gemini_model,
            contents=self._build_user_prompt(ctx, turn_idx),
            config=types.GenerateContentConfig(
                system_instruction=_LLM_SYSTEM_PROMPT,
                temperature=0.85,
                response_mime_type="application/json",
            ),
        )
        raw = getattr(resp, "text", "") or ""
        return self._parse_llm_json(raw, f"gemini:{self.gemini_model}")

    def _call_openai_compat(self, ctx: dict[str, Any], turn_idx: int) -> HumanTurnDirective:
        url = self.llm_base_url.rstrip("/")
        if not url.endswith("/chat/completions"):
            url = url + "/chat/completions"
        body = json.dumps({
            "model": self.llm_model,
            "temperature": 0.85,
            "messages": [
                {"role": "system", "content": _LLM_SYSTEM_PROMPT},
                {"role": "user", "content": self._build_user_prompt(ctx, turn_idx)},
            ],
        }).encode("utf-8")
        headers = {"Content-Type": "application/json"}
        if self.api_key:
            headers["Authorization"] = f"Bearer {self.api_key}"
        req = urllib.request.Request(url, data=body, headers=headers, method="POST")
        with urllib.request.urlopen(req, timeout=12.0) as resp:
            parsed = json.loads(resp.read().decode("utf-8"))
        content = parsed["choices"][0]["message"]["content"]
        return self._parse_llm_json(content, f"llm:{self.llm_model}")

    def _local_improv_turn(self, ctx: dict[str, Any], turn_idx: int) -> HumanTurnDirective:
        """Physics-grounded multi-act Drama/Comedy/Coach improv engine (zero-key default)."""
        env_name = str(ctx.get("environment_label", "the workshop"))
        mood = str(ctx.get("mood", "CURIOUS")).lower()
        toppled = int(ctx.get("blocks_toppled", 0))
        cov = float(ctx.get("map_coverage_pct", 0.0))
        comp_rate = float(ctx.get("completion_rate_pct", 100.0))
        recent_fail = str(ctx.get("recent_failure", ""))
        ball_range = float(ctx.get("ball_range_m", 1.0))
        is_fallen = bool(ctx.get("is_fallen", False))
        tilt_deg = float(ctx.get("tilt_deg", 0.0))

        # Condition offline improv on Microduck's actual last spoken reply + episodic memory!
        last_duck_reply = ""
        with self._lock:
            for item in reversed(self.transcript):
                if item.get("speaker") == "MICRODUCK" and item.get("text"):
                    last_duck_reply = str(item["text"])
                    break
        reply_low = last_duck_reply.lower()
        reply_prefix = ""
        if last_duck_reply and turn_idx > 1:
            if any(w in reply_low for w in ("tight runway", "can't safely", "clearance", "refuse")):
                reply_prefix = "Smart call checking your clearance first! "
            elif any(w in reply_low for w in ("blush", "shy", "sheepish")):
                reply_prefix = "Haha, no need to be shy after that move — "
            elif any(w in reply_low for w in ("mapped", "landmark", "pinned")):
                reply_prefix = f"Impressive recall at {cov:.0f}% map coverage! "
            elif any(w in reply_low for w in ("watch me", "stunt", "own this floor", "trash")):
                reply_prefix = "Love the confidence, little biped — "

        # Pick effective tone for this beat (random_mix weaves drama, comedy, twists & heartfelt moments)
        if self.mode == "random_mix":
            tone_cycle = ["drama", "comedy", "twist", "comedy", "drama", "heartfelt"]
            tone = tone_cycle[(turn_idx - 1) % len(tone_cycle)]
            if self._rng.random() < 0.25:
                tone = self._rng.choice(["comedy", "drama", "twist", "heartfelt"])
        else:
            tone = self.mode

        # 0. Embodied fall/tip awareness: react directly when Microduck is tipped over!
        if is_fallen or tilt_deg > 50.0:
            if tone == "comedy":
                return HumanTurnDirective(
                    utterance=f"Whoa — dramatic nap at {tilt_deg:.0f}° tilt?! Come on stunt duck, roll back onto your feet!",
                    duck_command="do a somersault",
                    human_action="facepalm",
                    tone_tag="comedy",
                    story_beat="Slapstick Recovery",
                    stage_direction="facepalms with a grin while waiting for the roll recovery",
                    backend_used="local_improv",
                )
            if tone == "drama":
                return HumanTurnDirective(
                    utterance=f"Agent Duck is down at {tilt_deg:.0f}° tilt! Execute emergency roll recovery — the mission isn't over!",
                    duck_command="do a somersault",
                    human_action="dramatic_gasp",
                    tone_tag="drama",
                    story_beat="Crisis: Recovery",
                    stage_direction="gasps and reaches out encouragingly",
                    backend_used="local_improv",
                )
            return HumanTurnDirective(
                utterance=f"Tip-over detected ({tilt_deg:.0f}° tilt). Engage self-righting recovery and reset balance!",
                duck_command="do a somersault",
                human_action="wave",
                tone_tag="coach",
                story_beat="Coach: Fall Recovery",
                stage_direction="steps back to give recovery clearance",
                backend_used="local_improv",
            )

        # 1. Physics-reactive overrides: celebrate tower smash ONCE (never duplicate back-to-back!)
        if toppled < 2:
            self._toppled_celebrated = False
        if toppled >= 3 and turn_idx > 1 and not self._toppled_celebrated:
            self._toppled_celebrated = True
            if tone == "drama":
                return HumanTurnDirective(
                    utterance=f"By the stars — {toppled} blocks shattered across {env_name}! Take a bow, champion!",
                    duck_command="take a bow",
                    human_action="cheer",
                    tone_tag="drama",
                    story_beat="Climax: Target Smashed",
                    stage_direction="raises both fists in theatrical triumph",
                    backend_used="local_improv",
                )
            return HumanTurnDirective(
                utterance=f"Whoa, {toppled} blocks down in {env_name}! Somebody call the insurance company — and give us a proud bow!",
                duck_command="take a bow",
                human_action="cheer",
                tone_tag="comedy" if tone != "coach" else "coach",
                story_beat="Big Payoff",
                stage_direction="laughs and applauds the chaos",
                backend_used="local_improv",
            )

        if recent_fail and turn_idx > 1:
            if tone == "comedy":
                return HumanTurnDirective(
                    utterance=f"Haha, that {recent_fail.replace('_', ' ')} looked like avant-garde jazz! Here, I'll roll the ball right to you — boop it!",
                    duck_command="boop the ball",
                    human_action="roll_ball",
                    tone_tag="comedy",
                    story_beat="Comedic Recovery",
                    stage_direction="chuckles and nudges the red ball toward Microduck",
                    backend_used="local_improv",
                )
            if tone == "drama":
                return HumanTurnDirective(
                    utterance="A setback?! No true legend quits after one miss — lock onto the crimson sphere and strike again!",
                    duck_command="kick the ball",
                    human_action="roll_ball",
                    tone_tag="drama",
                    story_beat="Act II: Grit & Comeback",
                    stage_direction="steps forward and sends the ball rolling into play",
                    backend_used="local_improv",
                )
            return HumanTurnDirective(
                utterance=f"Good attempt — telemetry logged '{recent_fail}'. I'm rolling the ball closer; approach cleanly and kick the ball.",
                duck_command="kick the ball",
                human_action="roll_ball",
                tone_tag="coach",
                story_beat="Coach Correction",
                stage_direction="rolls ball into striker lane",
                backend_used="local_improv",
            )

        # 2. Structured multi-beat arcs by tone
        beat_idx = (turn_idx - 1) % 6
        if tone == "coach":
            drills = [
                (
                    f"Welcome to {env_name}! Let's warm up your spatial map — explore the room and log the obstacles.",
                    "explore the room",
                    "walk_flank",
                    "Drill 1: Spatial Mapping",
                    "walks to the flank to observe pathing",
                ),
                (
                    f"Nice — {cov:.0f}% mapped and {comp_rate:.0f}% completion rate. Now line up and kick the ball!",
                    "kick the ball",
                    "roll_ball",
                    "Drill 2: Striker Precision",
                    "rolls the red ball onto the center mark",
                ),
                (
                    "Status check! What are you doing right now and what have you mapped so far?",
                    "what are you doing and what have you mapped?",
                    "walk_closer",
                    "Drill 3: Memory Audit",
                    "steps closer with a clipboard gesture",
                ),
                (
                    "Clearance test: find open floor and execute a clean somersault!",
                    "do a somersault",
                    "wave",
                    "Drill 4: Acrobatics & Safety",
                    "waves back to give Microduck runway",
                ),
                (
                    f"You're looking {mood} out there! Give me a quick spin and then greet me.",
                    "spin around then greet me",
                    "cheer",
                    "Drill 5: Chained Transition",
                    "cheers and signals for a combo",
                ),
                (
                    "Great session! Boop the red ball one more time to test gentle control.",
                    "boop the ball",
                    "roll_ball",
                    "Drill 6: Touch Control",
                    "passes the red ball gently",
                ),
            ]
            u, cmd, act, beat, stg = drills[beat_idx]
            return HumanTurnDirective(reply_prefix + u, cmd, act, "coach", beat, stg, "local_improv")

        if tone == "comedy":
            ball_desc = f"({ball_range:.2f} m away)" if 0.05 < ball_range < 3.5 else "sitting over there"
            bits = [
                (
                    f"Lights, camera, {env_name}! You're looking suspiciously {mood} — strut proudly like you own this place!",
                    "strut proudly",
                    "wave",
                    "Comedy Beat: Diva Entrance",
                    "frames Microduck with imaginary cinema hands",
                ),
                (
                    f"Hold on, that red ball {ball_desc} just insulted your feathers. Are you gonna let it sit there? Kick the ball!",
                    "kick the ball",
                    "roll_ball",
                    "Comedy Beat: Ball Rivalry",
                    "dramatically flicks the red ball toward Microduck",
                ),
                (
                    "Wait a second — do you even remember where anything is in here, or are you winging it?",
                    "what have you mapped and where is the ball?",
                    "walk_closer",
                    "Comedy Beat: Pop Quiz",
                    "squints skeptically while leaning in",
                ),
                (
                    "Okay, okay, stunt double canceled — you have to do your own somersault! Try not to invent a new yoga pose.",
                    "do a somersault",
                    "walk_flank",
                    "Comedy Beat: Stunt Double",
                    "backs up cautiously to the flank",
                ),
                (
                    "Haha, pure cinema! Now act shy like you didn't just become the internet's favorite stunt duck.",
                    "act shy",
                    "cheer",
                    "Comedy Beat: Modest Star",
                    "claps sarcastically with a huge grin",
                ),
                (
                    "Encore! Give that red ball a tiny boop and take a royal bow for the paparazzi!",
                    "boop the ball then take a bow",
                    "roll_ball",
                    "Comedy Beat: Curtain Call",
                    "tosses the ball into the spotlight",
                ),
            ]
            u, cmd, act, beat, stg = bits[beat_idx]
            return HumanTurnDirective(reply_prefix + u, cmd, act, "comedy", beat, stg, "local_improv")

        if tone == "drama":
            openers = [
                f"Listen closely, Agent Duck. We've entered {env_name} — sweep the perimeter and map every obstacle!",
                f"Quiet on set — {env_name} is live! Recon the far corner before the shadows shift!",
                f"This is it, partner. {env_name} awaits — chart the open territory so we don't walk into a trap!",
            ]
            scenes = [
                (
                    self._rng.choice(openers),
                    "explore the room",
                    "walk_flank",
                    "Act I: Recon Mission",
                    "scans the arena intently from the corner",
                ),
                (
                    f"We've mapped {cov:.0f}% of the sector, and the crimson sphere has appeared! Approach and kick the ball before time runs out!",
                    "kick the ball",
                    "roll_ball",
                    "Act II: The Strike",
                    "sends the red ball gliding across the floor",
                ),
                (
                    "Wait — I heard something! Report immediately: what are you doing and what is your plan?",
                    "what are you doing and what is your plan?",
                    "dramatic_gasp",
                    "Act II: Suspense Check",
                    "gasps and looks around the arena",
                ),
                (
                    "The exit is sealed! Only a fearless somersault can prove our balance holds under fire!",
                    "do a somersault",
                    "walk_closer",
                    "Act III: Leap of Faith",
                    "points dramatically toward the open floor",
                ),
                (
                    "You survived! Come greet me, partner — we've been through too much in this arena.",
                    "greet me",
                    "cheer",
                    "Act III: Reunion",
                    "waves warmly in relief",
                ),
                (
                    "Every legend deserves a final salute. Take a bow, Microduck — this chapter is ours.",
                    "take a bow",
                    "cheer",
                    "Epilogue: Hero's Bow",
                    "salutes with theatrical reverence",
                ),
            ]
            u, cmd, act, beat, stg = scenes[beat_idx]
            return HumanTurnDirective(reply_prefix + u, cmd, act, "drama", beat, stg, "local_improv")

        # Heartfelt / Plot Twist beats inside random_mix
        if tone == "twist":
            twists = [
                (
                    "PLOT TWIST! Forget what I just said — the red ball is actually a ticking comedy prop! Boop it gently before it honks!",
                    "boop the ball",
                    "roll_ball",
                    "Twist: Tick-Tock Prop",
                    "spins around and rolls the ball into the center",
                ),
                (
                    "Wait — stop the dramatic music! Why are you looking so serious? Do a happy spin right now!",
                    "spin around",
                    "walk_flank",
                    "Twist: Mood Whiplash",
                    "breaks character and laughs",
                ),
            ]
            u, cmd, act, beat, stg = self._rng.choice(twists)
            return HumanTurnDirective(reply_prefix + u, cmd, act, "twist", beat, stg, "local_improv")

        # Heartfelt beat
        return HumanTurnDirective(
            utterance=reply_prefix + f"Honestly? Watching you map {cov:.0f}% of {env_name} with that {mood} little head tilt is pretty awesome. Come say hi!",
            duck_command="greet me",
            human_action="walk_closer",
            tone_tag="heartfelt",
            story_beat="Heartfelt Moment",
            stage_direction="steps closer and waves warmly",
            backend_used="local_improv",
        )

    def get_state_snapshot(self, now_s: float) -> dict[str, Any]:
        with self._lock:
            return {
                "enabled": self.avatar.enabled,
                "mode": self.mode,
                "backend_pref": self.backend_pref,
                "active_backend": self._effective_backend(),
                "last_backend_used": self._last_backend_used,
                "has_api_key": bool(self.api_key),
                "llm_base_url": self.llm_base_url,
                "llm_model": self.llm_model,
                "thinking": self._thinking,
                "turn_count": self._turn_count,
                "turn_interval_s": self.turn_interval_s,
                "premise": dict(self._premise),
                "last_error": self._last_error,
                "avatar": self.avatar.to_dict(now_s),
                "transcript": list(self.transcript)[-14:],
            }
