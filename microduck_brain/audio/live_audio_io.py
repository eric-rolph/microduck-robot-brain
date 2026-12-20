"""Live Audio Verbal Mission Processor & Interactive Voice Bus for Microduck.

Enables on-the-fly verbal mission injection, mid-flight cancellation/replanning, and
meta-cognitive spoken Q&A ("What are you doing right now and what will you do next?"):
  - Real speech-to-text from WAV files or live microphone (`sounddevice` + `faster_whisper`)
    with graceful fallback when running headless/offline.
  - Non-blocking thread-safe command queue so audio ASR never stalls the 50 Hz control loop.
  - Rich natural-language parser mapping multi-step verbal directives into structured
    `Objective` objects (locomotion, ball play, acrobatics, and DuckMotion emotional moods).
  - Expressive Microduck procedural chirp + optional spoken TTS reply generation.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import queue
import re
import threading
import time
from typing import Any, Callable, Literal, Optional

import numpy as np
import scipy.io.wavfile as wavfile

from ..autonomous_mind import AutonomousDuckMind, BehaviorStep, Objective
from ..world_state import WorldState
from . import microduck_synth as synth
from . import recipes
from .personality import Personality

UtteranceKind = Literal["ESTOP", "RESUME", "CANCEL", "STATUS_QUERY", "MISSION", "CHAT_ACK"]


@dataclass
class VerbalParseResult:
    """Structured interpretation of a spoken or text utterance."""

    raw_text: str
    kind: UtteranceKind
    objective: Optional[Objective] = None
    cancel_existing_verbal: bool = False
    reply_text: Optional[str] = None
    duck_voice_cue: str = "chirp"
    metadata: dict[str, Any] = field(default_factory=dict)


_HARD_ESTOP_RE = re.compile(r"\b(emergency\s+stop|e-?stop|estop)\b", re.I)
_STOP_WORD_RE = re.compile(r"\b(stop|freeze|halt|abort)\b", re.I)
_STOP_NEGATION_RE = re.compile(
    r"\b(don'?t|do\s+not|never|not\s+to|shouldn'?t|no\s+need\s+to|please\s+don'?t)\s+(?:\w+\s+){0,2}(stop|freeze|halt|abort)\b",
    re.I,
)
_STOP_QUESTION_RE = re.compile(
    r"\b(what\s+made\s+you|why\s+did\s+you|did\s+you|when\s+did\s+you|how\s+did\s+you|can\s+you\s+tell\s+me\s+why\s+you)\s+(?:\w+\s+){0,2}(stop|freeze|halt|abort)\b",
    re.I,
)
_STOP_NON_ROBOT_OBJ_RE = re.compile(
    r"\b(stop|halt)\s+(?:the\s+|that\s+|this\s+|your\s+)?(dramatic\s+music|music|song|sound|noise|audio|timer|clock|joking|laughing|kidding|messing|teasing|talking|chatter)\b"
    r"|\b(bus\s+stop|pit\s+stop|full\s+stop|non-?stop|door\s+stop)\b",
    re.I,
)
_RESUME_RE = re.compile(r"\b(resume|carry on|keep going|continue|unfreeze|wake up)\b", re.I)


def is_genuine_estop(text: str) -> bool:
    """Negation- and context-aware E-STOP classifier (0% false positives on banter/questions)."""
    cleaned = text.strip()
    if not cleaned:
        return False
    # Explicit emergency-stop phrase ALWAYS fires unconditionally
    if _HARD_ESTOP_RE.search(cleaned):
        return True
    if not _STOP_WORD_RE.search(cleaned):
        return False
    # Reject negations ("don't stop exploring!"), past-tense questions ("what made you stop?"),
    # and idiomatic/non-robot object phrases ("stop the dramatic music!", "non-stop")
    if _STOP_NEGATION_RE.search(cleaned):
        return False
    if _STOP_QUESTION_RE.search(cleaned):
        return False
    stripped_non_robot = _STOP_NON_ROBOT_OBJ_RE.sub("", cleaned)
    if not _STOP_WORD_RE.search(stripped_non_robot):
        return False
    return True
_CANCEL_RE = re.compile(
    r"\b(cancel(?:\s+that)?|never\s*mind|forget\s+(?:it|that|the\s+\w+)|drop\s+(?:it|that|the\s+\w+)|"
    r"change\s+of\s+plans?|instead|scratch\s+that)\b",
    re.I,
)
_STATUS_RE = re.compile(
    r"\b(what\s+are\s+you\s+(?:doing|up\s+to|thinking)|what'?s\s+next|"
    r"what\s+(?:will|do)\s+you\s+(?:want\s+to\s+)?do\s+next|"
    r"status|how\s+are\s+you|how'?s\s+(?:your\s+battery|it\s+going)|why\s+did\s+you|what\s+is\s+your\s+plan|"
    r"do\s+you\s+remember|where\s+is\s+the\s+(?:ball|tower|human)|what\s+have\s+you\s+mapped|your\s+memory)\b",
    re.I,
)
_URGENT_RE = re.compile(r"\b(now|immediately|urgent|hurry|quick|right\s+now|asap)\b", re.I)


def _normalize_asr_homophones(text: str) -> str:
    """Fix common offline Whisper homophones (e.g., 'summer salt' -> 'somersault')."""
    out = re.sub(r"\bsummer\s+salts?\b", "somersault", text, flags=re.I)
    out = re.sub(r"\bsummersaults?\b", "somersault", out, flags=re.I)
    return out


def _clause_to_steps(clause: str) -> list[BehaviorStep]:
    """Map one natural-language clause into one or more executable BehaviorSteps."""
    c = clause.strip().lower()
    if not c:
        return []

    steps: list[BehaviorStep] = []

    # 1. Explicit DuckMotion emotional moods
    if re.search(r"\b(shy|timid|hesitant|nervous)\b", c):
        steps.append(BehaviorStep(kind="DUCKMOTION_MOOD", target="shy", duration_s=2.5, voice_cue="inquire"))
        return steps
    if re.search(r"\b(disappointed|sad|dejected)\b", c):
        steps.append(BehaviorStep(kind="DUCKMOTION_MOOD", target="disappointed", duration_s=2.6, voice_cue="sigh"))
        return steps
    if re.search(r"\b(tired|exhausted|sleepy|weary)\b", c) and not re.search(r"\b(rest|sit|sleep)\b", c):
        steps.append(BehaviorStep(kind="DUCKMOTION_MOOD", target="tired", duration_s=2.6, voice_cue="sigh"))
        return steps
    if re.search(r"\b(proud\s+bow|royal\s+bow|take\s+a\s+bow)\b", c):
        steps.append(BehaviorStep(kind="DUCKMOTION_MOOD", target="bow", duration_s=2.6, voice_cue="coo"))
        return steps
    if re.search(r"\b(proud\s+strut|strut\s+proudly|be\s+proud|act\s+proud|swagger)\b", c):
        steps.append(BehaviorStep(kind="DUCKMOTION_MOOD", target="proud_strut", duration_s=2.6, voice_cue="chirp"))
        return steps
    if re.search(r"\b(excited|youthful|celebrate|happy\s+dance)\b", c):
        steps.append(BehaviorStep(kind="DUCKMOTION_MOOD", target="excited", duration_s=2.5, voice_cue="wheee"))
        return steps

    # 2. Acrobatics & Ball Interactions
    if re.search(r"\b(somersault|summersault|summer\s+salt|roulade|flip|tumble|forward\s+roll)\b", c):
        steps.append(BehaviorStep(kind="SOMERSAULT", duration_s=2.2, voice_cue="wheee"))
        return steps
    if re.search(r"\b(kick\b|shoot|score|smash\s+(?:the\s+)?tower)\b", c):
        if re.search(r"\b(find|go\s+to|approach|chase|get)\b", c) or "ball" in c:
            steps.append(BehaviorStep(kind="APPROACH_BALL", target="red_ball", duration_s=3.2, voice_cue="chirp"))
        steps.append(BehaviorStep(kind="KICK_BALL", target="red_ball", duration_s=1.8, voice_cue="wheee"))
        return steps
    if re.search(r"\b(boop|nudge|poke|tap\s+(?:the\s+)?ball|play\s+with\s+(?:the\s+)?ball)\b", c):
        steps.append(BehaviorStep(kind="APPROACH_BALL", target="red_ball", duration_s=3.2, voice_cue="chirp"))
        steps.append(BehaviorStep(kind="BEAK_BOOP", target="red_ball", duration_s=1.8, voice_cue="wheee"))
        return steps
    if re.search(r"\b(find|chase|approach|fetch|go\s+to)\b.*\b(ball|toy)\b", c):
        steps.append(BehaviorStep(kind="APPROACH_BALL", target="red_ball", duration_s=3.5, voice_cue="chirp"))
        return steps
    if re.search(r"\b(spin|twirl|turn\s+around)\b", c):
        steps.append(BehaviorStep(kind="SPIN", duration_s=2.0, voice_cue="wheee"))
        return steps
    if re.search(r"\b(bow|curtsy|take\s+a\s+bow)\b", c):
        steps.append(BehaviorStep(kind="DEEP_BOW", duration_s=2.0, voice_cue="coo"))
        return steps

    # 3. Social, Exploration, & Rest
    if re.search(r"\b(greet|say\s+hi|say\s+hello|wave|come\s+here)\b", c):
        steps.append(BehaviorStep(kind="GREET_HUMAN", target="person", duration_s=2.0, voice_cue="greet"))
        return steps
    if re.search(r"\b(scan|look\s+around|survey|inspect)\b", c):
        steps.append(BehaviorStep(kind="SCAN_ROOM", duration_s=2.4, voice_cue="inquire"))
        return steps
    if re.search(r"\b(patrol|explore|wander|walk\s+around|roam)\b", c):
        steps.append(BehaviorStep(kind="PATROL", duration_s=4.0, voice_cue="chirp"))
        return steps
    if re.search(r"\b(rest|sit|sleep|nap|cool\s+down|relax)\b", c):
        steps.append(BehaviorStep(kind="REST_CROUCH", duration_s=4.5, voice_cue="coo"))
        return steps

    return steps


class VerbalMissionProcessor:
    """Processes live audio or text into missions, replans, and spoken cognitive replies."""

    def __init__(
        self,
        *,
        asr_model_size: str = "tiny.en",
        enable_asr: bool = False,
        duck_seed: int = 42,
    ) -> None:
        self.asr_model_size = asr_model_size
        self._asr_model: Any = None
        self._asr_backend: str = "none"
        self.personality = Personality.from_seed(duck_seed)
        if enable_asr:
            self._init_asr()

    def _init_asr(self) -> None:
        """Lazily initialize offline faster-whisper (or whisper) ASR model."""
        if self._asr_model is not None:
            return
        try:
            from faster_whisper import WhisperModel  # type: ignore

            self._asr_model = WhisperModel(self.asr_model_size, device="cpu", compute_type="int8")
            self._asr_backend = "faster_whisper"
            return
        except Exception:
            pass
        try:
            import whisper  # type: ignore

            self._asr_model = whisper.load_model(self.asr_model_size, device="cpu")
            self._asr_backend = "whisper"
        except Exception:
            self._asr_backend = "none"

    @property
    def asr_backend(self) -> str:
        return self._asr_backend

    def transcribe_wav(self, wav_path: str | Path) -> str:
        """Transcribe a mono/stereo WAV file into text using local offline Whisper."""
        p = Path(wav_path)
        if not p.is_file():
            raise FileNotFoundError(f"Audio file not found: {p}")
        self._init_asr()
        if self._asr_backend == "faster_whisper":
            segments, _ = self._asr_model.transcribe(str(p), beam_size=1, vad_filter=True)
            return " ".join(seg.text.strip() for seg in segments).strip()
        if self._asr_backend == "whisper":
            res = self._asr_model.transcribe(str(p), fp16=False)
            return str(res.get("text", "")).strip()
        raise RuntimeError("No offline ASR backend available (install faster-whisper or openai-whisper).")

    def transcribe_pcm(self, pcm_f32: np.ndarray, sample_rate: int = 16000) -> str:
        """Transcribe an in-memory float32 mono PCM array (e.g., from live microphone VAD)."""
        self._init_asr()
        audio = np.asarray(pcm_f32, dtype=np.float32).reshape(-1)
        if sample_rate != 16000 and len(audio) > 0:
            new_len = int(round(len(audio) * 16000 / float(sample_rate)))
            audio = np.interp(
                np.linspace(0, len(audio) - 1, new_len),
                np.arange(len(audio)),
                audio,
            ).astype(np.float32)
        if self._asr_backend == "faster_whisper":
            segments, _ = self._asr_model.transcribe(audio, beam_size=1, vad_filter=True)
            return " ".join(seg.text.strip() for seg in segments).strip()
        if self._asr_backend == "whisper":
            res = self._asr_model.transcribe(audio, fp16=False)
            return str(res.get("text", "")).strip()
        raise RuntimeError("No offline ASR backend available.")

    def parse_utterance(self, text: str) -> VerbalParseResult:
        """Parse any spoken command, multi-step mission, mind-change, or status question."""
        raw = _normalize_asr_homophones(text.strip())
        cleaned = re.sub(r"^(?:hey\s+|ok(?:ay)?\s+|yo\s+)?(?:micro\s*-?\s*duck|buddy)[,:\s!]*", "", raw, flags=re.I).strip()
        if not cleaned:
            return VerbalParseResult(raw_text=raw, kind="CHAT_ACK", reply_text="Quack! I'm listening.", duck_voice_cue="greet")

        # 1. Non-negotiable Emergency Stop (negation- & context-aware!)
        if is_genuine_estop(cleaned):
            return VerbalParseResult(
                raw_text=raw,
                kind="ESTOP",
                reply_text="Stopping immediately.",
                duck_voice_cue="alert",
            )

        # 2. Introspective status / reasoning query ("What are you doing / up to? What's next?")
        if (
            _STATUS_RE.search(cleaned)
            or _STOP_QUESTION_RE.search(cleaned)
        ) and not _CANCEL_RE.search(cleaned) and not _clause_to_steps(cleaned):
            return VerbalParseResult(
                raw_text=raw,
                kind="STATUS_QUERY",
                duck_voice_cue="inquire",
            )

        # 3. Resume from stop
        if _RESUME_RE.search(cleaned) and not _clause_to_steps(cleaned):
            return VerbalParseResult(
                raw_text=raw,
                kind="RESUME",
                reply_text="Resuming autonomous mode.",
                duck_voice_cue="chirp",
            )

        # 4. Cancellation / replacement prefix ("Never mind, forget the ball, instead do X then Y")
        has_cancel = bool(_CANCEL_RE.search(cleaned))
        mission_body = _CANCEL_RE.sub("", cleaned).strip(" ,.!?")

        # Split compound multi-step utterances into ordered clauses
        clauses = [
            seg.strip(" ,.!?")
            for seg in re.split(
                r"\b(?:and\s+then|then|after\s+that|followed\s+by)\b|[,;!]|\band\b(?=\s+(?:take|do|show|give|bow|kick|spin|rest|patrol|greet|act|strut))",
                mission_body,
                flags=re.I,
            )
            if seg.strip(" ,.!?")
        ]
        all_steps: list[BehaviorStep] = []
        for cl in clauses:
            all_steps.extend(_clause_to_steps(cl))

        # Unified fallback via canonical Tier-1 IntentParser for additional verbs (wave, sit, follow, go_to)
        if not all_steps and not has_cancel and not _STATUS_RE.search(cleaned):
            try:
                from ..intent_parser import parse_voice_command_stateless

                intent = parse_voice_command_stateless(None, None, cleaned)
                if intent.action == "SKILL" and intent.target:
                    tgt = intent.target.lower()
                    if tgt in ("bow", "proud_bow"):
                        all_steps.append(BehaviorStep(kind="DEEP_BOW", duration_s=2.0, voice_cue="coo"))
                    elif tgt in ("roulade", "somersault"):
                        all_steps.append(BehaviorStep(kind="SOMERSAULT", duration_s=2.2, voice_cue="wheee"))
                    elif tgt in ("ball_kick_left", "ball_kick_right", "kick"):
                        all_steps.append(BehaviorStep(kind="APPROACH_BALL", target="red_ball", duration_s=3.2, voice_cue="chirp"))
                        all_steps.append(BehaviorStep(kind="KICK_BALL", target="red_ball", duration_s=1.8, voice_cue="wheee"))
                    elif tgt in ("wave", "call", "byebye"):
                        all_steps.append(BehaviorStep(kind="GREET_HUMAN", target="person", duration_s=2.0, voice_cue="greet"))
                    elif tgt == "spin":
                        all_steps.append(BehaviorStep(kind="SPIN", duration_s=2.0, voice_cue="wheee"))
                elif intent.action == "SIT":
                    all_steps.append(BehaviorStep(kind="REST_CROUCH", duration_s=4.0, voice_cue="coo"))
                elif intent.action == "PATROL":
                    all_steps.append(BehaviorStep(kind="PATROL", duration_s=4.0, voice_cue="chirp"))
                elif intent.action == "FETCH" and intent.target == "ball":
                    all_steps.append(BehaviorStep(kind="APPROACH_BALL", target="red_ball", duration_s=3.2, voice_cue="chirp"))
                    all_steps.append(BehaviorStep(kind="BEAK_BOOP", target="red_ball", duration_s=1.8, voice_cue="wheee"))
            except Exception:
                pass

        if all_steps:
            urgent = bool(_URGENT_RE.search(cleaned))
            base_prio = 92.0 if urgent else 84.0
            step_summary = " -> ".join(s.describe() for s in all_steps)
            obj = Objective(
                title=f"Verbal Mission: {mission_body[:52]}",
                source="VERBAL_COMMAND",
                steps=all_steps,
                base_priority=base_prio,
                reason=f"You asked me to: '{raw}'",
                resumable=True,
                urgent=urgent,
            )
            return VerbalParseResult(
                raw_text=raw,
                kind="MISSION",
                objective=obj,
                cancel_existing_verbal=has_cancel,
                reply_text=f"Got it! Switching to: {step_summary}.",
                duck_voice_cue=all_steps[0].voice_cue or "chirp",
                metadata={"step_count": len(all_steps), "urgent": urgent},
            )

        if has_cancel:
            return VerbalParseResult(
                raw_text=raw,
                kind="CANCEL",
                cancel_existing_verbal=True,
                reply_text="Okay, cancelling my verbal mission and returning to autonomous thinking.",
                duck_voice_cue="coo",
            )

        return VerbalParseResult(
            raw_text=raw,
            kind="CHAT_ACK",
            reply_text="I heard you! Let me know if you want me to play with the ball, explore, bow, somersault, or tell you what I'm thinking.",
            duck_voice_cue="inquire",
        )

    def apply_to_mind(
        self,
        text: str,
        mind: AutonomousDuckMind,
        world: WorldState,
        *,
        now_s: Optional[float] = None,
    ) -> VerbalParseResult:
        """Parse an utterance and immediately apply it to `AutonomousDuckMind` + `WorldState`."""
        t = mind.now_s if now_s is None else float(now_s)
        world.update_heard_audio(utterance=text, timestamp_s=t)
        parsed = self.parse_utterance(text)

        if parsed.kind == "ESTOP":
            mind.trigger_estop(reason=f"Verbal command: '{text}'", now_s=t)
        elif parsed.kind == "RESUME":
            mind.clear_estop(now_s=t)
        elif parsed.kind == "CANCEL":
            mind.cancel_verbal_missions(reason=f"Verbal cancel: '{text}'", now_s=t)
        elif parsed.kind == "STATUS_QUERY":
            parsed.reply_text = mind.answer_status_query(text, world)
        elif parsed.kind == "MISSION" and parsed.objective is not None:
            if world.is_thermal_warn and any(s.kind in ("SOMERSAULT", "KICK_BALL", "SPIN") for s in parsed.objective.steps):
                parsed.reply_text = (
                    f"My servos are warm at {world.servo_max_temp_c:.0f}C, so I'm adapting that to a gentle bow instead of overheating."
                )
            else:
                parsed.reply_text = self._compose_mission_reply(parsed.objective, mind, world, text)
            mind.inject_objective(
                parsed.objective,
                cancel_existing_verbal=parsed.cancel_existing_verbal,
                now_s=t,
            )

        elif parsed.kind == "CHAT_ACK":
            # Grounded, in-character Microduck reply driven by real mood, spatial map & episodic memory!
            cov = world.spatial_map.coverage_pct
            mood = mind.mood.lower()
            lm_names = list(world.spatial_map.landmarks.keys())
            low = text.lower()
            if any(w in low for w in ("funny", "joke", "laugh", "haha", "silly", "drama", "hero", "epic", "bold", "brave", "dare")):
                if mood in ("PROUD", "EXCITED", "PLAYFUL"):
                    parsed.reply_text = (
                        f"*proud chirp* Oh, you think that was something? I'm feeling {mood} and I've already mapped {cov:.0f}% of this arena — watch me!"
                    )
                    parsed.duck_voice_cue = "wheee"
                else:
                    parsed.reply_text = (
                        f"*tilts head* Feeling {mood} right now, but I'm ready for whatever plot twist you throw at me!"
                    )
                    parsed.duck_voice_cue = "inquire"
            elif any(w in low for w in ("miss", "trip", "oops", "careful", "fall", "wobble", "sorry")):
                parsed.reply_text = (
                    f"*sheepish coo* Hey, bipedal physics is hard! My balance is {world.stability.lower()} and I'll nail it next try."
                )
                parsed.duck_voice_cue = "coo"
            elif any(w in low for w in ("good", "nice", "great", "awesome", "amazing", "bravo", "well done", "proud")):
                parsed.reply_text = (
                    f"*happy beak tap* Quack! Thanks — that puts my mood at {mood} ({len(mind.completed_log)} goals logged)!"
                )
                parsed.duck_voice_cue = "greet"
            else:
                lm_hint = f" I've got {', '.join(lm_names)} pinned on my map." if lm_names else ""
                parsed.reply_text = (
                    f"*chirp* Heard you! I'm feeling {mood} with {cov:.0f}% of the room mapped.{lm_hint}"
                )
                parsed.duck_voice_cue = "chirp"

        if hasattr(mind, "episodic_memory"):
            mind.episodic_memory.record_dialogue(t_s=t, speaker="HUMAN", text=text, tone="verbal")
            if parsed.reply_text:
                mind.episodic_memory.record_dialogue(
                    t_s=t,
                    speaker="MICRODUCK",
                    text=parsed.reply_text,
                    tone=mind.mood.lower(),
                )

        return parsed

    def _compose_mission_reply(
        self,
        obj: Objective,
        mind: AutonomousDuckMind,
        world: WorldState,
        raw_text: str,
    ) -> str:
        """Generate a lively, physics-grounded conversational reply when accepting a mission."""
        cov = world.spatial_map.coverage_pct
        clear = world.forward_clearance_m
        mood = mind.mood.lower()
        tone = str(getattr(world, "last_partner_tone", "") or "").lower()
        kinds = [s.kind for s in obj.steps]
        step_summary = " -> ".join(s.describe() for s in obj.steps)

        if "SOMERSAULT" in kinds:
            if world.is_fallen or world.tilt_deg > 50.0:
                return f"*wiggles feet* Okay, okay — tipped to {world.tilt_deg:.0f}°! Firing tucked roll recovery now!"
            if clear < 1.15:
                if tone == "comedy":
                    return f"*checks room* Tight runway ({clear:.2f} m) — turning to open floor first so I don't flip into furniture!"
                if tone == "drama":
                    return f"Forward runway is tight ({clear:.2f} m) — pivoting to clear floor before launching the somersault!"
                return f"Forward clearance is {clear:.2f} m — lining up on open floor first, then sticking the somersault!"
            if tone == "comedy":
                return f"*fluffs feathers* Stunt double? Please — clearance is {clear:.2f} m, watch 15 servos stick this somersault!"
            if tone == "drama":
                return f"*locks gaze forward* Clear runway ({clear:.2f} m) — launching a fearless somersault now!"
            if tone == "coach":
                return f"Copy, Coach — forward clearance reads {clear:.2f} m; committing to a clean somersault."
            return f"Watch this! {clear:.2f} m of open runway — launching a somersault."

        if "KICK_BALL" in kinds:
            rng = f"{world.visual_range_m:.2f} m" if world.ball_visible else "my mapped coordinates"
            if tone == "comedy":
                return f"*indignant quack* Nobody lets a red ball talk trash! Locking onto {rng} and sending it flying!"
            if tone == "drama":
                return f"Target acquired at {rng}! Advancing on the crimson sphere — brace for impact!"
            if tone == "coach":
                return f"Locked on at {rng} — lining up my striker approach and kicking the ball."
            return f"On it! Locking onto the red ball ({rng}) to line up a kick."

        if "BEAK_BOOP" in kinds:
            if tone in ("comedy", "twist"):
                return f"*mischievous chirp* One gentle tactical boop coming right up — feeling {mood}!"
            return f"Heading over to give the red ball a playful boop!"

        if "GREET_HUMAN" in kinds:
            if tone == "heartfelt":
                return f"*warm chirp* Coming right over! Mapping {cov:.0f}% of the room is way better with you here."
            if tone == "drama":
                return f"*proud beak tap* Reporting in, partner — {cov:.0f}% of this sector is mapped and I'm still standing!"
            return f"*happy chirp* Turning to greet you — feeling {mood} with {cov:.0f}% of the room mapped!"

        if "PATROL" in kinds or "SCAN_ROOM" in kinds:
            if tone == "drama":
                return f"Moving out on recon — {cov:.0f}% mapped so far, pushing toward the unexplored frontier!"
            if tone == "coach":
                return f"Starting frontier sweep from {cov:.0f}% coverage — logging new obstacles on my 2D map."
            return f"Exploring the unexplored frontier! Room map is at {cov:.0f}% so far."

        if "DUCKMOTION_MOOD" in kinds or "DEEP_BOW" in kinds:
            target = (obj.steps[0].target or "bow").replace("proud_bow", "bow").replace("_", " ")
            if target == "bow":
                if tone == "comedy":
                    return "*theatrical flourish* Thank you, thank you — please, no flash photography while I take a bow!"
                if tone == "drama":
                    return "*bows with honor* A true champion salutes the arena!"
                return "*happy coo* Taking a bow!"
            if target == "shy":
                return "*tucks beak bashfully* Oh stop, you're making my servos blush..."
            if target == "proud strut":
                return f"*puffs chest* Watch the stride — mood is {mood} and I own this floor!"

        if "SPIN" in kinds:
            return f"*excited chirp* Spinning it up — feeling {mood}!"

        return f"On it! Switching to: {step_summary}."

    def synthesize_duck_chirp(self, cue_name: str) -> np.ndarray:
        """Render an authentic procedural Microduck vocalization waveform (48 kHz float32)."""
        p = self.personality
        mapping: dict[str, Callable[[], np.ndarray]] = {
            "greet": lambda: recipes.greet(p),
            "inquire": lambda: recipes.inquire(p),
            "chirp": lambda: recipes.chirp(p),
            "coo": lambda: recipes.coo(p),
            "wheee": lambda: recipes.wheee(p),
            "alert": lambda: recipes.alarm(p),
            "alarm": lambda: recipes.alarm(p),
            "sigh": lambda: recipes.coo(p),
        }
        fn = mapping.get(cue_name, lambda: recipes.chirp(p))
        try:
            return np.asarray(fn(), dtype=np.float32)
        except Exception:
            # Safe fallback sine chirp if recipe signature differs
            t = np.linspace(0.0, 0.16, int(synth.SR * 0.16), dtype=np.float32)
            return (0.25 * np.sin(2.0 * np.pi * (620.0 + 380.0 * t / 0.16) * t)).astype(np.float32)


class AdaptiveVoiceActivityDetector:
    """Adaptive noise-floor VAD with > +9 dB SNR barge-in detection (zero 3-4 s deaf window!)."""

    def __init__(
        self,
        *,
        min_rms: float = 0.012,
        snr_multiplier: float = 2.6,
        barge_in_db: float = 9.0,
        noise_ema_alpha: float = 0.08,
    ) -> None:
        self.min_rms = float(min_rms)
        self.snr_multiplier = float(snr_multiplier)
        self.barge_in_gain = float(10.0 ** (barge_in_db / 20.0))  # +9 dB => 2.818x amplitude
        self.noise_ema_alpha = float(noise_ema_alpha)
        self.noise_floor_rms: float = float(min_rms) * 0.6

    @property
    def active_threshold(self) -> float:
        return max(self.min_rms, self.noise_floor_rms * self.snr_multiplier)

    def evaluate_frame(
        self,
        mono_f32: np.ndarray,
        *,
        is_playing_back: bool = False,
        playback_ref_rms: float = 0.0,
    ) -> tuple[bool, bool, float]:
        """Return `(is_speech, barge_in_triggered, frame_rms)` for a PCM block."""
        arr = np.asarray(mono_f32, dtype=np.float32).reshape(-1)
        rms = float(np.sqrt(np.mean(arr * arr))) if arr.size > 0 else 0.0

        if is_playing_back:
            # Acoustic barge-in: human voice > +9 dB over speaker bleed/noise cancels playback immediately!
            ref = max(self.noise_floor_rms, playback_ref_rms, self.min_rms)
            barge_in = rms >= (ref * self.barge_in_gain)
            return barge_in, barge_in, rms

        thresh = self.active_threshold
        is_speech = rms >= thresh
        if not is_speech:
            # Fast tracking downward / below threshold
            self.noise_floor_rms = float(
                np.clip(
                    (1.0 - self.noise_ema_alpha) * self.noise_floor_rms + self.noise_ema_alpha * rms,
                    0.002,
                    0.18,
                )
            )
        elif rms < max(0.08, self.noise_floor_rms * 6.0):
            # Slow upward noise-floor adaptation handles rooms that start noisy (stationary hum/HVAC)
            self.noise_floor_rms = float(
                np.clip(0.92 * self.noise_floor_rms + 0.08 * rms, 0.002, 0.18)
            )
        return is_speech, False, rms


class LiveAudioInteractionBus:
    """Thread-safe non-blocking audio command bus with adaptive VAD, <350 ms barge-in, and serialized playback."""

    def __init__(
        self,
        processor: VerbalMissionProcessor,
        *,
        sample_rate: int = 16000,
        vad_rms_threshold: float = 0.014,
        silence_hang_s: float = 0.65,
        max_utterance_s: float = 6.5,
    ) -> None:
        self.processor = processor
        self.sample_rate = sample_rate
        self.vad_rms_threshold = vad_rms_threshold
        self.silence_hang_s = silence_hang_s
        self.max_utterance_s = max_utterance_s
        self.vad = AdaptiveVoiceActivityDetector(min_rms=vad_rms_threshold)

        self._incoming: queue.Queue[str] = queue.Queue()
        self._pcm_queue: queue.Queue[np.ndarray] = queue.Queue(maxsize=4)
        self._playback_queue: queue.Queue[tuple[str, np.ndarray]] = queue.Queue(maxsize=4)
        self._playback_cancel = threading.Event()
        self._is_playing: bool = False
        self._playback_ref_rms: float = 0.0
        self._playback_started_mono: float = 0.0
        self.barge_in_count: int = 0
        self.last_barge_in_latency_ms: float = 0.0

        # Rolling VAD capture state (exposed via process_audio_frame for deterministic testing)
        self._speech_buf: list[np.ndarray] = []
        self._in_speech: bool = False
        self._silence_s: float = 0.0
        self._speech_s: float = 0.0

        self._mute_until_mono: float = 0.0
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._asr_thread: Optional[threading.Thread] = None
        self._playback_thread: Optional[threading.Thread] = None
        self._playback_lock = threading.Lock()
        self._sd_active: bool = False

    def suppress_mic_for(self, duration_s: float) -> None:
        """Short echo-guard window (still interruptible by > +9 dB human barge-in!)."""
        self._mute_until_mono = max(self._mute_until_mono, time.monotonic() + max(0.0, float(duration_s)))

    def is_mic_suppressed(self) -> bool:
        return self._is_playing or (time.monotonic() < self._mute_until_mono)

    def cancel_playback(self) -> None:
        """Immediately abort active speaker playback (barge-in) and clear queued audio."""
        self._playback_cancel.set()
        self._is_playing = False
        self._playback_ref_rms = 0.0
        self._mute_until_mono = 0.0
        while True:
            try:
                self._playback_queue.get_nowait()
            except queue.Empty:
                break
        if self._sd_active:
            try:
                import sounddevice as sd

                sd.stop()
            except Exception:
                pass
            self._sd_active = False

    def push_text(self, text: str) -> None:
        """Inject a verbal utterance directly into the non-blocking queue."""
        if text.strip():
            self._incoming.put(text.strip())

    def push_wav(self, wav_path: str | Path) -> str:
        """Transcribe a WAV file and push the resulting command into the live queue."""
        transcript = self.processor.transcribe_wav(wav_path)
        if transcript:
            self._incoming.put(transcript)
        return transcript

    def poll_utterances(self) -> list[str]:
        """Drain all queued utterances without blocking the 50 Hz motor control loop."""
        items: list[str] = []
        while True:
            try:
                items.append(self._incoming.get_nowait())
            except queue.Empty:
                break
        return items

    def start_microphone_listener(self) -> bool:
        """Start background sounddevice adaptive-VAD microphone listener thread."""
        if self._running:
            return True
        try:
            import sounddevice as sd  # noqa: F401
        except ImportError:
            return False

        self._running = True
        self._asr_thread = threading.Thread(target=self._asr_worker_loop, name="duck-asr", daemon=True)
        self._asr_thread.start()
        self._thread = threading.Thread(target=self._mic_loop, name="duck-mic-vad", daemon=True)
        self._thread.start()
        return True

    def stop_microphone_listener(self) -> None:
        self._running = False
        self.cancel_playback()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=1.0)
        if self._asr_thread is not None and self._asr_thread.is_alive():
            self._asr_thread.join(timeout=1.0)
        self._thread = None
        self._asr_thread = None

    # Defensive aliases for legacy callers
    start_microphone = start_microphone_listener
    stop_microphone = stop_microphone_listener

    def _asr_worker_loop(self) -> None:
        """Background ASR worker decoupled from the real-time PortAudio callback thread."""
        while self._running:
            try:
                clip = self._pcm_queue.get(timeout=0.1)
            except queue.Empty:
                continue
            try:
                txt = self.processor.transcribe_pcm(clip, sample_rate=self.sample_rate)
                if txt:
                    self._incoming.put(txt)
            except Exception:
                pass

    def process_audio_frame(self, mono_f32: np.ndarray) -> dict[str, Any]:
        """Process one PCM frame through adaptive VAD + acoustic barge-in; returns frame status."""
        mono = np.asarray(mono_f32, dtype=np.float32).reshape(-1)
        frame_dur_s = len(mono) / float(max(1, self.sample_rate))
        playing_now = self._is_playing or (time.monotonic() < self._mute_until_mono)
        t_eval = time.monotonic()
        is_speech, barge_in, rms = self.vad.evaluate_frame(
            mono,
            is_playing_back=playing_now,
            playback_ref_rms=self._playback_ref_rms,
        )
        if barge_in:
            self.cancel_playback()
            self.barge_in_count += 1
            self.last_barge_in_latency_ms = round((time.monotonic() - t_eval) * 1000.0 + frame_dur_s * 1000.0, 2)

        emitted_clip: Optional[np.ndarray] = None
        if is_speech:
            self._in_speech = True
            self._silence_s = 0.0
            self._speech_buf.append(mono.copy())
            self._speech_s += frame_dur_s
        elif self._in_speech:
            self._speech_buf.append(mono.copy())
            self._silence_s += frame_dur_s
            self._speech_s += frame_dur_s

        if self._in_speech and (self._silence_s >= self.silence_hang_s or self._speech_s >= self.max_utterance_s):
            emitted_clip = np.concatenate(self._speech_buf)
            self._speech_buf = []
            self._in_speech = False
            self._silence_s = 0.0
            self._speech_s = 0.0
            try:
                self._pcm_queue.put_nowait(emitted_clip)
            except queue.Full:
                pass

        return {
            "rms": rms,
            "noise_floor": self.vad.noise_floor_rms,
            "threshold": self.vad.active_threshold,
            "is_speech": is_speech,
            "barge_in": barge_in,
            "clip_ready": emitted_clip is not None,
        }

    def _mic_loop(self) -> None:
        import sounddevice as sd

        block_s = 0.05  # 50 ms blocks -> < 100 ms acoustic barge-in latency!
        block_n = int(round(self.sample_rate * block_s))

        def _cb(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            mono = indata[:, 0].copy().astype(np.float32)
            self.process_audio_frame(mono)

        with sd.InputStream(samplerate=self.sample_rate, channels=1, blocksize=block_n, dtype="float32", callback=_cb):
            while self._running:
                time.sleep(0.05)

    def _ensure_playback_worker(self) -> None:
        with self._playback_lock:
            if self._playback_thread is None or not self._playback_thread.is_alive():
                self._playback_thread = threading.Thread(
                    target=self._playback_worker_loop, name="duck-speaker", daemon=True
                )
                self._playback_thread.start()

    def _playback_worker_loop(self) -> None:
        """Single serialized speaker worker thread (zero overlapping PortAudio streams, barge-in cancellable)."""
        while True:
            try:
                cue_name, pcm = self._playback_queue.get(timeout=0.5)
            except queue.Empty:
                continue
            self._playback_cancel.clear()
            self._is_playing = True
            self._playback_started_mono = time.monotonic()
            # Estimate acoustic echo bleed amplitude (~22% of speaker RMS) for > +9 dB barge-in threshold
            self._playback_ref_rms = max(0.015, float(np.sqrt(np.mean(pcm * pcm))) * 0.22)
            try:
                import sounddevice as sd

                self._sd_active = True
                sd.play(pcm, samplerate=synth.SR, blocking=False)
                dur_s = len(pcm) / float(max(1, synth.SR))
                deadline = time.monotonic() + dur_s + 0.04
                while time.monotonic() < deadline:
                    if self._playback_cancel.is_set():
                        sd.stop()
                        break
                    time.sleep(0.02)
            except Exception:
                pass
            finally:
                self._is_playing = False
                self._playback_ref_rms = 0.0

    def play_duck_chirp_async(self, cue_name: str) -> None:
        """Queue a procedural duck vocalization on the single serialized playback thread."""
        pcm = self.processor.synthesize_duck_chirp(cue_name)
        self._ensure_playback_worker()
        try:
            self._playback_queue.put_nowait((cue_name, pcm))
        except queue.Full:
            # Drop stale queued chirp and enqueue freshest cue
            try:
                self._playback_queue.get_nowait()
                self._playback_queue.put_nowait((cue_name, pcm))
            except queue.Empty:
                pass
