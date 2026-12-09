"""
Stateless intent parser for Tier 1.
Extracts structured action goals from natural language input.
Context is dropped immediately after extraction.

Supports:
  - Deterministic offline fallback (`parse_intent_fallback`)
  - Distilled CM4-ready GGUF model (`IntentParser.from_gguf` / `LlamaCppIntentModel`)
  - Any callable or HuggingFace-style `.generate()` model (`parse_voice_command_stateless`)
"""

from __future__ import annotations

import json
import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, Optional

ActionType = Literal["FETCH", "FOLLOW", "GO_TO", "STOP", "PATROL", "SIT", "QUACK", "SKILL"]
UrgencyType = Literal["LOW", "MEDIUM", "HIGH"]

VALID_ACTIONS: set[str] = {"FETCH", "FOLLOW", "GO_TO", "STOP", "PATROL", "SIT", "QUACK", "SKILL"}
VALID_URGENCIES: set[str] = {"LOW", "MEDIUM", "HIGH"}

SKILL_ALIASES: dict[str, str] = {
    "bow": "bow",
    "take a bow": "bow",
    "kick": "kick",
    "wave": "wave",
    "byebye": "byebye",
    "bye-bye": "byebye",
    "bye bye": "byebye",
    "call": "call",
    "karate": "karate_kicks",
    "karate kicks": "karate_kicks",
    "jazzwalk": "jazzwalk",
    "jazz walk": "jazzwalk",
    "ground pick": "ground_pick",
    "pickup": "ground_pick",
    "roulade": "roulade",
    "somersault": "roulade",
    "forward somersault": "roulade",
    "kick the soccer ball": "ball_kick_left",
    "ball kick": "ball_kick_left",
    "beckon": "call",
}

TARGET_SYNONYMS: dict[str, str] = {
    "dry erase pen": "marker",
    "dry-erase pen": "marker",
    "dry erase marker": "marker",
    "whiteboard marker": "marker",
    "whiteboard pen": "marker",
    "charging pad": "dock",
    "charging station": "dock",
    "charger": "dock",
    "base station": "dock",
    "acrylic tray": "container",
    "clear tray": "container",
    "tray": "container",
    "clear container": "container",
    "acrylic container": "container",
    "me": "person",
    "owner": "person",
    "human": "person",
    "user": "person",
}

_REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INTENT_GGUF_PATH: Path = (
    _REPO_ROOT / "models" / "colab_distilled" / "distiller_v2" / "microduck_intent_qwen3_0.6b_q4_k_m.gguf"
)


@dataclass(frozen=True)
class ParsedIntent:
    action: ActionType
    target: Optional[str] = None
    urgency: UrgencyType = "MEDIUM"

    def to_dict(self) -> dict[str, Any]:
        return {
            "action": self.action,
            "target": self.target,
            "urgency": self.urgency,
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ParsedIntent:
        action = str(data.get("action", "")).upper().strip()
        if action not in VALID_ACTIONS:
            raise ValueError(f"Invalid action '{action}'. Must be one of {VALID_ACTIONS}")

        urgency = str(data.get("urgency", "MEDIUM")).upper().strip()
        if urgency not in VALID_URGENCIES:
            urgency = "MEDIUM"

        target = data.get("target")
        if target is not None:
            target = str(target).strip()
            if not target or target.lower() in {"null", "none"}:
                target = None
            else:
                low = target.lower()
                if action == "SKILL" and low in SKILL_ALIASES:
                    target = SKILL_ALIASES[low]
                elif low in TARGET_SYNONYMS:
                    target = TARGET_SYNONYMS[low]

        return cls(action=action, target=target, urgency=urgency)  # type: ignore[arg-type]


def build_intent_prompt(raw_audio_text: str) -> str:
    """Build the exact stateless prompt used by the distilled Qwen3-0.6B student."""
    return (
        "Extract structured intent from command: '" + raw_audio_text + "'\n"
        "Output JSON only adhering to schema: "
        '{"action": "FETCH"|"FOLLOW"|"GO_TO"|"STOP"|"PATROL"|"SIT"|"QUACK"|"SKILL", '
        '"target": string|null, "urgency": "LOW"|"MEDIUM"|"HIGH"}\nJSON:\n'
    )


def parse_intent_fallback(text: str) -> ParsedIntent:
    """
    Deterministic rule-based extractor used when running offline or testing.
    """
    lower = text.lower().strip()

    # Emergency stop check (highest priority)
    if re.search(r"\b(stop|halt|freeze)\b", lower):
        return ParsedIntent(action="STOP", urgency="HIGH")

    # Vocalization check
    if re.search(r"\b(quack|chirp|speak)\b", lower):
        return ParsedIntent(action="QUACK", target="quack", urgency="LOW")

    # Expressive / episodic motor skills
    for phrase, canonical in sorted(SKILL_ALIASES.items(), key=lambda kv: -len(kv[0])):
        if re.search(rf"\b{re.escape(phrase)}\b", lower):
            return ParsedIntent(action="SKILL", target=canonical, urgency="MEDIUM")

    if "fetch" in lower or "bring" in lower or "get" in lower:
        # Extract target object
        match = re.search(r"\b(ball|marker|stick|toy|bone|object)\b", lower)
        target = match.group(1) if match else "ball"
        urgency = "HIGH" if "quick" in lower or "fast" in lower else "MEDIUM"
        return ParsedIntent(action="FETCH", target=target, urgency=urgency)

    if "follow" in lower or "come" in lower:
        urgency = "HIGH" if "hurry" in lower else "MEDIUM"
        return ParsedIntent(action="FOLLOW", target="person", urgency=urgency)

    if "sit" in lower or "rest" in lower:
        return ParsedIntent(action="SIT", urgency="LOW")

    if "patrol" in lower or "guard" in lower:
        return ParsedIntent(action="PATROL", urgency="LOW")

    if re.search(r"\b(?:go|walk|head) to\b", lower) or "navigate" in lower:
        match = re.search(r"\b(?:go|walk|head) to (?:the )?([a-zA-Z0-9_-]+)", lower)
        target = match.group(1) if match else "dock"
        return ParsedIntent(action="GO_TO", target=target, urgency="MEDIUM")

    # Default conservative intent
    return ParsedIntent(action="STOP", urgency="MEDIUM")


def _extract_json_object(raw_output: str) -> dict[str, Any]:
    """Extract and parse the first JSON object from a model generation string."""
    raw = raw_output.strip()
    start = raw.find("{")
    if start < 0:
        raise ValueError("No JSON object found in model output")
    end = raw.find("}", start)
    if end <= start:
        end = raw.rfind("}")
    if end <= start:
        raise ValueError("No JSON object found in model output")
    parsed = json.loads(raw[start : end + 1])
    if not isinstance(parsed, dict):
        raise ValueError("Decoded JSON payload must be an object")
    return parsed


class LlamaCppIntentModel:
    """Stateless one-shot GGUF wrapper for Raspberry Pi CM4 / desktop CPU inference.

    Uses ``llama-cpp-python`` with ``temperature=0.0`` and a tiny 256-token context so
    each voice command parses in a single call with zero persistent KV-cache growth.
    """

    def __init__(
        self,
        model_path: str | Path,
        *,
        n_ctx: int = 256,
        n_threads: int = 4,
        n_gpu_layers: int = 0,
        max_tokens: int = 48,
    ) -> None:
        self.model_path = Path(model_path).expanduser().resolve()
        if not self.model_path.is_file():
            raise FileNotFoundError(f"Intent GGUF model not found: {self.model_path}")
        try:
            from llama_cpp import Llama  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "llama-cpp-python is required for GGUF intent inference. "
                "Install with: pip install llama-cpp-python"
            ) from exc

        self.max_tokens = max_tokens
        self._llm = Llama(
            model_path=str(self.model_path),
            n_ctx=n_ctx,
            n_threads=n_threads,
            n_gpu_layers=n_gpu_layers,
            verbose=False,
        )

    def __call__(self, prompt: str) -> str:
        out = self._llm(
            prompt,
            max_tokens=self.max_tokens,
            temperature=0.0,
            stop=["\n", "<|im_end|>", "<|endoftext|>"],
        )
        return str(out["choices"][0]["text"])


def parse_voice_command_stateless(
    model: Any,
    tokenizer: Any,
    raw_audio_text: str,
) -> ParsedIntent:
    """
    One-shot execution: Input string -> Typed Intent.
    If model is provided, invokes it statelessly (callable or `.generate()` with tokenizer)
    and validates the JSON output. Falls back cleanly to deterministic parsing if no model
    is supplied or if generation/validation fails.
    """
    if model is None:
        return parse_intent_fallback(raw_audio_text)

    prompt = build_intent_prompt(raw_audio_text)

    try:
        if hasattr(model, "generate"):
            if tokenizer is None:
                raw_out = model.generate(prompt)
            else:
                encoded = tokenizer(prompt)
                if isinstance(encoded, dict):
                    generated = model.generate(**encoded)
                else:
                    generated = model.generate(encoded)
                if hasattr(tokenizer, "decode") and not isinstance(generated, str):
                    tokens = generated[0] if isinstance(generated, (list, tuple)) else generated
                    raw_out = tokenizer.decode(tokens)
                else:
                    raw_out = generated
        elif callable(model):
            raw_out = model(prompt)
        else:
            return parse_intent_fallback(raw_audio_text)

        if isinstance(raw_out, dict):
            data = raw_out
        elif isinstance(raw_out, str):
            data = _extract_json_object(raw_out)
        else:
            return parse_intent_fallback(raw_audio_text)

        return ParsedIntent.from_dict(data)
    except Exception:
        return parse_intent_fallback(raw_audio_text)


class IntentParser:
    """Convenience wrapper for extracting structured intents."""

    def __init__(self, model: Any = None, tokenizer: Any = None) -> None:
        self.model = model
        self.tokenizer = tokenizer

    @classmethod
    def from_gguf(
        cls,
        model_path: str | Path | None = None,
        *,
        n_threads: int = 4,
        n_gpu_layers: int = 0,
        allow_fallback: bool = True,
    ) -> IntentParser:
        """Load the distilled CM4 GGUF intent model, optionally falling back to rules.

        Resolution order for ``model_path``:
          1. Explicit ``model_path`` argument
          2. ``MICRODUCK_INTENT_GGUF`` environment variable
          3. ``DEFAULT_INTENT_GGUF_PATH`` (``models/colab_distilled/distiller_v2/microduck_intent_qwen3_0.6b_q4_k_m.gguf``)
        """
        resolved = Path(
            model_path
            or os.environ.get("MICRODUCK_INTENT_GGUF", "")
            or DEFAULT_INTENT_GGUF_PATH
        )
        try:
            model = LlamaCppIntentModel(
                resolved,
                n_threads=n_threads,
                n_gpu_layers=n_gpu_layers,
            )
            return cls(model=model)
        except (FileNotFoundError, ImportError):
            if not allow_fallback:
                raise
            return cls(model=None)

    def parse(self, text: str) -> dict[str, Any]:
        """Extracts intent and returns a dictionary with intent, target, and urgency."""
        parsed = parse_voice_command_stateless(self.model, self.tokenizer, text)
        return {
            "intent": parsed.action,
            "target": parsed.target,
            "urgency": parsed.urgency,
        }
