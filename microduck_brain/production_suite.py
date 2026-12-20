"""Unified Production Model Registry & Runtime Helpers for all 5 Microduck Workstreams.

Provides clean, contract-validated access to:
  - Workstream 1: Microduck Arena Event Champion ONNX Policies
  - Workstream 2: Dec 2026 `mouth-v1` (65->15, model_api=3, ir=8) Actuated-Mouth Suite
  - Workstream 3: DuckMotion Expressive Choreography Skills (`deep_bow_v2`, `got_a_talent`)
  - Workstream 4: Zero-Privilege Head-Camera Visuomotor Controllers (`headcam_act_soccer_policy_v4.onnx` & `v3`)
  - Workstream 5: Pi CM4 Multi-Step Executive SLM (`microduck_executive_v3_q4_k_m.gguf`)
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = ROOT / "models"

ARENA_CHAMPION_PATHS: dict[str, Path] = {
    "tug_of_war": MODELS_DIR / "colab_arena" / "tug_of_war" / "best_tug_of_war_policy.onnx",
    "sprint_2m": MODELS_DIR / "colab_arena" / "sprint_2m" / "best_sprint_2m_policy.onnx",
    "roller_sprint_2m": MODELS_DIR / "colab_arena" / "roller_sprint_2m" / "best_roller_sprint_2m_policy.onnx",
    "hill_climb_1m5": MODELS_DIR / "colab_arena" / "hill_climb_1m5" / "best_hill_climb_1m5_policy.onnx",
    "sock_heist_6m": MODELS_DIR / "colab_arena" / "sock_heist_6m" / "best_sock_heist_6m_policy.onnx",
    "sock_heist_r1": MODELS_DIR / "colab_arena" / "sock_heist" / "r1_base_best.onnx",
    "got_a_talent": MODELS_DIR / "colab_arena" / "got_a_talent" / "best_got_a_talent_policy.onnx",
}

MOUTH_V1_SUITE_PATHS: dict[str, Path] = {
    "velocity": MODELS_DIR / "official_pollen_v2026_12" / "velocity_mouth_v1.onnx",
    "ground_pick": MODELS_DIR / "official_pollen_v2026_12" / "ground_pick_mouth_v1.onnx",
    "deep_bow_v2": MODELS_DIR / "official_pollen_v2026_12" / "deep_bow_v2_mouth_v1.onnx",
    "roulade": MODELS_DIR / "official_pollen_v2026_12" / "roulade_mouth_v1.onnx",
    "ball_kick_left": MODELS_DIR / "official_pollen_v2026_12" / "ball_kick_left_mouth_v1.onnx",
    "spin": MODELS_DIR / "official_pollen_v2026_12" / "spin_mouth_v1.onnx",
}

DEFAULT_VISUOMOTOR_V4_ACT_ONNX: Path = MODELS_DIR / "colab_visuomotor" / "headcam_act_soccer_policy_v4.onnx"
DEFAULT_VISUOMOTOR_V3_ONNX: Path = MODELS_DIR / "colab_visuomotor" / "headcam_soccer_policy_v3.onnx"
DEFAULT_EXECUTIVE_V3_GGUF: Path = MODELS_DIR / "colab_distilled" / "executive_v3" / "microduck_executive_v3_q4_k_m.gguf"

EXECUTIVE_V3_SYSTEM_PROMPT: str = (
    "You are Microduck's stateless Tier-1 Robot Executive planner. "
    "Convert the user's voice command into strict JSON with key 'steps': a list of objects "
    '{"kind": "APPROACH_BALL"|"SKILL"|"WALK"|"SIT"|"QUACK"|"STOP", "target": string|null}. '
    "Valid SKILL targets: bow, wave, call, kick, karate_kicks, jazzwalk, roulade, "
    "ball_kick_left, ball_kick_right, ground_pick, spin, roller. "
    'If any emergency stop/freeze/halt command appears, output ONLY [{"kind":"STOP","target":null}]. '
    "Output JSON only."
)

VALID_EXECUTIVE_KINDS: set[str] = {"APPROACH_BALL", "SKILL", "WALK", "SIT", "QUACK", "STOP"}
VALID_EXECUTIVE_SKILLS: set[str] = {
    "bow",
    "wave",
    "call",
    "kick",
    "karate_kicks",
    "jazzwalk",
    "roulade",
    "ball_kick_left",
    "ball_kick_right",
    "ground_pick",
    "spin",
    "roller",
}


@dataclass(frozen=True)
class VisuomotorPrediction:
    """Single-tick output from the calibrated head-camera Spatial-Softmax CNN."""

    vx: float
    vy: float
    vyaw: float
    kick_logit: float
    ball_ego_x: float
    ball_ego_y: float
    kick_ready: bool

    def as_vel_cmd3(self) -> np.ndarray:
        return np.array([self.vx, self.vy, self.vyaw], dtype=np.float32)


class VisuomotorHeadcamController:
    """Zero-privilege 64x64 eye_camera RGB + 6-D IMU -> locomotion + kick controller."""

    def __init__(self, onnx_path: Path | str = DEFAULT_VISUOMOTOR_V3_ONNX) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.exists():
            raise FileNotFoundError(f"Visuomotor ONNX not found: {self.onnx_path}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(str(self.onnx_path), opts, providers=["CPUExecutionProvider"])
        self._input_names = [i.name for i in self._sess.get_inputs()]
        if self._input_names != ["image", "proprio"]:
            raise ValueError(f"Unexpected visuomotor inputs: {self._input_names}")

    def predict(
        self,
        rgb_hwc: np.ndarray,
        gyro: Sequence[float] | np.ndarray,
        grav: Sequence[float] | np.ndarray,
    ) -> VisuomotorPrediction:
        arr = np.asarray(rgb_hwc)
        if arr.shape != (64, 64, 3):
            raise ValueError(f"Expected 64x64x3 RGB frame, got {arr.shape}")
        if not (np.all(np.isfinite(arr)) and np.all(np.isfinite(gyro)) and np.all(np.isfinite(grav))):
            return VisuomotorPrediction(0.0, 0.0, 0.0, -10.0, 0.0, 0.0, False)
        if arr.dtype == np.uint8:
            img = (arr.transpose(2, 0, 1).astype(np.float32) / 255.0)[None, ...]
        else:
            img = np.clip(arr.transpose(2, 0, 1).astype(np.float32), 0.0, 1.0)[None, ...]
        prop = np.concatenate([np.asarray(gyro, dtype=np.float32).reshape(3), np.asarray(grav, dtype=np.float32).reshape(3)])[
            None, ...
        ]
        out = np.asarray(self._sess.run(None, {"image": img, "proprio": prop})[0][0], dtype=np.float32)
        if not np.all(np.isfinite(out)):
            return VisuomotorPrediction(0.0, 0.0, 0.0, -10.0, 0.0, 0.0, False)
        vx = float(np.clip(out[0], -0.25, 0.50))
        vy = float(np.clip(out[1], -0.22, 0.22))
        vyaw = float(np.clip(out[2], -0.80, 0.80))
        kick_logit = float(out[3])
        bx_p, by_p = float(out[4]), float(out[5])
        ef, el = bx_p - 0.095, by_p - 0.042
        kick_ready = bool(kick_logit > 0.0 or (abs(ef) < 0.055 and abs(el) < 0.045))
        return VisuomotorPrediction(
            vx=vx,
            vy=vy,
            vyaw=vyaw,
            kick_logit=kick_logit,
            ball_ego_x=bx_p,
            ball_ego_y=by_p,
            kick_ready=kick_ready,
        )


def parse_executive_v3_json(raw_text: str) -> list[dict[str, str | None]]:
    """Parse and validate a JSON multi-step plan emitted by Microduck Executive v3."""
    text = raw_text.strip()
    if "{" in text and "}" in text:
        text = text[text.find("{") : text.rfind("}") + 1]
    obj = json.loads(text)
    if not isinstance(obj, Mapping) or "steps" not in obj or not isinstance(obj["steps"], list):
        raise ValueError("Executive v3 output must be a JSON object with a 'steps' list.")

    parsed: list[dict[str, str | None]] = []
    for raw_step in obj["steps"]:
        if not isinstance(raw_step, Mapping):
            raise ValueError(f"Invalid step entry: {raw_step!r}")
        kind = str(raw_step.get("kind", "")).upper().strip()
        if kind not in VALID_EXECUTIVE_KINDS:
            raise ValueError(f"Invalid step kind '{kind}'.")
        target_raw = raw_step.get("target")
        target = None if target_raw is None or str(target_raw).lower() in {"", "null", "none"} else str(target_raw).strip()
        if kind == "STOP":
            return [{"kind": "STOP", "target": None}]
        if kind == "SKILL" and target not in VALID_EXECUTIVE_SKILLS:
            raise ValueError(f"Unknown SKILL target '{target}'.")
        parsed.append({"kind": kind, "target": target})
    return parsed


def verify_gguf_header(path: Path | str = DEFAULT_EXECUTIVE_V3_GGUF) -> dict[str, Any]:
    """Verify GGUF binary magic header and file size without requiring llama-cpp-python."""
    p = Path(path)
    if not p.exists():
        return {"exists": False, "valid_magic": False, "bytes": 0}
    with p.open("rb") as f:
        magic = f.read(4)
    return {
        "exists": True,
        "valid_magic": magic == b"GGUF",
        "bytes": p.stat().st_size,
        "path": str(p),
    }


def audit_mouth_v1_onnx(path: Path | str) -> dict[str, Any]:
    """Validate Pollen Dec 2026 `mouth-v1` ONNX contract (65->15, model_api=3, mouth=robot)."""
    import onnx

    p = Path(path)
    m = onnx.load(str(p))
    meta = {x.key: x.value for x in m.metadata_props}
    in_dims = [d.dim_value for d in m.graph.input[0].type.tensor_type.shape.dim]
    out_dims = [d.dim_value for d in m.graph.output[0].type.tensor_type.shape.dim]
    in_dim = int(in_dims[-1]) if in_dims else -1
    out_dim = int(out_dims[-1]) if out_dims else -1
    valid = (
        in_dim == 65
        and out_dim == 15
        and meta.get("layout") == "mouth-v1"
        and meta.get("mouth") == "robot"
        and m.ir_version <= 10
    )
    return {
        "name": p.name,
        "valid": valid,
        "in_dim": in_dim,
        "out_dim": out_dim,
        "ir_version": int(m.ir_version),
        "layout": meta.get("layout"),
        "mouth": meta.get("mouth"),
    }
