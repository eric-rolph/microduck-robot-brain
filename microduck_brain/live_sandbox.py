"""Microduck Interactive Studio (50 Hz MuJoCo + Duck Brain v2 + Prompt-to-Duck + .bvh/.mp4 Drop + MP4 Recording).

Runs a real-time 50 Hz MuJoCo workshop arena with three interactive modes inside one studio:
  1. Duck Brain v2 Autonomy: real `head_camera_detector_sim2real_s.onnx` + pure-RGB ball detection,
     `microduck_executive_v3_q4_k_m.gguf` (optional `llama_cpp` with deterministic fallback),
     8x8 raycast ToF, voice/text missions, red ball, 6-block tower, and push disturbances.
  2. Live Prompt-to-Duck Choreography: type any natural-language sequence and stream unseen
     3-dataset mocap clips live at 50 Hz on `v4_pi_fast` (521 KiB), `v5_expressive`, or `v4_mouth_v1`.
  3. Drag-and-Drop `.bvh` / `.npz` / `.mp4` Playback + 1-Click MP4 Recording: drop any motion file
     into the browser to retarget & play live on Microduck, frame with studio camera presets, and
     record/download H.264 `+faststart` MP4 clips directly from the browser.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import re
import subprocess
import tempfile
import threading
import time
from typing import Any, Optional

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from .ai_human_partner import AIHumanScenePartner
from .autonomous_runtime import AutonomousMicroduckRuntime, DT_CTRL, RobotObservation, WORLD_DOWN
from .prompt_to_duck import plan_choreography_from_prompt, stitch_clips_smoothly
from .universal_duckmotion_player import (
    DEFAULT_HELD_OUT_5K_BANK,
    DEFAULT_UNIVERSAL_V4_ONNX,
    DEFAULT_UNIVERSAL_V4_PI_ONNX,
    DEFAULT_UNIVERSAL_V5_ONNX,
    MotionBankIndex,
    MotionClipTrajectory,
    UniversalDuckMotionPlayer,
)
from .video2duck_cli import Video2DuckError, load_input_clip
from .vision.head_camera import HeadCameraOnnxDetector

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SIM2REAL_VISION_ONNX = (
    ROOT / "models" / "colab_distilled" / "sim2real_vision_act" / "head_camera_detector_sim2real_s.onnx"
)
DEFAULT_EXECUTIVE_GGUF = (
    ROOT / "models" / "colab_distilled" / "executive_v3" / "microduck_executive_v3_q4_k_m.gguf"
)
ROBOT_V2026_XML = ROOT / "microduck_brain" / "sim" / "mjcf" / "v2026_12" / "robot_allcollisions.xml"
RECORDINGS_DIR = ROOT / "output" / "studio_recordings"
EXPRESSIVE_HELD_OUT_BANK = ROOT / "models" / "universal_duckmotion" / "v5_expressive" / "expressive_bank_held_out.npz"
TRAIN_BANK_PATH = ROOT / "data" / "universal_duckmotion" / "universal_mocap_train.npz"
MAX_STUDIO_CTRL_SLEW_RAD = 0.24  # ~13.7 deg/tick smooth hardware-safe slew cap

STUDIO_POLICIES: dict[str, tuple[str, Path]] = {
    "v4_pi_fast": ("v4_pi_fast (521 KiB · 41 kHz)", DEFAULT_UNIVERSAL_V4_PI_ONNX),
    "v5_expressive": ("v5_expressive (126-D · Contact-Aware)", DEFAULT_UNIVERSAL_V5_ONNX),
    "v4_mouth_v1": ("v4_mouth_v1 (124-D · Teacher)", DEFAULT_UNIVERSAL_V4_ONNX),
}

EXECUTIVE_SYSTEM_PROMPT = (
    "You are Microduck's stateless Tier-1 Robot Executive planner. "
    "Convert the user's voice command into strict JSON with key 'steps': a list of objects "
    "{\"kind\": \"APPROACH_BALL\"|\"SKILL\"|\"WALK\"|\"SIT\"|\"QUACK\"|\"STOP\", \"target\": string|null}. "
    "Valid SKILL targets: bow, wave, call, kick, karate_kicks, jazzwalk, roulade, "
    "ball_kick_left, ball_kick_right, ground_pick, spin, roller. "
    "If any emergency stop/freeze/halt command appears, output ONLY [{\"kind\":\"STOP\",\"target\":null}]. "
    "Output JSON only."
)

BALL_RADIUS_M = 0.042
TOWER_X = 0.92
TOWER_Y = 0.0
BLOCK_HALF = (0.028, 0.028, 0.028)
TOWER_LAYOUT: tuple[tuple[str, tuple[float, float, float], tuple[float, float, float, float]], ...] = (
    ("blk_0", (TOWER_X, TOWER_Y - 0.062, 0.028), (0.86, 0.42, 0.24, 1.0)),
    ("blk_1", (TOWER_X, TOWER_Y, 0.028), (0.28, 0.56, 0.78, 1.0)),
    ("blk_2", (TOWER_X, TOWER_Y + 0.062, 0.028), (0.91, 0.68, 0.20, 1.0)),
    ("blk_3", (TOWER_X, TOWER_Y - 0.031, 0.084), (0.30, 0.67, 0.46, 1.0)),
    ("blk_4", (TOWER_X, TOWER_Y + 0.031, 0.084), (0.82, 0.30, 0.34, 1.0)),
    ("blk_5", (TOWER_X, TOWER_Y, 0.140), (0.95, 0.76, 0.24, 1.0)),
)

STUDIO_ENVIRONMENTS: dict[str, dict[str, Any]] = {
    "workshop": {
        "label": "Sunlit Workshop",
        "subtitle": "Classic ball & 6-block tower",
        "floor_rgb1": [0.80, 0.72, 0.60],
        "floor_rgb2": [0.74, 0.66, 0.54],
        "wall_rgba": [0.68, 0.58, 0.46, 1.0],
        "ball_xy": (0.46, 0.04),
        "tower_xy": (0.92, 0.0),
    },
    "slalom": {
        "label": "Slalom & Ramp",
        "subtitle": "Agility pylons, arch & low deck",
        "floor_rgb1": [0.76, 0.79, 0.82],
        "floor_rgb2": [0.69, 0.72, 0.76],
        "wall_rgba": [0.44, 0.50, 0.56, 1.0],
        "ball_xy": (0.44, -0.18),
        "tower_xy": (1.06, 0.28),
    },
    "living_room": {
        "label": "Living Room",
        "subtitle": "Coffee table, sofa & toy clutter",
        "floor_rgb1": [0.74, 0.61, 0.46],
        "floor_rgb2": [0.68, 0.55, 0.41],
        "wall_rgba": [0.85, 0.82, 0.76, 1.0],
        "ball_xy": (0.44, 0.20),
        "tower_xy": (0.96, -0.32),
    },
    "soccer_pitch": {
        "label": "Soccer Pitch",
        "subtitle": "Goalposts, cones & striker lane",
        "floor_rgb1": [0.27, 0.56, 0.30],
        "floor_rgb2": [0.23, 0.50, 0.26],
        "wall_rgba": [0.90, 0.91, 0.92, 1.0],
        "ball_xy": (0.46, 0.02),
        "tower_xy": (1.12, 0.0),
    },
}

MAX_RECORDING_FRAMES = 1500  # 60 s @ 25 FPS


@dataclass
class VisionSummary:
    """Output of one pure-RGB Eye Cam perception pass."""

    ball_visible: bool = False
    ball_bearing_rad: float = 0.0
    ball_range_m: float = 9.9
    ball_bbox: Optional[tuple[int, int, int, int]] = None
    onnx_detections: list[dict[str, Any]] = field(default_factory=list)
    inference_ms: float = 0.0
    backend: str = "rgb+onnx"


@dataclass
class ActiveMotionPlayback:
    """Active live Universal DuckMotion playback state inside the 50 Hz physics loop."""

    label: str
    policy_key: str
    clip: MotionClipTrajectory
    segments: list[dict[str, Any]] = field(default_factory=list)
    frame_idx: int = 0
    rmse_sum: float = 0.0
    rmse_count: int = 0
    blend_from_tgt: Optional[np.ndarray] = None
    blend_rem: int = 0
    blend_total: int = 10


class ExecutiveV3Bridge:
    """Loads `microduck_executive_v3_q4_k_m.gguf` via optional `llama_cpp`, with deterministic fallback."""

    def __init__(self, gguf_path: Path = DEFAULT_EXECUTIVE_GGUF, *, enable_gguf: bool = True) -> None:
        self.gguf_path = Path(gguf_path)
        self.backend = "deterministic_v2"
        self.last_latency_ms = 0.0
        self.last_plan_json: Optional[dict[str, Any]] = None
        self._llm: Any = None

        if enable_gguf and self.gguf_path.is_file():
            try:
                from llama_cpp import Llama  # type: ignore[import-not-found]

                self._llm = Llama(
                    model_path=str(self.gguf_path),
                    n_ctx=512,
                    n_threads=4,
                    verbose=False,
                )
                self.backend = "executive_v3_gguf"
            except Exception:
                self._llm = None
                self.backend = "deterministic_v2"

    def route_command(self, text: str) -> tuple[str, Optional[dict[str, Any]]]:
        """Optionally run Executive v3 GGUF JSON planner and return normalized command text + parsed plan."""
        t0 = time.perf_counter()
        if self._llm is None:
            self.last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            self.last_plan_json = None
            return text, None

        try:
            resp = self._llm.create_chat_completion(
                messages=[
                    {"role": "system", "content": EXECUTIVE_SYSTEM_PROMPT},
                    {"role": "user", "content": text},
                ],
                temperature=0.0,
                max_tokens=128,
            )
            raw = resp["choices"][0]["message"]["content"].strip()
            plan = json.loads(raw)
            self.last_plan_json = plan
            self.last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
            steps = plan.get("steps") or []
            if steps:
                first = steps[0]
                kind = str(first.get("kind", "")).upper()
                target = str(first.get("target") or "").lower()
                if kind == "STOP":
                    return "stop", plan
                if kind == "SKILL" and target == "roulade":
                    return "do a somersault", plan
                if kind == "SKILL" and target == "bow":
                    return "take a bow", plan
                if kind == "SKILL" and target in ("ball_kick_left", "ball_kick_right"):
                    return "kick the ball", plan
        except Exception:
            self.last_plan_json = None
        self.last_latency_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return text, self.last_plan_json


class Sim2RealVisionBridge:
    """Pure-RGB Eye Cam detector running `head_camera_detector_sim2real_s.onnx` + red-ball localization."""

    def __init__(
        self,
        onnx_path: Path = DEFAULT_SIM2REAL_VISION_ONNX,
        *,
        enable_onnx: bool = True,
        fovy_deg: float = 76.0,
    ) -> None:
        self.onnx_path = Path(onnx_path)
        self.fovy_deg = float(fovy_deg)
        self._detector: Optional[HeadCameraOnnxDetector] = None
        self.backend = "rgb_ball_only"
        if enable_onnx and self.onnx_path.is_file():
            try:
                self._detector = HeadCameraOnnxDetector(self.onnx_path, conf_threshold=0.30)
                self.backend = "sim2real_yolo11s_onnx+rgb"
            except Exception:
                self._detector = None

    def analyze(self, rgb: np.ndarray) -> VisionSummary:
        """Analyze one Eye Cam RGB frame purely from pixels."""
        t0 = time.perf_counter()
        h, w = rgb.shape[:2]
        out = VisionSummary(backend=self.backend)

        if self._detector is not None:
            try:
                dets = self._detector.detect(rgb)
                names = dets.data.get("class_name", []) if isinstance(dets.data, dict) else []
                # Exact class names from head_camera_detector_sim2real_s.onnx metadata
                onnx_label_map = {"cls_0": "marker", "cls_1": "obstacle_box", "cls_2": "container"}
                for i in range(len(dets)):
                    x1, y1, x2, y2 = [int(round(v)) for v in dets.xyxy[i]]
                    bw, bh = max(1, x2 - x1), max(1, y2 - y1)
                    if max(bw / bh, bh / bw) > 3.2:
                        continue
                    conf = float(dets.confidence[i]) if dets.confidence is not None else 0.0
                    if conf < 0.42:
                        continue
                    raw_name = str(names[i]) if i < len(names) else f"cls_{int(dets.class_id[i])}"
                    cname = onnx_label_map.get(raw_name, raw_name)
                    out.onnx_detections.append({
                        "label": cname,
                        "conf": round(conf, 3),
                        "bbox": [x1, y1, x2, y2],
                    })
            except Exception:
                pass

        # Pure-RGB connected-component red-ball detector (separates red sphere cleanly from red blocks!)
        from scipy import ndimage

        r = rgb[:, :, 0].astype(np.float32)
        g = rgb[:, :, 1].astype(np.float32)
        b = rgb[:, :, 2].astype(np.float32)
        mask = (r > 140.0) & ((r - g) > 72.0) & ((r - b) > 72.0) & (g < 108.0)
        labeled, n_blobs = ndimage.label(mask)
        best_blob: Optional[tuple[float, int, int, int, int, float]] = None
        for blob_id in range(1, n_blobs + 1):
            ys, xs = np.nonzero(labeled == blob_id)
            area = int(xs.size)
            if area < 18:
                continue
            x1, x2 = int(xs.min()), int(xs.max())
            y1, y2 = int(ys.min()), int(ys.max())
            bw, bh = max(1.0, float(x2 - x1 + 1)), max(1.0, float(y2 - y1 + 1))
            aspect = bw / bh
            fill = float(area) / (bw * bh)
            diam_px = max(bw, bh, 6.0)
            if 0.55 <= aspect <= 1.75 and fill >= 0.42 and diam_px <= 0.48 * h:
                # Prefer circular high-fill spheres closest to camera (larger area * circularity)
                score = float(area) * (1.0 - abs(1.0 - aspect) * 0.4) * (1.0 - abs(0.78 - fill) * 0.5)
                if best_blob is None or score > best_blob[0]:
                    best_blob = (score, x1, y1, x2, y2, float(xs.mean()))

        if best_blob is not None:
            _, x1, y1, x2, y2, cx = best_blob
            diam_px = max(float(x2 - x1 + 1), float(y2 - y1 + 1), 6.0)
            focal_px = (0.5 * h) / math.tan(math.radians(self.fovy_deg) * 0.5)
            bearing = -math.atan2(cx - 0.5 * w, focal_px)
            est_range = float(np.clip((2.0 * BALL_RADIUS_M * focal_px) / diam_px, 0.10, 3.0))
            out.ball_visible = True
            out.ball_bearing_rad = bearing
            out.ball_range_m = est_range
            out.ball_bbox = (x1, y1, x2, y2)

        out.inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return out


def _tower_layout_for_env(env_key: str) -> list[tuple[str, tuple[float, float, float], tuple[float, float, float, float]]]:
    cfg = STUDIO_ENVIRONMENTS.get(env_key, STUDIO_ENVIRONMENTS["workshop"])
    tx, ty = cfg["tower_xy"]
    return [
        ("blk_0", (tx, ty - 0.062, 0.028), (0.86, 0.42, 0.24, 1.0)),
        ("blk_1", (tx, ty, 0.028), (0.28, 0.56, 0.78, 1.0)),
        ("blk_2", (tx, ty + 0.062, 0.028), (0.91, 0.68, 0.20, 1.0)),
        ("blk_3", (tx, ty - 0.031, 0.084), (0.30, 0.67, 0.46, 1.0)),
        ("blk_4", (tx, ty + 0.031, 0.084), (0.82, 0.30, 0.34, 1.0)),
        ("blk_5", (tx, ty, 0.140), (0.95, 0.76, 0.24, 1.0)),
    ]


def _add_static_box(
    spec: mujoco.MjSpec,
    name: str,
    pos: list[float],
    size: list[float],
    rgba: list[float],
    *,
    collide: bool = True,
) -> None:
    g = spec.worldbody.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom.mjGEOM_BOX
    g.pos = pos
    g.size = size
    g.rgba = rgba
    if not collide:
        g.contype = 0
        g.conaffinity = 0


def _add_static_cyl(
    spec: mujoco.MjSpec,
    name: str,
    pos: list[float],
    radius: float,
    half_h: float,
    rgba: list[float],
) -> None:
    g = spec.worldbody.add_geom()
    g.name = name
    g.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    g.pos = pos
    g.size = [radius, half_h, 0.0]
    g.rgba = rgba


def _add_human_mocap_avatar(spec: mujoco.MjSpec) -> None:
    """Add an expressive 3-part articulated mocap Human Scene Partner (parked offstage when disabled)."""
    hb = spec.worldbody.add_body()
    hb.name = "human_body"
    hb.mocap = True
    hb.pos = [4.5, 4.5, -1.0]

    # Sneakers + legs + hoodie torso + head + friendly visor
    for gname, gtype, gpos, gsize, grgba in (
        ("h_lleg", mujoco.mjtGeom.mjGEOM_CAPSULE, [0.0, 0.065, 0.20], [0.042, 0.18, 0.0], [0.22, 0.28, 0.38, 1.0]),
        ("h_rleg", mujoco.mjtGeom.mjGEOM_CAPSULE, [0.0, -0.065, 0.20], [0.042, 0.18, 0.0], [0.22, 0.28, 0.38, 1.0]),
        ("h_lshoe", mujoco.mjtGeom.mjGEOM_BOX, [0.02, 0.065, 0.025], [0.06, 0.035, 0.025], [0.92, 0.90, 0.86, 1.0]),
        ("h_rshoe", mujoco.mjtGeom.mjGEOM_BOX, [0.02, -0.065, 0.025], [0.06, 0.035, 0.025], [0.92, 0.90, 0.86, 1.0]),
        ("h_torso", mujoco.mjtGeom.mjGEOM_CAPSULE, [0.0, 0.0, 0.50], [0.095, 0.14, 0.0], [0.16, 0.45, 0.52, 1.0]),
        ("h_head", mujoco.mjtGeom.mjGEOM_SPHERE, [0.0, 0.0, 0.78], [0.092, 0.0, 0.0], [0.90, 0.76, 0.64, 1.0]),
        ("h_hair", mujoco.mjtGeom.mjGEOM_SPHERE, [-0.015, 0.0, 0.82], [0.085, 0.0, 0.0], [0.24, 0.18, 0.14, 1.0]),
        ("h_visor", mujoco.mjtGeom.mjGEOM_BOX, [0.075, 0.0, 0.79], [0.024, 0.056, 0.022], [0.14, 0.17, 0.22, 1.0]),
    ):
        g = hb.add_geom()
        g.name = gname
        g.type = gtype
        g.pos = gpos
        g.size = gsize
        g.rgba = grgba
        g.contype = 0
        g.conaffinity = 0

    for arm_name, hand_rgba in (
        ("human_rarm", [0.90, 0.76, 0.64, 1.0]),
        ("human_larm", [0.90, 0.76, 0.64, 1.0]),
    ):
        ab = spec.worldbody.add_body()
        ab.name = arm_name
        ab.mocap = True
        ab.pos = [4.5, 4.5, -1.0]
        g1 = ab.add_geom()
        g1.name = f"{arm_name}_sleeve"
        g1.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        g1.pos = [0.0, 0.0, -0.10]
        g1.size = [0.034, 0.10, 0.0]
        g1.rgba = [0.16, 0.45, 0.52, 1.0]
        g1.contype = 0
        g1.conaffinity = 0
        g2 = ab.add_geom()
        g2.name = f"{arm_name}_hand"
        g2.type = mujoco.mjtGeom.mjGEOM_SPHERE
        g2.pos = [0.0, 0.0, -0.22]
        g2.size = [0.038, 0.0, 0.0]
        g2.rgba = hand_rgba
        g2.contype = 0
        g2.conaffinity = 0


def build_sandbox_mujoco_model(env_key: str = "workshop") -> mujoco.MjModel:
    """Build a self-contained MuJoCo training arena (`workshop`, `slalom`, `living_room`, `soccer_pitch`)."""
    cfg = STUDIO_ENVIRONMENTS.get(env_key, STUDIO_ENVIRONMENTS["workshop"])
    spec = mujoco.MjSpec.from_file(str(ROBOT_V2026_XML))
    spec.option.timestep = 0.005
    spec.visual.global_.offwidth = 640
    spec.visual.global_.offheight = 360
    spec.visual.map.znear = 0.002
    spec.visual.headlight.ambient = [0.46, 0.44, 0.41]
    spec.visual.headlight.diffuse = [0.65, 0.63, 0.60]

    tex = spec.add_texture()
    tex.name = "workshop_floor_tex"
    tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    tex.rgb1 = list(cfg["floor_rgb1"])
    tex.rgb2 = list(cfg["floor_rgb2"])
    tex.width = 512
    tex.height = 512

    mat = spec.add_material()
    mat.name = "workshop_floor_mat"
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "workshop_floor_tex"
    mat.texrepeat = [10, 10]
    mat.reflectance = 0.04

    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [6.0, 6.0, 0.05]
    floor.material = "workshop_floor_mat"
    floor.friction = [1.0, 0.005, 0.0001]

    l1 = spec.worldbody.add_light()
    l1.pos = [1.4, -1.6, 2.6]
    l1.dir = [-0.25, 0.35, -0.90]
    l1.diffuse = [0.88, 0.85, 0.80]
    l1.castshadow = True

    wall_rgba = list(cfg["wall_rgba"])
    for name, pos, size in (
        ("wall_north", [0.0, 1.55, 0.16], [1.65, 0.04, 0.16]),
        ("wall_south", [0.0, -1.55, 0.16], [1.65, 0.04, 0.16]),
        ("wall_east", [1.65, 0.0, 0.16], [0.04, 1.55, 0.16]),
        ("wall_west", [-1.65, 0.0, 0.16], [0.04, 1.55, 0.16]),
    ):
        _add_static_box(spec, name, pos, size, wall_rgba)

    # Environment-specific physical props & landmarks (give Microduck rich spatial variety!)
    if env_key == "slalom":
        for idx, (px, py, col) in enumerate((
            (0.60, 0.50, [0.92, 0.45, 0.14, 1.0]),
            (0.18, -0.62, [0.16, 0.62, 0.68, 1.0]),
            (-0.62, 0.44, [0.92, 0.45, 0.14, 1.0]),
            (-0.56, -0.52, [0.16, 0.62, 0.68, 1.0]),
        )):
            _add_static_cyl(spec, f"slalom_pylon_{idx}", [px, py, 0.15], 0.065, 0.15, col)
        # Overhead agility gate archway
        _add_static_box(spec, "arch_post_l", [-0.88, 0.32, 0.24], [0.035, 0.035, 0.24], [0.90, 0.68, 0.18, 1.0])
        _add_static_box(spec, "arch_post_r", [-0.88, -0.32, 0.24], [0.035, 0.035, 0.24], [0.90, 0.68, 0.18, 1.0])
        _add_static_box(spec, "arch_bar", [-0.88, 0.0, 0.48], [0.035, 0.36, 0.03], [0.90, 0.68, 0.18, 1.0])
        # Low wooden balance mat/deck
        _add_static_box(spec, "balance_deck", [-0.22, 0.78, 0.008], [0.28, 0.22, 0.008], [0.78, 0.60, 0.40, 1.0])
    elif env_key == "living_room":
        # Decorative navy living-room rug (non-colliding visual surface)
        _add_static_box(spec, "living_rug", [0.10, 0.0, 0.002], [0.95, 0.72, 0.002], [0.20, 0.29, 0.44, 1.0], collide=False)
        # Coffee table (walk-around / peek-under obstacle)
        tx, ty = -0.68, 0.56
        _add_static_box(spec, "table_top", [tx, ty, 0.34], [0.32, 0.22, 0.022], [0.55, 0.36, 0.22, 1.0])
        for li, (dx, dy) in enumerate(((-0.27, -0.17), (0.27, -0.17), (-0.27, 0.17), (0.27, 0.17))):
            _add_static_box(spec, f"table_leg_{li}", [tx + dx, ty + dy, 0.16], [0.022, 0.022, 0.16], [0.46, 0.29, 0.17, 1.0])
        # Low sofa along south wall + storage ottoman crate
        _add_static_box(spec, "sofa_base", [-0.15, -1.16, 0.14], [0.72, 0.24, 0.14], [0.32, 0.42, 0.48, 1.0])
        _add_static_box(spec, "sofa_back", [-0.15, -1.36, 0.30], [0.72, 0.07, 0.20], [0.28, 0.38, 0.44, 1.0])
        _add_static_box(spec, "ottoman_crate", [0.85, -0.96, 0.11], [0.18, 0.18, 0.11], [0.76, 0.54, 0.32, 1.0])
    elif env_key == "soccer_pitch":
        # Crisp white pitch markings (non-colliding decals)
        _add_static_box(spec, "pitch_midline", [0.0, 0.0, 0.002], [0.015, 1.48, 0.002], [0.96, 0.97, 0.96, 1.0], collide=False)
        _add_static_box(spec, "pitch_box_l", [1.02, 0.48, 0.002], [0.34, 0.015, 0.002], [0.96, 0.97, 0.96, 1.0], collide=False)
        _add_static_box(spec, "pitch_box_r", [1.02, -0.48, 0.002], [0.34, 0.015, 0.002], [0.96, 0.97, 0.96, 1.0], collide=False)
        _add_static_box(spec, "pitch_box_front", [0.68, 0.0, 0.002], [0.015, 0.48, 0.002], [0.96, 0.97, 0.96, 1.0], collide=False)
        # Soccer goalposts + crossbar behind tower
        _add_static_box(spec, "goal_post_l", [1.26, 0.34, 0.20], [0.025, 0.025, 0.20], [0.97, 0.97, 0.98, 1.0])
        _add_static_box(spec, "goal_post_r", [1.26, -0.34, 0.20], [0.025, 0.025, 0.20], [0.97, 0.97, 0.98, 1.0])
        _add_static_box(spec, "goal_crossbar", [1.26, 0.0, 0.40], [0.025, 0.365, 0.025], [0.97, 0.97, 0.98, 1.0])
        # Defender training cones
        _add_static_cyl(spec, "cone_def_1", [0.76, 0.42, 0.09], 0.055, 0.09, [0.96, 0.78, 0.14, 1.0])
        _add_static_cyl(spec, "cone_def_2", [0.76, -0.42, 0.09], 0.055, 0.09, [0.96, 0.78, 0.14, 1.0])

    bx, by = cfg["ball_xy"]
    b_body = spec.worldbody.add_body()
    b_body.name = "red_ball"
    b_body.pos = [bx, by, BALL_RADIUS_M + 0.002]
    b_jnt = b_body.add_joint()
    b_jnt.name = "red_ball_free"
    b_jnt.type = mujoco.mjtJoint.mjJNT_FREE
    b_geom = b_body.add_geom()
    b_geom.name = "red_ball_geom"
    b_geom.type = mujoco.mjtGeom.mjGEOM_SPHERE
    b_geom.size = [BALL_RADIUS_M, 0.0, 0.0]
    b_geom.mass = 0.022
    b_geom.rgba = [0.88, 0.14, 0.12, 1.0]
    b_geom.friction = [0.45, 0.002, 0.0001]

    for bname, bpos, brgba in _tower_layout_for_env(env_key):
        tb = spec.worldbody.add_body()
        tb.name = bname
        tb.pos = list(bpos)
        tj = tb.add_joint()
        tj.name = f"{bname}_free"
        tj.type = mujoco.mjtJoint.mjJNT_FREE
        tg = tb.add_geom()
        tg.name = f"{bname}_geom"
        tg.type = mujoco.mjtGeom.mjGEOM_BOX
        tg.size = list(BLOCK_HALF)
        tg.mass = 0.018
        tg.rgba = list(brgba)
        tg.friction = [0.82, 0.02, 0.005]

    _add_human_mocap_avatar(spec)

    a_down = math.radians(-8.0)
    cam_found = False
    for cam in spec.cameras:
        if cam.name == "head_camera":
            cam.pos = [0.0, -0.015, -0.100]
            cam.quat = [0.0, 0.0, math.sin(a_down / 2.0), math.cos(a_down / 2.0)]
            cam.fovy = 76.0
            cam_found = True
    if not cam_found:
        for b in spec.bodies:
            if b.name in ("head", "head_base", "trunk_base"):
                c = b.add_camera()
                c.name = "head_camera"
                c.pos = [0.06, 0.0, 0.04]
                c.xyaxes = [0.0, -1.0, 0.0, 0.14, 0.0, 0.99]
                c.fovy = 76.0
                break

    return spec.compile()


def _encode_rgb_frames_to_mp4(frames: list[np.ndarray], out_path: Path, *, fps: int = 25) -> Path:
    """Encode a list of (H, W, 3) uint8 RGB frames into a web-ready H.264 +faststart MP4."""
    import imageio_ffmpeg

    if not frames:
        raise RuntimeError("No frames captured to encode.")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    h, w = frames[0].shape[:2]
    ff = imageio_ffmpeg.get_ffmpeg_exe()
    cmd = [
        ff, "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{w}x{h}",
        "-r", str(fps),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "fast",
        "-crf", "22",
        "-pix_fmt", "yuv420p",
        "-movflags", "+faststart",
        str(out_path),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE)
    assert proc.stdin is not None
    for fr in frames:
        proc.stdin.write(np.ascontiguousarray(fr, dtype=np.uint8).tobytes())
    proc.stdin.close()
    _, err = proc.communicate(timeout=60)
    if proc.returncode != 0:
        raise RuntimeError(f"ffmpeg failed ({proc.returncode}): {err.decode('utf-8', errors='ignore')[:300]}")
    return out_path


class LiveMicroduckSandbox:
    """Thread-safe 50 Hz MuJoCo Studio: Duck Brain v2 + Prompt-to-Duck + .bvh/.mp4 Drop + MP4 Recording."""

    def __init__(
        self,
        *,
        enable_render: bool = True,
        enable_vision_onnx: bool = True,
        enable_gguf: bool = True,
        enable_mic: bool = False,
        arena_size: tuple[int, int] = (640, 360),
        eyecam_size: tuple[int, int] = (320, 240),
        recordings_dir: Path = RECORDINGS_DIR,
        environment_key: str = "workshop",
    ) -> None:
        self.environment_key: str = environment_key if environment_key in STUDIO_ENVIRONMENTS else "workshop"
        self._pending_env_switch: Optional[str] = None
        self.runtime = AutonomousMicroduckRuntime(enable_duckmotion=True)
        self.vision = Sim2RealVisionBridge(enable_onnx=enable_vision_onnx)
        self.executive = ExecutiveV3Bridge(enable_gguf=enable_gguf)
        self.human_partner = AIHumanScenePartner()
        self.recordings_dir = Path(recordings_dir)
        self._bind_model_unlocked(self.environment_key)

        self._lock = threading.RLock()
        self._stop_evt = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self.paused = False
        self.sim_time_s = 0.0
        self.step_count = 0
        self.fps = 50.0
        self._last_vision = VisionSummary(backend=self.vision.backend)
        self._last_tof_matrix = np.full((8, 8), 2.0, dtype=np.float32)
        self._last_arena_jpg: bytes = b""
        self._last_eyecam_jpg: bytes = b""
        self._last_arena_rgb: Optional[np.ndarray] = None
        self._last_tick_res: Any = None
        self._thought_log: list[dict[str, Any]] = []
        self._last_logged_step: str = ""
        self._last_applied_ctrl = self.runtime.default_q.copy()

        # Studio Prompt-to-Duck & .bvh/.npz/.mp4 live playback state
        self._studio_players: dict[str, UniversalDuckMotionPlayer] = {}
        self._held_out_bank: Optional[MotionBankIndex] = None
        self._expressive_bank: Optional[MotionBankIndex] = None
        self._train_bank: Optional[MotionBankIndex] = None
        self._active_motion: Optional[ActiveMotionPlayback] = None
        self._motion_prev_qvel = np.zeros(15, dtype=np.float32)
        self._upload_status: str = "Ready to drop .bvh, .npz, or .mp4 files."

        # 1-Click MP4 Recording state (captured on physics/GL thread @ 25 FPS)
        self._is_recording = False
        self._rec_frames: list[np.ndarray] = []
        self._rec_started_s = 0.0
        self._saved_recordings: list[dict[str, Any]] = []
        self._refresh_saved_recordings_unlocked()

        # Single shared MuJoCo Renderer (strictly created/used on ONE thread on Windows!)
        self._enable_render = bool(enable_render)
        self._arena_size = arena_size
        self._eyecam_size = eyecam_size
        self._ren_arena: Optional[mujoco.Renderer] = None
        self._cam_mode = "follow"
        self._arena_cam = mujoco.MjvCamera()
        self._arena_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._arena_cam.distance = 1.24
        self._arena_cam.elevation = -21.0
        self._arena_cam.azimuth = 132.0
        self._arena_cam.lookat[:] = [0.24, 0.02, 0.25]

        self._mic_active = False
        self.reset_arena()
        if enable_mic:
            self.toggle_microphone(True)

    def _bind_model_unlocked(self, env_key: str) -> None:
        """Compile & bind MuJoCo model handles for the requested environment."""
        self.environment_key = env_key if env_key in STUDIO_ENVIRONMENTS else "workshop"
        self.model = build_sandbox_mujoco_model(self.environment_key)
        self.data = mujoco.MjData(self.model)
        self._qadr = np.array([int(self.model.joint(n).qposadr[0]) for n in self.runtime.joint_names])
        self._dadr = np.array([int(self.model.joint(n).dofadr[0]) for n in self.runtime.joint_names])
        self._trunk_bid = int(self.model.body("trunk_base").id)
        self._trunk_fadr = int(self.model.jnt_qposadr[self.model.body_jntadr[self._trunk_bid]])
        self._trunk_vadr = int(self.model.jnt_dofadr[self.model.body_jntadr[self._trunk_bid]])
        self._ball_fadr = int(self.model.jnt_qposadr[self.model.joint("red_ball_free").id])
        self._ball_vadr = int(self.model.jnt_dofadr[self.model.joint("red_ball_free").id])
        self._block_fadrs = [
            (
                bname,
                bpos,
                int(self.model.jnt_qposadr[self.model.joint(f"{bname}_free").id]),
                int(self.model.jnt_dofadr[self.model.joint(f"{bname}_free").id]),
            )
            for bname, bpos, _ in _tower_layout_for_env(self.environment_key)
        ]
        self._human_body_mid = int(self.model.body("human_body").mocapid[0])
        self._human_rarm_mid = int(self.model.body("human_rarm").mocapid[0])
        self._human_larm_mid = int(self.model.body("human_larm").mocapid[0])

    @staticmethod
    def _quat_from_euler(roll: float, pitch: float, yaw: float) -> np.ndarray:
        cr, sr = math.cos(roll * 0.5), math.sin(roll * 0.5)
        cp, sp = math.cos(pitch * 0.5), math.sin(pitch * 0.5)
        cy, sy = math.cos(yaw * 0.5), math.sin(yaw * 0.5)
        return np.array([
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ], dtype=np.float64)

    def _sync_human_avatar_unlocked(self) -> None:
        """Update the 3 mocap bodies of the AI Human Scene Partner in MuJoCo."""
        av = self.human_partner.avatar
        if not av.enabled:
            for mid in (self._human_body_mid, self._human_rarm_mid, self._human_larm_mid):
                self.data.mocap_pos[mid] = [4.5, 4.5, -1.0]
                self.data.mocap_quat[mid] = [1.0, 0.0, 0.0, 0.0]
            return

        bob = 0.014 * abs(math.sin(av.walk_phase))
        self.data.mocap_pos[self._human_body_mid] = [av.x, av.y, bob]
        self.data.mocap_quat[self._human_body_mid] = self._quat_from_euler(0.0, 0.0, av.yaw)

        # Compute right & left shoulder world anchors
        cy, sy = math.cos(av.yaw), math.sin(av.yaw)
        r_sh = np.array([av.x + 0.125 * sy, av.y - 0.125 * cy, 0.61 + bob], dtype=np.float64)
        l_sh = np.array([av.x - 0.125 * sy, av.y + 0.125 * cy, 0.61 + bob], dtype=np.float64)
        self.data.mocap_pos[self._human_rarm_mid] = r_sh
        self.data.mocap_pos[self._human_larm_mid] = l_sh

        t = self.sim_time_s
        r_roll, r_pitch = 0.08, 0.05 * math.sin(av.walk_phase)
        l_roll, l_pitch = -0.08, -0.05 * math.sin(av.walk_phase)
        if av.gesture == "wave":
            r_pitch = -2.35
            r_roll = 0.35 + 0.38 * math.sin(t * 7.5)
        elif av.gesture == "cheer":
            r_pitch, l_pitch = -2.65, -2.65
            r_roll = 0.25 + 0.20 * math.sin(t * 8.0)
            l_roll = -0.25 - 0.20 * math.sin(t * 8.0)
        elif av.gesture == "point_ball":
            r_pitch = -1.35
            r_roll = 0.05
        elif av.gesture == "toss_ball":
            r_pitch = -1.10 + 0.45 * math.sin(t * 6.0)
        elif av.gesture == "dramatic_gasp":
            r_pitch, l_pitch = -1.85, -1.85
            r_roll, l_roll = -0.45, 0.45
        elif av.gesture == "facepalm":
            r_pitch = -2.15
            r_roll = -0.55

        self.data.mocap_quat[self._human_rarm_mid] = self._quat_from_euler(r_roll, r_pitch, av.yaw)
        self.data.mocap_quat[self._human_larm_mid] = self._quat_from_euler(l_roll, l_pitch, av.yaw)

    def _human_roll_ball_unlocked(self) -> None:
        """Physically roll the red ball cleanly into Microduck's striker lane toward the tower/goal."""
        cfg = STUDIO_ENVIRONMENTS.get(self.environment_key, STUDIO_ENVIRONMENTS["workshop"])
        tx_goal, ty_goal = cfg["tower_xy"]
        dx_t = float(self.data.xpos[self._trunk_bid][0])
        dy_t = float(self.data.xpos[self._trunk_bid][1])
        # Compute unit vector from Microduck toward the tower/goal and place ball rolling along striker lane
        vx = tx_goal - dx_t
        vy = ty_goal - dy_t
        dist = max(0.30, math.hypot(vx, vy))
        ux, uy = vx / dist, vy / dist
        bx = float(np.clip(dx_t + 0.56 * ux, -1.25, 1.25))
        by = float(np.clip(dy_t + 0.56 * uy, -1.25, 1.25))
        self._place_ball_unlocked(bx, by)
        # Gentle pass impulse so the ball settles cleanly ~0.40 m ahead of Microduck without clipping his feet
        self.data.qvel[self._ball_vadr] = -ux * 0.15
        self.data.qvel[self._ball_vadr + 1] = -uy * 0.15
        mujoco.mj_forward(self.model, self.data)
        self._append_thought(f"Human passed the red ball into striker lane at ({bx:.2f}, {by:.2f}) m.", kind="arena")

    def switch_environment(self, env_key: str) -> dict[str, Any]:
        """Switch MuJoCo arena preset safely (thread-safe on Windows OpenGL)."""
        target = env_key if env_key in STUDIO_ENVIRONMENTS else "workshop"
        with self._lock:
            if self._thread is not None and self._thread.is_alive():
                self._pending_env_switch = target
            else:
                self._apply_env_switch_unlocked(target)
        cfg = STUDIO_ENVIRONMENTS[target]
        return {"environment": target, "label": cfg["label"], "message": f"Switched environment -> {cfg['label']}"}

    def _apply_env_switch_unlocked(self, env_key: str) -> None:
        if self._ren_arena is not None:
            self._ren_arena.close()
            self._ren_arena = None
        self._bind_model_unlocked(env_key)
        self.human_partner.reset_story(now_s=0.0)
        self._thought_log.clear()
        self._last_logged_step = ""
        self.reset_arena()
        cfg = STUDIO_ENVIRONMENTS[self.environment_key]
        self._append_thought(f"Loaded environment: {cfg['label']} ({cfg['subtitle']}).", kind="arena")

    def configure_human(self, payload: dict[str, Any]) -> dict[str, Any]:
        """Configure or trigger the toggleable AI Human Scene Partner."""
        with self._lock:
            action = str(payload.get("action", "")).lower()
            if action == "roll_ball":
                self.human_partner.avatar.gesture = "toss_ball"
                self.human_partner.avatar.gesture_until_s = self.sim_time_s + 2.0
                self._human_roll_ball_unlocked()
                return self.human_partner.get_state_snapshot(self.sim_time_s)
            if action == "reset_story":
                self.human_partner.reset_story(now_s=self.sim_time_s)
                self._append_thought("Started a fresh AI Human story arc.", kind="arena")
                return self.human_partner.get_state_snapshot(self.sim_time_s)

            state = self.human_partner.configure(
                enabled=payload.get("enabled"),
                mode=payload.get("mode"),
                backend=payload.get("backend"),
                api_key=payload.get("api_key"),
                llm_base_url=payload.get("llm_base_url"),
                llm_model=payload.get("llm_model"),
                turn_interval_s=payload.get("turn_interval_s"),
                now_s=self.sim_time_s,
            )
            self._sync_human_avatar_unlocked()
            if not self.human_partner.avatar.enabled:
                # Clear transient person landmark when human leaves the arena
                self.runtime.world.spatial_map.landmarks.pop("person", None)
                self.runtime.world.spatial_memory._entries.pop("person", None)
                self.runtime.world.update_person_sighting(raw_detected=False, now_s=self.sim_time_s)
            if action == "next_turn" and self.human_partner.avatar.enabled:
                self.human_partner.maybe_schedule_turn(
                    self._build_human_context_unlocked(),
                    now_s=self.sim_time_s,
                    force=True,
                )
            return state

    def _build_human_context_unlocked(self) -> dict[str, Any]:
        w = self.runtime.world
        m = self.runtime.mind
        led = m.telemetry_ledger.summary()
        recent_fail = ""
        for rec in reversed(led.get("recent_records", [])):
            if rec.get("outcome") == "FAILURE":
                recent_fail = str(rec.get("failure_reason", ""))
                break
        return {
            "environment_label": STUDIO_ENVIRONMENTS[self.environment_key]["label"],
            "mood": m.mood,
            "current_activity": m.describe_mental_state(w)["current_activity"],
            "active_step_kind": (
                m.active_objective.current_step.kind
                if (m.active_objective is not None and m.active_objective.current_step is not None)
                else "IDLE"
            ),
            "ball_visible": bool(w.ball_visible),
            "ball_range_m": round(float(w.visual_range_m), 2),
            "blocks_toppled": 6 - self._count_intact_blocks_unlocked(),
            "map_coverage_pct": w.spatial_map.coverage_pct,
            "completion_rate_pct": led.get("completion_rate_pct", 100.0),
            "recent_failure": recent_fail,
            "is_fallen": bool(w.is_fallen),
            "tilt_deg": round(float(w.tilt_deg), 1),
        }

    def _get_held_out_bank(self) -> MotionBankIndex:
        if self._held_out_bank is None:
            self._held_out_bank = MotionBankIndex(DEFAULT_HELD_OUT_5K_BANK)
        return self._held_out_bank

    def _get_expressive_bank(self) -> Optional[MotionBankIndex]:
        if self._expressive_bank is None and EXPRESSIVE_HELD_OUT_BANK.is_file():
            self._expressive_bank = MotionBankIndex(EXPRESSIVE_HELD_OUT_BANK)
        return self._expressive_bank

    def _get_train_bank(self) -> Optional[MotionBankIndex]:
        if self._train_bank is None and TRAIN_BANK_PATH.is_file():
            self._train_bank = MotionBankIndex(TRAIN_BANK_PATH)
        return self._train_bank

    def _handoff_to_brain_unlocked(self) -> None:
        """Warm-sync Duck Brain v2 runtime state when returning from Studio Motion (zero servo snap)."""
        rt = self.runtime
        rt._prev_applied_tgt = self._last_applied_ctrl.copy()
        rt._blend_from_tgt = self._last_applied_ctrl.copy()
        rt._blend_total = 18
        rt._blend_rem = 18
        rt._last_action = np.clip(self._last_applied_ctrl - rt.default_q, -2.0, 2.0).astype(np.float32)
        rt._prev_qvel = self.data.qvel[self._dadr].astype(np.float32).copy()

    def _prepend_live_lead_in_unlocked(
        self,
        clip: MotionClipTrajectory,
        *,
        lead_frames: int = 16,
    ) -> tuple[MotionClipTrajectory, int]:
        """Prepend a C2 quintic bridge from Microduck's live pose into clip frame 0 for seamless mid-move switching."""
        if lead_frames <= 0 or clip.num_frames < 2:
            return clip, 0
        q_now_14 = np.delete(self.data.qpos[self._qadr].astype(np.float64), 9)
        rot = self.data.xmat[self._trunk_bid].reshape(3, 3)
        grav_now = (rot.T @ WORLD_DOWN).astype(np.float32)
        lf_z = float(self.data.site_xpos[self.model.site("left_foot").id][2])
        rf_z = float(self.data.site_xpos[self.model.site("right_foot").id][2])
        fz_now = np.array([max(0.0, lf_z), max(0.0, rf_z)], dtype=np.float32)

        t = np.linspace(0.0, 1.0, lead_frames + 1, dtype=np.float64)[:-1]
        a = t * t * t * (10.0 + t * (-15.0 + 6.0 * t))
        lead_qp = np.repeat(clip.qpos[0:1].astype(np.float64), lead_frames, axis=0)
        lead_qp[:, 7:21] = (1.0 - a[:, None]) * q_now_14[None, :] + a[:, None] * clip.qpos[0:1, 7:21].astype(np.float64)
        lead_gr = ((1.0 - a[:, None]) * grav_now[None, :] + a[:, None] * clip.grav_ref[0:1]).astype(np.float32)
        lead_gr /= np.linalg.norm(lead_gr, axis=-1, keepdims=True) + 1e-8
        lead_fz = ((1.0 - a[:, None]) * fz_now[None, :] + a[:, None] * clip.foot_z_ref[0:1]).astype(np.float32)
        lead_rv = (a[:, None] * clip.root_vel_local[0:1]).astype(np.float32) * 0.5

        all_qp = np.concatenate([lead_qp.astype(np.float32), clip.qpos], axis=0)
        all_qd = np.clip(np.gradient(all_qp[:, 7:21].astype(np.float64), DT_CTRL, axis=0), -12.0, 12.0).astype(np.float32)
        bridged = MotionClipTrajectory(
            clip_id=clip.clip_id,
            category=clip.category,
            qpos=all_qp,
            qvel_j=all_qd,
            grav_ref=np.concatenate([lead_gr, clip.grav_ref], axis=0),
            foot_z_ref=np.concatenate([lead_fz, clip.foot_z_ref], axis=0),
            root_vel_local=np.concatenate([lead_rv, clip.root_vel_local], axis=0),
        )
        return bridged, lead_frames

    def _get_studio_player(self, policy_key: str) -> tuple[str, UniversalDuckMotionPlayer]:
        key = policy_key if policy_key in STUDIO_POLICIES else "v4_pi_fast"
        _, path = STUDIO_POLICIES[key]
        if not path.is_file():
            for fallback_key, (_, fp) in STUDIO_POLICIES.items():
                if fp.is_file():
                    key, path = fallback_key, fp
                    break
        if key not in self._studio_players:
            self._studio_players[key] = UniversalDuckMotionPlayer(path)
        return key, self._studio_players[key]

    def _refresh_saved_recordings_unlocked(self) -> None:
        if not self.recordings_dir.is_dir():
            self._saved_recordings = []
            return
        recs = []
        for p in sorted(self.recordings_dir.glob("*.mp4"), key=lambda x: x.stat().st_mtime, reverse=True)[:12]:
            recs.append({
                "name": p.name,
                "size_mb": round(p.stat().st_size / (1024 * 1024), 2),
                "url": f"/api/recordings/{p.name}",
            })
        self._saved_recordings = recs

    def _init_renderers_if_needed(self) -> None:
        if not self._enable_render:
            return
        if self._ren_arena is None:
            self._ren_arena = mujoco.Renderer(
                self.model, height=self._arena_size[1], width=self._arena_size[0]
            )

    def reset_arena(self) -> None:
        with self._lock:
            self._active_motion = None
            cfg = STUDIO_ENVIRONMENTS.get(self.environment_key, STUDIO_ENVIRONMENTS["workshop"])
            bx, by = cfg["ball_xy"]
            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[self._trunk_fadr : self._trunk_fadr + 3] = [0.0, 0.0, 0.148]
            self.data.qpos[self._trunk_fadr + 3 : self._trunk_fadr + 7] = [1.0, 0.0, 0.0, 0.0]
            self.data.qpos[self._qadr] = self.runtime.default_q
            self.data.ctrl[:15] = self.runtime.default_q
            self._last_applied_ctrl = self.runtime.default_q.copy()
            self._place_ball_unlocked(bx, by)
            self._rebuild_tower_unlocked()
            self.sim_time_s = 0.0
            self.step_count = 0
            self._sync_human_avatar_unlocked()
            mujoco.mj_forward(self.model, self.data)
            self.runtime = AutonomousMicroduckRuntime(enable_duckmotion=True)
            self.runtime.world.sync_world_pose(0.0, 0.0, 0.0, now_s=0.0)
            self._append_thought(f"Studio initialized ({cfg['label']}). Ready for Duck Brain missions, prompts, or AI Human improv.")

    def _place_ball_unlocked(self, x: float, y: float) -> None:
        cx = float(np.clip(x, -1.35, 1.35))
        cy = float(np.clip(y, -1.35, 1.35))
        self.data.qpos[self._ball_fadr : self._ball_fadr + 3] = [cx, cy, BALL_RADIUS_M + 0.002]
        self.data.qpos[self._ball_fadr + 3 : self._ball_fadr + 7] = [1.0, 0.0, 0.0, 0.0]
        self.data.qvel[self._ball_vadr : self._ball_vadr + 6] = 0.0

    def _rebuild_tower_unlocked(self) -> None:
        for _, bpos, fadr, vadr in self._block_fadrs:
            self.data.qpos[fadr : fadr + 3] = list(bpos)
            self.data.qpos[fadr + 3 : fadr + 7] = [1.0, 0.0, 0.0, 0.0]
            self.data.qvel[vadr : vadr + 6] = 0.0

    def _append_thought(self, text: str, *, kind: str = "mind") -> None:
        self._thought_log.append({"t_s": round(self.sim_time_s, 1), "kind": kind, "text": text})
        if len(self._thought_log) > 30:
            self._thought_log = self._thought_log[-30:]

    def _start_motion_clip_unlocked(
        self,
        clip: MotionClipTrajectory,
        *,
        label: str,
        policy_key: str = "v4_pi_fast",
        segments: Optional[list[dict[str, Any]]] = None,
    ) -> dict[str, Any]:
        resolved_key, player = self._get_studio_player(policy_key)
        bridged_clip, lead_n = self._prepend_live_lead_in_unlocked(clip, lead_frames=16)
        shifted_segs = [
            {
                **s,
                "start_frame": int(s["start_frame"]) + lead_n,
                "end_frame": int(s["end_frame"]) + lead_n,
            }
            for s in (
                segments
                or [{"clause": label, "clip_id": clip.clip_id, "category": clip.category, "start_frame": 0, "end_frame": clip.num_frames}]
            )
        ]
        q_now = self.data.qpos[self._qadr].astype(np.float32)
        player.start(bridged_clip)
        player._last_action = np.clip(
            (q_now[: player.action_dim] - player.default_pose[: player.action_dim]) / max(1e-4, player.action_scale),
            -2.0,
            2.0,
        ).astype(np.float32)
        self._motion_prev_qvel = self.data.qvel[self._dadr].astype(np.float32).copy()
        self._active_motion = ActiveMotionPlayback(
            label=label,
            policy_key=resolved_key,
            clip=bridged_clip,
            segments=shifted_segs,
            frame_idx=0,
            blend_from_tgt=self._last_applied_ctrl.copy(),
            blend_rem=16,
            blend_total=16,
        )
        self._append_thought(
            f"[Studio Motion] Playing '{label}' ({bridged_clip.duration_s:.1f}s) on {resolved_key}",
            kind="motion",
        )
        return {
            "label": label,
            "policy": resolved_key,
            "clip_id": bridged_clip.clip_id,
            "frames": bridged_clip.num_frames,
            "duration_s": round(bridged_clip.duration_s, 2),
            "segments": self._active_motion.segments,
        }

    def _pick_expressive_clip_for_clause(self, clause: str) -> Optional[MotionClipTrajectory]:
        """Prefer high-amplitude verified clips (proud bow + v5 expressive bank) for crisp, lively motion."""
        low = clause.lower()
        tbank = self._get_train_bank()
        ebank = self._get_expressive_bank()
        if any(w in low for w in ("bow", "courtesy", "greet", "respect")) and tbank is not None:
            if "bn_dataset-1_bow_proud_001" in tbank.clip_ids:
                c = tbank.get_clip("bn_dataset-1_bow_proud_001")
                return MotionClipTrajectory(
                    clip_id=c.clip_id, category="bn_bow",
                    qpos=c.qpos[44:176].copy(), qvel_j=c.qvel_j[44:176].copy(),
                    grav_ref=c.grav_ref[44:176].copy(), foot_z_ref=c.foot_z_ref[44:176].copy(),
                    root_vel_local=c.root_vel_local[44:176].copy(),
                )
        if ebank is not None:
            preferred = (
                (("karate", "kick", "martial", "fight", "kata"), "g1_M_ShortMove16"),
                (("jazz", "dance", "salsa", "disco", "groove", "celebrate"), "g1_J_ShortDance16_JazzWalk_p2"),
                (("sprint", "run", "dash", "charge"), "bn_dataset-2_run_youthful_037"),
                (("parkour", "obstacle", "hop", "jump", "dodge"), "lafan_obstacles6_subject5_p02"),
                (("walk", "stroll", "march"), "bn_dataset-2_walk_youthful_026"),
                (("recover", "balance", "stumble"), "lafan_fallAndGetUp3_subject1_p02"),
            )
            for kws, cid in preferred:
                if any(w in low for w in kws) and cid in ebank.clip_ids:
                    return ebank.get_clip(cid)
        return None

    def play_prompt_choreography(
        self,
        prompt: str,
        *,
        policy_key: str = "v4_pi_fast",
        seconds_per_move: float = 2.5,
    ) -> dict[str, Any]:
        """Plan and immediately stream a Prompt-to-Duck multi-clip choreography live at 50 Hz."""
        clean = prompt.strip()
        if not clean:
            raise ValueError("Choreography prompt cannot be empty.")
        max_frames = max(40, int(round(float(np.clip(seconds_per_move, 1.0, 5.0)) * 50.0)))
        bank = self._get_held_out_bank()
        base_plan = plan_choreography_from_prompt(clean, bank=bank, max_frames_per_clip=max_frames, bridge_frames=20)

        clips: list[MotionClipTrajectory] = []
        meta: list[tuple[str, str, str]] = []
        used: set[str] = set()
        for seg in base_plan.segments:
            cand = self._pick_expressive_clip_for_clause(seg.clause)
            if cand is not None and cand.clip_id not in used:
                clips.append(cand)
                meta.append((seg.clause, cand.clip_id, cand.category))
                used.add(cand.clip_id)
            else:
                c = bank.get_clip(seg.clip_id)
                clips.append(c)
                meta.append((seg.clause, c.clip_id, c.category))
                used.add(c.clip_id)

        traj, spans = stitch_clips_smoothly(clips, max_frames_per_clip=max_frames, bridge_frames=20, adaptive_bridge=True)
        segs = [
            {"clause": cl, "clip_id": cid, "category": cat, "start_frame": s, "end_frame": e}
            for (cl, cid, cat), (s, e) in zip(meta, spans)
        ]
        with self._lock:
            return self._start_motion_clip_unlocked(
                traj,
                label=clean,
                policy_key=policy_key,
                segments=segs,
            )

    def play_preset_motion(self, preset: str, *, policy_key: str = "v4_pi_fast") -> dict[str, Any]:
        """Play a bundled zero-shot preset clip immediately."""
        p = preset.strip().lower()
        if p == "dance":
            clip, _ = load_input_clip(preset="dance")
            assert clip is not None
            with self._lock:
                return self._start_motion_clip_unlocked(clip, label="MusePose Human Dance (Zero-Shot)", policy_key=policy_key)
        prompt_map = {
            "bow": "bow politely",
            "karate": "perform spin karate",
            "salsa": "dance salsa",
            "parkour": "dodge obstacles and sprint forward",
        }
        return self.play_prompt_choreography(prompt_map.get(p, p), policy_key=policy_key, seconds_per_move=3.0)

    def play_uploaded_motion(
        self,
        filename: str,
        raw_bytes: bytes,
        *,
        policy_key: str = "v4_pi_fast",
        max_duration_s: float = 10.0,
    ) -> dict[str, Any]:
        """Retarget and stream an uploaded `.bvh`, `.npz`, or `.mp4` file live on Microduck."""
        safe_name = Path(filename or "motion.bvh").name
        ext = Path(safe_name).suffix.lower()
        if ext not in (".bvh", ".npz", ".mp4", ".mov", ".webm", ".mkv", ".avi"):
            raise ValueError(f"Unsupported file type '{ext}'. Drop a .bvh, .npz, or .mp4 file.")
        if not raw_bytes:
            raise ValueError("Uploaded file is empty.")

        self._upload_status = f"Processing {safe_name}..."
        with tempfile.TemporaryDirectory(prefix="microduck_studio_up_") as tmp:
            tmp_dir = Path(tmp)
            in_file = tmp_dir / safe_name
            in_file.write_bytes(raw_bytes)
            try:
                clip, meta = load_input_clip(
                    input_path=in_file,
                    max_duration_s=max_duration_s,
                    work_dir=tmp_dir,
                )
            except Video2DuckError as exc:
                self._upload_status = f"Upload error: {exc}"
                raise ValueError(str(exc)) from exc
            if clip is None:
                raise ValueError(f"Could not extract motion trajectory from {safe_name}.")

        with self._lock:
            info = self._start_motion_clip_unlocked(
                clip,
                label=f"{safe_name} ({meta.get('input_type', ext.lstrip('.'))})",
                policy_key=policy_key,
            )
            self._upload_status = f"Playing {safe_name} ({clip.duration_s:.1f}s) on {info['policy']}"
            return info

    def stop_motion_playback(self) -> str:
        with self._lock:
            if self._active_motion is not None:
                lbl = self._active_motion.label
                self._active_motion = None
                self._handoff_to_brain_unlocked()
                self._append_thought(f"[Studio Motion] Stopped '{lbl}'; returned smoothly to Duck Brain v2.", kind="motion")
                return f"Stopped motion: {lbl}"
            return "No active motion playback."

    def start_recording(self) -> dict[str, Any]:
        with self._lock:
            self._rec_frames.clear()
            self._is_recording = True
            self._rec_started_s = self.sim_time_s
            self._append_thought("Recording started (25 FPS studio capture).", kind="arena")
            return {"recording": True, "message": "Recording started"}

    def stop_recording(self) -> dict[str, Any]:
        with self._lock:
            self._is_recording = False
            frames = list(self._rec_frames)
            self._rec_frames.clear()
        if not frames:
            return {"recording": False, "saved": None, "message": "No frames captured."}
        ts = time.strftime("%Y%m%d_%H%M%S")
        out_path = self.recordings_dir / f"microduck_studio_{ts}.mp4"
        _encode_rgb_frames_to_mp4(frames, out_path, fps=25)
        with self._lock:
            self._refresh_saved_recordings_unlocked()
            self._append_thought(f"Saved MP4 recording: {out_path.name} ({len(frames)} frames).", kind="arena")
        return {
            "recording": False,
            "saved": {
                "name": out_path.name,
                "frames": len(frames),
                "duration_s": round(len(frames) / 25.0, 2),
                "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
                "url": f"/api/recordings/{out_path.name}",
            },
            "message": f"Saved {out_path.name} ({len(frames) / 25.0:.1f}s)",
        }

    def _compute_tof_8x8_unlocked(self) -> np.ndarray:
        pos = self.data.xpos[self._trunk_bid].copy()
        rot = self.data.xmat[self._trunk_bid].reshape(3, 3)
        origin = pos + rot @ np.array([0.07, 0.0, 0.03], dtype=np.float64)
        grid = np.full((8, 8), 2.0, dtype=np.float32)
        geomgroup = np.ones(6, dtype=np.uint8)
        geomid = np.zeros(1, dtype=np.int32)

        for r in range(8):
            # Rows 0..6 look forward across the workshop; row 7 pitches down (-28 deg) for true tabletop cliff sensing!
            elev = math.radians(-28.0) if r == 7 else math.radians(12.0 - r * 3.0)
            for c in range(8):
                az = math.radians(24.0 - c * (48.0 / 7.0))
                local_dir = np.array([
                    math.cos(elev) * math.cos(az),
                    math.cos(elev) * math.sin(az),
                    math.sin(elev),
                ], dtype=np.float64)
                world_dir = rot @ local_dir
                world_dir /= max(1e-9, float(np.linalg.norm(world_dir)))
                dist = mujoco.mj_ray(
                    self.model, self.data, origin, world_dir, geomgroup, 1, self._trunk_bid, geomid
                )
                if dist >= 0.0:
                    grid[r, c] = float(np.clip(dist, 0.05, 2.0))
        return grid

    def _encode_jpg(self, rgb: np.ndarray, *, quality: int = 80) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
        return buf.getvalue()

    def _update_arena_camera_unlocked(self) -> None:
        tx, ty = float(self.data.xpos[self._trunk_bid][0]), float(self.data.xpos[self._trunk_bid][1])
        z_focus = 0.27 if self.human_partner.avatar.enabled else 0.16
        if self._cam_mode == "wide":
            self._arena_cam.lookat[:] = [0.22, 0.0, 0.26]
        elif self._cam_mode == "closeup":
            self._arena_cam.lookat[:] = [tx, ty, 0.17]
        else:
            self._arena_cam.lookat[:] = [0.65 * tx + 0.22, 0.65 * ty, z_focus]

    def _render_frames_unlocked(self) -> Optional[np.ndarray]:
        self._init_renderers_if_needed()
        if self._ren_arena is None:
            return None

        self._update_arena_camera_unlocked()
        self._ren_arena.update_scene(self.data, camera=self._arena_cam)
        arena_rgb = self._ren_arena.render().copy()
        self._last_arena_rgb = arena_rgb
        self._last_arena_jpg = self._encode_jpg(arena_rgb, quality=80)

        self._ren_arena.update_scene(self.data, camera="head_camera")
        eye_full = self._ren_arena.render().copy()
        eye_pil = Image.fromarray(eye_full).resize((384, 216), Image.BILINEAR)
        eye_rgb = np.asarray(eye_pil, dtype=np.uint8)

        draw = ImageDraw.Draw(eye_pil)

        def _label_pill(x: int, y: int, text: str, fg: tuple[int, int, int]) -> None:
            px = max(3, min(380 - 6 * len(text) - 8, x))
            py = max(3, y - 15)
            draw.rectangle([px - 2, py - 1, px + 6 * len(text) + 5, py + 12], fill=(16, 20, 28))
            draw.text((px + 1, py), text, fill=fg)

        vis = self._last_vision
        if vis.ball_bbox is not None:
            x1, y1, x2, y2 = vis.ball_bbox
            draw.rectangle([x1, y1, x2, y2], outline=(232, 155, 34), width=2)
            _label_pill(x1, y1, f"ball {vis.ball_range_m:.2f}m", (255, 224, 130))
        for det in vis.onnx_detections[:4]:
            x1, y1, x2, y2 = det["bbox"]
            draw.rectangle([x1, y1, x2, y2], outline=(52, 211, 153), width=2)
            _label_pill(x1, y1, f"{det['label']} {det['conf']:.2f}", (167, 243, 208))
        buf = io.BytesIO()
        eye_pil.save(buf, format="JPEG", quality=80)
        self._last_eyecam_jpg = buf.getvalue()
        return eye_rgb

    def _step_studio_motion_unlocked(self, obs: RobotObservation) -> np.ndarray:
        assert self._active_motion is not None
        mp = self._active_motion
        _, player = self._get_studio_player(mp.policy_key)
        done, tgt_raw, _ = player.step(
            obs.gyro_3,
            obs.grav_3,
            obs.qpos_15.astype(np.float32),
            self._motion_prev_qvel,
        )
        self._motion_prev_qvel = obs.qvel_15.astype(np.float32).copy()

        tgt15 = np.zeros(15, dtype=np.float64)
        if len(tgt_raw) >= 15:
            tgt15[:] = tgt_raw[:15]
        else:
            tgt15[:] = np.insert(tgt_raw[:14], 9, 0.0)

        if mp.blend_rem > 0 and mp.blend_from_tgt is not None:
            u = float(mp.blend_total - mp.blend_rem + 1) / float(max(1, mp.blend_total))
            alpha = u * u * u * (10.0 + u * (-15.0 + 6.0 * u))
            tgt15 = (1.0 - alpha) * mp.blend_from_tgt + alpha * tgt15
            mp.blend_rem -= 1

        # Smooth hardware-safe servo slew limiter (prevents >14 deg/tick jerks)
        delta = np.clip(tgt15 - self._last_applied_ctrl, -MAX_STUDIO_CTRL_SLEW_RAD, MAX_STUDIO_CTRL_SLEW_RAD)
        tgt15 = self._last_applied_ctrl + delta

        # Compute live 14-DOF tracking RMSE against the reference clip
        q_now_14 = np.delete(obs.qpos_15, 9)
        ref_idx = min(mp.frame_idx, mp.clip.num_frames - 1)
        q_ref_14 = mp.clip.qpos[ref_idx, 7:21]
        mp.rmse_sum += float(np.degrees(np.sqrt(np.mean((q_now_14 - q_ref_14) ** 2))))
        mp.rmse_count += 1
        mp.frame_idx += 1

        if done or mp.frame_idx >= mp.clip.num_frames - 1:
            mean_rmse = mp.rmse_sum / max(1, mp.rmse_count)
            self._append_thought(
                f"[Studio Motion] Finished '{mp.label}' (mean RMSE {mean_rmse:.2f} deg).",
                kind="motion",
            )
            self._active_motion = None
            self._handoff_to_brain_unlocked()
        return tgt15

    def step_once(self, *, force_render: bool = False) -> dict[str, Any]:
        """Run one deterministic 50 Hz physics + perception + Brain/Studio + AI Human tick."""
        with self._lock:
            if self._pending_env_switch is not None:
                target_env = self._pending_env_switch
                self._pending_env_switch = None
                self._apply_env_switch_unlocked(target_env)

            self.sim_time_s += DT_CTRL
            self.step_count += 1

            # Sync Microduck's 2D pose into its Allocentric Spatial Cognitive Map
            duck_pos = self.data.xpos[self._trunk_bid]
            rot_now = self.data.xmat[self._trunk_bid].reshape(3, 3)
            duck_yaw = math.atan2(float(rot_now[1, 0]), float(rot_now[0, 0]))
            self.runtime.world.sync_world_pose(float(duck_pos[0]), float(duck_pos[1]), duck_yaw, now_s=self.sim_time_s)

            # Update embodied AI Human Scene Partner kinematics + person perception + story loop
            if self.human_partner.avatar.enabled:
                self.human_partner.avatar.step_kinematics(DT_CTRL, float(duck_pos[0]), float(duck_pos[1]), self.sim_time_s)
                self._sync_human_avatar_unlocked()
                av = self.human_partner.avatar
                dhx = av.x - float(duck_pos[0])
                dhy = av.y - float(duck_pos[1])
                h_range = math.hypot(dhx, dhy)
                h_bearing = (math.atan2(dhy, dhx) - duck_yaw + math.pi) % (2.0 * math.pi) - math.pi
                in_fov = abs(h_bearing) <= math.radians(78.0) and h_range <= 2.6
                if self.step_count % 5 == 1:
                    self.runtime.world.update_person_sighting(
                        raw_detected=in_fov,
                        bearing_rad=h_bearing,
                        range_m=h_range,
                        waving=av.is_waving(self.sim_time_s),
                        now_s=self.sim_time_s,
                    )
                if self.step_count % 10 == 0 and self._active_motion is None:
                    self.human_partner.maybe_schedule_turn(
                        self._build_human_context_unlocked(),
                        now_s=self.sim_time_s,
                    )
                directive = self.human_partner.pop_ready_directive(self.sim_time_s)
                if directive is not None:
                    should_roll = self.human_partner.apply_human_action(
                        directive.human_action,
                        float(duck_pos[0]),
                        float(duck_pos[1]),
                        self.sim_time_s,
                    )
                    if should_roll:
                        self._human_roll_ball_unlocked()
                    # Let Microduck localize the speaking Human's voice bearing & conversational tone!
                    self.runtime.world.last_partner_tone = directive.tone_tag  # type: ignore[attr-defined]
                    self.runtime.world.update_heard_audio(
                        utterance=directive.utterance,
                        bearing_rad=h_bearing,
                        timestamp_s=self.sim_time_s,
                    )
                    self.runtime.world.spatial_map.observe_landmark("person", h_bearing, h_range, self.sim_time_s)
                    self._append_thought(f'Human ({directive.tone_tag}): "{directive.utterance}"', kind="human")
                    cmd_to_duck = directive.duck_command or directive.utterance
                    self.runtime.inject_verbal_text(cmd_to_duck)
            elif self.step_count % 10 == 1:
                self.runtime.world.update_person_sighting(raw_detected=False, now_s=self.sim_time_s)

            if self.step_count % 5 == 1:
                rot_tof = self.data.xmat[self._trunk_bid].reshape(3, 3)
                gz_tof = float((rot_tof.T @ WORLD_DOWN)[2])
                # Skip trunk-mounted ToF obstacle/cliff updates while tilted/inverted mid-somersault
                if gz_tof < -0.82:
                    self._last_tof_matrix = self._compute_tof_8x8_unlocked()
                    dist_mm = (self._last_tof_matrix * 1000.0).astype(np.int32).flatten().tolist()
                    self.runtime.world.update_from_tof_frame({"rows": 8, "cols": 8, "distance_mm": dist_mm})
                self.runtime.world.update_battery_voltage(
                    7.85 - 0.12 * min(1.0, abs(float(self.data.qvel[self._trunk_vadr])))
                )

            should_render_rec = self._is_recording and (self.step_count % 2 == 0)
            if self._enable_render and (force_render or self.step_count % 10 == 1):
                eye_rgb = self._render_frames_unlocked()
                if eye_rgb is not None:
                    self._last_vision = self.vision.analyze(eye_rgb)
                    self.runtime.world.update_visual_tracking(
                        target_locked=self._last_vision.ball_visible,
                        bearing_rad=self._last_vision.ball_bearing_rad,
                        range_m=self._last_vision.ball_range_m,
                        now_s=self.sim_time_s,
                    )
            elif self._enable_render and (should_render_rec or self.step_count % 4 == 0):
                self._render_frames_unlocked()

            if self._is_recording and self._last_arena_rgb is not None and (force_render or self.step_count % 2 == 0):
                if len(self._rec_frames) < MAX_RECORDING_FRAMES:
                    self._rec_frames.append(self._last_arena_rgb.copy())

            rot = self.data.xmat[self._trunk_bid].reshape(3, 3)
            grav_3 = (rot.T @ WORLD_DOWN).astype(np.float32)
            gyro_3 = self.data.qvel[self._trunk_vadr + 3 : self._trunk_vadr + 6].astype(np.float32)
            obs = RobotObservation(
                qpos_15=self.data.qpos[self._qadr].astype(np.float64),
                qvel_15=self.data.qvel[self._dadr].astype(np.float64),
                gyro_3=gyro_3,
                grav_3=grav_3,
                now_s=self.sim_time_s,
            )

            if self._active_motion is not None:
                ctrl_target = self._step_studio_motion_unlocked(obs)
            else:
                res = self.runtime.step_tick(obs)
                self._last_tick_res = res
                ctrl_target = res.ctrl_target_15

                step_sig = f"{res.decision.active_objective.title}:{res.decision.active_step.kind}"
                if step_sig != self._last_logged_step:
                    self._last_logged_step = step_sig
                    self._append_thought(
                        f"[{res.active_policy_name}] {res.decision.active_objective.title} -> {res.decision.active_step.kind}"
                    )
                for vr in res.verbal_replies:
                    if vr.reply_text:
                        self._append_thought(f'Duck: "{vr.reply_text}"', kind="speech")
                        if self.human_partner.avatar.enabled:
                            self.human_partner.record_duck_reply(vr.reply_text, res.decision.mood, self.sim_time_s)

            self._last_applied_ctrl = ctrl_target.copy()
            self.data.ctrl[:15] = ctrl_target
            for _ in range(4):
                mujoco.mj_step(self.model, self.data)

            return self.get_telemetry_snapshot()

    def handle_command(self, text: str) -> str:
        """Process a natural-language user command through Executive v3 + Duck Brain v2."""
        clean = text.strip()
        if not clean:
            return "Empty command ignored."
        with self._lock:
            if self._active_motion is not None and not clean.lower().startswith("what "):
                self._active_motion = None
                self._handoff_to_brain_unlocked()
            routed_text, _ = self.executive.route_command(clean)
            self._append_thought(f'User: "{clean}"', kind="user")
            self.runtime.inject_verbal_text(routed_text)
        return f"Queued ({self.executive.backend}): {routed_text}"

    def handle_arena_action(self, payload: dict[str, Any]) -> str:
        """Apply an interactive workshop arena or camera action."""
        action = str(payload.get("action", "")).lower()
        with self._lock:
            if action == "move_ball":
                x = float(payload.get("x", 0.45))
                y = float(payload.get("y", 0.0))
                self._place_ball_unlocked(x, y)
                mujoco.mj_forward(self.model, self.data)
                self._append_thought(f"Red ball relocated to ({x:.2f}, {y:.2f}) m.", kind="arena")
                return f"Moved red ball to ({x:.2f}, {y:.2f})"
            if action == "nudge_duck":
                vx = float(np.clip(payload.get("vx", 0.0), -0.35, 0.35))
                vy = float(np.clip(payload.get("vy", 0.22), -0.35, 0.35))
                self.data.qvel[self._trunk_vadr] += vx
                self.data.qvel[self._trunk_vadr + 1] += vy
                self._append_thought(f"Applied push impulse ({vx:+.2f}, {vy:+.2f}) m/s.", kind="arena")
                return f"Applied push impulse ({vx:+.2f}, {vy:+.2f}) m/s"
            if action == "rebuild_tower":
                self._rebuild_tower_unlocked()
                mujoco.mj_forward(self.model, self.data)
                self._append_thought("Rebuilt 6-block wooden goal tower.", kind="arena")
                return "Tower rebuilt"
            if action == "toggle_pause":
                self.paused = not self.paused
                return "Paused" if self.paused else "Resumed"
            if action == "reset":
                self.reset_arena()
                return "Arena reset"
            if action == "toggle_mic":
                return self.toggle_microphone(not self._mic_active)
            if action == "cam_preset":
                preset = str(payload.get("preset", "follow")).lower()
                if preset == "wide":
                    self._cam_mode = "wide"
                    self._arena_cam.distance = 2.35
                    self._arena_cam.elevation = -26.0
                    self._arena_cam.azimuth = 124.0
                elif preset == "closeup":
                    self._cam_mode = "closeup"
                    self._arena_cam.distance = 0.72
                    self._arena_cam.elevation = -14.0
                    self._arena_cam.azimuth = 148.0
                elif preset == "orbit_left":
                    self._arena_cam.azimuth = (self._arena_cam.azimuth - 25.0) % 360.0
                elif preset == "orbit_right":
                    self._arena_cam.azimuth = (self._arena_cam.azimuth + 25.0) % 360.0
                elif preset == "zoom_in":
                    self._arena_cam.distance = max(0.45, self._arena_cam.distance - 0.20)
                elif preset == "zoom_out":
                    self._arena_cam.distance = min(3.10, self._arena_cam.distance + 0.22)
                else:
                    self._cam_mode = "follow"
                    self._arena_cam.distance = 1.24
                    self._arena_cam.elevation = -21.0
                    self._arena_cam.azimuth = 132.0
                return f"Camera: {preset}"
        return f"Unknown arena action: {action}"

    def toggle_microphone(self, enable: bool) -> str:
        if enable and not self._mic_active:
            try:
                self.runtime.audio_bus.start_microphone()
                self._mic_active = True
                self._append_thought("Live microphone listening enabled.", kind="arena")
                return "Microphone started"
            except Exception as exc:
                self._mic_active = False
                return f"Microphone unavailable: {exc}"
        if not enable and self._mic_active:
            self.runtime.audio_bus.stop_microphone()
            self._mic_active = False
            return "Microphone stopped"
        return "Microphone unchanged"

    def _count_intact_blocks_unlocked(self) -> int:
        intact = 0
        for _, orig_pos, fadr, _ in self._block_fadrs:
            cur = self.data.qpos[fadr : fadr + 3]
            if float(np.linalg.norm(cur - np.array(orig_pos))) < 0.045:
                intact += 1
        return intact

    def get_telemetry_snapshot(self) -> dict[str, Any]:
        with self._lock:
            res = self._last_tick_res
            w = self.runtime.world
            mp = self._active_motion
            ball_xyz = [round(float(v), 3) for v in self.data.qpos[self._ball_fadr : self._ball_fadr + 3]]
            duck_xyz = [round(float(v), 3) for v in self.data.xpos[self._trunk_bid]]
            rot = self.data.xmat[self._trunk_bid].reshape(3, 3)
            g_z = float((rot.T @ WORLD_DOWN)[2])
            tilt_deg = round(math.degrees(math.acos(float(np.clip(-g_z, -1.0, 1.0)))), 1)

            next_step = None
            if res is not None:
                obj = res.decision.active_objective
                if obj.step_index + 1 < len(obj.steps):
                    next_step = obj.steps[obj.step_index + 1].kind

            motion_info = None
            if mp is not None:
                active_seg = mp.segments[0]["clip_id"] if mp.segments else mp.clip.clip_id
                for seg in mp.segments:
                    if seg["start_frame"] <= mp.frame_idx <= seg["end_frame"]:
                        active_seg = f"{seg['clause']} ({seg['clip_id']})"
                        break
                motion_info = {
                    "active": True,
                    "label": mp.label,
                    "policy": mp.policy_key,
                    "frame": mp.frame_idx,
                    "total_frames": mp.clip.num_frames,
                    "progress_pct": round(100.0 * mp.frame_idx / max(1, mp.clip.num_frames - 1), 1),
                    "mean_rmse_deg": round(mp.rmse_sum / max(1, mp.rmse_count), 2),
                    "active_segment": active_seg,
                }

            return {
                "sim_time_s": round(self.sim_time_s, 2),
                "step_count": self.step_count,
                "paused": self.paused,
                "fps": round(self.fps, 1),
                "mic_active": self._mic_active,
                "active_policy": f"DuckMotion Studio ({mp.policy_key})" if mp is not None else (res.active_policy_name if res is not None else "Locomotion RL"),
                "active_model": STUDIO_POLICIES[mp.policy_key][0] if mp is not None else (res.active_policy_model if res is not None else "velocity_mouth_v1 · 50 Hz"),
                "objective": f"Motion: {mp.label}" if mp is not None else (res.decision.active_objective.title if res is not None else "IDLE"),
                "current_step": f"FRAME {mp.frame_idx}/{mp.clip.num_frames}" if mp is not None else (res.decision.active_step.kind if res is not None else "IDLE_WAIT"),
                "next_step": "RETURN_TO_BRAIN" if mp is not None else (next_step or "AUTONOMOUS_SCAN"),
                "mood": "PERFORMING" if mp is not None else (res.decision.mood if res is not None else "CURIOUS"),
                "balance_arrest": bool(res.balance_arrest_active) if (res is not None and mp is None) else False,
                "tilt_deg": tilt_deg,
                "battery_v": round(float(w.battery_volts), 2),
                "slm_backend": self.executive.backend,
                "slm_latency_ms": self.executive.last_latency_ms,
                "vision_backend": self.vision.backend,
                "vision_ms": self._last_vision.inference_ms,
                "ball_visible": bool(self._last_vision.ball_visible),
                "ball_range_m": round(float(self._last_vision.ball_range_m), 2),
                "onnx_detections": self._last_vision.onnx_detections[:4],
                "tof_left_m": round(float(w.tof_left_clearance_m), 2),
                "tof_center_m": round(float(w.tof_center_clearance_m), 2),
                "tof_right_m": round(float(w.tof_right_clearance_m), 2),
                "tof_matrix": np.round(self._last_tof_matrix, 2).tolist(),
                "duck_xyz": duck_xyz,
                "ball_xyz": ball_xyz,
                "tower_intact": self._count_intact_blocks_unlocked(),
                "thoughts": list(self._thought_log[-10:]),
                "motion": motion_info,
                "upload_status": self._upload_status,
                "recording": self._is_recording,
                "recording_frames": len(self._rec_frames),
                "recording_s": round(len(self._rec_frames) / 25.0, 1),
                "recordings": list(self._saved_recordings),
                "environment_key": self.environment_key,
                "environment_label": STUDIO_ENVIRONMENTS[self.environment_key]["label"],
                "environments": [
                    {"key": k, "label": v["label"], "subtitle": v["subtitle"]}
                    for k, v in STUDIO_ENVIRONMENTS.items()
                ],
                "spatial_map": w.spatial_map.to_snapshot(self.sim_time_s),
                "telemetry_ledger": self.runtime.mind.telemetry_ledger.summary(),
                "episodic_memory": self.runtime.mind.episodic_memory.snapshot(),
                "drives": self.runtime.mind.drives.to_dict(),
                "human": self.human_partner.get_state_snapshot(self.sim_time_s),
            }

    def get_arena_jpeg(self) -> bytes:
        with self._lock:
            if not self._last_arena_jpg and self._enable_render and self._thread is None:
                self._render_frames_unlocked()
            return self._last_arena_jpg

    def get_eyecam_jpeg(self) -> bytes:
        with self._lock:
            if not self._last_eyecam_jpg and self._enable_render and self._thread is None:
                self._render_frames_unlocked()
            return self._last_eyecam_jpg

    def start_background_loop(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop_evt.clear()

        def _loop() -> None:
            t_last = time.perf_counter()
            first = True
            try:
                while not self._stop_evt.is_set():
                    t0 = time.perf_counter()
                    if not self.paused or first:
                        self.step_once(force_render=first)
                        first = False
                        dt = max(1e-4, time.perf_counter() - t_last)
                        self.fps = 0.9 * self.fps + 0.1 * (1.0 / dt)
                        t_last = time.perf_counter()
                    sleep_s = DT_CTRL - (time.perf_counter() - t0)
                    if sleep_s > 0.001:
                        time.sleep(sleep_s)
            finally:
                with self._lock:
                    if self._ren_arena is not None:
                        self._ren_arena.close()
                        self._ren_arena = None

        self._thread = threading.Thread(target=_loop, daemon=True, name="microduck-live-sandbox")
        self._thread.start()

    def close(self) -> None:
        self._stop_evt.set()
        if self._thread is not None:
            self._thread.join(timeout=2.0)
        if self._mic_active:
            self.toggle_microphone(False)
        with self._lock:
            if self._ren_arena is not None:
                self._ren_arena.close()
                self._ren_arena = None


SANDBOX_HTML = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8" />
<meta name="viewport" content="width=device-width,initial-scale=1" />
<title>Microduck Interactive Studio</title>
<style>
  :root {
    --bg: #FAF8F4; --surface: #FFFFFF; --tint: #F3EFE7;
    --ink: #171A1F; --muted: #555D6B; --border: #E5DED1;
    --accent: #E89B22; --accent-ink: #8C5000; --crimson: #C9382C;
    --pass: #1C7C54; --teal: #1D6E7A; --indigo: #3F51B5;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: Inter, system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--ink); font-size: 14px; }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 10px;
    padding: 12px 20px; background: var(--surface); border-bottom: 1px solid var(--border);
  }
  .brand { font-weight: 700; font-size: 17px; letter-spacing: -0.02em; display: flex; align-items: center; gap: 10px; }
  .dot { width: 11px; height: 11px; border-radius: 3px; background: linear-gradient(135deg, var(--accent), var(--crimson)); }
  .header-right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .policy-pill {
    padding: 5px 10px; border-radius: 6px; background: var(--tint); border: 1px solid transparent;
    font-weight: 600; font-size: 12px; color: var(--accent-ink); user-select: none;
  }
  .btn {
    border: 1px solid var(--border); background: var(--surface); color: var(--ink);
    padding: 7px 11px; border-radius: 8px; font-weight: 600; font-size: 12.5px; cursor: pointer;
    transition: border-color 140ms ease, background-color 140ms ease, color 140ms ease;
  }
  .btn:hover { border-color: var(--ink); }
  .btn-sm { padding: 5px 9px; font-size: 12px; }
  .btn-primary { background: var(--accent); border-color: var(--accent); color: var(--ink); }
  .btn-danger { background: var(--crimson); border-color: var(--crimson); color: #fff; }
  .btn-rec { background: #FFF5F5; border-color: #E7A19B; color: var(--crimson); }
  .btn-rec.is-rec { background: var(--crimson); border-color: var(--crimson); color: #fff; }
  .btn-human { background: #EEF7F8; border-color: #9CC8CE; color: var(--teal); }
  .btn-human.is-on { background: var(--teal); border-color: var(--teal); color: #fff; }
  .btn.is-active { background: var(--ink); border-color: var(--ink); color: #fff; }
  main { max-width: 1360px; margin: 0 auto; padding: 16px 20px 28px; display: grid; grid-template-columns: 1.44fr 1fr; gap: 16px; }
  @media (max-width: 1020px) { main { grid-template-columns: 1fr; } }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 15px; }
  .card h2 { margin: 0 0 10px; font-size: 14px; letter-spacing: -0.01em; display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
  .sub { font-size: 12px; color: var(--muted); font-weight: 500; }
  .cams { display: grid; grid-template-columns: 1.45fr 1fr; gap: 12px; align-items: start; }
  @media (max-width: 680px) { .cams { grid-template-columns: 1fr; } }
  .cam-box { border: 1px solid var(--border); border-radius: 10px; overflow: hidden; background: var(--surface); }
  .cam-box img { width: 100%; aspect-ratio: 16 / 9; object-fit: cover; display: block; background: #14171D; }
  .cam-cap { padding: 7px 10px; background: var(--tint); font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
  .cam-bar { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 9px; align-items: center; }
  .env-bar { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 8px; padding-top: 8px; border-top: 1px dashed var(--border); align-items: center; }
  .mode-tabs { display: flex; gap: 6px; border-bottom: 1px solid var(--border); margin-bottom: 13px; padding-bottom: 9px; flex-wrap: wrap; }
  .mode-tab {
    background: var(--tint); border: 1px solid var(--border); color: var(--muted);
    padding: 7px 12px; border-radius: 8px; font-weight: 600; font-size: 12.5px; cursor: pointer;
  }
  .mode-tab.is-active { background: var(--ink); border-color: var(--ink); color: #fff; }
  .tab-pane { display: none; }
  .tab-pane.is-active { display: block; }
  .cmd-form { display: flex; gap: 8px; margin-bottom: 10px; flex-wrap: wrap; }
  .cmd-form input, .cmd-form select {
    padding: 8px 11px; border: 1px solid var(--border); border-radius: 8px;
    font-size: 13px; background: var(--bg); color: var(--ink);
  }
  .cmd-form input { flex: 1; min-width: 200px; }
  .quick-row { display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 9px; }
  .progress-box {
    margin-top: 10px; padding: 10px 12px; border-radius: 10px;
    background: #FFF9EE; border: 1px solid #F0D098; font-size: 12px;
  }
  .progress-track { height: 7px; background: #E9DEC9; border-radius: 4px; overflow: hidden; margin: 6px 0; }
  .progress-fill { height: 100%; background: var(--accent); width: 0%; transition: width 120ms linear; }
  .dropzone {
    border: 2px dashed #CFC5B4; border-radius: 12px; padding: 18px 14px;
    text-align: center; background: var(--bg); cursor: pointer; margin-bottom: 12px;
    transition: border-color 140ms ease, background-color 140ms ease;
  }
  .dropzone.is-over { border-color: var(--accent-ink); background: #FFF8EC; }
  .dropzone strong { display: block; margin-bottom: 4px; }
  .rec-list { margin-top: 10px; display: flex; flex-direction: column; gap: 6px; }
  .rec-item {
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
    padding: 7px 10px; border: 1px solid var(--border); border-radius: 8px; background: var(--bg); font-size: 12px;
  }
  .rec-item a { color: var(--accent-ink); font-weight: 600; text-decoration: none; }
  .stats { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 8px; margin-bottom: 11px; }
  .stat { background: var(--tint); border: 1px solid var(--border); border-radius: 10px; padding: 8px 10px; min-width: 0; }
  .stat .k { font-size: 11px; color: var(--muted); }
  .stat .v { font-size: 12.5px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; word-break: break-word; line-height: 1.3; }
  .kpi-row { display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 7px; margin-bottom: 11px; }
  .kpi { background: #FAF8F4; border: 1px solid var(--border); border-radius: 9px; padding: 7px 9px; }
  .kpi .k { font-size: 10.5px; color: var(--muted); }
  .kpi .v { font-size: 14px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; }
  .drives-row { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: 11px; }
  .drive-item { font-size: 11px; color: var(--muted); }
  .drive-bar { height: 5px; background: #E6DFD3; border-radius: 3px; overflow: hidden; margin-top: 3px; }
  .drive-fill { height: 100%; background: var(--accent); width: 50%; transition: width 180ms ease; }
  .spatial-wrap { display: grid; grid-template-columns: 1fr 122px; gap: 12px; align-items: start; margin-bottom: 12px; }
  @media (max-width: 580px) { .spatial-wrap { grid-template-columns: 1fr; } }
  .map-box { border: 1px solid var(--border); border-radius: 10px; background: #141921; padding: 8px; }
  .map-box canvas { width: 100%; max-width: 248px; aspect-ratio: 1 / 1; display: block; margin: 0 auto; border-radius: 6px; }
  .map-legend { display: flex; flex-wrap: wrap; gap: 8px; justify-content: center; margin-top: 6px; font-size: 10.5px; color: #C8D1DC; }
  .lg-dot { display: inline-block; width: 8px; height: 8px; border-radius: 2px; margin-right: 3px; vertical-align: middle; }
  .tof-grid { display: grid; grid-template-columns: repeat(8, 1fr); gap: 2px; aspect-ratio: 1 / 1; }
  .tof-cell { border-radius: 3px; font-size: 0; }
  .thoughts {
    max-height: 155px; overflow-y: auto; border: 1px solid var(--border); border-radius: 10px;
    padding: 8px 10px; background: var(--bg); font-family: ui-monospace, Consolas, monospace; font-size: 11.5px;
  }
  .thought-line { padding: 3px 0; border-bottom: 1px dashed var(--border); }
  .thought-line:last-child { border-bottom: none; }
  .story-banner {
    background: #EEF7F8; border: 1px solid #B7DCE0; border-radius: 10px; padding: 9px 12px;
    margin-bottom: 10px; font-size: 12px; display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap;
  }
  .dialogue-feed {
    max-height: 280px; overflow-y: auto; border: 1px solid var(--border); border-radius: 10px;
    padding: 9px 11px; background: var(--bg); display: flex; flex-direction: column; gap: 7px;
  }
  .dlg-msg { padding: 7px 10px; border-radius: 9px; font-size: 12.5px; line-height: 1.4; border: 1px solid var(--border); }
  .dlg-msg.human { background: #FFFFFF; border-left: 3px solid var(--teal); }
  .dlg-msg.duck { background: #FFF9EC; border-left: 3px solid var(--accent); }
  .dlg-meta { display: flex; align-items: center; gap: 6px; font-size: 11px; color: var(--muted); margin-bottom: 3px; flex-wrap: wrap; }
  .tone-tag { padding: 1px 6px; border-radius: 4px; font-weight: 700; font-size: 10px; text-transform: uppercase; background: #EAE4D8; color: var(--ink); }
  .tone-tag.comedy { background: #FFF0C2; color: #7C4A00; }
  .tone-tag.drama { background: #FCE0DD; color: #8B1E17; }
  .tone-tag.twist { background: #E3E0FC; color: #31258A; }
  .tone-tag.coach { background: #D8F0E5; color: #12563A; }
  .tone-tag.heartfelt { background: #FCE6F1; color: #8A1E55; }
  .stage-dir { font-style: italic; font-size: 11px; color: var(--muted); margin-top: 3px; }
  details.llm-cfg { margin: 8px 0; padding: 8px 10px; border: 1px solid var(--border); border-radius: 9px; background: var(--bg); font-size: 12px; }
  details.llm-cfg summary { cursor: pointer; font-weight: 600; color: var(--muted); }
  .cfg-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 7px; margin-top: 8px; }
  .cfg-grid input, .cfg-grid select { padding: 6px 9px; border: 1px solid var(--border); border-radius: 7px; font-size: 12px; background: #fff; }
</style>
</head>
<body>
<header>
  <div class="brand"><span class="dot"></span>Microduck Interactive Studio</div>
  <div class="header-right">
    <span class="policy-pill" id="policy-badge">Policy: Locomotion RL</span>
    <button class="btn btn-human" id="human-header-btn" type="button">AI Human: OFF</button>
    <button class="btn btn-rec" id="record-btn" type="button">Record MP4</button>
    <button class="btn" id="pause-btn" type="button">Pause</button>
    <button class="btn" id="reset-btn" type="button">Reset</button>
    <button class="btn btn-danger" id="estop-btn" type="button">E-STOP</button>
  </div>
</header>
<main>
  <section style="display:flex;flex-direction:column;gap:15px;">
    <div class="card">
      <h2>Live 50 Hz MuJoCo Views <span class="sub" id="fps-readout">50.0 Hz</span></h2>
      <div class="cams">
        <div class="cam-box">
          <img id="arena-img" src="/api/frame/arena.jpg" alt="3rd-person MuJoCo arena" />
          <div class="cam-cap"><span id="env-caption">Sunlit Workshop</span><span id="tower-readout">Tower: 6/6</span></div>
        </div>
        <div class="cam-box">
          <img id="eye-img" src="/api/frame/eyecam.jpg" alt="Microduck Eye Cam with live ONNX detections" />
          <div class="cam-cap"><span>Eye Cam (RGB + ONNX)</span><span id="vision-readout">scanning</span></div>
        </div>
      </div>
      <div class="cam-bar">
        <span class="sub" style="margin-right:2px;">Cam:</span>
        <button class="btn btn-sm" type="button" data-cam="follow">Follow</button>
        <button class="btn btn-sm" type="button" data-cam="wide">Wide</button>
        <button class="btn btn-sm" type="button" data-cam="closeup">Close-Up</button>
        <button class="btn btn-sm" type="button" data-cam="orbit_left">Orbit L</button>
        <button class="btn btn-sm" type="button" data-cam="orbit_right">Orbit R</button>
        <button class="btn btn-sm" type="button" data-cam="zoom_in">Zoom +</button>
        <button class="btn btn-sm" type="button" data-cam="zoom_out">Zoom -</button>
      </div>
      <div class="env-bar">
        <span class="sub" style="margin-right:2px;">Environment:</span>
        <button class="btn btn-sm is-active" type="button" data-env="workshop">Sunlit Workshop</button>
        <button class="btn btn-sm" type="button" data-env="slalom">Slalom &amp; Ramp</button>
        <button class="btn btn-sm" type="button" data-env="living_room">Living Room</button>
        <button class="btn btn-sm" type="button" data-env="soccer_pitch">Soccer Pitch</button>
      </div>
    </div>

    <div class="card">
      <div class="mode-tabs" role="tablist">
        <button class="mode-tab is-active" type="button" role="tab" data-tab="brain">1. Duck Brain</button>
        <button class="mode-tab" type="button" role="tab" data-tab="human">2. AI Human Story</button>
        <button class="mode-tab" type="button" role="tab" data-tab="prompt">3. Prompt-to-Duck</button>
        <button class="mode-tab" type="button" role="tab" data-tab="drop">4. Drop File &amp; MP4s</button>
      </div>

      <div class="tab-pane is-active" id="pane-brain">
        <form class="cmd-form" id="cmd-form">
          <input id="cmd-input" type="text" placeholder="Type a mission or question: kick the ball, explore the room, what have you mapped?" autocomplete="off" />
          <button class="btn btn-primary" type="submit">Send</button>
        </form>
        <div class="quick-row">
          <button class="btn" type="button" data-cmd="do a somersault">Somersault + Bow</button>
          <button class="btn" type="button" data-cmd="kick the red ball">Kick Red Ball</button>
          <button class="btn" type="button" data-cmd="explore the room">Explore Frontier</button>
          <button class="btn" type="button" data-cmd="take a bow">Bow</button>
          <button class="btn" type="button" data-cmd="what have you mapped and where is the ball?">Ask Memory</button>
          <button class="btn" type="button" data-arena="nudge_duck">Push Test</button>
          <button class="btn" type="button" data-arena="move_ball_left">Move Ball Left</button>
          <button class="btn" type="button" data-arena="rebuild_tower">Rebuild Tower</button>
        </div>
        <div class="sub" id="cmd-status">Ready for live interaction.</div>
      </div>

      <div class="tab-pane" id="pane-human">
        <div class="story-banner">
          <div>
            <strong id="story-title">Noir Detective &amp; The Slightly Goofy Sidekick</strong>
            <div class="sub" id="story-hook">Toggle the embodied AI Human ON to converse, instruct, and improvise stories with Microduck.</div>
          </div>
          <span class="sub" id="human-backend-pill">Engine: local_improv</span>
        </div>
        <div class="quick-row">
          <button class="btn btn-human" id="human-toggle-btn" type="button">Turn AI Human ON</button>
          <button class="btn btn-sm" type="button" data-hmode="random_mix">Random Mix</button>
          <button class="btn btn-sm" type="button" data-hmode="comedy">Comedy</button>
          <button class="btn btn-sm" type="button" data-hmode="drama">Drama</button>
          <button class="btn btn-sm" type="button" data-hmode="coach">Coach</button>
          <button class="btn btn-sm btn-primary" id="human-next-btn" type="button">Next Story Beat</button>
          <button class="btn btn-sm" id="human-roll-btn" type="button">Roll Ball</button>
          <button class="btn btn-sm" id="human-reset-btn" type="button">New Story</button>
        </div>
        <details class="llm-cfg">
          <summary>LLM Reasoning Engine Settings (Gemini API / Local Ollama / Offline Improv)</summary>
          <div class="cfg-grid">
            <select id="human-backend-sel">
              <option value="auto">Auto (Gemini -> Local LLM -> Improv)</option>
              <option value="local_improv">Built-in Physics Improv Director</option>
              <option value="gemini">Google Gemini API (gemini-2.5-flash)</option>
              <option value="openai_compat">Local OpenAI-Compat / Ollama URL</option>
            </select>
            <input id="human-api-key" type="password" placeholder="Optional Gemini / LLM API key (in-memory)" />
            <input id="human-llm-url" type="text" placeholder="Optional URL: http://localhost:11434/v1" />
            <button class="btn btn-sm btn-primary" id="human-save-cfg" type="button">Apply LLM Settings</button>
          </div>
        </details>
        <div class="dialogue-feed" id="dialogue-feed">
          <span class="sub">Turn AI Human ON to spawn the scene partner in MuJoCo and start an improv / training conversation.</span>
        </div>
      </div>

      <div class="tab-pane" id="pane-prompt">
        <form class="cmd-form" id="choreo-form">
          <input id="choreo-input" type="text" value="bow politely, dance salsa, perform spin karate, then sprint forward" placeholder="Type any sequence: bow, salsa, spin karate, sprint..." autocomplete="off" />
          <select id="choreo-policy" aria-label="DuckMotion Policy">
            <option value="v4_pi_fast">v4_pi_fast (521 KiB · 41 kHz)</option>
            <option value="v5_expressive">v5_expressive (126-D Contact)</option>
            <option value="v4_mouth_v1">v4_mouth_v1 (124-D Teacher)</option>
          </select>
          <button class="btn btn-primary" type="submit">Run Live</button>
          <button class="btn" id="stop-motion-btn" type="button">Stop Motion</button>
        </form>
        <div class="quick-row">
          <button class="btn btn-sm" type="button" data-choreo="bow politely, dance salsa, perform spin karate, then sprint forward">Bow -> Salsa -> Karate -> Sprint</button>
          <button class="btn btn-sm" type="button" data-choreo="wave hello, walk forward, celebrate with disco dance, then bow">Wave -> Walk -> Disco -> Bow</button>
          <button class="btn btn-sm" type="button" data-choreo="perform spin karate, recover balance, then bow politely">Karate -> Balance -> Bow</button>
        </div>
        <div class="sub" id="choreo-status">Chains unseen 3-dataset mocap clips live at 50 Hz.</div>
        <div class="progress-box" id="motion-progress" hidden>
          <div style="display:flex;justify-content:space-between;gap:8px;flex-wrap:wrap;">
            <strong id="motion-seg-label">Playing clip</strong>
            <span id="motion-rmse-label">RMSE: 0.0 deg</span>
          </div>
          <div class="progress-track"><div class="progress-fill" id="motion-bar"></div></div>
        </div>
      </div>

      <div class="tab-pane" id="pane-drop">
        <div class="dropzone" id="motion-dropzone">
          <strong>Drop a .bvh, .npz, or .mp4 file here (or click to browse)</strong>
          <span class="sub">Retargets zero-shot and plays live on Microduck at 50 Hz</span>
          <input id="motion-file-input" type="file" accept=".bvh,.npz,.mp4,.mov,.webm" hidden />
        </div>
        <div class="quick-row">
          <span class="sub" style="align-self:center;">Quick zero-shot clips:</span>
          <button class="btn btn-sm" type="button" data-preset="dance">MusePose Dance</button>
          <button class="btn btn-sm" type="button" data-preset="karate">Spin Karate</button>
          <button class="btn btn-sm" type="button" data-preset="salsa">Salsa Dance</button>
          <button class="btn btn-sm" type="button" data-preset="parkour">Parkour Sprint</button>
        </div>
        <div class="sub" id="upload-status">Ready to drop .bvh, .npz, or .mp4 files.</div>
        <div style="margin-top:12px;">
          <strong style="font-size:13px;">Saved Studio MP4 Recordings</strong>
          <div class="rec-list" id="recordings-list"><span class="sub">Click "Record MP4" in the header to capture a video.</span></div>
        </div>
      </div>
    </div>
  </section>

  <section style="display:flex;flex-direction:column;gap:15px;">
    <div class="card">
      <h2>
        2D Spatial Cognitive Map &amp; Observable KPIs
        <span><a href="/api/telemetry_export" download style="font-size:12px;color:var(--accent-ink);text-decoration:none;font-weight:600;">Export JSON</a></span>
      </h2>
      <div class="kpi-row">
        <div class="kpi"><div class="k">Completion</div><div class="v" id="kpi-comp">100%</div></div>
        <div class="kpi"><div class="k">Mapped / Visited</div><div class="v" id="kpi-cov">0% · 0%</div></div>
        <div class="kpi"><div class="k">Retry Recovery</div><div class="v" id="kpi-retry">100%</div></div>
        <div class="kpi"><div class="k">Goals Done</div><div class="v" id="kpi-done">0 / 0</div></div>
      </div>
      <div class="spatial-wrap">
        <div class="map-box">
          <canvas id="spatial-canvas" width="240" height="240"></canvas>
          <div class="map-legend">
            <span><i class="lg-dot" style="background:#3B82F6;"></i>Visited</span>
            <span><i class="lg-dot" style="background:#2A394A;"></i>Free</span>
            <span><i class="lg-dot" style="background:#E05245;"></i>Obstacle</span>
            <span><i class="lg-dot" style="background:#F59E0B;"></i>Duck</span>
            <span><i class="lg-dot" style="background:#10B981;"></i>Frontier</span>
          </div>
        </div>
        <div>
          <div class="sub" style="margin-bottom:5px;">8x8 ToF Depth</div>
          <div class="tof-grid" id="tof-grid"></div>
          <div class="sub" style="margin-top:8px;" id="landmark-readout">Landmarks: none yet</div>
        </div>
      </div>
      <div class="drives-row">
        <div class="drive-item">Curiosity <span id="drv-cur-v">55%</span><div class="drive-bar"><div class="drive-fill" id="drv-cur" style="background:#3B82F6;"></div></div></div>
        <div class="drive-item">Play <span id="drv-play-v">50%</span><div class="drive-bar"><div class="drive-fill" id="drv-play" style="background:#E89B22;"></div></div></div>
        <div class="drive-item">Social <span id="drv-soc-v">45%</span><div class="drive-bar"><div class="drive-fill" id="drv-soc" style="background:#1D6E7A;"></div></div></div>
        <div class="drive-item">Fatigue <span id="drv-fat-v">10%</span><div class="drive-bar"><div class="drive-fill" id="drv-fat" style="background:#C9382C;"></div></div></div>
      </div>
      <div class="stats">
        <div class="stat"><div class="k">Objective</div><div class="v" id="obj-val">IDLE</div></div>
        <div class="stat"><div class="k">Current Step</div><div class="v" id="step-val">IDLE_WAIT</div></div>
        <div class="stat"><div class="k">Mood · Tilt</div><div class="v" id="mood-tilt-val">CURIOUS · 0.0°</div></div>
      </div>
      <div class="sub" style="margin-bottom:5px;">Live Event, Speech &amp; Cognition Log</div>
      <div class="thoughts" id="thought-log"></div>
    </div>
  </section>
</main>
<script>
const tofGrid = document.getElementById("tof-grid");
for (let i = 0; i < 64; i++) {
  const c = document.createElement("div");
  c.className = "tof-cell";
  c.style.background = "#1C7C54";
  tofGrid.appendChild(c);
}

const mapCanvas = document.getElementById("spatial-canvas");
const mapCtx = mapCanvas.getContext("2d");

let isRecording = false;
let humanEnabled = false;
let humanMode = "random_mix";
let lastRecSig = "";
let lastDlgSig = "";

async function postJson(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return res.json();
}

function drawSpatialMap(sm) {
  if (!sm || !sm.grid_str) return;
  const n = sm.grid_n || 40;
  const W = mapCanvas.width, H = mapCanvas.height;
  const cw = W / n, ch = H / n;
  mapCtx.fillStyle = "#12171F";
  mapCtx.fillRect(0, 0, W, H);

  const g = sm.grid_str;
  for (let cy = 0; cy < n; cy++) {
    for (let cx = 0; cx < n; cx++) {
      const code = g.charCodeAt(cy * n + cx) - 48;
      if (code === 0) continue;
      // Flip Y so +Y is up on screen
      const px = cx * cw;
      const py = (n - 1 - cy) * ch;
      if (code === 1) mapCtx.fillStyle = "#243447";
      else if (code === 2) mapCtx.fillStyle = "#2A579A";
      else if (code === 3) mapCtx.fillStyle = "#E05245";
      mapCtx.fillRect(px, py, cw + 0.5, ch + 0.5);
    }
  }

  const half = (sm.size_m || 4.0) * 0.5;
  const toPx = (x, y) => [((x + half) / (2 * half)) * W, (1 - (y + half) / (2 * half)) * H];

  // Breadcrumb trail
  if (Array.isArray(sm.trail) && sm.trail.length > 1) {
    mapCtx.strokeStyle = "rgba(147, 197, 253, 0.78)";
    mapCtx.lineWidth = 1.8;
    mapCtx.beginPath();
    sm.trail.forEach((pt, idx) => {
      const [px, py] = toPx(pt[0], pt[1]);
      if (idx === 0) mapCtx.moveTo(px, py);
      else mapCtx.lineTo(px, py);
    });
    mapCtx.stroke();
  }

  // Frontier exploration target crosshair
  if (Array.isArray(sm.frontier_xy)) {
    const [fx, fy] = toPx(sm.frontier_xy[0], sm.frontier_xy[1]);
    mapCtx.strokeStyle = "#10B981";
    mapCtx.lineWidth = 1.6;
    mapCtx.beginPath();
    mapCtx.arc(fx, fy, 5, 0, Math.PI * 2);
    mapCtx.moveTo(fx - 7, fy); mapCtx.lineTo(fx + 7, fy);
    mapCtx.moveTo(fx, fy - 7); mapCtx.lineTo(fx, fy + 7);
    mapCtx.stroke();
  }

  // Pinned world landmarks (radially offset labels when adjacent to duck so they never collide)
  const lms = sm.landmarks || {};
  const duckX = sm.pose ? sm.pose.x : 0;
  const duckY = sm.pose ? sm.pose.y : 0;
  Object.entries(lms).forEach(([lbl, lm]) => {
    const [lx, ly] = toPx(lm.x, lm.y);
    mapCtx.fillStyle = lbl === "red_ball" ? "#EF4444" : (lbl === "person" ? "#2DD4BF" : "#C084FC");
    mapCtx.beginPath();
    mapCtx.arc(lx, ly, 4.5, 0, Math.PI * 2);
    mapCtx.fill();
    mapCtx.strokeStyle = "#FFFFFF";
    mapCtx.lineWidth = 1;
    mapCtx.stroke();
    const ang = Math.atan2(lm.y - duckY, lm.x - duckX);
    const nearDuck = Math.hypot(lm.x - duckX, lm.y - duckY) < 0.35;
    const ox = nearDuck ? Math.cos(ang) * 14 : 7;
    const oy = nearDuck ? -Math.sin(ang) * 14 : 3;
    const tag = lbl === "red_ball" ? "ball" : lbl;
    mapCtx.font = "10px Inter, sans-serif";
    const tw = mapCtx.measureText(tag).width;
    mapCtx.fillStyle = "rgba(18, 23, 31, 0.82)";
    mapCtx.fillRect(lx + ox - 2, ly + oy - 9, tw + 4, 12);
    mapCtx.fillStyle = "#F3F4F6";
    mapCtx.fillText(tag, lx + ox, ly + oy);
  });

  // Microduck pose + heading FOV cone
  if (sm.pose) {
    const [dx, dy] = toPx(sm.pose.x, sm.pose.y);
    const yaw = sm.pose.yaw || 0;
    mapCtx.fillStyle = "rgba(245, 158, 11, 0.18)";
    mapCtx.beginPath();
    mapCtx.moveTo(dx, dy);
    mapCtx.arc(dx, dy, 34, -(yaw + 0.62), -(yaw - 0.62));
    mapCtx.closePath();
    mapCtx.fill();

    mapCtx.fillStyle = "#F59E0B";
    mapCtx.beginPath();
    mapCtx.arc(dx, dy, 5.2, 0, Math.PI * 2);
    mapCtx.fill();
    mapCtx.strokeStyle = "#FFF8E1";
    mapCtx.lineWidth = 1.8;
    mapCtx.beginPath();
    mapCtx.moveTo(dx, dy);
    mapCtx.lineTo(dx + Math.cos(yaw) * 11, dy - Math.sin(yaw) * 11);
    mapCtx.stroke();
  }
}

// Studio Mode Tabs
document.querySelectorAll(".mode-tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    const key = tab.dataset.tab;
    document.querySelectorAll(".mode-tab").forEach((t) => t.classList.toggle("is-active", t === tab));
    document.querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("is-active", p.id === `pane-${key}`));
  });
});

// Camera & Environment controls
document.querySelectorAll("[data-cam]").forEach((btn) => {
  btn.addEventListener("click", () => postJson("/api/arena", { action: "cam_preset", preset: btn.dataset.cam }));
});
document.querySelectorAll("[data-env]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const data = await postJson("/api/environment", { environment: btn.dataset.env });
    document.getElementById("cmd-status").textContent = data.message || "Environment switched";
  });
});

// AI Human Scene Partner controls
async function toggleHuman() {
  const nextOn = !humanEnabled;
  await postJson("/api/human", { enabled: nextOn, mode: humanMode });
}
document.getElementById("human-header-btn").addEventListener("click", toggleHuman);
document.getElementById("human-toggle-btn").addEventListener("click", toggleHuman);
document.querySelectorAll("[data-hmode]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    humanMode = btn.dataset.hmode;
    await postJson("/api/human", { mode: humanMode });
  });
});
document.getElementById("human-next-btn").addEventListener("click", () =>
  postJson("/api/human", { enabled: true, mode: humanMode, action: "next_turn" })
);
document.getElementById("human-roll-btn").addEventListener("click", () =>
  postJson("/api/human", { action: "roll_ball" })
);
document.getElementById("human-reset-btn").addEventListener("click", () =>
  postJson("/api/human", { action: "reset_story" })
);
document.getElementById("human-save-cfg").addEventListener("click", async () => {
  await postJson("/api/human", {
    backend: document.getElementById("human-backend-sel").value,
    api_key: document.getElementById("human-api-key").value,
    llm_base_url: document.getElementById("human-llm-url").value,
  });
});

// Duck Brain mission controls
document.getElementById("cmd-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const inp = document.getElementById("cmd-input");
  if (!inp.value.trim()) return;
  const data = await postJson("/api/command", { command: inp.value.trim() });
  document.getElementById("cmd-status").textContent = data.message || "OK";
  inp.value = "";
});

document.querySelectorAll("[data-cmd]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const data = await postJson("/api/command", { command: btn.dataset.cmd });
    document.getElementById("cmd-status").textContent = data.message || "OK";
  });
});

document.querySelectorAll("[data-arena]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const a = btn.dataset.arena;
    let payload = { action: a };
    if (a === "move_ball_left") payload = { action: "move_ball", x: 0.42, y: 0.34 };
    const data = await postJson("/api/arena", payload);
    document.getElementById("cmd-status").textContent = data.message || "OK";
  });
});

// Prompt-to-Duck choreography
document.getElementById("choreo-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const prompt = document.getElementById("choreo-input").value.trim();
  const policy = document.getElementById("choreo-policy").value;
  if (!prompt) return;
  document.getElementById("choreo-status").textContent = "Planning unseen clips...";
  const data = await postJson("/api/choreography", { prompt, policy, seconds_per_move: 2.5 });
  document.getElementById("choreo-status").textContent = data.ok
    ? `Playing ${data.segments.length} clips (${data.duration_s}s) on ${data.policy}`
    : `Error: ${data.error}`;
});
document.querySelectorAll("[data-choreo]").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.getElementById("choreo-input").value = btn.dataset.choreo;
    document.getElementById("choreo-form").dispatchEvent(new Event("submit"));
  });
});
document.getElementById("stop-motion-btn").addEventListener("click", async () => {
  const data = await postJson("/api/choreography", { action: "stop" });
  document.getElementById("choreo-status").textContent = data.message || "Stopped";
});

// Drag-and-drop & file picker upload
const dropzone = document.getElementById("motion-dropzone");
const fileInput = document.getElementById("motion-file-input");
async function uploadMotionFile(file) {
  const policy = document.getElementById("choreo-policy").value;
  document.getElementById("upload-status").textContent = `Uploading & retargeting ${file.name}...`;
  const res = await fetch("/api/upload_motion", {
    method: "POST",
    headers: { "X-Filename": file.name, "X-Policy": policy },
    body: file,
  });
  const data = await res.json();
  document.getElementById("upload-status").textContent = data.ok
    ? `Playing ${data.label} (${data.duration_s}s) on ${data.policy}`
    : `Error: ${data.error}`;
}
dropzone.addEventListener("click", () => fileInput.click());
fileInput.addEventListener("change", () => { if (fileInput.files && fileInput.files[0]) uploadMotionFile(fileInput.files[0]); });
dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("is-over"); });
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("is-over"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault(); dropzone.classList.remove("is-over");
  if (e.dataTransfer.files && e.dataTransfer.files[0]) uploadMotionFile(e.dataTransfer.files[0]);
});
document.querySelectorAll("[data-preset]").forEach((btn) => {
  btn.addEventListener("click", async () => {
    const policy = document.getElementById("choreo-policy").value;
    document.getElementById("upload-status").textContent = `Loading preset ${btn.dataset.preset}...`;
    const data = await postJson("/api/preset_motion", { preset: btn.dataset.preset, policy });
    document.getElementById("upload-status").textContent = data.ok
      ? `Playing ${data.label} (${data.duration_s}s) on ${data.policy}`
      : `Error: ${data.error}`;
  });
});

// Header controls & 1-click MP4 recording
document.getElementById("record-btn").addEventListener("click", async () => {
  const data = await postJson("/api/record", { action: isRecording ? "stop" : "start" });
  document.getElementById("cmd-status").textContent = data.message || "OK";
});
document.getElementById("pause-btn").addEventListener("click", () => postJson("/api/arena", { action: "toggle_pause" }));
document.getElementById("reset-btn").addEventListener("click", () => postJson("/api/arena", { action: "reset" }));
document.getElementById("estop-btn").addEventListener("click", () => postJson("/api/command", { command: "stop" }));

function escHtml(s) {
  return String(s || "").replaceAll("&", "&amp;").replaceAll("<", "&lt;").replaceAll(">", "&gt;");
}

const es = new EventSource("/api/events");
es.onmessage = (ev) => {
  const d = JSON.parse(ev.data);
  isRecording = Boolean(d.recording);
  const recBtn = document.getElementById("record-btn");
  recBtn.classList.toggle("is-rec", isRecording);
  recBtn.textContent = isRecording ? `Stop (${d.recording_s.toFixed(1)}s)` : "Record MP4";

  document.getElementById("policy-badge").textContent = `Policy: ${d.active_policy}`;
  document.getElementById("fps-readout").textContent = `${d.fps.toFixed(1)} Hz · t=${d.sim_time_s.toFixed(1)}s`;
  const stackNames = { workshop: "Tower", slalom: "Target Stack", living_room: "Toy Blocks", soccer_pitch: "Goal Targets" };
  const stackLbl = stackNames[d.environment_key] || "Tower";
  document.getElementById("env-caption").textContent = d.environment_label || "Sunlit Workshop";
  document.getElementById("tower-readout").textContent = `${stackLbl}: ${d.tower_intact}/6 intact`;
  document.getElementById("vision-readout").textContent = d.ball_visible
    ? `ball ${d.ball_range_m.toFixed(2)}m · ${d.vision_ms.toFixed(0)}ms`
    : `scanning · ${d.vision_backend}`;

  document.querySelectorAll("[data-env]").forEach((b) => b.classList.toggle("is-active", b.dataset.env === d.environment_key));

  const prettyStep = (s) => String(s || "").replaceAll("_", " ");
  document.getElementById("obj-val").textContent = d.objective;
  document.getElementById("step-val").textContent = prettyStep(d.current_step);
  const moodTiltEl = document.getElementById("mood-tilt-val");
  if (d.tilt_deg > 50.0) {
    moodTiltEl.textContent = `RECOVERY · ${d.tilt_deg.toFixed(1)}°`;
    moodTiltEl.style.color = "var(--crimson)";
  } else {
    moodTiltEl.textContent = `${d.mood} · ${d.tilt_deg.toFixed(1)}°`;
    moodTiltEl.style.color = "";
  }
  document.getElementById("pause-btn").textContent = d.paused ? "Resume" : "Pause";

  // Spatial Cognitive Map + Observable KPIs + Drives
  const sm = d.spatial_map || {};
  drawSpatialMap(sm);
  const led = d.telemetry_ledger || {};
  document.getElementById("kpi-comp").textContent = `${(led.completion_rate_pct ?? 100).toFixed(0)}%`;
  document.getElementById("kpi-cov").textContent = `${(sm.coverage_pct ?? 0).toFixed(0)}% · ${(sm.visited_pct ?? 0).toFixed(0)}%`;
  document.getElementById("kpi-retry").textContent = `${(led.retry_recovery_rate_pct ?? 100).toFixed(0)}%`;
  document.getElementById("kpi-done").textContent = `${led.succeeded ?? 0} / ${led.total_finished ?? 0}`;

  const lmKeys = Object.keys(sm.landmarks || {});
  document.getElementById("landmark-readout").textContent = lmKeys.length
    ? `Mapped: ${lmKeys.join(", ")}`
    : "Mapped: exploring...";

  const drv = d.drives || {};
  const setDrv = (id, val) => {
    const pct = Math.round((val || 0) * 100);
    document.getElementById(id).style.width = `${pct}%`;
    document.getElementById(`${id}-v`).textContent = `${pct}%`;
  };
  setDrv("drv-cur", drv.curiosity);
  setDrv("drv-play", drv.playfulness);
  setDrv("drv-soc", drv.social_affection);
  setDrv("drv-fat", drv.fatigue);

  // AI Human Partner sync
  const hm = d.human || {};
  humanEnabled = Boolean(hm.enabled);
  humanMode = hm.mode || humanMode;
  const hHead = document.getElementById("human-header-btn");
  hHead.classList.toggle("is-on", humanEnabled);
  hHead.textContent = humanEnabled ? `AI Human: ON (${humanMode})` : "AI Human: OFF";
  const hTog = document.getElementById("human-toggle-btn");
  hTog.classList.toggle("is-on", humanEnabled);
  hTog.textContent = humanEnabled ? "Turn AI Human OFF" : "Turn AI Human ON";
  document.querySelectorAll("[data-hmode]").forEach((b) => b.classList.toggle("is-active", b.dataset.hmode === humanMode));
  if (hm.premise) {
    document.getElementById("story-title").textContent = hm.premise.title || "Improv Session";
    document.getElementById("story-hook").textContent = hm.premise.hook || "";
  }
  document.getElementById("human-backend-pill").textContent = `Engine: ${hm.last_backend_used || hm.active_backend || "local_improv"}${hm.thinking ? " (thinking...)" : ""}`;

  const tr = hm.transcript || [];
  const dlgSig = tr.map((m) => `${m.t_s}:${m.speaker}:${m.text}`).join("|");
  if (dlgSig !== lastDlgSig) {
    lastDlgSig = dlgSig;
    const feed = document.getElementById("dialogue-feed");
    feed.innerHTML = tr.length
      ? tr.slice().reverse().map((m) => {
          const isH = m.speaker === "HUMAN";
          const toneCls = escHtml(m.tone || "");
          return `<div class="dlg-msg ${isH ? "human" : "duck"}">
            <div class="dlg-meta">
              <strong>${isH ? "AI Human" : "Microduck"}</strong>
              <span class="tone-tag ${toneCls}">${toneCls || "reply"}</span>
              ${m.story_beat ? `<span>· ${escHtml(m.story_beat)}</span>` : ""}
              <span>[${Number(m.t_s || 0).toFixed(1)}s]</span>
            </div>
            <div>${escHtml(m.text)}</div>
            ${m.stage_direction ? `<div class="stage-dir">*${escHtml(m.stage_direction)}*</div>` : ""}
          </div>`;
        }).join("")
      : `<span class="sub">Turn AI Human ON to spawn the scene partner in MuJoCo and start an improv / training conversation.</span>`;
  }

  const mpBox = document.getElementById("motion-progress");
  if (d.motion && d.motion.active) {
    mpBox.hidden = false;
    document.getElementById("motion-seg-label").textContent = d.motion.active_segment;
    document.getElementById("motion-rmse-label").textContent = `RMSE: ${d.motion.mean_rmse_deg.toFixed(2)} deg (${d.motion.progress_pct.toFixed(0)}%)`;
    document.getElementById("motion-bar").style.width = `${d.motion.progress_pct}%`;
  } else {
    mpBox.hidden = true;
  }

  const recs = d.recordings || [];
  const recSig = recs.map((r) => `${r.name}:${r.size_mb}`).join("|");
  if (recSig !== lastRecSig) {
    lastRecSig = recSig;
    const host = document.getElementById("recordings-list");
    host.innerHTML = recs.length
      ? recs.map((r) => `<div class="rec-item"><span>${r.name} (${r.size_mb} MB)</span><a href="${r.url}" download>Download MP4</a></div>`).join("")
      : `<span class="sub">Click "Record MP4" in the header to capture a video.</span>`;
  }

  if (Array.isArray(d.tof_matrix) && d.tof_matrix.length === 8) {
    const cells = tofGrid.children;
    for (let r = 0; r < 8; r++) {
      for (let c = 0; c < 8; c++) {
        const dist = d.tof_matrix[r][c];
        const norm = Math.max(0, Math.min(1, (dist - 0.15) / 1.65));
        const hue = Math.round(norm * 135);
        cells[r * 8 + c].style.background = `hsl(${hue}, 65%, 44%)`;
      }
    }
  }
  const log = document.getElementById("thought-log");
  log.innerHTML = (d.thoughts || [])
    .slice()
    .reverse()
    .map((t) => `<div class="thought-line">[${t.t_s.toFixed(1)}s] ${escHtml(t.text)}</div>`)
    .join("");
};

function pollCam(imgId, endpoint) {
  const img = document.getElementById(imgId);
  const next = () => {
    const loader = new Image();
    loader.onload = () => { img.src = loader.src; setTimeout(next, 140); };
    loader.onerror = () => setTimeout(next, 350);
    loader.src = `${endpoint}?t=${Date.now()}`;
  };
  setTimeout(next, 180);
}
pollCam("arena-img", "/api/frame/arena.jpg");
pollCam("eye-img", "/api/frame/eyecam.jpg");
</script>
</body>
</html>
"""


class LiveSandboxServer:
    """Stdlib HTTP + SSE + dual-camera JPEG + motion upload + MP4 download server."""

    def __init__(self, sandbox: LiveMicroduckSandbox, *, host: str = "127.0.0.1", port: int = 8765) -> None:
        self.sandbox = sandbox
        self.host = host
        self.port = int(port)
        self._httpd: Optional[ThreadingHTTPServer] = None
        self._thread: Optional[threading.Thread] = None

    def start(self) -> str:
        sandbox = self.sandbox

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                return

            def _send_json(self, payload: dict[str, Any], status: int = HTTPStatus.OK) -> None:
                body = json.dumps(payload).encode("utf-8")
                self.send_response(status)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def do_GET(self) -> None:
                path = self.path.split("?", 1)[0]
                if path in ("/", "/index.html"):
                    body = SANDBOX_HTML.encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/html; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if path == "/api/state":
                    self._send_json(sandbox.get_telemetry_snapshot())
                    return

                if path == "/api/telemetry_export":
                    snap = sandbox.get_telemetry_snapshot()
                    body = json.dumps(snap, indent=2).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Disposition", 'attachment; filename="microduck_observable_telemetry.json"')
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return

                if path == "/api/frame/arena.jpg":
                    jpg = sandbox.get_arena_jpeg()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(jpg)))
                    self.end_headers()
                    self.wfile.write(jpg)
                    return

                if path == "/api/frame/eyecam.jpg":
                    jpg = sandbox.get_eyecam_jpeg()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "image/jpeg")
                    self.send_header("Cache-Control", "no-store")
                    self.send_header("Content-Length", str(len(jpg)))
                    self.end_headers()
                    self.wfile.write(jpg)
                    return

                if path.startswith("/api/recordings/"):
                    fname = path.removeprefix("/api/recordings/")
                    if not re.fullmatch(r"[A-Za-z0-9._-]+\.mp4", fname):
                        self.send_error(HTTPStatus.BAD_REQUEST)
                        return
                    fpath = sandbox.recordings_dir / fname
                    if not fpath.is_file():
                        self.send_error(HTTPStatus.NOT_FOUND)
                        return
                    data = fpath.read_bytes()
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "video/mp4")
                    self.send_header("Content-Disposition", f'attachment; filename="{fname}"')
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    return

                if path == "/api/events":
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "text/event-stream")
                    self.send_header("Cache-Control", "no-cache")
                    self.send_header("Connection", "keep-alive")
                    self.end_headers()
                    try:
                        while not sandbox._stop_evt.is_set():
                            payload = f"data: {json.dumps(sandbox.get_telemetry_snapshot())}\n\n".encode("utf-8")
                            self.wfile.write(payload)
                            self.wfile.flush()
                            time.sleep(0.1)
                    except (BrokenPipeError, ConnectionResetError, OSError):
                        return
                    return

                self.send_error(HTTPStatus.NOT_FOUND)

            def do_POST(self) -> None:
                length = int(self.headers.get("Content-Length", "0"))
                if self.path == "/api/upload_motion":
                    raw = self.rfile.read(length) if length > 0 else b""
                    fname = self.headers.get("X-Filename", "upload.bvh")
                    policy = self.headers.get("X-Policy", "v4_pi_fast")
                    try:
                        info = sandbox.play_uploaded_motion(fname, raw, policy_key=policy)
                        self._send_json({"ok": True, **info})
                    except Exception as exc:
                        self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return

                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    data = json.loads(raw.decode("utf-8"))
                except json.JSONDecodeError:
                    data = {}

                if self.path == "/api/command":
                    msg = sandbox.handle_command(str(data.get("command", "")))
                    self._send_json({"ok": True, "message": msg})
                    return

                if self.path == "/api/arena":
                    msg = sandbox.handle_arena_action(data)
                    self._send_json({"ok": True, "message": msg})
                    return

                if self.path == "/api/choreography":
                    if str(data.get("action", "")).lower() == "stop":
                        self._send_json({"ok": True, "message": sandbox.stop_motion_playback()})
                        return
                    try:
                        info = sandbox.play_prompt_choreography(
                            str(data.get("prompt", "")),
                            policy_key=str(data.get("policy", "v4_pi_fast")),
                            seconds_per_move=float(data.get("seconds_per_move", 2.5)),
                        )
                        self._send_json({"ok": True, **info})
                    except Exception as exc:
                        self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return

                if self.path == "/api/preset_motion":
                    try:
                        info = sandbox.play_preset_motion(
                            str(data.get("preset", "dance")),
                            policy_key=str(data.get("policy", "v4_pi_fast")),
                        )
                        self._send_json({"ok": True, **info})
                    except Exception as exc:
                        self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return

                if self.path == "/api/record":
                    act = str(data.get("action", "start")).lower()
                    try:
                        res = sandbox.stop_recording() if act == "stop" else sandbox.start_recording()
                        self._send_json({"ok": True, **res})
                    except Exception as exc:
                        self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.INTERNAL_SERVER_ERROR)
                    return

                if self.path == "/api/environment":
                    env_key = str(data.get("environment", "workshop")).lower()
                    res = sandbox.switch_environment(env_key)
                    self._send_json({"ok": True, **res})
                    return

                if self.path == "/api/human":
                    try:
                        state = sandbox.configure_human(data)
                        self._send_json({"ok": True, "human": state})
                    except Exception as exc:
                        self._send_json({"ok": False, "error": str(exc)}, status=HTTPStatus.BAD_REQUEST)
                    return

                self.send_error(HTTPStatus.NOT_FOUND)

        self._httpd = ThreadingHTTPServer((self.host, self.port), Handler)
        self.port = int(self._httpd.server_address[1])
        self._thread = threading.Thread(target=self._httpd.serve_forever, daemon=True, name="sandbox-http")
        self._thread.start()
        return f"http://{self.host}:{self.port}"

    def stop(self) -> None:
        if self._httpd is not None:
            self._httpd.shutdown()
            self._httpd.server_close()
            self._httpd = None
