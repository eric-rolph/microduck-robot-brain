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
                for i in range(len(dets)):
                    x1, y1, x2, y2 = [int(round(v)) for v in dets.xyxy[i]]
                    conf = float(dets.confidence[i]) if dets.confidence is not None else 0.0
                    cname = str(names[i]) if i < len(names) else f"cls_{int(dets.class_id[i])}"
                    out.onnx_detections.append({
                        "label": cname,
                        "conf": round(conf, 3),
                        "bbox": [x1, y1, x2, y2],
                    })
            except Exception:
                pass

        r = rgb[:, :, 0].astype(np.float32)
        g = rgb[:, :, 1].astype(np.float32)
        b = rgb[:, :, 2].astype(np.float32)
        mask = (r > 135.0) & ((r - g) > 55.0) & ((r - b) > 55.0)
        ys, xs = np.nonzero(mask)
        if xs.size >= 18:
            x1, x2 = int(xs.min()), int(xs.max())
            y1, y2 = int(ys.min()), int(ys.max())
            cx = float(xs.mean())
            diam_px = max(float(x2 - x1), float(y2 - y1), 6.0)
            focal_px = (0.5 * h) / math.tan(math.radians(self.fovy_deg) * 0.5)
            bearing = -math.atan2(cx - 0.5 * w, focal_px)
            est_range = float(np.clip((2.0 * BALL_RADIUS_M * focal_px) / diam_px, 0.08, 3.0))
            out.ball_visible = True
            out.ball_bearing_rad = bearing
            out.ball_range_m = est_range
            out.ball_bbox = (x1, y1, x2, y2)

        out.inference_ms = round((time.perf_counter() - t0) * 1000.0, 2)
        return out


def build_sandbox_mujoco_model() -> mujoco.MjModel:
    """Build a self-contained sunlit workshop arena with 15-DOF mouth-v1 Microduck, red ball & 6-block tower."""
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
    tex.rgb1 = [0.80, 0.72, 0.60]
    tex.rgb2 = [0.74, 0.66, 0.54]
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

    for name, pos, size in (
        ("wall_north", [0.0, 1.55, 0.16], [1.65, 0.04, 0.16]),
        ("wall_south", [0.0, -1.55, 0.16], [1.65, 0.04, 0.16]),
        ("wall_east", [1.65, 0.0, 0.16], [0.04, 1.55, 0.16]),
        ("wall_west", [-1.65, 0.0, 0.16], [0.04, 1.55, 0.16]),
    ):
        g = spec.worldbody.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = pos
        g.size = size
        g.rgba = [0.68, 0.58, 0.46, 1.0]

    b_body = spec.worldbody.add_body()
    b_body.name = "red_ball"
    b_body.pos = [0.46, 0.04, BALL_RADIUS_M + 0.002]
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

    for bname, bpos, brgba in TOWER_LAYOUT:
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
    ) -> None:
        self.model = build_sandbox_mujoco_model()
        self.data = mujoco.MjData(self.model)
        self.runtime = AutonomousMicroduckRuntime(enable_duckmotion=True)
        self.vision = Sim2RealVisionBridge(enable_onnx=enable_vision_onnx)
        self.executive = ExecutiveV3Bridge(enable_gguf=enable_gguf)
        self.recordings_dir = Path(recordings_dir)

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
            for bname, bpos, _ in TOWER_LAYOUT
        ]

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
        self._arena_cam.distance = 0.96
        self._arena_cam.elevation = -18.0
        self._arena_cam.azimuth = 132.0
        self._arena_cam.lookat[:] = [0.22, 0.0, 0.14]

        self._mic_active = False
        self.reset_arena()
        if enable_mic:
            self.toggle_microphone(True)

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
            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[self._trunk_fadr : self._trunk_fadr + 3] = [0.0, 0.0, 0.148]
            self.data.qpos[self._trunk_fadr + 3 : self._trunk_fadr + 7] = [1.0, 0.0, 0.0, 0.0]
            self.data.qpos[self._qadr] = self.runtime.default_q
            self.data.ctrl[:15] = self.runtime.default_q
            self._last_applied_ctrl = self.runtime.default_q.copy()
            self._place_ball_unlocked(0.46, 0.04)
            self._rebuild_tower_unlocked()
            mujoco.mj_forward(self.model, self.data)
            self.sim_time_s = 0.0
            self.step_count = 0
            self.runtime = AutonomousMicroduckRuntime(enable_duckmotion=True)
            self._append_thought("Studio initialized. Ready for Duck Brain missions, prompts, or dropped files.")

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
        if self._cam_mode == "wide":
            self._arena_cam.lookat[:] = [0.42, 0.0, 0.14]
        elif self._cam_mode == "closeup":
            self._arena_cam.lookat[:] = [tx, ty, 0.17]
        else:
            self._arena_cam.lookat[:] = [0.65 * tx + 0.20, 0.65 * ty, 0.13]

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
        vis = self._last_vision
        if vis.ball_bbox is not None:
            x1, y1, x2, y2 = vis.ball_bbox
            draw.rectangle([x1, y1, x2, y2], outline=(232, 155, 34), width=2)
            draw.text((max(4, x1), max(2, y1 - 12)), f"ball {vis.ball_range_m:.2f}m", fill=(255, 224, 130))
        for det in vis.onnx_detections[:4]:
            x1, y1, x2, y2 = det["bbox"]
            draw.rectangle([x1, y1, x2, y2], outline=(52, 211, 153), width=2)
            draw.text((max(4, x1), max(2, y1 - 12)), f"{det['label']} {det['conf']:.2f}", fill=(167, 243, 208))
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
        """Run one deterministic 50 Hz physics + perception + Brain/Studio tick."""
        with self._lock:
            self.sim_time_s += DT_CTRL
            self.step_count += 1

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
                    self._arena_cam.distance = 1.95
                    self._arena_cam.elevation = -25.0
                    self._arena_cam.azimuth = 122.0
                elif preset == "closeup":
                    self._cam_mode = "closeup"
                    self._arena_cam.distance = 0.68
                    self._arena_cam.elevation = -14.0
                    self._arena_cam.azimuth = 148.0
                elif preset == "orbit_left":
                    self._arena_cam.azimuth = (self._arena_cam.azimuth - 25.0) % 360.0
                elif preset == "orbit_right":
                    self._arena_cam.azimuth = (self._arena_cam.azimuth + 25.0) % 360.0
                elif preset == "zoom_in":
                    self._arena_cam.distance = max(0.45, self._arena_cam.distance - 0.20)
                elif preset == "zoom_out":
                    self._arena_cam.distance = min(2.80, self._arena_cam.distance + 0.22)
                else:
                    self._cam_mode = "follow"
                    self._arena_cam.distance = 0.96
                    self._arena_cam.elevation = -18.0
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
    --accent: #E89B22; --accent-ink: #8C5000; --crimson: #C9382C; --pass: #1C7C54;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: Inter, system-ui, -apple-system, sans-serif; background: var(--bg); color: var(--ink); font-size: 14px; }
  header {
    display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px;
    padding: 13px 20px; background: var(--surface); border-bottom: 1px solid var(--border);
  }
  .brand { font-weight: 700; font-size: 17px; letter-spacing: -0.02em; display: flex; align-items: center; gap: 10px; }
  .dot { width: 11px; height: 11px; border-radius: 3px; background: linear-gradient(135deg, var(--accent), var(--crimson)); }
  .header-right { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
  .policy-pill {
    padding: 6px 12px; border-radius: 8px; background: #FFF8EC; border: 1px solid var(--accent);
    font-weight: 600; font-size: 13px; color: var(--accent-ink);
  }
  .btn {
    border: 1px solid var(--border); background: var(--surface); color: var(--ink);
    padding: 7px 12px; border-radius: 8px; font-weight: 600; font-size: 13px; cursor: pointer;
    transition: border-color 140ms ease, background-color 140ms ease;
  }
  .btn:hover { border-color: var(--ink); }
  .btn-sm { padding: 5px 9px; font-size: 12px; }
  .btn-primary { background: var(--accent); border-color: var(--accent); color: var(--ink); }
  .btn-danger { background: var(--crimson); border-color: var(--crimson); color: #fff; }
  .btn-rec { background: #FFF5F5; border-color: #E7A19B; color: var(--crimson); }
  .btn-rec.is-rec { background: var(--crimson); border-color: var(--crimson); color: #fff; }
  main { max-width: 1280px; margin: 0 auto; padding: 18px 20px 28px; display: grid; grid-template-columns: 1.48fr 1fr; gap: 18px; }
  @media (max-width: 980px) { main { grid-template-columns: 1fr; } }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 16px; }
  .card h2 { margin: 0 0 10px; font-size: 14px; letter-spacing: -0.01em; display: flex; justify-content: space-between; align-items: center; gap: 8px; flex-wrap: wrap; }
  .sub { font-size: 12px; color: var(--muted); font-weight: 500; }
  .cams { display: grid; grid-template-columns: 1.45fr 1fr; gap: 12px; align-items: start; }
  @media (max-width: 680px) { .cams { grid-template-columns: 1fr; } }
  .cam-box { border: 1px solid var(--border); border-radius: 10px; overflow: hidden; background: var(--surface); }
  .cam-box img { width: 100%; aspect-ratio: 16 / 9; object-fit: cover; display: block; background: #14171D; }
  .cam-cap { padding: 7px 10px; background: var(--tint); font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
  .cam-bar { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 10px; align-items: center; }
  .mode-tabs { display: flex; gap: 6px; border-bottom: 1px solid var(--border); margin-bottom: 14px; padding-bottom: 10px; flex-wrap: wrap; }
  .mode-tab {
    background: var(--tint); border: 1px solid var(--border); color: var(--muted);
    padding: 7px 13px; border-radius: 8px; font-weight: 600; font-size: 13px; cursor: pointer;
  }
  .mode-tab.is-active { background: var(--ink); border-color: var(--ink); color: #fff; }
  .tab-pane { display: none; }
  .tab-pane.is-active { display: block; }
  .cmd-form { display: flex; gap: 8px; margin-bottom: 10px; flex-wrap: wrap; }
  .cmd-form input, .cmd-form select {
    padding: 9px 12px; border: 1px solid var(--border); border-radius: 8px;
    font-size: 13px; background: var(--bg); color: var(--ink);
  }
  .cmd-form input { flex: 1; min-width: 220px; }
  .quick-row { display: flex; flex-wrap: wrap; gap: 7px; margin-bottom: 10px; }
  .progress-box {
    margin-top: 10px; padding: 10px 12px; border-radius: 10px;
    background: #FFF9EE; border: 1px solid #F0D098; font-size: 12px;
  }
  .progress-track { height: 7px; background: #E9DEC9; border-radius: 4px; overflow: hidden; margin: 6px 0; }
  .progress-fill { height: 100%; background: var(--accent); width: 0%; transition: width 120ms linear; }
  .dropzone {
    border: 2px dashed #CFC5B4; border-radius: 12px; padding: 20px 16px;
    text-align: center; background: var(--bg); cursor: pointer; margin-bottom: 12px;
    transition: border-color 140ms ease, background-color 140ms ease;
  }
  .dropzone.is-over { border-color: var(--accent-ink); background: #FFF8EC; }
  .dropzone strong { display: block; margin-bottom: 4px; }
  .rec-list { margin-top: 12px; display: flex; flex-direction: column; gap: 6px; }
  .rec-item {
    display: flex; justify-content: space-between; align-items: center; gap: 8px;
    padding: 7px 10px; border: 1px solid var(--border); border-radius: 8px; background: var(--bg); font-size: 12px;
  }
  .rec-item a { color: var(--accent-ink); font-weight: 600; text-decoration: none; }
  .stats { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; margin-bottom: 12px; }
  .stat { background: var(--tint); border: 1px solid var(--border); border-radius: 10px; padding: 9px 11px; min-width: 0; }
  .stat .k { font-size: 11px; color: var(--muted); }
  .stat .v { font-size: 13px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; word-break: break-word; line-height: 1.3; }
  .tof-wrap { display: grid; grid-template-columns: 148px 1fr; gap: 14px; align-items: start; }
  @media (max-width: 560px) { .tof-wrap { grid-template-columns: 1fr; } }
  .tof-grid { display: grid; grid-template-columns: repeat(8, 1fr); gap: 2px; aspect-ratio: 1 / 1; }
  .tof-cell { border-radius: 3px; font-size: 0; }
  .thoughts {
    max-height: 210px; overflow-y: auto; border: 1px solid var(--border); border-radius: 10px;
    padding: 8px 10px; background: var(--bg); font-family: ui-monospace, Consolas, monospace; font-size: 12px;
  }
  .thought-line { padding: 3px 0; border-bottom: 1px dashed var(--border); }
  .thought-line:last-child { border-bottom: none; }
</style>
</head>
<body>
<header>
  <div class="brand"><span class="dot"></span>Microduck Interactive Studio</div>
  <div class="header-right">
    <span class="policy-pill" id="policy-badge">Policy: Locomotion RL</span>
    <button class="btn btn-rec" id="record-btn" type="button">Record MP4</button>
    <button class="btn" id="pause-btn" type="button">Pause</button>
    <button class="btn" id="reset-btn" type="button">Reset Arena</button>
    <button class="btn btn-danger" id="estop-btn" type="button">E-STOP</button>
  </div>
</header>
<main>
  <section style="display:flex;flex-direction:column;gap:16px;">
    <div class="card">
      <h2>Live 50 Hz MuJoCo Views <span class="sub" id="fps-readout">50.0 Hz</span></h2>
      <div class="cams">
        <div class="cam-box">
          <img id="arena-img" src="/api/frame/arena.jpg" alt="3rd-person MuJoCo workshop arena" />
          <div class="cam-cap"><span>Workshop Studio Cam</span><span id="tower-readout">Tower: 6/6</span></div>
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
    </div>

    <div class="card">
      <div class="mode-tabs" role="tablist">
        <button class="mode-tab is-active" type="button" role="tab" data-tab="brain">1. Duck Brain</button>
        <button class="mode-tab" type="button" role="tab" data-tab="prompt">2. Prompt-to-Duck</button>
        <button class="mode-tab" type="button" role="tab" data-tab="drop">3. Drop File &amp; MP4s</button>
      </div>

      <div class="tab-pane is-active" id="pane-brain">
        <form class="cmd-form" id="cmd-form">
          <input id="cmd-input" type="text" placeholder="Type a mission: do a somersault, kick the ball, take a bow, what are you doing?" autocomplete="off" />
          <button class="btn btn-primary" type="submit">Send</button>
        </form>
        <div class="quick-row">
          <button class="btn" type="button" data-cmd="do a somersault">Somersault + Auto Bow</button>
          <button class="btn" type="button" data-cmd="kick the red ball">Kick Red Ball</button>
          <button class="btn" type="button" data-cmd="take a bow">Bow</button>
          <button class="btn" type="button" data-cmd="what are you doing?">Ask Mind Status</button>
          <button class="btn" type="button" data-arena="nudge_duck">Push Test (0.22 m/s)</button>
          <button class="btn" type="button" data-arena="move_ball_left">Move Ball Left</button>
          <button class="btn" type="button" data-arena="move_ball_center">Ball Center</button>
          <button class="btn" type="button" data-arena="rebuild_tower">Rebuild Tower</button>
        </div>
        <div class="sub" id="cmd-status">Ready for live interaction.</div>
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
        <div style="margin-top:14px;">
          <strong style="font-size:13px;">Saved Studio MP4 Recordings</strong>
          <div class="rec-list" id="recordings-list"><span class="sub">Click "Record MP4" in the header to capture a video.</span></div>
        </div>
      </div>
    </div>
  </section>

  <section style="display:flex;flex-direction:column;gap:16px;">
    <div class="card">
      <h2>Live Telemetry <span class="sub" id="mood-readout">Mood: CURIOUS</span></h2>
      <div class="stats">
        <div class="stat"><div class="k">Objective</div><div class="v" id="obj-val">IDLE</div></div>
        <div class="stat"><div class="k">Current Step</div><div class="v" id="step-val">IDLE_WAIT</div></div>
        <div class="stat"><div class="k">Next Planned</div><div class="v" id="next-val">AUTONOMOUS_SCAN</div></div>
        <div class="stat"><div class="k">Body Tilt</div><div class="v" id="tilt-val">0.0 deg</div></div>
        <div class="stat"><div class="k">Battery Bus</div><div class="v" id="batt-val">7.85 V</div></div>
        <div class="stat"><div class="k">ToF Center</div><div class="v" id="tof-val">2.00 m</div></div>
      </div>
      <div class="tof-wrap">
        <div>
          <div class="sub" style="margin-bottom:6px;">8x8 Matrix ToF Depth</div>
          <div class="tof-grid" id="tof-grid"></div>
        </div>
        <div>
          <div class="sub" style="margin-bottom:6px;">Event, Speech &amp; Motion Log</div>
          <div class="thoughts" id="thought-log"></div>
        </div>
      </div>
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

let isRecording = false;
let lastRecSig = "";

async function postJson(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  return res.json();
}

// Studio Mode Tabs
document.querySelectorAll(".mode-tab").forEach((tab) => {
  tab.addEventListener("click", () => {
    const key = tab.dataset.tab;
    document.querySelectorAll(".mode-tab").forEach((t) => t.classList.toggle("is-active", t === tab));
    document.querySelectorAll(".tab-pane").forEach((p) => p.classList.toggle("is-active", p.id === `pane-${key}`));
  });
});

// Camera controls
document.querySelectorAll("[data-cam]").forEach((btn) => {
  btn.addEventListener("click", () => postJson("/api/arena", { action: "cam_preset", preset: btn.dataset.cam }));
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
    else if (a === "move_ball_center") payload = { action: "move_ball", x: 0.48, y: 0.0 };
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
fileInput.addEventListener("change", () => {
  if (fileInput.files && fileInput.files[0]) uploadMotionFile(fileInput.files[0]);
});
dropzone.addEventListener("dragover", (e) => { e.preventDefault(); dropzone.classList.add("is-over"); });
dropzone.addEventListener("dragleave", () => dropzone.classList.remove("is-over"));
dropzone.addEventListener("drop", (e) => {
  e.preventDefault();
  dropzone.classList.remove("is-over");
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
  const action = isRecording ? "stop" : "start";
  const data = await postJson("/api/record", { action });
  document.getElementById("cmd-status").textContent = data.message || "OK";
});
document.getElementById("pause-btn").addEventListener("click", () => postJson("/api/arena", { action: "toggle_pause" }));
document.getElementById("reset-btn").addEventListener("click", () => postJson("/api/arena", { action: "reset" }));
document.getElementById("estop-btn").addEventListener("click", () => postJson("/api/command", { command: "stop" }));

const es = new EventSource("/api/events");
es.onmessage = (ev) => {
  const d = JSON.parse(ev.data);
  isRecording = Boolean(d.recording);
  const recBtn = document.getElementById("record-btn");
  recBtn.classList.toggle("is-rec", isRecording);
  recBtn.textContent = isRecording ? `Stop & Save (${d.recording_s.toFixed(1)}s)` : "Record MP4";

  document.getElementById("policy-badge").textContent = `Policy: ${d.active_policy}`;
  document.getElementById("fps-readout").textContent = `${d.fps.toFixed(1)} Hz · t=${d.sim_time_s.toFixed(1)}s`;
  document.getElementById("tower-readout").textContent = `Tower: ${d.tower_intact}/6 intact`;
  document.getElementById("vision-readout").textContent = d.ball_visible
    ? `ball ${d.ball_range_m.toFixed(2)}m · ${d.vision_ms.toFixed(0)}ms`
    : `scanning · ${d.vision_backend}`;
  document.getElementById("mood-readout").textContent = `Mood: ${d.mood}`;
  const prettyStep = (s) => String(s || "").replaceAll("_", " ");
  document.getElementById("obj-val").textContent = d.objective;
  document.getElementById("step-val").textContent = prettyStep(d.current_step);
  document.getElementById("next-val").textContent = prettyStep(d.next_step);
  document.getElementById("tilt-val").textContent = `${d.tilt_deg.toFixed(1)} deg`;
  document.getElementById("batt-val").textContent = `${d.battery_v.toFixed(2)} V`;
  document.getElementById("tof-val").textContent = `${d.tof_center_m.toFixed(2)} m`;
  document.getElementById("pause-btn").textContent = d.paused ? "Resume" : "Pause";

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
    .map((t) => `<div class="thought-line">[${t.t_s.toFixed(1)}s] ${t.text}</div>`)
    .join("");
};

function pollCam(imgId, endpoint) {
  const img = document.getElementById(imgId);
  const next = () => {
    const loader = new Image();
    loader.onload = () => {
      img.src = loader.src;
      setTimeout(next, 140);
    };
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
