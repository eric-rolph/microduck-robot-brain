"""Live Interactive Microduck Sandbox (50 Hz MuJoCo + Duck Brain v2 + Real Vision/SLM + Web Cockpit).

Wires all real trained components into a single playable real-time sandbox:
  - Tier 1: `ExecutiveV3Bridge` (`microduck_executive_v3_q4_k_m.gguf` via optional `llama_cpp`
    with instant deterministic `VerbalMissionProcessor` fallback) + optional live microphone bus.
  - Tier 2: `Sim2RealVisionBridge` running `head_camera_detector_sim2real_s.onnx` + pure-RGB
    red-ball centroid localization on rendered `head_camera` frames (zero ground-truth cheats)
    and real MuJoCo 8x8 raycast ToF depth + 3-sector obstacle clearances.
  - Tier 3 & 4: Full `AutonomousMicroduckRuntime` (Duck Brain v2 priority arbiter, clearance guard,
    autonomous post-somersault bow, closed-loop kick verification & retry, 50 Hz balance arrest,
    15-DOF `mouth-v1` ONNX suite + `UniversalDuckMotionPlayer`).
  - Interactive Web Cockpit (stdlib HTTP + SSE + live dual JPEG cameras `/api/frame/arena.jpg`
    and `/api/frame/eyecam.jpg`, voice/text command bar, click-to-place red ball, push impulse,
    rebuild tower, pause/resume, and E-STOP).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import io
import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Optional

import mujoco
import numpy as np
from PIL import Image, ImageDraw

from .autonomous_runtime import AutonomousMicroduckRuntime, DT_CTRL, RobotObservation, WORLD_DOWN
from .vision.head_camera import HeadCameraOnnxDetector

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_SIM2REAL_VISION_ONNX = (
    ROOT / "models" / "colab_distilled" / "sim2real_vision_act" / "head_camera_detector_sim2real_s.onnx"
)
DEFAULT_EXECUTIVE_GGUF = (
    ROOT / "models" / "colab_distilled" / "executive_v3" / "microduck_executive_v3_q4_k_m.gguf"
)
ROBOT_V2026_XML = ROOT / "microduck_brain" / "sim" / "mjcf" / "v2026_12" / "robot_allcollisions.xml"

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

        # 1. Run real trained YOLO11s sim-to-real ONNX detector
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

        # 2. Pure-RGB red soccer ball segmentation (no MuJoCo ground truth!)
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

    # Warm sunlit studio sky & oak-toned checker workshop floor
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

    # Studio directional light
    l1 = spec.worldbody.add_light()
    l1.pos = [1.4, -1.6, 2.6]
    l1.dir = [-0.25, 0.35, -0.90]
    l1.diffuse = [0.88, 0.85, 0.80]
    l1.castshadow = True

    # Subtle workshop perimeter curbs (visible to 8x8 ToF!)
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

    # Free-body crimson soccer ball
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

    # 6-block wooden pyramid tower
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

    # Calibrate forward-facing head_camera (if present) or attach one to head body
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


class LiveMicroduckSandbox:
    """Thread-safe 50 Hz MuJoCo + Duck Brain v2 + Real ONNX Vision + Executive SLM engine."""

    def __init__(
        self,
        *,
        enable_render: bool = True,
        enable_vision_onnx: bool = True,
        enable_gguf: bool = True,
        enable_mic: bool = False,
        arena_size: tuple[int, int] = (640, 360),
        eyecam_size: tuple[int, int] = (320, 240),
    ) -> None:
        self.model = build_sandbox_mujoco_model()
        self.data = mujoco.MjData(self.model)
        self.runtime = AutonomousMicroduckRuntime(enable_duckmotion=True)
        self.vision = Sim2RealVisionBridge(enable_onnx=enable_vision_onnx)
        self.executive = ExecutiveV3Bridge(enable_gguf=enable_gguf)

        self._qadr = np.array([int(self.model.joint(n).qposadr[0]) for n in self.runtime.joint_names])
        self._dadr = np.array([int(self.model.joint(n).dofadr[0]) for n in self.runtime.joint_names])
        self._trunk_bid = int(self.model.body("trunk_base").id)
        self._trunk_fadr = int(self.model.jnt_qposadr[self.model.body_jntadr[self._trunk_bid]])
        self._trunk_vadr = int(self.model.jnt_dofadr[self.model.body_jntadr[self._trunk_bid]])
        self._ball_fadr = int(self.model.jnt_qposadr[self.model.joint("red_ball_free").id])
        self._ball_vadr = int(self.model.jnt_dofadr[self.model.joint("red_ball_free").id])
        self._block_fadrs = [
            (bname, bpos, int(self.model.jnt_qposadr[self.model.joint(f"{bname}_free").id]),
             int(self.model.jnt_dofadr[self.model.joint(f"{bname}_free").id]))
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
        self._last_tick_res: Any = None
        self._thought_log: list[dict[str, Any]] = []
        self._last_logged_step: str = ""

        self._enable_render = bool(enable_render)
        self._arena_size = arena_size
        self._eyecam_size = eyecam_size
        self._ren_arena: Optional[mujoco.Renderer] = None
        self._arena_cam = mujoco.MjvCamera()
        self._arena_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        self._arena_cam.distance = 1.28
        self._arena_cam.elevation = -22.0
        self._arena_cam.azimuth = 132.0
        self._arena_cam.lookat[:] = [0.38, 0.0, 0.14]

        self._mic_active = False
        self.reset_arena()
        if enable_mic:
            self.toggle_microphone(True)

    def _init_renderers_if_needed(self) -> None:
        if not self._enable_render:
            return
        # Use ONE shared MuJoCo Renderer (avoids Windows multi-GLContext framebuffer corruption!)
        if self._ren_arena is None:
            self._ren_arena = mujoco.Renderer(
                self.model, height=self._arena_size[1], width=self._arena_size[0]
            )

    def reset_arena(self) -> None:
        with self._lock:
            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[self._trunk_fadr : self._trunk_fadr + 3] = [0.0, 0.0, 0.148]
            self.data.qpos[self._trunk_fadr + 3 : self._trunk_fadr + 7] = [1.0, 0.0, 0.0, 0.0]
            self.data.qpos[self._qadr] = self.runtime.default_q
            self.data.ctrl[:15] = self.runtime.default_q
            self._place_ball_unlocked(0.46, 0.04)
            self._rebuild_tower_unlocked()
            mujoco.mj_forward(self.model, self.data)
            self.sim_time_s = 0.0
            self.step_count = 0
            self.runtime = AutonomousMicroduckRuntime(enable_duckmotion=True)
            self._append_thought("Sandbox initialized — Microduck is awake and scanning the workshop.")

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
        if len(self._thought_log) > 28:
            self._thought_log = self._thought_log[-28:]

    def _compute_tof_8x8_unlocked(self) -> np.ndarray:
        """Raycast an 8x8 forward-looking ToF depth grid from Microduck's trunk."""
        pos = self.data.xpos[self._trunk_bid].copy()
        rot = self.data.xmat[self._trunk_bid].reshape(3, 3)
        origin = pos + rot @ np.array([0.07, 0.0, 0.03], dtype=np.float64)
        grid = np.full((8, 8), 2.0, dtype=np.float32)
        geomgroup = np.ones(6, dtype=np.uint8)
        geomid = np.zeros(1, dtype=np.int32)

        for r in range(8):
            elev = math.radians(10.0 - r * 1.8)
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
                    self.model,
                    self.data,
                    origin,
                    world_dir,
                    geomgroup,
                    1,
                    self._trunk_bid,
                    geomid,
                )
                if dist >= 0.0:
                    grid[r, c] = float(np.clip(dist, 0.05, 2.0))
        return grid

    def _encode_jpg(self, rgb: np.ndarray, *, quality: int = 78) -> bytes:
        buf = io.BytesIO()
        Image.fromarray(rgb).save(buf, format="JPEG", quality=quality)
        return buf.getvalue()

    def _render_frames_unlocked(self) -> Optional[np.ndarray]:
        self._init_renderers_if_needed()
        if self._ren_arena is None:
            return None

        tx, ty = float(self.data.xpos[self._trunk_bid][0]), float(self.data.xpos[self._trunk_bid][1])
        self._arena_cam.lookat[:] = [0.55 * tx + 0.28, 0.55 * ty, 0.13]
        self._ren_arena.update_scene(self.data, camera=self._arena_cam)
        arena_rgb = self._ren_arena.render().copy()
        self._last_arena_jpg = self._encode_jpg(arena_rgb, quality=80)

        self._ren_arena.update_scene(self.data, camera="head_camera")
        eye_full = self._ren_arena.render().copy()
        eye_pil = Image.fromarray(eye_full).resize((384, 216), Image.BILINEAR)
        eye_rgb = np.asarray(eye_pil, dtype=np.uint8)

        # Overlay real detections on Eye Cam copy for the live cockpit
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

    def step_once(self, *, force_render: bool = False) -> dict[str, Any]:
        """Run one deterministic 50 Hz physics + perception + Duck Brain v2 tick."""
        with self._lock:
            self.sim_time_s += DT_CTRL
            self.step_count += 1

            # 1. Update 8x8 ToF at 10 Hz
            if self.step_count % 5 == 1:
                self._last_tof_matrix = self._compute_tof_8x8_unlocked()
                dist_mm = (self._last_tof_matrix * 1000.0).astype(np.int32).flatten().tolist()
                self.runtime.world.update_from_tof_frame({"rows": 8, "cols": 8, "distance_mm": dist_mm})
                self.runtime.world.update_battery_voltage(
                    7.85 - 0.12 * min(1.0, abs(float(self.data.qvel[self._trunk_vadr])))
                )

            # 2. Render & run real ONNX + RGB vision at 5 Hz (or forced)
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
            elif self._enable_render and self.step_count % 4 == 0:
                self._render_frames_unlocked()

            # 3. Step Duck Brain v2 + active 15-DOF ONNX motor policy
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
            res = self.runtime.step_tick(obs)
            self._last_tick_res = res

            # Log mind transitions cleanly
            step_sig = f"{res.decision.active_objective.title}:{res.decision.active_step.kind}"
            if step_sig != self._last_logged_step:
                self._last_logged_step = step_sig
                self._append_thought(
                    f"[{res.active_policy_name}] {res.decision.active_objective.title} -> {res.decision.active_step.kind}"
                )
            for vr in res.verbal_replies:
                if vr.reply_text:
                    self._append_thought(f'Duck: "{vr.reply_text}"', kind="speech")

            # 4. Step real 50 Hz MuJoCo physics (4 substeps @ 200 Hz)
            self.data.ctrl[:15] = res.ctrl_target_15
            for _ in range(4):
                mujoco.mj_step(self.model, self.data)

            return self.get_telemetry_snapshot()

    def handle_command(self, text: str) -> str:
        """Process a natural-language user command through Executive v3 + Duck Brain v2."""
        clean = text.strip()
        if not clean:
            return "Empty command ignored."
        with self._lock:
            routed_text, _ = self.executive.route_command(clean)
            self._append_thought(f'User: "{clean}"', kind="user")
            self.runtime.inject_verbal_text(routed_text)
        return f"Queued ({self.executive.backend}): {routed_text}"

    def handle_arena_action(self, payload: dict[str, Any]) -> str:
        """Apply an interactive workshop arena manipulation."""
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

            return {
                "sim_time_s": round(self.sim_time_s, 2),
                "step_count": self.step_count,
                "paused": self.paused,
                "fps": round(self.fps, 1),
                "mic_active": self._mic_active,
                "active_policy": res.active_policy_name if res is not None else "Locomotion RL",
                "active_model": res.active_policy_model if res is not None else "velocity_mouth_v1 · 50 Hz",
                "objective": res.decision.active_objective.title if res is not None else "IDLE",
                "current_step": res.decision.active_step.kind if res is not None else "IDLE_WAIT",
                "next_step": next_step or "AUTONOMOUS_SCAN",
                "mood": res.decision.mood if res is not None else "CURIOUS",
                "balance_arrest": bool(res.balance_arrest_active) if res is not None else False,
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
<title>Microduck Live Interactive Sandbox</title>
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
    padding: 14px 20px; background: var(--surface); border-bottom: 1px solid var(--border);
  }
  .brand { font-weight: 700; font-size: 17px; letter-spacing: -0.02em; display: flex; align-items: center; gap: 10px; }
  .dot { width: 11px; height: 11px; border-radius: 3px; background: linear-gradient(135deg, var(--accent), var(--crimson)); }
  .header-right { display: flex; align-items: center; gap: 10px; flex-wrap: wrap; }
  .policy-pill {
    padding: 6px 12px; border-radius: 8px; background: #FFF8EC; border: 1px solid var(--accent);
    font-weight: 600; font-size: 13px; color: var(--accent-ink);
  }
  .btn {
    border: 1px solid var(--border); background: var(--surface); color: var(--ink);
    padding: 7px 12px; border-radius: 8px; font-weight: 600; font-size: 13px; cursor: pointer;
  }
  .btn:hover { border-color: var(--ink); }
  .btn-primary { background: var(--accent); border-color: var(--accent); color: var(--ink); }
  .btn-danger { background: var(--crimson); border-color: var(--crimson); color: #fff; }
  main { max-width: 1260px; margin: 0 auto; padding: 18px 20px 28px; display: grid; grid-template-columns: 1.45fr 1fr; gap: 18px; }
  @media (max-width: 960px) { main { grid-template-columns: 1fr; } }
  .card { background: var(--surface); border: 1px solid var(--border); border-radius: 14px; padding: 16px; }
  .card h2 { margin: 0 0 10px; font-size: 14px; letter-spacing: -0.01em; display: flex; justify-content: space-between; align-items: center; }
  .sub { font-size: 12px; color: var(--muted); font-weight: 500; }
  .cams { display: grid; grid-template-columns: 1.45fr 1fr; gap: 12px; align-items: start; }
  @media (max-width: 680px) { .cams { grid-template-columns: 1fr; } }
  .cam-box { border: 1px solid var(--border); border-radius: 10px; overflow: hidden; background: var(--surface); }
  .cam-box img { width: 100%; aspect-ratio: 16 / 9; object-fit: cover; display: block; background: #14171D; }
  .cam-cap { padding: 7px 10px; background: var(--tint); font-size: 12px; color: var(--muted); display: flex; justify-content: space-between; gap: 8px; flex-wrap: wrap; }
  .cmd-form { display: flex; gap: 8px; margin-bottom: 10px; }
  .cmd-form input {
    flex: 1; padding: 9px 12px; border: 1px solid var(--border); border-radius: 8px;
    font-size: 14px; background: var(--bg); color: var(--ink);
  }
  .quick-row { display: flex; flex-wrap: wrap; gap: 8px; margin-bottom: 12px; }
  .stats { display: grid; grid-template-columns: repeat(3, minmax(0, 1fr)); gap: 10px; margin-bottom: 12px; }
  .stat { background: var(--tint); border: 1px solid var(--border); border-radius: 10px; padding: 9px 11px; min-width: 0; }
  .stat .k { font-size: 11px; color: var(--muted); }
  .stat .v { font-size: 13px; font-weight: 700; margin-top: 2px; font-variant-numeric: tabular-nums; overflow-wrap: anywhere; word-break: break-word; line-height: 1.3; }
  .tof-wrap { display: grid; grid-template-columns: 150px 1fr; gap: 14px; align-items: start; }
  @media (max-width: 560px) { .tof-wrap { grid-template-columns: 1fr; } }
  .tof-grid { display: grid; grid-template-columns: repeat(8, 1fr); gap: 2px; aspect-ratio: 1 / 1; }
  .tof-cell { border-radius: 3px; font-size: 0; }
  .thoughts {
    max-height: 185px; overflow-y: auto; border: 1px solid var(--border); border-radius: 10px;
    padding: 8px 10px; background: var(--bg); font-family: ui-monospace, Consolas, monospace; font-size: 12px;
  }
  .thought-line { padding: 3px 0; border-bottom: 1px dashed var(--border); }
  .thought-line:last-child { border-bottom: none; }
</style>
</head>
<body>
<header>
  <div class="brand"><span class="dot"></span>Microduck Live Interactive Sandbox</div>
  <div class="header-right">
    <span class="policy-pill" id="policy-badge">Policy: Locomotion RL</span>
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
          <div class="cam-cap"><span>Eye Cam (Real RGB + ONNX)</span><span id="vision-readout">ball: scanning</span></div>
        </div>
      </div>
    </div>

    <div class="card">
      <h2>Interactive Missions &amp; Arena Controls <span class="sub" id="slm-readout">SLM: deterministic_v2</span></h2>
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
  </section>

  <section style="display:flex;flex-direction:column;gap:16px;">
    <div class="card">
      <h2>Duck Brain v2 Telemetry <span class="sub" id="mood-readout">Mood: CURIOUS</span></h2>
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
          <div class="sub" style="margin-bottom:6px;">Internal Thought &amp; Speech Log</div>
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

async function postJson(url, body) {
  const res = await fetch(url, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(body),
  });
  const data = await res.json();
  document.getElementById("cmd-status").textContent = data.message || "OK";
}

document.getElementById("cmd-form").addEventListener("submit", async (e) => {
  e.preventDefault();
  const inp = document.getElementById("cmd-input");
  if (!inp.value.trim()) return;
  await postJson("/api/command", { command: inp.value.trim() });
  inp.value = "";
});

document.querySelectorAll("[data-cmd]").forEach((btn) => {
  btn.addEventListener("click", () => postJson("/api/command", { command: btn.dataset.cmd }));
});

document.querySelectorAll("[data-arena]").forEach((btn) => {
  btn.addEventListener("click", () => {
    const a = btn.dataset.arena;
    if (a === "move_ball_left") postJson("/api/arena", { action: "move_ball", x: 0.42, y: 0.34 });
    else if (a === "move_ball_center") postJson("/api/arena", { action: "move_ball", x: 0.48, y: 0.0 });
    else postJson("/api/arena", { action: a });
  });
});

document.getElementById("pause-btn").addEventListener("click", () => postJson("/api/arena", { action: "toggle_pause" }));
document.getElementById("reset-btn").addEventListener("click", () => postJson("/api/arena", { action: "reset" }));
document.getElementById("estop-btn").addEventListener("click", () => postJson("/api/command", { command: "stop" }));

const es = new EventSource("/api/events");
es.onmessage = (ev) => {
  const d = JSON.parse(ev.data);
  document.getElementById("policy-badge").textContent = `Policy: ${d.active_policy} (${d.active_model})`;
  document.getElementById("fps-readout").textContent = `${d.fps.toFixed(1)} Hz · t=${d.sim_time_s.toFixed(1)}s`;
  document.getElementById("tower-readout").textContent = `Tower: ${d.tower_intact}/6 intact`;
  document.getElementById("vision-readout").textContent = d.ball_visible
    ? `ball ${d.ball_range_m.toFixed(2)}m · ${d.vision_ms.toFixed(0)}ms`
    : `scanning · ${d.vision_backend}`;
  document.getElementById("slm-readout").textContent = `SLM: ${d.slm_backend}`;
  document.getElementById("mood-readout").textContent = `Mood: ${d.mood}`;
  document.getElementById("obj-val").textContent = d.objective;
  document.getElementById("step-val").textContent = d.current_step;
  document.getElementById("next-val").textContent = d.next_step;
  document.getElementById("tilt-val").textContent = `${d.tilt_deg.toFixed(1)} deg`;
  document.getElementById("batt-val").textContent = `${d.battery_v.toFixed(2)} V`;
  document.getElementById("tof-val").textContent = `${d.tof_center_m.toFixed(2)} m`;
  document.getElementById("pause-btn").textContent = d.paused ? "Resume" : "Pause";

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
    """Stdlib HTTP + SSE + live dual-camera JPEG server wrapping `LiveMicroduckSandbox`."""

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
                    body = json.dumps(sandbox.get_telemetry_snapshot()).encode("utf-8")
                    self.send_response(HTTPStatus.OK)
                    self.send_header("Content-Type", "application/json")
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
                raw = self.rfile.read(length) if length > 0 else b"{}"
                try:
                    data = json.loads(raw.decode("utf-8"))
                except json.JSONDecodeError:
                    data = {}

                if self.path == "/api/command":
                    msg = sandbox.handle_command(str(data.get("command", "")))
                elif self.path == "/api/arena":
                    msg = sandbox.handle_arena_action(data)
                else:
                    self.send_error(HTTPStatus.NOT_FOUND)
                    return

                body = json.dumps({"ok": True, "message": msg}).encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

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
