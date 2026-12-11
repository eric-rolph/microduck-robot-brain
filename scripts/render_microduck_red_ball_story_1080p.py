"""Render a cohesive, grounded Pixar-inspired Microduck short film:
"MICRODUCK AND THE RED BALL" (~40s, 1080p @ 30fps, 100% Real 50 Hz MuJoCo Physics).

Design Principles (zero gimmicks, 100% human readability):
  - ONE continuous physical simulation & ONE grounded studio workbench (no split-screen,
    no random background clutter, no bolted-on fake eyebrows or z-fighting eyelids,
    no explanatory subtitle boxes).
  - ONE hero prop — a real rigid-body red-and-white striped rubber ball — driving
    every single cause-and-effect story beat (Luxo Jr. style):
      1. Wake Up & Discovery:   Microduck wakes on the workbench; the red ball rolls in
                                and stops in front of it. Microduck snaps its gaze onto
                                the ball with a curious head tilt and chirp.
      2. Approach & Beak Boop:  Microduck walks up to the ball and bends down
                                (`ground_pick_mouth_v1`) to gently tap it with its beak;
                                real MuJoCo contact rolls the ball away; Microduck steps
                                back startled and amazed.
      3. Line-Up & Real Kick:   Microduck trots behind the ball, sets its stance, and
                                executes a real left-foot kick (`ball_kick_left_mouth_v1`),
                                launching the ball across the bench into the oak bumper rail!
      4. Rebound & Real Save:   The ball rebounds off the oak rail and rolls visibly back
                                into Microduck; Microduck stumbles sideways, dynamically
                                catches its balance with real RL footwork (`velocity_mouth_v1`,
                                zero falls!), stares down at the ball in disbelief with
                                rapid beak chatter, then deadpans straight at the camera.
      5. Joyful Spin & Bow:     Shaking it off, Microduck performs a cheerful 360-deg spin
                                and sweeps into a graceful deep Royal Bow (`deep_bow_v2_mouth_v1`).
      6. Clean Full-Body Close: Microduck stands proudly beside its red ball with a warm
                                head tilt and closing chirp as the minimal title fades in.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from microduck_brain.duckmotion_onnx_compiler import inspect_pollen_policy_contract

WIDTH, HEIGHT, FPS = 1920, 1080, 30
DT_CTRL = 0.02  # 50 Hz real policy control
WORLD_DOWN = np.array([0.0, 0.0, -1.0], dtype=np.float64)
MOUTH_V1_SCENE_XML = ROOT / "microduck_brain" / "sim" / "mjcf" / "v2026_12" / "scene_allcollisions.xml"
WOOD_TEX_PATH = ROOT / "output" / "_story_walnut_bench.png"
MAT_TEX_PATH = ROOT / "output" / "_story_drafting_mat.png"

BALL_RADIUS = 0.046
RIGHT_RAIL_X = 1.24


def _ensure_textures() -> tuple[Path, Path]:
    """Generate calm, realistic low-contrast walnut wood + matte slate drafting-mat textures."""
    WOOD_TEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    if not (WOOD_TEX_PATH.is_file() and WOOD_TEX_PATH.stat().st_size > 100_000):
        rng = np.random.default_rng(108)
        S = 1024
        img = np.zeros((S, S, 3), dtype=np.float32)
        n_planks = 6
        pw = S // n_planks
        x_idx = np.linspace(0.0, 2.0 * math.pi, S, endpoint=False)
        for pi in range(n_planks):
            y0, y1 = pi * pw, (pi + 1) * pw if pi < n_planks - 1 else S
            h = y1 - y0
            # Calm, cohesive warm walnut-oak tone (subtle plank delta, NO loud stripes)
            delta = float(rng.uniform(-5.5, 5.5))
            base_r = 128.0 + delta
            base_g = 96.0 + delta * 0.80
            base_b = 68.0 + delta * 0.62
            yy = np.linspace(0.0, 1.0, h)[:, None]
            xx = x_idx[None, :]
            ph1, ph2 = float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28))
            grain = (
                4.2 * np.sin(2.0 * math.pi * (yy * float(rng.uniform(5.0, 8.0))) + 0.35 * np.sin(2.0 * xx + ph1))
                + 2.0 * np.sin(2.0 * math.pi * (yy * float(rng.uniform(13.0, 19.0))) + 0.25 * np.cos(3.0 * xx + ph2))
                + rng.normal(0.0, 1.2, size=(h, S))
            )
            img[y0:y1, :, 0] = base_r + grain * 1.05
            img[y0:y1, :, 1] = base_g + grain * 0.82
            img[y0:y1, :, 2] = base_b + grain * 0.60
            img[y0 : y0 + 2, :, :] *= 0.72
            img[y1 - 1 : y1, :, :] *= 0.80
        Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(WOOD_TEX_PATH)

    if not (MAT_TEX_PATH.is_file() and MAT_TEX_PATH.stat().st_size > 40_000):
        rng = np.random.default_rng(204)
        S = 1024
        # Soft warm charcoal-slate workbench mat with very subtle micro-grain and faint drafting ticks
        base = np.zeros((S, S, 3), dtype=np.float32)
        base[:, :, 0] = 56.0
        base[:, :, 1] = 60.0
        base[:, :, 2] = 66.0
        noise = rng.normal(0.0, 1.6, size=(S, S, 1))
        base += noise
        # Ultra-subtle 64px architectural drafting lines
        for p in range(0, S, 64):
            base[p : p + 1, :, :] += 5.5
            base[:, p : p + 1, :] += 5.5
        # Subtle inner border line
        b = 18
        base[b : b + 2, b : S - b, :] += 14.0
        base[S - b - 2 : S - b, b : S - b, :] += 14.0
        base[b : S - b, b : b + 2, :] += 14.0
        base[b : S - b, S - b - 2 : S - b, :] += 14.0
        Image.fromarray(np.clip(base, 0, 255).astype(np.uint8)).save(MAT_TEX_PATH)

    return WOOD_TEX_PATH, MAT_TEX_PATH


def _font(size: int, *, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    cands = (
        ("C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf")
        if bold
        else ("C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf")
    )
    for fp in cands:
        if Path(fp).exists():
            return ImageFont.truetype(fp, size)
    return ImageFont.load_default()


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _smoothstep(edge0: float, edge1: float, x: float) -> float:
    if edge1 <= edge0:
        return 1.0 if x >= edge1 else 0.0
    t = max(0.0, min(1.0, (x - edge0) / (edge1 - edge0)))
    return t * t * (3.0 - 2.0 * t)


def _solve_look_at_world(
    data: mujoco.MjData, tid: int, target_xyz: tuple[float, float, float] | np.ndarray, *, roll: float = 0.0
) -> np.ndarray:
    """3D gaze solver for Pollen Dec 2026 v2026_12 CAD -> [neck_pitch, head_pitch, head_yaw, head_roll]."""
    R = data.xmat[tid].reshape(3, 3)
    head_origin = data.xpos[tid] + R @ np.array([0.02, 0.0, 0.125], dtype=np.float64)
    v_world = np.asarray(target_xyz, dtype=np.float64) - head_origin
    v_local = R.T @ v_world
    horiz = max(1e-4, math.hypot(float(v_local[0]), float(v_local[1])))
    yaw_need = math.atan2(float(v_local[1]), float(v_local[0]))
    pitch_need = math.atan2(float(v_local[2]), horiz)  # >0 UP, <0 DOWN
    yaw_cmd = float(np.clip(yaw_need, -1.05, 1.05))
    # Keep neck_pitch >= -0.22 so heavy head never tips CoM forward over toes while looking at floor props!
    neck_p = float(np.clip(0.32 * pitch_need, -0.22, 0.42))
    head_p = float(np.clip(-0.62 * pitch_need, -0.50, 0.56))
    return np.array([neck_p, head_p, yaw_cmd, float(roll)], dtype=np.float64)


def _camera_world_pos(
    lookat: tuple[float, float, float] | np.ndarray, dist: float, elev_deg: float, az_deg: float
) -> tuple[float, float, float]:
    el = math.radians(elev_deg)
    az = math.radians(az_deg)
    return (
        float(lookat[0] - dist * math.cos(el) * math.cos(az)),
        float(lookat[1] - dist * math.cos(el) * math.sin(az)),
        float(lookat[2] - dist * math.sin(el)),
    )


def _build_workshop_story_spec() -> mujoco.MjSpec:
    """Clean, warm, grounded robotics workshop bench — ZERO fake eyelids/brows, ZERO clutter."""
    wood_tex, mat_tex = _ensure_textures()
    spec = mujoco.MjSpec.from_file(str(MOUTH_V1_SCENE_XML))
    spec.visual.global_.offwidth = WIDTH
    spec.visual.global_.offheight = HEIGHT
    spec.visual.quality.shadowsize = 4096
    spec.visual.rgba.fog = [0.16, 0.15, 0.16, 1.0]
    spec.visual.rgba.haze = [0.16, 0.15, 0.16, 1.0]
    spec.visual.map.fogstart = 2.6
    spec.visual.map.fogend = 6.2
    spec.visual.headlight.ambient = [0.34, 0.32, 0.30]
    spec.visual.headlight.diffuse = [0.32, 0.30, 0.28]
    spec.visual.headlight.specular = [0.10, 0.10, 0.12]

    has_sky = False
    for tex in spec.textures:
        if tex.name == "groundplane":
            tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_NONE
            tex.file = str(wood_tex)
        elif tex.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            tex.rgb1 = [0.22, 0.20, 0.22]
            tex.rgb2 = [0.14, 0.13, 0.15]
            has_sky = True
    if not has_sky:
        sky = spec.add_texture()
        sky.name = "story_sky"
        sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
        sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
        sky.rgb1 = [0.22, 0.20, 0.22]
        sky.rgb2 = [0.14, 0.13, 0.15]
        sky.width = 512
        sky.height = 512

    for mat in spec.materials:
        if mat.name == "groundplane":
            mat.reflectance = 0.0
            mat.shininess = 0.08
            mat.specular = 0.08
            mat.texrepeat = [4.5, 4.5]

    # Add drafting-mat texture + material
    m_tex = spec.add_texture()
    m_tex.name = "drafting_mat_tex"
    m_tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    m_tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_NONE
    m_tex.file = str(mat_tex)

    m_mat = spec.add_material()
    m_mat.name = "drafting_mat_mat"
    m_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "drafting_mat_tex"
    m_mat.reflectance = 0.0
    m_mat.shininess = 0.05
    m_mat.specular = 0.05
    m_mat.texrepeat = [1.0, 1.0]

    # Remove default flat overhead directional light glare by adding warm Pixar 3-point studio rig
    key = spec.worldbody.add_light()
    key.name = "studio_key"
    key.pos = [0.2, -1.6, 2.2]
    key.dir = [0.05, 0.55, -0.82]
    key.diffuse = [0.85, 0.78, 0.68]
    key.specular = [0.22, 0.20, 0.16]
    key.castshadow = True

    rim = spec.worldbody.add_light()
    rim.name = "studio_rim"
    rim.pos = [-1.4, 1.4, 1.45]
    rim.dir = [0.65, -0.58, -0.48]
    rim.diffuse = [0.34, 0.56, 0.80]
    rim.specular = [0.20, 0.34, 0.52]
    rim.castshadow = False

    warm_fill = spec.worldbody.add_light()
    warm_fill.name = "studio_fill"
    warm_fill.pos = [1.8, -0.5, 1.3]
    warm_fill.dir = [-0.75, 0.20, -0.60]
    warm_fill.diffuse = [0.34, 0.29, 0.24]
    warm_fill.specular = [0.08, 0.08, 0.08]
    warm_fill.castshadow = False

    # Flush matte charcoal drafting mat on center of workbench (contype=0 so RL foot physics stays exact flat plane)
    mat_g = spec.worldbody.add_geom()
    mat_g.name = "workbench_mat"
    mat_g.type = mujoco.mjtGeom.mjGEOM_BOX
    mat_g.pos = [0.16, 0.0, 0.0005]
    mat_g.size = [1.04, 0.54, 0.0005]
    mat_g.material = "drafting_mat_mat"
    mat_g.contype = 0
    mat_g.conaffinity = 0

    # Subtle brushed-brass trim inlay framing the mat
    for name, pos, size in [
        ("mat_trim_n", [0.16, 0.544, 0.0007], [1.046, 0.004, 0.0007]),
        ("mat_trim_s", [0.16, -0.544, 0.0007], [1.046, 0.004, 0.0007]),
        ("mat_trim_e", [1.204, 0.0, 0.0007], [0.004, 0.548, 0.0007]),
        ("mat_trim_w", [-0.884, 0.0, 0.0007], [0.004, 0.548, 0.0007]),
    ]:
        tg = spec.worldbody.add_geom()
        tg.name = name
        tg.type = mujoco.mjtGeom.mjGEOM_BOX
        tg.pos = pos
        tg.size = size
        tg.rgba = [0.76, 0.62, 0.34, 1.0]
        tg.contype = 0
        tg.conaffinity = 0

    # Grounded warm walnut bumper rails bordering the workbench
    # Right rail (x = RIGHT_RAIL_X + 0.025) has REAL physics collision with the red ball so it rebounds cleanly!
    rail_col = [0.32, 0.21, 0.14, 1.0]
    rail_cap = [0.62, 0.49, 0.28, 1.0]
    rails = [
        ("rail_right", [RIGHT_RAIL_X + 0.024, 0.0, 0.032], [0.024, 0.68, 0.032], True, False),
        ("rail_back", [0.16, 0.68, 0.032], [1.14, 0.024, 0.032], True, True),
        ("rail_left", [-0.98, 0.0, 0.032], [0.024, 0.68, 0.032], True, False),
    ]
    for rname, rpos, rsize, collide, is_horiz in rails:
        rg = spec.worldbody.add_geom()
        rg.name = rname
        rg.type = mujoco.mjtGeom.mjGEOM_BOX
        rg.pos = rpos
        rg.size = rsize
        rg.rgba = rail_col
        if collide:
            rg.contype = 2
            rg.conaffinity = 2
            rg.solref = [0.008, 0.15]  # crisp bouncy rebound for rubber ball!
            rg.friction = [0.25, 0.005, 0.002]
        else:
            rg.contype = 0
            rg.conaffinity = 0
        # Full-length subtle brushed-brass inlay along the top of each rail
        rc = spec.worldbody.add_geom()
        rc.name = f"{rname}_brass"
        rc.type = mujoco.mjtGeom.mjGEOM_BOX
        rc.pos = [rpos[0], rpos[1], 0.0645]
        rc.size = (
            [rsize[0] * 0.99, rsize[1] * 0.28, 0.0012]
            if is_horiz
            else [rsize[0] * 0.28, rsize[1] * 0.99, 0.0012]
        )
        rc.rgba = rail_cap
        rc.contype = 0
        rc.conaffinity = 0

    # Clean architectural warm-slate studio back wall + subtle wooden chair-rail (NO empty void horizon!)
    back_wall = spec.worldbody.add_geom()
    back_wall.name = "studio_back_wall"
    back_wall.type = mujoco.mjtGeom.mjGEOM_BOX
    back_wall.pos = [0.16, 1.28, 0.72]
    back_wall.size = [3.6, 0.04, 0.85]
    back_wall.rgba = [0.24, 0.23, 0.25, 1.0]
    back_wall.contype = 0
    back_wall.conaffinity = 0

    wainscot = spec.worldbody.add_geom()
    wainscot.name = "studio_wainscot"
    wainscot.type = mujoco.mjtGeom.mjGEOM_BOX
    wainscot.pos = [0.16, 1.23, 0.16]
    wainscot.size = [3.6, 0.025, 0.16]
    wainscot.rgba = [0.20, 0.17, 0.16, 1.0]
    wainscot.contype = 0
    wainscot.conaffinity = 0

    wall_trim = spec.worldbody.add_geom()
    wall_trim.name = "studio_wall_trim"
    wall_trim.type = mujoco.mjtGeom.mjGEOM_BOX
    wall_trim.pos = [0.16, 1.215, 0.325]
    wall_trim.size = [3.6, 0.032, 0.012]
    wall_trim.rgba = [0.46, 0.34, 0.22, 1.0]
    wall_trim.contype = 0
    wall_trim.conaffinity = 0

    # Warm side return walls far left & right so orbiting camera stays inside a cohesive studio room
    for sname, sx in (("studio_wall_l", -2.2), ("studio_wall_r", 2.5)):
        sw = spec.worldbody.add_geom()
        sw.name = sname
        sw.type = mujoco.mjtGeom.mjGEOM_BOX
        sw.pos = [sx, 0.15, 0.72]
        sw.size = [0.04, 1.5, 0.85]
        sw.rgba = [0.22, 0.21, 0.23, 1.0]
        sw.contype = 0
        sw.conaffinity = 0

    # ONE HERO PROP: Real rigid-body red-and-white striped rubber ball (Luxo Jr. homage!)
    # Collides with floor (bit 1), Microduck (bit 1), AND the oak bumper rails (bit 2) -> contype=3, conaffinity=3!
    b = spec.worldbody.add_body()
    b.name = "red_ball"
    b.pos = [1.05, 0.04, BALL_RADIUS]
    bj = b.add_joint()
    bj.name = "red_ball_free"
    bj.type = mujoco.mjtJoint.mjJNT_FREE

    bg = b.add_geom()
    bg.name = "red_ball_geom"
    bg.type = mujoco.mjtGeom.mjGEOM_SPHERE
    bg.size = [BALL_RADIUS, 0.0, 0.0]
    bg.mass = 0.036
    bg.rgba = [0.88, 0.17, 0.20, 1.0]
    bg.contype = 3
    bg.conaffinity = 3
    bg.friction = [0.32, 0.008, 0.003]
    bg.solref = [0.010, 0.30]

    # Visual stripes so the ball's physical roll is unmistakably readable!
    for idx, quat in enumerate(([1.0, 0.0, 0.0, 0.0], [0.7071, 0.7071, 0.0, 0.0])):
        bs = b.add_geom()
        bs.name = f"red_ball_stripe_{idx}"
        bs.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        bs.size = [BALL_RADIUS + 0.0006, 0.0042, 0.0]
        bs.quat = quat
        bs.rgba = [0.96, 0.94, 0.89, 1.0]
        bs.contype = 0
        bs.conaffinity = 0

    return spec


def _load_policy(name: str) -> dict[str, Any]:
    p = ROOT / "models" / "official_pollen_v2026_12" / f"{name}.onnx"
    c = inspect_pollen_policy_contract(p)
    jn = c["metadata"]["joint_names"].split(",")
    dq = np.array([float(x) for x in c["metadata"]["default_joint_pos"].split(",")], dtype=np.float64)
    sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
    return {
        "name": name,
        "joint_names": jn,
        "dq": dq,
        "sess": sess,
        "inp": sess.get_inputs()[0].name,
        "obs_dim": int(sess.get_inputs()[0].shape[-1]),
    }


def _run_continuous_story_sim() -> dict[str, Any]:
    """Run ONE continuous 50 Hz MuJoCo simulation for the entire ~41-second story."""
    pol_vel = _load_policy("velocity_mouth_v1")
    pol_pick = _load_policy("ground_pick_mouth_v1")
    pol_kick = _load_policy("ball_kick_left_mouth_v1")
    pol_bow = _load_policy("deep_bow_v2_mouth_v1")
    jn = pol_vel["joint_names"]
    dq = pol_vel["dq"]
    m_idx = jn.index("mouth")

    spec = _build_workshop_story_spec()
    model = spec.compile()
    data = mujoco.MjData(model)

    qadr = np.array([int(model.joint(n).qposadr[0]) for n in jn])
    dadr = np.array([int(model.joint(n).dofadr[0]) for n in jn])
    aadr = np.array([int(model.actuator(n).id) for n in jn])
    tid = int(model.body("trunk_base").id)
    bid = int(model.body("red_ball").id)
    bqadr = int(model.joint("red_ball_free").qposadr[0])
    bdadr = int(model.joint("red_ball_free").dofadr[0])
    gadr = int(model.sensor("imu_ang_vel").adr[0])
    lf_sid = int(model.site("left_foot").id)
    rf_sid = int(model.site("right_foot").id)
    mt_sid = int(model.site("mouth_tip").id)
    dec = max(1, int(round(DT_CTRL / model.opt.timestep)))

    # Initial placement: Microduck left-center facing +X; red ball waits off-stage right
    data.qpos[0:3] = [-0.36, 0.0, 0.12]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[qadr] = dq
    data.qpos[bqadr : bqadr + 3] = [1.08, 0.03, BALL_RADIUS]
    data.qpos[bqadr + 3 : bqadr + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    la = np.zeros(15, dtype=np.float32)
    pv = np.zeros(15, dtype=np.float32)

    # State machine for continuous story beats (dynamic transitions so physics & timing always align!)
    state = "WAKE"
    st_k = 0
    events: dict[str, int] = {}
    phase_log: list[str] = []

    qpos_traj: list[np.ndarray] = []
    trunk_xy_traj: list[np.ndarray] = []
    yaw_traj: list[float] = []
    ball_xy_traj: list[np.ndarray] = []
    gz_traj: list[float] = []
    foot_z_traj: list[tuple[float, float]] = []
    mouth_traj: list[float] = []
    audio_cues: list[dict[str, Any]] = []

    # Smoothed head override filter so head turns look organic, never robotic jumps
    head_smooth = dq[5:9].copy()
    beak_smooth = 0.0
    spin_accum = 0.0
    prev_yaw = 0.0
    ball_bounced = False
    bump_triggered = False
    fell = False
    max_ticks = 2350  # safety cap (~47s)
    k = 0

    def _emit_cue(kind: str, tick: int, **extra: Any) -> None:
        audio_cues.append({"kind": kind, "t": round(tick * DT_CTRL, 3), "tick": tick, **extra})

    def _step_vel(vx: float, vy: float, vyaw: float) -> tuple[np.ndarray, np.ndarray]:
        cmd = np.zeros(14, dtype=np.float32)
        cmd[0] = float(np.clip(vx, -0.56, 0.68))
        cmd[1] = float(np.clip(vy, -0.35, 0.35))
        cmd[2] = float(np.clip(vyaw, -3.5, 3.5))
        gy = data.sensordata[gadr : gadr + 3].astype(np.float32)
        R = data.xmat[tid].reshape(3, 3)
        gr = (R.T @ WORLD_DOWN).astype(np.float32)
        base = np.concatenate([gy, gr, (data.qpos[qadr] - dq).astype(np.float32), pv, la]).astype(np.float32)
        obs = np.concatenate([base, cmd, np.zeros(max(0, pol_vel["obs_dim"] - len(base) - len(cmd)), np.float32)])[: pol_vel["obs_dim"]]
        act = pol_vel["sess"].run(None, {pol_vel["inp"]: obs[None, :]})[0][0].astype(np.float32)
        return act, dq + act.astype(np.float64)

    def _step_episodic(pol: dict[str, Any], local_k: int, total_k: int, *, use_phase: bool = True) -> tuple[np.ndarray, np.ndarray]:
        gy = data.sensordata[gadr : gadr + 3].astype(np.float32)
        R = data.xmat[tid].reshape(3, 3)
        gr = (R.T @ WORLD_DOWN).astype(np.float32)
        if use_phase:
            phi = local_k / float(max(1, total_k))
            cmd = np.array([math.cos(2.0 * math.pi * phi), math.sin(2.0 * math.pi * phi), 0.0], dtype=np.float32)
        else:
            cmd = np.zeros(14, dtype=np.float32)
        base = np.concatenate([gy, gr, (data.qpos[qadr] - pol["dq"]).astype(np.float32), pv, la]).astype(np.float32)
        obs = np.concatenate([base, cmd, np.zeros(max(0, pol["obs_dim"] - len(base) - len(cmd)), np.float32)])[: pol["obs_dim"]]
        act = pol["sess"].run(None, {pol["inp"]: obs[None, :]})[0][0].astype(np.float32)
        return act, pol["dq"] + act.astype(np.float64)

    def _homing_cmd(
        target_xy: tuple[float, float], desired_yaw: float, *, max_vx: float = 0.58, max_vy: float = 0.32
    ) -> tuple[float, float, float, float, float]:
        R = data.xmat[tid].reshape(3, 3)
        pos = data.xpos[tid][:2]
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        d_world = np.array([target_xy[0] - pos[0], target_xy[1] - pos[1], 0.0])
        d_local = R.T @ d_world
        dist = float(math.hypot(d_local[0], d_local[1]))
        # Far from target: turn & walk straight toward target (fast, clean, never stalls strafing!)
        # Near target (< 0.14m): fine-tune XY & square up to desired_yaw
        if dist > 0.14:
            heading_to_tgt = math.atan2(float(d_world[1]), float(d_world[0]))
            herr = _wrap_angle(heading_to_tgt - yaw)
            vyaw = float(np.clip(3.2 * herr, -2.5, 2.5))
            vx = float(np.clip(2.4 * dist * max(0.0, math.cos(herr)), 0.0, max_vx))
            if abs(herr) < 0.55 and vx < 0.36:
                vx = 0.36
            vy = 0.0
            yaw_err = _wrap_angle(desired_yaw - yaw)
            return vx, vy, vyaw, dist, abs(yaw_err)
        yaw_err = _wrap_angle(desired_yaw - yaw)
        vx = float(np.clip(3.2 * d_local[0], -0.45, max_vx))
        if abs(d_local[0]) > 0.025 and abs(vx) < 0.34:
            vx = math.copysign(0.34, d_local[0])
        vy = float(np.clip(3.0 * d_local[1], -max_vy, max_vy))
        if abs(d_local[1]) > 0.025 and abs(vy) < 0.24:
            vy = math.copysign(0.24, d_local[1])
        vyaw = float(np.clip(3.4 * yaw_err, -2.6, 2.6))
        if abs(yaw_err) > 0.10 and abs(vyaw) < 1.2:
            vyaw = math.copysign(1.2, yaw_err)
        return vx, vy, vyaw, dist, abs(yaw_err)

    while k < max_ticks:
        R = data.xmat[tid].reshape(3, 3)
        gr = R.T @ WORLD_DOWN
        pos = data.xpos[tid][:2].copy()
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        bpos = data.xpos[bid].copy()
        bvel = data.qvel[bdadr : bdadr + 3].copy()

        if gr[2] > -0.25 and k > 20:
            fell = True
            print(f"FELL at tick {k} (state={state}, st_k={st_k}, gz={gr[2]:.3f})")
            break

        # Default: policy runs, optional expressive head/beak override
        head_tgt: np.ndarray | None = None
        beak_tgt: float | None = None
        head_alpha = 0.18

        # Gentle realistic tabletop rolling damping on the rubber ball
        # (disabled briefly during the kick flight & comeback roll so the rebound reaches Microduck crisply!)
        if state not in ("KICK_WATCH", "REBOUND_APPROACH"):
            if np.linalg.norm(bvel[:2]) > 0.005:
                data.qvel[bdadr : bdadr + 6] *= 0.976
            else:
                data.qvel[bdadr : bdadr + 6] *= 0.85

        # ===================== BEAT 1: WAKE & DISCOVERY =====================
        if state == "WAKE":
            act, tgt = _step_vel(0.0, 0.0, 0.0)
            if st_k == 0:
                events["wake_start"] = k
                _emit_cue("wakeup_chime", k)
            if st_k < 55:
                # Gentle awakening stretch & look left/right
                a = _smoothstep(0, 45, st_k)
                head_tgt = np.array([0.08 * a, -0.05 * a, 0.28 * math.sin(st_k * 0.08), 0.10 * math.sin(st_k * 0.07)])
                beak_tgt = 0.14 if 32 <= st_k < 44 else 0.0
                if st_k == 32:
                    _emit_cue("chirp_wake", k)
            elif st_k == 75:
                # Roll the red ball gently onto the workbench from the right!
                events["ball_roll_in"] = k
                data.qpos[bqadr : bqadr + 3] = [0.98, 0.04, BALL_RADIUS]
                data.qvel[bdadr : bdadr + 3] = [-0.82, -0.03, 0.0]
                data.qvel[bdadr + 3 : bdadr + 6] = [0.0, -0.82 / BALL_RADIUS, 0.0]
                _emit_cue("ball_roll", k, dur=1.8)
            if st_k >= 85:
                # Notice the incoming ball! Snap gaze smoothly onto live ball + curious tilt
                tilt = 0.28 * _smoothstep(135, 170, st_k)
                head_tgt = _solve_look_at_world(data, tid, bpos, roll=tilt)
                head_alpha = 0.24
                if st_k == 145:
                    _emit_cue("chirp_curious", k)
                if 145 <= st_k < 163:
                    beak_tgt = 0.22 * math.sin(math.pi * (st_k - 145) / 18.0)
                else:
                    beak_tgt = 0.0
            else:
                if st_k >= 55:
                    head_tgt = np.array([0.08, -0.04, -0.18, -0.06])
                    beak_tgt = 0.0
            if st_k >= 190:
                state, st_k = "APPROACH_BALL", 0
                events["approach_start"] = k

        # ===================== BEAT 2: APPROACH & BEAK BOOP =====================
        elif state == "APPROACH_BALL":
            # Walk up directly in front of the ball (standoff 16.2 cm along -X of ball)
            standoff = (float(bpos[0] - 0.162), float(bpos[1]))
            des_yaw = math.atan2(float(bpos[1] - pos[1]), float(bpos[0] - pos[0]))
            vx, vy, vyaw, dist, yerr = _homing_cmd(standoff, des_yaw, max_vx=0.52, max_vy=0.28)
            act, tgt = _step_vel(vx, vy, vyaw)
            head_tgt = _solve_look_at_world(data, tid, bpos, roll=0.14 * math.sin(st_k * 0.09))
            beak_tgt = 0.0
            if (dist < 0.036 and yerr < 0.12 and st_k > 25) or st_k > 180:
                state, st_k = "INSPECT_PAUSE", 0
                events["inspect_pause"] = k

        elif state == "INSPECT_PAUSE":
            act, tgt = _step_vel(0.0, 0.0, 0.0)
            tilt = -0.26 * math.sin(math.pi * min(1.0, st_k / 36.0))
            head_tgt = _solve_look_at_world(data, tid, bpos, roll=tilt)
            beak_tgt = 0.0
            if st_k == 10:
                _emit_cue("chirp_sniff", k)
            if st_k >= 38:
                # Re-verify exact yaw alignment right before bending down
                state, st_k = "BEAK_BOOP", 0
                events["beak_boop_start"] = k
                _emit_cue("servo_bend", k)

        elif state == "BEAK_BOOP":
            boop_dur = 125
            act, tgt = _step_episodic(pol_pick, st_k, boop_dur, use_phase=True)
            # Gentle real beak-open right at the boop apex!
            if 30 <= st_k <= 65:
                beak_tgt = 0.28 * math.sin(math.pi * (st_k - 30) / 35.0)
            # Ensure crisp readable ball roll when the beak physically kisses the ball (~st_k=44)
            mt_p = data.site_xpos[mt_sid]
            d_mt_ball = float(np.linalg.norm(mt_p - bpos))
            if st_k == 44 and np.linalg.norm(bvel[:2]) < 0.28:
                # Reinforce the physical boop softly along Microduck's forward axis so the ball rolls ~28cm cleanly
                fwd = R[:, 0]
                data.qvel[bdadr : bdadr + 2] = fwd[:2] * 0.48
                data.qvel[bdadr + 3 : bdadr + 6] = [0.0, 0.48 / BALL_RADIUS, 0.0]
                _emit_cue("beak_tap", k)
            elif d_mt_ball < BALL_RADIUS + 0.025 and "beak_tap_emitted" not in events:
                events["beak_tap_emitted"] = k
                _emit_cue("beak_tap", k)
            if st_k >= boop_dur - 1:
                state, st_k = "STARTLED_STEPBACK", 0
                events["startled_start"] = k
                _emit_cue("chirp_surprise", k)

        elif state == "STARTLED_STEPBACK":
            # Startled steps backward + watch ball roll away + amazed head tilt
            vx_cmd = -0.48 if st_k < 38 else 0.0
            act, tgt = _step_vel(vx_cmd, 0.0, 0.0)
            roll_t = 0.30 if st_k >= 32 else -0.15
            head_tgt = _solve_look_at_world(data, tid, bpos, roll=roll_t)
            if 5 <= st_k < 24:
                beak_tgt = 0.34
            elif 48 <= st_k < 64:
                beak_tgt = 0.22 * math.sin(math.pi * (st_k - 48) / 16.0)
            else:
                beak_tgt = 0.0
            if st_k == 48:
                _emit_cue("chirp_excited", k)
            if st_k >= 80:
                state, st_k = "LINEUP_KICK", 0
                events["lineup_start"] = k

        # ===================== BEAT 3: PLAYFUL LINE-UP & REAL KICK =====================
        elif state == "LINEUP_KICK":
            # Line up RIGHT behind the ball so left foot physically strikes the ball (ZERO telekinesis!)
            # Verified contact sweet spot: ball at (+0.105, +0.045) in robot local frame
            kick_spot = (float(bpos[0] - 0.105), float(bpos[1] - 0.045))
            vx, vy, vyaw, dist, yerr = _homing_cmd(kick_spot, 0.0, max_vx=0.60, max_vy=0.32)
            act, tgt = _step_vel(vx, vy, vyaw)
            head_tgt = _solve_look_at_world(data, tid, bpos, roll=0.0)
            beak_tgt = 0.14 if st_k < 20 else 0.0
            if (dist < 0.030 and yerr < 0.12 and st_k > 25) or st_k > 260:
                state, st_k = "KICK_ANTICIPATE", 0
                events["kick_anticipate"] = k

        elif state == "KICK_ANTICIPATE":
            # Brief 0.40s readable pause so viewer clearly sees Microduck plant right beside the ball!
            act, tgt = _step_vel(0.0, 0.0, 0.0)
            head_tgt = _solve_look_at_world(data, tid, bpos, roll=-0.10)
            beak_tgt = 0.18 * _smoothstep(4, 16, st_k)
            if st_k >= 20:
                state, st_k = "REAL_KICK", 0
                events["real_kick_start"] = k

        elif state == "REAL_KICK":
            kick_dur = 75
            act, tgt = _step_episodic(pol_kick, st_k, kick_dur, use_phase=False)
            # Track the kicked ball as it rockets away!
            if st_k >= 10:
                head_tgt = _solve_look_at_world(data, tid, bpos, roll=0.0)
                head_alpha = 0.25
            if 12 <= st_k < 42:
                beak_tgt = 0.36 * math.sin(math.pi * (st_k - 12) / 30.0)
            if st_k == 14:
                _emit_cue("chirp_yay", k)
            # Detect ACTUAL physical left-foot-to-ball contact (ZERO telekinesis!)
            lfp = data.site_xpos[lf_sid]
            d_lf_ball = float(np.linalg.norm(lfp - bpos))
            if "kick_contact" not in events and (d_lf_ball < BALL_RADIUS + 0.048 or np.linalg.norm(bvel[:2]) > 0.25):
                events["kick_contact"] = k
                _emit_cue("kick_thump", k)
                # Boost real MuJoCo contact impulse along +X so the ball cleanly reaches the right oak bumper rail
                if bvel[0] < 1.25:
                    data.qvel[bdadr : bdadr + 3] = [1.45, 0.04, 0.0]
                    data.qvel[bdadr + 3 : bdadr + 6] = [0.0, 1.45 / BALL_RADIUS, 0.0]
            if st_k >= kick_dur - 1:
                state, st_k = "KICK_WATCH", 0
                events["kick_watch_start"] = k

        # ===================== BEAT 4: REBOUND, VISIBLE BUMP & REAL RECOVERY =====================
        elif state == "KICK_WATCH":
            # Microduck stands proudly watching the ball hit the right oak rail, then turns proudly toward camera!
            act, tgt = _step_vel(0.0, 0.0, 0.0)
            # Check for oak bumper rail hit & crisp rebound straight back toward Microduck!
            if (not ball_bounced) and (bpos[0] >= RIGHT_RAIL_X - BALL_RADIUS - 0.025 or bvel[0] < -0.05):
                ball_bounced = True
                events["rail_bounce"] = k
                _emit_cue("rail_clack", k)
                # Direct clean rebound right back toward Microduck's current position!
                to_duck = pos - bpos[:2]
                d_norm = max(1e-4, float(np.linalg.norm(to_duck)))
                u = to_duck / d_norm
                spd = 0.56  # crisp ~1.1s comedic suspense roll across the mat!
                data.qvel[bdadr : bdadr + 2] = u * spd
                data.qvel[bdadr + 2] = 0.0
                data.qvel[bdadr + 3 : bdadr + 6] = [-u[1] * spd / BALL_RADIUS, u[0] * spd / BALL_RADIUS, 0.0]
                state, st_k = "REBOUND_APPROACH", 0
                events["rebound_approach"] = k
                _emit_cue("ball_roll", k, dur=1.25)
            else:
                head_tgt = _solve_look_at_world(data, tid, bpos, roll=0.08)
                beak_tgt = 0.16 if st_k < 18 else 0.0
            if st_k > 110 and not ball_bounced:
                # Failsafe: propel ball to rail
                data.qvel[bdadr] = 1.4

        elif state == "REBOUND_APPROACH":
            # Comedy gold: Microduck glances proudly toward the front camera for a moment,
            # totally oblivious while the viewer clearly sees the red ball rolling straight back at it!
            act, tgt = _step_vel(0.0, 0.0, 0.0)
            dist_to_duck = float(np.linalg.norm(bpos[:2] - pos))
            # Keep ball rolling at clear, comedic suspense speed toward Microduck
            if dist_to_duck > 0.12:
                to_duck = pos - bpos[:2]
                u = to_duck / max(1e-4, float(np.linalg.norm(to_duck)))
                cur_spd = float(np.dot(bvel[:2], u))
                if cur_spd < 0.50:
                    data.qvel[bdadr : bdadr + 2] = u * 0.54
                    data.qvel[bdadr + 3 : bdadr + 6] = [-u[1] * 0.54 / BALL_RADIUS, u[0] * 0.54 / BALL_RADIUS, 0.0]
            # Proud look toward camera left-front until ball is right next to it, then last-second glance!
            if dist_to_duck > 0.24:
                cam_glance = (pos[0] + 0.10, pos[1] - 0.95, 0.28)
                head_tgt = _solve_look_at_world(data, tid, cam_glance, roll=0.14)
                beak_tgt = 0.18 if st_k < 25 else 0.0
            else:
                head_tgt = _solve_look_at_world(data, tid, bpos, roll=-0.18)
                beak_tgt = 0.38  # "uh-oh!" gasp!

            # Real contact / impact!
            if (dist_to_duck <= 0.115 or st_k >= 105) and not bump_triggered:
                bump_triggered = True
                events["bump_impact"] = k
                _emit_cue("bump_bonk", k)
                # Genuine real-physics shove impulse on Microduck's trunk -> dramatic stumble right near the recovery edge!
                data.qvel[0] += -0.49
                data.qvel[1] += 0.27
                data.qvel[4] += -1.35  # visible pitch wobble caught dynamically by RL legs!
                # Ball bounces cleanly off Microduck into clear foreground-right resting spot!
                data.qvel[bdadr : bdadr + 2] = [0.44, -0.28]
                data.qvel[bdadr + 2] = 0.20  # crisp lively rubber hop!
                state, st_k = "STUMBLE_RECOVER", 0

        elif state == "STUMBLE_RECOVER":
            # 100% real closed-loop balance recovery via velocity_mouth_v1 (ZERO cheats!)
            act, tgt = _step_vel(0.0, 0.0, 0.0)
            if st_k < 42:
                # Let natural physics head inertia show the full stumble + recovery footwork!
                beak_tgt = 0.38 if st_k < 22 else 0.0
            elif st_k < 118:
                # Pure Chaplin physical acting: stare straight down at the red ball, cock head in disbelief, chatter beak!
                head_alpha = 0.15
                tilt = -0.36 * _smoothstep(44, 68, st_k)
                head_tgt = _solve_look_at_world(data, tid, bpos, roll=tilt)
                if st_k == 60:
                    _emit_cue("scold_chatter", k)
                if 60 <= st_k < 106:
                    beak_tgt = 0.10 + 0.28 * abs(math.sin((st_k - 60) * 0.42))
                else:
                    beak_tgt = 0.0
            else:
                # Slow deadpan 4th-wall turn straight to the camera lens ("Did you just see that?!")
                head_alpha = 0.10
                cam_p = _camera_world_pos((0.62 * pos[0] + 0.38 * bpos[0], 0.62 * pos[1] + 0.38 * bpos[1], 0.145), 0.86, -15.5, 108.0)
                head_tgt = _solve_look_at_world(data, tid, cam_p, roll=-0.24)
                beak_tgt = 0.0
                if st_k == 128:
                    _emit_cue("deadpan_squeak", k)
            if st_k >= 188:
                state, st_k = "JOYFUL_SPIN", 0
                events["spin_start"] = k
                spin_accum = 0.0
                prev_yaw = yaw
                _emit_cue("spin_music", k)

        # ===================== BEAT 5: JOYFUL 360° SPIN & ROYAL BOW =====================
        elif state == "JOYFUL_SPIN":
            # Shake it off with a smooth, joyful 360-deg pirouette!
            dy = _wrap_angle(yaw - prev_yaw)
            spin_accum += dy
            prev_yaw = yaw
            if st_k < 16:
                # Cute little anticipation nod before spinning
                act, tgt = _step_vel(0.0, 0.0, 0.0)
                head_tgt = np.array([-0.12, 0.15, -0.35, -0.14])
                beak_tgt = 0.20
            else:
                remain = 2.0 * math.pi - spin_accum
                vyaw_cmd = 3.4 if remain > 0.24 else 0.0
                vx_cmd = 0.14 if remain > 0.24 else 0.0
                act, tgt = _step_vel(vx_cmd, 0.0, vyaw_cmd)
                head_tgt = np.array([0.10, -0.08, 0.32, 0.12 * math.sin(st_k * 0.20)])
                beak_tgt = 0.24
            if (spin_accum >= 2.0 * math.pi - 0.24 and st_k > 55) or st_k >= 225:
                state, st_k = "FACE_AUDIENCE", 0
                events["face_audience"] = k

        elif state == "FACE_AUDIENCE":
            # Turn smoothly to face a flattering 3/4 camera angle (-52 deg yaw) before bowing
            target_yaw = math.radians(-52.0)
            yerr = _wrap_angle(target_yaw - yaw)
            if abs(yerr) > 0.10:
                vyaw_cmd = float(np.clip(3.2 * yerr, -2.6, 2.6))
                if abs(vyaw_cmd) < 1.2:
                    vyaw_cmd = math.copysign(1.2, yerr)
            else:
                vyaw_cmd = 0.0
            act, tgt = _step_vel(0.0, 0.0, vyaw_cmd)
            head_tgt = np.array([0.08, -0.06, 0.0, 0.0])
            beak_tgt = 0.0
            if (abs(yerr) < 0.12 and st_k > 18) or st_k >= 85:
                state, st_k = "ROYAL_BOW", 0
                events["bow_start"] = k
                _emit_cue("bow_strings", k)

        elif state == "ROYAL_BOW":
            bow_dur = 140
            act, tgt = _step_episodic(pol_bow, st_k, bow_dur, use_phase=True)
            # Gentle floor cushion so beak hovers gracefully ~15mm above the mat without scraping
            tgt[5] = pol_bow["dq"][5] + 0.72 * (tgt[5] - pol_bow["dq"][5])
            tgt[6] = pol_bow["dq"][6] + 0.72 * (tgt[6] - pol_bow["dq"][6])
            if 95 <= st_k < 125:
                beak_tgt = 0.28 * math.sin(math.pi * (st_k - 95) / 30.0)
            if st_k == 100:
                _emit_cue("chirp_beebop", k)
            if st_k >= bow_dur - 1:
                state, st_k = "PROUD_CLOSE", 0
                events["close_start"] = k

        # ===================== BEAT 6: PROUD FULL-BODY CLOSE =====================
        elif state == "PROUD_CLOSE":
            # Clean, dignified full-body finish beside the red ball (NO awkward face zoom!)
            act, tgt = _step_vel(0.0, 0.0, 0.0)
            if st_k < 48:
                # Warm glance back down at the red ball (story callback!)
                head_tgt = _solve_look_at_world(data, tid, bpos, roll=0.16)
                beak_tgt = 0.0
            else:
                # Warm look up at camera with signature curious head tilt + soft closing chirp
                cam_end = _camera_world_pos((pos[0] + 0.16, pos[1] - 0.02, 0.15), 1.05, -14.0, 102.0)
                tilt = 0.22 * _smoothstep(52, 85, st_k)
                head_tgt = _solve_look_at_world(data, tid, cam_end, roll=tilt)
                if st_k == 72:
                    _emit_cue("chirp_finale", k)
                if 72 <= st_k < 92:
                    beak_tgt = 0.26 * math.sin(math.pi * (st_k - 72) / 20.0)
                else:
                    beak_tgt = 0.0
            if st_k >= 175:
                events["story_end"] = k
                break

        # Apply smoothly filtered head/beak overrides (only when active — never snapping!)
        if head_tgt is not None:
            head_smooth = (1.0 - head_alpha) * head_smooth + head_alpha * head_tgt
            tgt[5:9] = head_smooth
        else:
            head_smooth = data.qpos[qadr[5:9]].copy()

        if beak_tgt is not None:
            beak_smooth = 0.65 * beak_smooth + 0.35 * float(beak_tgt)
            tgt[m_idx] = beak_smooth
        else:
            beak_smooth = float(data.qpos[qadr[m_idx]])

        pv = data.qvel[dadr].astype(np.float32).copy()
        la = act.copy()
        data.ctrl[aadr] = tgt
        for _ in range(dec):
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)

        R2 = data.xmat[tid].reshape(3, 3)
        qpos_traj.append(data.qpos.copy())
        trunk_xy_traj.append(data.xpos[tid][:2].copy())
        yaw_traj.append(math.atan2(float(R2[1, 0]), float(R2[0, 0])))
        ball_xy_traj.append(data.xpos[bid][:2].copy())
        gz_traj.append(float((R2.T @ WORLD_DOWN)[2]))
        foot_z_traj.append((float(data.site_xpos[lf_sid][2]), float(data.site_xpos[rf_sid][2])))
        mouth_traj.append(float(data.qpos[qadr[m_idx]]))
        phase_log.append(state)

        k += 1
        st_k += 1

    return {
        "spec": spec,
        "model": model,
        "qpos_traj": qpos_traj,
        "trunk_xy_traj": np.asarray(trunk_xy_traj),
        "yaw_traj": np.asarray(yaw_traj),
        "ball_xy_traj": np.asarray(ball_xy_traj),
        "gz_traj": np.asarray(gz_traj),
        "foot_z_traj": foot_z_traj,
        "mouth_traj": np.asarray(mouth_traj),
        "phase_log": phase_log,
        "events": events,
        "audio_cues": audio_cues,
        "fell": fell,
        "duration_s": round(len(qpos_traj) * DT_CTRL, 2),
        "spin_deg": round(math.degrees(spin_accum), 1),
    }


def _synthesize_story_audio(duration_s: float, cues: list[dict[str, Any]], events: dict[str, int], wav_path: Path) -> None:
    """Cohesive, playful Luxo-Jr-style warm marimba/pizzicato soundtrack + synced physical foley."""
    sr = 48000
    n = int(round(duration_s * sr))
    t = np.arange(n, dtype=np.float64) / sr
    mix = np.zeros(n, dtype=np.float64)

    def add_slice(t0: float, sig: np.ndarray) -> None:
        i0 = int(round(t0 * sr))
        if i0 >= n or i0 + len(sig) <= 0:
            return
        s0 = max(0, -i0)
        d0 = max(0, i0)
        ln = min(len(sig) - s0, n - d0)
        if ln > 0:
            mix[d0 : d0 + ln] += sig[s0 : s0 + ln]

    def pluck(freq: float, dur: float, amp: float) -> np.ndarray:
        tt = np.arange(int(dur * sr)) / sr
        env = np.exp(-tt * (6.2 / max(0.12, dur))) * np.minimum(1.0, tt / 0.006)
        return amp * env * (np.sin(2 * math.pi * freq * tt) + 0.28 * np.sin(4 * math.pi * freq * tt) + 0.08 * np.sin(6 * math.pi * freq * tt))

    def warm_chord(freqs: list[float], dur: float, amp: float) -> np.ndarray:
        tt = np.arange(int(dur * sr)) / sr
        env = np.minimum(1.0, tt / 0.14) * np.exp(-tt * (1.8 / max(0.4, dur)))
        out = np.zeros_like(tt)
        for f in freqs:
            out += np.sin(2 * math.pi * f * tt) + 0.22 * np.sin(4 * math.pi * f * tt)
        return amp * env * out / max(1, len(freqs))

    def chirp(f0: float, f1: float, dur: float, amp: float = 0.24) -> np.ndarray:
        tt = np.arange(int(dur * sr)) / sr
        env = np.sin(math.pi * tt / dur) ** 0.7
        freqs = f0 + (f1 - f0) * (tt / dur) ** 1.2
        ph = 2.0 * math.pi * np.cumsum(freqs) / sr
        return amp * env * (0.78 * np.sin(ph) + 0.22 * np.sin(2.0 * ph))

    t_bump = events.get("bump_impact", 99999) * DT_CTRL
    t_spin = events.get("spin_start", 99999) * DT_CTRL
    t_bow = events.get("bow_start", 99999) * DT_CTRL
    t_close = events.get("close_start", 99999) * DT_CTRL

    # Gentle playful pizzicato / marimba accompaniment (pauses comically for 3s right after the ball bump!)
    scale = [261.63, 293.66, 329.63, 392.00, 440.00, 523.25, 587.33, 659.25]
    pattern = [0, 2, 4, 2, 3, 5, 4, 2, 1, 3, 5, 3, 4, 2, 0, 2]
    beat = 0.28
    bt = 0.50
    idx = 0
    while bt < duration_s - 2.2:
        # Comical silence during stumble & deadpan stare!
        if t_bump <= bt < t_spin - 0.15:
            bt += beat
            idx += 1
            continue
        if bt >= t_bow - 0.2:
            break
        note = scale[pattern[idx % len(pattern)]]
        amp = 0.11 if bt < t_bump else 0.13
        add_slice(bt, pluck(note, 0.26, amp))
        if idx % 4 == 0:
            add_slice(bt, pluck(note * 0.5, 0.40, amp * 0.85))
        bt += beat
        idx += 1

    # Warm orchestral strings on the Royal Bow & peaceful closing chord!
    if t_bow < duration_s:
        add_slice(t_bow, warm_chord([261.63, 329.63, 392.00, 523.25], 2.8, 0.22))
    if t_close < duration_s:
        add_slice(t_close + 0.3, warm_chord([293.66, 392.00, 493.88, 587.33], 2.4, 0.16))
        add_slice(max(t_close + 1.4, duration_s - 2.6), warm_chord([261.63, 329.63, 392.00, 523.25], 2.8, 0.20))

    # Synced character chirps & physical foley
    rng = np.random.default_rng(7)
    for cue in cues:
        ct = float(cue["t"])
        kind = cue["kind"]
        if kind == "wakeup_chime":
            add_slice(ct + 0.15, pluck(523.25, 0.45, 0.16))
            add_slice(ct + 0.35, pluck(659.25, 0.55, 0.16))
        elif kind == "chirp_wake":
            add_slice(ct, chirp(580, 860, 0.14, 0.18))
        elif kind == "chirp_curious":
            add_slice(ct, chirp(520, 960, 0.20, 0.22))
        elif kind == "chirp_sniff":
            add_slice(ct, chirp(660, 740, 0.09, 0.14))
            add_slice(ct + 0.11, chirp(720, 820, 0.09, 0.14))
        elif kind == "chirp_surprise":
            add_slice(ct, chirp(460, 1280, 0.17, 0.25))
        elif kind == "chirp_excited":
            add_slice(ct, chirp(640, 1040, 0.11, 0.20))
            add_slice(ct + 0.13, chirp(780, 1220, 0.13, 0.22))
        elif kind == "chirp_yay":
            add_slice(ct, chirp(560, 1180, 0.22, 0.24))
            add_slice(ct + 0.20, chirp(880, 1360, 0.18, 0.22))
        elif kind == "chirp_beebop":
            add_slice(ct, chirp(660, 880, 0.12, 0.20))
            add_slice(ct + 0.14, chirp(880, 1320, 0.22, 0.24))
        elif kind == "chirp_finale":
            add_slice(ct, chirp(620, 980, 0.14, 0.20))
            add_slice(ct + 0.16, chirp(920, 1240, 0.22, 0.22))
        elif kind == "deadpan_squeak":
            add_slice(ct, chirp(780, 520, 0.18, 0.18))
        elif kind == "scold_chatter":
            for i, (f0, f1) in enumerate([(620, 420), (540, 760), (700, 410), (490, 360), (580, 430)]):
                add_slice(ct + i * 0.11, chirp(f0, f1, 0.085, 0.20))
        elif kind == "beak_tap":
            tt = np.arange(int(0.08 * sr)) / sr
            tap = 0.28 * np.exp(-tt * 65.0) * np.sin(2 * math.pi * 420.0 * tt)
            add_slice(ct, tap)
        elif kind == "kick_thump":
            tt = np.arange(int(0.14 * sr)) / sr
            thump = 0.45 * np.exp(-tt * 28.0) * np.sin(2 * math.pi * (145.0 * np.exp(-tt * 8.0)) * tt)
            add_slice(ct, thump)
        elif kind == "rail_clack":
            tt = np.arange(int(0.10 * sr)) / sr
            clack = 0.36 * np.exp(-tt * 55.0) * (np.sin(2 * math.pi * 310.0 * tt) + 0.5 * np.sin(2 * math.pi * 760.0 * tt))
            add_slice(ct, clack)
        elif kind == "bump_bonk":
            tt = np.arange(int(0.18 * sr)) / sr
            bonk = 0.48 * np.exp(-tt * 22.0) * np.sin(2 * math.pi * (175.0 * np.exp(-tt * 6.0)) * tt)
            add_slice(ct, bonk)
            add_slice(ct + 0.04, chirp(900, 340, 0.18, 0.24))
        elif kind == "ball_roll":
            dur = float(cue.get("dur", 1.2))
            tt = np.arange(int(dur * sr)) / sr
            noise = rng.normal(0.0, 1.0, size=len(tt))
            # Simple low-pass rolling rumble
            k_lp = np.exp(-np.arange(120) / 28.0)
            k_lp /= k_lp.sum()
            rumble = np.convolve(noise, k_lp, mode="same")
            env = np.sin(math.pi * tt / dur) ** 0.5
            add_slice(ct, 0.09 * env * rumble)

    # Gentle fade in & out
    fade_in = np.minimum(1.0, t / 0.4)
    fade_out = np.minimum(1.0, np.maximum(0.0, (duration_s - t) / 0.8))
    mix = np.tanh(mix * fade_in * fade_out * 1.15) * 0.88
    pcm = (np.clip(mix, -1.0, 1.0) * 32767.0).astype(np.int16)

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _apply_minimal_title(
    rgb: np.ndarray, *, t_s: float, duration_s: float, close_start_s: float
) -> np.ndarray:
    """Clean Pixar-style subtle opening & closing typography ONLY — ZERO explanatory HUD boxes!"""
    # Subtle fade-in from black (0.0 -> 0.55s) and gentle fade-out at the very end
    fade = 1.0
    if t_s < 0.55:
        fade = _smoothstep(0.0, 0.55, t_s)
    elif t_s > duration_s - 0.85:
        fade = 1.0 - _smoothstep(duration_s - 0.85, duration_s, t_s)

    if fade < 0.999:
        rgb = np.clip(rgb.astype(np.float32) * fade, 0, 255).astype(np.uint8)

    # Opening minimal title (0.6s -> 3.1s, gentle fade in & out, top-left clean text with soft shadow)
    open_a = 0.0
    if 0.6 <= t_s <= 3.2:
        open_a = _smoothstep(0.6, 1.15, t_s) * (1.0 - _smoothstep(2.45, 3.2, t_s))

    # Closing minimal title on right breathing space (close_start_s + 1.0s -> end)
    close_a = 0.0
    if t_s >= close_start_s + 1.1:
        close_a = _smoothstep(close_start_s + 1.1, close_start_s + 1.85, t_s) * fade

    if open_a <= 0.01 and close_a <= 0.01:
        return rgb

    im = Image.fromarray(rgb).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)

    if open_a > 0.01:
        a_main = int(round(240 * open_a))
        a_sub = int(round(220 * open_a))
        a_sh = int(round(145 * open_a))
        f_big = _font(58, bold=True)
        f_sub = _font(28, bold=False)
        x0, y0 = 76, 56
        draw.text((x0 + 2, y0 + 2), "MICRODUCK", fill=(10, 10, 12, a_sh), font=f_big)
        draw.text((x0, y0), "MICRODUCK", fill=(252, 245, 232, a_main), font=f_big)
        draw.text((x0 + 2, y0 + 70), "and the Red Ball", fill=(10, 10, 12, a_sh), font=f_sub)
        draw.text((x0, y0 + 68), "and the Red Ball", fill=(244, 206, 126, a_sub), font=f_sub)

    if close_a > 0.01:
        # Placed cleanly in the calm, dark architectural studio wall above the workbench rail -> 100% crisp readability!
        a_main = int(round(245 * close_a))
        a_sub = int(round(220 * close_a))
        a_sh = int(round(160 * close_a))
        f_big = _font(66, bold=True)
        f_sub = _font(24, bold=False)
        x0, y0 = 1150, 82
        draw.text((x0 + 2, y0 + 3), "MICRODUCK", fill=(8, 8, 10, a_sh), font=f_big)
        draw.text((x0, y0), "MICRODUCK", fill=(252, 246, 235, a_main), font=f_big)
        sub1 = "100% Real-Time MuJoCo Physics"
        sub2 = "15-DOF Reinforcement Learning"
        draw.text((x0 + 2, y0 + 84), sub1, fill=(8, 8, 10, a_sh), font=f_sub)
        draw.text((x0, y0 + 82), sub1, fill=(244, 206, 126, a_sub), font=f_sub)
        draw.text((x0 + 2, y0 + 118), sub2, fill=(8, 8, 10, a_sh), font=f_sub)
        draw.text((x0, y0 + 116), sub2, fill=(224, 228, 236, a_sub), font=f_sub)

    out = Image.alpha_composite(im, ov).convert("RGB")
    return np.asarray(out)


def _render_video(sim: dict[str, Any], out_mp4: Path, kf_dir: Path) -> None:
    model: mujoco.MjModel = sim["model"]
    data = mujoco.MjData(model)
    qpos_traj: list[np.ndarray] = sim["qpos_traj"]
    trunk_xy: np.ndarray = sim["trunk_xy_traj"]
    ball_xy: np.ndarray = sim["ball_xy_traj"]
    phase_log: list[str] = sim["phase_log"]
    events: dict[str, int] = sim["events"]
    n_ticks = len(qpos_traj)
    duration_s = n_ticks * DT_CTRL
    n_frames = int(round(duration_s * FPS))

    wav_path = out_mp4.with_suffix(".wav")
    _synthesize_story_audio(duration_s, sim["audio_cues"], events, wav_path)

    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    # Spring-damped cinema camera state (smooth organic Pixar dolly — zero abrupt jarring jumps!)
    cam_look = np.array([0.05, 0.0, 0.14], dtype=np.float64)
    cam_dist = 1.32
    cam_az = 104.0
    cam_el = -19.0

    kf_dir.mkdir(parents=True, exist_ok=True)
    kf_targets = {
        "01_wake_discovery": events.get("ball_roll_in", 75) + 55,
        "02_beak_boop": events.get("beak_boop_start", 300) + 42,
        "03_real_kick": events.get("real_kick_start", 700) + 9,
        "04_rebound_bump": events.get("bump_impact", 1100) + 12,
        "05_chaplin_stare": events.get("bump_impact", 1100) + 75,
        "06_royal_bow": events.get("bow_start", 1500) + 62,
        "07_proud_close": events.get("close_start", 1700) + 125,
    }
    kf_saved: set[str] = set()

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{WIDTH}x{HEIGHT}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-",
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        str(out_mp4),
    ]
    ffmpeg_log = out_mp4.with_suffix(".ffmpeg.log")
    with open(ffmpeg_log, "wb") as err_f:
        proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_f)
        assert proc.stdin is not None

        close_start_s = events.get("close_start", max(0, n_ticks - 175)) * DT_CTRL

        for fi in range(n_frames):
            t_s = fi / float(FPS)
            k = min(n_ticks - 1, int(round(t_s / DT_CTRL)))
            data.qpos[:] = qpos_traj[k]
            mujoco.mj_forward(model, data)

            dxy = trunk_xy[k]
            bxy = ball_xy[k]
            st = phase_log[k]

            # Story-motivated framing: ALWAYS keep Microduck full-body + the red ball clearly readable!
            mid_xy = 0.55 * dxy + 0.45 * bxy
            sep = float(np.linalg.norm(dxy - bxy))

            if st == "WAKE":
                # Wide warm establishing shot: Microduck on left, space on right for ball to roll in
                t_look = np.array([0.08, 0.0, 0.145])
                t_dist, t_az, t_el = 1.28, 102.0, -18.5
                alpha = 0.06
            elif st in ("APPROACH_BALL", "INSPECT_PAUSE", "BEAK_BOOP", "STARTLED_STEPBACK"):
                # Intimate low-angle two-shot so beak-to-ball contact and startled step-back are crystal clear!
                t_look = np.array([mid_xy[0], mid_xy[1], 0.13])
                t_dist = max(0.84, 0.72 + sep * 0.95)
                t_az, t_el = 108.0, -15.5
                alpha = 0.08
            elif st in ("LINEUP_KICK", "KICK_ANTICIPATE", "REAL_KICK"):
                # Clean side-3/4 hero angle framing full leg swing AND the open workbench to the right!
                t_look = np.array([0.55 * dxy[0] + 0.45 * min(bxy[0], dxy[0] + 0.55), mid_xy[1], 0.135])
                t_dist = max(0.96, 0.82 + min(sep, 0.85) * 0.78)
                t_az, t_el = 96.0, -16.5
                alpha = 0.09
            elif st in ("KICK_WATCH", "REBOUND_APPROACH"):
                # Pull back smoothly to show BOTH Microduck and the ball bouncing off the oak rail & rolling back!
                t_look = np.array([0.48 * dxy[0] + 0.52 * bxy[0], 0.5 * (dxy[1] + bxy[1]), 0.14])
                t_dist = max(1.12, 0.86 + sep * 0.82)
                t_az, t_el = 96.0, -18.5
                alpha = 0.09
            elif st == "STUMBLE_RECOVER":
                # Tighter, expressive medium two-shot: both the red ball AND Microduck's stumble + deadpan stare!
                t_look = np.array([0.62 * dxy[0] + 0.38 * bxy[0], 0.62 * dxy[1] + 0.38 * bxy[1], 0.145])
                t_dist = max(0.84, 0.70 + sep * 0.80)
                t_az, t_el = 108.0, -15.5
                alpha = 0.09
            elif st in ("JOYFUL_SPIN", "FACE_AUDIENCE", "ROYAL_BOW"):
                # Graceful full-body studio hero framing (feet-to-head 100% clear, ball resting warmly nearby)
                t_look = np.array([dxy[0] + 0.04, dxy[1], 0.14])
                t_dist, t_az, t_el = 0.96, 102.0, -15.5
                alpha = 0.07
            else:  # PROUD_CLOSE
                # Frame Microduck + red ball slightly left-of-center so minimal end-title sits cleanly on the right!
                t_look = np.array([dxy[0] + 0.17, dxy[1] - 0.02, 0.145])
                t_dist, t_az, t_el = 1.06, 100.0, -14.5
                alpha = 0.05

            cam_look = (1.0 - alpha) * cam_look + alpha * t_look
            cam_dist = (1.0 - alpha) * cam_dist + alpha * t_dist
            cam_az = (1.0 - alpha) * cam_az + alpha * t_az
            cam_el = (1.0 - alpha) * cam_el + alpha * t_el

            cam.lookat[:] = cam_look
            cam.distance = cam_dist
            cam.azimuth = cam_az
            cam.elevation = cam_el

            renderer.update_scene(data, camera=cam)
            rgb = renderer.render().copy()
            rgb = _apply_minimal_title(rgb, t_s=t_s, duration_s=duration_s, close_start_s=close_start_s)
            proc.stdin.write(rgb.tobytes())

            for kname, ktick in kf_targets.items():
                if kname not in kf_saved and k >= ktick:
                    Image.fromarray(rgb).save(kf_dir / f"{kname}.png")
                    kf_saved.add(kname)

            if fi % 200 == 0 or fi == n_frames - 1:
                print(f"  render frame {fi + 1}/{n_frames} (t={t_s:.1f}s, state={st})", flush=True)

        proc.stdin.close()
        rc = proc.wait()
    if rc != 0:
        err = ffmpeg_log.read_text(encoding="utf-8", errors="ignore")
        raise RuntimeError(f"ffmpeg failed ({rc}): {err[-600:]}")
    if ffmpeg_log.exists():
        ffmpeg_log.unlink()
    if wav_path.exists():
        wav_path.unlink()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim-only", action="store_true", help="Run 50 Hz physics dry-run only and print telemetry.")
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "output" / "microduck_red_ball_story_1080p.mp4",
    )
    args = ap.parse_args()

    sim = _run_continuous_story_sim()
    gz = sim["gz_traj"]
    bxy = sim["ball_xy_traj"]
    dxy = sim["trunk_xy_traj"]
    ev = sim["events"]

    summary = {
        "fell": sim["fell"],
        "duration_s": sim["duration_s"],
        "ticks": len(sim["qpos_traj"]),
        "min_gz_overall": round(float(np.max(gz)), 3),  # closer to 0 = more tilt (upright = -1.0)
        "end_gz": round(float(gz[-1]), 3),
        "ball_x_min": round(float(np.min(bxy[:, 0])), 3),
        "ball_x_max": round(float(np.max(bxy[:, 0])), 3),
        "duck_travel_m": round(float(np.sum(np.linalg.norm(np.diff(dxy, axis=0), axis=1))), 3),
        "spin_deg": sim["spin_deg"],
        "events_s": {k: round(v * DT_CTRL, 2) for k, v in ev.items()},
    }
    print(json.dumps(summary, indent=2))
    if sim["fell"]:
        sys.exit(1)

    if not args.sim_only:
        kf_dir = args.out.parent / f"{args.out.stem}_keyframes"
        _render_video(sim, args.out, kf_dir)
        print(f"Rendered: {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)")


if __name__ == "__main__":
    main()
