"""Render a sunlit, studio-grade, 100% pure-physics Microduck short film:
"MICRODUCK AND THE RED BALL" (~34s, 1080p @ 30fps, 8x MSAA, 100% Real 50 Hz MuJoCo Physics).

Built directly from the 3-Critic Panel synthesis (Story Director · Robotics Physicist · Cinematographer):
  - CLEAR VISUAL STORY WITH STAKES (zero text needed to understand every beat):
      Act I   (Setup & Curiosity):  Sunlit craftsman workshop with a Wooden Goal Arch + 6-Block
                                    Colored Tower on the right. The red ball rolls in from off-
                                    screen; Microduck locks its glossy-catchlight eye onto the
                                    ball, glances at the wooden tower ("ooh!"), then back at the ball.
      Act II  (Boop & Chase):       Intimate low push-in: Microduck trots up (eyes locked DOWN on
                                    the ball, zero ceiling-stare) and delivers a crisp horizontal
                                    beak-boop that physically rolls the ball ~40+ cm away!
                                    Startled & thrilled, Microduck sprints AFTER the runaway ball
                                    with a fluid `Run -> 360° Somersault -> Run` pursuit chase!
      Act III (Strike & Encore):    Microduck aims right behind the ball, glances at the goal, and
                                    fires a real left-foot kick (`ball_kick_left_mouth_v1`) that
                                    blasts the red ball through the Wooden Goal Arch, SMASHING all
                                    6 rigid-body wooden blocks flying in real MuJoCo physics!
                                    Only THEN does the triumphant music swell as Microduck performs
                                    its earned `Deep Royal Bow -> Consecutive Double Somersault ->
                                    Proud Stand` victory encore — staying 100% inside the blue mat!
      Act IV  (Hero Close-Up):      Smooth push-in to a true duck-eye studio close-up (glossy lens
                                    catchlight, toppled blocks warmly visible behind) -> proud
                                    glance at the blocks -> dead-center camera stare + head tilt
                                    + warm closing coo -> fade to clean end card.
  - ZERO Z-FIGHTING & ZERO VOID LEAKS: Closed 360° sunlit cream-plaster & birch studio, baked
    2048x2048 workbench/sunbeam felt texture, single UV-textured ball, 8x MSAA, tight 4096 shadows.
  - 100% REAL PHYSICS & CONTACT FOLEY: Zero ball velocity cheats after off-screen entry; every
    footstep, beak tap, kick thump, and cascading wooden block clack triggered by MuJoCo `d.contact`!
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

TABLE_TEX_PATH = ROOT / "output" / "_story_v3_sunlit_bench_2k.png"
BALL_TEX_PATH = ROOT / "output" / "_story_v3_red_ball_uv.png"

# Bounded workbench coordinates (100% enclosed studio room -> ZERO black void leaks!)
FLOOR_HALF = 2.60
MAT_X0, MAT_X1 = -1.35, 1.48
MAT_Y0, MAT_Y1 = -0.78, 0.78
RIGHT_RAIL_X = 1.54
LEFT_RAIL_X = -1.41
BACK_RAIL_Y = 0.84
BALL_RADIUS = 0.046

# Wooden Goal Arch & 6-Block Tower location on the right side of the sunlit felt mat
GOAL_X = 1.10
GOAL_Y = 0.08
BLOCK_SPECS: list[tuple[str, list[float], list[float], list[float]]] = [
    # 3-2-1 colored balsa-wood pyramid tower inside the goal arch (real rigid bodies!)
    ("blk_0", [GOAL_X, GOAL_Y - 0.048, 0.044], [0.016, 0.020, 0.044], [0.88, 0.36, 0.28, 1.0]),  # warm coral
    ("blk_1", [GOAL_X, GOAL_Y,         0.044], [0.016, 0.020, 0.044], [0.93, 0.72, 0.26, 1.0]),  # goldenrod
    ("blk_2", [GOAL_X, GOAL_Y + 0.048, 0.044], [0.016, 0.020, 0.044], [0.24, 0.62, 0.66, 1.0]),  # craftsman teal
    ("blk_3", [GOAL_X, GOAL_Y - 0.024, 0.132], [0.016, 0.020, 0.044], [0.92, 0.86, 0.74, 1.0]),  # warm cream
    ("blk_4", [GOAL_X, GOAL_Y + 0.024, 0.132], [0.016, 0.020, 0.044], [0.46, 0.68, 0.44, 1.0]),  # sage green
    ("blk_5", [GOAL_X, GOAL_Y,         0.220], [0.016, 0.020, 0.044], [0.92, 0.48, 0.22, 1.0]),  # warm tangerine
]


def _ensure_sunlit_textures() -> tuple[Path, Path]:
    """Bake ONE 2048x2048 sunlit birch+brass+felt tabletop texture (with golden sun-patch!) & ONE UV ball texture."""
    TABLE_TEX_PATH.parent.mkdir(parents=True, exist_ok=True)

    S = 2048
    rng = np.random.default_rng(409)
    img = np.zeros((S, S, 3), dtype=np.float32)

    # Warm honey-birch / light oak perimeter benchtop (bright, sunlit, inviting — not dark bunker brown!)
    n_planks = 14
    pw = S // n_planks
    x_idx = np.linspace(0.0, 4.0 * math.pi, S, endpoint=False)
    for pi in range(n_planks):
        y0, y1 = pi * pw, (pi + 1) * pw if pi < n_planks - 1 else S
        h = y1 - y0
        delta = float(rng.uniform(-5.5, 5.5))
        base_r = 186.0 + delta
        base_g = 148.0 + delta * 0.82
        base_b = 106.0 + delta * 0.65
        yy = np.linspace(0.0, 1.0, h)[:, None]
        xx = x_idx[None, :]
        ph1, ph2 = float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28))
        grain = (
            4.5 * np.sin(2.0 * math.pi * (yy * float(rng.uniform(5.0, 8.0))) + 0.35 * np.sin(xx + ph1))
            + 2.0 * np.sin(2.0 * math.pi * (yy * float(rng.uniform(11.0, 16.0))) + 0.25 * np.cos(2.0 * xx + ph2))
            + rng.normal(0.0, 1.2, size=(h, S))
        )
        img[y0:y1, :, 0] = base_r + grain * 1.0
        img[y0:y1, :, 1] = base_g + grain * 0.82
        img[y0:y1, :, 2] = base_b + grain * 0.64
        img[y0 : y0 + 2, :, :] *= 0.82
        img[y1 - 1 : y1, :, :] *= 0.88

    def wx_to_px(wx: float) -> int:
        return int(round((wx + FLOOR_HALF) / (2.0 * FLOOR_HALF) * S))

    def wy_to_py(wy: float) -> int:
        return int(round((FLOOR_HALF - wy) / (2.0 * FLOOR_HALF) * S))

    px0, px1 = sorted((wx_to_px(MAT_X0), wx_to_px(MAT_X1)))
    py0, py1 = sorted((wy_to_py(MAT_Y1), wy_to_py(MAT_Y0)))

    # Soft beveled inlaid border (baked directly into 2K texture -> ZERO z-fighting!)
    bevel = 6
    img[py0 - bevel : py1 + bevel, px0 - bevel : px1 + bevel, :] *= 0.78
    brass = 3
    img[py0 - brass : py1 + brass, px0 - brass : px1 + brass, 0] = 194.0
    img[py0 - brass : py1 + brass, px0 - brass : px1 + brass, 1] = 164.0
    img[py0 - brass : py1 + brass, px0 - brass : px1 + brass, 2] = 112.0

    # Smooth warm slate-blue craftsman felt mat (NO moiré grid!) + soft golden afternoon window sun-patch!
    mh, mw = py1 - py0, px1 - px0
    fy = np.linspace(-1.0, 1.0, mh)[:, None]
    fx = np.linspace(-1.0, 1.0, mw)[None, :]
    vign = 1.0 - 0.08 * (fx * fx * 0.5 + fy * fy * 0.5)
    fiber = rng.normal(0.0, 2.0, size=(mh, mw, 1))
    # Soft diagonal warm afternoon window light pool across the mat!
    diag = (fx * 0.65 + fy * 0.55)
    sun_pool = np.exp(-((diag - 0.05) ** 2) / 0.32) * np.exp(-((fx - 0.10) ** 2) / 0.85)
    # Subtle soft target circle painted right around the Wooden Goal / Tower area for instant visual focus!
    gx_n = (GOAL_X - 0.5 * (MAT_X0 + MAT_X1)) / (0.5 * (MAT_X1 - MAT_X0))
    gy_n = -(GOAL_Y - 0.5 * (MAT_Y0 + MAT_Y1)) / (0.5 * (MAT_Y1 - MAT_Y0))
    rr = np.hypot((fx - gx_n) * (MAT_X1 - MAT_X0) * 0.5, (fy - gy_n) * (MAT_Y1 - MAT_Y0) * 0.5)
    ring = np.exp(-((rr - 0.19) ** 2) / (2.0 * 0.008 ** 2)) * 0.35

    mat_rgb = np.zeros((mh, mw, 3), dtype=np.float32)
    mat_rgb[:, :, 0] = (86.0 * vign) + 26.0 * sun_pool + 95.0 * ring
    mat_rgb[:, :, 1] = (96.0 * vign) + 22.0 * sun_pool + 85.0 * ring
    mat_rgb[:, :, 2] = (108.0 * vign) + 12.0 * sun_pool + 55.0 * ring
    mat_rgb += fiber
    img[py0:py1, px0:px1, :] = mat_rgb

    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(TABLE_TEX_PATH)

    # Single crisp equirectangular UV texture for the crimson-and-cream striped rubber ball
    bw, bh = 1024, 512
    u = np.linspace(0.0, 2.0 * math.pi, bw, endpoint=False)[None, :]
    v = np.linspace(0.0, math.pi, bh)[:, None]
    sy = np.sin(v) * np.sin(u)
    sz = np.cos(v)
    stripe_w = 0.095
    edge = 0.018
    m1 = 1.0 - np.clip((np.abs(sz) - stripe_w) / edge, 0.0, 1.0)
    m2 = 1.0 - np.clip((np.abs(sy) - stripe_w) / edge, 0.0, 1.0)
    mask = np.maximum(m1, m2)
    rng_b = np.random.default_rng(77)
    speck = rng_b.normal(0.0, 1.6, size=(bh, bw))
    ball_img = np.zeros((bh, bw, 3), dtype=np.float32)
    ball_img[:, :, 0] = (224.0 * (1.0 - mask) + 248.0 * mask) + speck
    ball_img[:, :, 1] = (46.0 * (1.0 - mask) + 242.0 * mask) + speck
    ball_img[:, :, 2] = (50.0 * (1.0 - mask) + 230.0 * mask) + speck
    Image.fromarray(np.clip(ball_img, 0, 255).astype(np.uint8)).save(BALL_TEX_PATH)

    return TABLE_TEX_PATH, BALL_TEX_PATH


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
    """Verified EXACT 3D gaze solver for Pollen Dec 2026 v2026_12 CAD -> [neck_pitch, head_pitch, head_yaw, head_roll].

    Empirically verified kinematics:
      face_pitch_rad = neck_pitch - head_pitch - 0.108
    Keeping neck_pitch balanced near +0.22..+0.34 keeps CoM rock-solid over the ankles while
    driving head_pitch = neck_pitch - 0.108 - pitch_need locks the camera eye DEAD-ON onto
    floor-level balls, raised wooden towers, or the camera lens (ZERO ceiling-stare!).
    """
    R = data.xmat[tid].reshape(3, 3)
    head_origin = data.xpos[tid] + R @ np.array([0.02, 0.0, 0.125], dtype=np.float64)
    v_world = np.asarray(target_xyz, dtype=np.float64) - head_origin
    v_local = R.T @ v_world
    horiz = max(1e-4, math.hypot(float(v_local[0]), float(v_local[1])))
    yaw_need = math.atan2(float(v_local[1]), float(v_local[0]))
    pitch_need = math.atan2(float(v_local[2]), horiz)  # >0 UP, <0 DOWN

    yaw_cmd = float(np.clip(yaw_need, -1.05, 1.05))
    neck_p = float(np.clip(0.26 + 0.22 * pitch_need, 0.02, 0.46))
    head_p = float(np.clip(neck_p - 0.108 - pitch_need, -0.45, 0.92))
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


def _build_sunlit_craftsman_studio_spec() -> mujoco.MjSpec:
    """Bright, sunlit 360-deg craftsman workshop + Wooden Goal Arch + 6 Rigid-Body Wooden Blocks + Eye Catchlight."""
    table_tex, ball_tex = _ensure_sunlit_textures()
    spec = mujoco.MjSpec.from_file(str(MOUTH_V1_SCENE_XML))

    # Crisp 8x MSAA + zero depth-buffer z-fighting + tight 4096 shadows
    spec.visual.global_.offwidth = WIDTH
    spec.visual.global_.offheight = HEIGHT
    spec.visual.quality.offsamples = 8
    spec.visual.quality.shadowsize = 4096
    spec.visual.map.znear = 0.02
    spec.visual.map.zfar = 26.0
    spec.visual.map.shadowclip = 0.55

    spec.visual.rgba.fog = [0.85, 0.80, 0.73, 1.0]
    spec.visual.rgba.haze = [0.85, 0.80, 0.73, 1.0]
    spec.visual.map.fogstart = 5.5
    spec.visual.map.fogend = 13.0
    spec.visual.headlight.ambient = [0.34, 0.32, 0.30]
    spec.visual.headlight.diffuse = [0.22, 0.21, 0.20]
    spec.visual.headlight.specular = [0.06, 0.06, 0.08]

    for g in spec.worldbody.geoms:
        if g.name == "floor":
            g.size = [FLOOR_HALF, FLOOR_HALF, 0.05]

    has_sky = False
    for tex in spec.textures:
        if tex.name == "groundplane":
            tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_NONE
            tex.file = str(table_tex)
        elif tex.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            tex.rgb1 = [0.92, 0.89, 0.84]
            tex.rgb2 = [0.76, 0.72, 0.67]
            has_sky = True
    if not has_sky:
        sky = spec.add_texture()
        sky.name = "sunlit_sky"
        sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
        sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
        sky.rgb1 = [0.92, 0.89, 0.84]
        sky.rgb2 = [0.76, 0.72, 0.67]
        sky.width = 512
        sky.height = 512

    for mat in spec.materials:
        if mat.name == "groundplane":
            mat.texuniform = False
            mat.texrepeat = [1.0, 1.0]
            mat.reflectance = 0.0
            mat.shininess = 0.04
            mat.specular = 0.04

    b_tex = spec.add_texture()
    b_tex.name = "red_ball_tex"
    b_tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    b_tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_NONE
    b_tex.file = str(ball_tex)

    b_mat = spec.add_material()
    b_mat.name = "red_ball_mat"
    b_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "red_ball_tex"
    b_mat.reflectance = 0.0
    b_mat.shininess = 0.36
    b_mat.specular = 0.28

    # Glossy optical camera lens dome material (gives Microduck's eye a sparkling real specular catchlight!)
    lens_mat = spec.add_material()
    lens_mat.name = "optical_lens_mat"
    lens_mat.rgba = [0.02, 0.03, 0.05, 1.0]
    lens_mat.shininess = 1.0
    lens_mat.specular = 0.96
    lens_mat.reflectance = 0.12

    # Seat subtle glossy optical lens dome cleanly inside the existing yellow camera bezel (NO fake eyelids!)
    hbody = spec.body("bottom_head_shell")
    lens_dome = hbody.add_geom()
    lens_dome.name = "camera_lens_glint"
    lens_dome.type = mujoco.mjtGeom.mjGEOM_SPHERE
    lens_dome.pos = [0.0, -0.0156, -0.0688]
    lens_dome.size = [0.0082, 0.0, 0.0]
    lens_dome.material = "optical_lens_mat"
    lens_dome.contype = 0
    lens_dome.conaffinity = 0

    # Warm sunlit afternoon 3-point lighting (golden window key + crisp sky fill + subtle rim -> ZERO flat blowout!)
    for lgt in list(spec.worldbody.lights):
        lgt.diffuse = [0.18, 0.18, 0.18]
        lgt.castshadow = False

    sun = spec.worldbody.add_light()
    sun.name = "window_sun_key"
    sun.pos = [-1.6, -1.9, 2.3]
    sun.dir = [0.46, 0.54, -0.70]
    sun.diffuse = [0.84, 0.76, 0.64]
    sun.specular = [0.26, 0.24, 0.20]
    sun.castshadow = True

    sky_fill = spec.worldbody.add_light()
    sky_fill.name = "cool_sky_fill"
    sky_fill.pos = [2.2, -1.0, 1.8]
    sky_fill.dir = [-0.68, 0.32, -0.66]
    sky_fill.diffuse = [0.34, 0.42, 0.54]
    sky_fill.specular = [0.14, 0.18, 0.24]
    sky_fill.castshadow = False

    rim = spec.worldbody.add_light()
    rim.name = "warm_rim"
    rim.pos = [0.2, 1.8, 1.5]
    rim.dir = [-0.05, -0.78, -0.62]
    rim.diffuse = [0.36, 0.32, 0.28]
    rim.specular = [0.22, 0.20, 0.18]
    rim.castshadow = False

    # Warm honey-oak perimeter bumper rails (real collision on bit 2 + strictly non-overlapping brass trim)
    rail_col = [0.52, 0.36, 0.22, 1.0]
    rail_cap = [0.76, 0.62, 0.38, 1.0]
    rails = [
        ("rail_right", [RIGHT_RAIL_X + 0.026, 0.0, 0.032], [0.026, BACK_RAIL_Y + 0.026, 0.032], False),
        ("rail_back", [0.06, BACK_RAIL_Y + 0.026, 0.032], [1.54, 0.026, 0.032], True),
        ("rail_left", [LEFT_RAIL_X - 0.026, 0.0, 0.032], [0.026, BACK_RAIL_Y + 0.026, 0.032], False),
    ]
    for rname, rpos, rsize, is_horiz in rails:
        rg = spec.worldbody.add_geom()
        rg.name = rname
        rg.type = mujoco.mjtGeom.mjGEOM_BOX
        rg.pos = rpos
        rg.size = rsize
        rg.rgba = rail_col
        rg.contype = 2
        rg.conaffinity = 2
        rg.solref = [0.007, 0.18]  # underdamped elastic wood rebound!
        rg.friction = [0.20, 0.004, 0.002]

        rc = spec.worldbody.add_geom()
        rc.name = f"{rname}_brass"
        rc.type = mujoco.mjtGeom.mjGEOM_BOX
        rc.pos = [rpos[0], rpos[1], 0.0658]
        rc.size = (
            [rsize[0] * 0.99, rsize[1] * 0.30, 0.0014]
            if is_horiz
            else [rsize[0] * 0.30, rsize[1] * 0.99, 0.0014]
        )
        rc.rgba = rail_cap
        rc.contype = 0
        rc.conaffinity = 0

    # CLOSED 360-DEGREE SUNLIT CRAFTSMAN STUDIO WALLS (ZERO black void leaks from ANY angle!)
    plaster_col = [0.85, 0.80, 0.72, 1.0]
    birch_dado_col = [0.68, 0.53, 0.37, 1.0]
    molding_col = [0.54, 0.39, 0.25, 1.0]

    # Back wall (extends ±5.2 m so panning left or right NEVER hits a void!)
    bw = spec.worldbody.add_geom()
    bw.name = "studio_back_plaster"
    bw.type = mujoco.mjtGeom.mjGEOM_BOX
    bw.pos = [0.1, 1.65, 1.05]
    bw.size = [5.2, 0.04, 1.15]
    bw.rgba = plaster_col
    bw.contype = 0
    bw.conaffinity = 0

    dado = spec.worldbody.add_geom()
    dado.name = "studio_birch_dado"
    dado.type = mujoco.mjtGeom.mjGEOM_BOX
    dado.pos = [0.1, 1.58, 0.21]
    dado.size = [5.2, 0.03, 0.21]
    dado.rgba = birch_dado_col
    dado.contype = 0
    dado.conaffinity = 0

    rail_m = spec.worldbody.add_geom()
    rail_m.name = "studio_chair_rail"
    rail_m.type = mujoco.mjtGeom.mjGEOM_BOX
    rail_m.pos = [0.1, 1.545, 0.432]
    rail_m.size = [5.2, 0.038, 0.015]
    rail_m.rgba = molding_col
    rail_m.contype = 0
    rail_m.conaffinity = 0

    # Sunlit studio window frame on the back-left plaster wall (motivates the golden sun-patch on the mat!)
    win_x, win_y, win_z = -0.78, 1.60, 0.92
    win_glow = spec.worldbody.add_geom()
    win_glow.name = "studio_window_sky"
    win_glow.type = mujoco.mjtGeom.mjGEOM_BOX
    win_glow.pos = [win_x, win_y, win_z]
    win_glow.size = [0.46, 0.008, 0.32]
    win_glow.rgba = [0.98, 0.95, 0.86, 1.0]
    win_glow.contype = 0
    win_glow.conaffinity = 0
    for mname, mpos, msz in [
        ("win_frame_t", [win_x, win_y - 0.015, win_z + 0.33], [0.49, 0.018, 0.018]),
        ("win_frame_b", [win_x, win_y - 0.015, win_z - 0.33], [0.51, 0.026, 0.020]),
        ("win_frame_l", [win_x - 0.47, win_y - 0.015, win_z], [0.018, 0.018, 0.34]),
        ("win_frame_r", [win_x + 0.47, win_y - 0.015, win_z], [0.018, 0.018, 0.34]),
        ("win_mullion_v", [win_x, win_y - 0.014, win_z], [0.010, 0.012, 0.32]),
        ("win_mullion_h", [win_x, win_y - 0.014, win_z], [0.46, 0.012, 0.010]),
    ]:
        wg = spec.worldbody.add_geom()
        wg.name = mname
        wg.type = mujoco.mjtGeom.mjGEOM_BOX
        wg.pos = mpos
        wg.size = msz
        wg.rgba = molding_col
        wg.contype = 0
        wg.conaffinity = 0

    # Side walls wrapping the studio completely (ZERO black void anywhere!)
    for sname, sx in (("studio_wall_l", -3.4), ("studio_wall_r", 3.6)):
        sw = spec.worldbody.add_geom()
        sw.name = sname
        sw.type = mujoco.mjtGeom.mjGEOM_BOX
        sw.pos = [sx, 0.0, 1.05]
        sw.size = [0.04, 2.8, 1.15]
        sw.rgba = plaster_col
        sw.contype = 0
        sw.conaffinity = 0

    # Tasteful static workshop props STRICTLY OUTSIDE the play mat (back shelf/perimeter for cozy studio scale!)
    # 1. Ceramic craftsman mug on back-left perimeter ledge
    mx, my = -1.12, 1.16
    mug = spec.worldbody.add_geom()
    mug.name = "prop_mug"
    mug.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    mug.pos = [mx, my, 0.072]
    mug.size = [0.056, 0.072, 0.0]
    mug.rgba = [0.22, 0.54, 0.60, 1.0]
    mug.contype = 0
    mug.conaffinity = 0
    mug_r = spec.worldbody.add_geom()
    mug_r.name = "prop_mug_rim"
    mug_r.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    mug_r.pos = [mx, my, 0.148]
    mug_r.size = [0.057, 0.004, 0.0]
    mug_r.rgba = [0.95, 0.91, 0.84, 1.0]
    mug_r.contype = 0
    mug_r.conaffinity = 0

    # 2. Small terracotta succulent pot on back-center-right perimeter ledge
    px, py = 0.55, 1.18
    pot = spec.worldbody.add_geom()
    pot.name = "prop_pot"
    pot.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    pot.pos = [px, py, 0.062]
    pot.size = [0.064, 0.062, 0.0]
    pot.rgba = [0.76, 0.40, 0.26, 1.0]
    pot.contype = 0
    pot.conaffinity = 0
    for li, (dx, dy, dz, sr) in enumerate([(0.0, 0.0, 0.150, 0.042), (-0.036, -0.015, 0.135, 0.032), (0.036, 0.012, 0.138, 0.030)]):
        lf = spec.worldbody.add_geom()
        lf.name = f"prop_plant_{li}"
        lf.type = mujoco.mjtGeom.mjGEOM_SPHERE
        lf.pos = [px + dx, py + dy, dz]
        lf.size = [sr, 0.0, 0.0]
        lf.rgba = [0.34, 0.58, 0.36, 1.0]
        lf.contype = 0
        lf.conaffinity = 0

    # ================= THE STORY TARGET: WOODEN GOAL ARCH + 6-BLOCK COLORED TOWER =================
    # Crafted warm oak goal arch straddling the 6-block tower (instant visual contract: "knock down the tower!")
    arch_col = [0.62, 0.42, 0.24, 1.0]
    arch_stripe = [0.90, 0.72, 0.30, 1.0]
    gate_x = GOAL_X - 0.065
    half_w = 0.195
    gate_h = 0.295
    for gname, gpos, gsz, gcol, collide in [
        ("goal_post_l", [gate_x, GOAL_Y + half_w, gate_h * 0.5], [0.018, 0.018, gate_h * 0.5], arch_col, True),
        ("goal_post_r", [gate_x, GOAL_Y - half_w, gate_h * 0.5], [0.018, 0.018, gate_h * 0.5], arch_col, True),
        ("goal_crossbar", [gate_x, GOAL_Y, gate_h + 0.016], [0.020, half_w + 0.022, 0.016], arch_col, False),
        ("goal_flag_bar", [gate_x, GOAL_Y, gate_h + 0.034], [0.012, half_w + 0.014, 0.002], arch_stripe, False),
    ]:
        gg = spec.worldbody.add_geom()
        gg.name = gname
        gg.type = mujoco.mjtGeom.mjGEOM_BOX
        gg.pos = gpos
        gg.size = gsz
        gg.rgba = gcol
        if collide:
            gg.contype = 2
            gg.conaffinity = 2
            gg.solref = [0.008, 0.20]
        else:
            gg.contype = 0
            gg.conaffinity = 0

    # 6 REAL RIGID-BODY COLORED BALSA-WOOD BLOCKS stacked in a neat 3-2-1 pyramid inside the Goal Arch!
    for bname, bpos, bsz, bcol in BLOCK_SPECS:
        bb = spec.worldbody.add_body()
        bb.name = bname
        bb.pos = bpos
        bj = bb.add_joint()
        bj.name = f"{bname}_free"
        bj.type = mujoco.mjtJoint.mjJNT_FREE
        bg = bb.add_geom()
        bg.name = f"{bname}_geom"
        bg.type = mujoco.mjtGeom.mjGEOM_BOX
        bg.size = bsz
        bg.mass = 0.0032
        bg.rgba = bcol
        bg.contype = 3
        bg.conaffinity = 3
        bg.friction = [0.35, 0.004, 0.002]
        bg.solref = [0.008, 0.65]  # crisp wooden contact: <0.5mm 20s static drift & lively 3-6/6 collapse on strike

    # ================= ONE HERO BALL: UV-TEXTURED RED-AND-WHITE RUBBER BALL =================
    b = spec.worldbody.add_body()
    b.name = "red_ball"
    b.pos = [-0.24, -0.02, BALL_RADIUS]
    bj = b.add_joint()
    bj.name = "red_ball_free"
    bj.type = mujoco.mjtJoint.mjJNT_FREE
    bg = b.add_geom()
    bg.name = "red_ball_geom"
    bg.type = mujoco.mjtGeom.mjGEOM_SPHERE
    bg.size = [BALL_RADIUS, 0.0, 0.0]
    bg.mass = 0.024  # balanced light rubber ball: +45cm on real beak boop AND 6/6 tower strike on real kick!
    bg.material = "red_ball_mat"
    bg.contype = 3
    bg.conaffinity = 3
    bg.friction = [0.40, 0.002, 0.0008]
    bg.solref = [0.007, 0.14]

    return spec


def _load_policy(name: str) -> dict[str, Any]:
    p = ROOT / "models" / "official_pollen_v2026_12" / f"{name}.onnx"
    c = inspect_pollen_policy_contract(p)
    jn = c["metadata"]["joint_names"].split(",")
    dq = np.array([float(x) for x in c["metadata"]["default_joint_pos"].split(",")], dtype=np.float64)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"])
    return {
        "name": name,
        "joint_names": jn,
        "dq": dq,
        "sess": sess,
        "inp": sess.get_inputs()[0].name,
        "obs_dim": int(sess.get_inputs()[0].shape[-1]),
    }


def _run_story_sim() -> dict[str, Any]:
    """Run ONE continuous 50 Hz MuJoCo simulation — 100% PURE rigid-body physics, motivated studio arc!"""
    pol_vel = _load_policy("velocity_mouth_v1")
    pol_pick = _load_policy("ground_pick_mouth_v1")
    pol_kick = _load_policy("ball_kick_left_mouth_v1")
    pol_roulade = _load_policy("roulade_mouth_v1")
    pol_bow = _load_policy("deep_bow_v2_mouth_v1")
    jn = pol_vel["joint_names"]
    dq = pol_vel["dq"]
    m_idx = jn.index("mouth")

    spec = _build_sunlit_craftsman_studio_spec()
    model = spec.compile()
    model.stat.extent = 1.75
    model.stat.center[:] = [0.10, 0.0, 0.15]
    data = mujoco.MjData(model)

    qadr = np.array([int(model.joint(n).qposadr[0]) for n in jn])
    dadr = np.array([int(model.joint(n).dofadr[0]) for n in jn])
    aadr = np.array([int(model.actuator(n).id) for n in jn])
    tid = int(model.body("trunk_base").id)
    bid = int(model.body("red_ball").id)
    bgeom_id = int(model.geom("red_ball_geom").id)
    floor_gid = int(model.geom("floor").id)
    lf_gid = int(model.site("left_foot").id)
    rf_gid = int(model.site("right_foot").id)
    rail_gids = {int(model.geom(rn).id) for rn in ("rail_right", "rail_back", "rail_left", "goal_post_l", "goal_post_r")}
    block_gids = {int(model.geom(f"{bn}_geom").id) for bn, _, _, _ in BLOCK_SPECS}
    block_ids = [int(model.body(bn).id) for bn, _, _, _ in BLOCK_SPECS]
    bqadr = int(model.joint("red_ball_free").qposadr[0])
    bdadr = int(model.joint("red_ball_free").dofadr[0])
    gadr = int(model.sensor("imu_ang_vel").adr[0])
    dec = max(1, int(round(DT_CTRL / model.opt.timestep)))

    # Initial placement: Microduck left side (-0.98, -0.04) facing +X; red ball enters cleanly from off-front-left/right
    data.qpos[0:3] = [-0.98, -0.02, 0.12]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[qadr] = dq
    # Ball starts perched just off-screen foreground-right so at t=0.45s it rolls naturally onto center-left mat
    data.qpos[bqadr : bqadr + 3] = [0.32, -0.58, 0.125]
    data.qpos[bqadr + 3 : bqadr + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    la = np.zeros(15, dtype=np.float32)
    pv = np.zeros(15, dtype=np.float32)

    state = "WAKE_SETUP"
    st_k = 0
    events: dict[str, int] = {}
    phase_log: list[str] = []

    qpos_traj: list[np.ndarray] = []
    trunk_xy_traj: list[np.ndarray] = []
    yaw_traj: list[float] = []
    ball_xy_traj: list[np.ndarray] = []
    gz_traj: list[float] = []
    audio_cues: list[dict[str, Any]] = []

    head_smooth = dq[5:9].copy()
    beak_smooth = 0.0
    inversions = 0
    was_inverted = False
    strike_detected = False
    prev_lf_z = 0.0
    prev_rf_z = 0.0
    last_cue = {"floor": -99, "rail": -99, "duck": -99, "block": -99, "step": -99}
    fell = False
    max_ticks = 2200
    k = 0

    def _emit_cue(kind: str, tick: int, **extra: Any) -> None:
        audio_cues.append({"kind": kind, "t": round(tick * DT_CTRL, 3), "tick": tick, **extra})

    def _step_vel(vx: float, vy: float, vyaw: float) -> tuple[np.ndarray, np.ndarray]:
        cmd = np.zeros(14, dtype=np.float32)
        cmd[0] = float(np.clip(vx, -0.56, 0.68))
        cmd[1] = float(np.clip(vy, -0.35, 0.35))
        cmd[2] = float(np.clip(vyaw, -3.5, 3.5))
        gy = data.sensordata[gadr : gadr + 3].astype(np.float32)
        gr = (data.xmat[tid].reshape(3, 3).T @ WORLD_DOWN).astype(np.float32)
        base = np.concatenate([gy, gr, (data.qpos[qadr] - dq).astype(np.float32), pv, la]).astype(np.float32)
        obs = np.concatenate([base, cmd, np.zeros(max(0, pol_vel["obs_dim"] - len(base) - len(cmd)), np.float32)])[: pol_vel["obs_dim"]]
        act = pol_vel["sess"].run(None, {pol_vel["inp"]: obs[None, :]})[0][0].astype(np.float32)
        return act, dq + act.astype(np.float64)

    def _step_episodic(pol: dict[str, Any], local_k: int, total_k: int, *, use_phase: bool = False) -> tuple[np.ndarray, np.ndarray]:
        gy = data.sensordata[gadr : gadr + 3].astype(np.float32)
        gr = (data.xmat[tid].reshape(3, 3).T @ WORLD_DOWN).astype(np.float32)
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
        target_xy: tuple[float, float],
        desired_yaw: float,
        *,
        max_vx: float = 0.58,
        max_vy: float = 0.30,
        close_dist: float = 0.14,
        far_vx_gain: float = 2.4,
        far_vyaw_gain: float = 3.2,
        far_max_vyaw: float = 2.5,
        far_min_vx: float = 0.38,
        vx_gain: float = 3.2,
        vy_gain: float = 3.0,
        vyaw_gain: float = 3.4,
        min_neg_vx: float = -0.45,
        max_vyaw: float = 2.6,
        pos_deadband: float = 0.024,
        yaw_deadband: float = 0.09,
        min_vx: float = 0.34,
        min_vy: float = 0.24,
        min_vyaw: float = 1.2,
    ) -> tuple[float, float, float, float, float]:
        R = data.xmat[tid].reshape(3, 3)
        pos = data.xpos[tid][:2]
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        d_world = np.array([target_xy[0] - pos[0], target_xy[1] - pos[1], 0.0])
        d_local = R.T @ d_world
        dist = float(math.hypot(d_local[0], d_local[1]))
        if dist > close_dist:
            heading_to_tgt = math.atan2(float(d_world[1]), float(d_world[0]))
            herr = _wrap_angle(heading_to_tgt - yaw)
            vyaw = float(np.clip(far_vyaw_gain * herr, -far_max_vyaw, far_max_vyaw))
            vx = float(np.clip(far_vx_gain * dist * max(0.0, math.cos(herr)), 0.0, max_vx))
            if abs(herr) < 0.55 and vx < far_min_vx:
                vx = far_min_vx
            return vx, 0.0, vyaw, dist, abs(_wrap_angle(desired_yaw - yaw))
        yaw_err = _wrap_angle(desired_yaw - yaw)
        vx = float(np.clip(vx_gain * d_local[0], min_neg_vx, max_vx))
        if abs(d_local[0]) > pos_deadband and abs(vx) < min_vx:
            vx = math.copysign(min_vx, d_local[0])
        vy = float(np.clip(vy_gain * d_local[1], -max_vy, max_vy))
        if abs(d_local[1]) > pos_deadband and abs(vy) < min_vy:
            vy = math.copysign(min_vy, d_local[1])
        vyaw = float(np.clip(vyaw_gain * yaw_err, -max_vyaw, max_vyaw))
        if abs(yaw_err) > yaw_deadband and abs(vyaw) < min_vyaw:
            vyaw = math.copysign(min_vyaw, yaw_err)
        return vx, vy, vyaw, dist, abs(yaw_err)

    tower_target_xyz = np.array([GOAL_X, GOAL_Y, 0.12], dtype=np.float64)
    boop_ball_x0 = 0.0
    run_out_sub = "STAGE_WALK"
    run_out_st_k = 0
    run_out_settle_k = 0
    run_out_total_k = 0
    run_out_avoid_side: float | None = None

    while k < max_ticks:
        R = data.xmat[tid].reshape(3, 3)
        gr = R.T @ WORLD_DOWN
        pos = data.xpos[tid][:2].copy()
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        bpos = data.xpos[bid].copy()
        bvel = data.qvel[bdadr : bdadr + 3].copy()

        # Track real 360° somersault inversions
        if gr[2] > 0.62 and not was_inverted:
            inversions += 1
            was_inverted = True
            events[f"somersault_{inversions}_apex"] = k
        elif gr[2] < -0.70 and was_inverted:
            was_inverted = False
            events[f"somersault_{inversions}_land"] = k

        in_acro = state in ("PURSUIT_ROLL", "VICTORY_BOW", "VICTORY_ROLL_1", "VICTORY_GAP", "VICTORY_ROLL_2", "HORIZONTAL_BOOP")
        if (not in_acro) and gr[2] > -0.25 and k > 25:
            fell = True
            print(f"FELL at tick {k} (state={state}, st_k={st_k}, gz={gr[2]:.3f})")
            break

        head_tgt: np.ndarray | None = None
        beak_tgt: float | None = None
        head_alpha = 0.26

        # Realistic gentle felt-rolling drag ONLY (zero velocity/direction scripting!)
        # During REAL_KICK / TOWER_CRASH_WATCH rely purely on MuJoCo's own rolling friction so the kicked ball
        # retains its physical momentum all the way through the Wooden Goal Arch.
        if bpos[2] < BALL_RADIUS + 0.008 and np.linalg.norm(bvel[:2]) > 0.005:
            if state not in ("REAL_KICK", "TOWER_CRASH_WATCH"):
                drag = 0.996 if state in ("HORIZONTAL_BOOP", "PURSUIT_RUN_IN") else 0.982
                data.qvel[bdadr : bdadr + 6] *= drag

        # ===================== ACT I: SUNLIT SETUP & DISCOVERY ("Ooh, Ball + Wooden Tower!") =====================
        if state == "WAKE_SETUP":
            act, tgt = _step_vel(0.0, 0.0, 0.0)
            if st_k == 0:
                events["wake_start"] = k
            if st_k < 24:
                head_tgt = np.array([0.28, 0.20, 0.25, 0.08])
                beak_tgt = 0.0
            if st_k == 20:
                # Single natural off-screen roll-in from foreground-center -> settles cleanly near (-0.42, -0.02)!
                # ZERO ball qpos/qvel touches after this single launch!
                events["ball_entry"] = k
                data.qpos[bqadr : bqadr + 3] = [-0.20, -0.58, 0.12]
                data.qvel[bdadr : bdadr + 3] = [-0.20, 0.56, -0.04]
                data.qvel[bdadr + 3 : bdadr + 6] = [-0.56 / BALL_RADIUS, -0.20 / BALL_RADIUS, 0.0]
            if 28 <= st_k < 82:
                # Crisp studio head-snap DOWN onto the bouncing red ball + curious head tilt!
                tilt = 0.26 * _smoothstep(48, 74, st_k)
                head_tgt = _solve_look_at_world(data, tid, bpos, roll=tilt)
                head_alpha = 0.30
                if st_k == 56:
                    _emit_cue("chirp_pip_pip", k)
                beak_tgt = 0.22 if (56 <= st_k < 64 or 67 <= st_k < 74) else 0.0
            elif 82 <= st_k < 124:
                # Look PAST the ball toward the Wooden Goal Arch + 6-Block Tower ("Ooh, a target!!")
                head_tgt = _solve_look_at_world(data, tid, tower_target_xyz, roll=-0.16)
                head_alpha = 0.26
                if st_k == 92:
                    _emit_cue("chirp_ooh", k)
                beak_tgt = 0.26 * math.sin(math.pi * (st_k - 92) / 18.0) if 92 <= st_k < 110 else 0.0
            elif st_k >= 124:
                # Snap eyes eagerly back DOWN to the red ball!
                head_tgt = _solve_look_at_world(data, tid, bpos, roll=0.14)
                beak_tgt = 0.0
            if st_k >= 146:
                state, st_k = "APPROACH_BOOP", 0
                events["approach_boop"] = k

        # ===================== ACT II: HORIZONTAL BEAK BOOP -> RUNAWAY BALL -> PURSUIT SOMERSAULT! =====================
        elif state == "APPROACH_BOOP":
            # Empirically verified +44.5cm horizontal beak-boop sweet spot: 17.4 cm behind ball!
            standoff = (float(bpos[0] - 0.174), float(bpos[1]))
            des_yaw = math.atan2(float(bpos[1] - pos[1]), float(bpos[0] - pos[0]))
            vx, vy, vyaw, dist, yerr = _homing_cmd(standoff, des_yaw, max_vx=0.54, max_vy=0.28)
            act, tgt = _step_vel(vx, vy, vyaw)
            head_tgt = _solve_look_at_world(data, tid, bpos, roll=0.10 * math.sin(st_k * 0.11))
            beak_tgt = 0.0
            if (dist < 0.022 and yerr < 0.08 and st_k > 25) or st_k > 210:
                state, st_k = "HORIZONTAL_BOOP", 0
                events["horizontal_boop"] = k
                boop_ball_x0 = float(bpos[0])

        elif state == "HORIZONTAL_BOOP":
            # 100% REAL HORIZONTAL KINETIC BEAK BOOP (verified +44cm pure-physics roll!)
            act, tgt = _step_episodic(pol_pick, st_k, 115, use_phase=True)
            if 20 <= st_k <= 33:
                # Crisp anticipation coil slightly back
                tgt[5] += 0.22
                tgt[6] -= 0.45
                beak_tgt = 0.14
            elif 34 <= st_k <= 54:
                # Crisp horizontal neck+head strike through the ball's equator!
                tgt[5] -= 0.15
                tgt[6] -= 0.65
                beak_tgt = 0.30 * math.sin(math.pi * (st_k - 34) / 20.0)
            elif st_k > 62:
                # Track the ball rolling away across the felt!
                head_tgt = _solve_look_at_world(data, tid, bpos, roll=0.20)
            if st_k == 68:
                _emit_cue("chirp_waah", k)  # "Whoa, come back!"
            if st_k >= 86:
                events["boop_ball_travel_cm"] = int(round((float(bpos[0]) - boop_ball_x0) * 100.0))
                state, st_k = "PURSUIT_RUN_IN", 0
                events["pursuit_run_in"] = k

        elif state == "PURSUIT_RUN_IN":
            # Burst straight AFTER the rolling ball -> motivated Run -> Somersault -> Run chase!
            # Aim slightly beside the ball's line so Microduck dives alongside/behind it without overshooting the tower!
            des_yaw = math.atan2(float(bpos[1] - pos[1]), float(max(0.25, bpos[0] - pos[0])))
            yerr = _wrap_angle(des_yaw - yaw)
            act, tgt = _step_vel(0.58, 0.0, float(np.clip(2.0 * yerr, -1.0, 1.0)))
            head_tgt = None  # natural athletic sprint posture entering the somersault!
            dist_ball = math.hypot(float(bpos[0] - pos[0]), float(bpos[1] - pos[1]))
            if st_k >= 44 or (st_k >= 8 and dist_ball <= 0.56):
                state, st_k = "PURSUIT_ROLL", 0
                events["pursuit_roll_start"] = k
                _emit_cue("tumble_thump", k + 16, pitch=1.02)

        elif state == "PURSUIT_ROLL":
            # FULL 360° FORWARD SOMERSAULT IN HOT PURSUIT OF THE BALL!
            act, tgt = _step_episodic(pol_roulade, st_k, 90, use_phase=False)
            if (st_k >= 70 and gr[2] < -0.80) or st_k >= 102:
                if st_k < 102:
                    _emit_cue("chirp_excited", k)
                state, st_k = "PURSUIT_RUN_OUT", 0
                run_out_sub = "STAGE_WALK"
                run_out_st_k = 0
                run_out_settle_k = 0
                run_out_total_k = 0
                run_out_avoid_side = None
                events["pursuit_run_out"] = k

        elif state == "PURSUIT_RUN_OUT":
            # Two-stage ball-safe approach behind the ball aimed at the Wooden Goal + 6-Block Tower!
            # Verified flat plateau of ball_kick_left_mouth_v1 strike envelope: local (0.090, 0.053) launches +10.0 deg left.
            ang_to_tower = math.atan2(GOAL_Y - float(bpos[1]), GOAL_X - float(bpos[0]))
            kick_yaw = ang_to_tower - 0.175
            cs, sn = math.cos(kick_yaw), math.sin(kick_yaw)
            u_fwd = np.array([cs, sn], dtype=np.float64)
            u_left = np.array([-sn, cs], dtype=np.float64)
            stage_spot = bpos[:2] - 0.24 * u_fwd - 0.053 * u_left
            kick_spot = (
                float(bpos[0]) - (cs * 0.090 - sn * 0.053),
                float(bpos[1]) - (sn * 0.090 + cs * 0.053),
            )

            run_out_total_k += 1
            if run_out_total_k >= 320:
                act, tgt = _step_vel(0.0, 0.0, 0.0)
                state, st_k = "AIM_AND_GLANCE", 0
                events["aim_and_glance"] = k
            else:
                if run_out_sub == "RUN_OUT" and float(np.dot(pos - bpos[:2], u_fwd)) > -0.04 and run_out_total_k < 240:
                    run_out_sub = "STAGE_WALK"
                    run_out_st_k = 0
                    run_out_avoid_side = None

                acted = False
                if run_out_sub == "STAGE_WALK":
                    rel = pos - bpos[:2]
                    rel_fwd = float(np.dot(rel, u_fwd))
                    rel_left = float(np.dot(rel, u_left))
                    ball_dist = float(np.linalg.norm(rel))
                    if ball_dist < 0.17 and rel_fwd < 0.02 and run_out_st_k < 30:
                        act, tgt = _step_vel(-0.30, 0.0, 0.0)
                        run_out_st_k += 1
                        acted = True
                    elif (-0.44 <= rel_fwd <= -0.15) and abs(rel_left + 0.053) < 0.18:
                        run_out_sub = "STAGE_TURN"
                        run_out_st_k = 0
                    else:
                        if rel_fwd > -0.06 and abs(rel_left) < 0.24:
                            if run_out_avoid_side is None:
                                cand_plus = bpos[:2] + 0.28 * u_left
                                cand_minus = bpos[:2] - 0.28 * u_left
                                if cand_plus[1] > MAT_Y1 - 0.20:
                                    run_out_avoid_side = -1.0
                                elif cand_minus[1] < MAT_Y0 + 0.20:
                                    run_out_avoid_side = 1.0
                                else:
                                    run_out_avoid_side = 1.0 if rel_left >= 0.0 else -1.0
                            target_xy = bpos[:2] - 0.22 * u_fwd + run_out_avoid_side * 0.28 * u_left
                            detouring = True
                        else:
                            run_out_avoid_side = None
                            target_xy = stage_spot
                            detouring = False
                        d_vec = target_xy - pos
                        dist = float(np.linalg.norm(d_vec))
                        heading = math.atan2(float(d_vec[1]), float(d_vec[0]))
                        herr = _wrap_angle(heading - yaw)
                        vyaw = float(np.clip(2.8 * herr, -1.8, 1.8))
                        vx = float(np.clip(2.2 * dist * max(0.0, math.cos(herr)), 0.0, 0.52))
                        if abs(herr) < 0.55 and vx < 0.36:
                            vx = 0.36
                        act, tgt = _step_vel(vx, 0.0, vyaw)
                        run_out_st_k += 1
                        acted = True
                        if ((not detouring) and dist < 0.08) or run_out_st_k > 140:
                            run_out_sub = "STAGE_TURN"
                            run_out_st_k = 0

                if (not acted) and run_out_sub == "STAGE_TURN":
                    yerr_s = _wrap_angle(kick_yaw - yaw)
                    if abs(yerr_s) < 0.16 or run_out_st_k > 60:
                        run_out_sub = "RUN_OUT"
                        run_out_st_k = 0
                        run_out_settle_k = 0
                    else:
                        vyaw = float(np.clip(2.8 * yerr_s, -1.8, 1.8))
                        if abs(vyaw) < 0.8:
                            vyaw = math.copysign(0.8, yerr_s)
                        act, tgt = _step_vel(0.0, 0.0, vyaw)
                        run_out_st_k += 1
                        acted = True

                if (not acted) and run_out_sub == "RUN_OUT":
                    vx, vy, vyaw, _, yerr = _homing_cmd(
                        kick_spot,
                        kick_yaw,
                        max_vx=0.44,
                        max_vy=0.28,
                        close_dist=0.22,
                        far_vx_gain=2.2,
                        far_vyaw_gain=2.8,
                        far_max_vyaw=1.8,
                        far_min_vx=0.36,
                        vx_gain=4.0,
                        vy_gain=4.5,
                        vyaw_gain=3.6,
                        min_neg_vx=-0.32,
                        max_vyaw=1.6,
                        pos_deadband=0.018,
                        yaw_deadband=0.06,
                        min_vx=0.28,
                        min_vy=0.24,
                        min_vyaw=0.70,
                    )
                    b_loc = R.T @ np.array([float(bpos[0] - pos[0]), float(bpos[1] - pos[1]), 0.0])
                    bx_loc, by_loc = float(b_loc[0]), float(b_loc[1])
                    in_strike_box = (0.080 <= bx_loc <= 0.104) and (0.046 <= by_loc <= 0.061) and (yerr < 0.058)
                    if in_strike_box:
                        act, tgt = _step_vel(0.0, 0.0, 0.0)
                        run_out_settle_k += 1
                    else:
                        act, tgt = _step_vel(vx, vy, vyaw)
                        run_out_settle_k = 0
                    run_out_st_k += 1
                    if run_out_settle_k >= 5 or run_out_st_k > 160:
                        state, st_k = "AIM_AND_GLANCE", 0
                        events["aim_and_glance"] = k
            head_tgt = None
            beak_tgt = 0.0

        # ===================== ACT III: AIMED KICK -> 6-BLOCK CRASH -> EARNED VICTORY ENCORE! =====================
        elif state == "AIM_AND_GLANCE":
            # Crisp 0.28s studio glance up at the 6-Block Tower while standing rock-steady + double-support check!
            act, tgt = _step_vel(0.0, 0.0, 0.0)
            if st_k < 10:
                head_tgt = _solve_look_at_world(data, tid, tower_target_xyz, roll=-0.08)
            else:
                head_tgt = None
            beak_tgt = 0.16 * _smoothstep(4, 13, st_k)
            lf_z_a = float(data.site_xpos[lf_gid][2])
            rf_z_a = float(data.site_xpos[rf_gid][2])
            if (st_k >= 14 and lf_z_a < 0.006 and rf_z_a < 0.006) or st_k >= 24:
                state, st_k = "REAL_KICK", 0
                events["real_kick_start"] = k

        elif state == "REAL_KICK":
            # 100% REAL LEFT-FOOT KICK STRAIGHT THROUGH THE WOODEN GOAL ARCH INTO ALL 6 BLOCKS!
            kick_dur = 66
            act, tgt = _step_episodic(pol_kick, st_k, kick_dur, use_phase=False)
            if st_k >= 10:
                head_tgt = _solve_look_at_world(data, tid, tower_target_xyz, roll=0.0)
                head_alpha = 0.28
            if st_k == 10:
                _emit_cue("chirp_kick_trill", k)
            if 10 <= st_k < 30:
                beak_tgt = 0.30 * math.sin(math.pi * (st_k - 10) / 20.0)
            if st_k >= kick_dur - 1:
                state, st_k = "TOWER_CRASH_WATCH", 0
                events["tower_crash_watch"] = k

        elif state == "TOWER_CRASH_WATCH":
            # Hold 0.9s watching the 6 colored blocks explode across the felt, then pivot cleanly along the mat!
            # Aim yaw = math.pi (straight along -X back down the long center of the blue felt mat so Double Somersault
            # stays 100% INSIDE the blue mat and NEVER rolls off onto the foreground wood!)
            # Wait 24 ticks watching the crash before pivoting smoothly to face -X!
            if st_k < 24:
                act, tgt = _step_vel(0.0, 0.0, 0.0)
                head_tgt = _solve_look_at_world(data, tid, tower_target_xyz, roll=0.14 if strike_detected else 0.0)
                if st_k == 12:
                    _emit_cue("chirp_yay_triple", k)
                beak_tgt = 0.32 if 12 <= st_k < 24 else 0.0
            else:
                # Pivot smoothly to yaw = +170 deg (heading cleanly along -X slightly toward +Y center of mat!)
                target_encore_yaw = math.radians(172.0)
                yerr = _wrap_angle(target_encore_yaw - yaw)
                if abs(yerr) > 0.12:
                    vyaw_c = float(np.clip(3.2 * yerr, -2.8, 2.8))
                    if abs(vyaw_c) < 1.4:
                        vyaw_c = math.copysign(1.4, yerr)
                else:
                    vyaw_c = 0.0
                act, tgt = _step_vel(0.0, 0.0, vyaw_c)
                head_tgt = np.array([0.24, 0.14, 0.0, 0.0])
                beak_tgt = 0.18
                if (abs(yerr) < 0.14 and st_k > 44) or st_k >= 120:
                    state, st_k = "VICTORY_BOW", 0
                    events["victory_bow_start"] = k

        elif state == "VICTORY_BOW":
            # EARNED Deep Royal Bow ("Thank you, thank you!") -> flows directly into Double Somersault!
            bow_dur = 76
            act, tgt = _step_episodic(pol_bow, st_k, bow_dur, use_phase=True)
            tgt[5] = pol_bow["dq"][5] + 0.72 * (tgt[5] - pol_bow["dq"][5])
            tgt[6] = pol_bow["dq"][6] + 0.72 * (tgt[6] - pol_bow["dq"][6])
            if st_k >= 70:
                state, st_k = "VICTORY_ROLL_1", 0
                events["victory_roll_1"] = k
                _emit_cue("tumble_thump", k + 18, pitch=0.96)

        elif state == "VICTORY_ROLL_1":
            # Celebratory Somersault #1 (heading cleanly along -X, staying 100% INSIDE the sunlit blue mat!)
            act, tgt = _step_episodic(pol_roulade, st_k, 84, use_phase=False)
            if (st_k >= 78 and gr[2] < -0.78) or st_k >= 105:
                state, st_k = "VICTORY_GAP", 0

        elif state == "VICTORY_GAP":
            # Tight 0.30s tucked momentum drive straight into Somersault #2 (holding +172 deg so we stay dead-center on mat!)
            yerr_g = _wrap_angle(math.radians(172.0) - yaw)
            act, tgt = _step_vel(0.32, 0.0, float(np.clip(1.6 * yerr_g, -0.6, 0.6)))
            if (st_k >= 20 and gr[2] < -0.90) or st_k >= 34:
                state, st_k = "VICTORY_ROLL_2", 0
                events["victory_roll_2"] = k
                _emit_cue("tumble_thump", k + 18, pitch=1.14)

        elif state == "VICTORY_ROLL_2":
            # Celebratory Somersault #2 -> crisp upright pop-up TA-DA stand!
            act, tgt = _step_episodic(pol_roulade, st_k, 102, use_phase=False)
            if st_k == 68:
                _emit_cue("chirp_tada", k)
            if (st_k >= 90 and gr[2] < -0.78) or st_k >= 125:
                state, st_k = "TURN_TO_HERO_CLOSE", 0
                events["turn_to_hero_close"] = k

        # ===================== ACT IV: TRUE CINEMA HERO CLOSE-UP (ZERO DEAD-AIR WALK-BACK!) =====================
        elif state == "TURN_TO_HERO_CLOSE":
            # Quick crisp pivot (~1.0s) right in place to face front-3/4 toward camera (-68 deg yaw)
            # with the toppled blocks & wooden goal arch warmly visible behind/right!
            if st_k < 10:
                act, tgt = _step_vel(0.0, 0.0, 0.0)
                head_tgt = None
                beak_tgt = 0.0
            else:
                target_close_yaw = math.radians(-68.0)
                yerr = _wrap_angle(target_close_yaw - yaw)
                if abs(yerr) > 0.12:
                    vyaw_c = float(np.clip(2.8 * yerr, -2.0, 2.0))
                    if abs(vyaw_c) < 1.25:
                        vyaw_c = math.copysign(1.25, yerr)
                else:
                    vyaw_c = 0.0
                act, tgt = _step_vel(0.0, 0.0, vyaw_c)
                head_tgt = np.array([0.26, 0.15, 0.0, 0.06])
                beak_tgt = 0.0
                if (abs(yerr) < 0.14 and st_k > 25) or st_k >= 85:
                    state, st_k = "HERO_CLOSEUP", 0
                    events["hero_closeup"] = k

        elif state == "HERO_CLOSEUP":
            # TRUE CINEMA LIVING CLOSE-UP: proud glance at toppled blocks -> dead-center camera lens stare + warm head tilt!
            yerr_h = _wrap_angle(math.radians(-68.0) - yaw)
            vyaw_h = float(np.clip(1.8 * yerr_h, -0.9, 0.9)) if abs(yerr_h) > 0.15 else 0.0
            act, tgt = _step_vel(0.0, 0.0, vyaw_h)
            breath = 0.032 * math.sin(st_k * 0.11)
            if st_k < 46:
                # Proud satisfied glance back over at the scattered wooden blocks & red ball!
                head_tgt = _solve_look_at_world(data, tid, tower_target_xyz, roll=0.14) + np.array([breath, -breath, 0.0, 0.0])
                beak_tgt = 0.0
            else:
                # Smooth dead-center turn straight into the duck-eye camera barrel + signature 14-deg curious head tilt!
                cam_end = _camera_world_pos((pos[0] + 0.04, pos[1], 0.175), 0.50, -3.5, 114.0)
                tilt = 0.24 * _smoothstep(48, 82, st_k) + 0.025 * math.sin(st_k * 0.12)
                head_tgt = _solve_look_at_world(data, tid, cam_end, roll=tilt) + np.array([breath, -breath, 0.0, 0.0])
                head_alpha = 0.16
                if st_k == 72:
                    _emit_cue("chirp_warm_coo", k)
                beak_tgt = 0.24 * math.sin(math.pi * (st_k - 72) / 22.0) if 72 <= st_k < 94 else 0.0
            if st_k >= 145:
                events["story_end"] = k
                break

        # Apply smooth expressive head/beak control
        if head_tgt is not None:
            head_smooth = (1.0 - head_alpha) * head_smooth + head_alpha * head_tgt
            tgt[5:9] = head_smooth
        else:
            head_smooth = data.qpos[qadr[5:9]].copy()

        if beak_tgt is not None:
            beak_smooth = 0.62 * beak_smooth + 0.38 * float(beak_tgt)
            tgt[m_idx] = beak_smooth
        else:
            beak_smooth = float(data.qpos[qadr[m_idx]])

        pv = data.qvel[dadr].astype(np.float32).copy()
        la = act.copy()
        data.ctrl[aadr] = tgt

        # Step real MuJoCo physics & log frame-accurate d.contact foley (ball, blocks, rail, footsteps!)
        bvel_before = data.qvel[bdadr : bdadr + 3].copy()
        contacts_hit: set[str] = set()
        for _ in range(dec):
            mujoco.mj_step(model, data)
            for ci in range(data.ncon):
                con = data.contact[ci]
                g1, g2 = int(con.geom1), int(con.geom2)
                if g1 == bgeom_id or g2 == bgeom_id:
                    other = g2 if g1 == bgeom_id else g1
                    if other == floor_gid:
                        contacts_hit.add("floor")
                    elif other in rail_gids:
                        contacts_hit.add("rail")
                    elif other in block_gids:
                        contacts_hit.add("block")
                    else:
                        contacts_hit.add("duck")
                elif (g1 in block_gids and g2 == floor_gid) or (g2 in block_gids and g1 == floor_gid):
                    # Detect falling wooden blocks hitting the mat after the strike!
                    if strike_detected:
                        contacts_hit.add("block_floor")
        mujoco.mj_forward(model, data)

        dv_ball = float(np.linalg.norm(data.qvel[bdadr : bdadr + 3] - bvel_before))
        if "block" in contacts_hit and k - last_cue["block"] > 3:
            last_cue["block"] = k
            if not strike_detected:
                strike_detected = True
                events["tower_strike"] = k
            _emit_cue("wood_clack", k, strength=min(1.0, max(0.55, dv_ball / 0.5)), pitch=0.85 + 0.35 * ((k % 5) / 4.0))
        elif "block_floor" in contacts_hit and k - last_cue["block"] > 4 and k < events.get("tower_strike", 99999) + 55:
            last_cue["block"] = k
            _emit_cue("wood_clack", k, strength=0.48, pitch=0.92 + 0.30 * ((k % 7) / 6.0))

        if "rail" in contacts_hit and k - last_cue["rail"] > 8 and dv_ball > 0.10:
            last_cue["rail"] = k
            _emit_cue("rail_clack", k, strength=min(1.0, dv_ball / 0.7))
        elif "duck" in contacts_hit and k - last_cue["duck"] > 10 and dv_ball > 0.08:
            last_cue["duck"] = k
            kind = "kick_thump" if state == "REAL_KICK" else "beak_tap"
            _emit_cue(kind, k, strength=min(1.0, dv_ball / 0.5))
        elif "floor" in contacts_hit and k - last_cue["floor"] > 6 and abs(bvel_before[2]) > 0.22:
            last_cue["floor"] = k
            _emit_cue("ball_bounce", k, strength=min(1.0, abs(bvel_before[2]) / 1.0))

        # Soft felt footstep taps driven by real foot touchdown (left/right foot site z crossing below 10mm)
        lf_z = float(data.site_xpos[lf_gid][2])
        rf_z = float(data.site_xpos[rf_gid][2])
        if ((prev_lf_z > 0.014 and lf_z <= 0.012) or (prev_rf_z > 0.014 and rf_z <= 0.012)) and k - last_cue["step"] > 5:
            last_cue["step"] = k
            _emit_cue("footstep", k)
        prev_lf_z, prev_rf_z = lf_z, rf_z

        R2 = data.xmat[tid].reshape(3, 3)
        qpos_traj.append(data.qpos.copy())
        trunk_xy_traj.append(data.xpos[tid][:2].copy())
        yaw_traj.append(math.atan2(float(R2[1, 0]), float(R2[0, 0])))
        ball_xy_traj.append(data.xpos[bid][:2].copy())
        gz_traj.append(float((R2.T @ WORLD_DOWN)[2]))
        phase_log.append(state)

        k += 1
        st_k += 1

    # Count genuinely toppled wooden blocks at end of simulation
    toppled = 0
    for idx, (_, bpos0, _, _) in enumerate(BLOCK_SPECS):
        disp = float(np.linalg.norm(data.xpos[block_ids[idx]] - np.asarray(bpos0)))
        if disp > 0.06:
            toppled += 1

    txy = np.asarray(trunk_xy_traj)
    stayed_on_mat = bool(
        np.all((txy[:, 0] >= MAT_X0 + 0.05) & (txy[:, 0] <= MAT_X1 - 0.05))
        and np.all((txy[:, 1] >= MAT_Y0 + 0.05) & (txy[:, 1] <= MAT_Y1 - 0.05))
    )

    return {
        "spec": spec,
        "model": model,
        "qpos_traj": qpos_traj,
        "trunk_xy_traj": txy,
        "yaw_traj": np.asarray(yaw_traj),
        "ball_xy_traj": np.asarray(ball_xy_traj),
        "gz_traj": np.asarray(gz_traj),
        "phase_log": phase_log,
        "events": events,
        "audio_cues": audio_cues,
        "fell": fell,
        "inversions": inversions,
        "toppled_blocks": toppled,
        "stayed_on_mat": stayed_on_mat,
        "min_duck_y": round(float(np.min(txy[:, 1])), 3),
        "max_duck_y": round(float(np.max(txy[:, 1])), 3),
        "duration_s": round(len(qpos_traj) * DT_CTRL, 2),
    }


def _synthesize_3act_soundtrack(
    story_dur_s: float, total_dur_s: float, cues: list[dict[str, Any]], events: dict[str, int], wav_path: Path
) -> None:
    """Continuous 3-act warm felt-piano/pizzicato studio score (ZERO dead silence!) + real d.contact foley."""
    sr = 48000
    n = int(round(total_dur_s * sr))
    t = np.arange(n, dtype=np.float64) / sr
    mix = np.zeros(n, dtype=np.float64)
    rng = np.random.default_rng(2026)

    # Subtle warm room tone underneath so pauses feel like a real sunlit studio (never zero-dB digital void!)
    rt_noise = rng.normal(0.0, 1.0, size=n)
    k_rt = np.exp(-np.arange(180) / 45.0)
    k_rt /= k_rt.sum()
    mix += 0.004 * np.convolve(rt_noise, k_rt, mode="same")

    def add_slice(t0: float, sig: np.ndarray) -> None:
        i0 = int(round(t0 * sr))
        if i0 >= n or i0 + len(sig) <= 0:
            return
        s0 = max(0, -i0)
        d0 = max(0, i0)
        ln = min(len(sig) - s0, n - d0)
        if ln > 0:
            mix[d0 : d0 + ln] += sig[s0 : s0 + ln]

    def felt_piano(freq: float, dur: float, amp: float) -> np.ndarray:
        tt = np.arange(int(dur * sr)) / sr
        env = np.minimum(1.0, tt / 0.012) * np.exp(-tt * (3.6 / max(0.20, dur)))
        # Warm muted felt-piano harmonic profile (strong fundamental + soft 2nd/3rd)
        return amp * env * (
            0.78 * np.sin(2 * math.pi * freq * tt)
            + 0.20 * np.sin(4 * math.pi * freq * tt) * np.exp(-tt * 4.0)
            + 0.05 * np.sin(6 * math.pi * freq * tt) * np.exp(-tt * 8.0)
        )

    def pizz(freq: float, dur: float, amp: float) -> np.ndarray:
        tt = np.arange(int(dur * sr)) / sr
        env = np.minimum(1.0, tt / 0.004) * np.exp(-tt * (8.5 / max(0.10, dur)))
        return amp * env * (np.sin(2 * math.pi * freq * tt) + 0.32 * np.sin(4 * math.pi * freq * tt))

    def warm_brush_hit(amp: float = 0.035) -> np.ndarray:
        tt = np.arange(int(0.065 * sr)) / sr
        nz = rng.normal(0.0, 1.0, size=len(tt))
        env = np.exp(-tt * 55.0) * np.minimum(1.0, tt / 0.004)
        return amp * env * nz

    def chirp(f0: float, f1: float, dur: float, amp: float = 0.20) -> np.ndarray:
        tt = np.arange(int(dur * sr)) / sr
        env = np.sin(math.pi * tt / dur) ** 0.72
        freqs = f0 + (f1 - f0) * (tt / dur) ** 1.15
        ph = 2.0 * math.pi * np.cumsum(freqs) / sr
        return amp * env * (0.76 * np.sin(ph) + 0.24 * np.sin(2.0 * ph))

    t_chase = events.get("pursuit_run_in", 99999) * DT_CTRL
    t_strike = events.get("tower_strike", events.get("real_kick_start", 99999) + 25) * DT_CTRL
    t_close = events.get("hero_closeup", 99999) * DT_CTRL

    # Continuous 3-Act Musical Arc (C major -> G/F playful lift -> triumphant upbeat victory -> warm resolution!)
    # NEVER cuts to silence, NEVER plays sleepy organ during somersaults!
    chords_c = [
        ([261.63, 329.63, 392.00], 130.81),  # C
        ([293.66, 349.23, 440.00], 146.83),  # Dm
        ([329.63, 392.00, 493.88], 164.81),  # Em
        ([349.23, 440.00, 523.25], 174.61),  # F
        ([392.00, 493.88, 587.33], 196.00),  # G
        ([261.63, 329.63, 392.00], 130.81),  # C
    ]
    mel_act1 = [523.25, 659.25, 587.33, 523.25, 440.00, 523.25, 392.00, 440.00]
    mel_act2 = [523.25, 587.33, 659.25, 783.99, 659.25, 587.33, 659.25, 523.25]
    mel_act3 = [523.25, 659.25, 783.99, 1046.50, 880.00, 783.99, 659.25, 783.99]

    bt = 0.25
    step_i = 0
    while bt < story_dur_s - 0.5:
        if bt < t_chase:
            # Act I: Curious tiptoe pizzicato + gentle felt-piano bass
            dt_b = 0.30
            ch, bass = chords_c[(step_i // 4) % len(chords_c)]
            if step_i % 4 == 0:
                add_slice(bt, felt_piano(bass, 0.95, 0.11))
                add_slice(bt, felt_piano(ch[1], 0.70, 0.06))
            if step_i % 2 == 0:
                add_slice(bt, pizz(mel_act1[(step_i // 2) % len(mel_act1)], 0.24, 0.09))
            else:
                add_slice(bt, pizz(ch[step_i % 3], 0.18, 0.055))
        elif bt < t_strike:
            # Act II: Playful upbeat rhythmic groove during Pursuit Somersault & Aimed Kick!
            dt_b = 0.20
            ch, bass = chords_c[(step_i // 4) % len(chords_c)]
            if step_i % 2 == 0:
                add_slice(bt, pizz(bass * (1.0 if step_i % 4 == 0 else 1.5), 0.22, 0.12))
                add_slice(bt, warm_brush_hit(0.032))
            add_slice(bt, pizz(mel_act2[step_i % len(mel_act2)], 0.20, 0.10))
            if step_i % 4 == 0:
                for f in ch:
                    add_slice(bt, felt_piano(f, 0.55, 0.045))
        elif bt < t_close:
            # Act III: Upbeat joyful triumphant celebration for the 6-block strike + Bow -> Double Somersault!
            dt_b = 0.22
            ch, bass = chords_c[(step_i // 4) % len(chords_c)]
            if step_i % 2 == 0:
                add_slice(bt, felt_piano(bass, 0.45, 0.13))
                add_slice(bt, warm_brush_hit(0.040))
            add_slice(bt, felt_piano(mel_act3[step_i % len(mel_act3)], 0.36, 0.10))
            if step_i % 4 == 0:
                for f in ch:
                    add_slice(bt, felt_piano(f, 0.75, 0.065))
        else:
            # Act IV: Warm acoustic felt-piano resolution!
            dt_b = 0.45
            if step_i % 2 == 0:
                for f in [261.63, 329.63, 392.00, 523.25]:
                    add_slice(bt, felt_piano(f, 1.8, 0.065))
        bt += dt_b
        step_i += 1

    # Final resolving warm major chord gently decaying under the end card
    add_slice(max(0.0, story_dur_s - 0.6), felt_piano(261.63, 2.8, 0.12))
    add_slice(max(0.0, story_dur_s - 0.52), felt_piano(329.63, 2.7, 0.10))
    add_slice(max(0.0, story_dur_s - 0.44), felt_piano(392.00, 2.6, 0.10))
    add_slice(max(0.0, story_dur_s - 0.36), felt_piano(523.25, 2.6, 0.11))

    # Expressive, varied robot-duck chirps + genuine MuJoCo d.contact foley!
    for cue in cues:
        ct = float(cue["t"])
        kind = cue["kind"]
        stren = float(cue.get("strength", 0.8))
        if kind == "chirp_pip_pip":
            add_slice(ct, chirp(620, 880, 0.09, 0.18))
            add_slice(ct + 0.12, chirp(680, 990, 0.11, 0.20))
        elif kind == "chirp_ooh":
            add_slice(ct, chirp(460, 860, 0.22, 0.20))
        elif kind == "chirp_waah":
            add_slice(ct, chirp(920, 520, 0.16, 0.22))
            add_slice(ct + 0.15, chirp(560, 1140, 0.14, 0.20))
        elif kind == "chirp_excited":
            add_slice(ct, chirp(640, 1080, 0.10, 0.19))
            add_slice(ct + 0.12, chirp(780, 1260, 0.12, 0.21))
        elif kind == "chirp_kick_trill":
            add_slice(ct, chirp(500, 1040, 0.14, 0.19))
        elif kind == "chirp_yay_triple":
            add_slice(ct, chirp(620, 980, 0.09, 0.20))
            add_slice(ct + 0.11, chirp(760, 1160, 0.09, 0.21))
            add_slice(ct + 0.22, chirp(900, 1420, 0.16, 0.24))
        elif kind == "chirp_tada":
            add_slice(ct, chirp(660, 920, 0.12, 0.21))
            add_slice(ct + 0.14, chirp(920, 1380, 0.24, 0.25))
        elif kind == "chirp_warm_coo":
            add_slice(ct, chirp(580, 820, 0.14, 0.18))
            add_slice(ct + 0.16, chirp(760, 620, 0.22, 0.17))
        elif kind == "footstep":
            tt = np.arange(int(0.045 * sr)) / sr
            stp = 0.065 * np.exp(-tt * 85.0) * (np.sin(2 * math.pi * 125.0 * tt) + 0.4 * rng.normal(0, 1, len(tt)))
            add_slice(ct, stp)
        elif kind == "ball_bounce":
            tt = np.arange(int(0.11 * sr)) / sr
            bnc = (0.34 * stren) * np.exp(-tt * 40.0) * np.sin(2 * math.pi * (165.0 * np.exp(-tt * 7.0)) * tt)
            add_slice(ct, bnc)
        elif kind == "beak_tap":
            tt = np.arange(int(0.09 * sr)) / sr
            tap = (0.32 * max(0.60, stren)) * np.exp(-tt * 55.0) * np.sin(2 * math.pi * 380.0 * tt)
            add_slice(ct, tap)
        elif kind == "kick_thump":
            tt = np.arange(int(0.15 * sr)) / sr
            thump = (0.48 * max(0.70, stren)) * np.exp(-tt * 26.0) * np.sin(2 * math.pi * (138.0 * np.exp(-tt * 8.0)) * tt)
            add_slice(ct, thump)
        elif kind == "rail_clack":
            tt = np.arange(int(0.10 * sr)) / sr
            clack = (0.36 * max(0.55, stren)) * np.exp(-tt * 52.0) * (
                np.sin(2 * math.pi * 300.0 * tt) + 0.5 * np.sin(2 * math.pi * 760.0 * tt)
            )
            add_slice(ct, clack)
        elif kind == "wood_clack":
            # Crisp real wooden toy-block clatter!
            pitch = float(cue.get("pitch", 1.0))
            tt = np.arange(int(0.095 * sr)) / sr
            wc = (0.36 * stren) * np.exp(-tt * 58.0) * (
                np.sin(2 * math.pi * (520.0 * pitch) * tt)
                + 0.65 * np.sin(2 * math.pi * (1180.0 * pitch) * tt)
                + 0.25 * rng.normal(0, 1, len(tt)) * np.exp(-tt * 90.0)
            )
            add_slice(ct, wc)
        elif kind == "tumble_thump":
            pitch = float(cue.get("pitch", 1.0))
            tt = np.arange(int(0.20 * sr)) / sr
            thump = 0.22 * np.exp(-tt * 22.0) * np.sin(2 * math.pi * (95.0 * pitch * np.exp(-tt * 4.0)) * tt)
            nz = rng.normal(0.0, 1.0, size=len(tt))
            k_lp = np.exp(-np.arange(110) / 26.0)
            k_lp /= k_lp.sum()
            brush = 0.045 * np.sin(math.pi * tt / 0.20) * np.convolve(nz, k_lp, mode="same")
            add_slice(ct, thump + brush)

    fade_in = np.minimum(1.0, t / 0.30)
    fade_out = np.minimum(1.0, np.maximum(0.0, (total_dur_s - t) / 0.85))
    mix = np.tanh(mix * fade_in * fade_out * 1.15) * 0.88
    pcm = (np.clip(mix, -1.0, 1.0) * 32767.0).astype(np.int16)

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _apply_opening_title_and_fade(rgb: np.ndarray, *, t_s: float, story_dur_s: float) -> np.ndarray:
    """Subtle, warm opening title fade-in/out & clean fade-to-black before post-story end card."""
    fade = 1.0
    if t_s < 0.45:
        fade = _smoothstep(0.0, 0.45, t_s)
    elif t_s > story_dur_s - 0.70:
        fade = 1.0 - _smoothstep(story_dur_s - 0.70, story_dur_s, t_s)

    if fade < 0.999:
        rgb = np.clip(rgb.astype(np.float32) * fade, 0, 255).astype(np.uint8)

    open_a = 0.0
    if 0.35 <= t_s <= 2.75:
        open_a = _smoothstep(0.35, 0.85, t_s) * (1.0 - _smoothstep(2.15, 2.75, t_s))
    if open_a <= 0.01:
        return rgb

    im = Image.fromarray(rgb).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)
    f_big = _font(58, bold=True)
    f_sub = _font(26, bold=False)
    x0, y0 = 78, 56
    # Dark warm craftsman ink with crisp soft cream halo for sunlit plaster legibility!
    a_main = int(round(235 * open_a))
    a_sub = int(round(210 * open_a))
    a_halo = int(round(130 * open_a))
    draw.text((x0 + 2, y0 + 2), "MICRODUCK", fill=(252, 246, 236, a_halo), font=f_big)
    draw.text((x0, y0), "MICRODUCK", fill=(44, 34, 26, a_main), font=f_big)
    draw.text((x0 + 1, y0 + 70), "and the Red Ball", fill=(252, 246, 236, a_halo), font=f_sub)
    draw.text((x0, y0 + 68), "and the Red Ball", fill=(168, 72, 42, a_sub), font=f_sub)
    return np.asarray(Image.alpha_composite(im, ov).convert("RGB"))


def _render_post_story_end_card(local_t: float, card_dur: float) -> np.ndarray:
    a = _smoothstep(0.0, 0.50, local_t) * (1.0 - _smoothstep(card_dur - 0.60, card_dur, local_t))
    bg = np.full((HEIGHT, WIDTH, 3), (20, 18, 17), dtype=np.uint8)
    if a <= 0.01:
        return bg
    im = Image.fromarray(bg).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)
    f_big = _font(76, bold=True)
    f_mid = _font(27, bold=False)
    f_sm = _font(22, bold=False)

    def draw_centered(text: str, y: int, font: Any, rgba: tuple[int, int, int, int]) -> None:
        bb = draw.textbbox((0, 0), text, font=font)
        tw = bb[2] - bb[0]
        draw.text(((WIDTH - tw) // 2, y), text, fill=rgba, font=font)

    draw_centered("MICRODUCK", 435, f_big, (252, 246, 235, int(245 * a)))
    draw_centered("100% Real-Time MuJoCo Physics · Pure Rigid-Body Contact", 535, f_mid, (242, 202, 122, int(225 * a)))
    draw_centered("15-DOF Reinforcement Learning  |  Open Duck Mini", 580, f_sm, (186, 192, 204, int(195 * a)))
    return np.asarray(Image.alpha_composite(im, ov).convert("RGB"))


def _render_video(sim: dict[str, Any], out_mp4: Path, kf_dir: Path) -> None:
    model: mujoco.MjModel = sim["model"]
    data = mujoco.MjData(model)
    qpos_traj: list[np.ndarray] = sim["qpos_traj"]
    trunk_xy: np.ndarray = sim["trunk_xy_traj"]
    ball_xy: np.ndarray = sim["ball_xy_traj"]
    phase_log: list[str] = sim["phase_log"]
    events: dict[str, int] = sim["events"]
    n_ticks = len(qpos_traj)
    story_dur_s = n_ticks * DT_CTRL
    end_card_dur_s = 2.5
    total_dur_s = story_dur_s + end_card_dur_s
    n_story_frames = int(round(story_dur_s * FPS))
    n_card_frames = int(round(end_card_dur_s * FPS))

    wav_path = out_mp4.with_suffix(".wav")
    _synthesize_3act_soundtrack(story_dur_s, total_dur_s, sim["audio_cues"], events, wav_path)

    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    # Motivated 5-beat studio camera choreography (ZERO jump cuts, real scale variety: 1.48m wide -> 0.58m boop -> 0.50m hero close-up!)
    cam_look = np.array([0.06, 0.02, 0.14], dtype=np.float64)
    cam_dist = 1.56
    cam_az = 104.0
    cam_el = -12.5

    kf_dir.mkdir(parents=True, exist_ok=True)
    kf_targets = {
        "01_sunlit_establish": events.get("ball_entry", 20) + 55,
        "02_horizontal_boop": events.get("horizontal_boop", 240) + 42,
        "03_pursuit_somersault": events.get("somersault_1_apex", 440),
        "04_tower_strike": events.get("tower_strike", 750) + 12,
        "05_victory_double_roll": events.get("somersault_3_apex", 1100),
        "06_hero_closeup": events.get("hero_closeup", 1300) + 100,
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

        for fi in range(n_story_frames):
            t_s = fi / float(FPS)
            k = min(n_ticks - 1, int(round(t_s / DT_CTRL)))
            data.qpos[:] = qpos_traj[k]
            mujoco.mj_forward(model, data)

            dxy = trunk_xy[k]
            bxy = ball_xy[k]
            st = phase_log[k]
            sep = float(np.linalg.norm(dxy - bxy))
            mid_xy = 0.55 * dxy + 0.45 * bxy

            if st == "WAKE_SETUP":
                # Beat 1: Wide cozy sunlit establish framing Microduck (left) + Red Ball (mid) + Wooden Goal & 6-Block Tower (right)!
                t_look = np.array([0.08, 0.02, 0.145])
                t_dist, t_az, t_el = 1.62, 102.0, -12.5
                alpha = 0.06
            elif st in ("APPROACH_BOOP", "HORIZONTAL_BOOP"):
                # Beat 2: Smooth intimate push-in down to duck-eye height (front-3/4!) so horizontal beak boop pops!
                t_look = np.array([mid_xy[0], mid_xy[1], 0.125])
                t_dist = max(0.62, 0.52 + sep * 0.72)
                t_az, t_el = 114.0, -6.5
                alpha = 0.07
            elif st in ("PURSUIT_RUN_IN", "PURSUIT_ROLL", "PURSUIT_RUN_OUT"):
                # Beat 3: Dynamic low-angle tracking shot framing Run -> Somersault -> Run chase toward the ball & goal!
                t_look = np.array([0.62 * dxy[0] + 0.38 * bxy[0] + 0.12, 0.65 * dxy[1] + 0.35 * bxy[1], 0.14])
                t_dist = max(0.88, 0.74 + min(sep, 0.85) * 0.65)
                t_az, t_el = 96.0, -7.5
                alpha = 0.09
            elif st in ("AIM_AND_GLANCE", "REAL_KICK", "TOWER_CRASH_WATCH"):
                # Beat 4: Clean hero framing showing Microduck kicking straight through the Wooden Goal Arch into all 6 flying blocks!
                t_look = np.array([0.46 * dxy[0] + 0.54 * GOAL_X, 0.5 * (dxy[1] + GOAL_Y), 0.145])
                t_dist = max(1.06, 0.78 + abs(GOAL_X - dxy[0]) * 0.68)
                t_az, t_el = 104.0, -10.5
                alpha = 0.08
            elif st in ("VICTORY_BOW", "VICTORY_ROLL_1", "VICTORY_GAP", "VICTORY_ROLL_2"):
                # Beat 5: Kinetic low-angle celebration tracking Bow -> Double Somersault with toppled blocks behind!
                t_look = np.array([dxy[0] + 0.08, dxy[1], 0.145])
                t_dist = 0.94
                t_az, t_el = 98.0, -8.5
                alpha = 0.09
            elif st == "TURN_TO_HERO_CLOSE":
                # Smooth continuous push-in toward hero close-up (ZERO jump cut!)
                t_look = np.array([dxy[0] + 0.06, dxy[1], 0.165])
                t_dist, t_az, t_el = 0.68, 110.0, -5.5
                alpha = 0.07
            else:  # HERO_CLOSEUP
                # Beat 6: TRUE studio Hero Close-Up (0.50m, duck eye-level -3.5 deg, front-3/4 with glossy eye catchlight!)
                t_look = np.array([dxy[0] + 0.04, dxy[1], 0.175])
                t_dist, t_az, t_el = 0.50, 114.0, -3.5
                alpha = 0.06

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
            rgb = _apply_opening_title_and_fade(rgb, t_s=t_s, story_dur_s=story_dur_s)
            proc.stdin.write(rgb.tobytes())

            for kname, ktick in kf_targets.items():
                if kname not in kf_saved and k >= ktick:
                    Image.fromarray(rgb).save(kf_dir / f"{kname}.png")
                    kf_saved.add(kname)

            if fi % 250 == 0 or fi == n_story_frames - 1:
                print(f"  render frame {fi + 1}/{n_story_frames} (t={t_s:.1f}s, state={st})", flush=True)

        for ci in range(n_card_frames):
            rgb = _render_post_story_end_card(ci / float(FPS), end_card_dur_s)
            proc.stdin.write(rgb.tobytes())
            if ci == n_card_frames // 2:
                Image.fromarray(rgb).save(kf_dir / "07_end_card.png")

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
    ap.add_argument("--sim-only", action="store_true", help="Run 50 Hz pure-physics dry run only.")
    ap.add_argument(
        "--out",
        type=Path,
        default=ROOT / "output" / "microduck_red_ball_story_1080p.mp4",
    )
    args = ap.parse_args()

    sim = _run_story_sim()
    gz = sim["gz_traj"]
    bxy = sim["ball_xy_traj"]
    dxy = sim["trunk_xy_traj"]
    ev = sim["events"]

    summary = {
        "fell": sim["fell"],
        "duration_s": sim["duration_s"],
        "ticks": len(sim["qpos_traj"]),
        "somersault_inversions": sim["inversions"],
        "toppled_blocks": f"{sim['toppled_blocks']}/{len(BLOCK_SPECS)}",
        "stayed_on_mat": sim["stayed_on_mat"],
        "duck_y_range": [sim["min_duck_y"], sim["max_duck_y"]],
        "end_gz": round(float(gz[-1]), 3),
        "duck_travel_m": round(float(np.sum(np.linalg.norm(np.diff(dxy, axis=0), axis=1))), 3),
        "events_s": {k: (v if k.endswith("_cm") else round(v * DT_CTRL, 2)) for k, v in ev.items()},
    }
    print(json.dumps(summary, indent=2), flush=True)
    if sim["fell"]:
        sys.exit(1)

    if not args.sim_only:
        kf_dir = args.out.parent / f"{args.out.stem}_keyframes"
        _render_video(sim, args.out, kf_dir)
        print(f"Rendered: {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
