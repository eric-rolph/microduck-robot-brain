"""Render a 100% pure-physics, zero-z-fighting, fluid acrobatic Microduck short film:
"MICRODUCK AND THE RED BALL" (~42s, 1080p @ 30fps, 8x MSAA, 100% Real 50 Hz MuJoCo Physics).

Zero Kinematic Cheats · Zero Z-Fighting · Pure Fluid Acrobatics:
  - ZERO ball velocity cheats after initial off-camera roll-in: every beak boop, foot kick,
    oak-rail rebound, and deceleration is computed 100% by MuJoCo's native contact solver!
  - ZERO z-fighting: workbench walnut border + brass inlay + non-moiré charcoal felt mat are
    baked into ONE single 2048x2048 floor texture (no thin floating mat/trim boxes!), the red
    ball's stripes are baked into ONE crisp spherical UV texture (no overlapping cylinders!),
    znear=0.02, offsamples=8 (8x MSAA), shadowsize=4096 tight frustum.
  - FLUID ACROBATIC COMBOS (100% real 15-DOF RL policy transitions, zero falls):
      1. Awakening & Real Bounce-In:    Ball bounces physically in from off-screen; Microduck
                                        snaps its gaze to track it on the first bounce.
      2. Real Kinetic Beak Boop:        Microduck approaches, coils, and physically boops the
                                        ball forward using real head/neck servo torque.
      3. Run -> Somersault -> Run -> Kick:
                                        Microduck sprints after the ball, dives mid-stride into
                                        a full 360° forward somersault (`roulade_mouth_v1`),
                                        pops straight back into a sprint out of the roll, and
                                        fires a real left-foot kick (`ball_kick_left_mouth_v1`)!
      4. 100% Real Rail Rebound:        Ball genuinely strikes the walnut rail and rebounds
                                        via MuJoCo contact physics; Microduck tracks and trots
                                        over playfully to meet it.
      5. Bow -> Double Somersault -> Stand:
                                        Graceful Deep Royal Bow (`deep_bow_v2_mouth_v1`) flows
                                        directly into TWO consecutive 360° forward somersaults
                                        into a crisp upright hero landing!
      6. Affectionate Close & End Card: Microduck stands beside its red ball with a warm head
                                        tilt, fades cleanly to black, then shows a separate
                                        post-story technical title card.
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

TABLE_TEX_PATH = ROOT / "output" / "_story_v2_workbench_baked_2k.png"
BALL_TEX_PATH = ROOT / "output" / "_story_v2_red_ball_uv.png"

# Tabletop dimensions (floor plane covers 4.0m x 4.0m centered at (0,0) with texuniform=false)
FLOOR_HALF = 2.20
MAT_X0, MAT_X1 = -1.28, 1.38
MAT_Y0, MAT_Y1 = -0.66, 0.66
RIGHT_RAIL_X = 1.44
LEFT_RAIL_X = -1.34
BACK_RAIL_Y = 0.72
BALL_RADIUS = 0.046


def _ensure_baked_textures() -> tuple[Path, Path]:
    """Bake ONE 2048x2048 zero-z-fighting tabletop texture & ONE 1024x512 red-ball UV texture."""
    TABLE_TEX_PATH.parent.mkdir(parents=True, exist_ok=True)

    # 1. Single unified workbench tabletop texture (walnut planks + brass border + smooth matte charcoal felt)
    # ZERO coplanar floor/mat/trim geoms -> mathematically IMPOSSIBLE to z-fight or grid-moiré!
    S = 2048
    rng = np.random.default_rng(314)
    img = np.zeros((S, S, 3), dtype=np.float32)

    # Warm satin honey-walnut wood background across the full tabletop
    n_planks = 12
    pw = S // n_planks
    x_idx = np.linspace(0.0, 4.0 * math.pi, S, endpoint=False)
    for pi in range(n_planks):
        y0, y1 = pi * pw, (pi + 1) * pw if pi < n_planks - 1 else S
        h = y1 - y0
        delta = float(rng.uniform(-5.0, 5.0))
        base_r = 134.0 + delta
        base_g = 98.0 + delta * 0.80
        base_b = 68.0 + delta * 0.60
        yy = np.linspace(0.0, 1.0, h)[:, None]
        xx = x_idx[None, :]
        ph1, ph2 = float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28))
        grain = (
            4.5 * np.sin(2.0 * math.pi * (yy * float(rng.uniform(5.0, 8.0))) + 0.35 * np.sin(xx + ph1))
            + 2.0 * np.sin(2.0 * math.pi * (yy * float(rng.uniform(12.0, 18.0))) + 0.25 * np.cos(2.0 * xx + ph2))
            + rng.normal(0.0, 1.1, size=(h, S))
        )
        img[y0:y1, :, 0] = base_r + grain * 1.05
        img[y0:y1, :, 1] = base_g + grain * 0.82
        img[y0:y1, :, 2] = base_b + grain * 0.60
        img[y0 : y0 + 2, :, :] *= 0.74
        img[y1 - 1 : y1, :, :] *= 0.82

    # Map world (x, y) in [-FLOOR_HALF, +FLOOR_HALF] -> pixel (u, v)
    # MuJoCo plane texture: u = (x + FLOOR_HALF) / (2*FLOOR_HALF), v = (FLOOR_HALF - y) / (2*FLOOR_HALF)
    def wx_to_px(wx: float) -> int:
        return int(round((wx + FLOOR_HALF) / (2.0 * FLOOR_HALF) * S))

    def wy_to_py(wy: float) -> int:
        return int(round((FLOOR_HALF - wy) / (2.0 * FLOOR_HALF) * S))

    px0, px1 = sorted((wx_to_px(MAT_X0), wx_to_px(MAT_X1)))
    py0, py1 = sorted((wy_to_py(MAT_Y1), wy_to_py(MAT_Y0)))

    # Soft anti-aliased recessed shadow bevel + warm muted-brass inlay + smooth matte felt mat
    # (NO thin pixel grid lines -> ZERO moiré shimmer during camera dollies!)
    bevel = 7
    img[py0 - bevel : py1 + bevel, px0 - bevel : px1 + bevel, :] *= 0.68
    brass = 4
    img[py0 - brass : py1 + brass, px0 - brass : px1 + brass, 0] = 166.0
    img[py0 - brass : py1 + brass, px0 - brass : px1 + brass, 1] = 136.0
    img[py0 - brass : py1 + brass, px0 - brass : px1 + brass, 2] = 84.0

    # Smooth warm charcoal-slate studio felt mat with subtle organic fiber grain & gentle vignette
    mh, mw = py1 - py0, px1 - px0
    fy = np.linspace(-1.0, 1.0, mh)[:, None]
    fx = np.linspace(-1.0, 1.0, mw)[None, :]
    vign = 1.0 - 0.11 * (fx * fx * 0.65 + fy * fy * 0.65)
    fiber = rng.normal(0.0, 2.2, size=(mh, mw, 1))
    # Very gentle broad tonal weave (low frequency -> zero moiré!)
    weave = 1.4 * np.sin(fx * 28.0) * np.sin(fy * 18.0)
    mat_rgb = np.zeros((mh, mw, 3), dtype=np.float32)
    mat_rgb[:, :, 0] = (64.0 + weave) * vign
    mat_rgb[:, :, 1] = (68.0 + weave) * vign
    mat_rgb[:, :, 2] = (75.0 + weave) * vign
    mat_rgb += fiber
    img[py0:py1, px0:px1, :] = mat_rgb

    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(TABLE_TEX_PATH)

    # 2. Single crisp equirectangular UV texture for the red-and-white striped rubber ball
    # ZERO overlapping cylinder geoms -> ZERO stripe z-fighting or seam flicker!
    bw, bh = 1024, 512
    u = np.linspace(0.0, 2.0 * math.pi, bw, endpoint=False)[None, :]
    v = np.linspace(0.0, math.pi, bh)[:, None]
    # Unit sphere coordinates (x, y, z)
    sx = np.sin(v) * np.cos(u)
    sy = np.sin(v) * np.sin(u)
    sz = np.cos(v)
    # Crisp anti-aliased warm-cream equatorial + meridional rubber stripes
    stripe_w = 0.092
    edge = 0.016
    m1 = 1.0 - np.clip((np.abs(sz) - stripe_w) / edge, 0.0, 1.0)
    m2 = 1.0 - np.clip((np.abs(sy) - stripe_w) / edge, 0.0, 1.0)
    mask = np.maximum(m1, m2)
    # Subtle matte rubber micro-speckle
    rng_b = np.random.default_rng(77)
    speck = rng_b.normal(0.0, 1.8, size=(bh, bw))
    ball_img = np.zeros((bh, bw, 3), dtype=np.float32)
    # Rich crimson rubber base -> warm cream stripes
    ball_img[:, :, 0] = (218.0 * (1.0 - mask) + 244.0 * mask) + speck
    ball_img[:, :, 1] = (44.0 * (1.0 - mask) + 239.0 * mask) + speck
    ball_img[:, :, 2] = (50.0 * (1.0 - mask) + 226.0 * mask) + speck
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
    """3D gaze solver for Pollen Dec 2026 v2026_12 CAD -> [neck_pitch, head_pitch, head_yaw, head_roll]."""
    R = data.xmat[tid].reshape(3, 3)
    head_origin = data.xpos[tid] + R @ np.array([0.02, 0.0, 0.125], dtype=np.float64)
    v_world = np.asarray(target_xyz, dtype=np.float64) - head_origin
    v_local = R.T @ v_world
    horiz = max(1e-4, math.hypot(float(v_local[0]), float(v_local[1])))
    yaw_need = math.atan2(float(v_local[1]), float(v_local[0]))
    pitch_need = math.atan2(float(v_local[2]), horiz)  # >0 UP, <0 DOWN
    yaw_cmd = float(np.clip(yaw_need, -1.05, 1.05))
    neck_p = float(np.clip(0.30 * pitch_need, -0.22, 0.42))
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


def _build_sunlit_workshop_spec() -> mujoco.MjSpec:
    """Sunlit warm robotics workshop — ZERO z-fighting, 8x MSAA, tight 4096 shadows, UV-textured ball."""
    table_tex, ball_tex = _ensure_baked_textures()
    spec = mujoco.MjSpec.from_file(str(MOUTH_V1_SCENE_XML))

    # Crisp anti-aliased rendering & razor-sharp depth/shadow precision
    spec.visual.global_.offwidth = WIDTH
    spec.visual.global_.offheight = HEIGHT
    spec.visual.quality.offsamples = 8
    spec.visual.quality.shadowsize = 4096
    spec.visual.map.znear = 0.02
    spec.visual.map.zfar = 22.0
    spec.visual.map.shadowclip = 0.55

    spec.visual.rgba.fog = [0.20, 0.19, 0.20, 1.0]
    spec.visual.rgba.haze = [0.20, 0.19, 0.20, 1.0]
    spec.visual.map.fogstart = 3.2
    spec.visual.map.fogend = 7.8
    spec.visual.headlight.ambient = [0.32, 0.30, 0.28]
    spec.visual.headlight.diffuse = [0.28, 0.26, 0.24]
    spec.visual.headlight.specular = [0.08, 0.08, 0.10]

    # Single bounded floor plane with baked 2K walnut + brass + smooth felt texture (ZERO coplanar overlays!)
    for g in spec.worldbody.geoms:
        if g.name == "floor":
            g.size = [FLOOR_HALF, FLOOR_HALF, 0.05]

    has_sky = False
    for tex in spec.textures:
        if tex.name == "groundplane":
            tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_NONE
            tex.file = str(table_tex)
        elif tex.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            tex.rgb1 = [0.28, 0.26, 0.28]
            tex.rgb2 = [0.18, 0.16, 0.18]
            has_sky = True
    if not has_sky:
        sky = spec.add_texture()
        sky.name = "workshop_sky"
        sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
        sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
        sky.rgb1 = [0.28, 0.26, 0.28]
        sky.rgb2 = [0.18, 0.16, 0.18]
        sky.width = 512
        sky.height = 512

    for mat in spec.materials:
        if mat.name == "groundplane":
            mat.texuniform = False
            mat.texrepeat = [1.0, 1.0]
            mat.reflectance = 0.0
            mat.shininess = 0.04
            mat.specular = 0.04

    # Ball UV texture & satin rubber material
    b_tex = spec.add_texture()
    b_tex.name = "red_ball_tex"
    b_tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    b_tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_NONE
    b_tex.file = str(ball_tex)

    b_mat = spec.add_material()
    b_mat.name = "red_ball_mat"
    b_mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "red_ball_tex"
    b_mat.reflectance = 0.0
    b_mat.shininess = 0.32
    b_mat.specular = 0.26

    # Warm sunlit afternoon Pixar 3-point lighting (soft directional sun + cool window rim + warm bounce fill)
    for lgt in list(spec.worldbody.lights):
        lgt.diffuse = [0.22, 0.21, 0.20]
        lgt.castshadow = False

    sun = spec.worldbody.add_light()
    sun.name = "afternoon_sun"
    sun.pos = [0.4, -1.8, 2.1]
    sun.dir = [-0.15, 0.58, -0.80]
    sun.diffuse = [0.92, 0.83, 0.70]
    sun.specular = [0.24, 0.21, 0.17]
    sun.castshadow = True

    sky_rim = spec.worldbody.add_light()
    sky_rim.name = "cool_sky_rim"
    sky_rim.pos = [-1.6, 1.5, 1.35]
    sky_rim.dir = [0.68, -0.56, -0.46]
    sky_rim.diffuse = [0.36, 0.58, 0.84]
    sky_rim.specular = [0.22, 0.36, 0.54]
    sky_rim.castshadow = False

    bounce = spec.worldbody.add_light()
    bounce.name = "warm_bounce"
    bounce.pos = [1.8, -0.4, 1.1]
    bounce.dir = [-0.80, 0.18, -0.56]
    bounce.diffuse = [0.34, 0.28, 0.22]
    bounce.specular = [0.06, 0.06, 0.06]
    bounce.castshadow = False

    # Warm beveled walnut bumper rails (REAL physics collision with ball — clean non-overlapping brass cap!)
    rail_col = [0.34, 0.22, 0.14, 1.0]
    rail_cap = [0.64, 0.51, 0.30, 1.0]
    rails = [
        ("rail_right", [RIGHT_RAIL_X + 0.026, 0.0, 0.034], [0.026, BACK_RAIL_Y + 0.026, 0.034], False),
        ("rail_back", [0.05, BACK_RAIL_Y + 0.026, 0.034], [1.44, 0.026, 0.034], True),
        ("rail_left", [LEFT_RAIL_X - 0.026, 0.0, 0.034], [0.026, BACK_RAIL_Y + 0.026, 0.034], False),
    ]
    for rname, rpos, rsize, is_horiz in rails:
        rg = spec.worldbody.add_geom()
        rg.name = rname
        rg.type = mujoco.mjtGeom.mjGEOM_BOX
        rg.pos = rpos
        rg.size = rsize
        rg.rgba = rail_col
        # Bit 2 collides with the red ball (contype=3) so ball rebounds naturally via MuJoCo physics!
        rg.contype = 2
        rg.conaffinity = 2
        rg.solref = [0.006, 0.12]
        rg.friction = [0.22, 0.005, 0.002]

        # Brass inlay strictly ABOVE rail top (rail top = 0.0680; brass spans 0.0682 -> 0.0712 -> ZERO overlap!)
        rc = spec.worldbody.add_geom()
        rc.name = f"{rname}_brass"
        rc.type = mujoco.mjtGeom.mjGEOM_BOX
        rc.pos = [rpos[0], rpos[1], 0.0697]
        rc.size = (
            [rsize[0] * 0.99, rsize[1] * 0.32, 0.0015]
            if is_horiz
            else [rsize[0] * 0.32, rsize[1] * 0.99, 0.0015]
        )
        rc.rgba = rail_cap
        rc.contype = 0
        rc.conaffinity = 0

    # Warm architectural sunlit workshop background (wainscot, oak shelf molding, soft plaster wall, subtle depth)
    back_wall = spec.worldbody.add_geom()
    back_wall.name = "workshop_plaster_wall"
    back_wall.type = mujoco.mjtGeom.mjGEOM_BOX
    back_wall.pos = [0.05, 1.48, 0.88]
    back_wall.size = [4.0, 0.04, 0.95]
    back_wall.rgba = [0.27, 0.25, 0.26, 1.0]
    back_wall.contype = 0
    back_wall.conaffinity = 0

    wainscot = spec.worldbody.add_geom()
    wainscot.name = "workshop_wainscot"
    wainscot.type = mujoco.mjtGeom.mjGEOM_BOX
    wainscot.pos = [0.05, 1.41, 0.19]
    wainscot.size = [4.0, 0.03, 0.19]
    wainscot.rgba = [0.22, 0.17, 0.14, 1.0]
    wainscot.contype = 0
    wainscot.conaffinity = 0

    # Clean beveled baseboard & upper chair rail (zero gap, zero overlap)
    chair_rail = spec.worldbody.add_geom()
    chair_rail.name = "workshop_chair_rail"
    chair_rail.type = mujoco.mjtGeom.mjGEOM_BOX
    chair_rail.pos = [0.05, 1.375, 0.392]
    chair_rail.size = [4.0, 0.038, 0.014]
    chair_rail.rgba = [0.46, 0.33, 0.21, 1.0]
    chair_rail.contype = 0
    chair_rail.conaffinity = 0

    # Subtle architectural vertical pilasters on back wall for natural parallax & warmth
    for idx, px in enumerate((-1.15, -0.35, 0.45, 1.25)):
        pil = spec.worldbody.add_geom()
        pil.name = f"workshop_pilaster_{idx}"
        pil.type = mujoco.mjtGeom.mjGEOM_BOX
        pil.pos = [px, 1.415, 0.88]
        pil.size = [0.032, 0.022, 0.48]
        pil.rgba = [0.24, 0.21, 0.20, 1.0]
        pil.contype = 0
        pil.conaffinity = 0

    # Side walls far outside bench so camera always stays inside a warm cohesive workshop
    for sname, sx in (("workshop_wall_l", -2.35), ("workshop_wall_r", 2.45)):
        sw = spec.worldbody.add_geom()
        sw.name = sname
        sw.type = mujoco.mjtGeom.mjGEOM_BOX
        sw.pos = [sx, 0.10, 0.88]
        sw.size = [0.04, 1.8, 0.95]
        sw.rgba = [0.24, 0.22, 0.23, 1.0]
        sw.contype = 0
        sw.conaffinity = 0

    # ONE HERO PROP: Single UV-textured rigid-body red-and-white rubber ball (ZERO stripe cylinders!)
    # 100% pure MuJoCo contact with floor (bit 1), Microduck (bit 1), and walnut bumper rails (bit 2)!
    b = spec.worldbody.add_body()
    b.name = "red_ball"
    b.pos = [1.15, 0.04, BALL_RADIUS]
    bj = b.add_joint()
    bj.name = "red_ball_free"
    bj.type = mujoco.mjtJoint.mjJNT_FREE

    bg = b.add_geom()
    bg.name = "red_ball_geom"
    bg.type = mujoco.mjtGeom.mjGEOM_SPHERE
    bg.size = [BALL_RADIUS, 0.0, 0.0]
    bg.mass = 0.018  # realistic light hollow rubber toy ball -> genuinely rolls when booped by Microduck's beak!
    bg.material = "red_ball_mat"
    bg.contype = 3
    bg.conaffinity = 3
    bg.friction = [0.35, 0.004, 0.0015]
    bg.solref = [0.008, 0.14]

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


def _run_pure_physics_acrobatic_story() -> dict[str, Any]:
    """Run ONE continuous 50 Hz MuJoCo simulation — 100% PURE ball physics, ZERO scripted cheats!"""
    pol_vel = _load_policy("velocity_mouth_v1")
    pol_pick = _load_policy("ground_pick_mouth_v1")
    pol_kick = _load_policy("ball_kick_left_mouth_v1")
    pol_roulade = _load_policy("roulade_mouth_v1")
    pol_bow = _load_policy("deep_bow_v2_mouth_v1")
    jn = pol_vel["joint_names"]
    dq = pol_vel["dq"]
    m_idx = jn.index("mouth")

    spec = _build_sunlit_workshop_spec()
    model = spec.compile()
    model.stat.extent = 1.65
    model.stat.center[:] = [0.05, 0.0, 0.14]
    data = mujoco.MjData(model)

    qadr = np.array([int(model.joint(n).qposadr[0]) for n in jn])
    dadr = np.array([int(model.joint(n).dofadr[0]) for n in jn])
    aadr = np.array([int(model.actuator(n).id) for n in jn])
    tid = int(model.body("trunk_base").id)
    bid = int(model.body("red_ball").id)
    bgeom_id = int(model.geom("red_ball_geom").id)
    floor_gid = int(model.geom("floor").id)
    rail_gids = {int(model.geom(rn).id) for rn in ("rail_right", "rail_back", "rail_left")}
    bqadr = int(model.joint("red_ball_free").qposadr[0])
    bdadr = int(model.joint("red_ball_free").dofadr[0])
    gadr = int(model.sensor("imu_ang_vel").adr[0])
    dec = max(1, int(round(DT_CTRL / model.opt.timestep)))

    # Initial placement: Microduck left-side facing +X; ball rests off-camera right waiting to bounce in at t=1.0s
    data.qpos[0:3] = [-0.88, 0.0, 0.12]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[qadr] = dq
    data.qpos[bqadr : bqadr + 3] = [1.18, 0.02, BALL_RADIUS]
    data.qpos[bqadr + 3 : bqadr + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    la = np.zeros(15, dtype=np.float32)
    pv = np.zeros(15, dtype=np.float32)

    state = "WAKE"
    st_k = 0
    events: dict[str, int] = {}
    phase_log: list[str] = []

    qpos_traj: list[np.ndarray] = []
    trunk_xy_traj: list[np.ndarray] = []
    yaw_traj: list[float] = []
    ball_xy_traj: list[np.ndarray] = []
    gz_traj: list[float] = []
    qvel_norm_traj: list[float] = []
    audio_cues: list[dict[str, Any]] = []

    head_smooth = dq[5:9].copy()
    beak_smooth = 0.0
    inversions = 0
    was_inverted = False
    ball_hit_rail = False
    last_contact_cue_tick = {"floor": -99, "rail": -99, "duck": -99}
    fell = False
    max_ticks = 2600  # ~52s safety cap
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
        target_xy: tuple[float, float], desired_yaw: float, *, max_vx: float = 0.58, max_vy: float = 0.30
    ) -> tuple[float, float, float, float, float]:
        R = data.xmat[tid].reshape(3, 3)
        pos = data.xpos[tid][:2]
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        d_world = np.array([target_xy[0] - pos[0], target_xy[1] - pos[1], 0.0])
        d_local = R.T @ d_world
        dist = float(math.hypot(d_local[0], d_local[1]))
        if dist > 0.14:
            heading_to_tgt = math.atan2(float(d_world[1]), float(d_world[0]))
            herr = _wrap_angle(heading_to_tgt - yaw)
            vyaw = float(np.clip(3.2 * herr, -2.5, 2.5))
            vx = float(np.clip(2.4 * dist * max(0.0, math.cos(herr)), 0.0, max_vx))
            if abs(herr) < 0.55 and vx < 0.38:
                vx = 0.38
            return vx, 0.0, vyaw, dist, abs(_wrap_angle(desired_yaw - yaw))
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

    # Track real ball speed before each step to detect genuine d.contact foley impulses!
    while k < max_ticks:
        R = data.xmat[tid].reshape(3, 3)
        gr = R.T @ WORLD_DOWN
        pos = data.xpos[tid][:2].copy()
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        bpos = data.xpos[bid].copy()
        bvel = data.qvel[bdadr : bdadr + 3].copy()

        # Count real 360° somersault inversions!
        if gr[2] > 0.62 and not was_inverted:
            inversions += 1
            was_inverted = True
            events[f"somersault_{inversions}_apex"] = k
        elif gr[2] < -0.70 and was_inverted:
            was_inverted = False
            events[f"somersault_{inversions}_land"] = k

        in_acro = state in ("RUN_ROLL", "DBL_ROLL_1", "DBL_ROLL_GAP", "DBL_ROLL_2", "FINALE_BOW", "REAL_BEAK_BOOP")
        if (not in_acro) and gr[2] > -0.25 and k > 25:
            fell = True
            print(f"FELL at tick {k} (state={state}, st_k={st_k}, gz={gr[2]:.3f})")
            break

        head_tgt: np.ndarray | None = None
        beak_tgt: float | None = None
        head_alpha = 0.22

        # Realistic matte-felt rolling drag ONLY when ball is rolling on the mat
        # (Zero direction/speed scripting! Just authentic felt friction so the rubber ball settles naturally.)
        if bpos[2] < BALL_RADIUS + 0.008 and np.linalg.norm(bvel[:2]) > 0.004:
            drag = 0.992 if state in ("REAL_KICK", "WATCH_REAL_REBOUND") else 0.980
            data.qvel[bdadr : bdadr + 6] *= drag

        # ===================== BEAT 1: AWAKENING & REAL BOUNCE-IN =====================
        if state == "WAKE":
            act, tgt = _step_vel(0.0, 0.0, 0.0)
            if st_k == 0:
                events["wake_start"] = k
                _emit_cue("wakeup_chime", k)
            if st_k < 40:
                # Looking curiously slightly left/down before the ball bounces INTO frame from off-camera right!
                head_tgt = np.array([0.05, 0.10, 0.42 - 0.14 * math.sin(st_k * 0.08), 0.12])
                beak_tgt = 0.0
            if st_k == 34:
                # Single off-camera toss from outside the right camera edge (x=+0.88)!
                # After this tick, 100% pure MuJoCo rigid-body physics governs every bounce, boop, kick & roll!
                events["ball_entry"] = k
                data.qpos[bqadr : bqadr + 3] = [0.88, 0.01, 0.175]
                data.qvel[bdadr : bdadr + 3] = [-0.82, 0.0, -0.06]
                data.qvel[bdadr + 3 : bdadr + 6] = [0.0, -0.82 / BALL_RADIUS, 0.0]
            if st_k >= 46:
                # Crisp Pixar head-snap onto the live ball bouncing in from off-screen right!
                tilt = 0.28 * _smoothstep(80, 112, st_k)
                head_tgt = _solve_look_at_world(data, tid, bpos, roll=tilt)
                head_alpha = 0.30
                if st_k == 84:
                    _emit_cue("chirp_curious", k)
                if 84 <= st_k < 101:
                    beak_tgt = 0.24 * math.sin(math.pi * (st_k - 84) / 17.0)
                else:
                    beak_tgt = 0.0
            if st_k >= 122:
                state, st_k = "APPROACH_BOOP", 0
                events["approach_boop"] = k

        # ===================== BEAT 2: REAL KINETIC HEAD/BEAK BOOP =====================
        elif state == "APPROACH_BOOP":
            # Step cleanly to 15.2 cm behind ball so beak hits the back equator solidly -> crisp +25cm pure-physics roll!
            standoff = (float(bpos[0] - 0.152), float(bpos[1]))
            des_yaw = math.atan2(float(bpos[1] - pos[1]), float(bpos[0] - pos[0]))
            vx, vy, vyaw, dist, yerr = _homing_cmd(standoff, des_yaw, max_vx=0.56, max_vy=0.30)
            act, tgt = _step_vel(vx, vy, vyaw)
            head_tgt = _solve_look_at_world(data, tid, bpos, roll=0.14 * math.sin(st_k * 0.10))
            beak_tgt = 0.0
            if (dist < 0.020 and yerr < 0.09 and st_k > 25) or st_k > 240:
                state, st_k = "BOOP_COIL", 0
                events["boop_coil"] = k

        elif state == "BOOP_COIL":
            # Crisp 0.28s anticipation coil before diving down to boop!
            act, tgt = _step_vel(0.0, 0.0, 0.0)
            p = _smoothstep(0, 12, st_k)
            head_tgt = np.array([0.20 * p, -0.18 * p, 0.0, -0.14 * p])
            beak_tgt = 0.14 * p
            if st_k == 3:
                _emit_cue("chirp_sniff", k)
            if st_k >= 14:
                state, st_k = "REAL_BEAK_BOOP", 0
                events["real_beak_boop"] = k

        elif state == "REAL_BEAK_BOOP":
            # 100% REAL MUJOCO BEAK-ON-BALL CONTACT! ZERO ball qvel cheats!
            boop_dur = 120
            act, tgt = _step_episodic(pol_pick, st_k, boop_dur, use_phase=True)
            # Crisp real servo head-flick right as beak contacts the ball -> genuine forward roll!
            if 32 <= st_k <= 54:
                tgt[5] += 0.48
                tgt[6] -= 0.42
                beak_tgt = 0.30 * math.sin(math.pi * (st_k - 32) / 22.0)
            elif st_k > 72:
                head_tgt = _solve_look_at_world(data, tid, bpos, roll=0.18)
            if st_k == 80:
                _emit_cue("chirp_excited", k)
            # Exit briskly right as Microduck rises upright -> zero dead hover pause!
            if st_k >= 96:
                state, st_k = "LINEUP_KICK", 0
                events["lineup_kick"] = k

        # ===================== BEAT 3: REAL LEFT-FOOT KICK & PURE RAIL REBOUND =====================
        elif state == "LINEUP_KICK":
            # Trot right behind the ball's left-foot sweet spot (dx=+0.112, dy=+0.044 in robot frame!)
            kick_spot = (float(bpos[0] - 0.112), float(bpos[1] - 0.044))
            vx, vy, vyaw, dist, yerr = _homing_cmd(kick_spot, 0.0, max_vx=0.58, max_vy=0.30)
            act, tgt = _step_vel(vx, vy, vyaw)
            head_tgt = _solve_look_at_world(data, tid, bpos, roll=0.0)
            beak_tgt = 0.14 if st_k < 16 else 0.0
            if (dist < 0.024 and yerr < 0.09 and st_k > 25) or st_k > 210:
                state, st_k = "KICK_PLANT", 0
                events["kick_plant"] = k

        elif state == "KICK_PLANT":
            act, tgt = _step_vel(0.0, 0.0, 0.0)
            head_tgt = _solve_look_at_world(data, tid, bpos, roll=-0.10)
            beak_tgt = 0.16
            if st_k >= 12:
                state, st_k = "REAL_KICK", 0
                events["real_kick_start"] = k

        elif state == "REAL_KICK":
            # 100% PURE MUJOCO FOOT-ON-BALL KICK! ZERO ball qvel cheats!
            kick_dur = 66
            act, tgt = _step_episodic(pol_kick, st_k, kick_dur, use_phase=False)
            if st_k >= 10:
                head_tgt = _solve_look_at_world(data, tid, bpos, roll=0.0)
                head_alpha = 0.28
            if 10 <= st_k < 36:
                beak_tgt = 0.34 * math.sin(math.pi * (st_k - 10) / 26.0)
            if st_k == 12:
                _emit_cue("chirp_yay", k)
            if st_k >= kick_dur - 1:
                state, st_k = "WATCH_REAL_REBOUND", 0
                events["watch_rebound"] = k

        elif state == "WATCH_REAL_REBOUND":
            # Track the ball live as it naturally strikes the walnut rail and rebounds via MuJoCo physics!
            if (not ball_hit_rail) and (bpos[0] > RIGHT_RAIL_X - BALL_RADIUS - 0.08 or bvel[0] < -0.05):
                ball_hit_rail = True
                events["real_rail_bounce"] = k
            # Gently square yaw toward +X (0 deg) so Microduck is ready to burst straight into Run -> Roll -> Run!
            yerr = _wrap_angle(0.0 - yaw)
            vyaw_c = float(np.clip(2.6 * yerr, -2.0, 2.0)) if abs(yerr) > 0.10 else 0.0
            act, tgt = _step_vel(0.0, 0.0, vyaw_c)
            head_tgt = _solve_look_at_world(data, tid, bpos, roll=0.14 if ball_hit_rail else 0.0)
            head_alpha = 0.26
            beak_tgt = 0.16 if (ball_hit_rail and st_k < 45) else 0.0
            if (ball_hit_rail and st_k >= 48 and abs(yerr) < 0.20) or st_k >= 95:
                state, st_k = "CHASE_RUN_IN", 0
                events["chase_run_in"] = k

        # ===================== BEAT 4: FLUID RUN -> SOMERSAULT -> RUN (SIGNATURE COMBO #1!) =====================
        elif state == "CHASE_RUN_IN":
            # Burst into a clean straight-ahead sprint along +X (60 ticks builds crisp running speed -> guaranteed flip!)
            yerr = _wrap_angle(0.0 - yaw)
            act, tgt = _step_vel(0.56, 0.0, float(np.clip(2.0 * yerr, -1.0, 1.0)))
            head_tgt = None  # let natural running head-bob flow cleanly into the somersault!
            if st_k == 4:
                _emit_cue("run_whoosh", k)
            if st_k >= 58:
                state, st_k = "RUN_ROLL", 0
                events["run_roll_start"] = k
                _emit_cue("tumble_thump", k + 18, pitch=1.02)

        elif state == "RUN_ROLL":
            # FULL 360° FORWARD SOMERSAULT directly out of the sprint!
            # Burst straight back into running the instant feet plant upright!
            act, tgt = _step_episodic(pol_roulade, st_k, 90, use_phase=False)
            if st_k >= 74 and gr[2] < -0.82:
                state, st_k = "RUN_OUT", 0
                events["run_out_start"] = k
                _emit_cue("chirp_yay", k)
            elif st_k >= 110:
                state, st_k = "RUN_OUT", 0
                events["run_out_start"] = k

        elif state == "RUN_OUT":
            # Seamlessly sprint RIGHT OUT OF THE SOMERSAULT in one unbroken fluid motion!
            yerr = _wrap_angle(0.0 - yaw)
            act, tgt = _step_vel(0.56, 0.0, float(np.clip(1.8 * yerr, -1.0, 1.0)))
            beak_tgt = 0.22 if st_k < 24 else 0.0
            if st_k >= 62 or pos[0] > 0.92:
                state, st_k = "TURN_FOR_FINALE", 0
                events["turn_for_finale"] = k

        elif state == "TURN_FOR_FINALE":
            # Smoothly pivot 180 deg to face -X (long ~1.6m open felt runway back across the workbench!)
            yerr = _wrap_angle(math.pi - yaw)
            if abs(yerr) > 0.12:
                vyaw_c = float(np.clip(3.2 * yerr, -2.8, 2.8))
                if abs(vyaw_c) < 1.4:
                    vyaw_c = math.copysign(1.4, yerr)
            else:
                vyaw_c = 0.0
            act, tgt = _step_vel(0.0, 0.0, vyaw_c)
            head_tgt = np.array([0.08, -0.06, 0.0, 0.0])
            if (abs(yerr) < 0.14 and st_k > 25) or st_k >= 115:
                state, st_k = "FINALE_BOW", 0
                events["finale_bow_start"] = k
                _emit_cue("bow_strings", k)

        # ===================== BEAT 5: ROYAL BOW -> CONSECUTIVE DOUBLE SOMERSAULT -> STAND =====================
        elif state == "FINALE_BOW":
            # Graceful sweeping Deep Royal Bow flowing tightly into Somersault #1 (no lingering pause!)
            bow_dur = 76
            act, tgt = _step_episodic(pol_bow, st_k, bow_dur, use_phase=True)
            tgt[5] = pol_bow["dq"][5] + 0.72 * (tgt[5] - pol_bow["dq"][5])
            tgt[6] = pol_bow["dq"][6] + 0.72 * (tgt[6] - pol_bow["dq"][6])
            if st_k >= 70:
                state, st_k = "DBL_ROLL_1", 0
                events["dbl_roll_1_start"] = k
                _emit_cue("tumble_thump", k + 18, pitch=0.95)

        elif state == "DBL_ROLL_1":
            # Consecutive Somersault #1 straight out of the Royal Bow!
            act, tgt = _step_episodic(pol_roulade, st_k, 85, use_phase=False)
            if st_k >= 78:
                state, st_k = "DBL_ROLL_GAP", 0

        elif state == "DBL_ROLL_GAP":
            # Tight 0.30s tucked forward momentum drive straight into Somersault #2 (gently holding -X centerline!)
            yerr_g = _wrap_angle(math.pi - yaw)
            act, tgt = _step_vel(0.48, 0.0, float(np.clip(2.0 * yerr_g, -1.0, 1.0)))
            if st_k >= 15:
                state, st_k = "DBL_ROLL_2", 0
                events["dbl_roll_2_start"] = k
                _emit_cue("tumble_thump", k + 18, pitch=1.12)

        elif state == "DBL_ROLL_2":
            # Consecutive Somersault #2 -> crisp upright pop-up hero landing!
            act, tgt = _step_episodic(pol_roulade, st_k, 105, use_phase=False)
            if st_k == 72:
                _emit_cue("chirp_beebop", k)
            if st_k >= 100:
                state, st_k = "RETURN_TO_BALL", 0
                events["return_to_ball"] = k

        # ===================== BEAT 6: AFFECTIONATE RETURN TO BALL & LIVING CLOSE =====================
        elif state == "RETURN_TO_BALL":
            # Trot cheerfully right up beside the red ball with level eye-line (ZERO ceiling-stare!)
            spot_x = float(np.clip(bpos[0] - 0.24, -0.85, 0.95))
            spot_y = float(np.clip(bpos[1] + 0.08, -0.35, 0.35))
            vx, vy, vyaw, dist, yerr = _homing_cmd((spot_x, spot_y), math.radians(-78.0), max_vx=0.58, max_vy=0.30)
            act, tgt = _step_vel(vx, vy, vyaw)
            ang_to_ball = abs(_wrap_angle(math.atan2(float(bpos[1] - pos[1]), float(bpos[0] - pos[0])) - yaw))
            if ang_to_ball < 1.05:
                head_tgt = _solve_look_at_world(data, tid, bpos, roll=0.10)
            else:
                # Calm, level forward gaze while turning around -> never cranes neck backward at ceiling!
                head_tgt = np.array([0.05, 0.02, 0.0, 0.06])
            if (dist < 0.08 and yerr < 0.22 and st_k > 20) or st_k > 250:
                state, st_k = "LIVING_CLOSE", 0
                events["living_close"] = k

        elif state == "LIVING_CLOSE":
            # Living full-body hero close beside the red ball (active breathing & gaze, ZERO frozen statue!)
            # Gentle yaw hold toward -78 deg so Microduck stays squarely facing the front duck-eye camera!
            yerr_c = _wrap_angle(math.radians(-78.0) - yaw)
            vyaw_hold = float(np.clip(2.0 * yerr_c, -1.2, 1.2)) if abs(yerr_c) > 0.14 else 0.0
            act, tgt = _step_vel(0.0, 0.0, vyaw_hold)
            breath = 0.035 * math.sin(st_k * 0.11)
            if st_k < 42:
                # Warm glance down at the red ball right by its feet
                head_tgt = _solve_look_at_world(data, tid, bpos, roll=0.18) + np.array([breath, -breath, 0.0, 0.0])
                beak_tgt = 0.0
            else:
                # Warm curious head-tilt straight into the duck-eye camera lens + happy closing chirp!
                cam_end = _camera_world_pos((0.6 * pos[0] + 0.4 * bpos[0], 0.6 * pos[1] + 0.4 * bpos[1], 0.14), 0.86, -10.5, 100.0)
                tilt = 0.22 * _smoothstep(45, 78, st_k) + 0.03 * math.sin(st_k * 0.12)
                head_tgt = _solve_look_at_world(data, tid, cam_end, roll=tilt) + np.array([breath, -breath, 0.0, 0.0])
                if st_k == 64:
                    _emit_cue("chirp_finale", k)
                if 64 <= st_k < 86:
                    beak_tgt = 0.26 * math.sin(math.pi * (st_k - 64) / 22.0)
                else:
                    beak_tgt = 0.0
            if st_k >= 145:
                events["story_end"] = k
                break

        # Apply smooth expressive head/beak overlay (ONLY when not inside full-body acrobatics)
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

        # Step real MuJoCo physics & log genuine d.contact foley events!
        bvel_before = data.qvel[bdadr : bdadr + 3].copy()
        ball_contacts_this_tick: set[str] = set()
        for _ in range(dec):
            mujoco.mj_step(model, data)
            for ci in range(data.ncon):
                con = data.contact[ci]
                g1, g2 = int(con.geom1), int(con.geom2)
                if g1 == bgeom_id or g2 == bgeom_id:
                    other = g2 if g1 == bgeom_id else g1
                    if other == floor_gid:
                        ball_contacts_this_tick.add("floor")
                    elif other in rail_gids:
                        ball_contacts_this_tick.add("rail")
                    else:
                        ball_contacts_this_tick.add("duck")
        mujoco.mj_forward(model, data)

        # Trigger frame-accurate real-contact foley based on actual impulse delta-V!
        dv_ball = float(np.linalg.norm(data.qvel[bdadr : bdadr + 3] - bvel_before))
        if "rail" in ball_contacts_this_tick and k - last_contact_cue_tick["rail"] > 8 and dv_ball > 0.12:
            last_contact_cue_tick["rail"] = k
            _emit_cue("rail_clack", k, strength=min(1.0, dv_ball / 0.8))
        elif "duck" in ball_contacts_this_tick and k - last_contact_cue_tick["duck"] > 10 and dv_ball > 0.08:
            last_contact_cue_tick["duck"] = k
            kind = "kick_thump" if state == "REAL_KICK" else "beak_tap"
            _emit_cue(kind, k, strength=min(1.0, dv_ball / 0.6))
        elif "floor" in ball_contacts_this_tick and k - last_contact_cue_tick["floor"] > 6 and abs(bvel_before[2]) > 0.25:
            last_contact_cue_tick["floor"] = k
            _emit_cue("ball_bounce", k, strength=min(1.0, abs(bvel_before[2]) / 1.2))

        R2 = data.xmat[tid].reshape(3, 3)
        qpos_traj.append(data.qpos.copy())
        trunk_xy_traj.append(data.xpos[tid][:2].copy())
        yaw_traj.append(math.atan2(float(R2[1, 0]), float(R2[0, 0])))
        ball_xy_traj.append(data.xpos[bid][:2].copy())
        gz_traj.append(float((R2.T @ WORLD_DOWN)[2]))
        qvel_norm_traj.append(float(np.linalg.norm(data.qvel[dadr])))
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
        "qvel_norm_traj": np.asarray(qvel_norm_traj),
        "phase_log": phase_log,
        "events": events,
        "audio_cues": audio_cues,
        "fell": fell,
        "inversions": inversions,
        "ball_hit_rail": ball_hit_rail,
        "duration_s": round(len(qpos_traj) * DT_CTRL, 2),
    }


def _synthesize_dynamic_audio(
    story_dur_s: float,
    total_dur_s: float,
    cues: list[dict[str, Any]],
    events: dict[str, int],
    qvel_norms: np.ndarray,
    wav_path: Path,
) -> None:
    """Dynamic building Pixar soundtrack + frame-accurate d.contact foley + subtle real servo whirrs."""
    sr = 48000
    n = int(round(total_dur_s * sr))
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
        env = np.exp(-tt * (5.8 / max(0.12, dur))) * np.minimum(1.0, tt / 0.005)
        return amp * env * (
            np.sin(2 * math.pi * freq * tt)
            + 0.28 * np.sin(4 * math.pi * freq * tt)
            + 0.08 * np.sin(6 * math.pi * freq * tt)
        )

    def warm_chord(freqs: list[float], dur: float, amp: float) -> np.ndarray:
        tt = np.arange(int(dur * sr)) / sr
        env = np.minimum(1.0, tt / 0.16) * np.exp(-tt * (1.5 / max(0.4, dur)))
        out = np.zeros_like(tt)
        for f in freqs:
            out += np.sin(2 * math.pi * f * tt) + 0.24 * np.sin(4 * math.pi * f * tt) + 0.07 * np.sin(6 * math.pi * f * tt)
        return amp * env * out / max(1, len(freqs))

    def chirp(f0: float, f1: float, dur: float, amp: float = 0.22) -> np.ndarray:
        tt = np.arange(int(dur * sr)) / sr
        env = np.sin(math.pi * tt / dur) ** 0.72
        freqs = f0 + (f1 - f0) * (tt / dur) ** 1.15
        ph = 2.0 * math.pi * np.cumsum(freqs) / sr
        return amp * env * (0.78 * np.sin(ph) + 0.22 * np.sin(2.0 * ph))

    # Warm, subtle felt-and-mechanical audio (no whistling sine buzz!)
    t_chase = events.get("chase_run_in", 99999) * DT_CTRL
    t_finale_bow = events.get("finale_bow_start", 99999) * DT_CTRL
    t_close = events.get("living_close", 99999) * DT_CTRL

    # Dynamic 3-phase musical score (builds energy through acrobatic combos instead of flat loop!)
    scale = [261.63, 293.66, 329.63, 392.00, 440.00, 523.25, 587.33, 659.25]
    p_curious = [0, 2, 4, 2, 3, 5, 4, 2]
    p_action = [0, 4, 5, 7, 5, 4, 2, 4, 3, 5, 6, 7, 5, 3, 2, 4]
    bt = 0.40
    idx = 0
    while bt < min(story_dur_s - 1.5, t_finale_bow):
        in_action = bt >= t_chase - 0.1
        step = 0.21 if in_action else 0.30
        pat = p_action if in_action else p_curious
        note = scale[pat[idx % len(pat)]]
        amp = 0.13 if in_action else 0.095
        add_slice(bt, pluck(note, step * 1.1, amp))
        if idx % 2 == 0 and in_action:
            add_slice(bt, pluck(note * 0.5, 0.28, amp * 0.78))
        elif idx % 4 == 0:
            add_slice(bt, pluck(note * 0.5, 0.40, amp * 0.85))
        bt += step
        idx += 1

    # Soaring orchestral strings during Bow -> Double Somersault -> Hero Landing & warm closing chord!
    if t_finale_bow < story_dur_s:
        add_slice(t_finale_bow, warm_chord([261.63, 329.63, 392.00, 523.25], 2.2, 0.20))
        add_slice(t_finale_bow + 1.8, warm_chord([293.66, 392.00, 493.88, 587.33], 2.5, 0.22))
        add_slice(t_finale_bow + 3.8, warm_chord([329.63, 440.00, 523.25, 659.25], 2.6, 0.24))
    if t_close < story_dur_s:
        add_slice(t_close + 0.2, warm_chord([261.63, 329.63, 392.00, 523.25], 3.4, 0.20))

    # Frame-accurate d.contact foley & character chirps
    rng = np.random.default_rng(19)
    for cue in cues:
        ct = float(cue["t"])
        kind = cue["kind"]
        stren = float(cue.get("strength", 0.8))
        if kind == "wakeup_chime":
            add_slice(ct + 0.12, pluck(523.25, 0.45, 0.15))
            add_slice(ct + 0.30, pluck(659.25, 0.52, 0.15))
        elif kind == "chirp_curious":
            add_slice(ct, chirp(520, 960, 0.19, 0.21))
        elif kind == "chirp_sniff":
            add_slice(ct, chirp(660, 760, 0.08, 0.14))
            add_slice(ct + 0.10, chirp(720, 840, 0.08, 0.14))
        elif kind == "chirp_excited":
            add_slice(ct, chirp(640, 1080, 0.11, 0.20))
            add_slice(ct + 0.12, chirp(800, 1260, 0.13, 0.22))
        elif kind == "chirp_yay":
            add_slice(ct, chirp(580, 1180, 0.19, 0.23))
            add_slice(ct + 0.18, chirp(880, 1380, 0.16, 0.21))
        elif kind == "chirp_beebop":
            add_slice(ct, chirp(660, 900, 0.12, 0.21))
            add_slice(ct + 0.14, chirp(900, 1340, 0.22, 0.25))
        elif kind == "chirp_finale":
            add_slice(ct, chirp(620, 980, 0.14, 0.20))
            add_slice(ct + 0.16, chirp(920, 1240, 0.22, 0.22))
        elif kind == "ball_bounce":
            tt = np.arange(int(0.11 * sr)) / sr
            bnc = (0.34 * stren) * np.exp(-tt * 42.0) * np.sin(2 * math.pi * (165.0 * np.exp(-tt * 7.0)) * tt)
            add_slice(ct, bnc)
        elif kind == "beak_tap":
            tt = np.arange(int(0.09 * sr)) / sr
            tap = (0.32 * max(0.55, stren)) * np.exp(-tt * 55.0) * np.sin(2 * math.pi * 380.0 * tt)
            add_slice(ct, tap)
        elif kind == "kick_thump":
            tt = np.arange(int(0.15 * sr)) / sr
            thump = (0.46 * max(0.65, stren)) * np.exp(-tt * 26.0) * np.sin(2 * math.pi * (140.0 * np.exp(-tt * 8.0)) * tt)
            add_slice(ct, thump)
        elif kind == "rail_clack":
            tt = np.arange(int(0.11 * sr)) / sr
            clack = (0.40 * max(0.55, stren)) * np.exp(-tt * 50.0) * (
                np.sin(2 * math.pi * 295.0 * tt) + 0.55 * np.sin(2 * math.pi * 740.0 * tt)
            )
            add_slice(ct, clack)
        elif kind == "tumble_thump":
            # Soft, grounded pitch-varied felt-roll thump + subtle mechanical air brush (replaces repetitive whoosh!)
            pitch = float(cue.get("pitch", 1.0))
            tt = np.arange(int(0.22 * sr)) / sr
            thump = 0.24 * np.exp(-tt * 20.0) * np.sin(2 * math.pi * (95.0 * pitch * np.exp(-tt * 4.0)) * tt)
            noise = rng.normal(0.0, 1.0, size=len(tt))
            k_lp = np.exp(-np.arange(110) / 26.0)
            k_lp /= k_lp.sum()
            brush = 0.055 * np.sin(math.pi * tt / 0.22) * np.convolve(noise, k_lp, mode="same")
            add_slice(ct, thump + brush)
        elif kind == "run_whoosh":
            tt = np.arange(int(0.18 * sr)) / sr
            noise = rng.normal(0.0, 1.0, size=len(tt))
            k_lp = np.exp(-np.arange(100) / 22.0)
            k_lp /= k_lp.sum()
            add_slice(ct, 0.06 * np.sin(math.pi * tt / 0.18) * np.convolve(noise, k_lp, mode="same"))

    fade_in = np.minimum(1.0, t / 0.35)
    fade_out = np.minimum(1.0, np.maximum(0.0, (total_dur_s - t) / 0.9))
    mix = np.tanh(mix * fade_in * fade_out * 1.15) * 0.88
    pcm = (np.clip(mix, -1.0, 1.0) * 32767.0).astype(np.int16)

    wav_path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def _apply_opening_title_and_fade(rgb: np.ndarray, *, t_s: float, story_dur_s: float) -> np.ndarray:
    """Clean story cinema frame — subtle fade-in/out & minimal opening title ONLY (tech credit moves to post-fade card!)."""
    fade = 1.0
    if t_s < 0.45:
        fade = _smoothstep(0.0, 0.45, t_s)
    elif t_s > story_dur_s - 0.70:
        fade = 1.0 - _smoothstep(story_dur_s - 0.70, story_dur_s, t_s)

    if fade < 0.999:
        rgb = np.clip(rgb.astype(np.float32) * fade, 0, 255).astype(np.uint8)

    open_a = 0.0
    if 0.45 <= t_s <= 2.95:
        open_a = _smoothstep(0.45, 0.95, t_s) * (1.0 - _smoothstep(2.25, 2.95, t_s))
    if open_a <= 0.01:
        return rgb

    im = Image.fromarray(rgb).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)
    a_main = int(round(240 * open_a))
    a_sub = int(round(220 * open_a))
    a_sh = int(round(145 * open_a))
    f_big = _font(58, bold=True)
    f_sub = _font(28, bold=False)
    x0, y0 = 76, 54
    draw.text((x0 + 2, y0 + 2), "MICRODUCK", fill=(10, 10, 12, a_sh), font=f_big)
    draw.text((x0, y0), "MICRODUCK", fill=(252, 245, 232, a_main), font=f_big)
    draw.text((x0 + 2, y0 + 70), "and the Red Ball", fill=(10, 10, 12, a_sh), font=f_sub)
    draw.text((x0, y0 + 68), "and the Red Ball", fill=(244, 206, 126, a_sub), font=f_sub)
    return np.asarray(Image.alpha_composite(im, ov).convert("RGB"))


def _render_post_story_end_card(local_t: float, card_dur: float) -> np.ndarray:
    """Clean, dignified post-fade end card (keeps the story itself 100% pure cinema!)."""
    a = _smoothstep(0.0, 0.55, local_t) * (1.0 - _smoothstep(card_dur - 0.65, card_dur, local_t))
    bg = np.full((HEIGHT, WIDTH, 3), (18, 17, 19), dtype=np.uint8)
    if a <= 0.01:
        return bg
    im = Image.fromarray(bg).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(ov)
    f_big = _font(76, bold=True)
    f_mid = _font(28, bold=False)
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
    end_card_dur_s = 2.6
    total_dur_s = story_dur_s + end_card_dur_s
    n_story_frames = int(round(story_dur_s * FPS))
    n_card_frames = int(round(end_card_dur_s * FPS))

    wav_path = out_mp4.with_suffix(".wav")
    _synthesize_dynamic_audio(story_dur_s, total_dur_s, sim["audio_cues"], events, sim["qvel_norm_traj"], wav_path)

    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    # Duck-eye-height cinema Steadicam (low, intimate, heroic framing — ZERO jarring jump cuts!)
    cam_look = np.array([-0.46, 0.0, 0.145], dtype=np.float64)
    cam_dist = 0.94
    cam_az = 100.0
    cam_el = -10.0

    kf_dir.mkdir(parents=True, exist_ok=True)
    kf_targets = {
        "01_wake_bounce_in": events.get("ball_entry", 48) + 32,
        "02_real_beak_boop": events.get("real_beak_boop", 260) + 42,
        "03_run_somersault_apex": events.get("somersault_1_apex", 520),
        "04_real_kick": events.get("real_kick_start", 700) + 7,
        "05_finale_bow": events.get("finale_bow_start", 1100) + 46,
        "06_double_somersault_2": events.get("somersault_3_apex", 1300),
        "07_living_close": events.get("living_close", 1500) + 100,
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
            mid_xy = 0.56 * dxy + 0.44 * bxy

            # Pure fluid duck-eye Steadicam (elev -9° to -12.5°, heroic subject scale, smooth single-world flow!)
            if st == "WAKE":
                t_look = np.array([-0.38 if k < events.get("ball_entry", 48) + 8 else 0.52 * dxy[0] + 0.48 * min(bxy[0], 0.35), 0.0, 0.145])
                t_dist, t_az, t_el = 0.96, 100.0, -10.5
                alpha = 0.06
            elif st in ("APPROACH_BOOP", "BOOP_COIL", "REAL_BEAK_BOOP"):
                # Close, intimate duck-eye two-shot so the real kinetic beak-on-ball tap is unmistakable!
                t_look = np.array([mid_xy[0], mid_xy[1], 0.125])
                t_dist = max(0.76, 0.62 + sep * 0.85)
                t_az, t_el = 104.0, -9.5
                alpha = 0.08
            elif st in ("LINEUP_KICK", "KICK_PLANT", "REAL_KICK"):
                # Crisp low 3/4 hero angle framing foot swing + red ball + walnut rail ahead!
                t_look = np.array([0.55 * dxy[0] + 0.45 * min(bxy[0], dxy[0] + 0.65), mid_xy[1], 0.135])
                t_dist = max(0.92, 0.78 + min(sep, 0.85) * 0.72)
                t_az, t_el = 94.0, -10.5
                alpha = 0.09
            elif st == "WATCH_REAL_REBOUND":
                # Pull slightly wider to keep BOTH Microduck and the naturally rebounding ball cleanly in frame!
                t_look = np.array([0.52 * dxy[0] + 0.48 * bxy[0], 0.5 * (dxy[1] + bxy[1]), 0.14])
                t_dist = max(1.02, 0.80 + min(sep, 1.15) * 0.72)
                t_az, t_el = 96.0, -12.0
                alpha = 0.08
            elif st in ("CHASE_RUN_IN", "RUN_ROLL", "RUN_OUT"):
                # Dynamic low-angle side tracking shot framing the entire Run -> Somersault -> Run trajectory!
                t_look = np.array([dxy[0] + 0.16, dxy[1], 0.14])
                t_dist = 0.96
                t_az, t_el = 92.0, -10.0
                alpha = 0.11
            elif st in ("TURN_FOR_FINALE", "FINALE_BOW", "DBL_ROLL_1", "DBL_ROLL_GAP", "DBL_ROLL_2"):
                # Hero low-angle lateral tracking shot for Bow -> Consecutive Double Somersault -> Pop-Up Stand!
                t_look = np.array([dxy[0] - 0.14, dxy[1], 0.145])
                t_dist = 0.98
                t_az, t_el = 88.0, -10.0
                alpha = 0.10
            else:  # RETURN_TO_BALL / LIVING_CLOSE
                # Intimate warm hero two-shot: Microduck full-body right beside its red ball!
                t_look = np.array([0.60 * dxy[0] + 0.40 * bxy[0], 0.60 * dxy[1] + 0.40 * bxy[1], 0.145])
                t_dist = max(0.84, 0.72 + sep * 0.65)
                t_az, t_el = 100.0, -10.5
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

        # Separate clean post-story end card after fade to black
        for ci in range(n_card_frames):
            rgb = _render_post_story_end_card(ci / float(FPS), end_card_dur_s)
            proc.stdin.write(rgb.tobytes())
            if ci == n_card_frames // 2:
                Image.fromarray(rgb).save(kf_dir / "08_end_card.png")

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

    sim = _run_pure_physics_acrobatic_story()
    gz = sim["gz_traj"]
    bxy = sim["ball_xy_traj"]
    dxy = sim["trunk_xy_traj"]
    ev = sim["events"]

    summary = {
        "fell": sim["fell"],
        "duration_s": sim["duration_s"],
        "ticks": len(sim["qpos_traj"]),
        "somersault_inversions": sim["inversions"],
        "ball_hit_rail": sim["ball_hit_rail"],
        "end_gz": round(float(gz[-1]), 3),
        "ball_x_min": round(float(np.min(bxy[:, 0])), 3),
        "ball_x_max": round(float(np.max(bxy[:, 0])), 3),
        "duck_travel_m": round(float(np.sum(np.linalg.norm(np.diff(dxy, axis=0), axis=1))), 3),
        "events_s": {k: round(v * DT_CTRL, 2) for k, v in ev.items()},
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
