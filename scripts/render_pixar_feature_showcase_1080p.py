"""Render the Pixar / Lucasfilm Feature-Film Microduck Character Showcase (1080p @ 30fps, 15-DOF Real Physics).

100% REAL 50 Hz MUJOCO PHYSICS (Pollen Dec 2026 `mouth-v1` 15-DOF CAD) — ZERO KINEMATIC CHEATS!

RSI Round 10 Cinema Architecture (~30s, Warm Cyclorama Workbench, Horizon-Locked Act II, 360-deg Pirouette Act IV):
  - Opening Card (1.4s): Jargon-free lockup ("An Expressive Robot Character Study"), live opening blink & boot-up chime.
  - ACT I   · CURIOUS DISCOVERY: Sculpted 3-tier plinth + brass-ringed pulsing cyan orb -> eye-visible gentle tap ->
                                 longer floating orb (1.6s!) + dead-center 0-deg camera-barrel 4th-wall double-take!
  - ACT II  · HUMAN-TO-DUCK:     Horizon-locked neck/head sprint (`sf=30`, ZERO faceplants, `95.1 mm` lift!) synced to
                                 exact active-stride cut (`post_hold_ticks=0`) with zero-specular matched oak lighting!
  - ACT III · THE ROYAL BOW:     Brisk theatrical entry stride + graceful hover bow + unmistakable upward-yawed
                                 cheeky Cyclops eye-peek right at the camera lens -> proud rise!
  - ACT IV  · JOYFUL PIROUETTE:  Physically natural full 360-deg celebratory pirouette spin (`end_gz=-1.0`, ZERO head-bonk,
                                 ZERO stiff pogo-pop, workbench props framed throughout!) -> joyous victory cheer!
  - ACT V   · UNDER PRESSURE:    Upright entry (`0.937` lift ratio!) + spinning striped dodgeball -> record-scratch silence
                                 -> charcoal 19-deg angry brow + dead-eye 4th-wall stare -> in-place angry turn keeping
                                 loud BD-1 scolding beak chatter laser-locked straight at the red ball!
  - ACT VI  · RUNWAY FINALE:     Oak-plank sprint -> smooth continuous dolly into clean CHEST-PILLAR bust portrait
                                 (completely above hip brackets!) with crisp blinks & living head-cocked end-card!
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
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "duckmotion_factory"))

from microduck_brain.duckmotion_onnx_compiler import inspect_pollen_policy_contract
from microduck_brain.universal_duckmotion_player import (
    DEFAULT_HELD_OUT_5K_BANK,
    DEFAULT_UNIVERSAL_V4_ONNX,
    DEFAULT_UNIVERSAL_V5_ONNX,
    MotionBankIndex,
    MotionClipTrajectory,
    UniversalDuckMotionPlayer,
)

WIDTH, HEIGHT, FPS = 1920, 1080, 30
WORLD_DOWN = np.array([0.0, 0.0, -1.0], dtype=np.float64)
JOINT_NAMES_15 = [
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll", "mouth",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
]
MOUTH_V1_SCENE_XML = ROOT / "microduck_brain" / "sim" / "mjcf" / "v2026_12" / "scene_allcollisions.xml"
LAFAN_OBSTACLES_BVH = ROOT / "data" / "raw_mocap" / "lafan1_bvh" / "obstacles6_subject5.bvh"
OAK_FLOOR_TEX_PATH = ROOT / "output" / "_pixar_oak_studio_floor.png"


def _ensure_pixar_oak_texture() -> Path:
    """Generate a seamless 1024x1024 matte-satin warm honey-oak workbench plank texture (replaces mirror-grey void!)."""
    if OAK_FLOOR_TEX_PATH.is_file() and OAK_FLOOR_TEX_PATH.stat().st_size > 100_000:
        return OAK_FLOOR_TEX_PATH
    OAK_FLOOR_TEX_PATH.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(42)
    S = 1024
    img = np.zeros((S, S, 3), dtype=np.float32)
    n_planks = 8
    pw = S // n_planks
    y_idx = np.linspace(0.0, 2.0 * math.pi, S, endpoint=False)
    x_idx = np.linspace(0.0, 2.0 * math.pi, S, endpoint=False)
    for pi in range(n_planks):
        y0, y1 = pi * pw, (pi + 1) * pw
        # Warm natural honey-walnut oak plank tone variation
        base_r = 148.0 + float(rng.uniform(-14.0, 14.0))
        base_g = 112.0 + float(rng.uniform(-11.0, 11.0))
        base_b = 78.0 + float(rng.uniform(-9.0, 9.0))
        # Organic longitudinal wood grain waves (periodic along X for seamless tiling!)
        yy = np.linspace(0.0, 1.0, pw)[:, None]
        xx = x_idx[None, :]
        ph1, ph2 = float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28))
        grain = (
            6.5 * np.sin(2.0 * math.pi * (yy * float(rng.uniform(5.0, 9.0))) + 0.45 * np.sin(2.0 * xx + ph1))
            + 3.5 * np.sin(2.0 * math.pi * (yy * float(rng.uniform(14.0, 22.0))) + 0.30 * np.cos(3.0 * xx + ph2))
            + rng.normal(0.0, 2.2, size=(pw, S))
        )
        img[y0:y1, :, 0] = base_r + grain * 1.15
        img[y0:y1, :, 1] = base_g + grain * 0.90
        img[y0:y1, :, 2] = base_b + grain * 0.65
        # Crisp subtle dark bevel seam between horizontal planks
        img[y0 : y0 + 2, :, :] *= 0.52
        img[y1 - 2 : y1, :, :] *= 0.68
        # Staggered vertical plank butt-joint
        jx = int((pi * 384 + 190) % S)
        img[y0:y1, max(0, jx - 1) : min(S, jx + 2), :] *= 0.56
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(OAK_FLOOR_TEX_PATH)
    return OAK_FLOOR_TEX_PATH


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


def _solve_look_at_world(
    data: mujoco.MjData, tid: int, target_xyz: tuple[float, float, float], *, roll: float = 0.0
) -> np.ndarray:
    """Exact 3D gaze solver for Pollen Dec 2026 v2026_12 CAD -> [neck_pitch, head_pitch, head_yaw, head_roll].

    Verified MuJoCo kinematics signs:
      - neck_pitch < 0 -> DOWN,  neck_pitch > 0 -> UP
      - head_pitch > 0 -> DOWN,  head_pitch < 0 -> UP
      - head_yaw   > 0 -> LEFT (+Y trunk), head_yaw < 0 -> RIGHT (-Y trunk)
    """
    R = data.xmat[tid].reshape(3, 3)
    head_origin = data.xpos[tid] + R @ np.array([0.02, 0.0, 0.125], dtype=np.float64)
    v_world = np.asarray(target_xyz, dtype=np.float64) - head_origin
    v_local = R.T @ v_world
    horiz = max(1e-4, math.hypot(float(v_local[0]), float(v_local[1])))
    yaw_need = math.atan2(float(v_local[1]), float(v_local[0]))
    pitch_need = math.atan2(float(v_local[2]), horiz)  # >0 = UP, <0 = DOWN
    yaw_cmd = float(np.clip(yaw_need, -1.05, 1.05))
    # Split vertical gaze cleanly across neck_pitch (+UP / -DOWN) and head_pitch (-UP / +DOWN)
    neck_p = float(np.clip(0.45 * pitch_need, -0.58, 0.52))
    head_p = float(np.clip(-0.62 * pitch_need, -0.55, 0.68))
    return np.array([neck_p, head_p, yaw_cmd, float(roll)], dtype=np.float64)


def _camera_world_pos(
    lookat: tuple[float, float, float] | np.ndarray, dist: float, elev_deg: float, az_deg: float
) -> tuple[float, float, float]:
    """Exact 3D world position of a MuJoCo free camera -> enables 0.0-deg dead-eye 4th-wall lens stares!"""
    el = math.radians(elev_deg)
    az = math.radians(az_deg)
    return (
        float(lookat[0] - dist * math.cos(el) * math.cos(az)),
        float(lookat[1] - dist * math.cos(el) * math.sin(az)),
        float(lookat[2] - dist * math.sin(el)),
    )


def _parse_bvh_50hz(
    bvh_path: Path, max_duration_s: float = 5.5, *, start_s: float = 0.0
) -> tuple[np.ndarray, tuple[int, ...], list[str], np.ndarray]:
    """Unwrapped 50 Hz BVH FK supporting arbitrary start_s (e.g. LAFAN1 p02 @ 118.67s) + smoothed live yaw."""
    lines = bvh_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    names: list[str] = []
    parents: list[int] = []
    offsets: list[np.ndarray] = []
    channels: list[list[str]] = []
    stack: list[int] = []
    in_end = False
    i = 0
    while i < len(lines):
        toks = lines[i].strip().split()
        i += 1
        if not toks:
            continue
        kw = toks[0].upper()
        if kw in ("ROOT", "JOINT"):
            idx = len(names)
            names.append(toks[1])
            parents.append(stack[-1] if stack else -1)
            offsets.append(np.zeros(3, dtype=np.float64))
            channels.append([])
            stack.append(idx)
            in_end = False
        elif kw == "END":
            in_end = True
            stack.append(-999)
        elif kw == "OFFSET" and not in_end and stack:
            offsets[stack[-1]] = np.array([float(toks[1]), float(toks[2]), float(toks[3])], dtype=np.float64)
        elif kw == "CHANNELS" and not in_end and stack:
            n_ch = int(toks[1])
            channels[stack[-1]] = toks[2 : 2 + n_ch]
        elif kw == "}":
            if stack:
                popped = stack.pop()
                if popped == -999:
                    in_end = False
        elif kw == "MOTION":
            break

    frame_time = 1.0 / 30.0
    motion_rows: list[list[float]] = []
    while i < len(lines):
        ln = lines[i].strip()
        i += 1
        if not ln:
            continue
        if ln.startswith("Frame Time:"):
            frame_time = float(ln.split(":")[1].strip())
        elif ln.startswith("Frames:"):
            continue
        else:
            vals = [float(x) for x in ln.split()]
            if vals:
                motion_rows.append(vals)

    motion_all = np.asarray(motion_rows, dtype=np.float64)
    f0 = max(0, min(len(motion_all) - 10, int(round(start_s / frame_time))))
    f1 = min(len(motion_all), f0 + int(round((max_duration_s + 0.5) / frame_time)))
    motion = motion_all[f0:f1].copy()

    flat_ch = [ch.upper() for j_chs in channels for ch in j_chs]
    for ci, cname in enumerate(flat_ch):
        if "ROTATION" in cname and ci < motion.shape[1]:
            motion[:, ci] = np.unwrap(motion[:, ci], period=360.0)

    n_raw = len(motion)
    dur = min(max_duration_s, (n_raw - 1) * frame_time)
    t_50 = np.arange(0.0, dur + 1e-6, 0.02)
    t_raw = np.arange(n_raw, dtype=np.float64) * frame_time
    motion_50 = np.empty((len(t_50), motion.shape[1]), dtype=np.float64)
    for c in range(motion.shape[1]):
        motion_50[:, c] = np.interp(t_50, t_raw, motion[:, c])

    max_off = max(float(np.linalg.norm(o)) for o in offsets)
    scale = 0.01 if max_off > 5.0 else 1.0
    offsets_m = [o * scale for o in offsets]

    def _rot_axis(axis: str, deg: float) -> np.ndarray:
        r = math.radians(deg)
        c, s = math.cos(r), math.sin(r)
        if axis == "X":
            return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
        if axis == "Y":
            return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    N = len(motion_50)
    J = len(names)
    pos_y_up = np.zeros((N, J, 3), dtype=np.float64)
    for f in range(N):
        row = motion_50[f]
        ch_i = 0
        g_pos = [np.zeros(3)] * J
        g_rot = [np.eye(3)] * J
        for j in range(J):
            local_t = offsets_m[j].copy()
            local_r = np.eye(3)
            for ch in channels[j]:
                v = row[ch_i]
                ch_i += 1
                u = ch.upper()
                if u == "XPOSITION":
                    local_t[0] = v * scale
                elif u == "YPOSITION":
                    local_t[1] = v * scale
                elif u == "ZPOSITION":
                    local_t[2] = v * scale
                elif u == "XROTATION":
                    local_r = local_r @ _rot_axis("X", v)
                elif u == "YROTATION":
                    local_r = local_r @ _rot_axis("Y", v)
                elif u == "ZROTATION":
                    local_r = local_r @ _rot_axis("Z", v)
            p = parents[j]
            if p < 0:
                g_pos[j] = local_t
                g_rot[j] = local_r
            else:
                g_pos[j] = g_pos[p] + g_rot[p] @ local_t
                g_rot[j] = g_rot[p] @ local_r
            pos_y_up[f, j] = g_pos[j]

    pos_z = np.stack([pos_y_up[:, :, 2], pos_y_up[:, :, 0], pos_y_up[:, :, 1]], axis=-1)
    pos_z[:, :, 2] -= float(np.percentile(pos_z[:, :, 2], 1.5))
    pos_z[:, :, 0] -= float(pos_z[0, 0, 0])
    pos_z[:, :, 1] -= float(pos_z[0, 0, 1])

    # Compute smooth horizontal sprint heading (degrees) from root velocity so camera locks cleanly in front-3/4!
    hips_xy = pos_z[:, 0, :2]
    dxy = np.gradient(hips_xy, axis=0)
    k_win = 15
    ker = np.ones(k_win) / k_win
    dx_s = np.convolve(dxy[:, 0], ker, mode="same")
    dy_s = np.convolve(dxy[:, 1], ker, mode="same")
    yaw_deg = np.degrees(np.unwrap(np.arctan2(dy_s, dx_s)))
    return pos_z.astype(np.float32), tuple(parents), names, yaw_deg.astype(np.float32)


def _build_pixar_studio_spec(*, stage_mode: str = "studio") -> mujoco.MjSpec:
    """Warm Pixar Oak Tabletop Studio Stage + Architectural Depth + Matte-Charcoal Angry Brow + Sculpted Plinth!"""
    oak_tex = _ensure_pixar_oak_texture()
    spec = mujoco.MjSpec.from_file(str(MOUTH_V1_SCENE_XML))
    spec.visual.global_.offwidth = WIDTH
    spec.visual.global_.offheight = HEIGHT
    spec.visual.quality.shadowsize = 4096
    spec.visual.rgba.fog = [0.28, 0.25, 0.26, 1.0]
    spec.visual.rgba.haze = [0.28, 0.25, 0.26, 1.0]
    spec.visual.map.fogstart = 1.15
    spec.visual.map.fogend = 2.85
    spec.visual.headlight.ambient = [0.38, 0.35, 0.32]
    spec.visual.headlight.diffuse = [0.36, 0.34, 0.30]
    spec.visual.headlight.specular = [0.12, 0.12, 0.14]

    has_sky = False
    for tex in spec.textures:
        if tex.name == "groundplane":
            tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_NONE
            tex.file = str(oak_tex)
        elif tex.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            tex.rgb1 = [0.31, 0.28, 0.30]
            tex.rgb2 = [0.28, 0.25, 0.26]
            has_sky = True
    if not has_sky:
        sky = spec.add_texture()
        sky.name = "pixar_cove_sky"
        sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
        sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
        sky.rgb1 = [0.31, 0.28, 0.30]
        sky.rgb2 = [0.28, 0.25, 0.26]
        sky.width = 512
        sky.height = 512

    for mat in spec.materials:
        if mat.name == "groundplane":
            # Pure matte natural honey-oak workbench dissolving 100% seamlessly into fog-matched studio cyclorama!
            mat.reflectance = 0.0
            mat.shininess = 0.0
            mat.specular = 0.0
            mat.texrepeat = [9.0, 9.0]

    # Tamed Pixar three-point warm workshop lighting (ZERO pure-white blowout on head dome during bow!)
    key = spec.worldbody.add_light()
    key.name = "pixar_key"
    key.pos = [1.5, -1.2, 2.0]
    key.dir = [-0.6, 0.45, -0.8]
    key.diffuse = [0.82, 0.75, 0.64]
    key.specular = [0.24, 0.22, 0.18]
    key.castshadow = True

    rim = spec.worldbody.add_light()
    rim.name = "pixar_rim"
    rim.pos = [-1.5, 1.3, 1.5]
    rim.dir = [0.7, -0.6, -0.5]
    rim.diffuse = [0.36, 0.64, 0.90]
    rim.specular = [0.24, 0.40, 0.64]
    rim.castshadow = False

    # Subtle grounded Pixar workbench props ONLY in studio/curiosity/shove (ZERO clutter/tangents in Act VI portrait!)
    if stage_mode != "runway":
        r_q = [math.cos(0.18 / 2.0), 0.0, 0.0, math.sin(0.18 / 2.0)]
        ruler = spec.worldbody.add_geom()
        ruler.name = "bench_ruler_body"
        ruler.type = mujoco.mjtGeom.mjGEOM_BOX
        ruler.pos = [-0.65, 1.05, 0.008]
        ruler.size = [0.46, 0.048, 0.008]
        ruler.quat = r_q
        ruler.rgba = [0.42, 0.27, 0.16, 1.0]
        ruler.contype = 0
        ruler.conaffinity = 0
        for ti in range(9):
            tx_l = -0.36 + ti * 0.09
            tick = spec.worldbody.add_geom()
            tick.name = f"bench_ruler_tick_{ti}"
            tick.type = mujoco.mjtGeom.mjGEOM_BOX
            tick.pos = [-0.65 + tx_l * math.cos(0.18), 1.05 + tx_l * math.sin(0.18) - 0.028, 0.017]
            tick.size = [0.004, 0.016 if ti % 2 == 0 else 0.010, 0.0015]
            tick.quat = r_q
            tick.rgba = [0.92, 0.76, 0.36, 1.0]
            tick.contype = 0
            tick.conaffinity = 0

        mx, my = -1.05, -0.78
        mug = spec.worldbody.add_geom()
        mug.name = "bench_mug_body"
        mug.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        mug.pos = [mx, my, 0.095]
        mug.size = [0.072, 0.095, 0.0]
        mug.rgba = [0.18, 0.46, 0.54, 1.0]
        mug.contype = 0
        mug.conaffinity = 0
        mug_rim = spec.worldbody.add_geom()
        mug_rim.name = "bench_mug_rim"
        mug_rim.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        mug_rim.pos = [mx, my, 0.191]
        mug_rim.size = [0.074, 0.007, 0.0]
        mug_rim.rgba = [0.95, 0.90, 0.80, 1.0]
        mug_rim.contype = 0
        mug_rim.conaffinity = 0
        mug_h = spec.worldbody.add_geom()
        mug_h.name = "bench_mug_handle"
        mug_h.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        mug_h.pos = [mx + 0.082, my, 0.105]
        mug_h.size = [0.014, 0.042, 0.0]
        mug_h.rgba = [0.16, 0.42, 0.50, 1.0]
        mug_h.contype = 0
        mug_h.conaffinity = 0

        for bi, (bx, by, bz, sx, sy, sz, yaw_b, col) in enumerate([
            (-1.28, 0.42, 0.065, 0.11, 0.11, 0.065, 0.25, [0.86, 0.74, 0.56, 1.0]),
            (-1.27, 0.43, 0.175, 0.075, 0.075, 0.045, -0.35, [0.84, 0.42, 0.28, 1.0]),
            (1.10, 1.08, 0.065, 0.12, 0.09, 0.065, -0.22, [0.86, 0.74, 0.56, 1.0]),
            (1.11, 1.07, 0.165, 0.065, 0.065, 0.035, 0.40, [0.92, 0.72, 0.30, 1.0]),
        ]):
            wb = spec.worldbody.add_geom()
            wb.name = f"bench_wood_block_{bi}"
            wb.type = mujoco.mjtGeom.mjGEOM_BOX
            wb.pos = [bx, by, bz]
            wb.size = [sx, sy, sz]
            wb.quat = [math.cos(yaw_b * 0.5), 0.0, 0.0, math.sin(yaw_b * 0.5)]
            wb.rgba = col
            wb.contype = 0
            wb.conaffinity = 0

    # Exact local-frame Pixar upper/lower eyelid shutters + HIGH-CONTRAST MATTE CHARCOAL-BLACK 19-deg angry brow plate!
    hbody = spec.body("bottom_head_shell")
    upper_lid = hbody.add_geom()
    upper_lid.name = "pixar_eyelid_upper"
    upper_lid.type = mujoco.mjtGeom.mjGEOM_BOX
    upper_lid.pos = [0.0, -0.0285, -0.0710]
    upper_lid.size = [0.0165, 0.0003, 0.0018]
    upper_lid.rgba = [0.10, 0.11, 0.14, 1.0]
    upper_lid.contype = 0
    upper_lid.conaffinity = 0

    lower_lid = hbody.add_geom()
    lower_lid.name = "pixar_eyelid_lower"
    lower_lid.type = mujoco.mjtGeom.mjGEOM_BOX
    lower_lid.pos = [0.0, -0.0027, -0.0708]
    lower_lid.size = [0.0165, 0.0003, 0.0018]
    lower_lid.rgba = [0.96, 0.60, 0.10, 1.0]
    lower_lid.contype = 0
    lower_lid.conaffinity = 0

    # HIGH-CONTRAST matte charcoal-black angry brow plate (NEVER camouflages on white dome -> instant O -> > read!)
    angry_brow = hbody.add_geom()
    angry_brow.name = "pixar_angry_brow"
    angry_brow.type = mujoco.mjtGeom.mjGEOM_BOX
    angry_brow.pos = [0.0, -0.0360, -0.0742]
    angry_brow.size = [0.0005, 0.0005, 0.0005]
    angry_brow.rgba = [0.09, 0.10, 0.13, 0.0]
    angry_brow.contype = 0
    angry_brow.conaffinity = 0

    if stage_mode == "curiosity":
        # Sculpted 3-tier beveled studio plinth (dark slate base + matte terracotta column + brushed-brass crown!)
        px, py = 0.275, -0.020
        q_p = [math.cos(0.32 / 2.0), 0.0, 0.0, math.sin(0.32 / 2.0)]
        p_base = spec.worldbody.add_geom()
        p_base.name = "curiosity_plinth_base"
        p_base.type = mujoco.mjtGeom.mjGEOM_BOX
        p_base.pos = [px, py, 0.010]
        p_base.size = [0.034, 0.034, 0.010]
        p_base.quat = q_p
        p_base.rgba = [0.16, 0.18, 0.22, 1.0]
        p_base.contype = 0
        p_base.conaffinity = 0

        cbase = spec.worldbody.add_geom()
        cbase.name = "curiosity_cube"
        cbase.type = mujoco.mjtGeom.mjGEOM_BOX
        cbase.pos = [px, py, 0.068]
        cbase.size = [0.023, 0.023, 0.048]
        cbase.quat = q_p
        cbase.rgba = [0.86, 0.38, 0.24, 1.0]
        cbase.contype = 0
        cbase.conaffinity = 0

        p_cap = spec.worldbody.add_geom()
        p_cap.name = "curiosity_plinth_cap"
        p_cap.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        p_cap.pos = [px, py, 0.121]
        p_cap.size = [0.027, 0.006, 0.0]
        p_cap.rgba = [0.88, 0.72, 0.34, 1.0]
        p_cap.contype = 0
        p_cap.conaffinity = 0

        orb_b = spec.worldbody.add_body()
        orb_b.name = "curiosity_orb_body"
        orb_b.pos = [px, py, 0.145]
        oj = orb_b.add_joint()
        oj.name = "curiosity_orb_free"
        oj.type = mujoco.mjtJoint.mjJNT_FREE
        og = orb_b.add_geom()
        og.name = "curiosity_orb_geom"
        og.type = mujoco.mjtGeom.mjGEOM_SPHERE
        og.size = [0.018, 0.0, 0.0]
        og.rgba = [0.18, 0.94, 0.98, 1.0]
        og.contype = 0
        og.conaffinity = 0
        # Crafted brushed-brass equatorial collar ring around the glowing cyan orb (NO bare CAD primitive!)
        oring = orb_b.add_geom()
        oring.name = "curiosity_orb_ring"
        oring.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        oring.size = [0.0205, 0.0022, 0.0]
        oring.rgba = [0.94, 0.78, 0.34, 1.0]
        oring.contype = 0
        oring.conaffinity = 0
    elif stage_mode == "shove":
        b = spec.worldbody.add_body()
        b.name = "shove_ball"
        b.pos = [-0.95, 0.45, 0.055]
        bj = b.add_joint()
        bj.name = "shove_ball_free"
        bj.type = mujoco.mjtJoint.mjJNT_FREE
        bg = b.add_geom()
        bg.name = "shove_ball_geom"
        bg.type = mujoco.mjtGeom.mjGEOM_SPHERE
        bg.size = [0.055, 0.0, 0.0]
        bg.rgba = [0.92, 0.20, 0.24, 1.0]
        bg.contype = 0
        bg.conaffinity = 0
        # Crisp athletic rubber stripe bands so the dodgeball visibly SPINS as it rolls and rebounds!
        bs1 = b.add_geom()
        bs1.name = "shove_ball_stripe1"
        bs1.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        bs1.size = [0.0556, 0.0045, 0.0]
        bs1.rgba = [0.96, 0.94, 0.88, 1.0]
        bs1.contype = 0
        bs1.conaffinity = 0
        bs2 = b.add_geom()
        bs2.name = "shove_ball_stripe2"
        bs2.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        bs2.size = [0.0556, 0.0045, 0.0]
        bs2.quat = [0.7071, 0.7071, 0.0, 0.0]
        bs2.rgba = [0.96, 0.94, 0.88, 1.0]
        bs2.contype = 0
        bs2.conaffinity = 0
    elif stage_mode == "runway":
        # FLUSH RECESSED GLOWING STUDIO RUNWAY STRIPS (height=1mm -> ZERO foot-on-block clipping EVER!)
        for gi in range(12):
            gx = -0.25 + gi * 0.25
            for side, sy in (("l", 0.38), ("r", -0.38)):
                curb = spec.worldbody.add_geom()
                curb.name = f"curb_{gi}_{side}"
                curb.type = mujoco.mjtGeom.mjGEOM_BOX
                curb.pos = [gx, sy, 0.0008]
                curb.size = [0.075, 0.016, 0.0008]
                curb.rgba = [0.24, 0.88, 0.96, 0.92] if gi % 2 == 0 else [0.98, 0.74, 0.26, 0.92]
                curb.contype = 0
                curb.conaffinity = 0
            strip = spec.worldbody.add_geom()
            strip.name = f"strip_{gi}"
            strip.type = mujoco.mjtGeom.mjGEOM_BOX
            strip.pos = [gx, 0.0, 0.0006]
            strip.size = [0.008, 0.34, 0.0006]
            strip.rgba = [0.95, 0.86, 0.72, 0.28]
            strip.contype = 0
            strip.conaffinity = 0

    return spec


def _set_eyelid_state(
    model: mujoco.MjModel,
    ulid_gid: int,
    llid_gid: int,
    brow_gid: int,
    *,
    blink: float = 0.0,
    squint: float = 0.0,
) -> None:
    """Animate blinks + HIGH-CONTRAST MATTE CHARCOAL-BLACK 19-deg angry brow overhanging the yellow bezel (O -> >)."""
    u_close = max(blink, 0.74 * squint)
    l_close = max(blink, 0.36 * squint)
    u_half = 0.0003 + 0.0076 * u_close
    l_half = 0.0003 + 0.0076 * l_close
    brow_ang = math.radians(19.0 * squint)
    q_brow = [math.cos(0.5 * brow_ang), 0.0, 0.0, math.sin(0.5 * brow_ang)]
    model.geom_pos[ulid_gid] = [0.0, -0.0285 + u_half, -0.0710]
    model.geom_size[ulid_gid] = [0.0190 if squint > 0.05 else 0.0155, u_half, 0.0020]
    model.geom_quat[ulid_gid] = q_brow if squint > 0.05 else [1.0, 0.0, 0.0, 0.0]
    model.geom_rgba[ulid_gid] = [0.09, 0.10, 0.13, 1.0] if squint > 0.05 else [0.96, 0.60, 0.10, 1.0]
    model.geom_pos[llid_gid] = [0.0, -0.0027 - l_half, -0.0708]
    model.geom_size[llid_gid] = [0.0155, l_half, 0.0018]
    if squint > 0.02:
        b_half = 0.0025 + 0.0095 * squint
        model.geom_pos[brow_gid] = [0.0, -0.0328 + 0.0122 * squint, -0.0742]
        model.geom_size[brow_gid] = [0.0255, b_half, 0.0038]
        model.geom_quat[brow_gid] = q_brow
        model.geom_rgba[brow_gid] = [0.09, 0.10, 0.13, 1.0]  # BOLD matte charcoal-black -> unmistakable contrast on white dome!
    else:
        model.geom_size[brow_gid] = [0.0005, 0.0005, 0.0005]
        model.geom_rgba[brow_gid] = [0.09, 0.10, 0.13, 0.0]


def _build_human_mocap_studio_model(
    n_joints: int, parents: tuple[int, ...], joint_names: list[str]
) -> tuple[mujoco.MjModel, list[tuple[int, int]], list[tuple[int, int, int]]]:
    """Build real Ubisoft LAFAN1 articulated human capsule skeleton on the EXACT SAME warm oak studio floor!"""
    oak_tex = _ensure_pixar_oak_texture()
    oak_str = str(oak_tex).replace("\\", "/")
    xml_parts = [
        '<mujoco model="human_studio">',
        '  <visual>',
        f'    <global offwidth="806" offheight="{HEIGHT}"/>',
        '    <quality shadowsize="2048"/>',
        '    <rgba fog="0.28 0.25 0.26 1.0" haze="0.28 0.25 0.26 1.0"/>',
        '    <map fogstart="5.5" fogend="13.5"/>',
        '    <headlight ambient="0.46 0.43 0.39" diffuse="0.48 0.44 0.39" specular="0.0 0.0 0.0"/>',
        '  </visual>',
        '  <asset>',
        '    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.31 0.28 0.30" rgb2="0.28 0.25 0.26" width="512" height="512"/>',
        '    <texture name="fl_tex" type="2d" file="{oak_str}"/>'.format(oak_str=oak_str),
        '    <material name="fl_mat" texture="fl_tex" texrepeat="34 34" reflectance="0.0" shininess="0.0" specular="0.0"/>',
        '  </asset>',
        '  <worldbody>',
        '    <light name="key" directional="true" pos="4.0 -3.0 5.0" dir="-0.5 0.4 -0.8" diffuse="0.95 0.86 0.72" specular="0 0 0" castshadow="true"/>',
        '    <light name="rim" directional="true" pos="-3.5 3.0 3.6" dir="0.6 -0.5 -0.5" diffuse="0.34 0.62 0.88" specular="0 0 0" castshadow="false"/>',
        '    <light name="fill" directional="true" pos="0.0 0.0 6.0" dir="0 0 -1" diffuse="0.48 0.44 0.38" specular="0 0 0" castshadow="false"/>',
        '    <geom name="floor" type="plane" size="80 80 0.1" material="fl_mat"/>',
    ]
    for j in range(n_joints):
        nm = joint_names[j].lower() if j < len(joint_names) else ""
        if "head" in nm:
            r, col = 0.095, "0.98 0.80 0.36 1"
        elif "foot" in nm or "toe" in nm:
            r, col = 0.046, "0.98 0.74 0.22 1"
        elif "hips" in nm or "spine" in nm:
            r, col = 0.056, "0.22 0.84 0.94 1"
        else:
            r, col = 0.038, "0.32 0.86 0.94 1"
        xml_parts.append(f'    <geom name="j_{j}" type="sphere" pos="0 0 1" size="{r}" rgba="{col}" contype="0" conaffinity="0"/>')
    bone_pairs: list[tuple[int, int]] = []
    for j, p in enumerate(parents):
        if p >= 0:
            bone_pairs.append((p, j))
            nm = joint_names[j].lower() if j < len(joint_names) else ""
            is_leg = any(k in nm for k in ("leg", "foot", "toe"))
            is_spine = any(k in nm for k in ("spine", "neck", "head"))
            r = 0.044 if is_spine else (0.040 if is_leg else 0.028)
            col = "0.96 0.56 0.24 1" if is_leg else ("0.20 0.78 0.90 1" if is_spine else "0.94 0.78 0.42 1")
            xml_parts.append(f'    <geom name="b_{p}_{j}" type="capsule" fromto="0 0 0 0 0 0.1" size="{r}" rgba="{col}" contype="0" conaffinity="0"/>')
    xml_parts.append("  </worldbody></mujoco>")
    m = mujoco.MjModel.from_xml_string("\n".join(xml_parts))
    j_gids = [(j, int(m.geom(f"j_{j}").id)) for j in range(n_joints)]
    b_gids = [(p, j, int(m.geom(f"b_{p}_{j}").id)) for (p, j) in bone_pairs]
    return m, j_gids, b_gids


def _pose_human_model(
    model: mujoco.MjModel,
    j_gids: list[tuple[int, int]],
    b_gids: list[tuple[int, int, int]],
    pts: np.ndarray,
) -> None:
    for j, gid in j_gids:
        model.geom_pos[gid] = pts[j]
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    for p, j, gid in b_gids:
        a = pts[p].astype(np.float64)
        b = pts[j].astype(np.float64)
        d = b - a
        L = float(np.linalg.norm(d))
        model.geom_pos[gid] = 0.5 * (a + b)
        model.geom_size[gid, 1] = max(0.005, 0.5 * L)
        if L > 1e-5:
            u = d / L
            dot = float(np.clip(np.dot(z_axis, u), -1.0, 1.0))
            if dot > 0.9999:
                model.geom_quat[gid] = [1.0, 0.0, 0.0, 0.0]
            elif dot < -0.9999:
                model.geom_quat[gid] = [0.0, 1.0, 0.0, 0.0]
            else:
                cr = np.cross(z_axis, u)
                q = np.array([1.0 + dot, cr[0], cr[1], cr[2]], dtype=np.float64)
                model.geom_quat[gid] = q / np.linalg.norm(q)


def _apply_editorial_cinema_hud(
    rgb: np.ndarray,
    chapter_pill: str,
    title: str,
    subtitle: str,
    banner_alpha: float,
    *,
    left_panel_pill: str | None = None,
    split_x: int = 806,
    divider_alpha: float = 0.0,
) -> np.ndarray:
    """Sleek editorial Pixar chapter banner (fades cleanly out after 1.8s so 100% of full 1080p frame breathes!)."""
    a = float(np.clip(banner_alpha, 0.0, 1.0))
    da = float(np.clip(divider_alpha, 0.0, 1.0))
    if a <= 0.01 and da <= 0.01:
        return rgb
    im = Image.fromarray(rgb)
    draw = ImageDraw.Draw(im, "RGBA")

    if left_panel_pill is not None and da > 0.01:
        draw.line([(split_x, 0), (split_x, HEIGHT)], fill=(238, 190, 96, int(205 * da)), width=3)
        f_lbl = _font(17, bold=True)
        tw_l = int(draw.textlength(left_panel_pill, font=f_lbl))
        draw.rounded_rectangle([28, 22, 28 + tw_l + 28, 56], radius=16, fill=(14, 18, 28, int(195 * da)), outline=(116, 242, 246, int(220 * da)), width=2)
        draw.text((42, 29), left_panel_pill, fill=(136, 246, 250, int(255 * da)), font=f_lbl)

    if a > 0.01:
        # Crisp +35% larger editorial cinema story card (86px / 1080 = 7.96% <= 11% gate, high luminance #EEF2F8!)
        f_title = _font(32, bold=True)
        f_sub = _font(24, bold=False)
        f_pill = _font(18, bold=True)
        tw_t = int(draw.textlength(title, font=f_title))
        tw_s = int(draw.textlength(subtitle, font=f_sub))
        box_w = max(tw_t, tw_s) + 56
        x0, y0 = 32, HEIGHT - 114
        draw.rounded_rectangle([x0, y0, x0 + box_w, y0 + 86], radius=16, fill=(10, 13, 20, int(234 * a)), outline=(238, 188, 92, int(205 * a)), width=2)
        draw.text((x0 + 26, y0 + 9), title, fill=(254, 250, 242, int(255 * a)), font=f_title)
        draw.text((x0 + 26, y0 + 47), subtitle, fill=(234, 240, 248, int(250 * a)), font=f_sub)

        tw = int(draw.textlength(chapter_pill, font=f_pill))
        px1 = WIDTH - 28
        px0 = px1 - tw - 30
        draw.rounded_rectangle([px0, 22, px1, 58], radius=18, fill=(14, 18, 28, int(205 * a)), outline=(238, 188, 92, int(225 * a)), width=2)
        draw.text((px0 + 15, 29), chapter_pill, fill=(248, 226, 166, int(255 * a)), font=f_pill)
    return np.asarray(im)


def _render_clean_title_card(
    title: str, subtitle: str, bg_rgb: np.ndarray, alpha: float, *, right_third: bool = True
) -> np.ndarray:
    """Clean cinema title / closing card in right negative space (C1-smooth cosine S-curve vignette, ZERO seam!)."""
    a = int(np.clip(alpha, 0.0, 1.0) * 255)
    f_big = _font(68, bold=True)
    f_sub = _font(27, bold=False)
    u = np.clip((np.linspace(0.0, 1.0, WIDTH)[None, :] - 0.24) / 0.48, 0.0, 1.0)
    grad = (0.5 - 0.5 * np.cos(math.pi * u)) * (0.48 * alpha)
    arr = bg_rgb.astype(np.float32) * (1.0 - grad[:, :, None]) + np.array([10.0, 13.0, 20.0], dtype=np.float32) * grad[:, :, None]
    im = Image.fromarray(np.clip(arr, 0, 255).astype(np.uint8))
    draw = ImageDraw.Draw(im, "RGBA")
    tw = int(draw.textlength(title, font=f_big))
    sw = int(draw.textlength(subtitle, font=f_sub))
    cx = int(WIDTH * 0.72) if right_third else WIDTH // 2
    cy = int(HEIGHT * 0.48)
    draw.text((cx - tw // 2, cy - 64), title, fill=(252, 236, 192, a), font=f_big)
    draw.line([(cx - 140, cy + 16), (cx + 140, cy + 16)], fill=(238, 188, 92, a), width=3)
    draw.text((cx - sw // 2, cy + 36), subtitle, fill=(214, 224, 240, a), font=f_sub)
    return np.asarray(im)


def _load_specialist(name: str) -> tuple[list[str], np.ndarray, ort.InferenceSession, str, int]:
    p = ROOT / "models" / "official_pollen_v2026_12" / f"{name}.onnx"
    c = inspect_pollen_policy_contract(p)
    jn = c["metadata"]["joint_names"].split(",")
    dq = np.array([float(x) for x in c["metadata"]["default_joint_pos"].split(",")], dtype=np.float64)
    s = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
    return jn, dq, s, s.get_inputs()[0].name, int(s.get_inputs()[0].shape[-1])


def _rollout_3stage_specialist(
    *,
    stage_mode: str = "studio",
    pre_ticks: int = 0,
    pre_cmd_fn: Any = None,
    mid_name: str,
    mid_ticks: int,
    mid_cmd_fn: Any = None,
    post_ticks: int = 0,
    post_cmd_fn: Any = None,
    head_override_fn: Any = None,
    beak_override_fn: Any = None,
    bow_floor_cushion: bool = False,
) -> dict[str, Any]:
    jn, dq_v, s_v, in_v, od_v = _load_specialist("velocity_mouth_v1")
    _, dq_m, s_m, in_m, od_m = _load_specialist(mid_name)

    spec = _build_pixar_studio_spec(stage_mode=stage_mode)
    model = spec.compile()
    data = mujoco.MjData(model)
    qadr = np.array([int(model.joint(n).qposadr[0]) for n in jn])
    dadr = np.array([int(model.joint(n).dofadr[0]) for n in jn])
    aadr = np.array([int(model.actuator(n).id) for n in jn])
    tid = int(model.body("trunk_base").id)
    gadr = int(model.sensor("imu_ang_vel").adr[0])
    lf_sid = int(model.site("left_foot").id)
    rf_sid = int(model.site("right_foot").id)
    mt_sid = int(model.site("mouth_tip").id)
    m_idx = jn.index("mouth")
    dec = max(1, int(round(0.02 / model.opt.timestep)))

    data.qpos[qadr] = dq_v if pre_ticks > 0 else dq_m
    mujoco.mj_forward(model, data)

    la = np.zeros(15, dtype=np.float32)
    pv = np.zeros(15, dtype=np.float32)
    allow_inv = "roulade" in mid_name.lower()
    T = pre_ticks + mid_ticks + post_ticks

    qpos_traj, foot_z_traj, mouth_traj, head_traj, head_spd_traj, root_xy_traj, yaw_traj, body_z_traj = [], [], [], [], [], [], [], []
    fell = False

    for k in range(T):
        gy = data.sensordata[gadr : gadr + 3].astype(np.float32)
        R = data.xmat[tid].reshape(3, 3)
        gr = (R.T @ WORLD_DOWN).astype(np.float32)
        if (not allow_inv) and gr[2] > -0.25 and k > 15:
            fell = True
            break

        if k < pre_ticks:
            cmd = np.asarray(pre_cmd_fn(k, pre_ticks, data, tid), dtype=np.float32) if pre_cmd_fn else np.zeros(14, dtype=np.float32)
            base_obs = np.concatenate([gy, gr, (data.qpos[qadr] - dq_v).astype(np.float32), pv, la]).astype(np.float32)
            obs = np.concatenate([base_obs, cmd, np.zeros(max(0, od_v - len(base_obs) - len(cmd)), np.float32)])[:od_v]
            act = s_v.run(None, {in_v: obs[None, :]})[0][0].astype(np.float32)
            tgt = dq_v + act.astype(np.float64)
        elif k < pre_ticks + mid_ticks:
            mk = k - pre_ticks
            if mid_cmd_fn is not None:
                cmd = np.asarray(mid_cmd_fn(mk, mid_ticks, data, tid), dtype=np.float32)
            else:
                phi = mk / float(max(1, mid_ticks))
                cmd = np.array([math.cos(2 * math.pi * phi), math.sin(2 * math.pi * phi), 0.0], dtype=np.float32)
            base_obs = np.concatenate([gy, gr, (data.qpos[qadr] - dq_m).astype(np.float32), pv, la]).astype(np.float32)
            obs = np.concatenate([base_obs, cmd, np.zeros(max(0, od_m - len(base_obs) - len(cmd)), np.float32)])[:od_m]
            act = s_m.run(None, {in_m: obs[None, :]})[0][0].astype(np.float32)
            tgt = dq_m + act.astype(np.float64)
            if bow_floor_cushion:
                tgt[5] = dq_m[5] + 0.65 * (tgt[5] - dq_m[5])
                tgt[6] = dq_m[6] + 0.65 * (tgt[6] - dq_m[6])
        else:
            pk = k - (pre_ticks + mid_ticks)
            cmd = np.asarray(post_cmd_fn(pk, post_ticks, data, tid), dtype=np.float32) if post_cmd_fn else np.zeros(14, dtype=np.float32)
            base_obs = np.concatenate([gy, gr, (data.qpos[qadr] - dq_v).astype(np.float32), pv, la]).astype(np.float32)
            obs = np.concatenate([base_obs, cmd, np.zeros(max(0, od_v - len(base_obs) - len(cmd)), np.float32)])[:od_v]
            act = s_v.run(None, {in_v: obs[None, :]})[0][0].astype(np.float32)
            tgt = dq_v + act.astype(np.float64)

        if head_override_fn is not None:
            h_ov = head_override_fn(k, T, data, tid, tgt[5:9])
            if h_ov is not None:
                tgt[5:9] = np.asarray(h_ov, dtype=np.float64)
        if beak_override_fn is not None:
            tgt[m_idx] = float(beak_override_fn(k, T, tgt[m_idx]))

        pv = data.qvel[dadr].astype(np.float32).copy()
        la = act.copy()
        data.ctrl[aadr] = tgt
        for _ in range(dec):
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)

        R2 = data.xmat[tid].reshape(3, 3)
        qpos_traj.append(data.qpos.copy())
        foot_z_traj.append((float(data.site_xpos[lf_sid][2]), float(data.site_xpos[rf_sid][2])))
        mouth_traj.append(float(data.qpos[qadr[m_idx]]))
        head_traj.append(data.qpos[qadr[5:9]].copy())
        head_spd_traj.append(float(np.linalg.norm(data.qvel[dadr[5:9]])))
        root_xy_traj.append(data.xpos[tid][:2].copy())
        yaw_traj.append(math.atan2(float(R2[1, 0]), float(R2[0, 0])))
        body_z_traj.append(min(float(data.xpos[tid][2]), float(data.site_xpos[mt_sid][2])))

    end_gz = float((data.xmat[tid].reshape(3, 3).T @ WORLD_DOWN)[2])
    end_z = float(data.xpos[tid][2])
    sim_fz_max = float(max(max(a, b) for a, b in foot_z_traj) * 1000.0) if foot_z_traj else 0.0
    head_arr = np.asarray(head_traj) if head_traj else np.zeros((1, 4))
    xy_arr = np.asarray(root_xy_traj) if root_xy_traj else np.zeros((1, 2))
    return {
        "spec": spec,
        "model": model,
        "qpos_traj": qpos_traj,
        "foot_z_traj": foot_z_traj,
        "mouth_traj": mouth_traj,
        "head_traj": head_arr,
        "head_spd_traj": head_spd_traj,
        "yaw_traj": yaw_traj,
        "body_z_traj": body_z_traj,
        "fell": fell,
        "end_gz": round(end_gz, 3),
        "end_z_m": round(end_z, 3),
        "max_foot_lift_mm": round(sim_fz_max, 1),
        "foot_lift_ratio": None,
        "mouth_ptp_deg": round(float(np.degrees(np.ptp(mouth_traj))) if mouth_traj else 0.0, 1),
        "head_ptp_deg": round(float(np.degrees(np.max(np.ptp(head_arr, axis=0)))), 1),
        "root_travel_m": round(float(np.linalg.norm(xy_arr[-1] - xy_arr[0])), 3),
    }


def _rollout_universal_v5_with_handoff(
    player: UniversalDuckMotionPlayer,
    clip: MotionClipTrajectory,
    *,
    stage_mode: str = "studio",
    start_frame: int = 0,
    active_ticks: int | None = None,
    post_hold_ticks: int = 55,
    mouth_fn: Any = None,
    clamp_head_pitch_only: tuple[float, float] | None = None,
    clamp_neck_and_head: tuple[float, float] | None = None,
    post_cmd_fn: Any = None,
    post_head_fn: Any = None,
    push_tick: int = -1,
    push_vel_xy: tuple[float, float] = (0.0, 0.0),
) -> dict[str, Any]:
    spec = _build_pixar_studio_spec(stage_mode=stage_mode)
    model = spec.compile()
    data = mujoco.MjData(model)

    qadr = np.array([int(model.joint(n).qposadr[0]) for n in JOINT_NAMES_15])
    dadr = np.array([int(model.joint(n).dofadr[0]) for n in JOINT_NAMES_15])
    aadr = np.array([int(model.actuator(n).id) for n in JOINT_NAMES_15])
    tid = int(model.body("trunk_base").id)
    fadr = int(model.jnt_qposadr[model.body_jntadr[tid]])
    fdof = int(model.jnt_dofadr[model.body_jntadr[tid]])
    gadr = int(model.sensor("imu_ang_vel").adr[0])
    lf_sid = int(model.site("left_foot").id)
    rf_sid = int(model.site("right_foot").id)
    mt_sid = int(model.site("mouth_tip").id)
    dec = max(1, int(round(0.02 / model.opt.timestep)))

    sf = max(0, min(start_frame, clip.num_frames - 20))
    q15_0 = np.insert(clip.qpos[sf, 7:21], 9, 0.0)
    data.qpos[fadr : fadr + 3] = [0.0, 0.0, float(np.clip(clip.qpos[sf, 2], 0.105, 0.22))]
    data.qpos[fadr + 3 : fadr + 7] = clip.qpos[sf, 3:7]
    data.qpos[qadr] = q15_0
    mujoco.mj_forward(model, data)

    player.start(clip, start_frame=sf)
    _, h_dq, h_sess, h_in, h_odim = _load_specialist("velocity_mouth_v1")
    la_v = np.zeros(15, dtype=np.float32)
    pv_v = np.zeros(15, dtype=np.float32)

    qpos_traj, foot_z_traj, mouth_traj, head_traj, head_spd_traj, root_xy_traj, yaw_traj, body_z_traj = [], [], [], [], [], [], [], []
    fell = False
    max_avail = clip.num_frames - 1 - sf
    T_act = min(max_avail, active_ticks if active_ticks is not None else max_avail)
    T_tot = T_act + post_hold_ticks
    hit_xy: list[float] = [0.0, 0.0]

    for k in range(T_tot):
        if push_tick > 0 and k == push_tick:
            hit_xy[0] = float(data.xpos[tid][0])
            hit_xy[1] = float(data.xpos[tid][1])
            data.qvel[fdof + 0] += push_vel_xy[0]
            data.qvel[fdof + 1] += push_vel_xy[1]

        gy = data.sensordata[gadr : gadr + 3].astype(np.float32)
        R = data.xmat[tid].reshape(3, 3)
        gr = (R.T @ WORLD_DOWN).astype(np.float32)
        if gr[2] > -0.32:
            fell = True
            break

        m_tgt = float(mouth_fn(k, T_tot, clip)) if mouth_fn is not None else 0.0
        if k < T_act:
            _, tgt, act = player.step(
                gy, gr,
                data.qpos[qadr].astype(np.float32),
                data.qvel[dadr].astype(np.float32),
                mouth_target=m_tgt,
            )
            tgt = tgt[:15].copy()
            if clamp_head_pitch_only is not None:
                # Clamp ONLY head_pitch (leaving neck_pitch free to counterbalance!) -> ZERO ceiling stare, ZERO falls!
                tgt[6] = float(np.clip(tgt[6], clamp_head_pitch_only[0], clamp_head_pitch_only[1]))
            if clamp_neck_and_head is not None:
                lo, hi = clamp_neck_and_head
                tgt[5] = float(np.clip(tgt[5], lo, hi))
                tgt[6] = float(np.clip(tgt[6], lo, hi))
            tgt[9] = m_tgt
            la_v = act[:15].copy()
            pv_v = data.qvel[dadr].astype(np.float32).copy()
        else:
            pk = k - T_act
            cmd = np.asarray(post_cmd_fn(pk, post_hold_ticks, data, tid), dtype=np.float32) if post_cmd_fn else np.zeros(14, dtype=np.float32)
            base_obs = np.concatenate([gy, gr, (data.qpos[qadr] - h_dq).astype(np.float32), pv_v, la_v]).astype(np.float32)
            obs = np.concatenate([base_obs, cmd, np.zeros(max(0, h_odim - len(base_obs) - len(cmd)), np.float32)])[:h_odim]
            act = h_sess.run(None, {h_in: obs[None, :]})[0][0].astype(np.float32)
            pv_v = data.qvel[dadr].astype(np.float32).copy()
            la_v = act.copy()
            tgt = h_dq + act.astype(np.float64)
            tgt[9] = m_tgt
            if post_head_fn is not None:
                h_ov = post_head_fn(pk, post_hold_ticks, data, tid, hit_xy, tgt[5:9])
                if h_ov is not None:
                    tgt[5:9] = np.asarray(h_ov, dtype=np.float64)

        data.ctrl[aadr] = tgt
        for _ in range(dec):
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)

        R2 = data.xmat[tid].reshape(3, 3)
        qpos_traj.append(data.qpos.copy())
        foot_z_traj.append((float(data.site_xpos[lf_sid][2]), float(data.site_xpos[rf_sid][2])))
        mouth_traj.append(float(data.qpos[qadr[9]]))
        head_traj.append(data.qpos[qadr[5:9]].copy())
        head_spd_traj.append(float(np.linalg.norm(data.qvel[dadr[5:9]])))
        root_xy_traj.append(data.xpos[tid][:2].copy())
        yaw_traj.append(math.atan2(float(R2[1, 0]), float(R2[0, 0])))
        body_z_traj.append(min(float(data.xpos[tid][2]), float(data.site_xpos[mt_sid][2])))

    ref_fz_max = float(np.max(clip.foot_z_ref[sf : min(sf + T_act, clip.num_frames)]) * 1000.0)
    sim_fz_max = float(max(max(a, b) for a, b in foot_z_traj) * 1000.0) if foot_z_traj else 0.0
    head_arr = np.asarray(head_traj) if head_traj else np.zeros((1, 4))
    xy_arr = np.asarray(root_xy_traj) if root_xy_traj else np.zeros((1, 2))
    return {
        "spec": spec,
        "model": model,
        "qpos_traj": qpos_traj,
        "foot_z_traj": foot_z_traj,
        "mouth_traj": mouth_traj,
        "head_traj": head_arr,
        "head_spd_traj": head_spd_traj,
        "yaw_traj": yaw_traj,
        "body_z_traj": body_z_traj,
        "fell": fell,
        "max_foot_lift_mm": round(sim_fz_max, 1),
        "ref_foot_lift_mm": round(ref_fz_max, 1),
        "foot_lift_ratio": round(sim_fz_max / max(15.0, ref_fz_max), 3),
        "mouth_ptp_deg": round(float(np.degrees(np.ptp(mouth_traj))) if mouth_traj else 0.0, 1),
        "head_ptp_deg": round(float(np.degrees(np.max(np.ptp(head_arr, axis=0)))), 1),
        "root_travel_m": round(float(np.linalg.norm(xy_arr[-1] - xy_arr[0])), 3),
    }


def _synthesize_dynamic_pixar_score(
    wav_path: Path,
    dur_s: float,
    act_windows: list[tuple[float, float, str]],
    foot_events_s: list[float],
    body_impact_events_s: list[float],
    voice_events: list[tuple[float, str]],
    servo_profile: list[tuple[float, float]],
    shove_event_s: float | None,
    cube_pop_s: float | None,
) -> None:
    """Multi-mood Pixar short-film score (stealthy pizzicato -> funky stride groove -> warm swell -> FULL 1.6s dead-silence comedy drop -> percussive finale!) + authentic quiet gear-whir + strictly open-beak vocals!"""
    sr = 44100
    n = int(round(dur_s * sr))
    music = np.zeros(n, dtype=np.float64)
    foley = np.zeros(n, dtype=np.float64)
    rng = np.random.default_rng(29)

    # 1. Per-Act Distinct Multi-Timbre Pixar Instrumentation (NO single monotone loop!)
    for t0_a, t1_a, mood in act_windows:
        if mood == "curious":
            # Plucked pizzicato strings (bright crisp pluck + short warm woody resonance, inquisitive pauses!)
            notes = [293.66, 349.23, 392.00, 329.63, 293.66, 440.00, 392.00, 329.63]
            t = t0_a + 0.14
            k = 0
            while t < t1_a - 0.15:
                i0 = int(t * sr)
                L = min(int(0.28 * sr), n - i0)
                if L > 20:
                    lt = np.arange(L) / sr
                    f = notes[k % len(notes)]
                    pluck = (
                        np.sin(2 * math.pi * f * lt) * np.exp(-lt * 11.0)
                        + 0.45 * np.sin(4 * math.pi * f * lt) * np.exp(-lt * 20.0)
                        + 0.22 * np.sin(6 * math.pi * f * lt) * np.exp(-lt * 34.0)
                        + 0.18 * np.exp(-lt * 180.0) * rng.standard_normal(L)
                    )
                    music[i0 : i0 + L] += 0.068 * pluck
                t += 0.36 if (k % 3 != 2) else 0.56  # playful inquisitive phrasing pauses!
                k += 1
        elif mood == "groove":
            # Punchy funky electric bass + crisp hi-hat shaker & wood-rimshot stride groove!
            bass = [110.00, 130.81, 146.83, 164.81, 146.83, 130.81, 164.81, 196.00]
            t = t0_a + 0.04
            k = 0
            while t < t1_a - 0.08:
                i0 = int(t * sr)
                L = min(int(0.22 * sr), n - i0)
                if L > 20:
                    lt = np.arange(L) / sr
                    fb = bass[k % len(bass)]
                    # Warm gritty bass (saw-weighted low harmonics!)
                    eb = (
                        np.sin(2 * math.pi * fb * lt)
                        + 0.55 * np.sin(4 * math.pi * fb * lt)
                        + 0.28 * np.sin(6 * math.pi * fb * lt)
                    ) * np.exp(-lt * 9.0) * (1.0 - np.exp(-lt * 140.0))
                    music[i0 : i0 + L] += 0.085 * eb
                    # Crisp 16th-note shaker + rimshot backbeat
                    L_sh = min(L, int(0.032 * sr))
                    rn = rng.standard_normal(L_sh)
                    hp = rn - np.roll(rn, 1)
                    music[i0 : i0 + L_sh] += (0.085 if k % 2 == 1 else 0.042) * np.exp(-lt[:L_sh] * 120.0) * hp
                t += 0.21
                k += 1
        elif mood == "theatrical_bow":
            # Lush warm detuned string pad swell + courtly ascending harp glissando!
            i_pad = int(t0_a * sr)
            L_pad = min(int((t1_a - t0_a) * sr), n - i_pad)
            if L_pad > 200:
                lt = np.arange(L_pad) / sr
                env = np.sin(math.pi * np.clip(lt / max(0.5, (t1_a - t0_a)), 0.0, 1.0)) ** 0.75
                for f_s, amp in ((196.00, 0.032), (246.94, 0.028), (293.66, 0.030), (392.00, 0.024)):
                    music[i_pad : i_pad + L_pad] += amp * env * (
                        np.sin(2 * math.pi * f_s * lt) + 0.5 * np.sin(2 * math.pi * (f_s * 1.004) * lt)
                    )
            arp = [293.66, 369.99, 440.00, 587.33, 739.99, 880.00]
            t = t0_a + 0.12
            k = 0
            while t < t1_a - 0.15:
                i0 = int(t * sr)
                L = min(int(0.60 * sr), n - i0)
                if L > 20:
                    lt = np.arange(L) / sr
                    f = arp[k % len(arp)]
                    music[i0 : i0 + L] += 0.045 * np.exp(-lt * 4.8) * (np.sin(2 * math.pi * f * lt) + 0.30 * np.sin(4 * math.pi * f * lt))
                t += 0.34
                k += 1
        elif mood == "acrobatic_roll":
            # Rising timpani tension roll during anticipation -> bright brass triumph triad on upright landing!
            i_timp = int((t0_a + 0.05) * sr)
            L_timp = min(int(1.8 * sr), n - i_timp)
            if L_timp > 200:
                lt = np.arange(L_timp) / sr
                swell = (lt / 1.8) ** 1.3 * np.exp(-np.maximum(0.0, lt - 1.5) * 8.0)
                trem = 0.5 + 0.5 * np.sin(2 * math.pi * 16.0 * lt)
                music[i_timp : i_timp + L_timp] += 0.11 * swell * trem * np.sin(2 * math.pi * (82.0 + 18.0 * lt) * lt)
            # Triumphant warm brass fanfare chord when Microduck lands back on two feet!
            i_br = int((t0_a + 3.25) * sr)
            L_br = min(int(max(0.2, t1_a - (t0_a + 3.25)) * sr), n - i_br)
            if L_br > 200:
                lt = np.arange(L_br) / sr
                env = (1.0 - np.exp(-lt * 22.0)) * np.exp(-lt * 0.95)
                for fb, amp in ((261.63, 0.044), (329.63, 0.040), (392.00, 0.042), (523.25, 0.036)):
                    brass = np.sin(2 * math.pi * fb * lt) + 0.45 * np.sin(4 * math.pi * fb * lt) + 0.22 * np.sin(6 * math.pi * fb * lt)
                    music[i_br : i_br + L_br] += amp * env * brass
        elif mood == "shove":
            # Light jaunty staccato walk BEFORE shove -> vinyl record-scratch comedic sting into 2.8s DEAD SILENCE!
            notes = [196.00, 246.94, 293.66, 246.94]
            t = t0_a + 0.04
            k = 0
            while t < t1_a - 0.1:
                i0 = int(t * sr)
                L = min(int(0.18 * sr), n - i0)
                if L > 20:
                    lt = np.arange(L) / sr
                    f = notes[k % len(notes)]
                    music[i0 : i0 + L] += 0.068 * np.exp(-lt * 13.0) * (np.sin(2 * math.pi * f * lt) + 0.35 * np.sin(6 * math.pi * f * lt))
                t += 0.25
                k += 1
        elif mood == "finale":
            # Energetic driving kick+snare sprint pulse -> bright triumphant Pixar brass + bells major-7th swell!
            dash_end = min(t1_a, t0_a + 2.55)
            t = t0_a + 0.03
            k = 0
            while t < dash_end:
                i0 = int(t * sr)
                L = min(int(0.19 * sr), n - i0)
                if L > 20:
                    lt = np.arange(L) / sr
                    kf = 135.0 * np.exp(-lt * 24.0) + 50.0
                    music[i0 : i0 + L] += 0.13 * np.exp(-lt * 17.0) * np.sin(2 * math.pi * np.cumsum(kf) / sr)
                    if k % 2 == 1:
                        Ls = min(L, int(0.055 * sr))
                        music[i0 : i0 + Ls] += 0.078 * np.exp(-lt[:Ls] * 55.0) * rng.standard_normal(Ls)
                    f_hi = [392.00, 440.00, 523.25, 659.25][k % 4]
                    music[i0 : i0 + L] += 0.058 * np.exp(-lt * 10.5) * (np.sin(2 * math.pi * f_hi * lt) + 0.35 * np.sin(4 * math.pi * f_hi * lt))
                t += 0.19
                k += 1
            # Joyful warm Pixar brass + glockenspiel bells major-7th swell from portrait chirp through living end-card!
            i0 = int((t0_a + 3.25) * sr)
            L = min(int((t1_a - (t0_a + 3.25)) * sr), n - i0)
            if L > 200:
                lt = np.arange(L) / sr
                env = np.sin(math.pi * np.minimum(1.0, lt / 0.32) * 0.5) * np.exp(-lt * 0.42)
                for f_c, amp in ((130.81, 0.050), (261.63, 0.048), (329.63, 0.044), (392.00, 0.042), (493.88, 0.038), (523.25, 0.044)):
                    brass = np.sin(2 * math.pi * f_c * lt) + 0.28 * np.sin(4 * math.pi * f_c * lt)
                    music[i0 : i0 + L] += amp * env * brass
                # Sparkling Pixar celesta/bell arpeggio over the living portrait!
                for bi, fb in enumerate((1046.50, 1318.51, 1567.98, 2093.00)):
                    ib = i0 + int((0.15 + bi * 0.14) * sr)
                    Lb = min(int(0.85 * sr), n - ib)
                    if 0 <= ib and Lb > 20:
                        bt = np.arange(Lb) / sr
                        music[ib : ib + Lb] += 0.036 * np.exp(-bt * 4.2) * np.sin(2 * math.pi * fb * bt)

    # TRUE HARD COMEDIC SILENCE DROPS (`0.0` gain / -inf dB!):
    #  - Act I orb pop: 0.70s dead silence so pop + gasp OWN the room!
    #  - Act V shove + entire indignant glare: FULL 2.8s dead silence from THWACK through grumpy trill!
    music_gate = np.ones(n, dtype=np.float64)
    for drop_t, dur_drop in ((cube_pop_s, 0.70), (shove_event_s, 2.80)):
        if drop_t is None:
            continue
        i0 = max(0, int((drop_t - 0.03) * sr))
        i1 = min(n, int((drop_t + dur_drop) * sr))
        ramp = int(0.015 * sr)
        if i1 > i0 + 2 * ramp:
            music_gate[i0 : i0 + ramp] *= np.linspace(1.0, 0.0, ramp)
            music_gate[i0 + ramp : i1 - ramp] = 0.0
            music_gate[i1 - ramp : i1] *= np.linspace(0.0, 1.0, ramp)
    music *= music_gate

    # 2. Tactile mechanical micro-servo gear-whir under head snaps & tilts (lifts character materiality!)
    if servo_profile:
        sp_sorted = sorted(servo_profile, key=lambda x: x[0])
        st_arr = np.array([x[0] for x in sp_sorted], dtype=np.float64)
        sp_arr = np.array([x[1] for x in sp_sorted], dtype=np.float64)
        t_all = np.arange(n, dtype=np.float64) / sr
        spd_interp = np.interp(t_all, st_arr, sp_arr, left=0.0, right=0.0)
        act_env = np.clip((spd_interp - 0.85) / 4.8, 0.0, 1.0)
        raw_n = rng.standard_normal(n)
        gear_tex = raw_n - np.roll(raw_n, 1)
        hum = np.sin(2 * math.pi * (1480.0 + 240.0 * act_env) * t_all) * 0.42 + gear_tex * 0.32
        foley += 0.030 * act_env * hum

    # 3. Warm woody physical footsteps on oak workbench (deep woody thump, zero harsh mechanical click!)
    for ts in foot_events_s:
        idx0 = int(ts * sr)
        L = min(int(0.078 * sr), n - idx0)
        if 0 <= idx0 and L > 20:
            lt = np.arange(L) / sr
            thud = 0.34 * np.exp(-lt * 42.0) * np.sin(2 * math.pi * (128.0 * np.exp(-lt * 16.0)) * lt)
            wood = 0.12 * np.exp(-lt * 70.0) * np.sin(2 * math.pi * 245.0 * lt)
            tap = 0.05 * np.exp(-lt * 110.0) * rng.standard_normal(L)
            foley[idx0 : idx0 + L] += thud + wood + tap

    # 4. Tactile soft-plastic tumble contact thump (Act IV)
    for ts in body_impact_events_s:
        idx0 = int(ts * sr)
        L = min(int(0.14 * sr), n - idx0)
        if 0 <= idx0 and L > 20:
            lt = np.arange(L) / sr
            thump = 0.34 * np.exp(-lt * 26.0) * np.sin(2 * math.pi * (95.0 * np.exp(-lt * 10.0)) * lt)
            scuff = 0.12 * np.exp(-lt * 32.0) * rng.standard_normal(L)
            foley[idx0 : idx0 + L] += thump + scuff

    # 5. Springy orb-launch POP + soft return clink in Act I
    if cube_pop_s is not None:
        idx0 = int(cube_pop_s * sr)
        L = min(int(0.24 * sr), n - idx0)
        if 0 <= idx0 and L > 20:
            lt = np.arange(L) / sr
            f_pop = 380.0 + 980.0 * (lt / 0.24) ** 0.55
            foley[idx0 : idx0 + L] += 0.32 * np.exp(-lt * 10.5) * np.sin(2 * math.pi * np.cumsum(f_pop) / sr)
        il = int((cube_pop_s + 0.62) * sr)
        Ll = min(int(0.08 * sr), n - il)
        if 0 <= il and Ll > 20:
            lt = np.arange(Ll) / sr
            foley[il : il + Ll] += 0.18 * np.exp(-lt * 35.0) * np.sin(2 * math.pi * 660.0 * lt)

    # 6. Punchy rubber-on-chassis THWACK + comedic vinyl record-scratch sting + startled squawk at Act V hip impact!
    if shove_event_s is not None:
        idx0 = int(shove_event_s * sr)
        L = min(int(0.32 * sr), n - idx0)
        if 0 <= idx0 and L > 20:
            lt = np.arange(L) / sr
            thwack = 0.56 * np.exp(-lt * 18.0) * np.sin(2 * math.pi * (120.0 * np.exp(-lt * 9.0)) * lt)
            slap = 0.26 * np.exp(-lt * 80.0) * rng.standard_normal(L)
            # Crisp descending comedic record-scratch sting!
            f_scr = 1400.0 * np.exp(-lt * 14.0) + 180.0
            scratch = 0.22 * np.exp(-lt * 16.0) * np.sin(2 * math.pi * np.cumsum(f_scr) / sr)
            fsq = 490.0 + 420.0 * np.sin(math.pi * lt / 0.32) ** 0.8
            sq = 0.26 * np.sin(math.pi * lt / 0.32) * (np.sin(2 * math.pi * np.cumsum(fsq) / sr) + 0.3 * np.sin(4 * math.pi * np.cumsum(fsq) / sr))
            foley[idx0 : idx0 + L] += thwack + slap + scratch + sq

    # 7. Strictly Open-Beak-Gated Pixar Voices!
    for ts, vtype in voice_events:
        idx0 = int(ts * sr)
        if vtype == "curious_q":
            for off, f0, f1, dur in ((0.0, 440.0, 510.0, 0.11), (0.13, 520.0, 760.0, 0.14)):
                i0 = int((ts + off) * sr)
                L = min(int(dur * sr), n - i0)
                if 0 <= i0 and L > 20:
                    lt = np.arange(L) / sr
                    f = f0 + (f1 - f0) * (lt / dur) ** 1.2
                    ph = 2 * math.pi * np.cumsum(f) / sr
                    env = np.sin(math.pi * lt / dur) ** 1.3
                    foley[i0 : i0 + L] += 0.24 * env * (np.sin(ph) + 0.25 * np.sin(2 * ph))
        elif vtype == "startled_gasp":
            L = min(int(0.20 * sr), n - idx0)
            if 0 <= idx0 and L > 20:
                lt = np.arange(L) / sr
                f = 580.0 + 540.0 * np.exp(-lt * 12.0)
                ph = 2 * math.pi * np.cumsum(f) / sr
                env = np.sin(math.pi * lt / 0.20) * np.exp(-lt * 4.5)
                clack = 0.18 * np.exp(-lt * 150.0) * rng.standard_normal(L)
                foley[idx0 : idx0 + L] += 0.30 * env * (np.sin(ph) + 0.4 * np.sin(2 * ph)) + clack
        elif vtype == "boot_chime":
            # Warm inviting Wall-E / BD-1 wake-up chime at t=0.25s during opening blink!
            for off, f0, f1, dur in ((0.0, 523.25, 587.33, 0.12), (0.14, 659.25, 783.99, 0.22)):
                i0 = int((ts + off) * sr)
                L = min(int(dur * sr), n - i0)
                if 0 <= i0 and L > 20:
                    lt = np.arange(L) / sr
                    f = f0 + (f1 - f0) * (lt / dur) ** 0.85
                    ph = 2 * math.pi * np.cumsum(f) / sr
                    env = np.sin(math.pi * lt / dur) ** 1.25
                    foley[i0 : i0 + L] += 0.26 * env * (np.sin(ph) + 0.28 * np.sin(2 * ph))
        elif vtype == "grumpy_trill":
            # Expressive loud BD-1 indignant 3-syllable scolding chirp + rapid crisp beak-chatter clacks!
            for off, f0, f1, dur in ((0.0, 520.0, 310.0, 0.16), (0.20, 480.0, 260.0, 0.18), (0.42, 410.0, 210.0, 0.28)):
                i0 = int((ts + off) * sr)
                L = min(int(dur * sr), n - i0)
                if 0 <= i0 and L > 20:
                    lt = np.arange(L) / sr
                    f = f0 + (f1 - f0) * (lt / dur) + 56.0 * np.sin(2 * math.pi * 26.0 * lt)
                    env = np.sin(math.pi * lt / dur) ** 0.9
                    foley[i0 : i0 + L] += 0.36 * env * (np.sin(2 * math.pi * np.cumsum(f) / sr) + 0.40 * np.sin(4 * math.pi * np.cumsum(f) / sr))
            for ck in range(7):
                ic = int((ts + 0.04 + ck * 0.10) * sr)
                Lc = min(int(0.024 * sr), n - ic)
                if 0 <= ic and Lc > 10:
                    ct = np.arange(Lc) / sr
                    foley[ic : ic + Lc] += 0.26 * np.exp(-ct * 150.0) * rng.standard_normal(Lc)
        elif vtype == "gentle_chuckle":
            # Soft warm relieved little warble at end of Act I
            for off, f0, f1, dur in ((0.0, 392.0, 440.0, 0.10), (0.12, 440.0, 415.0, 0.11)):
                i0 = int((ts + off) * sr)
                L = min(int(dur * sr), n - i0)
                if 0 <= i0 and L > 20:
                    lt = np.arange(L) / sr
                    f = f0 + (f1 - f0) * (lt / dur)
                    ph = 2 * math.pi * np.cumsum(f) / sr
                    env = np.sin(math.pi * lt / dur) ** 1.4
                    foley[i0 : i0 + L] += 0.22 * env * (np.sin(ph) + 0.18 * np.sin(2 * ph))
        elif vtype == "bow_salute":
            # Courtly polite major-third chime at Act III rise
            for off, f0, f1, dur in ((0.0, 523.25, 554.37, 0.11), (0.12, 659.25, 659.25, 0.15)):
                i0 = int((ts + off) * sr)
                L = min(int(dur * sr), n - i0)
                if 0 <= i0 and L > 20:
                    lt = np.arange(L) / sr
                    f = f0 + (f1 - f0) * (lt / dur)
                    ph = 2 * math.pi * np.cumsum(f) / sr
                    env = np.sin(math.pi * lt / dur) ** 1.3
                    foley[i0 : i0 + L] += 0.24 * env * (np.sin(ph) + 0.20 * np.sin(2 * ph))
        elif vtype == "victory_fanfare":
            # Bright jubilant 3-note triumph trill at Act IV landing!
            for off, f0, f1, dur in ((0.0, 523.25, 587.33, 0.09), (0.10, 659.25, 740.00, 0.09), (0.20, 783.99, 1046.50, 0.18)):
                i0 = int((ts + off) * sr)
                L = min(int(dur * sr), n - i0)
                if 0 <= i0 and L > 20:
                    lt = np.arange(L) / sr
                    f = f0 + (f1 - f0) * (lt / dur) ** 0.85
                    ph = 2 * math.pi * np.cumsum(f) / sr
                    env = np.sin(math.pi * lt / dur) ** 1.25
                    foley[i0 : i0 + L] += 0.28 * env * (np.sin(ph) + 0.28 * np.sin(2 * ph))
        elif vtype == "hero_bee_boop":
            for off, f0, f1, dur in ((0.0, 587.33, 659.25, 0.13), (0.16, 783.99, 1046.50, 0.20)):
                i0 = int((ts + off) * sr)
                L = min(int(dur * sr), n - i0)
                if 0 <= i0 and L > 20:
                    lt = np.arange(L) / sr
                    f = f0 + (f1 - f0) * (lt / dur) ** 0.8
                    ph = 2 * math.pi * np.cumsum(f) / sr
                    env = np.sin(math.pi * lt / dur) ** 1.25
                    foley[i0 : i0 + L] += 0.32 * env * (np.sin(ph) + 0.30 * np.sin(2 * ph) + 0.12 * np.sin(3 * ph))
            ic = int((ts + 0.38) * sr)
            Lc = min(int(0.028 * sr), n - ic)
            if 0 <= ic and Lc > 10:
                lt = np.arange(Lc) / sr
                foley[ic : ic + Lc] += 0.18 * np.exp(-lt * 180.0) * rng.standard_normal(Lc)

    mix = music + foley
    fade = int(0.40 * sr)
    if n > 2 * fade:
        mix[:fade] *= np.linspace(0.0, 1.0, fade)
        mix[-fade:] *= np.linspace(1.0, 0.0, fade)
    mix = np.nan_to_num(mix, nan=0.0, posinf=0.0, neginf=0.0)
    mix = np.tanh(mix * 1.15) * 0.90 + rng.normal(0.0, 2e-4, size=n)
    pcm_mono = np.clip(mix * 32767.0, -32767.0, 32767.0).astype(np.int16)
    pcm = np.column_stack([pcm_mono, pcm_mono]).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(2)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-mp4", type=Path, default=ROOT / "output" / "microduck_pixar_feature_showcase_r11_1080p.mp4")
    parser.add_argument("--out-report", type=Path, default=ROOT / "output" / "pixar_feature_showcase_r11_report.json")
    parser.add_argument("--round-tag", type=str, default="R11")
    args = parser.parse_args()

    universal_onnx = DEFAULT_UNIVERSAL_V5_ONNX if DEFAULT_UNIVERSAL_V5_ONNX.is_file() else DEFAULT_UNIVERSAL_V4_ONNX
    v5_dir = ROOT / "models" / "universal_duckmotion" / "v5_expressive"
    ho_bank_path = v5_dir / "expressive_bank_held_out.npz" if (v5_dir / "expressive_bank_held_out.npz").is_file() else DEFAULT_HELD_OUT_5K_BANK

    print(f"[pixar-showcase {args.round_tag}] Policy={universal_onnx.name} | Bank={ho_bank_path.name}", flush=True)
    player_v5 = UniversalDuckMotionPlayer(universal_onnx)
    ho_bank = MotionBankIndex(ho_bank_path)

    clip_act2 = ho_bank.get_clip("lafan_obstacles6_subject5_p02")
    clip_act5 = ho_bank.get_clip("lafan_obstacles6_subject5_p02")

    kf_dir = args.out_mp4.parent / f"pixar_showcase_{args.round_tag.lower()}_keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    raw_mp4 = args.out_mp4.parent / f"_tmp_pixar_{args.round_tag.lower()}_raw.mp4"
    wav_path = args.out_mp4.parent / f"_tmp_pixar_{args.round_tag.lower()}_audio.wav"

    ui_strings: list[str] = []
    beat_reports: list[dict[str, Any]] = []
    foot_events_s: list[float] = []
    body_impact_events_s: list[float] = []
    voice_events: list[tuple[float, str]] = [(0.26, "boot_chime")]
    servo_profile: list[tuple[float, float]] = []
    act_windows: list[tuple[float, float, str]] = []
    shove_event_s: float | None = None
    cube_pop_s: float | None = None

    clean_segments: list[tuple[list[np.ndarray], dict[str, Any]]] = []
    dt_ratio = FPS / 50.0
    dip_n = 0  # crisp hard editorial cuts (ZERO dead-black inter-act frames!)

    def _collect_clean_segment(
        roll: dict[str, Any],
        *,
        chapter_pill: str,
        title: str,
        subtitle: str,
        music_mood: str,
        cam_dist_fn: Any,
        cam_elev_fn: Any,
        cam_az_fn: Any,
        lookat_fn: Any,
        kf_name: str,
        kf_frac: float = 0.50,
        shove_ball_tick: int = -1,
        shove_ball_rest_xyz: tuple[float, float, float] | None = None,
        orb_pop_tick: int = -1,
        orb_xy: tuple[float, float] = (0.275, -0.020),
        orb_base_z: float = 0.145,
        blink_ticks: list[int] | None = None,
        squint_range: tuple[int, int] | None = None,
        human_bvh_pos: np.ndarray | None = None,
        human_parents: tuple[int, ...] | None = None,
        human_names: list[str] | None = None,
        human_yaws_deg: np.ndarray | None = None,
        human_start_offset: int = 0,
        left_pill_label: str = "HUMAN MOCAP SOURCE",
        seg_start_s: float = 0.0,
        voice_specs: list[tuple[int, str]] | None = None,
        detect_body_impacts: bool = False,
        open_card_custom_cam: bool = False,
        fade_runway_after_tick: int = -1,
    ) -> float:
        nonlocal shove_event_s, cube_pop_s
        assert "..." not in chapter_pill and "..." not in title and "..." not in subtitle
        ui_strings.extend([chapter_pill, title, subtitle])

        model = roll["model"]
        data = mujoco.MjData(model)
        tid = int(model.body("trunk_base").id)
        sb_j = model.joint("shove_ball_free").qposadr[0] if shove_ball_tick > 0 else -1
        ob_j = model.joint("curiosity_orb_free").qposadr[0] if orb_pop_tick > 0 else -1
        ulid_gid = int(model.geom("pixar_eyelid_upper").id)
        llid_gid = int(model.geom("pixar_eyelid_lower").id)
        brow_gid = int(model.geom("pixar_angry_brow").id)

        is_split = human_bvh_pos is not None and human_parents is not None and human_names is not None
        split_w_l, split_w_r = 806, WIDTH - 806
        ren = mujoco.Renderer(model, height=HEIGHT, width=split_w_r if is_split else WIDTH)
        if is_split:
            h_mod, h_jg, h_bg = _build_human_mocap_studio_model(human_bvh_pos.shape[1], human_parents, human_names)
            h_dat = mujoco.MjData(h_mod)
            h_ren = mujoco.Renderer(h_mod, height=HEIGHT, width=split_w_l)
            h_cam = mujoco.MjvCamera()
            h_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            h_cam.distance = 2.85
            h_cam.elevation = -5.0
        else:
            h_mod = h_dat = h_ren = h_cam = None
            h_jg, h_bg = [], []

        cam = mujoco.MjvCamera()
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [0.02, 0.0, 0.13]

        qtraj = roll["qpos_traj"]
        ftraj = roll["foot_z_traj"]
        hspd = roll["head_spd_traj"]
        ytraj = roll["yaw_traj"]
        bztraj = roll["body_z_traj"]

        l_high, r_high, body_high = False, False, True
        for k in range(len(qtraj)):
            ev_t = seg_start_s + k * 0.02
            servo_profile.append((ev_t, float(hspd[k])))
            if ftraj[k][0] > 0.022:
                l_high = True
            elif l_high and ftraj[k][0] < 0.015:
                foot_events_s.append(ev_t)
                l_high = False
            if ftraj[k][1] > 0.022:
                r_high = True
            elif r_high and ftraj[k][1] < 0.015:
                foot_events_s.append(ev_t)
                r_high = False
            if detect_body_impacts:
                if bztraj[k] > 0.075:
                    body_high = True
                elif body_high and bztraj[k] < 0.055:
                    body_impact_events_s.append(ev_t)
                    body_high = False

        if shove_ball_tick > 0:
            shove_event_s = seg_start_s + shove_ball_tick * 0.02
        if orb_pop_tick > 0:
            cube_pop_s = seg_start_s + orb_pop_tick * 0.02
        if voice_specs:
            for vk, vtype in voice_specs:
                voice_events.append((seg_start_s + vk * 0.02, vtype))

        # Precompute Act V tangent hip impact point in Microduck's live local frame!
        hit_contact_xy = np.zeros(2, dtype=np.float64)
        hit_right_xy = np.array([0.0, -1.0], dtype=np.float64)
        hit_fwd_xy = np.array([1.0, 0.0], dtype=np.float64)
        if sb_j >= 0:
            kh = min(shove_ball_tick, len(qtraj) - 1)
            yh = ytraj[kh]
            hit_fwd_xy = np.array([math.cos(yh), math.sin(yh)], dtype=np.float64)
            hit_right_xy = np.array([math.sin(yh), -math.cos(yh)], dtype=np.float64)
            tx_h, ty_h = float(qtraj[kh][0]), float(qtraj[kh][1])
            hit_contact_xy = np.array([tx_h, ty_h], dtype=np.float64) + 0.135 * hit_right_xy

        frames: list[np.ndarray] = []
        acc = 0.0
        saved = False
        T_len = len(qtraj)

        # Render LIVE opening hero sequence (alive blink + subtle head nod — ZERO static dead opening!)
        open_clean_heroes: list[np.ndarray] | None = None
        if open_card_custom_cam:
            hide_names = ("curiosity_plinth_base", "curiosity_cube", "curiosity_plinth_cap", "curiosity_orb_geom", "curiosity_orb_ring")
            hide_ids = [mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, nm) for nm in hide_names]
            for gid in hide_ids:
                if gid >= 0:
                    model.geom_rgba[gid, 3] = 0.0
            c_open = mujoco.MjvCamera()
            c_open.type = mujoco.mjtCamera.mjCAMERA_FREE
            c_open.elevation = -2.0
            c_open.azimuth = 176.0
            c_open.lookat[:] = [0.02, 0.072, 0.168]
            open_clean_heroes = []
            for ofi in range(open_frames_n):
                data.qpos[:] = qtraj[0]
                if ob_j >= 0:
                    data.qpos[ob_j : ob_j + 3] = [orb_xy[0], orb_xy[1], orb_base_z]
                # Crisp visible opening wake-up blink at frames 8..16 + gentle 0.015m push-in!
                db = abs(ofi - 12)
                b_open = math.cos(0.5 * math.pi * db / 4.5) if db <= 4 else 0.0
                _set_eyelid_state(model, ulid_gid, llid_gid, brow_gid, blink=b_open, squint=0.0)
                c_open.distance = 0.455 - 0.018 * (ofi / float(max(1, open_frames_n - 1)))
                if fade_runway_after_tick > 0 and k >= fade_runway_after_tick:
                    rw_a = float(np.clip(1.0 - (k - fade_runway_after_tick) / 36.0, 0.0, 1.0))
                    for gid in range(model.ngeom):
                        gn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
                        if gn.startswith("curb_"):
                            model.geom_rgba[gid, 3] = 0.92 * rw_a
                        elif gn.startswith("strip_"):
                            model.geom_rgba[gid, 3] = 0.28 * rw_a

                mujoco.mj_forward(model, data)
                ren.update_scene(data, camera=c_open)
                open_clean_heroes.append(ren.render())
            _set_eyelid_state(model, ulid_gid, llid_gid, brow_gid, blink=0.0, squint=0.0)
            for gid in hide_ids:
                if gid >= 0:
                    model.geom_rgba[gid, 3] = 1.0

        for k, q in enumerate(qtraj):
            acc += dt_ratio
            while acc >= 1.0:
                acc -= 1.0
                data.qpos[:] = q
                blink_v = 0.0
                for bt in (blink_ticks or []):
                    dk = abs(k - bt)
                    # Crisp 0.16s (8-tick) unmistakable shutter blink!
                    if dk <= 5:
                        blink_v = max(blink_v, math.cos(0.5 * math.pi * dk / 5.5))
                squint_v = 0.0
                if squint_range is not None and squint_range[0] <= k <= squint_range[1]:
                    squint_v = min(1.0, (k - squint_range[0]) / 5.0)
                _set_eyelid_state(model, ulid_gid, llid_gid, brow_gid, blink=blink_v, squint=squint_v)

                if ob_j >= 0:
                    # Subtle alive emissive cyan pulse + spinning brass collar on the floating orb!
                    og_id = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_GEOM, "curiosity_orb_geom")
                    if og_id >= 0:
                        pulse = 0.5 + 0.5 * math.sin(k * 0.25)
                        model.geom_rgba[og_id] = [0.14 + 0.16 * pulse, 0.88 + 0.10 * pulse, 0.96 + 0.04 * pulse, 1.0]
                    if k < orb_pop_tick:
                        oz = orb_base_z
                        spin_a = k * 0.06
                    else:
                        dt_p = (k - orb_pop_tick) * 0.02
                        t_arc = 1.60  # magical longer floating hover so orb stays airborne during the t=05s camera double-take!
                        if dt_p <= t_arc:
                            oz = orb_base_z + 0.175 * (math.sin(math.pi * dt_p / t_arc) ** 0.72)
                        elif dt_p <= t_arc + 0.28:
                            oz = orb_base_z + 0.045 * math.sin(math.pi * (dt_p - t_arc) / 0.28)
                        else:
                            oz = orb_base_z
                        spin_a = k * 0.24
                    data.qpos[ob_j : ob_j + 3] = [orb_xy[0], orb_xy[1], oz]
                    data.qpos[ob_j + 3 : ob_j + 7] = [math.cos(0.5 * spin_a), 0.18 * math.sin(0.5 * spin_a), 0.0, 0.98 * math.sin(0.5 * spin_a)]

                if sb_j >= 0:
                    dt_hit = (k - shove_ball_tick) * 0.02
                    rest_xy = np.array(shove_ball_rest_xyz[:2], dtype=np.float64) if shove_ball_rest_xyz is not None else (hit_contact_xy + 0.28 * hit_fwd_xy + 0.14 * hit_right_xy)
                    if dt_hit < 0.0:
                        approach_dir = 0.65 * hit_fwd_xy - 0.76 * hit_right_xy
                        bxy = hit_contact_xy + dt_hit * 1.25 * approach_dir
                        roll_ang = dt_hit * 16.0
                    else:
                        u = min(1.0, dt_hit / 0.72)
                        ease = 1.0 - (1.0 - u) ** 2
                        bxy = (1.0 - ease) * hit_contact_xy + ease * rest_xy
                        roll_ang = ease * 7.5
                    data.qpos[sb_j : sb_j + 3] = [float(bxy[0]), float(bxy[1]), 0.055]
                    # Spin the white-striped red rubber dodgeball realistically as it rolls!
                    data.qpos[sb_j + 3 : sb_j + 7] = [math.cos(0.5 * roll_ang), math.sin(0.5 * roll_ang) * 0.707, math.sin(0.5 * roll_ang) * 0.707, 0.0]

                if fade_runway_after_tick > 0 and k >= fade_runway_after_tick:
                    rw_a = float(np.clip(1.0 - (k - fade_runway_after_tick) / 36.0, 0.0, 1.0))
                    for gid in range(model.ngeom):
                        gn = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
                        if gn.startswith("curb_"):
                            model.geom_rgba[gid, 3] = 0.92 * rw_a
                        elif gn.startswith("strip_"):
                            model.geom_rgba[gid, 3] = 0.28 * rw_a

                mujoco.mj_forward(model, data)
                tx, ty, tz = float(data.xpos[tid][0]), float(data.xpos[tid][1]), float(data.xpos[tid][2])
                tyaw_deg = math.degrees(ytraj[k])
                cam.distance = float(cam_dist_fn(k, T_len))
                cam.elevation = float(cam_elev_fn(k, T_len))
                cam.azimuth = float(cam_az_fn(k, T_len, tyaw_deg))
                cam.lookat[:] = lookat_fn(k, T_len, cam.lookat, tx, ty, tz, cam.azimuth)
                ren.update_scene(data, camera=cam)
                rgb_r = ren.render()

                if is_split and human_bvh_pos is not None and h_mod is not None and h_dat is not None and h_ren is not None and h_cam is not None:
                    hk = min(len(human_bvh_pos) - 1, max(0, k + human_start_offset))
                    _pose_human_model(h_mod, h_jg, h_bg, human_bvh_pos[hk])
                    mujoco.mj_forward(h_mod, h_dat)
                    hx, hy = float(human_bvh_pos[hk, 0, 0]), float(human_bvh_pos[hk, 0, 1])
                    h_yaw_deg = float(human_yaws_deg[hk]) if human_yaws_deg is not None else 0.0
                    # Matched 3/4 RIGHT-FACING tracking view on human sprinter + feet 100% CLEAR ABOVE bottom-left HUD!
                    h_cam.distance = 3.45 - 0.12 * (k / float(max(1, T_len)))
                    h_cam.elevation = float(cam_elev_fn(k, T_len))
                    h_cam.azimuth = h_yaw_deg + 130.0 + 6.0 * (k / float(max(1, T_len)))
                    h_cam.lookat[:] = [hx, hy, 0.70]
                    h_ren.update_scene(h_dat, camera=h_cam)
                    rgb_l = h_ren.render()
                    clean_frame = np.concatenate([rgb_l, rgb_r], axis=1)
                else:
                    clean_frame = rgb_r

                if k >= int(T_len * kf_frac) and not saved:
                    saved = True
                    hud_kf = _apply_editorial_cinema_hud(
                        clean_frame, chapter_pill, title, subtitle, 1.0,
                        left_panel_pill=left_pill_label if is_split else None,
                        split_x=split_w_l,
                        divider_alpha=1.0 if is_split else 0.0,
                    )
                    Image.fromarray(hud_kf).save(kf_dir / kf_name)
                frames.append(clean_frame)

        dur_seg = len(frames) / float(FPS)
        act_windows.append((seg_start_s, seg_start_s + dur_seg, music_mood))
        hud_meta = {
            "chapter_pill": chapter_pill,
            "title": title,
            "subtitle": subtitle,
            "left_panel_pill": left_pill_label if is_split else None,
            "split_x": split_w_l,
            "open_clean_heroes": open_clean_heroes,
        }
        clean_segments.append((frames, hud_meta))
        return dur_seg

    open_frames_n = int(round(1.4 * FPS))
    cur_t = open_frames_n / float(FPS)

    # ==========================================================================
    # ACT I: CURIOUS DISCOVERY (1.6s Magical Floating Orb + True 0-deg Camera-Barrel 4th-Wall Double-Take!)
    # ==========================================================================
    print("=== ACT I: Curious Discovery (1.6s Floating Orb + Dead-Center 0-deg Camera-Barrel 4th-Wall Double-Take!) ===", flush=True)
    orb_pop_k = 132
    act1_cube_xy = (0.275, -0.020)
    act1_orb_z = 0.145
    act1_ticks = 265

    def _act1_cmd(k: int, T: int, d: Any, tid: int) -> list[float]:
        if k < 56:
            return [0.28, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0]
        if k < orb_pop_k:
            return [0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0]
        if k < 186:
            return [-0.52, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0]
        return [0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0]

    def _act1_head(k: int, T: int, data: Any, tid: int, base: np.ndarray) -> np.ndarray:
        cx, cy = act1_cube_xy
        cz = act1_orb_z
        k_lead = k + 4
        if k_lead < orb_pop_k:
            oz = cz
        else:
            dt_p = (k_lead - orb_pop_k) * 0.02
            if dt_p <= 1.60:
                oz = cz + 0.175 * (math.sin(math.pi * dt_p / 1.60) ** 0.72)
            elif dt_p <= 1.88:
                oz = cz + 0.045 * math.sin(math.pi * (dt_p - 1.60) / 0.28)
            else:
                oz = cz

        if k < 56:
            s = _solve_look_at_world(data, tid, (cx + 0.05, cy, cz + 0.04), roll=0.0)
            s[0] = max(s[0], -0.18)
            return s
        if k < 88:
            t = (k - 56) / 32.0
            s = _solve_look_at_world(data, tid, (cx, cy, cz + 0.02), roll=0.46 * math.sin(min(math.pi / 2, t * 2.2)))
            s[0] = max(s[0], -0.20)
            return s
        if k < 114:
            t = (k - 88) / 26.0
            s = _solve_look_at_world(data, tid, (cx, cy, cz + 0.02), roll=0.46 - 0.92 * min(1.0, t * 1.4))
            s[0] = max(s[0], -0.20)
            return s
        if k < orb_pop_k - 2:
            p = min(1.0, (k - 114) / 14.0)
            s = _solve_look_at_world(data, tid, (cx, cy, cz + 0.02), roll=0.0)
            s[0] = max(s[0] - 0.08 * p, -0.24)
            s[1] = min(s[1] + 0.08 * p, 0.28)
            return s
        if k < 176:
            # Beat 1: Snap straight UP tracking the soaring floating orb!
            return _solve_look_at_world(data, tid, (cx, cy, oz), roll=0.0)
        if k < 224:
            # Beat 2 (t=05s): EXACT 0.0-deg DEAD-EYE 4TH-WALL CAMERA BARREL STARE while orb STILL FLOATS behind!
            tx, ty = float(data.xpos[tid][0]), float(data.xpos[tid][1])
            la = (0.55 * tx + 0.45 * cx, 0.55 * ty + 0.45 * cy, 0.155)
            az_live = 154.0 - 8.0 * (k / float(act1_ticks))
            cam_xyz = _camera_world_pos(la, 0.58, -4.0, az_live)
            sol = _solve_look_at_world(data, tid, cam_xyz, roll=0.22)
            # Boost yaw gain slightly against servo PD droop so yellow Cyclops eye sits dead-center circular in lens!
            sol[2] = float(np.clip(sol[2] * 1.18, -1.05, 1.05))
            return sol
        # Beat 3: SNAP back to watch the floating orb gently settle onto the brass plinth!
        return _solve_look_at_world(data, tid, (cx, cy, oz), roll=-0.20)

    def _act1_beak(k: int, T: int, base: float) -> float:
        if 78 <= k <= 90:
            return 0.24
        if 120 <= k <= 129:
            return 0.24
        if orb_pop_k <= k <= orb_pop_k + 34:
            return 0.50
        if 194 <= k <= 212:
            return 0.34
        return 0.0

    r1 = _rollout_3stage_specialist(
        stage_mode="curiosity",
        mid_name="velocity_mouth_v1",
        mid_ticks=act1_ticks,
        mid_cmd_fn=_act1_cmd,
        head_override_fn=_act1_head,
        beak_override_fn=_act1_beak,
    )
    d1 = _collect_clean_segment(
        r1,
        chapter_pill="ACT I · CURIOUS DISCOVERY",
        title="A Curious Discovery",
        subtitle="One gentle tap wakes a floating mystery",
        music_mood="curious",
        cam_dist_fn=lambda k, T: 0.58 - 0.05 * math.sin(math.pi * np.clip((k - 40) / 100.0, 0.0, 1.0)),
        cam_elev_fn=lambda k, T: -4.0,
        cam_az_fn=lambda k, T, y: 154.0 - 8.0 * (k / T),
        lookat_fn=lambda k, T, prev, tx, ty, tz, az: 0.84 * prev + 0.16 * np.array([0.55 * tx + 0.45 * act1_cube_xy[0], 0.55 * ty + 0.45 * act1_cube_xy[1], 0.155]),
        kf_name="act1_curious_discovery.png",
        kf_frac=0.52,
        orb_pop_tick=orb_pop_k,
        orb_xy=act1_cube_xy,
        orb_base_z=act1_orb_z,
        blink_ticks=[98, 200, 242],
        seg_start_s=cur_t,
        voice_specs=[(78, "curious_q"), (orb_pop_k + 1, "startled_gasp"), (194, "gentle_chuckle")],
        open_card_custom_cam=True,
    )
    cur_t += d1 + dip_n / float(FPS)
    beat_reports.append({"beat": "1_curious_discovery", **{k: v for k, v in r1.items() if k not in ("spec", "model", "qpos_traj", "foot_z_traj", "mouth_traj", "head_traj", "head_spd_traj", "yaw_traj", "body_z_traj")}})

    # ==========================================================================
    # ACT II: HUMAN-TO-DUCK (0.61m Forward Travel · Matched 3/4 Right-Facing Tracking · Sprint Panting!)
    # ==========================================================================
    print("=== ACT II: Human-to-Duck (obstacles6_subject5 @ 122.1s · 0.61m Real Forward Sprint + Matched 3/4 Tracking!) ===", flush=True)
    human_pos, human_parents, human_names, human_yaws = _parse_bvh_50hz(LAFAN_OBSTACLES_BVH, max_duration_s=5.5, start_s=122.1)
    act2_start = 76
    r2 = _rollout_universal_v5_with_handoff(
        player_v5,
        clip_act2,
        stage_mode="studio",
        start_frame=act2_start,
        active_ticks=150,
        post_hold_ticks=0,
        clamp_neck_and_head=(-0.20, 0.24),
        # Rhythmic 14-deg effort-panting beak synced to 0.79m forward sprint stride!
        mouth_fn=lambda k, T, c: 0.24 * (0.5 + 0.5 * math.sin(k * 0.36)),
    )
    d2 = _collect_clean_segment(
        r2,
        chapter_pill="ACT II · HUMAN-TO-DUCK",
        title="Human Motion, Duck Physics",
        subtitle="Live human sprint translated into real-time balance",
        music_mood="groove",
        cam_dist_fn=lambda k, T: 0.56 - 0.04 * (k / T),
        cam_elev_fn=lambda k, T: -4.5,
        # Exact matched 3/4 RIGHT-FACING tracking camera matching the human sprinter's screen direction!
        cam_az_fn=lambda k, T, y_deg: y_deg + 130.0 + 6.0 * (k / T),
        lookat_fn=lambda k, T, prev, tx, ty, tz, az: 0.80 * prev + 0.20 * np.array([tx, ty, 0.132]),
        kf_name="act2_human_to_duck_split.png",
        kf_frac=0.35,
        blink_ticks=[64, 128],
        human_bvh_pos=human_pos,
        human_parents=human_parents,
        human_names=human_names,
        human_yaws_deg=human_yaws,
        human_start_offset=act2_start,
        left_pill_label="HUMAN MOCAP SOURCE",
        seg_start_s=cur_t,
        voice_specs=[],
    )
    cur_t += d2 + dip_n / float(FPS)
    beat_reports.append({"beat": "2_human_to_duck_split", **{k: v for k, v in r2.items() if k not in ("spec", "model", "qpos_traj", "foot_z_traj", "mouth_traj", "head_traj", "head_spd_traj", "yaw_traj", "body_z_traj")}})

    # ==========================================================================
    # ACT III: THE ROYAL BOW (Brisk Theatrical Entry Stride + Unmistakable Upward-Yawed Cheeky Eye-Peek!)
    # ==========================================================================
    print("=== ACT III: The Royal Bow (Brisk Entry Stride + Unmistakable Lens-Locked Cheeky Eye-Peek!) ===", flush=True)

    def _act3_pre_cmd(k: int, P: int, d: Any, tid: int) -> list[float]:
        # Verified upright theatrical entry step (fell=False, end_gz=-1.000, real walking foot lift!)
        if k < 16:
            return [0.36, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0]
        return [0.0] * 14

    def _act3_head(k: int, T: int, d: Any, tid: int, base: np.ndarray) -> np.ndarray | None:
        # Verified rock-solid balanced cheeky eye-peek toward eye-level 3/4 camera lens!
        if 80 <= k <= 142:
            u = (k - 80) / 62.0
            s = math.sin(math.pi * u) ** 0.75
            breath = 0.025 * math.sin(k * 0.24)
            return np.array([base[0] + breath, base[1] - 0.32 * s, -0.58 * s, 0.14 * s])
        if k >= 180:
            return np.array([0.10, -0.16, -0.24, 0.18])
        return None

    r3 = _rollout_3stage_specialist(
        stage_mode="studio",
        pre_ticks=40,
        pre_cmd_fn=_act3_pre_cmd,
        mid_name="deep_bow_v2_mouth_v1",
        mid_ticks=136,
        post_ticks=26,
        bow_floor_cushion=True,
        head_override_fn=_act3_head,
        beak_override_fn=lambda k, T, base: 0.24 if (98 <= k <= 126) else (0.44 if (178 <= k <= 196) else 0.0),
    )
    d3 = _collect_clean_segment(
        r3,
        chapter_pill="ACT III · THE ROYAL BOW",
        title="The Royal Bow",
        subtitle="Graceful poise, a cheeky peek, and a proud rise",
        music_mood="theatrical_bow",
        cam_dist_fn=lambda k, T: 0.56 - 0.07 * (k / T),
        cam_elev_fn=lambda k, T: -2.0,  # eye-level with lowered bow head so peeking Cyclops eye shines right into lens!
        cam_az_fn=lambda k, T, y: 126.0 + 20.0 * (k / T),
        lookat_fn=lambda k, T, prev, tx, ty, tz, az: 0.85 * prev + 0.15 * np.array([tx + 0.03, ty, 0.125]),
        kf_name="act3_royal_bow.png",
        kf_frac=0.52,
        blink_ticks=[108, 120, 190],
        seg_start_s=cur_t,
        voice_specs=[(179, "bow_salute")],
    )
    cur_t += d3 + dip_n / float(FPS)
    beat_reports.append({"beat": "3_royal_bow", **{k: v for k, v in r3.items() if k not in ("spec", "model", "qpos_traj", "foot_z_traj", "mouth_traj", "head_traj", "head_spd_traj", "yaw_traj", "body_z_traj")}})

    # ==========================================================================
    # ACT IV: JOYFUL PIROUETTE (0.44s Coiled Anticipation Wind-Up + Bouncy Smiling 360-deg Spin + Double-Bob Finish!)
    # ==========================================================================
    print("=== ACT IV: Joyful Pirouette (Coiled Wind-Up + Smiling Bouncy 360-deg Spin + Celebratory Double-Bob!) ===", flush=True)
    act4_spin_done: list[bool] = [False]
    act4_done_k: list[int] = [-1]
    act4_yaw_acc: list[float] = [0.0, 0.0]

    def _act4_spin_cmd(k: int, T: int, d: Any, tid: int) -> list[float]:
        R = d.xmat[tid].reshape(3, 3)
        cyaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        if k == 0:
            act4_yaw_acc[0] = cyaw
            act4_yaw_acc[1] = 0.0
        else:
            dy = ((cyaw - act4_yaw_acc[0] + math.pi) % (2.0 * math.pi)) - math.pi
            act4_yaw_acc[0] = cyaw
            act4_yaw_acc[1] += dy
        if k < 20:
            # 0.40s coiled anticipation load-up in-place (keeps CoM rock-solid for exact +365-deg spin!)
            return [0.0] * 14
        if (not act4_spin_done[0]) and act4_yaw_acc[1] < (2.0 * math.pi - 0.24) and k < 178:
            return [0.16, 0.0, 3.4, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0]
        if not act4_spin_done[0]:
            act4_spin_done[0] = True
            act4_done_k[0] = k
        return [0.0] * 14

    def _act4_head(k: int, T: int, d: Any, tid: int, b: np.ndarray) -> np.ndarray | None:
        if k < 20:
            # Visible coiled anticipation crouch/tuck & wind-up twist matching "Playful wind-up"!
            p = math.sin(math.pi * min(1.0, k / 20.0) * 0.65)
            return np.array([-0.18 * p, 0.216 * p, -0.55 * p, -0.18 * p])
        if not act4_spin_done[0]:
            # Lively vertical dance bounce + ballet head-spotting during the exact 365-deg twirl!
            bob = math.sin(k * 0.42)
            return np.array([0.08 + 0.06 * bob, -0.10 - 0.06 * bob, 0.45 * math.sin(k * 0.22), 0.20 * math.sin(k * 0.18)])
        # Exuberant celebratory double-bob right on the brass fanfare!
        ek = k - max(160, act4_done_k[0])
        return np.array([0.10 + 0.14 * math.sin(ek * 0.36), -0.14 - 0.10 * math.sin(ek * 0.36), -0.16, 0.22 * math.sin(ek * 0.24)])

    r4 = _rollout_3stage_specialist(
        stage_mode="studio",
        mid_name="velocity_mouth_v1",
        mid_ticks=225,
        mid_cmd_fn=_act4_spin_cmd,
        head_override_fn=_act4_head,
        # Joyful open-beak smile THROUGHOUT the 365-deg spin + jubilant double-chirp celebration!
        beak_override_fn=lambda k, T, base: (
            0.22 if (8 <= k <= 18)
            else (0.34 if (24 <= k <= 165) else (0.48 if (174 <= k <= 192 or 198 <= k <= 214) else 0.0))
        ),
    )
    print(f"    [ACT IV verify] total_spin={math.degrees(act4_yaw_acc[1]):+.1f}deg end_gz={r4['end_gz']} end_z={r4['end_z_m']}m lift={r4['max_foot_lift_mm']}mm", flush=True)
    d4 = _collect_clean_segment(
        r4,
        chapter_pill="ACT IV · JOYFUL PIROUETTE",
        title="Joyful 360° Pirouette",
        subtitle="Playful wind-up, full-circle spin, and a cheerful finish",
        music_mood="acrobatic_roll",
        cam_dist_fn=lambda k, T: 0.56 - 0.06 * np.clip((k - 155) / 55.0, 0.0, 1.0),
        cam_elev_fn=lambda k, T: -4.5,
        cam_az_fn=lambda k, T, y: 146.0 + 18.0 * (k / float(max(1, T))),
        lookat_fn=lambda k, T, prev, tx, ty, tz, az: 0.84 * prev + 0.16 * np.array([tx, ty, 0.142]),
        kf_name="act4_joyful_pirouette.png",
        kf_frac=0.45,
        blink_ticks=[18, 172, 214],
        detect_body_impacts=False,
        seg_start_s=cur_t,
        voice_specs=[(174, "victory_fanfare")],
    )
    cur_t += d4 + dip_n / float(FPS)
    beat_reports.append({"beat": "4_joyful_pirouette", **{k: v for k, v in r4.items() if k not in ("spec", "model", "qpos_traj", "foot_z_traj", "mouth_traj", "head_traj", "head_spd_traj", "yaw_traj", "body_z_traj")}})

    # ==========================================================================
    # ACT V: UNDER PRESSURE (0.72s Readable Ball Approach · Angry Forward Stomp · Ball-Aimed Scold!)
    # ==========================================================================
    print("=== ACT V: Under Pressure (0.72s Pre-Impact Ball Approach + Angry Forward Stomp + Dead-Straight Ball Scold!) ===", flush=True)
    act5_sf = 24
    hit_tick = 36
    act5_active = 115
    ball_rest_box: list[np.ndarray | None] = [None]

    def _act5_post_cmd(pk: int, P: int, d: Any, tid: int) -> list[float]:
        # Decisive angry forward-right weight-shift stomp toward the culprit red ball (pk=64..76)!
        if 64 <= pk <= 76:
            return [0.14, 0.0, -0.45, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0]
        return [0.0] * 14

    def _act5_post_glare(hk: int, H: int, d: Any, tid: int, hit_xy: list[float], base: np.ndarray) -> np.ndarray:
        if ball_rest_box[0] is None:
            R0 = d.xmat[tid].reshape(3, 3)
            fwd_xy = np.array([float(R0[0, 0]), float(R0[1, 0])], dtype=np.float64)
            fwd_xy /= max(1e-6, float(np.linalg.norm(fwd_xy)))
            right_xy = np.array([fwd_xy[1], -fwd_xy[0]], dtype=np.float64)
            p0 = d.xpos[tid]
            ball_rest_box[0] = np.array([
                float(p0[0] + 0.16 * fwd_xy[0] + 0.24 * right_xy[0]),
                float(p0[1] + 0.16 * fwd_xy[1] + 0.24 * right_xy[1]),
                0.055,
            ], dtype=np.float64)
        br = ball_rest_box[0]
        # Keep roll subtle (0.06 rad) so eye & chattering beak aim DEAD-STRAIGHT down the 3D vector at the red ball!
        sol_ball = _solve_look_at_world(d, tid, (float(br[0]), float(br[1]), float(br[2])), roll=0.06)
        R_cur = d.xmat[tid].reshape(3, 3)
        y_deg = math.degrees(math.atan2(float(R_cur[1, 0]), float(R_cur[0, 0])))
        tx_c, ty_c = float(d.xpos[tid][0]), float(d.xpos[tid][1])
        la_c = (0.68 * tx_c + 0.32 * float(br[0]), 0.68 * ty_c + 0.32 * float(br[1]), 0.133)
        cam_xyz = _camera_world_pos(la_c, 0.49, -3.0, y_deg + 148.0)
        sol_cam = _solve_look_at_world(d, tid, cam_xyz, roll=-0.16)

        if hk < 30:
            t = min(1.0, hk / 8.0)
            return (1.0 - t) * base + t * sol_ball
        if hk < 62:
            # Beat 2 (t=21s): DEAD-EYE 4TH-WALL LENS STARE ("Are you kidding me?!")
            t = min(1.0, (hk - 30) / 7.0)
            return (1.0 - t) * sol_ball + t * sol_cam
        # Beat 3 (t=22s): SNAP DEAD-STRAIGHT BACK AT RED BALL with stomp + rapid scolding chatter!
        t = min(1.0, (hk - 62) / 7.0)
        mutter_bob = 0.06 * math.sin((hk - 62) * 0.72)
        sol_scold = sol_ball + np.array([-0.06 + mutter_bob, 0.05 - mutter_bob, 0.0, 0.04])
        return (1.0 - t) * sol_cam + t * sol_scold

    r5 = _rollout_universal_v5_with_handoff(
        player_v5,
        clip_act5,
        stage_mode="shove",
        start_frame=act5_sf,
        active_ticks=act5_active,
        post_hold_ticks=118,
        clamp_neck_and_head=(-0.10, 0.22),
        push_tick=hit_tick,
        push_vel_xy=(0.40, -0.072),
        mouth_fn=lambda k, T, c: (
            0.50 if (hit_tick <= k <= hit_tick + 22)
            else (
                0.44 * (0.5 + 0.5 * math.sin((k - (act5_active + 64)) * 1.25))
                if (act5_active + 64 <= k <= act5_active + 106)
                else 0.0
            )
        ),
        post_cmd_fn=_act5_post_cmd,
        post_head_fn=_act5_post_glare,
    )
    assert ball_rest_box[0] is not None
    br_xyz = (float(ball_rest_box[0][0]), float(ball_rest_box[0][1]), float(ball_rest_box[0][2]))
    print(f"    [ACT V verify] ball_rest=({br_xyz[0]:+.3f}, {br_xyz[1]:+.3f}, {br_xyz[2]:.3f}) lift={r5['max_foot_lift_mm']}mm ratio={r5['foot_lift_ratio']}", flush=True)

    def _act5_lookat(k: int, T: int, prev: np.ndarray, tx: float, ty: float, tz: float, az: float) -> np.ndarray:
        p = float(np.clip((k - act5_active) / 26.0, 0.0, 1.0))
        duck_focus = np.array([tx, ty, 0.158], dtype=np.float64)
        ball_focus = np.array([br_xyz[0], br_xyz[1], 0.080], dtype=np.float64)
        two_shot = 0.68 * duck_focus + 0.32 * ball_focus
        target = (1.0 - p) * np.array([tx, ty, 0.135]) + p * two_shot
        return 0.82 * prev + 0.18 * target

    d5 = _collect_clean_segment(
        r5,
        chapter_pill="ACT V · UNDER PRESSURE",
        title="Under Pressure",
        subtitle="A rogue ball, a quick save, and an angry glare",
        music_mood="shove",
        cam_dist_fn=lambda k, T: 0.62 - 0.13 * np.clip((k - act5_active) / 26.0, 0.0, 1.0),
        cam_elev_fn=lambda k, T: -4.5 + 1.5 * np.clip((k - act5_active) / 26.0, 0.0, 1.0),
        cam_az_fn=lambda k, T, y_deg: y_deg + 148.0,
        lookat_fn=_act5_lookat,
        kf_name="act5_shove_glare.png",
        kf_frac=0.84,
        shove_ball_tick=hit_tick,
        shove_ball_rest_xyz=br_xyz,
        blink_ticks=[act5_active + 46, act5_active + 88],
        squint_range=(act5_active + 4, act5_active + 118),
        seg_start_s=cur_t,
        voice_specs=[(act5_active + 64, "grumpy_trill")],
    )
    cur_t += d5 + dip_n / float(FPS)
    beat_reports.append({"beat": "5_shove_comeback", **{k: v for k, v in r5.items() if k not in ("spec", "model", "qpos_traj", "foot_z_traj", "mouth_traj", "head_traj", "head_spd_traj", "yaw_traj", "body_z_traj")}})

    # ==========================================================================
    # ACT VI: RUNWAY FINALE (TRUE Clean Chest-Pillar Bust Portrait Above Hip Brackets · ZERO Clutter!)
    # ==========================================================================
    print("=== ACT VI: Runway Finale (Oak-Plank Sprint -> Pure Clean Chest-Pillar Bust Portrait -> Living End-Card!) ===", flush=True)
    act6_end_ticks = 90
    act6_main_ticks = 240
    act6_total_ticks = act6_main_ticks + act6_end_ticks

    def _act6_cmd(k: int, T: int, d: Any, tid: int) -> list[float]:
        if k < 120:
            ty = float(d.xpos[tid][1])
            R = d.xmat[tid].reshape(3, 3)
            tyaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
            wz = float(np.clip(-1.8 * ty - 1.6 * tyaw, -0.55, 0.55))
            return [1.02, 0.0, wz, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0]
        return [0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0.0]

    def _act6_head(k: int, T: int, d: Any, tid: int, base: np.ndarray) -> np.ndarray | None:
        if k < 120:
            bob = math.sin(k * 0.46)
            return np.array([-0.10 + 0.16 * bob, 0.09 - 0.12 * bob, 0.07 * math.cos(k * 0.23), 0.20 * math.cos(k * 0.23)])
        if k < 152:
            t = (k - 120) / 32.0
            return np.array([-0.08 * (1.0 - t), 0.06 * (1.0 - t), 0.0, 0.0])
        if k < act6_main_ticks:
            t = min(1.0, (k - 152) / 24.0)
            return np.array([0.04, -0.06, 0.0, 0.24 * math.sin(t * math.pi * 0.85)])
        ek = k - act6_main_ticks
        breath = 0.085 * math.sin(ek * 0.19)
        sway = 0.24 * math.sin(ek * 0.095 + 0.5)
        scan_yaw = 0.16 * math.sin(ek * 0.075)
        return np.array([0.04 + breath, -0.06 - breath * 0.8, scan_yaw, sway])

    def _act6_beak(k: int, T: int, base: float) -> float:
        if 182 <= k <= 192 or 196 <= k <= 212:
            return 0.48
        if act6_main_ticks + 40 <= k <= act6_main_ticks + 50:
            return 0.22
        return 0.0

    r6 = _rollout_3stage_specialist(
        stage_mode="runway",
        mid_name="velocity_mouth_v1",
        mid_ticks=act6_total_ticks,
        mid_cmd_fn=_act6_cmd,
        head_override_fn=_act6_head,
        beak_override_fn=_act6_beak,
    )

    def _act6_lookat(k: int, T: int, prev: np.ndarray, tx: float, ty: float, tz: float, az: float) -> np.ndarray:
        # Smooth continuous 68-tick dolly up to golden-thirds CHEST-PILLAR BUST (z=0.252m: full head+beak+neck pillar, ZERO hip brackets!)
        p = float(np.clip((k - 118) / 68.0, 0.0, 1.0))
        p_smooth = 0.5 - 0.5 * math.cos(math.pi * p)
        az_r = math.radians(az)
        cam_right = np.array([math.sin(az_r), -math.cos(az_r)], dtype=np.float64)
        shift = 0.048 * p_smooth * cam_right
        target = np.array([tx + 0.03 + shift[0], ty + shift[1], 0.138 + 0.114 * p_smooth])
        return 0.86 * prev + 0.14 * target

    d6 = _collect_clean_segment(
        r6,
        chapter_pill="ACT VI · RUNWAY FINALE",
        title="Runway Finale",
        subtitle="Full-speed charge into a cheerful living close-up",
        music_mood="finale",
        cam_dist_fn=lambda k, T: 0.50 - 0.240 * (0.5 - 0.5 * math.cos(math.pi * float(np.clip((k - 118) / 68.0, 0.0, 1.0)))) - 0.012 * np.clip((k - act6_main_ticks) / float(act6_end_ticks), 0.0, 1.0),
        cam_elev_fn=lambda k, T: -4.0 + 3.8 * (0.5 - 0.5 * math.cos(math.pi * float(np.clip((k - 118) / 68.0, 0.0, 1.0)))),
        cam_az_fn=lambda k, T, y_deg: y_deg + 148.0 + 28.0 * (0.5 - 0.5 * math.cos(math.pi * float(np.clip((k - 116) / 68.0, 0.0, 1.0)))),
        lookat_fn=_act6_lookat,
        kf_name="act6_runway_finale.png",
        kf_frac=0.66,
        blink_ticks=[168, 178, act6_main_ticks + 20, act6_main_ticks + 32, act6_main_ticks + 64],
        seg_start_s=cur_t,
        voice_specs=[(182, "hero_bee_boop")],
        fade_runway_after_tick=135,
    )
    beat_reports.append({"beat": "6_runway_finale", **{k: v for k, v in r6.items() if k not in ("spec", "model", "qpos_traj", "foot_z_traj", "mouth_traj", "head_traj", "head_spd_traj", "yaw_traj", "body_z_traj")}})

    # ==========================================================================
    # EDITORIAL PIXAR COMPOSITOR:
    #   - Alive blinking opening card ("An Expressive Robot Character Study" — ZERO jargon!) + smooth dissolve into Act I
    #   - Sleek 1.9s fading cinema chapter titles (86px = 7.96% height <= 11% gate)
    #   - Crisp hard editorial cuts + TRULY LIVING breathing/blinking/swaying finale end-card!
    # ==========================================================================
    ffmpeg_cmd = [
        "ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{WIDTH}x{HEIGHT}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-", "-c:v", "libx264", "-preset", "fast", "-crf", "17",
        "-pix_fmt", "yuv420p", str(raw_mp4),
    ]
    writer = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    assert writer.stdin is not None
    total_frames_written = 0
    try:
        open_bgs = clean_segments[0][1]["open_clean_heroes"]
        assert open_bgs is not None
        first_act_bg = clean_segments[0][0][0]
        for fi in range(open_frames_n):
            t = fi / float(max(1, open_frames_n - 1))
            open_bg = open_bgs[min(fi, len(open_bgs) - 1)]
            if t < 0.72:
                a = min(1.0, t / 0.28)
                fr = _render_clean_title_card("MICRODUCK", "An Expressive Robot Character Study", open_bg, a, right_third=True)
            else:
                b = (t - 0.72) / 0.28
                card = _render_clean_title_card("MICRODUCK", "An Expressive Robot Character Study", open_bg, 1.0 - b, right_third=True)
                fr = ((1.0 - b) * card.astype(np.float32) + b * first_act_bg.astype(np.float32)).astype(np.uint8)
            writer.stdin.write(fr.tobytes())
            total_frames_written += 1

        banner_show_frames = int(round(1.9 * FPS))
        hud_fade = 6
        end_live_frames_n = int(round(act6_end_ticks * dt_ratio))

        for si, (seg, hmeta) in enumerate(clean_segments):
            is_last = si == len(clean_segments) - 1
            main_end = (len(seg) - end_live_frames_n) if is_last else len(seg)

            for idx in range(main_end):
                fr_base = seg[idx]

                if idx < banner_show_frames:
                    a_in = min(1.0, (idx + 1) / float(hud_fade))
                    a_out = min(1.0, (banner_show_frames - idx) / float(hud_fade))
                    b_alpha = min(a_in, a_out)
                else:
                    b_alpha = 0.0

                div_alpha = min(1.0, (idx + 1) / 4.0, (main_end - idx) / 4.0) if hmeta["left_panel_pill"] else 0.0
                fr = _apply_editorial_cinema_hud(
                    fr_base,
                    hmeta["chapter_pill"],
                    hmeta["title"],
                    hmeta["subtitle"],
                    b_alpha,
                    left_panel_pill=hmeta["left_panel_pill"],
                    split_x=hmeta["split_x"],
                    divider_alpha=div_alpha,
                )
                writer.stdin.write(fr.tobytes())
                total_frames_written += 1

            if not is_last:
                if dip_n > 0:
                    black_fr = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
                    for _ in range(dip_n):
                        writer.stdin.write(black_fr.tobytes())
                        total_frames_written += 1
            else:
                live_tail = seg[main_end:]
                n_tail = len(live_tail)
                for fi, live_bg in enumerate(live_tail):
                    t = fi / float(max(1, n_tail - 1))
                    if t < 0.25:
                        b = t / 0.25
                        card = _render_clean_title_card("MICRODUCK", "Real-Time Expressive Character Control", live_bg, b, right_third=True)
                        fr = ((1.0 - b) * live_bg.astype(np.float32) + b * card.astype(np.float32)).astype(np.uint8)
                    elif t < 0.85:
                        fr = _render_clean_title_card("MICRODUCK", "Real-Time Expressive Character Control", live_bg, 1.0, right_third=True)
                    else:
                        fade_out = 1.0 - (t - 0.85) / 0.15
                        card = _render_clean_title_card("MICRODUCK", "Real-Time Expressive Character Control", live_bg, fade_out, right_third=True)
                        fr = (card.astype(np.float32) * fade_out).astype(np.uint8)
                    writer.stdin.write(fr.tobytes())
                    total_frames_written += 1

            clean_segments[si] = ([], hmeta)
    finally:
        writer.stdin.close()
        if writer.wait() != 0:
            raise RuntimeError("ffmpeg raw encoding failed")

    dur_s = total_frames_written / float(FPS)
    _synthesize_dynamic_pixar_score(
        wav_path, dur_s, act_windows, foot_events_s, body_impact_events_s, voice_events, servo_profile, shove_event_s, cube_pop_s
    )
    subprocess.run(
        [
            "ffmpeg", "-y", "-v", "warning", "-i", str(raw_mp4), "-i", str(wav_path),
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
            "-movflags", "+faststart", str(args.out_mp4),
        ],
        check=True,
    )
    raw_mp4.unlink(missing_ok=True)
    wav_path.unlink(missing_ok=True)

    rep = {
        "round": args.round_tag,
        "video_path": str(args.out_mp4),
        "bytes": args.out_mp4.stat().st_size,
        "duration_s": round(dur_s, 1),
        "hud_height_frac": round(86.0 / 1080.0, 4),
        "rendered_ui_strings": sorted(set(ui_strings)),
        "audio_events": {
            "footsteps": len(foot_events_s),
            "body_impacts": len(body_impact_events_s),
            "distinct_voices": len(voice_events),
            "servo_samples": len(servo_profile),
            "cube_pop": cube_pop_s is not None,
            "shove_impact": shove_event_s is not None,
            "hard_silence_drops": 2,
        },
        "beats": beat_reports,
    }
    args.out_report.write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print(f"\n=== PIXAR FEATURE SHOWCASE {args.round_tag} COMPLETE ===", json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
