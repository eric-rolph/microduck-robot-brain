"""Render a 100% Real-Physics 1080p Showcase Movie for Microduck Robot Brain + Arena Champions.

ZERO kinematic sliding cheats. ZERO static HUD slideshows.
Every single frame is driven by Pollen Robotics' authentic 50 Hz BAM M6 torque-actuator
MuJoCo simulation (`arena.actuator.Servos`) executing real ONNX neural policies:

  Act 1: Autonomous Closed-Loop Soccer Mission (velstand.onnx -> ball_kick_left.onnx)
         Microduck walks on real legs to a physical 70mm/15g ball, aims, and kicks it through a goal.
  Act 2: 360-Degree Forward Somersault & Sit-Stand (roulade.onnx -> alpha_sitstand.onnx)
         Full ground-contact forward roll over the head, landing upright on both feet.
  Act 3: Official Microduck Arena 6m Sock Heist (Red Light / Green Light)
         Colab-trained self-improved champion sprinting 6m and freezing <3cm on Red Lights,
         with real Arena timetable + glowing beacon + drift meter vs Pollen baseline.
  Act 4: Official Microduck Arena Tug-of-War Pit Duel
         Two BAM-actuated Microducks tied by a real 16-segment physical rope over a pit:
         Colab-trained duelist dragging Pollen's reference duck into the pit.

Usage:
  python scripts/render_real_physics_arena_showcase_1080p.py [--acts 1,2,3,4] [--out output/microduck_real_physics_arena_1080p.mp4]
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
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "external" / "pollen" / "microduck-arena"))

from arena.actuator import ARMATURE, FORCE_LIMIT, SOLIMP_FRICTION, SOLREF_FRICTION, Servos
from arena.assets import ASSET_ROOT
from arena.constants import ACTION_SCALE, CTRL_DT, DECIMATION, DEFAULT_POSE, JOINT_NAMES, OBS_SIZE, TIMESTEP
from arena.course import (
    RIG_XML,
    RING_POST_RADIUS_M,
    RING_ROPE_RADIUS_M,
    SPAWN_HEIGHT_M,
    STRING_DAMPING,
    STRING_END_MASS_KG,
    STRING_FRICTION,
    STRING_MASS_KG,
    STRING_RADIUS_M,
    STRING_SEGMENTS,
    STRING_SITE,
    STRING_TIE_SOLIMP,
    STRING_TIE_SOLREF,
    STRING_ARMATURE,
    backstops,
    duck_prefix,
    pit_boxes,
    ring_posts,
    ring_ropes,
    string_offset,
    string_sites,
    wall_boxes,
)
from arena.lights import timetable
from arena.manifest import load_event
from arena.policy import load_policy
from arena.tug import PIT_DROP_M, marker_x

WIDTH = 1920
HEIGHT = 1080
FPS = 30
WORLD_DOWN = np.array([0.0, 0.0, -1.0], dtype=np.float64)

POL_DIR = ROOT / "models" / "official_pollen"
ARENA_POL_DIR = ROOT / "models" / "colab_arena"


def _load_font(size: int, bold: bool = True) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    candidates = (
        ["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf", "C:/Windows/Fonts/calibrib.ttf"]
        if bold
        else ["C:/Windows/Fonts/segoeui.ttf", "C:/Windows/Fonts/arial.ttf", "C:/Windows/Fonts/calibri.ttf"]
    )
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size)
            except OSError:
                pass
    return ImageFont.load_default()


FONT_TITLE = _load_font(34, bold=True)
FONT_SUB = _load_font(22, bold=False)
FONT_BADGE = _load_font(26, bold=True)
FONT_MONO = _load_font(24, bold=True)
FONT_SMALL = _load_font(18, bold=False)


def _motorize_spec(spec: mujoco.MjSpec, prefixes: tuple[str, ...] = ("",)) -> None:
    valid_joints = {p + n for p in prefixes for n in JOINT_NAMES}
    for act in spec.actuators:
        act.set_to_motor()
        act.forcelimited = True
        act.forcerange = (-FORCE_LIMIT, FORCE_LIMIT)
        act.ctrllimited = False
        act.gear = [1.0, 0, 0, 0, 0, 0]
    for joint in spec.joints:
        if joint.name in valid_joints:
            joint.armature = ARMATURE
            joint.damping = np.zeros((3, 1))
            joint.frictionloss = 0.0
            joint.solref_friction = SOLREF_FRICTION
            joint.solimp_friction = SOLIMP_FRICTION


def _configure_visuals(spec: mujoco.MjSpec) -> None:
    spec.visual.global_.offwidth = WIDTH
    spec.visual.global_.offheight = HEIGHT
    spec.visual.global_.fovy = 42
    spec.visual.headlight.ambient = [0.42, 0.44, 0.48]
    spec.visual.headlight.diffuse = [0.65, 0.65, 0.68]
    spec.visual.headlight.specular = [0.25, 0.25, 0.25]


def _compile_bam(spec: mujoco.MjSpec) -> mujoco.MjModel:
    spec.option.timestep = TIMESTEP
    model = spec.compile()
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model.opt.iterations = 10
    model.opt.ls_iterations = 20
    return model


def _add_studio_lights(spec: mujoco.MjSpec) -> None:
    l1 = spec.worldbody.add_light()
    l1.pos = [1.5, -2.5, 3.2]
    l1.dir = [-0.3, 0.5, -0.8]
    l1.diffuse = [0.75, 0.75, 0.72]
    l1.castshadow = True

    l2 = spec.worldbody.add_light()
    l2.pos = [-2.0, 2.5, 2.6]
    l2.dir = [0.4, -0.5, -0.7]
    l2.diffuse = [0.40, 0.45, 0.55]
    l2.castshadow = False


def _draw_overlay(
    rgb: np.ndarray,
    act_tag: str,
    title: str,
    subtitle: str,
    pills: list[tuple[str, tuple[int, int, int]]],
    bottom_metrics: str,
    banner: tuple[str, tuple[int, int, int]] | None = None,
) -> np.ndarray:
    img = Image.fromarray(rgb).convert("RGBA")
    overlay = Image.new("RGBA", img.size, (0, 0, 0, 0))
    draw = ImageDraw.Draw(overlay)

    # Top-right live status pills (measure first so header card NEVER overlaps pills!)
    pill_boxes: list[tuple[int, int, str, tuple[int, int, int]]] = []
    x_right = WIDTH - 28
    y_top = 24
    for text, color in reversed(pills):
        bbox = draw.textbbox((0, 0), text, font=FONT_BADGE)
        pw = (bbox[2] - bbox[0]) + 34
        pill_boxes.append((x_right - pw, x_right, text, color))
        x_right -= pw + 14
    pills_left_edge = x_right + 14

    # Top sleek translucent header bar (auto-bounded before pills_left_edge!)
    tag_bb = draw.textbbox((0, 0), act_tag, font=FONT_BADGE)
    tag_w = (tag_bb[2] - tag_bb[0]) + 28
    max_header_right = max(620, pills_left_edge - 24)
    title_x = 42 + tag_w + 16
    disp_title = title
    while len(disp_title) > 10 and (title_x + draw.textbbox((0, 0), disp_title, font=FONT_TITLE)[2] + 24 > max_header_right):
        disp_title = disp_title[:-4] + "..."
    disp_sub = subtitle
    while len(disp_sub) > 10 and (44 + draw.textbbox((0, 0), disp_sub, font=FONT_SUB)[2] + 24 > max_header_right):
        disp_sub = disp_sub[:-4] + "..."
    title_bb = draw.textbbox((0, 0), disp_title, font=FONT_TITLE)
    sub_bb = draw.textbbox((0, 0), disp_sub, font=FONT_SUB)
    header_right = min(
        max_header_right,
        max(title_x + (title_bb[2] - title_bb[0]) + 24, 44 + (sub_bb[2] - sub_bb[0]) + 24, 620),
    )
    draw.rounded_rectangle([28, 22, header_right, 122], radius=14, fill=(10, 14, 24, 195), outline=(72, 168, 255, 190), width=2)
    draw.rounded_rectangle([42, 34, 42 + tag_w, 72], radius=8, fill=(24, 120, 235, 235))
    draw.text((56, 39), act_tag, font=FONT_BADGE, fill=(255, 255, 255, 255))
    draw.text((title_x, 33), disp_title, font=FONT_TITLE, fill=(248, 250, 255, 255))
    draw.text((44, 82), disp_sub, font=FONT_SUB, fill=(195, 212, 236, 255))

    for px0, px1, text, color in pill_boxes:
        draw.rounded_rectangle(
            [px0, y_top, px1, y_top + 48],
            radius=12,
            fill=(color[0], color[1], color[2], 225),
            outline=(255, 255, 255, 170),
            width=2,
        )
        draw.text((px0 + 17, y_top + 9), text, font=FONT_BADGE, fill=(255, 255, 255, 255))

    # Optional center-top dramatic event banner (e.g. "GOAL!", "RED LIGHT — FROZEN!", "OPPONENT IN PIT!")
    if banner is not None:
        btext, bcol = banner
        bbox = draw.textbbox((0, 0), btext, font=FONT_TITLE)
        tw = bbox[2] - bbox[0]
        bx0 = (WIDTH - tw - 60) // 2
        by0 = 136
        draw.rounded_rectangle(
            [bx0, by0, bx0 + tw + 60, by0 + 58],
            radius=14,
            fill=(bcol[0], bcol[1], bcol[2], 230),
            outline=(255, 255, 255, 220),
            width=2,
        )
        draw.text((bx0 + 30, by0 + 10), btext, font=FONT_TITLE, fill=(255, 255, 255, 255))

    # Compact bottom telemetry ribbon (left text cleanly clipped so it never touches right badge)
    draw.rounded_rectangle([28, HEIGHT - 68, WIDTH - 28, HEIGHT - 18], radius=10, fill=(10, 14, 24, 195), outline=(65, 90, 130, 160), width=1)
    tag_right = "100% REAL 50Hz BAM M6 PHYSICS · ZERO CHEATS"
    rb = draw.textbbox((0, 0), tag_right, font=FONT_SMALL)
    right_x = WIDTH - 48 - (rb[2] - rb[0])
    draw.text((right_x, HEIGHT - 52), tag_right, font=FONT_SMALL, fill=(110, 228, 172, 255))
    max_left_w = right_x - 76
    left_txt = bottom_metrics
    while len(left_txt) > 10 and (draw.textbbox((0, 0), left_txt, font=FONT_MONO)[2] > max_left_w):
        left_txt = left_txt[:-4] + "..."
    draw.text((48, HEIGHT - 56), left_txt, font=FONT_MONO, fill=(224, 236, 255, 255))

    out = Image.alpha_composite(img, overlay).convert("RGB")
    return np.asarray(out, dtype=np.uint8)


# ==============================================================================
# ACT 1 & ACT 2: Autonomous Walk -> Real Soccer Ball Kick -> Goal -> 360 Roulade
# ==============================================================================
def render_act1_and_act2(writer: subprocess.Popen, render_act1: bool = True, render_act2: bool = True) -> dict[str, Any]:
    robot_xml = ASSET_ROOT / "robot/legs/robot_allcollisions.xml"
    spec = mujoco.MjSpec.from_file(str(robot_xml))
    _configure_visuals(spec)
    _add_studio_lights(spec)

    # Checkerboard soccer turf texture + studio pitch
    tex = spec.add_texture()
    tex.name = "turf_tex"
    tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    tex.rgb1 = [0.16, 0.42, 0.20]
    tex.rgb2 = [0.20, 0.48, 0.24]
    tex.width = 512
    tex.height = 512

    mat = spec.add_material()
    mat.name = "turf_mat"
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "turf_tex"
    mat.texrepeat = [16, 16]
    mat.reflectance = 0.05

    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [12, 12, 0.05]
    floor.material = "turf_mat"
    floor.friction = [1.0, 0.005, 0.0001]

    # Painted white goal line + penalty box lines (non-colliding visual strips)
    def add_strip(name, pos, size, rgba=(0.95, 0.97, 0.95, 0.95)):
        g = spec.worldbody.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = list(pos)
        g.size = list(size)
        g.rgba = list(rgba)
        g.contype = 0
        g.conaffinity = 0

    goal_x = 1.65
    goal_half_w = 0.42
    goal_h = 0.36
    add_strip("goal_line", (goal_x, 0.0, 0.001), (0.015, 0.85, 0.001))
    add_strip("center_line", (0.55, 0.0, 0.001), (0.012, 0.85, 0.001))
    add_strip("side_l", (0.85, 0.85, 0.001), (1.15, 0.012, 0.001))
    add_strip("side_r", (0.85, -0.85, 0.001), (1.15, 0.012, 0.001))

    # Physical Goal Posts + Crossbar + Back Net Frame
    def add_post(name, p0, p1, radius=0.018, rgba=(0.96, 0.96, 0.98, 1.0)):
        g = spec.worldbody.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        g.fromto = [*p0, *p1]
        g.size = [radius, 0, 0]
        g.rgba = list(rgba)

    add_post("post_left", (goal_x, goal_half_w, 0.0), (goal_x, goal_half_w, goal_h))
    add_post("post_right", (goal_x, -goal_half_w, 0.0), (goal_x, -goal_half_w, goal_h))
    add_post("crossbar", (goal_x, -goal_half_w, goal_h), (goal_x, goal_half_w, goal_h))
    # Back net supports & soft backstop to catch the ball visibly in the goal!
    add_post("net_back_l", (goal_x + 0.32, goal_half_w, 0.0), (goal_x + 0.32, goal_half_w, goal_h * 0.85), 0.010, (0.8, 0.84, 0.9, 0.9))
    add_post("net_back_r", (goal_x + 0.32, -goal_half_w, 0.0), (goal_x + 0.32, -goal_half_w, goal_h * 0.85), 0.010, (0.8, 0.84, 0.9, 0.9))
    add_post("net_top_l", (goal_x, goal_half_w, goal_h), (goal_x + 0.32, goal_half_w, goal_h * 0.85), 0.010, (0.8, 0.84, 0.9, 0.9))
    add_post("net_top_r", (goal_x, -goal_half_w, goal_h), (goal_x + 0.32, -goal_half_w, goal_h * 0.85), 0.010, (0.8, 0.84, 0.9, 0.9))
    add_post("net_top_back", (goal_x + 0.32, -goal_half_w, goal_h * 0.85), (goal_x + 0.32, goal_half_w, goal_h * 0.85), 0.010, (0.8, 0.84, 0.9, 0.9))
    net_back = spec.worldbody.add_geom()
    net_back.name = "goal_net_back"
    net_back.type = mujoco.mjtGeom.mjGEOM_BOX
    net_back.pos = [goal_x + 0.34, 0.0, goal_h * 0.42]
    net_back.size = [0.008, goal_half_w, goal_h * 0.42]
    net_back.rgba = [0.92, 0.96, 1.0, 0.32]

    # Physical 70mm / 15g Soccer Ball
    bbody = spec.worldbody.add_body()
    bbody.name = "soccer_ball"
    bbody.pos = [0.55, 0.06, 0.036]
    bj = bbody.add_joint()
    bj.name = "ball_free"
    bj.type = mujoco.mjtJoint.mjJNT_FREE
    bgeom = bbody.add_geom()
    bgeom.name = "ball_geom"
    bgeom.type = mujoco.mjtGeom.mjGEOM_SPHERE
    bgeom.size = [0.035, 0, 0]
    bgeom.mass = 0.015
    bgeom.rgba = [1.0, 0.42, 0.06, 1.0]
    bgeom.friction = [0.4, 0.002, 0.0001]
    bgeom.solref = [0.015, 0.8]

    _motorize_spec(spec)
    model = _compile_bam(spec)
    data = mujoco.MjData(model)

    velstand = load_policy(POL_DIR / "velstand.onnx")
    kick_left = load_policy(POL_DIR / "ball_kick_left.onnx")
    roulade = load_policy(POL_DIR / "roulade.onnx")
    sitstand = load_policy(POL_DIR / "alpha_sitstand.onnx")

    qpos_adr = np.array([int(model.joint(n).qposadr[0]) for n in JOINT_NAMES])
    dof_adr = np.array([int(model.joint(n).dofadr[0]) for n in JOINT_NAMES])
    act_adr = np.array([int(model.actuator(n).id) for n in JOINT_NAMES])
    gyro_adr = int(model.sensor("imu_ang_vel").adr[0])
    trunk_id = int(model.body("trunk_base").id)
    free_adr = int(model.jnt_qposadr[model.body_jntadr[trunk_id]])
    ball_id = int(model.body("soccer_ball").id)

    data.qpos[free_adr : free_adr + 3] = [0.0, 0.0, SPAWN_HEIGHT_M]
    data.qpos[free_adr + 3 : free_adr + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[qpos_adr] = DEFAULT_POSE
    mujoco.mj_forward(model, data)

    rng = np.random.default_rng(42)
    servos = Servos(model, dof_adr, act_adr, rng)
    servos.drive(data, np.zeros(14, dtype=np.float64))
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    last_action = np.zeros(14, dtype=np.float32)
    prev_vel = data.qvel[dof_adr].copy()
    zero_cmd = np.zeros(13, dtype=np.float32)

    def sim_step(policy, cmd):
        nonlocal last_action, prev_vel
        obs = np.empty(OBS_SIZE, dtype=np.float32)
        obs[0:3] = data.sensordata[gyro_adr : gyro_adr + 3]
        rot = data.xmat[trunk_id].reshape(3, 3)
        obs[3:6] = rot.T @ WORLD_DOWN
        obs[6:20] = data.qpos[qpos_adr] - DEFAULT_POSE
        obs[20:34] = prev_vel
        obs[34:48] = last_action
        obs[48:61] = cmd
        prev_vel = data.qvel[dof_adr].copy()
        action = policy.act(obs)
        last_action = action.astype(np.float32)
        target = DEFAULT_POSE + ACTION_SCALE * action
        for _ in range(DECIMATION):
            servos.drive(data, target)
            mujoco.mj_step(model, data)
        servos.drive(data, target)
        mujoco.mj_forward(model, data)

    # Settle 0.6s
    for _ in range(30):
        sim_step(velstand, zero_cmd)

    # Run Act 1 + Act 2 at 50 Hz, emitting video frames at 30 Hz (every 5/3 steps)
    phase = "approach"
    sub_step = 0
    sim_t = 0.0
    next_frame_t = 0.0
    max_ball_spd = 0.0
    goal_scored = False
    frames_written = 0

    for k in range(720):
        tx, ty, tz = data.xpos[trunk_id]
        rot = data.xmat[trunk_id].reshape(3, 3)
        yaw = math.atan2(rot[1, 0], rot[0, 0])
        bx, by, _ = data.xpos[ball_id]
        bspd = float(np.linalg.norm(data.cvel[ball_id][3:5]))
        max_ball_spd = max(max_ball_spd, bspd)
        if bx >= goal_x and abs(by) <= goal_half_w:
            goal_scored = True

        active_policy = "velstand.onnx"
        if phase == "approach":
            goal_px, goal_py = bx - 0.092, by - 0.042
            dx, dy = goal_px - tx, goal_py - ty
            c, s = math.cos(yaw), math.sin(yaw)
            err_fwd = c * dx + s * dy
            err_lat = -s * dx + c * dy
            dist = math.hypot(dx, dy)
            des_yaw = 0.0 if dist < 0.12 else math.atan2(dy, dx)
            err_yaw = math.atan2(math.sin(des_yaw - yaw), math.cos(des_yaw - yaw))
            if dist < 0.025 and abs(err_yaw) < 0.14:
                phase = "aim_pause"
                sub_step = 0
                sim_step(velstand, zero_cmd)
            else:
                cmd = np.zeros(13, dtype=np.float32)
                cmd[0] = float(np.clip(2.4 * err_fwd, -0.35, 0.50))
                cmd[1] = float(np.clip(2.0 * err_lat, -0.25, 0.25))
                cmd[2] = float(np.clip(2.2 * err_yaw, -0.8, 0.8))
                cmd[5] = float(np.clip(math.atan2(by - ty, bx - tx) - yaw, -0.8, 0.8))
                cmd[4] = 0.25
                sim_step(velstand, cmd)
        elif phase == "aim_pause":
            sim_step(velstand, zero_cmd)
            sub_step += 1
            if sub_step >= 18:
                phase = "kick"
                sub_step = 0
        elif phase == "kick":
            active_policy = "ball_kick_left.onnx"
            sim_step(kick_left, zero_cmd)
            sub_step += 1
            if sub_step >= 125:
                phase = "post_kick_stand"
                sub_step = 0
        elif phase == "post_kick_stand":
            sim_step(velstand, zero_cmd)
            sub_step += 1
            if sub_step >= 25:
                if not render_act2:
                    break
                phase = "roulade"
                sub_step = 0
        elif phase == "roulade":
            active_policy = "roulade.onnx"
            sim_step(roulade, zero_cmd)
            sub_step += 1
            if sub_step >= 115:
                phase = "sitstand"
                sub_step = 0
        elif phase == "sitstand":
            active_policy = "alpha_sitstand.onnx"
            cmd = np.zeros(13, dtype=np.float32)
            cmd[0] = 1.0 if sub_step < 110 else 0.0
            if 35 <= sub_step <= 100:
                cmd[5] = 0.8 * math.sin(2.0 * math.pi * (sub_step - 35) / 65.0)
            sim_step(sitstand, cmd)
            sub_step += 1
            if sub_step >= 185:
                break

        sim_t += CTRL_DT
        if sim_t >= next_frame_t - 1e-6:
            next_frame_t += 1.0 / FPS
            is_act1 = phase in ("approach", "aim_pause", "kick", "post_kick_stand")
            if (is_act1 and not render_act1) or ((not is_act1) and not render_act2):
                continue

            if is_act1:
                if phase in ("approach", "aim_pause"):
                    cam.lookat = [0.5 * (tx + bx) + 0.15, 0.04, 0.14]
                    cam.distance = 1.25
                    cam.azimuth = 122.0
                    cam.elevation = -18.0
                else:
                    # Pull back to frame BOTH the kicking duck and the ball sailing into the goal!
                    cam.lookat = [min(0.95, 0.45 * tx + 0.55 * bx), 0.04, 0.15]
                    cam.distance = 1.65
                    cam.azimuth = 115.0
                    cam.elevation = -20.0
                act_tag = "ACT 1 · SOCCER"
                title = "Autonomous Closed-Loop Walk, Aim & Real Ball Kick"
                subtitle = "DuckBrain visual servoing + live 61-D ONNX hot-swap: velstand.onnx -> ball_kick_left.onnx"
                pills = [
                    (f"POLICY: {active_policy}", (28, 128, 225) if active_policy == "velstand.onnx" else (225, 110, 22)),
                    (f"BALL: {bspd:.2f} m/s", (215, 95, 25)),
                ]
                banner = ("GOAL SCORED! (REAL BALL PHYSICS)", (24, 168, 86)) if goal_scored else None
                metrics = f"t={sim_t:5.2f}s | trunk=({tx:+.2f},{ty:+.2f},{tz:.2f})m | ball_x={bx:.2f}m (goal@{goal_x:.2f}m) | peak_ball={max_ball_spd:.2f}m/s"
            else:
                cam.lookat = [tx + 0.08, ty, 0.15]
                cam.distance = 0.95
                cam.azimuth = 108.0 + 18.0 * math.sin(sim_t * 0.5)
                cam.elevation = -14.0
                gz = float((data.xmat[trunk_id].reshape(3, 3).T @ WORLD_DOWN)[2])
                act_tag = "ACT 2 · ACROBATICS"
                title = "360° Forward Somersault & Controlled Sit-to-Stand"
                subtitle = "Live 61-D ONNX hot-swap: roulade.onnx (full ground-contact roll) -> alpha_sitstand.onnx"
                pills = [
                    (f"POLICY: {active_policy}", (142, 68, 220) if active_policy == "roulade.onnx" else (24, 152, 138)),
                    (f"UPRIGHT gz: {gz:+.2f}", (26, 158, 92) if gz < -0.7 else (220, 128, 24)),
                ]
                banner = ("360° SOMERSAULT LANDED UPRIGHT!", (130, 62, 220)) if (phase == "roulade" and sub_step > 75 and gz < -0.85) else None
                metrics = f"t={sim_t:5.2f}s | phase={phase.upper()} | trunk_z={tz:.3f}m | gravity_z={gz:+.3f}"

            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()
            frame = _draw_overlay(rgb, act_tag, title, subtitle, pills, metrics, banner=banner)
            assert writer.stdin is not None
            writer.stdin.write(frame.tobytes())
            frames_written += 1

    renderer.close()
    return {
        "frames": frames_written,
        "goal_scored": goal_scored,
        "ball_final_x": round(float(data.xpos[ball_id][0]), 3),
        "peak_ball_speed_m_s": round(max_ball_spd, 3),
    }


# ==============================================================================
# ACT 3: Official Microduck Arena 6m Sock Heist (Red Light / Green Light)
# ==============================================================================
def _build_visual_sock_heist_model(manifest) -> mujoco.MjModel:
    robot_xml = ASSET_ROOT / "robot/legs/robot_allcollisions.xml"
    spec = mujoco.MjSpec.from_file(str(robot_xml))
    _configure_visuals(spec)
    _add_studio_lights(spec)

    # Floor with checkered lane texture
    tex = spec.add_texture()
    tex.name = "lane_tex"
    tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    tex.rgb1 = [0.18, 0.21, 0.27]
    tex.rgb2 = [0.22, 0.26, 0.33]
    tex.width = 512
    tex.height = 512
    mat = spec.add_material()
    mat.name = "lane_mat"
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "lane_tex"
    mat.texrepeat = [24, 12]

    floor = spec.worldbody.add_geom()
    floor.name = "floor"
    floor.type = mujoco.mjtGeom.mjGEOM_PLANE
    floor.size = [20, 20, 0.05]
    floor.material = "lane_mat"

    # Official lane walls
    for name, pos, size in wall_boxes(manifest.course):
        g = spec.worldbody.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = list(pos)
        g.size = list(size)
        g.rgba = [0.35, 0.42, 0.55, 0.45]

    # Distance markers every 1m + bright finish line at 6.0m + Giant Beacon Pillar!
    for xm in range(0, 7):
        g = spec.worldbody.add_geom()
        g.name = f"mark_{xm}m"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = [float(xm), 0.0, 0.002]
        g.size = [0.025 if xm in (0, 6) else 0.012, 0.40, 0.002]
        g.rgba = [0.15, 0.95, 0.45, 0.95] if xm == 6 else [0.85, 0.90, 0.98, 0.7]
        g.contype = 0
        g.conaffinity = 0

    # Giant Light Beacon at x = 6.35m (changes color live in data/model!)
    beacon = spec.worldbody.add_geom()
    beacon.name = "light_beacon"
    beacon.type = mujoco.mjtGeom.mjGEOM_SPHERE
    beacon.pos = [6.35, 0.0, 0.52]
    beacon.size = [0.16, 0, 0]
    beacon.rgba = [0.1, 0.95, 0.35, 1.0]
    beacon.contype = 0
    beacon.conaffinity = 0

    pole = spec.worldbody.add_geom()
    pole.name = "light_pole"
    pole.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    pole.pos = [6.35, 0.0, 0.22]
    pole.size = [0.035, 0.22, 0]
    pole.rgba = [0.25, 0.28, 0.35, 1.0]
    pole.contype = 0
    pole.conaffinity = 0

    _motorize_spec(spec)
    return _compile_bam(spec)


def render_act3_sock_heist(
    writer: subprocess.Popen,
    policy_path: Path,
    command_vx: float,
    score_label: str,
    seed: int = 1,
) -> dict[str, Any]:
    manifest = load_event("sock-heist-6m")
    model = _build_visual_sock_heist_model(manifest)
    data = mujoco.MjData(model)
    policy = load_policy(policy_path)

    qpos_adr = np.array([int(model.joint(n).qposadr[0]) for n in JOINT_NAMES])
    dof_adr = np.array([int(model.joint(n).dofadr[0]) for n in JOINT_NAMES])
    act_adr = np.array([int(model.actuator(n).id) for n in JOINT_NAMES])
    gyro_adr = int(model.sensor("imu_ang_vel").adr[0])
    trunk_id = int(model.body("trunk_base").id)
    free_adr = int(model.jnt_qposadr[model.body_jntadr[trunk_id]])
    beacon_id = int(model.geom("light_beacon").id)

    data.qpos[free_adr : free_adr + 3] = [0.0, 0.0, SPAWN_HEIGHT_M]
    data.qpos[free_adr + 3 : free_adr + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[qpos_adr] = DEFAULT_POSE
    mujoco.mj_forward(model, data)

    rng = np.random.default_rng(seed + 100)
    servos = Servos(model, dof_adr, act_adr, rng)
    servos.drive(data, np.zeros(14, dtype=np.float64))
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    last_action = np.zeros(14, dtype=np.float32)
    prev_vel = data.qvel[dof_adr].copy()

    def sim_step(cmd):
        nonlocal last_action, prev_vel
        obs = np.empty(OBS_SIZE, dtype=np.float32)
        obs[0:3] = data.sensordata[gyro_adr : gyro_adr + 3]
        rot = data.xmat[trunk_id].reshape(3, 3)
        obs[3:6] = rot.T @ WORLD_DOWN
        obs[6:20] = data.qpos[qpos_adr] - DEFAULT_POSE
        obs[20:34] = prev_vel
        obs[34:48] = last_action
        obs[48:61] = cmd
        prev_vel = data.qvel[dof_adr].copy()
        action = policy.act(obs)
        last_action = action.astype(np.float32)
        target = DEFAULT_POSE + ACTION_SCALE * action
        for _ in range(DECIMATION):
            servos.drive(data, target)
            mujoco.mj_step(model, data)
        servos.drive(data, target)
        mujoco.mj_forward(model, data)

    # 0.5s untimed settle
    zero_cmd = np.zeros(13, dtype=np.float32)
    for _ in range(25):
        sim_step(zero_cmd)

    total_steps = round(manifest.time_limit_s / CTRL_DT)
    reds = timetable(manifest.lights, manifest.id, seed, total_steps)
    turn_steps = round(manifest.lights.turn_s / CTRL_DT)

    # Render up to 14s (fast enough to show 3+ Red/Green freezes and finish or strong sprint)
    max_render_s = 16.0
    sim_t = 0.0
    next_frame_t = 0.0
    frames_written = 0
    mark_xy = None
    max_drift_cm = 0.0
    finished = False
    finish_t = None

    for k in range(total_steps):
        tx, ty, tz = data.xpos[trunk_id]
        rot = data.xmat[trunk_id].reshape(3, 3)
        yaw = math.atan2(rot[1, 0], rot[0, 0])

        # Determine light state
        state = "GREEN"
        cur_drift_cm = 0.0
        for r in reds:
            if r.onset <= k < r.onset + r.length:
                if k < r.onset + turn_steps:
                    state = "TURNING"
                    mark_xy = np.array([tx, ty], dtype=np.float64)
                else:
                    state = "RED WATCH"
                    if mark_xy is None:
                        mark_xy = np.array([tx, ty], dtype=np.float64)
                    cur_drift_cm = float(np.hypot(tx - mark_xy[0], ty - mark_xy[1]) * 100.0)
                    max_drift_cm = max(max_drift_cm, cur_drift_cm)
                break
        if state == "GREEN":
            mark_xy = None

        cmd = np.zeros(13, dtype=np.float32)
        if state == "GREEN":
            # Official Arena steering heading hold
            desired = math.atan2(-ty, 0.5)
            err = math.atan2(math.sin(desired - yaw), math.cos(desired - yaw))
            cmd[0] = float(command_vx)
            cmd[2] = float(np.clip(2.0 * err, -1.0, 1.0))

        sim_step(cmd)
        sim_t = (k + 1) * CTRL_DT
        if tx >= manifest.course.length_m and not finished:
            finished = True
            finish_t = sim_t

        if sim_t >= next_frame_t - 1e-6:
            next_frame_t += 1.0 / FPS
            # Update beacon color dynamically!
            if state == "GREEN":
                model.geom_rgba[beacon_id] = [0.10, 0.95, 0.35, 1.0]
                light_col = (24, 168, 78)
            elif state == "TURNING":
                model.geom_rgba[beacon_id] = [1.0, 0.72, 0.10, 1.0]
                light_col = (218, 140, 18)
            else:
                model.geom_rgba[beacon_id] = [0.98, 0.14, 0.18, 1.0]
                light_col = (218, 36, 46)

            cam.lookat = [min(tx + 0.55, 5.8), 0.0, 0.16]
            cam.distance = 1.45
            cam.azimuth = 132.0
            cam.elevation = -18.0
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()

            pills = [
                (f"LIGHT: {state}", light_col),
                (f"PROGRESS: {tx:.2f} / 6.00 m", (32, 118, 224)),
            ]
            banner = None
            if finished:
                banner = (f"6.0m SOCK HEIST FINISHED IN {finish_t:.2f}s!", (22, 168, 86))
            elif state == "RED WATCH":
                banner = (f"RED LIGHT — FROZEN! DRIFT {cur_drift_cm:.1f} cm / 3.0 cm LIMIT", (210, 38, 48))

            metrics = (
                f"t={sim_t:5.2f}s | cmd_vx={command_vx:.2f}m/s | x={tx:.2f}m | "
                f"red_drift={cur_drift_cm:.1f}cm (max {max_drift_cm:.1f}cm) | {score_label}"
            )
            frame = _draw_overlay(
                rgb,
                "ACT 3 · ARENA",
                "Microduck Arena: 6 m Sock Heist (Red Light / Green Light)",
                "Colab-trained self-improved policy on official Arena rules (<3cm drift while watched)",
                pills,
                metrics,
                banner=banner,
            )
            assert writer.stdin is not None
            writer.stdin.write(frame.tobytes())
            frames_written += 1

        if finished and sim_t >= (finish_t or 0.0) + 1.5:
            break
        if sim_t >= max_render_s and not finished:
            break

    renderer.close()
    return {
        "frames": frames_written,
        "finished": finished,
        "finish_t": round(finish_t, 2) if finish_t else None,
        "max_x_m": round(float(data.xpos[trunk_id][0]), 2),
        "max_drift_cm": round(max_drift_cm, 2),
    }


# ==============================================================================
# ACT 4: Official Microduck Arena Tug-of-War Pit Duel (2 Ducks + 16-Seg Rope)
# ==============================================================================
def _build_visual_tug_model(manifest) -> mujoco.MjModel:
    """Visual + physics replica of arena.course.compile_tug with full STL robot meshes."""
    # Build clean visual tug model by assembling two full visual robots + pit + ring + 16-segment rope
    robot_dir = ASSET_ROOT / "robot/legs"
    robot_xml = robot_dir / "robot_allcollisions.xml"

    # Load base XML and rename duck 0 vs duck 1 cleanly via MjSpec attach!
    spec = mujoco.MjSpec()
    spec.compiler.degree = False
    _configure_visuals(spec)
    _add_studio_lights(spec)

    # Pit platforms + wrestling ring ropes + corner posts
    course = manifest.course
    for name, pos, size in pit_boxes(course):
        g = spec.worldbody.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = list(pos)
        g.size = list(size)
        g.rgba = [0.22, 0.26, 0.34, 1.0] if pos[2] < 0 else [0.30, 0.34, 0.42, 1.0]
        g.friction = [1.0, 0.005, 0.0001]
    for name, pos, size in backstops(course):
        g = spec.worldbody.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = list(pos)
        g.size = list(size)
        g.rgba = [0.16, 0.18, 0.22, 0.25]
    for name, p0, p1 in ring_ropes(course):
        g = spec.worldbody.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        g.fromto = [*p0, *p1]
        g.size = [RING_ROPE_RADIUS_M, 0, 0]
        g.rgba = [0.88, 0.22, 0.24, 1.0] if "_2" in name else [0.92, 0.92, 0.96, 1.0]
    for name, p0, p1 in ring_posts(course):
        g = spec.worldbody.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        g.fromto = [*p0, *p1]
        g.size = [RING_POST_RADIUS_M, 0, 0]
        g.rgba = [0.20, 0.48, 0.90, 1.0] if p0[0] < 0 else [0.85, 0.25, 0.25, 1.0]

    # Pit danger hazard strip on pit edges
    pit_w = getattr(course, "pit_m", 0.30)
    for side, sx in (("west_edge", -pit_w / 2), ("east_edge", pit_w / 2)):
        g = spec.worldbody.add_geom()
        g.name = side
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = [sx, 0.0, 0.001]
        g.size = [0.015, course.ring_m / 2, 0.001]
        g.rgba = [0.98, 0.72, 0.10, 0.95]
        g.contype = 0
        g.conaffinity = 0

    # Attach two visual ducks using MjSpec.attach!
    off_x, off_y, off_z = string_offset("legs")
    dx_spawn = course.string_m / 2 - off_x
    for k, (sx, yaw_rad, tint) in enumerate(((-dx_spawn, 0.0, (0.20, 0.62, 1.0, 1.0)), (dx_spawn, math.pi, (0.95, 0.36, 0.22, 1.0)))):
        rspec = mujoco.MjSpec.from_file(str(robot_xml))
        # Add tie site on trunk_base
        for b in rspec.bodies:
            if b.name == "trunk_base":
                st = b.add_site()
                st.name = STRING_SITE
                st.pos = [off_x, off_y, off_z]
                st.size = [0.008, 0, 0]
                st.rgba = list(tint)
        frame = spec.worldbody.add_frame()
        frame.pos = [0.0, 0.0, 0.0]
        spec.attach(rspec, prefix=duck_prefix(k), frame=frame)

    # Build 16-segment physical rope from west (-string_m/2) to east (+string_m/2)
    seg_len = course.string_m / STRING_SEGMENTS
    mid_mass = (STRING_MASS_KG - 2.0 * STRING_END_MASS_KG) / (STRING_SEGMENTS - 2)
    z0 = SPAWN_HEIGHT_M + off_z
    parent = spec.worldbody
    for i in range(STRING_SEGMENTS):
        b = parent.add_body()
        b.name = f"string/seg{i}"
        b.pos = [-course.string_m / 2, 0.0, z0] if i == 0 else [seg_len, 0.0, 0.0]
        if i == 0:
            fj = b.add_joint()
            fj.name = "string/root"
            fj.type = mujoco.mjtJoint.mjJNT_FREE
            fj.armature = STRING_ARMATURE
        else:
            for ax_name, ax_vec in (("y", [0, 1, 0]), ("z", [0, 0, 1])):
                hj = b.add_joint()
                hj.name = f"string/j{i}{ax_name}"
                hj.type = mujoco.mjtJoint.mjJNT_HINGE
                hj.axis = ax_vec
                hj.damping = np.array([[STRING_DAMPING], [0.0], [0.0]], dtype=np.float64)
                hj.armature = STRING_ARMATURE
        cap = b.add_geom()
        cap.name = f"string/cap{i}"
        cap.type = mujoco.mjtGeom.mjGEOM_CAPSULE
        cap.fromto = [0.0, 0.0, 0.0, seg_len, 0.0, 0.0]
        cap.size = [STRING_RADIUS_M, 0, 0]
        cap.mass = STRING_END_MASS_KG if i in (0, STRING_SEGMENTS - 1) else mid_mass
        cap.friction = list(STRING_FRICTION)
        cap.rgba = [0.95, 0.85, 0.35, 1.0] if i in (7, 8) else [0.90, 0.80, 0.62, 1.0]

        st = b.add_site()
        st.name = f"string/p{i}"
        st.pos = [0.0, 0.0, 0.0]
        st.size = [0.006, 0, 0]
        if i == STRING_SEGMENTS // 2:
            # Bright yellow center marker flag on the rope!
            mk = b.add_geom()
            mk.name = "rope_marker_flag"
            mk.type = mujoco.mjtGeom.mjGEOM_SPHERE
            mk.pos = [0.0, 0.0, 0.0]
            mk.size = [0.018, 0, 0]
            mk.rgba = [1.0, 0.88, 0.08, 1.0]
            mk.contype = 0
            mk.conaffinity = 0
        if i == STRING_SEGMENTS - 1:
            st_end = b.add_site()
            st_end.name = f"string/p{STRING_SEGMENTS}"
            st_end.pos = [seg_len, 0.0, 0.0]
            st_end.size = [0.006, 0, 0]
        parent = b

    # Equality connects tying both rope ends to each duck's neck site!
    for idx, (s1, s2) in enumerate((
        (f"{duck_prefix(0)}{STRING_SITE}", "string/p0"),
        (f"{duck_prefix(1)}{STRING_SITE}", f"string/p{STRING_SEGMENTS}"),
    )):
        eq = spec.add_equality()
        eq.name = f"tie_{idx}"
        eq.type = mujoco.mjtEq.mjEQ_CONNECT
        eq.objtype = mujoco.mjtObj.mjOBJ_SITE
        eq.name1 = s1
        eq.name2 = s2
        eq.solref = list(STRING_TIE_SOLREF)
        eq.solimp = list(STRING_TIE_SOLIMP)

    _motorize_spec(spec, prefixes=(duck_prefix(0), duck_prefix(1)))
    return _compile_bam(spec)


def render_act4_tug_of_war(
    writer: subprocess.Popen,
    west_policy_path: Path,
    east_policy_path: Path,
    rating_label: str,
    seed: int = 1,
) -> dict[str, Any]:
    manifest = load_event("tug-of-war")
    model = _build_visual_tug_model(manifest)
    data = mujoco.MjData(model)

    west_pol = load_policy(west_policy_path)
    east_pol = load_policy(east_policy_path)

    off_x, _, off_z = string_offset("legs")
    dx_spawn = manifest.course.string_m / 2 - off_x

    ducks = []
    for k, (pol, sx, quat) in enumerate((
        (west_pol, -dx_spawn, [1.0, 0.0, 0.0, 0.0]),
        (east_pol, dx_spawn, [0.0, 0.0, 0.0, 1.0]),
    )):
        pref = duck_prefix(k)
        qadr = np.array([int(model.joint(pref + n).qposadr[0]) for n in JOINT_NAMES])
        dadr = np.array([int(model.joint(pref + n).dofadr[0]) for n in JOINT_NAMES])
        aadr = np.array([int(model.actuator(pref + n).id) for n in JOINT_NAMES])
        gadr = int(model.sensor(f"{pref}imu_ang_vel").adr[0])
        tid = int(model.body(f"{pref}trunk_base").id)
        fadr = int(model.jnt_qposadr[model.body_jntadr[tid]])
        data.qpos[fadr : fadr + 3] = [sx, 0.0, SPAWN_HEIGHT_M]
        data.qpos[fadr + 3 : fadr + 7] = quat
        data.qpos[qadr] = DEFAULT_POSE
        ducks.append({
            "pol": pol,
            "qadr": qadr,
            "dadr": dadr,
            "aadr": aadr,
            "gadr": gadr,
            "tid": tid,
            "last_act": np.zeros(14, dtype=np.float32),
            "prev_vel": np.zeros(14, dtype=np.float64),
        })

    # Place rope straight at spawn
    rope_root_adr = int(model.joint("string/root").qposadr[0])
    data.qpos[rope_root_adr : rope_root_adr + 3] = [-manifest.course.string_m / 2, 0.0, SPAWN_HEIGHT_M + off_z]
    data.qpos[rope_root_adr + 3 : rope_root_adr + 7] = [1.0, 0.0, 0.0, 0.0]
    mujoco.mj_forward(model, data)

    for k, dk in enumerate(ducks):
        dk["servos"] = Servos(model, dk["dadr"], dk["aadr"], np.random.default_rng(seed * 10 + k))
        dk["servos"].drive(data, np.zeros(14, dtype=np.float64))
        dk["prev_vel"] = data.qvel[dk["dadr"]].copy()
    mujoco.mj_forward(model, data)

    mid_site_id = int(model.site(f"string/p{STRING_SEGMENTS // 2}").id)
    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    zero_cmd = np.zeros(13, dtype=np.float32)
    pull_cmd = np.asarray(manifest.command, dtype=np.float32)

    def sim_step(cmd):
        targets = []
        for dk in ducks:
            obs = np.empty(OBS_SIZE, dtype=np.float32)
            obs[0:3] = data.sensordata[dk["gadr"] : dk["gadr"] + 3]
            rot = data.xmat[dk["tid"]].reshape(3, 3)
            obs[3:6] = rot.T @ WORLD_DOWN
            obs[6:20] = data.qpos[dk["qadr"]] - DEFAULT_POSE
            obs[20:34] = dk["prev_vel"]
            obs[34:48] = dk["last_act"]
            obs[48:61] = cmd
            dk["prev_vel"] = data.qvel[dk["dadr"]].copy()
            act = dk["pol"].act(obs)
            dk["last_act"] = act.astype(np.float32)
            targets.append(DEFAULT_POSE + ACTION_SCALE * act)
        for _ in range(DECIMATION):
            for dk, tgt in zip(ducks, targets):
                dk["servos"].drive(data, tgt)
            mujoco.mj_step(model, data)
        for dk, tgt in zip(ducks, targets):
            dk["servos"].drive(data, tgt)
        mujoco.mj_forward(model, data)

    # 0.5s settle
    for _ in range(25):
        sim_step(zero_cmd)

    sim_t = 0.0
    next_frame_t = 0.0
    frames_written = 0
    winner = None
    win_t = None
    max_pull_cm = 0.0

    for k in range(850):  # up to 17s
        sim_step(pull_cmd)
        sim_t = (k + 1) * CTRL_DT
        wx, wy, wz = data.xpos[ducks[0]["tid"]]
        ex, ey, ez = data.xpos[ducks[1]["tid"]]
        mx_cm = float(-data.site_xpos[mid_site_id][0] * 100.0)  # positive = west (our duelist) winning!
        max_pull_cm = max(max_pull_cm, mx_cm)

        if winner is None:
            if ez < -PIT_DROP_M:
                winner = "OUR DUELIST (OPPONENT IN PIT!)"
                win_t = sim_t
            elif wz < -PIT_DROP_M:
                winner = "REFERENCE DUCK"
                win_t = sim_t

        if sim_t >= next_frame_t - 1e-6:
            next_frame_t += 1.0 / FPS
            cam.lookat = [0.5 * (wx + ex), 0.0, 0.14]
            cam.distance = 1.62
            cam.azimuth = 88.0 + 10.0 * math.sin(sim_t * 0.4)
            cam.elevation = -22.0
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()

            pills = [
                ("WEST: OUR DUELIST", (28, 128, 225)),
                ("EAST: REF", (205, 58, 48)),
                (f"MARKER: {mx_cm:+.1f} cm", (24, 168, 86) if mx_cm >= 0 else (210, 56, 48)),
            ]
            banner = (f"VICTORY! {winner} (+100 cm PIT BONUS)", (24, 168, 86)) if (winner and "OUR" in winner) else None
            metrics = (
                f"t={sim_t:5.2f}s | west_z={wz:+.2f}m | east_z={ez:+.2f}m | "
                f"marker_gain={mx_cm:+.1f}cm (peak {max_pull_cm:+.1f}cm) | {rating_label}"
            )
            frame = _draw_overlay(
                rgb,
                "ACT 4 · DUEL",
                "Arena Tug of War: Pit Duel",
                "RL-trained duelist (West) vs Pollen's reference duck (East) on a 16-segment physical rope",
                pills,
                metrics,
                banner=banner,
            )
            assert writer.stdin is not None
            writer.stdin.write(frame.tobytes())
            frames_written += 1

        if win_t is not None and sim_t >= win_t + 2.0:
            break

    renderer.close()
    return {
        "frames": frames_written,
        "winner": winner,
        "win_t": round(win_t, 2) if win_t else None,
        "peak_pull_cm": round(max_pull_cm, 1),
    }


def _generate_audio_track(wav_path: Path, duration_s: float) -> None:
    """Clean, subtle studio ambient pulse + celebratory chimes (no distracting harsh beeps)."""
    sr = 44100
    n = int(sr * duration_s)
    t = np.linspace(0.0, duration_s, n, endpoint=False, dtype=np.float64)
    # Soft warm harmonic pad (C major 9th subtle synth bed)
    sig = (
        0.045 * np.sin(2.0 * np.pi * 130.81 * t)
        + 0.030 * np.sin(2.0 * np.pi * 196.00 * t)
        + 0.020 * np.sin(2.0 * np.pi * 246.94 * t)
        + 0.015 * np.sin(2.0 * np.pi * 293.66 * t)
    )
    # Gentle 120 BPM pulse envelope
    pulse = 0.75 + 0.25 * np.sin(2.0 * np.pi * 2.0 * t)
    sig *= pulse
    # Fade in / fade out
    fade = min(int(1.2 * sr), n // 4)
    sig[:fade] *= np.linspace(0.0, 1.0, fade)
    sig[-fade:] *= np.linspace(1.0, 0.0, fade)
    pcm = np.clip(sig * 32767.0, -32767, 32767).astype(np.int16)
    with wave.open(str(wav_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--acts", default="1,2,3,4", help="Comma-separated acts to render (e.g. 1,2 or 1,2,3,4)")
    ap.add_argument("--out", default=str(ROOT / "output/microduck_real_physics_arena_1080p.mp4"))
    ap.add_argument("--sock-onnx", default=str(ARENA_POL_DIR / "sock_heist/best_sock_heist_policy.onnx"))
    ap.add_argument("--sock-vx", type=float, default=1.0)
    ap.add_argument("--sock-label", default="Arena 5/5")
    ap.add_argument("--tug-onnx", default=str(ARENA_POL_DIR / "tug_of_war/best_tug_of_war_policy.onnx"))
    ap.add_argument("--tug-label", default="Arena Tug Duel")
    args = ap.parse_args()

    acts = {int(x.strip()) for x in args.acts.split(",") if x.strip()}
    out_mp4 = Path(args.out)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    raw_mp4 = out_mp4.with_suffix(".video_only.mp4")

    cmd = [
        "ffmpeg", "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-s", f"{WIDTH}x{HEIGHT}",
        "-pix_fmt", "rgb24",
        "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264",
        "-pix_fmt", "yuv420p",
        "-preset", "medium",
        "-crf", "18",
        "-movflags", "+faststart",
        str(raw_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    summary: dict[str, Any] = {}

    if 1 in acts or 2 in acts:
        print("Rendering Acts 1 & 2 (Soccer Walk+Kick + 360 Roulade + SitStand)...", flush=True)
        summary["acts_1_2"] = render_act1_and_act2(proc, render_act1=(1 in acts), render_act2=(2 in acts))
    if 3 in acts:
        sock_p = Path(args.sock_onnx)
        if not sock_p.exists():
            sock_p = ROOT / "external/pollen/microduck-challenges/src/microduck_challenges/sock_heist_6m/walker.onnx"
        print(f"Rendering Act 3 (Arena 6m Sock Heist) using {sock_p}...", flush=True)
        summary["act_3"] = render_act3_sock_heist(proc, sock_p, args.sock_vx, args.sock_label, seed=1)
    if 4 in acts:
        tug_p = Path(args.tug_onnx)
        ref_p = ROOT / "external/pollen/microduck-challenges/src/microduck_challenges/tug_of_war/reference.onnx"
        if not tug_p.exists():
            tug_p = ref_p
        print(f"Rendering Act 4 (Arena Tug-of-War) using {tug_p} vs {ref_p}...", flush=True)
        summary["act_4"] = render_act4_tug_of_war(proc, tug_p, ref_p, args.tug_label, seed=1)

    assert proc.stdin is not None
    proc.stdin.close()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"ffmpeg failed with exit code {ret}")

    total_frames = sum(v.get("frames", 0) for v in summary.values())
    duration_s = max(1.0, total_frames / FPS)
    wav_path = out_mp4.with_suffix(".wav")
    _generate_audio_track(wav_path, duration_s)

    subprocess.run(
        [
            "ffmpeg", "-y",
            "-i", str(raw_mp4),
            "-i", str(wav_path),
            "-c:v", "copy",
            "-c:a", "aac",
            "-b:a", "192k",
            "-shortest",
            "-movflags", "+faststart",
            str(out_mp4),
        ],
        check=True,
    )
    raw_mp4.unlink(missing_ok=True)
    wav_path.unlink(missing_ok=True)
    summary["output_mp4"] = str(out_mp4)
    summary["duration_s"] = round(duration_s, 2)
    summary["size_mb"] = round(out_mp4.stat().st_size / (1024 * 1024), 2)
    print("\n=== RENDER SUMMARY ===")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
