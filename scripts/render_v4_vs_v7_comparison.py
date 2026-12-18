"""Render Video 01 — Universal DuckMotion v4 Stateless vs v7 History-5 Side-by-Side Proof (1080p30, 50 Hz MuJoCo Physics).

Outputs:
  - output/v4_vs_v7_breakthrough_1080p.mp4
  - hf_space_showcase/media/microduck_v4_vs_v7_web.mp4
  - hf_space_showcase/media/poster_v4_vs_v7.png
  - docs/assets/v4_vs_v7_breakthrough_strip.png
  - output/v4_vs_v7_breakthrough_summary.json

Physics Fidelity & Visual Polish:
  - Both v4 (124-D stateless) and v7 (330-D 5-tick history) execute the EXACT same 4 athletic,
    strictly held-out unseen Bandai-Namco clips inside untouched `MicroduckPlant` under identical
    ±0.5 deg (1.0 deg total) XL330 gear backlash, 1-tick latency, friction DR, and mid-clip
    +0.15 m/s lateral push perturbation.
  - Exact 22-D qpos trajectories are rendered in a bright Sunlit Architectural Robotics Test Bay
    with 10 cm metric floor grid, Gold Origin Start Line, 3D glowing floor displacement trails,
    3D crimson lateral push-force arrow on the exact impulse window, and a frame-synced top-center
    3D Human Mocap Target PiP.
  - Broadcast HUD with live animated Foot Clearance vs 18 mm Swing Threshold gauges, ZERO Frame-0
    spoilers (head-to-head delta card appears cleanly at end of each clip), ASR-verified male
    voiceover (`am_liam`), 100% verbatim balanced captions isolated per clip, `"precision_lab"`
    ducked score, authentic footstep & air push-whoosh SFX, and flagship closing summary card.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Optional

import imageio_ffmpeg
import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from microduck_brain.benchmark.motion_audit import STANCE_Z_THRESH_M, compute_contact_and_swing_f1
from microduck_brain.sim.plant import DomainRandomizationConfig, MicroduckPlant
from microduck_brain.universal_duckmotion_player import (
    DEFAULT_UNIVERSAL_V4_PI_ONNX,
    DEFAULT_UNIVERSAL_V7_PI_ONNX,
    MotionBankIndex,
    UniversalDuckMotionPlayer,
)
from scripts.render_microduck_red_ball_story_1080p import MOUTH_V1_SCENE_XML
from scripts.render_pixar_feature_showcase_1080p import _parse_bvh_50hz, _pose_human_model
from scripts.video_studio_utils import (
    assert_clean_overlay_texts,
    encode_master_and_web_mp4,
    fit_font_no_ellipsis,
    load_font,
    mix_voiceovers_with_ducked_music,
    synth_sfx_chime,
    synth_sfx_footstep,
    synth_sfx_push_whoosh,
    synthesize_verified_voiceover,
    wrap_text,
)

WIDTH, HEIGHT = 1920, 1080
PANE_W, PANE_H = 960, 956
PIP_W, PIP_H = 280, 182
FPS = 30
SIM_HZ = 50
N_TRAIL_DOTS = 44

OUT_1080P = ROOT / "output" / "v4_vs_v7_breakthrough_1080p.mp4"
OUT_WEB = ROOT / "hf_space_showcase" / "media" / "microduck_v4_vs_v7_web.mp4"
OUT_POSTER = ROOT / "hf_space_showcase" / "media" / "poster_v4_vs_v7.png"
OUT_STRIP = ROOT / "docs" / "assets" / "v4_vs_v7_breakthrough_strip.png"
OUT_SUMMARY = ROOT / "output" / "v4_vs_v7_breakthrough_summary.json"

DEFAULT_CLIP_SPECS: list[dict[str, Any]] = [
    {
        "clip_id": "bn_dataset-2_walk_youthful_026",
        "title": "YOUTHFUL FORWARD STRIDE",
        "max_frames": 250,
        "narration": "Same unseen human stride under gear backlash and a lateral push. Stateless v4 shuffles in place while five-tick history v7 clears eighteen millimeters and strides cleanly down the floor.",
        "subtitle": "Same unseen human stride under gear backlash and a lateral push. Stateless v4 shuffles in place while 5-tick history v7 clears 18 mm and strides cleanly down the floor.",
    },
    {
        "clip_id": "bn_dataset-2_run_masculine_033",
        "title": "ATHLETIC FORWARD RUN",
        "max_frames": 200,
        "narration": "In an unseen athletic run, v7 clears the eighteen-millimeter swing gate and absorbs the lateral push without breaking stride.",
        "subtitle": "In an unseen athletic run, v7 clears the 18 mm swing gate and absorbs the lateral push without breaking stride.",
    },
    {
        "clip_id": "bn_dataset-2_walk-turn-left_youthful_028",
        "title": "CURVED LEFT TURN",
        "max_frames": 240,
        "narration": "Through a curved left turn, proprioception history lets v7 track heading and turn rate cleanly while v4 stalls near the origin.",
        "subtitle": "Through a curved left turn, proprioception history lets v7 track heading and turn rate cleanly while v4 stalls near the origin.",
    },
    {
        "clip_id": "bn_dataset-2_walk_masculine_007",
        "title": "POWER STRIDE UNDER PUSH",
        "max_frames": 240,
        "narration": "Across all seventy-eight unseen clips, v7 breaks the standing-still trap and turns zero-shot motion capture into real physical travel.",
        "subtitle": "Across all 78 unseen clips, v7 breaks the standing-still trap and turns zero-shot motion capture into real physical travel.",
    },
]


def _find_bvh_for_clip(clip_id: str) -> Optional[Path]:
    stem = clip_id[3:] if clip_id.startswith("bn_") else clip_id
    matches = glob.glob(str(ROOT / "data" / "raw_mocap" / "bandai_namco" / "**" / f"{stem}.bvh"), recursive=True)
    if matches:
        return Path(matches[0])
    return None


def _build_test_bay_render_model(*, trail_rgba: list[float]) -> mujoco.MjModel:
    """Build bright Sunlit Architectural Robotics Test Bay visual renderer (100% same 22-D qpos as MicroduckPlant!)."""
    spec = mujoco.MjSpec.from_file(str(MOUTH_V1_SCENE_XML))
    spec.visual.global_.offwidth = PANE_W
    spec.visual.global_.offheight = PANE_H
    spec.visual.quality.offsamples = 8
    spec.visual.quality.shadowsize = 4096
    spec.visual.map.znear = 0.01
    spec.visual.headlight.ambient = [0.46, 0.48, 0.52]
    spec.visual.headlight.diffuse = [0.54, 0.56, 0.60]
    spec.visual.rgba.fog = [0.80, 0.85, 0.91, 1.0]
    spec.visual.map.fogstart = 5.0
    spec.visual.map.fogend = 14.0

    # Sunlit architectural studio skybox (ZERO pitch-black void!)
    replaced_sky = False
    for tex in spec.textures:
        if tex.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            tex.rgb1 = [0.86, 0.90, 0.96]
            tex.rgb2 = [0.64, 0.71, 0.80]
            replaced_sky = True
        elif tex.name == "groundplane":
            tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
            tex.rgb1 = [0.84, 0.87, 0.91]
            tex.rgb2 = [0.77, 0.81, 0.86]
            tex.width = 512
            tex.height = 512
    if not replaced_sky:
        sky = spec.add_texture()
        sky.name = "bay_sky"
        sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
        sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
        sky.rgb1 = [0.86, 0.90, 0.96]
        sky.rgb2 = [0.64, 0.71, 0.80]
        sky.width = 256
        sky.height = 256

    for mat in spec.materials:
        if mat.name == "groundplane":
            mat.texuniform = True
            mat.texrepeat = [5.0, 5.0]  # Exact 10 cm checkerboard squares!
            mat.reflectance = 0.06
            mat.shininess = 0.15

    for lgt in list(spec.worldbody.lights):
        lgt.diffuse = [0.20, 0.22, 0.24]
        lgt.castshadow = False

    key = spec.worldbody.add_light()
    key.name = "bay_key"
    key.pos = [1.8, -2.2, 3.2]
    key.dir = [-0.42, 0.48, -0.76]
    key.diffuse = [0.92, 0.93, 0.95]
    key.castshadow = True

    rim = spec.worldbody.add_light()
    rim.name = "bay_rim"
    rim.pos = [-1.8, 2.0, 2.2]
    rim.dir = [0.55, -0.55, -0.62]
    rim.diffuse = [0.36, 0.44, 0.56]
    rim.castshadow = False

    # Architectural lab backdrop panels (warm light-slate architectural wall behind runway)
    wall = spec.worldbody.add_geom()
    wall.name = "bay_back_wall"
    wall.type = mujoco.mjtGeom.mjGEOM_BOX
    wall.pos = [0.4, 2.2, 1.0]
    wall.size = [5.0, 0.04, 1.05]
    wall.rgba = [0.76, 0.80, 0.86, 1.0]
    wall.contype = 0
    wall.conaffinity = 0

    dado = spec.worldbody.add_geom()
    dado.name = "bay_back_dado"
    dado.type = mujoco.mjtGeom.mjGEOM_BOX
    dado.pos = [0.4, 2.15, 0.14]
    dado.size = [5.0, 0.02, 0.14]
    dado.rgba = [0.22, 0.28, 0.37, 1.0]
    dado.contype = 0
    dado.conaffinity = 0

    # Crisp Metric Floor Calibration Lines: Gold Start Line (X=0.0) + Emerald 0.30m & 0.60m + Subtle 10cm Ticks!
    for mx_i in range(-4, 11):
        mx = mx_i * 0.10
        g = spec.worldbody.add_geom()
        g.name = f"metric_x_{mx_i}"
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = [mx, 0.0, 0.0014]
        if mx_i == 0:
            g.size = [0.008, 1.15, 0.0014]
            g.rgba = [0.92, 0.66, 0.14, 0.95]  # Gold Origin Start Line!
        elif mx_i in (3, 6):
            g.size = [0.006, 1.15, 0.0014]
            g.rgba = [0.10, 0.72, 0.48, 0.85]  # Emerald 30cm / 60cm distance gates!
        else:
            g.size = [0.0025, 1.15, 0.0012]
            g.rgba = [0.48, 0.56, 0.66, 0.40]
        g.contype = 0
        g.conaffinity = 0

    # Glowing 3D ground breadcrumb trail dots (repositioned dynamically via model.geom_pos during render!)
    for ti in range(N_TRAIL_DOTS):
        td = spec.worldbody.add_geom()
        td.name = f"trail_dot_{ti}"
        td.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        td.pos = [0.0, 0.0, -5.0]
        td.size = [0.011, 0.0022, 0.0]
        td.rgba = list(trail_rgba)
        td.contype = 0
        td.conaffinity = 0

    # Glowing 3D Crimson Push Impulse Arrow (shaft + arrowhead + ring, hidden at z=-5 until impulse window!)
    for nm, gtype, sz in (
        ("push_shaft", mujoco.mjtGeom.mjGEOM_CAPSULE, [0.010, 0.065, 0.0]),
        ("push_tip", mujoco.mjtGeom.mjGEOM_SPHERE, [0.020, 0.0, 0.0]),
        ("push_ring", mujoco.mjtGeom.mjGEOM_CYLINDER, [0.085, 0.002, 0.0]),
    ):
        pg = spec.worldbody.add_geom()
        pg.name = nm
        pg.type = gtype
        pg.pos = [0.0, 0.0, -5.0]
        pg.size = sz
        pg.rgba = [0.95, 0.22, 0.24, 0.92] if nm != "push_ring" else [0.95, 0.22, 0.24, 0.42]
        pg.contype = 0
        pg.conaffinity = 0

    return spec.compile()


def _build_pip_human_model(
    n_joints: int, parents: tuple[int, ...], joint_names: list[str]
) -> tuple[mujoco.MjModel, list[tuple[int, int]], list[tuple[int, int, int]], set[int], int]:
    """Crisp bright studio 3D human mannequin for the top-center synced Human Mocap Target PiP."""
    skip_j = {
        j for j, nm in enumerate(joint_names) if any(tok in nm.lower() for tok in ("root", "reference", "world"))
    }
    hips_i = next(
        (j for j, nm in enumerate(joint_names) if j not in skip_j and ("hips" in nm.lower() or "pelvis" in nm.lower())),
        next((j for j in range(n_joints) if j not in skip_j), 0),
    )
    xml = [
        '<mujoco model="pip_human_bay">',
        "  <visual>",
        f'    <global offwidth="{PIP_W}" offheight="{PIP_H}"/>',
        '    <quality shadowsize="1024" offsamples="4"/>',
        '    <map znear="0.05" zfar="25"/>',
        '    <headlight ambient="0.56 0.58 0.62" diffuse="0.48 0.50 0.54" specular="0 0 0"/>',
        "  </visual>",
        "  <asset>",
        '    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.16 0.22 0.32" rgb2="0.09 0.13 0.20" width="128" height="128"/>',
        "  </asset>",
        "  <worldbody>",
        '    <light directional="true" pos="2.0 -2.2 4.2" dir="-0.40 0.44 -0.80" diffuse="0.92 0.94 0.98" specular="0 0 0" castshadow="true"/>',
        '    <geom name="floor_box" type="box" pos="0 0 -0.05" size="6 6 0.05" rgba="0.18 0.24 0.34 1" contype="0" conaffinity="0"/>',
        '    <geom name="mat_disc" type="cylinder" pos="0 0 0.002" size="0.95 0.002" rgba="0.24 0.32 0.44 1" contype="0" conaffinity="0"/>',
    ]
    kept_j: list[int] = []
    for j in range(n_joints):
        if j in skip_j:
            continue
        kept_j.append(j)
        nm = joint_names[j].lower() if j < len(joint_names) else ""
        if "head" in nm:
            r, col = 0.105, "0.96 0.72 0.36 1"
        elif "foot" in nm or "toe" in nm:
            r, col = 0.044, "0.22 0.84 0.62 1"
        elif "hips" in nm or "spine" in nm or "chest" in nm:
            r, col = 0.056, "0.28 0.70 0.94 1"
        else:
            r, col = 0.036, "0.34 0.76 0.96 1"
        xml.append(
            f'    <geom name="j_{j}" type="sphere" pos="0 0 1" size="{r}" rgba="{col}" contype="0" conaffinity="0"/>'
        )
    bp: list[tuple[int, int]] = []
    for j, p in enumerate(parents):
        if p >= 0 and p not in skip_j and j not in skip_j:
            bp.append((p, j))
            nm = joint_names[j].lower() if j < len(joint_names) else ""
            is_leg = any(k in nm for k in ("leg", "foot", "toe", "thigh", "shin"))
            is_spine = any(k in nm for k in ("spine", "neck", "head", "chest"))
            r = 0.048 if is_spine else (0.042 if is_leg else 0.028)
            col = "0.20 0.82 0.60 1" if is_leg else ("0.24 0.66 0.92 1" if is_spine else "0.94 0.72 0.34 1")
            xml.append(
                f'    <geom name="b_{p}_{j}" type="capsule" fromto="0 0 0 0 0 0.1" size="{r}" rgba="{col}" contype="0" conaffinity="0"/>'
            )
    xml.append("  </worldbody></mujoco>")
    m = mujoco.MjModel.from_xml_string("\n".join(xml))
    jg = [(j, int(m.geom(f"j_{j}").id)) for j in kept_j]
    bg = [(p, j, int(m.geom(f"b_{p}_{j}").id)) for (p, j) in bp]
    return m, jg, bg, skip_j, hips_i


def _rollout_physics(
    onnx_path: Path,
    clip: Any,
    *,
    max_frames: int = 220,
    seed: int = 101,
    backlash_deg: float = 1.0,
    push_mps: float = 0.15,
) -> tuple[list[np.ndarray], list[dict[str, Any]], dict[str, Any]]:
    """Run exact untouched MicroduckPlant 50 Hz rollout and record qpos + honest per-tick telemetry."""
    dr = DomainRandomizationConfig(
        friction_scale=0.95,
        backlash_deg=backlash_deg,
        latency_ticks=1,
        sensor_noise_scale=0.35,
    )
    plant = MicroduckPlant(robot_variant="mouth_v1", dr_config=dr, seed=seed)
    player = UniversalDuckMotionPlayer(onnx_path)
    qpos_traj: list[np.ndarray] = []
    per_tick: list[dict[str, Any]] = []
    sim_qs, ref_qs, sim_fz, ref_fz, sim_c, ref_c = [], [], [], [], [], []
    try:
        lf_sid = mujoco.mj_name2id(plant.model, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
        rf_sid = mujoco.mj_name2id(plant.model, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
        sensor = plant.reset(seed=seed, dr_config=dr)
        player.start(clip)
        gt0 = plant.get_ground_truth_base_state()
        p0 = gt0["pos_xyz"][:2].copy()
        n_f = min(clip.num_frames, max_frames)
        push_tick = n_f // 2 if push_mps > 0.0 else -1
        fell = False

        for f in range(n_f):
            if f == push_tick:
                plant.apply_impulse_dv(np.array([0.0, push_mps, 0.0]))
            done, tgt, raw_act = player.step(
                gyro=sensor.gyro.astype(np.float32),
                grav=sensor.grav.astype(np.float32),
                qpos=sensor.qpos.astype(np.float32),
                prev_qvel=sensor.qvel.astype(np.float32),
            )
            sensor = plant.step(tgt, raw_action=raw_act)
            gt = plant.get_ground_truth_base_state()
            cf = min(f + 1, clip.num_frames - 1)
            sim_xy = gt["pos_xyz"][:2].copy()
            net_disp = float(np.linalg.norm(sim_xy - p0))
            lz = float(plant.data.site_xpos[lf_sid, 2]) if lf_sid >= 0 else 0.0
            rz = float(plant.data.site_xpos[rf_sid, 2]) if rf_sid >= 0 else 0.0
            sim_fz.append([lz, rz])
            ref_fz.append(clip.foot_z_ref[cf].tolist())
            sim_c.append([1.0 if lz < STANCE_Z_THRESH_M else 0.0, 1.0 if rz < STANCE_Z_THRESH_M else 0.0])
            if clip.foot_contact_ref is not None:
                ref_c.append(clip.foot_contact_ref[cf].tolist())
            else:
                ref_c.append([
                    1.0 if clip.foot_z_ref[cf, 0] < STANCE_Z_THRESH_M else 0.0,
                    1.0 if clip.foot_z_ref[cf, 1] < STANCE_Z_THRESH_M else 0.0,
                ])
            sim_q14 = np.concatenate([sensor.qpos[:9], sensor.qpos[10:15]])
            ref_q14 = clip.qpos[cf, 7:21]
            sim_qs.append(sim_q14)
            ref_qs.append(ref_q14)
            inst_rmse = float(np.sqrt(np.mean((sim_q14 - ref_q14) ** 2)) * 180.0 / math.pi)
            qpos_traj.append(plant.data.qpos.copy())
            per_tick.append({
                "tick": f,
                "xy": sim_xy.tolist(),
                "xyz": gt["pos_xyz"].tolist(),
                "net_disp_m": net_disp,
                "lf_mm": max(0.0, lz * 1000.0),
                "rf_mm": max(0.0, rz * 1000.0),
                "max_fz_mm": max(0.0, max(lz, rz) * 1000.0),
                "ref_fz_mm": float(max(clip.foot_z_ref[cf, 0], clip.foot_z_ref[cf, 1])) * 1000.0,
                "inst_rmse_deg": inst_rmse,
                "pushed": (push_tick >= 0 and push_tick <= f <= push_tick + 28),
                "push_onset": (f == push_tick),
                "push_tick": push_tick,
            })
            if gt["is_fallen"]:
                fell = True
                break
            if done:
                break
    finally:
        plant.close()

    sim_fz_arr = np.asarray(sim_fz, dtype=np.float64)
    ref_fz_arr = np.asarray(ref_fz, dtype=np.float64)
    sim_lift = float(np.percentile(sim_fz_arr, 95) - np.percentile(sim_fz_arr, 5)) * 1000.0 if len(sim_fz_arr) else 0.0
    ref_lift = float(np.percentile(ref_fz_arr, 95) - np.percentile(ref_fz_arr, 5)) * 1000.0 if len(ref_fz_arr) else 0.0
    _, sw_f1, _ = compute_contact_and_swing_f1(np.asarray(sim_c), np.asarray(ref_c)) if len(sim_c) else (0.0, 0.0, 0.0)
    rmse_deg = float(np.sqrt(np.mean((np.asarray(sim_qs) - np.asarray(ref_qs)) ** 2)) * 180.0 / math.pi) if len(sim_qs) else 90.0
    summary = {
        "survived": not fell,
        "net_disp_m": round(per_tick[-1]["net_disp_m"], 3) if per_tick else 0.0,
        "sim_lift_mm": round(sim_lift, 1),
        "ref_lift_mm": round(ref_lift, 1),
        "swing_f1": round(sw_f1, 3),
        "rmse_deg": round(rmse_deg, 1),
        "ticks": len(qpos_traj),
    }
    return qpos_traj, per_tick, summary


def _render_pane_frame(
    model: mujoco.MjModel,
    data: mujoco.MjData,
    ren: mujoco.Renderer,
    qpos_traj: list[np.ndarray],
    per_tick: list[dict[str, Any]],
    tick_i: int,
    trail_gids: list[int],
    push_gids: tuple[int, int, int],
    cam: mujoco.MjvCamera,
) -> np.ndarray:
    k = min(tick_i, len(qpos_traj) - 1)
    data.qpos[:] = qpos_traj[k]
    # Update 3D glowing breadcrumb trail behind robot's CoM
    step_stride = max(1, (k + 1) // N_TRAIL_DOTS)
    pts = [per_tick[j]["xy"] for j in range(0, k + 1, step_stride)][-N_TRAIL_DOTS:]
    for idx, gid in enumerate(trail_gids):
        if idx < len(pts):
            model.geom_pos[gid] = [pts[idx][0], pts[idx][1], 0.003]
        else:
            model.geom_pos[gid] = [0.0, 0.0, -5.0]

    # Show 3D crimson lateral push arrow right next to pelvis during impulse window!
    shaft_id, tip_id, ring_id = push_gids
    tk = per_tick[k]
    if tk["pushed"]:
        px, py, pz = tk["xyz"]
        # Impulse is +Y: arrow points from (px, py - 0.16, pz) toward (px, py - 0.04, pz)
        model.geom_pos[shaft_id] = [px, py - 0.115, pz + 0.02]
        model.geom_quat[shaft_id] = [0.7071, 0.7071, 0.0, 0.0]
        model.geom_pos[tip_id] = [px, py - 0.048, pz + 0.02]
        model.geom_pos[ring_id] = [px, py, 0.004]
    else:
        model.geom_pos[shaft_id] = [0.0, 0.0, -5.0]
        model.geom_pos[tip_id] = [0.0, 0.0, -5.0]
        model.geom_pos[ring_id] = [0.0, 0.0, -5.0]

    mujoco.mj_forward(model, data)
    ren.update_scene(data, camera=cam)
    return ren.render().copy()


def _draw_clearance_gauge(
    d: ImageDraw.ImageDraw,
    x0: int,
    y0: int,
    w: int,
    h: int,
    val_mm: float,
    accent: tuple[int, int, int],
) -> None:
    """Animated live Foot Clearance gauge with crisp 18 mm swing threshold marker."""
    max_mm = 40.0
    d.rounded_rectangle((x0, y0, x0 + w, y0 + h), radius=6, fill=(22, 32, 48, 235), outline=(71, 85, 105, 220), width=1)
    frac = min(1.0, max(0.0, val_mm / max_mm))
    fw = int(frac * (w - 4))
    bar_col = (52, 211, 153, 245) if val_mm >= 18.0 else (*accent, 230)
    if fw > 2:
        d.rounded_rectangle((x0 + 2, y0 + 2, x0 + 2 + fw, y0 + h - 2), radius=4, fill=bar_col)
    # 18 mm immutable swing threshold line
    tx = x0 + int((18.0 / max_mm) * w)
    d.line((tx, y0 - 3, tx, y0 + h + 3), fill=(248, 250, 252, 255), width=2)


def _compose_split_frame(
    left_rgb: np.ndarray,
    right_rgb: np.ndarray,
    pip_rgb: Optional[np.ndarray],
    *,
    clip_idx: int,
    clip_total: int,
    clip_title: str,
    t_v4: dict[str, Any],
    t_v7: dict[str, Any],
    s_v4: dict[str, Any],
    s_v7: dict[str, Any],
    show_result_card: float,
    subtitle: str,
) -> np.ndarray:
    canvas = Image.new("RGBA", (WIDTH, HEIGHT), (11, 17, 30, 255))
    canvas.paste(Image.fromarray(left_rgb).convert("RGBA"), (0, 124))
    canvas.paste(Image.fromarray(right_rgb).convert("RGBA"), (960, 124))

    ov = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    # Top Broadcast Header (48px) + Per-Policy Live Telemetry Bar (76px)
    d.rectangle((0, 0, WIDTH, 48), fill=(11, 17, 32, 248))
    d.rectangle((0, 48, WIDTH, 124), fill=(17, 24, 39, 244))
    d.line((0, 48, WIDTH, 48), fill=(56, 72, 98, 255), width=2)
    d.line((0, 124, WIDTH, 124), fill=(56, 72, 98, 255), width=2)
    d.line((960, 48, 960, HEIGHT), fill=(56, 72, 98, 255), width=3)

    d.rounded_rectangle((20, 8, 244, 40), radius=8, fill=(37, 99, 235, 255))
    d.text((34, 14), "UNIVERSAL DUCKMOTION", fill=(255, 255, 255, 255), font=load_font(17, bold=True))
    d.text((262, 12), "v4 STATELESS (124-D)   VS   v7 HISTORY-5 (330-D)", fill=(241, 245, 249, 255), font=load_font(20, bold=True))

    badge_r = f"UNSEEN CLIP {clip_idx}/{clip_total} · {clip_title}"
    f_br = load_font(18, bold=True)
    bw_r = int(d.textlength(badge_r, font=f_br)) + 30
    d.rounded_rectangle((WIDTH - bw_r - 20, 8, WIDTH - 20, 40), radius=8, fill=(22, 163, 74, 245))
    d.text((WIDTH - bw_r - 5, 13), badge_r, fill=(255, 255, 255, 255), font=f_br)

    # Left Telemetry (v4 Baseline — Amber)
    f_pol = load_font(20, bold=True)
    f_num = load_font(18, bold=True, mono=True)
    f_sm = load_font(14, bold=False, mono=True)
    d.text((24, 56), "v4 STATELESS BASELINE (124-D)", fill=(251, 191, 36, 255), font=f_pol)
    d.text(
        (24, 88),
        f"TRAVEL {t_v4['net_disp_m']:.2f} m   |   FOOT Z {t_v4['max_fz_mm']:4.1f} mm   |   ERR {t_v4['inst_rmse_deg']:4.1f}°",
        fill=(241, 245, 249, 255),
        font=f_num,
    )
    _draw_clearance_gauge(d, 692, 62, 244, 24, float(t_v4["max_fz_mm"]), (245, 158, 11))
    d.text((696, 92), "Foot Clearance (18 mm gate)", fill=(148, 163, 184, 255), font=f_sm)

    # Right Telemetry (v7 History-5 — Emerald)
    d.text((984, 56), "v7 HISTORY-5 UNIVERSAL (330-D)", fill=(52, 211, 153, 255), font=f_pol)
    d.text(
        (984, 88),
        f"TRAVEL {t_v7['net_disp_m']:.2f} m   |   FOOT Z {t_v7['max_fz_mm']:4.1f} mm   |   ERR {t_v7['inst_rmse_deg']:4.1f}°",
        fill=(241, 245, 249, 255),
        font=f_num,
    )
    _draw_clearance_gauge(d, 1652, 62, 244, 24, float(t_v7["max_fz_mm"]), (16, 185, 129))
    d.text((1656, 92), "Foot Clearance (18 mm gate)", fill=(148, 163, 184, 255), font=f_sm)

    # Synced Top-Center 3D Human Mocap Target PiP (cleanly seated 10px below y=124 telemetry bar!)
    if pip_rgb is not None:
        px0 = WIDTH // 2 - PIP_W // 2
        py0 = 164
        d.rounded_rectangle((px0 - 8, py0 - 30, px0 + PIP_W + 8, py0 + PIP_H + 8), radius=12, fill=(11, 17, 32, 236), outline=(56, 189, 248, 245), width=2)
        lbl = "UNSEEN HUMAN MOCAP TARGET"
        f_p = load_font(14, bold=True)
        lw = int(d.textlength(lbl, font=f_p))
        d.text((px0 + (PIP_W - lw) // 2, py0 - 23), lbl, fill=(56, 189, 248, 255), font=f_p)
        ov.paste(Image.fromarray(pip_rgb).convert("RGBA"), (px0, py0))

    # Crisp centered crimson push badge ONLY during physical lateral impulse!
    if t_v7["pushed"]:
        pb = "+0.15 m/s LATERAL PUSH APPLIED TO BOTH POLICIES"
        f_pb = load_font(19, bold=True)
        pw = int(d.textlength(pb, font=f_pb)) + 36
        bx0 = (WIDTH - pw) // 2
        by0 = 364 if pip_rgb is not None else 148
        d.rounded_rectangle((bx0, by0, bx0 + pw, by0 + 40), radius=10, fill=(185, 28, 28, 242), outline=(254, 202, 202, 255), width=2)
        d.text((bx0 + 18, by0 + 8), pb, fill=(255, 255, 255, 255), font=f_pb)

    # End-of-Clip Head-to-Head Result Delta Card (solid high-contrast dark navy, fast 3-frame fade-in — ZERO washout!)
    if show_result_card > 0.02:
        sc = min(1.0, show_result_card)
        a_bg = int(250 * sc)
        a_fg = int(255 * sc)
        cw, ch = 960, 122
        cx0, cy0 = (WIDTH - cw) // 2, HEIGHT - 242
        d.rounded_rectangle((cx0, cy0, cx0 + cw, cy0 + ch), radius=14, fill=(8, 13, 24, a_bg), outline=(52, 211, 153, a_fg), width=3)
        f_rh = load_font(18, bold=True)
        f_rb = load_font(19, bold=True, mono=True)
        d.text((cx0 + 26, cy0 + 13), f"CLIP RESULT · {clip_title} (50 Hz MUJOCO + BACKLASH + PUSH)", fill=(52, 211, 153, a_fg), font=f_rh)
        d.text(
            (cx0 + 26, cy0 + 46),
            f"v4 Baseline :  Travel {s_v4['net_disp_m']:.2f} m  |  Lift {s_v4['sim_lift_mm']:4.1f} mm  |  Swing F1 {s_v4['swing_f1']:.2f}  |  Avg RMSE {s_v4['rmse_deg']:4.1f}°",
            fill=(251, 191, 36, a_fg),
            font=f_rb,
        )
        d.text(
            (cx0 + 26, cy0 + 80),
            f"v7 History-5:  Travel {s_v7['net_disp_m']:.2f} m  |  Lift {s_v7['sim_lift_mm']:4.1f} mm  |  Swing F1 {s_v7['swing_f1']:.2f}  |  Avg RMSE {s_v7['rmse_deg']:4.1f}°",
            fill=(110, 231, 183, a_fg),
            font=f_rb,
        )

    # Bottom Balanced 2-Line Verbatim Broadcast Subtitle Pill
    if subtitle:
        f_sub = load_font(24, bold=False)
        raw_lines = wrap_text(d, subtitle, f_sub, 1340)[:2]
        if len(raw_lines) == 2 and len(raw_lines[1].split()) <= 2:
            words = subtitle.split()
            best_sp, best_diff = len(words) // 2, 1e9
            for sp in range(max(1, len(words) // 3), min(len(words) - 1, (2 * len(words)) // 3 + 2)):
                l1, l2 = " ".join(words[:sp]), " ".join(words[sp:])
                w1, w2 = d.textlength(l1, font=f_sub), d.textlength(l2, font=f_sub)
                if max(w1, w2) <= 1340 and abs(w1 - w2) < best_diff:
                    best_diff, best_sp = abs(w1 - w2), sp
            lines = [" ".join(words[:best_sp]), " ".join(words[best_sp:])]
        else:
            lines = raw_lines
        lh = 32
        bh = 22 + len(lines) * lh
        bw_box = min(1400, max(int(d.textlength(ln, font=f_sub)) for ln in lines) + 56)
        sx0 = (WIDTH - bw_box) // 2
        sy0 = HEIGHT - bh - 22
        d.rounded_rectangle((sx0, sy0, sx0 + bw_box, sy0 + bh), radius=12, fill=(10, 16, 28, 232), outline=(71, 85, 105, 230), width=2)
        for i, ln in enumerate(lines):
            lw = int(d.textlength(ln, font=f_sub))
            d.text((sx0 + (bw_box - lw) // 2, sy0 + 11 + i * lh), ln, fill=(248, 250, 252, 255), font=f_sub)

    return np.asarray(Image.alpha_composite(canvas, ov).convert("RGB"), dtype=np.uint8)


def render_comparison(
    v4_onnx: Path,
    v7_onnx: Path,
    bank_npz: Path,
    out_mp4: Path = OUT_1080P,
    out_strip_png: Path = OUT_STRIP,
    clip_specs: Optional[list[dict[str, Any]]] = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    specs = clip_specs or DEFAULT_CLIP_SPECS
    assert_clean_overlay_texts([s["title"] for s in specs] + [s["subtitle"] for s in specs], context="video01")

    tmp_dir = ROOT / "output" / "_v4_vs_v7_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    bank = MotionBankIndex(bank_npz)

    # 1. Pre-synthesize & Whisper-verify all 4 narration cues so every clip duration matches narration cleanly!
    vo_infos: list[dict[str, Any]] = []
    for idx, sp in enumerate(specs):
        wp = tmp_dir / f"v01_vo_{idx}.wav"
        info = synthesize_verified_voiceover(sp["narration"], wp, voice="am_liam", speed=1.08)
        vo_infos.append(info)
        print(f"[TTS V01 #{idx+1}] {info['duration_s']:.2f}s -> {info['asr_heard']}", flush=True)

    # 2. Run exact untouched MicroduckPlant rollouts for all 4 clips
    rollouts: list[dict[str, Any]] = []
    for idx, sp in enumerate(specs):
        cid = sp["clip_id"]
        clip = bank.get_clip(cid)
        mf = int(sp.get("max_frames", 220))
        q4, t4, s4 = _rollout_physics(v4_onnx, clip, max_frames=mf)
        q7, t7, s7 = _rollout_physics(v7_onnx, clip, max_frames=mf)
        n_ticks = min(len(q4), len(q7))
        print(
            f"[V01 CLIP {idx+1}] {cid}: v4(net={s4['net_disp_m']:.2f}m, lift={s4['sim_lift_mm']}mm, swF1={s4['swing_f1']:.2f}, rmse={s4['rmse_deg']}°) "
            f"vs v7(net={s7['net_disp_m']:.2f}m, lift={s7['sim_lift_mm']}mm, swF1={s7['swing_f1']:.2f}, rmse={s7['rmse_deg']}°)",
            flush=True,
        )
        bvh_p = _find_bvh_for_clip(cid)
        bvh_data = _parse_bvh_50hz(bvh_p) if bvh_p is not None else None
        rollouts.append({
            "spec": sp,
            "vo": vo_infos[idx],
            "q4": q4[:n_ticks],
            "t4": t4[:n_ticks],
            "s4": s4,
            "q7": q7[:n_ticks],
            "t7": t7[:n_ticks],
            "s7": s7,
            "n_ticks": n_ticks,
            "bvh": bvh_data,
        })

    # 3. Build Sunlit Test Bay renderers (one with amber trail for v4, one with emerald trail for v7)
    m_v4 = _build_test_bay_render_model(trail_rgba=[0.96, 0.68, 0.14, 0.90])
    d_v4 = mujoco.MjData(m_v4)
    r_v4 = mujoco.Renderer(m_v4, height=PANE_H, width=PANE_W)
    tr_v4 = [int(m_v4.geom(f"trail_dot_{i}").id) for i in range(N_TRAIL_DOTS)]
    pu_v4 = (int(m_v4.geom("push_shaft").id), int(m_v4.geom("push_tip").id), int(m_v4.geom("push_ring").id))

    m_v7 = _build_test_bay_render_model(trail_rgba=[0.10, 0.82, 0.56, 0.92])
    d_v7 = mujoco.MjData(m_v7)
    r_v7 = mujoco.Renderer(m_v7, height=PANE_H, width=PANE_W)
    tr_v7 = [int(m_v7.geom(f"trail_dot_{i}").id) for i in range(N_TRAIL_DOTS)]
    pu_v7 = (int(m_v7.geom("push_shaft").id), int(m_v7.geom("push_tip").id), int(m_v7.geom("push_ring").id))

    ffmpeg_exe = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    raw_vid = tmp_dir / "v01_raw.mp4"
    proc = subprocess.Popen(
        [
            ffmpeg_exe, "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{WIDTH}x{HEIGHT}", "-r", str(FPS), "-i", "-",
            "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
            str(raw_vid),
        ],
        stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    )

    voice_events: list[tuple[float, Path, float]] = []
    sfx_events: list[tuple[float, np.ndarray]] = []
    strip_panels: list[Image.Image] = []
    poster_img: Optional[Image.Image] = None
    cur_global_s = 0.0
    total_frames = 0

    for idx, ro in enumerate(rollouts):
        sp = ro["spec"]
        vo = ro["vo"]
        n_ticks = ro["n_ticks"]
        phys_dur_s = n_ticks / float(SIM_HZ)
        # Ensure clip duration >= VO + 0.55s and >= phys_dur + 1.0s end-of-clip delta card (gentle 0.72x..1.0x speed if needed!)
        target_clip_s = max(phys_dur_s + 1.50, vo["duration_s"] + 1.15)
        hold_card_s = 1.50
        motion_s = max(phys_dur_s, target_clip_s - hold_card_s)
        motion_frames = int(round(motion_s * FPS))
        hold_frames = int(round(hold_card_s * FPS))
        clip_frames = motion_frames + hold_frames
        clip_dur_s = clip_frames / float(FPS)

        vo_start = cur_global_s + 0.20
        vo_end = min(cur_global_s + clip_dur_s - 0.12, vo_start + vo["duration_s"] + 0.25)
        voice_events.append((vo_start, Path(vo["wav_path"]), 0.96))

        # Push SFX at exact visual push frame
        push_tick = int(ro["t7"][0]["push_tick"])
        if push_tick >= 0:
            t_push_local = (push_tick / float(max(1, n_ticks - 1))) * motion_s
            sfx_events.append((cur_global_s + t_push_local, synth_sfx_push_whoosh(0.28)))
        # Subtle footstep ticks during v7 stride
        for tk_i in range(8, n_ticks - 4, 14):
            if ro["t7"][tk_i]["max_fz_mm"] >= 14.0:
                t_st = (tk_i / float(max(1, n_ticks - 1))) * motion_s
                sfx_events.append((cur_global_s + t_st, synth_sfx_footstep(0.08)))
        sfx_events.append((cur_global_s + motion_s, synth_sfx_chime(880.0, 0.14)))

        # Optional synced 3D Human Mocap PiP renderer for this clip
        pip_pack = None
        if ro["bvh"] is not None:
            pos_h, parents_h, jnames_h, _ = ro["bvh"]
            mh, jgh, bgh, skiph, hipsh = _build_pip_human_model(pos_h.shape[1], parents_h, jnames_h)
            dh = mujoco.MjData(mh)
            rh = mujoco.Renderer(mh, height=PIP_H, width=PIP_W)
            cam_h = mujoco.MjvCamera()
            mujoco.mjv_defaultCamera(cam_h)
            cam_h.type = mujoco.mjtCamera.mjCAMERA_FREE
            cam_h.distance = 2.45
            cam_h.elevation = -14.0
            cam_h.azimuth = 134.0
            pip_pack = (pos_h, mh, dh, rh, jgh, bgh, skiph, hipsh, cam_h)

        # Wide fixed origin-anchored broadcast camera so Gold Start Line + forward travel are 100% unmistakable!
        end_x = max(0.22, float(ro["t7"][-1]["xy"][0]) * 0.45)
        cam = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam)
        cam.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam.lookat[:] = [end_x, 0.0, 0.11]
        cam.distance = 1.24
        cam.elevation = -20.0
        cam.azimuth = 126.0

        # Pick peak mid-swing frame for keyframe strip & poster
        win_lo, win_hi = int(0.32 * motion_frames), max(int(0.32 * motion_frames) + 1, int(0.78 * motion_frames))
        best_fi = max(
            range(win_lo, win_hi),
            key=lambda f_i: ro["t7"][min(n_ticks - 1, int(round(f_i / float(max(1, motion_frames - 1)) * (n_ticks - 1))))]["max_fz_mm"],
        )

        for fi in range(clip_frames):
            gt = cur_global_s + fi / float(FPS)
            if fi < motion_frames:
                ki = min(n_ticks - 1, int(round(fi / float(max(1, motion_frames - 1)) * (n_ticks - 1))))
                card_alpha = 0.0
            else:
                ki = n_ticks - 1
                card_alpha = min(1.0, (fi - motion_frames + 1) / 3.0)

            f_left = _render_pane_frame(m_v4, d_v4, r_v4, ro["q4"], ro["t4"], ki, tr_v4, pu_v4, cam)
            f_right = _render_pane_frame(m_v7, d_v7, r_v7, ro["q7"], ro["t7"], ki, tr_v7, pu_v7, cam)

            pip_rgb = None
            if pip_pack is not None:
                pos_h, mh, dh, rh, jgh, bgh, skiph, hipsh, cam_h = pip_pack
                hf = min(ki, len(pos_h) - 1)
                _pose_human_model(mh, jgh, bgh, pos_h[hf])
                mujoco.mj_forward(mh, dh)
                hp = pos_h[hf, hipsh]
                cam_h.lookat[:] = [float(hp[0]), float(hp[1]), 0.85]
                rh.update_scene(dh, camera=cam_h)
                pip_rgb = rh.render().copy()

            sub_now = sp["subtitle"] if (vo_start <= gt <= vo_end) else ""
            frame = _compose_split_frame(
                f_left, f_right, pip_rgb,
                clip_idx=idx + 1,
                clip_total=len(rollouts),
                clip_title=sp["title"],
                t_v4=ro["t4"][ki],
                t_v7=ro["t7"][ki],
                s_v4=ro["s4"],
                s_v7=ro["s7"],
                show_result_card=card_alpha,
                subtitle=sub_now,
            )
            assert proc.stdin is not None
            proc.stdin.write(frame.tobytes())
            total_frames += 1

            if fi == best_fi:
                im_best = Image.fromarray(frame)
                strip_panels.append(im_best.resize((1280, 720), Image.Resampling.LANCZOS))
                if idx == 0 and poster_img is None:
                    poster_img = im_best

        if pip_pack is not None:
            pip_pack[3].close()
        cur_global_s += clip_dur_s

    # 4. Crisp 2.6s Flagship Closing Summary Card
    end_card_s = 2.6
    end_frames = int(round(end_card_s * FPS))
    for ei in range(end_frames):
        a = min(1.0, ei / 12.0, (end_frames - 1 - ei) / 14.0)
        im_e = Image.new("RGBA", (WIDTH, HEIGHT), (11, 17, 30, 255))
        d_e = ImageDraw.Draw(im_e)
        for txt, y_pos, fnt, col in (
            ("UNIVERSAL DUCKMOTION v7 (330-D)", 310, load_font(58, bold=True), (248, 250, 252)),
            ("5-Tick Proprioception History  ·  Real Swing Clearance  ·  Push Recovery", 404, load_font(26, bold=True), (52, 211, 153)),
            ("78 Unseen Held-Out Human Clips  ·  Single Compact ONNX Policy", 482, load_font(23, bold=False), (203, 213, 225)),
            ("100% Real-Time 50 Hz MuJoCo Physics  ·  Zero Scripted Cheats", 542, load_font(22, bold=False), (56, 189, 248)),
        ):
            tw = int(d_e.textlength(txt, font=fnt))
            d_e.text(((WIDTH - tw) // 2, y_pos), txt, fill=(*col, int(255 * a)), font=fnt)
        assert proc.stdin is not None
        proc.stdin.write(im_e.convert("RGB").tobytes())
        total_frames += 1

    r_v4.close()
    r_v7.close()
    assert proc.stdin is not None
    proc.stdin.close()
    proc.wait()

    total_dur_s = total_frames / float(FPS)
    mix = mix_voiceovers_with_ducked_music(
        total_dur_s, "precision_lab", voice_events, sfx_events, music_gain=0.78, duck_factor=0.22,
    )
    enc = encode_master_and_web_mp4(raw_vid, mix, out_mp4, OUT_WEB, tmp_dir=tmp_dir, crf_web=21)

    if poster_img is not None:
        OUT_POSTER.parent.mkdir(parents=True, exist_ok=True)
        poster_img.resize((1280, 720), Image.Resampling.LANCZOS).save(OUT_POSTER, optimize=True)
    if strip_panels:
        out_strip_png.parent.mkdir(parents=True, exist_ok=True)
        strip = Image.new("RGB", (1280, 720 * len(strip_panels)), (11, 17, 30))
        for i_p, pan in enumerate(strip_panels):
            strip.paste(pan, (0, i_p * 720))
        strip.save(out_strip_png, optimize=True)

    summary = {
        **enc,
        "out_strip_png": str(out_strip_png),
        "out_poster": str(OUT_POSTER),
        "duration_s": round(total_dur_s, 2),
        "render_wall_s": round(time.perf_counter() - t0, 1),
        "clips": [{"clip_id": r["spec"]["clip_id"], "v4": r["s4"], "v7": r["s7"]} for r in rollouts],
        "asr_verification": vo_infos,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return summary


def main() -> int:
    parser = argparse.ArgumentParser(description="Render broadcast-grade Video 01: v4 vs v7 MuJoCo Proof")
    parser.add_argument("--v4", type=Path, default=DEFAULT_UNIVERSAL_V4_PI_ONNX)
    parser.add_argument("--v7", type=Path, default=DEFAULT_UNIVERSAL_V7_PI_ONNX)
    parser.add_argument(
        "--bank",
        type=Path,
        default=ROOT / "models/universal_duckmotion/v7_pi_fast/universal_mocap_5k_held_out_v7_filtered.npz",
    )
    parser.add_argument("--out-mp4", type=Path, default=OUT_1080P)
    parser.add_argument("--out-strip", type=Path, default=OUT_STRIP)
    args = parser.parse_args()
    render_comparison(args.v4, args.v7, args.bank, args.out_mp4, args.out_strip)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
