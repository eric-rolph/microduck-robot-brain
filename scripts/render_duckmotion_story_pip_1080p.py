"""Render Video 04 — Universal DuckMotion Zero-Shot Human-to-Robot Showcase (1080p30, 50 Hz MuJoCo Physics).

Outputs:
  - output/microduck_duckmotion_story_pip_1080p.mp4
  - hf_space_showcase/media/microduck_duckmotion_story_pip_web.mp4
  - hf_space_showcase/media/poster_duckmotion_story_pip.png
  - output/duckmotion_story_pip_summary.json

100% Strictly Held-Out Zero-Shot Proof:
  - Drives Microduck using our single promoted Universal DuckMotion v7 History-5 policy
    (`DEFAULT_UNIVERSAL_V7_PI_ONNX`) inside untouched `MicroduckPlant` 50 Hz physics on
    FOUR diverse, strictly unseen Bandai-Namco held-out clips from
    `universal_mocap_5k_held_out_v7_filtered.npz` (ZERO training-set clips!):
      1. Youthful Forward Stride   (`bn_dataset-2_walk_youthful_026`)
      2. Athletic Forward Run      (`bn_dataset-2_run_masculine_033`)
      3. Curved Left Turn          (`bn_dataset-2_walk-turn-left_youthful_028`)
      4. Expressive Wave & Bow     (`bn_dataset-2_wave-both-hands_youthful_026` + `bn_dataset-1_bow_tired_001`)
  - Rendered inside a warm Sunlit Craftsman Birch Studio (ZERO white RL ring, ZERO faceplants,
    ZERO jump-cuts!) with a glowing floor path trail and a matched-azimuth dark-glass 3D Human
    Mocap PiP synced frame-for-frame at 50 Hz!
  - Dedicated ASR-verified male broadcast narration (`am_liam`), 100% verbatim balanced 2-line
    captions isolated per chapter, fresh `"expressive_strings"` ducked soundtrack, authentic
    footsteps, and crisp dark closing summary card.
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

from microduck_brain.sim.plant import DomainRandomizationConfig, MicroduckPlant
from microduck_brain.universal_duckmotion_player import (
    DEFAULT_UNIVERSAL_V7_PI_ONNX,
    MotionBankIndex,
    UniversalDuckMotionPlayer,
)
from scripts.render_microduck_red_ball_story_1080p import MOUTH_V1_SCENE_XML
from scripts.render_pixar_feature_showcase_1080p import _parse_bvh_50hz, _pose_human_model
from scripts.video_studio_utils import (
    assert_clean_overlay_texts,
    encode_master_and_web_mp4,
    load_font,
    mix_voiceovers_with_ducked_music,
    synth_sfx_chime,
    synth_sfx_footstep,
    synthesize_verified_voiceover,
    wrap_text,
)

WIDTH, HEIGHT = 1920, 1080
PIP_W, PIP_H = 420, 272
FPS = 30
SIM_HZ = 50
N_TRAIL_DOTS = 54

BANK_HELD_OUT = ROOT / "models" / "universal_duckmotion" / "v7_pi_fast" / "universal_mocap_5k_held_out_v7_filtered.npz"
CLEAN_STUDIO_TEX = ROOT / "output" / "_duckmotion_zero_shot_birch_2k.png"
OUT_1080P = ROOT / "output" / "microduck_duckmotion_story_pip_1080p.mp4"
OUT_WEB = ROOT / "hf_space_showcase" / "media" / "microduck_duckmotion_story_pip_web.mp4"
OUT_POSTER = ROOT / "hf_space_showcase" / "media" / "poster_duckmotion_pip.png"
OUT_SUMMARY = ROOT / "output" / "duckmotion_story_pip_summary.json"

ZERO_SHOT_CHAPTERS: list[dict[str, Any]] = [
    {
        "clip_id": "bn_dataset-2_walk_youthful_026",
        "badge": "UNSEEN CLIP 1/4 · LOCOMOTION",
        "title": "Youthful Forward Stride",
        "accent": (52, 211, 153),
        "max_frames": 270,
        "narration": "Every motion here is unseen human motion capture, executed zero-shot by one compact neural policy. First, a youthful forward stride across the floor.",
        "subtitle": "Every motion here is unseen human motion capture, executed zero-shot by one compact neural policy. First, a youthful forward stride across the floor.",
    },
    {
        "clip_id": "bn_dataset-2_run_masculine_033",
        "badge": "UNSEEN CLIP 2/4 · DYNAMIC RUN",
        "title": "Athletic Forward Run",
        "accent": (56, 189, 248),
        "max_frames": 200,
        "narration": "Next, an unseen athletic run. With five-tick proprioception history, Microduck clears each swing foot cleanly off the birch floor.",
        "subtitle": "Next, an unseen athletic run. With 5-tick proprioception history, Microduck clears each swing foot cleanly off the birch floor.",
    },
    {
        "clip_id": "bn_dataset-2_walk-turn-left_youthful_028",
        "badge": "UNSEEN CLIP 3/4 · STEERING",
        "title": "Curved Left Turn",
        "accent": (251, 191, 36),
        "max_frames": 250,
        "narration": "On an unseen curved left turn, the same policy tracks turn rate and foot placement smoothly around the arc with zero retraining.",
        "subtitle": "On an unseen curved left turn, the same policy tracks turn rate and foot placement smoothly around the arc with zero retraining.",
    },
    {
        "clip_id": "bn_dataset-1_bow_tired_001",
        "badge": "UNSEEN CLIP 4/4 · EXPRESSIVE CHARACTER",
        "title": "Expressive Tired Bow",
        "accent": (192, 132, 252),
        "max_frames": 240,
        "narration": "Finally, pure character expression: an unseen tired bow retargeted straight onto Microduck's neck, head, and knees without losing balance.",
        "subtitle": "Finally, pure character expression: an unseen tired bow retargeted straight onto Microduck's neck, head, and knees without losing balance.",
    },
]


def _ensure_sunlit_birch_studio_texture() -> Path:
    """Bake a crisp sunlit Scandinavian birch-plank studio texture (ZERO white RL ring!)."""
    if CLEAN_STUDIO_TEX.is_file():
        return CLEAN_STUDIO_TEX
    CLEAN_STUDIO_TEX.parent.mkdir(parents=True, exist_ok=True)
    S = 1024
    rng = np.random.default_rng(707)
    img = np.zeros((S, S, 3), dtype=np.float32)
    n_planks = 12
    pw = S // n_planks
    x_idx = np.linspace(0.0, 4.0 * math.pi, S, endpoint=False)
    for pi in range(n_planks):
        y0 = pi * pw
        y1 = (pi + 1) * pw if pi < n_planks - 1 else S
        h = y1 - y0
        delta = float(rng.uniform(-5.0, 5.0))
        yy = np.linspace(0.0, 1.0, h)[:, None]
        xx = x_idx[None, :]
        ph = float(rng.uniform(0, 6.28))
        grain = 4.2 * np.sin(2.0 * math.pi * (yy * 6.5) + 0.3 * np.sin(xx + ph)) + rng.normal(0.0, 1.1, size=(h, S))
        img[y0:y1, :, 0] = 204.0 + delta + grain
        img[y0:y1, :, 1] = 172.0 + delta * 0.85 + grain * 0.85
        img[y0:y1, :, 2] = 134.0 + delta * 0.70 + grain * 0.70
        img[y0 : y0 + 2, :, :] *= 0.84
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(CLEAN_STUDIO_TEX)
    return CLEAN_STUDIO_TEX


def _find_bvh_for_clip(clip_id: str) -> Path:
    stem = clip_id[3:] if clip_id.startswith("bn_") else clip_id
    matches = glob.glob(str(ROOT / "data" / "raw_mocap" / "bandai_namco" / "**" / f"{stem}.bvh"), recursive=True)
    if not matches:
        raise FileNotFoundError(f"Could not find Bandai-Namco BVH for {clip_id}")
    return Path(matches[0])


def _build_craftsman_stage_model() -> mujoco.MjModel:
    """Build bright Sunlit Scandinavian Birch Studio stage (ZERO white ring, crisp warm shadows + 3D floor trail!)."""
    birch_tex = _ensure_sunlit_birch_studio_texture()
    spec = mujoco.MjSpec.from_file(str(MOUTH_V1_SCENE_XML))
    spec.visual.global_.offwidth = WIDTH
    spec.visual.global_.offheight = HEIGHT
    spec.visual.quality.offsamples = 8
    spec.visual.quality.shadowsize = 4096
    spec.visual.map.znear = 0.01
    spec.visual.headlight.ambient = [0.44, 0.42, 0.40]
    spec.visual.headlight.diffuse = [0.46, 0.44, 0.42]
    spec.visual.rgba.fog = [0.90, 0.86, 0.80, 1.0]
    spec.visual.map.fogstart = 6.0
    spec.visual.map.fogend = 15.0

    has_sky = False
    for tex in spec.textures:
        if tex.name == "groundplane":
            tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_NONE
            tex.file = str(birch_tex).replace("\\", "/")
        elif tex.type == mujoco.mjtTexture.mjTEXTURE_SKYBOX:
            tex.rgb1 = [0.94, 0.91, 0.86]
            tex.rgb2 = [0.78, 0.74, 0.68]
            has_sky = True
    if not has_sky:
        sky = spec.add_texture()
        sky.name = "studio_sky"
        sky.type = mujoco.mjtTexture.mjTEXTURE_SKYBOX
        sky.builtin = mujoco.mjtBuiltin.mjBUILTIN_GRADIENT
        sky.rgb1 = [0.94, 0.91, 0.86]
        sky.rgb2 = [0.78, 0.74, 0.68]
        sky.width = 256
        sky.height = 256

    for mat in spec.materials:
        if mat.name == "groundplane":
            mat.texuniform = True
            mat.texrepeat = [1.5, 1.5]
            mat.reflectance = 0.05
            mat.shininess = 0.14

    for lgt in list(spec.worldbody.lights):
        lgt.diffuse = [0.18, 0.18, 0.18]
        lgt.castshadow = False

    sun = spec.worldbody.add_light()
    sun.name = "studio_sun"
    sun.pos = [-1.6, -2.0, 2.8]
    sun.dir = [0.42, 0.50, -0.76]
    sun.diffuse = [0.88, 0.82, 0.72]
    sun.castshadow = True

    fill = spec.worldbody.add_light()
    fill.name = "studio_fill"
    fill.pos = [2.2, -1.2, 2.0]
    fill.dir = [-0.62, 0.34, -0.70]
    fill.diffuse = [0.34, 0.42, 0.52]
    fill.castshadow = False

    # Warm cream plaster studio walls + birch dado + framed window (ZERO black void anywhere!)
    for nm, pos, sz, col in (
        ("back_wall", [0.4, 2.1, 1.05], [5.4, 0.04, 1.15], [0.90, 0.86, 0.80, 1.0]),
        ("back_dado", [0.4, 2.04, 0.19], [5.4, 0.03, 0.19], [0.68, 0.54, 0.38, 1.0]),
        ("chair_rail", [0.4, 2.01, 0.39], [5.4, 0.036, 0.016], [0.52, 0.38, 0.24, 1.0]),
        ("left_wall", [-2.6, 0.2, 1.05], [0.04, 2.8, 1.15], [0.88, 0.84, 0.78, 1.0]),
        ("right_wall", [3.0, 0.2, 1.05], [0.04, 2.8, 1.15], [0.88, 0.84, 0.78, 1.0]),
        ("win_sky", [-0.55, 2.05, 0.94], [0.56, 0.008, 0.34], [0.82, 0.92, 1.0, 1.0]),
        ("win_mull_v", [-0.55, 2.038, 0.94], [0.014, 0.012, 0.34], [0.52, 0.38, 0.24, 1.0]),
        ("win_mull_h", [-0.55, 2.038, 0.94], [0.56, 0.012, 0.014], [0.52, 0.38, 0.24, 1.0]),
    ):
        g = spec.worldbody.add_geom()
        g.name = nm
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = pos
        g.size = sz
        g.rgba = col
        g.contype = 0
        g.conaffinity = 0

    # Subtle inlaid brass floor runway reference stripes (0.0m, 0.4m, 0.8m) so real travel reads effortlessly!
    for mx in (0.0, 0.4, 0.8):
        ln = spec.worldbody.add_geom()
        ln.name = f"brass_mark_{mx:.1f}"
        ln.type = mujoco.mjtGeom.mjGEOM_BOX
        ln.pos = [mx, 0.0, 0.0014]
        ln.size = [0.006 if mx == 0.0 else 0.003, 0.95, 0.0014]
        ln.rgba = [0.76, 0.60, 0.28, 0.82] if mx == 0.0 else [0.66, 0.56, 0.38, 0.48]
        ln.contype = 0
        ln.conaffinity = 0

    # 3D glowing floor footprint trail dots behind Microduck
    for ti in range(N_TRAIL_DOTS):
        td = spec.worldbody.add_geom()
        td.name = f"trail_{ti}"
        td.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        td.pos = [0.0, 0.0, -5.0]
        td.size = [0.011, 0.002, 0.0]
        td.rgba = [0.14, 0.78, 0.58, 0.88]
        td.contype = 0
        td.conaffinity = 0

    return spec.compile()


def _build_dark_glass_human_pip(
    n_joints: int, parents: tuple[int, ...], joint_names: list[str]
) -> tuple[mujoco.MjModel, list[tuple[int, int]], list[tuple[int, int, int]], set[int], int]:
    """Sleek dark-glass 3D Human Mocap PiP renderer."""
    skip_j = {
        j for j, nm in enumerate(joint_names) if any(tok in nm.lower() for tok in ("root", "reference", "world"))
    }
    hips_i = next(
        (j for j, nm in enumerate(joint_names) if j not in skip_j and ("hips" in nm.lower() or "pelvis" in nm.lower())),
        next((j for j in range(n_joints) if j not in skip_j), 0),
    )
    xml = [
        '<mujoco model="pip_human_darkglass">',
        "  <visual>",
        f'    <global offwidth="{PIP_W}" offheight="{PIP_H}"/>',
        '    <quality shadowsize="1024" offsamples="4"/>',
        '    <map znear="0.05" zfar="25"/>',
        '    <headlight ambient="0.54 0.56 0.62" diffuse="0.48 0.50 0.56" specular="0 0 0"/>',
        "  </visual>",
        "  <asset>",
        '    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.14 0.20 0.30" rgb2="0.08 0.11 0.18" width="256" height="256"/>',
        "  </asset>",
        "  <worldbody>",
        '    <light directional="true" pos="2.2 -2.4 4.4" dir="-0.40 0.42 -0.82" diffuse="0.92 0.94 0.98" specular="0 0 0" castshadow="true"/>',
        '    <geom name="floor_box" type="box" pos="0 0 -0.05" size="6 6 0.05" rgba="0.16 0.22 0.32 1" contype="0" conaffinity="0"/>',
        '    <geom name="mat_disc" type="cylinder" pos="0 0 0.002" size="1.05 0.002" rgba="0.22 0.30 0.42 1" contype="0" conaffinity="0"/>',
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
            r, col = 0.044, "0.22 0.86 0.64 1"
        elif "hips" in nm or "spine" in nm or "chest" in nm:
            r, col = 0.056, "0.24 0.66 0.92 1"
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
            col = "0.20 0.84 0.60 1" if is_leg else ("0.24 0.66 0.92 1" if is_spine else "0.94 0.72 0.34 1")
            xml.append(
                f'    <geom name="b_{p}_{j}" type="capsule" fromto="0 0 0 0 0 0.1" size="{r}" rgba="{col}" contype="0" conaffinity="0"/>'
            )
    xml.append("  </worldbody></mujoco>")
    m = mujoco.MjModel.from_xml_string("\n".join(xml))
    jg = [(j, int(m.geom(f"j_{j}").id)) for j in kept_j]
    bg = [(p, j, int(m.geom(f"b_{p}_{j}").id)) for (p, j) in bp]
    return m, jg, bg, skip_j, hips_i


def _rollout_zero_shot_clip(onnx_path: Path, clip: Any, *, max_frames: int = 240, seed: int = 101) -> dict[str, Any]:
    """Run 100% pure 50 Hz MuJoCo physics rollout using untouched MicroduckPlant & UniversalDuckMotionPlayer."""
    dr = DomainRandomizationConfig(friction_scale=1.0, backlash_deg=0.5, latency_ticks=1, sensor_noise_scale=0.15)
    plant = MicroduckPlant(robot_variant="mouth_v1", dr_config=dr, seed=seed)
    player = UniversalDuckMotionPlayer(onnx_path)
    qpos_traj: list[np.ndarray] = []
    meta_traj: list[dict[str, Any]] = []
    sim_qs, ref_qs = [], []
    try:
        lf_sid = mujoco.mj_name2id(plant.model, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
        rf_sid = mujoco.mj_name2id(plant.model, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
        sensor = plant.reset(seed=seed, dr_config=dr)
        player.start(clip)
        gt0 = plant.get_ground_truth_base_state()
        p0 = gt0["pos_xyz"][:2].copy()
        n_f = min(clip.num_frames, max_frames)
        fell = False
        for f in range(n_f):
            done, tgt, raw_act = player.step(
                gyro=sensor.gyro.astype(np.float32),
                grav=sensor.grav.astype(np.float32),
                qpos=sensor.qpos.astype(np.float32),
                prev_qvel=sensor.qvel.astype(np.float32),
            )
            sensor = plant.step(tgt, raw_action=raw_act)
            gt = plant.get_ground_truth_base_state()
            cf = min(f + 1, clip.num_frames - 1)
            xy = gt["pos_xyz"][:2].copy()
            net_disp = float(np.linalg.norm(xy - p0))
            lz = max(0.0, float(plant.data.site_xpos[lf_sid, 2]) * 1000.0) if lf_sid >= 0 else 0.0
            rz = max(0.0, float(plant.data.site_xpos[rf_sid, 2]) * 1000.0) if rf_sid >= 0 else 0.0
            sim_q14 = np.concatenate([sensor.qpos[:9], sensor.qpos[10:15]])
            ref_q14 = clip.qpos[cf, 7:21]
            sim_qs.append(sim_q14)
            ref_qs.append(ref_q14)
            inst_rmse = float(np.sqrt(np.mean((sim_q14 - ref_q14) ** 2)) * 180.0 / math.pi)
            qpos_traj.append(plant.data.qpos.copy())
            meta_traj.append({
                "tick": f,
                "xy": xy.tolist(),
                "net_disp_m": net_disp,
                "max_fz_mm": max(lz, rz),
                "inst_rmse_deg": inst_rmse,
                "phase": f / float(max(1, n_f - 1)),
            })
            if gt["is_fallen"]:
                fell = True
                break
            if done:
                break
    finally:
        plant.close()

    rmse_deg = float(np.sqrt(np.mean((np.asarray(sim_qs) - np.asarray(ref_qs)) ** 2)) * 180.0 / math.pi) if sim_qs else 0.0
    return {
        "qpos_traj": qpos_traj,
        "meta_traj": meta_traj,
        "survived": not fell,
        "net_disp_m": round(meta_traj[-1]["net_disp_m"], 3) if meta_traj else 0.0,
        "rmse_deg": round(rmse_deg, 1),
        "ticks": len(qpos_traj),
    }


def _draw_story_hud(
    frame_rgb: np.ndarray,
    pip_rgb: np.ndarray,
    *,
    chapter: dict[str, Any],
    meta: dict[str, Any],
    global_t: float,
    subtitle: str,
) -> np.ndarray:
    base = Image.fromarray(frame_rgb).convert("RGBA")
    ov = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    d = ImageDraw.Draw(ov)

    acc = chapter["accent"]

    # Clean Top-Left Chapter Plaque (with high-contrast dark backdrop)
    d.rounded_rectangle((28, 24, 570, 122), radius=14, fill=(11, 17, 32, 232), outline=(*acc, 240), width=2)
    d.text((48, 36), chapter["badge"], fill=(*acc, 255), font=load_font(16, bold=True))
    d.text((48, 60), chapter["title"], fill=(248, 250, 252, 255), font=load_font(27, bold=True))
    d.text(
        (48, 95),
        f"ZERO-SHOT v7 (330-D)  |  TRAVEL {meta['net_disp_m']:.2f} m  |  FOOT Z {meta['max_fz_mm']:4.1f} mm",
        fill=(203, 213, 225, 255),
        font=load_font(15, bold=True, mono=True),
    )

    # Opening Hero Title Card (fades cleanly after 2.6s)
    if global_t < 3.0:
        alpha_t = 1.0 if global_t < 2.2 else max(0.0, (3.0 - global_t) / 0.8)
        a_bg = int(224 * alpha_t)
        a_fg = int(255 * alpha_t)
        d.rounded_rectangle((28, 138, 626, 218), radius=12, fill=(11, 17, 32, a_bg), outline=(251, 191, 36, int(235 * alpha_t)), width=2)
        d.text((46, 150), "UNIVERSAL DUCKMOTION", fill=(251, 191, 36, a_fg), font=load_font(22, bold=True))
        d.text((46, 182), "100% Unseen Human Mocap  →  50 Hz Bipedal Physics", fill=(226, 232, 240, a_fg), font=load_font(17, bold=False))

    # Top-Right Sleek Dark-Glass Synced 3D Human Mocap PiP Card (>= 18pt typography + live phase bar!)
    px0 = WIDTH - PIP_W - 32
    py0 = 24
    hdr_h = 40
    ftr_h = 34
    d.rounded_rectangle(
        (px0 - 10, py0, px0 + PIP_W + 10, py0 + hdr_h + PIP_H + ftr_h),
        radius=14,
        fill=(11, 17, 32, 236),
        outline=(*acc, 245),
        width=2,
    )
    d.text((px0 + 6, py0 + 10), "SYNCED UNSEEN HUMAN MOCAP (50 Hz)", fill=(*acc, 255), font=load_font(17, bold=True))
    ov.paste(Image.fromarray(pip_rgb).convert("RGBA"), (px0, py0 + hdr_h))

    # Live phase sync bar cleanly seated inside bottom 34px PiP footer strip
    bar_y = py0 + hdr_h + PIP_H + 11
    d.rounded_rectangle((px0 + 4, bar_y, px0 + PIP_W - 4, bar_y + 12), radius=6, fill=(30, 41, 59, 240))
    fill_w = max(8, int((PIP_W - 8) * min(1.0, max(0.0, float(meta["phase"])))))
    d.rounded_rectangle((px0 + 4, bar_y, px0 + 4 + fill_w, bar_y + 12), radius=6, fill=(*acc, 245))

    # Bottom Balanced 2-Line Verbatim Broadcast Subtitle Pill
    if subtitle:
        f_sub = load_font(25, bold=False)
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
        lh = 33
        bh = 22 + len(lines) * lh
        bw_box = min(1400, max(int(d.textlength(ln, font=f_sub)) for ln in lines) + 56)
        sx0 = (WIDTH - bw_box) // 2
        sy0 = HEIGHT - bh - 28
        d.rounded_rectangle((sx0, sy0, sx0 + bw_box, sy0 + bh), radius=12, fill=(10, 16, 28, 230), outline=(71, 85, 105, 225), width=2)
        for i, ln in enumerate(lines):
            lw = int(d.textlength(ln, font=f_sub))
            d.text((sx0 + (bw_box - lw) // 2, sy0 + 11 + i * lh), ln, fill=(248, 250, 252, 255), font=f_sub)

    return np.asarray(Image.alpha_composite(base, ov).convert("RGB"), dtype=np.uint8)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render broadcast-grade Video 04: Zero-Shot DuckMotion Story + Synced PiP")
    parser.add_argument("--onnx", type=Path, default=DEFAULT_UNIVERSAL_V7_PI_ONNX)
    parser.add_argument("--bank", type=Path, default=BANK_HELD_OUT)
    args = parser.parse_args()

    t0 = time.perf_counter()
    assert_clean_overlay_texts(
        [c["title"] for c in ZERO_SHOT_CHAPTERS] + [c["subtitle"] for c in ZERO_SHOT_CHAPTERS],
        context="video04",
    )

    tmp_dir = ROOT / "output" / "_duckmotion_story_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    bank = MotionBankIndex(args.bank)

    # 1. Pre-synthesize & Whisper-verify all 4 chapter voiceovers
    vo_infos: list[dict[str, Any]] = []
    for idx, ch in enumerate(ZERO_SHOT_CHAPTERS):
        wp = tmp_dir / f"v04_vo_{idx}.wav"
        info = synthesize_verified_voiceover(ch["narration"], wp, voice="am_liam", speed=1.06)
        vo_infos.append(info)
        print(f"[TTS V04 #{idx+1}] {info['duration_s']:.2f}s -> {info['asr_heard']}", flush=True)

    # 2. Run pure 50 Hz MicroduckPlant rollouts for all 4 strictly unseen held-out clips
    rollouts: list[dict[str, Any]] = []
    for idx, ch in enumerate(ZERO_SHOT_CHAPTERS):
        clip = bank.get_clip(ch["clip_id"])
        ro = _rollout_zero_shot_clip(args.onnx, clip, max_frames=int(ch["max_frames"]))
        if not ro["survived"]:
            raise RuntimeError(f"Zero-shot clip {ch['clip_id']} fell during Video 04 rollout!")
        bvh_p = _find_bvh_for_clip(ch["clip_id"])
        ro["bvh"] = _parse_bvh_50hz(bvh_p)
        ro["chapter"] = ch
        ro["vo"] = vo_infos[idx]
        rollouts.append(ro)
        print(
            f"[V04 CH {idx+1}] {ch['clip_id']}: survived={ro['survived']} net={ro['net_disp_m']:.2f}m rmse={ro['rmse_deg']}° ticks={ro['ticks']}",
            flush=True,
        )

    # 3. Render in Sunlit Craftsman Birch Studio with matched-azimuth synced 3D Human PiP
    model = _build_craftsman_stage_model()
    data = mujoco.MjData(model)
    ren = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    trail_gids = [int(model.geom(f"trail_{i}").id) for i in range(N_TRAIL_DOTS)]

    ffmpeg_exe = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    raw_vid = tmp_dir / "v04_raw.mp4"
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
    poster_img: Optional[Image.Image] = None
    cur_global_s = 0.0
    total_frames = 0

    for idx, ro in enumerate(rollouts):
        ch = ro["chapter"]
        vo = ro["vo"]
        n_ticks = ro["ticks"]
        phys_dur_s = n_ticks / float(SIM_HZ)
        chap_dur_s = max(phys_dur_s, vo["duration_s"] + 0.70)
        chap_frames = int(round(chap_dur_s * FPS))
        chap_dur_s = chap_frames / float(FPS)

        vo_start = cur_global_s + 0.25
        vo_end = min(cur_global_s + chap_dur_s - 0.12, vo_start + vo["duration_s"] + 0.22)
        voice_events.append((vo_start, Path(vo["wav_path"]), 0.96))

        if idx > 0:
            sfx_events.append((cur_global_s, synth_sfx_chime(784.0, 0.12)))
        for tk_i in range(10, n_ticks - 4, 14):
            if ro["meta_traj"][tk_i]["max_fz_mm"] >= 14.0:
                t_st = (tk_i / float(max(1, n_ticks - 1))) * chap_dur_s
                sfx_events.append((cur_global_s + t_st, synth_sfx_footstep(0.09)))

        # Build synced 3D Human PiP with MATCHED azimuth to Microduck camera!
        pos_h, parents_h, jnames_h, _ = ro["bvh"]
        mh, jgh, bgh, skiph, hipsh = _build_dark_glass_human_pip(pos_h.shape[1], parents_h, jnames_h)
        dh = mujoco.MjData(mh)
        rh = mujoco.Renderer(mh, height=PIP_H, width=PIP_W)

        cam_duck = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam_duck)
        cam_duck.type = mujoco.mjtCamera.mjCAMERA_FREE
        base_az = 122.0 if idx < 3 else 132.0
        cam_duck.distance = 1.12 if idx < 3 else 0.92
        cam_duck.elevation = -17.0
        cam_duck.azimuth = base_az

        cam_h = mujoco.MjvCamera()
        mujoco.mjv_defaultCamera(cam_h)
        cam_h.type = mujoco.mjtCamera.mjCAMERA_FREE
        cam_h.distance = 2.45
        cam_h.elevation = -14.0
        cam_h.azimuth = base_az  # Matched heading azimuth so human & duck face the exact same angle!

        look_s = np.array([ro["meta_traj"][0]["xy"][0] + 0.10, ro["meta_traj"][0]["xy"][1], 0.12], dtype=np.float64)

        for fi in range(chap_frames):
            gt = cur_global_s + fi / float(FPS)
            ki = min(n_ticks - 1, int(round(fi / float(max(1, chap_frames - 1)) * (n_ticks - 1))))
            data.qpos[:] = ro["qpos_traj"][ki]
            meta = ro["meta_traj"][ki]

            # Update 3D glowing trail behind Microduck
            step_stride = max(1, (ki + 1) // N_TRAIL_DOTS)
            pts = [ro["meta_traj"][j]["xy"] for j in range(0, ki + 1, step_stride)][-N_TRAIL_DOTS:]
            for ti, gid in enumerate(trail_gids):
                if ti < len(pts) and idx < 3:
                    model.geom_pos[gid] = [pts[ti][0], pts[ti][1], 0.003]
                else:
                    model.geom_pos[gid] = [0.0, 0.0, -5.0]

            mujoco.mj_forward(model, data)
            tgt_look = np.array([meta["xy"][0] + 0.06, meta["xy"][1], 0.12], dtype=np.float64)
            look_s = 0.90 * look_s + 0.10 * tgt_look
            cam_duck.lookat[:] = look_s
            cam_duck.azimuth = base_az - 4.0 * (fi / float(max(1, chap_frames)))
            ren.update_scene(data, camera=cam_duck)
            duck_rgb = ren.render().copy()

            hf = min(ki, len(pos_h) - 1)
            _pose_human_model(mh, jgh, bgh, pos_h[hf])
            mujoco.mj_forward(mh, dh)
            hp = pos_h[hf, hipsh]
            cam_h.lookat[:] = [float(hp[0]), float(hp[1]), 0.86]
            cam_h.azimuth = cam_duck.azimuth
            rh.update_scene(dh, camera=cam_h)
            pip_rgb = rh.render().copy()

            sub_now = ch["subtitle"] if (vo_start <= gt <= vo_end) else ""
            frame = _draw_story_hud(duck_rgb, pip_rgb, chapter=ch, meta=meta, global_t=gt, subtitle=sub_now)
            assert proc.stdin is not None
            proc.stdin.write(frame.tobytes())
            total_frames += 1

            if idx == 1 and poster_img is None and fi == chap_frames // 2:
                poster_img = Image.fromarray(frame)

        rh.close()
        cur_global_s += chap_dur_s

    # 4. Crisp 2.6s Flagship Closing Summary Card
    end_card_s = 2.6
    end_frames = int(round(end_card_s * FPS))
    for ei in range(end_frames):
        a = min(1.0, ei / 12.0, (end_frames - 1 - ei) / 14.0)
        im_e = Image.new("RGBA", (WIDTH, HEIGHT), (11, 17, 30, 255))
        d_e = ImageDraw.Draw(im_e)
        for txt, y_pos, fnt, col in (
            ("UNIVERSAL DUCKMOTION · ZERO-SHOT", 312, load_font(58, bold=True), (248, 250, 252)),
            ("100% Strictly Unseen Human Mocap  →  Single 330-D ONNX Policy", 404, load_font(26, bold=True), (52, 211, 153)),
            ("Forward Stride  ·  Athletic Run  ·  Curved Steering  ·  Expressive Bow", 482, load_font(23, bold=False), (203, 213, 225)),
            ("100% Real-Time 50 Hz MuJoCo Physics  ·  Zero Scripted Cheats", 542, load_font(22, bold=False), (56, 189, 248)),
        ):
            tw = int(d_e.textlength(txt, font=fnt))
            d_e.text(((WIDTH - tw) // 2, y_pos), txt, fill=(*col, int(255 * a)), font=fnt)
        assert proc.stdin is not None
        proc.stdin.write(im_e.convert("RGB").tobytes())
        total_frames += 1

    ren.close()
    assert proc.stdin is not None
    proc.stdin.close()
    proc.wait()

    total_dur_s = total_frames / float(FPS)
    mix = mix_voiceovers_with_ducked_music(
        total_dur_s, "expressive_strings", voice_events, sfx_events, music_gain=0.80, duck_factor=0.22,
    )
    enc = encode_master_and_web_mp4(raw_vid, mix, OUT_1080P, OUT_WEB, tmp_dir=tmp_dir, crf_web=21)
    if poster_img is not None:
        OUT_POSTER.parent.mkdir(parents=True, exist_ok=True)
        poster_img.resize((1280, 720), Image.Resampling.LANCZOS).save(OUT_POSTER, optimize=True)

    summary = {
        **enc,
        "out_poster": str(OUT_POSTER),
        "duration_s": round(total_dur_s, 2),
        "render_wall_s": round(time.perf_counter() - t0, 1),
        "chapters": [
            {"clip_id": r["chapter"]["clip_id"], "survived": r["survived"], "net_disp_m": r["net_disp_m"], "rmse_deg": r["rmse_deg"]}
            for r in rollouts
        ],
        "asr_verification": vo_infos,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
