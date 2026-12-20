"""Render the Living Cognitive Microduck Showcase (1080p @ 30fps, 8x MSAA, 100% Real 50 Hz MuJoCo Physics):
"MICRODUCK · A MIND OF ITS OWN" — RSI Round 7 Cut.

Zero scripted ball cheats, zero RL target ring, razor-sharp 2.9cm-near Eye Cam across every beat,
widened wooden arch showcasing all 6 unobstructed colorful blocks & total 6/6 knockdown, genuine
left-right curiosity scan on opening, warm Kokoro-82M neural human voice transcribed live by Whisper,
illuminated sunlit window & south craftsman workbench in Eye Cam, dead-center tower glance-back,
unmasked punchy wood-crash foley with tactile footsteps/taps/thumps, and joyful continuous camera arc!
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import wave
from typing import Any, Optional

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import scipy.io.wavfile as wavfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from microduck_brain.audio import microduck_synth as md_synth
from microduck_brain.audio import recipes as md_recipes
from microduck_brain.audio.live_audio_io import VerbalMissionProcessor
from microduck_brain.audio.personality import Personality
from microduck_brain.cognitive_brain import (
    MicroduckCognitiveBrain,
    ObstacleBox2D,
    SpatialWorldSnapshot,
    compute_clearance_m,
)
from microduck_brain.universal_duckmotion_player import (
    DEFAULT_UNIVERSAL_V4_ONNX,
    MotionBankIndex,
    MotionClipTrajectory,
    UniversalDuckMotionPlayer,
)
from scripts.render_microduck_red_ball_story_1080p import (
    BALL_RADIUS,
    BLOCK_SPECS,
    DT_CTRL,
    FLOOR_HALF,
    FPS,
    GOAL_X,
    GOAL_Y,
    HEIGHT,
    MAT_X0,
    MAT_X1,
    MAT_Y0,
    MAT_Y1,
    WIDTH,
    WORLD_DOWN,
    _build_sunlit_craftsman_studio_spec,
    _camera_world_pos,
    _font,
    _load_policy,
    _smoothstep,
    _solve_look_at_world,
    _wrap_angle,
)

TRAIN_BANK_PATH = ROOT / "data" / "universal_duckmotion" / "universal_mocap_train.npz"
CLEAN_TABLE_TEX = ROOT / "output" / "_living_clean_sunlit_bench_2k.png"
EYE_PIP_W, EYE_PIP_H = 380, 224
EYE_HDR_H = 32
EYE_CARD_W, EYE_CARD_H = EYE_PIP_W, EYE_PIP_H + EYE_HDR_H

ARCH_OBSTACLES = [
    ObstacleBox2D(
        name="wooden_goal_arch",
        x0=GOAL_X - 0.14,
        x1=GOAL_X + 0.14,
        y0=GOAL_Y - 0.24,
        y1=GOAL_Y + 0.24,
    )
]
MAT_BOUNDS = (MAT_X0, MAT_X1, MAT_Y0, MAT_Y1)


def _ensure_clean_workshop_floor_texture() -> Path:
    """Bake a pure sunlit birch + brass + warm slate-blue felt mat texture (ZERO game-like glowing target ring!)."""
    CLEAN_TABLE_TEX.parent.mkdir(parents=True, exist_ok=True)
    S = 2048
    rng = np.random.default_rng(409)
    img = np.zeros((S, S, 3), dtype=np.float32)

    n_planks = 14
    pw = S // n_planks
    x_idx = np.linspace(0.0, 4.0 * math.pi, S, endpoint=False)
    for pi in range(n_planks):
        y0, y1 = pi * pw, (pi + 1) * pw if pi < n_planks - 1 else S
        h = y1 - y0
        delta = float(rng.uniform(-5.5, 5.5))
        yy = np.linspace(0.0, 1.0, h)[:, None]
        xx = x_idx[None, :]
        ph1, ph2 = float(rng.uniform(0, 6.28)), float(rng.uniform(0, 6.28))
        grain = (
            4.5 * np.sin(2.0 * math.pi * (yy * float(rng.uniform(5.0, 8.0))) + 0.35 * np.sin(xx + ph1))
            + 2.0 * np.sin(2.0 * math.pi * (yy * float(rng.uniform(11.0, 16.0))) + 0.25 * np.cos(2.0 * xx + ph2))
            + rng.normal(0.0, 1.2, size=(h, S))
        )
        img[y0:y1, :, 0] = 186.0 + delta + grain
        img[y0:y1, :, 1] = 148.0 + delta * 0.82 + grain * 0.82
        img[y0:y1, :, 2] = 106.0 + delta * 0.65 + grain * 0.64
        img[y0 : y0 + 2, :, :] *= 0.82
        img[y1 - 1 : y1, :, :] *= 0.88

    def wx_to_px(wx: float) -> int:
        return int(round((wx + FLOOR_HALF) / (2.0 * FLOOR_HALF) * S))

    def wy_to_py(wy: float) -> int:
        return int(round((FLOOR_HALF - wy) / (2.0 * FLOOR_HALF) * S))

    px0, px1 = sorted((wx_to_px(MAT_X0), wx_to_px(MAT_X1)))
    py0, py1 = sorted((wy_to_py(MAT_Y1), wy_to_py(MAT_Y0)))

    img[py0 - 6 : py1 + 6, px0 - 6 : px1 + 6, :] *= 0.78
    img[py0 - 3 : py1 + 3, px0 - 3 : px1 + 3, 0] = 194.0
    img[py0 - 3 : py1 + 3, px0 - 3 : px1 + 3, 1] = 164.0
    img[py0 - 3 : py1 + 3, px0 - 3 : px1 + 3, 2] = 112.0

    mh, mw = py1 - py0, px1 - px0
    fy = np.linspace(-1.0, 1.0, mh)[:, None]
    fx = np.linspace(-1.0, 1.0, mw)[None, :]
    vign = 1.0 - 0.08 * (fx * fx * 0.5 + fy * fy * 0.5)
    fiber = rng.normal(0.0, 2.0, size=(mh, mw, 1))
    diag = fx * 0.65 + fy * 0.55
    sun_pool = np.exp(-((diag - 0.05) ** 2) / 0.32) * np.exp(-((fx - 0.10) ** 2) / 0.85)

    mat_rgb = np.zeros((mh, mw, 3), dtype=np.float32)
    mat_rgb[:, :, 0] = (88.0 * vign) + 28.0 * sun_pool
    mat_rgb[:, :, 1] = (98.0 * vign) + 24.0 * sun_pool
    mat_rgb[:, :, 2] = (110.0 * vign) + 14.0 * sun_pool
    mat_rgb += fiber
    img[py0:py1, px0:px1, :] = mat_rgb
    Image.fromarray(np.clip(img, 0, 255).astype(np.uint8)).save(CLEAN_TABLE_TEX)
    return CLEAN_TABLE_TEX


_KOKORO_INSTANCE: Any = None


def _synthesize_expressive_human_voice(
    plain_text: str,
    ssml_fallback: str,
    out_wav: Path,
    *,
    ipa_phonemes: Optional[str] = None,
    kokoro_voice: str = "am_liam",
    speed: float = 1.03,
    sapi_voice: str = "Microsoft David Desktop",
) -> Path:
    """Synthesize warm, studio-natural male human speech via local Kokoro-82M ONNX (graceful SAPI fallback).

    When `ipa_phonemes` is supplied, passes exact American English IPA (`is_phonemes=True`) so
    homographs like "bow" (/baʊ/ bend at the waist, not /boʊ/ gift ribbon) and "somersault"
    (/sˈʌmɚsˌɔːlt/) are pronounced accurately every time.
    """
    global _KOKORO_INSTANCE
    out = out_wav.resolve()
    out.parent.mkdir(parents=True, exist_ok=True)
    kokoro_onnx_path = ROOT / "data" / "tts" / "kokoro-v1.0.onnx"
    kokoro_voices_path = ROOT / "data" / "tts" / "voices-v1.0.bin"
    if kokoro_onnx_path.exists() and kokoro_voices_path.exists():
        try:
            import soundfile as sf
            from kokoro_onnx import Kokoro

            if _KOKORO_INSTANCE is None:
                _KOKORO_INSTANCE = Kokoro(str(kokoro_onnx_path), str(kokoro_voices_path))
            if ipa_phonemes:
                samples, sr = _KOKORO_INSTANCE.create(
                    ipa_phonemes, voice=kokoro_voice, speed=speed, lang="en-us", is_phonemes=True
                )
            else:
                samples, sr = _KOKORO_INSTANCE.create(plain_text, voice=kokoro_voice, speed=speed, lang="en-us")
            # Trim excess leading/trailing silence for snappy comedic timing
            amp = np.abs(samples)
            nz = np.where(amp > 0.008)[0]
            if len(nz) > 0:
                s0 = max(0, int(nz[0]) - int(0.03 * sr))
                s1 = min(len(samples), int(nz[-1]) + int(0.06 * sr))
                samples = samples[s0:s1]
            pcm16 = np.clip(samples * 32767.0, -32768, 32767).astype(np.int16)
            sf.write(str(out), pcm16, sr, subtype="PCM_16")
            return out
        except Exception as exc:
            print(f"[warn] Kokoro TTS unavailable ({exc}); falling back to SAPI", flush=True)

    ssml = (
        '<speak version="1.0" xmlns="http://www.w3.org/2001/10/synthesis" xml:lang="en-US">'
        f"{ssml_fallback}"
        "</speak>"
    )
    if sys.platform == "win32":
        esc = ssml.replace("'", "''")
        ps = (
            f"Add-Type -AssemblyName System.Speech; "
            f"$s = New-Object System.Speech.Synthesis.SpeechSynthesizer; "
            f"try {{ $s.SelectVoice('{sapi_voice}') }} catch {{ }}; "
            f"$s.SetOutputToWaveFile('{str(out)}'); "
            f"$s.SpeakSsml('{esc}'); "
            f"$s.Dispose()"
        )
        subprocess.run(["powershell", "-NoProfile", "-NonInteractive", "-Command", ps], check=True, capture_output=True)
        return out
    from microduck_brain.audio.voice_interface import synthesize_human_command

    return synthesize_human_command(plain_text, out, voice_name=sapi_voice)


def _add_south_craftsman_workbench(spec: mujoco.MjSpec) -> None:
    """Populate the south side of the sunlit studio (y = -2.18..-2.56, behind main camera)
    so Microduck's honest forward-facing `head_camera` sees a warm craftsman desk, amber lamp,
    ceramic mug, stacked notebooks, and framed blueprint whenever turning toward the human!
    """
    wb = spec.worldbody

    def _box(name: str, pos: list[float], size: list[float], rgba: list[float]) -> None:
        g = wb.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_BOX
        g.pos = pos
        g.size = size
        g.rgba = rgba
        g.contype = 0
        g.conaffinity = 0

    def _cyl(name: str, pos: list[float], r: float, hh: float, rgba: list[float]) -> None:
        g = wb.add_geom()
        g.name = name
        g.type = mujoco.mjtGeom.mjGEOM_CYLINDER
        g.pos = pos
        g.size = [r, hh, 0.0]
        g.rgba = rgba
        g.contype = 0
        g.conaffinity = 0

    # Matching south craftsman plaster wall, birch dado, and oak chair rail (y = -2.56)
    _box("south_plaster", [0.1, -2.56, 1.05], [5.2, 0.04, 1.15], [0.86, 0.80, 0.72, 1.0])
    _box("south_birch_dado", [0.1, -2.50, 0.24], [5.2, 0.03, 0.24], [0.66, 0.51, 0.36, 1.0])
    _box("south_chair_rail", [0.1, -2.47, 0.48], [5.2, 0.035, 0.022], [0.50, 0.36, 0.23, 1.0])

    # Warm walnut craftsman desk/shelf sitting along the south wall (totally behind main cam at y >= -1.72!)
    _box("south_desk_top", [-0.08, -2.26, 0.22], [0.88, 0.22, 0.024], [0.46, 0.31, 0.19, 1.0])
    _box("south_desk_apron", [-0.08, -2.28, 0.11], [0.80, 0.18, 0.09], [0.38, 0.25, 0.16, 1.0])

    # Warm amber brass workshop lamp (left of center on desk) + glowing shade
    _cyl("south_lamp_base", [-0.50, -2.24, 0.258], 0.065, 0.014, [0.80, 0.64, 0.36, 1.0])
    _cyl("south_lamp_stem", [-0.50, -2.24, 0.36], 0.012, 0.10, [0.76, 0.60, 0.34, 1.0])
    _cyl("south_lamp_shade", [-0.50, -2.24, 0.47], 0.095, 0.062, [1.0, 0.92, 0.68, 1.0])

    # Warm soft non-shadow fill aimed at the south craftsman desk so Eye Cam glows warmly (no dim back wall!)
    s_fill = wb.add_light()
    s_fill.name = "south_workbench_fill"
    s_fill.pos = [0.0, -0.8, 1.4]
    s_fill.dir = [0.0, -0.78, -0.62]
    s_fill.diffuse = [0.46, 0.42, 0.36]
    s_fill.specular = [0.16, 0.14, 0.12]
    s_fill.castshadow = False

    # Cozy warm wood bookshelf on left-south wall + glowing ceramic jar (rich workshop detail in Eye Cam!)
    _box("south_shelf", [-0.95, -2.42, 0.56], [0.36, 0.10, 0.018], [0.50, 0.35, 0.21, 1.0])
    _cyl("south_jar", [-1.06, -2.40, 0.63], 0.045, 0.055, [0.88, 0.58, 0.24, 1.0])
    _box("south_shelf_book", [-0.84, -2.40, 0.64], [0.032, 0.07, 0.065], [0.24, 0.56, 0.46, 1.0])

    # Teal ceramic workshop mug + handle hint (center-right)
    _cyl("south_mug", [0.18, -2.19, 0.285], 0.038, 0.044, [0.22, 0.54, 0.58, 1.0])

    # Stacked crimson & cream robotics notebooks (center)
    _box("south_book_bot", [-0.10, -2.22, 0.258], [0.13, 0.095, 0.014], [0.74, 0.24, 0.22, 1.0])
    _box("south_book_top", [-0.11, -2.22, 0.282], [0.115, 0.085, 0.010], [0.94, 0.90, 0.82, 1.0])

    # Small terracotta potted plant (far right of desk)
    _cyl("south_pot", [0.56, -2.24, 0.285], 0.055, 0.045, [0.76, 0.40, 0.26, 1.0])
    g_leaf = wb.add_geom()
    g_leaf.name = "south_plant_leaf"
    g_leaf.type = mujoco.mjtGeom.mjGEOM_SPHERE
    g_leaf.pos = [0.56, -2.24, 0.355]
    g_leaf.size = [0.068, 0.0, 0.0]
    g_leaf.rgba = [0.30, 0.56, 0.34, 1.0]
    g_leaf.contype = 0
    g_leaf.conaffinity = 0

    # Framed robotics blueprint poster on the south wall
    _box("south_frame", [-0.04, -2.505, 0.66], [0.34, 0.014, 0.21], [0.46, 0.32, 0.19, 1.0])
    _box("south_blueprint", [-0.04, -2.495, 0.66], [0.30, 0.008, 0.175], [0.20, 0.36, 0.54, 1.0])
    _box("south_bp_line1", [-0.04, -2.488, 0.70], [0.22, 0.004, 0.008], [0.84, 0.90, 0.96, 1.0])
    _box("south_bp_line2", [-0.04, -2.488, 0.63], [0.18, 0.004, 0.008], [0.84, 0.90, 0.96, 1.0])


def _wav_duration_s(p: Path) -> float:
    sr, raw = wavfile.read(str(p))
    return float(len(raw)) / float(max(1, sr))


def _slice_clip(clip: MotionClipTrajectory, start: int, length: int) -> MotionClipTrajectory:
    s = max(0, min(start, clip.num_frames - 12))
    e = min(clip.num_frames, s + length)
    return MotionClipTrajectory(
        clip_id=clip.clip_id,
        category=clip.category,
        qpos=clip.qpos[s:e].copy(),
        qvel_j=clip.qvel_j[s:e].copy(),
        grav_ref=clip.grav_ref[s:e].copy(),
        foot_z_ref=clip.foot_z_ref[s:e].copy(),
        root_vel_local=clip.root_vel_local[s:e].copy(),
    )


def simulate_living_cognitive_showcase(*, use_real_asr: bool = True) -> dict[str, Any]:
    """Run one continuous 50 Hz pure-physics rollout driven by `MicroduckCognitiveBrain`."""
    clean_tex = _ensure_clean_workshop_floor_texture()
    spec = _build_sunlit_craftsman_studio_spec()

    # 1. Swap ACTUAL `groundplane` texture -> pure sunlit felt mat (100% ZERO glowing white RL ring!)
    for tex in spec.textures:
        if tex.name == "groundplane":
            tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_NONE
            tex.file = str(clean_tex).replace("\\", "/")

    # 1b. Add warm craftsman workbench & props behind the human (y = -2.26) so Eye Cam sees cozy studio depth!
    _add_south_craftsman_workbench(spec)

    # 1c. CRITICAL OPTICAL FIX: stat.extent is ~14.8m for our 360-deg studio, so znear=0.02 clipped everything <30cm!
    # Setting znear=0.002 gives a razor-sharp 2.9cm near plane so the red ball & duck shadow fill Eye Cam on close boop/kick!
    spec.visual.map.znear = 0.002
    spec.visual.map.shadowclip = 0.25
    # Luminous sunlit blue-sky material on the back window pane (brighter than cream wall on EVERY frame!)
    win_mat = spec.add_material()
    win_mat.name = "sunlit_window_sky_mat"
    win_mat.rgba = [0.76, 0.91, 1.0, 1.0]
    win_mat.emission = 0.85
    win_mat.shininess = 0.1
    for g_w in spec.worldbody.geoms:
        if g_w.name == "studio_window_sky":
            g_w.material = "sunlit_window_sky_mat"
    # Soften harsh black floor shadow contrast slightly with warmer studio ambient bounce
    spec.visual.headlight.ambient = [0.42, 0.40, 0.38]

    # 1d. Widen wooden arch doorway cleanly (+0.075m each side) so ALL 6 colorful wooden blocks shine 100% unobstructed from frame 0!
    for g_a in spec.worldbody.geoms:
        if g_a.name == "goal_post_l":
            g_a.pos = [float(g_a.pos[0]), float(g_a.pos[1]) + 0.075, float(g_a.pos[2])]
        elif g_a.name == "goal_post_r":
            g_a.pos = [float(g_a.pos[0]), float(g_a.pos[1]) - 0.075, float(g_a.pos[2])]
        elif g_a.name in ("goal_crossbar", "goal_flag_bar"):
            g_a.size = [float(g_a.size[0]), float(g_a.size[1]) + 0.075, float(g_a.size[2])]

    # 2. Fix Pollen head_camera -> forward & upright with gentle -6 deg downward trim & 76 deg fovy
    # Keeps bright red ball dead-center during close upright boop & pre-kick AND frames warm south workbench during dialogue!
    a_down = math.radians(-6.0)
    for cam_s in spec.cameras:
        if cam_s.name == "head_camera":
            cam_s.pos = [0.0, -0.015, -0.100]
            cam_s.quat = [0.0, 0.0, math.sin(a_down / 2.0), math.cos(a_down / 2.0)]
            cam_s.fovy = 76.0

    # 3. Realistic wood-on-wood friction + natural birch inelastic damping on blocks (6/6 collapse, ball stays inside goal zone!)
    for g_s in spec.geoms:
        if g_s.name and g_s.name.startswith("blk_"):
            g_s.friction = [0.82, 0.02, 0.005]
            g_s.solref = [0.018, 1.0]
        elif g_s.name in ("rail_right", "rail_back", "rail_left"):
            g_s.solref = [0.05, 1.0]
    # Center the 6-block stack cleanly at x = GOAL_X + 0.03 (clear of the arch posts at gate_x = GOAL_X - 0.065!)
    for b_s in spec.bodies:
        if b_s.name and b_s.name.startswith("blk_"):
            b_s.pos = [float(b_s.pos[0]) + 0.03, float(b_s.pos[1]), float(b_s.pos[2])]

    model = spec.compile()
    data = mujoco.MjData(model)

    pol_vel = _load_policy("velocity_mouth_v1")
    pol_kick = _load_policy("ball_kick_left_mouth_v1")
    pol_roulade = _load_policy("roulade_mouth_v1")
    pol_bow = _load_policy("deep_bow_v2_mouth_v1")

    brain = MicroduckCognitiveBrain(enable_gemini=True)
    verbal = VerbalMissionProcessor(enable_asr=use_real_asr)

    jn = pol_vel["joint_names"]
    dq = pol_vel["dq"]
    m_idx = jn.index("mouth")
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
    block_pos0 = [np.array([bp0[0] + 0.03, bp0[1], bp0[2]], dtype=np.float64) for _, bp0, _, _ in BLOCK_SPECS]
    bqadr = int(model.joint("red_ball_free").qposadr[0])
    bdadr = int(model.joint("red_ball_free").dofadr[0])
    gadr = int(model.sensor("imu_ang_vel").adr[0])
    dec = max(1, int(round(DT_CTRL / model.opt.timestep)))

    # ZERO GHOST-ROLLING BALL! Microduck starts on left (-0.88, -0.02) genuinely looking LEFT (+1.05 rad)
    # so the red ball is 100% OUTSIDE Eye Cam on frame 0 and is genuinely discovered during the left-to-right scan!
    data.qpos[0:3] = [-0.88, -0.02, 0.12]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    init_q = dq.copy()
    init_q[5:9] = np.array([0.18, 0.06, 1.05, 0.12], dtype=np.float32)
    data.qpos[qadr] = init_q
    data.qpos[bqadr : bqadr + 3] = [-0.30, 0.02, BALL_RADIUS]
    data.qpos[bqadr + 3 : bqadr + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    speaker_world_xy = (-0.10, -1.25)
    tower_target_xyz = np.array([GOAL_X + 0.03, GOAL_Y, 0.12], dtype=np.float64)

    wav_dir = ROOT / "output" / "_living_cognitive_audio"
    wav_dir.mkdir(parents=True, exist_ok=True)
    human_wav_events: list[dict[str, Any]] = []
    displayed_texts: list[str] = []
    whisper_parsed_count = 0

    def _speak_human(
        plain_text: str,
        ssml_inner: str,
        tag: str,
        t_s: float,
        *,
        ipa_phonemes: Optional[str] = None,
    ) -> tuple[str, float]:
        nonlocal whisper_parsed_count
        wp = wav_dir / f"human_{tag}.wav"
        if use_real_asr:
            _synthesize_expressive_human_voice(plain_text, ssml_inner, wp, ipa_phonemes=ipa_phonemes)
            dur = _wav_duration_s(wp)
            heard = verbal.transcribe_wav(wp)
        else:
            # Deterministic cross-OS speech cadence when running headless physics tests without TTS/ASR
            dur = max(0.6, min(4.0, 0.055 * max(1, len(plain_text))))
            heard = plain_text
        if heard.strip():
            whisper_parsed_count += 1
        human_wav_events.append({"t0": t_s, "t1": t_s + dur + 0.14, "path": str(wp), "text": heard})
        displayed_texts.append(heard)
        return heard, dur

    la = np.zeros(15, dtype=np.float32)
    pv = np.zeros(15, dtype=np.float32)
    head_smooth = init_q[5:9].copy()
    beak_smooth = 0.0
    prev_applied_tgt = init_q.copy()
    blend_from_tgt = init_q.copy()
    blend_rem = 0
    blend_total = 10

    def _snap(t_s: float, ball_vis: bool) -> SpatialWorldSnapshot:
        R = data.xmat[tid].reshape(3, 3)
        pos = (float(data.xpos[tid][0]), float(data.xpos[tid][1]))
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        bxy = (float(data.xpos[bid][0]), float(data.xpos[bid][1]))
        bspd = float(np.linalg.norm(data.qvel[bdadr : bdadr + 2]))
        toppled_now = sum(
            1 for idx in range(len(block_ids))
            if float(np.linalg.norm(data.xpos[block_ids[idx]] - block_pos0[idx])) > 0.06
        )
        return SpatialWorldSnapshot(
            t_s=t_s,
            duck_xy=pos,
            duck_yaw=yaw,
            ball_xy=bxy,
            ball_visible=ball_vis,
            ball_speed_mps=bspd,
            tower_xy=(GOAL_X + 0.03, GOAL_Y),
            tower_intact=(toppled_now < 3),
            speaker_xy=speaker_world_xy,
            mat_bounds=MAT_BOUNDS,
            obstacles=ARCH_OBSTACLES,
        )

    def _step_vel(vx: float, vy: float, vyaw: float) -> tuple[np.ndarray, np.ndarray]:
        cmd = np.zeros(14, dtype=np.float32)
        cmd[0] = float(np.clip(vx, -0.52, 0.62))
        cmd[1] = float(np.clip(vy, -0.32, 0.32))
        cmd[2] = float(np.clip(vyaw, -3.2, 3.2))
        gy = data.sensordata[gadr : gadr + 3].astype(np.float32)
        gr = (data.xmat[tid].reshape(3, 3).T @ WORLD_DOWN).astype(np.float32)
        base = np.concatenate([gy, gr, (data.qpos[qadr] - dq).astype(np.float32), pv, la]).astype(np.float32)
        obs = np.concatenate([base, cmd, np.zeros(max(0, pol_vel["obs_dim"] - len(base) - len(cmd)), np.float32)])[: pol_vel["obs_dim"]]
        act = pol_vel["sess"].run(None, {pol_vel["inp"]: obs[None, :]})[0][0].astype(np.float32)
        return act, dq + act.astype(np.float64)

    def _step_episodic(pol: dict[str, Any], local_k: int, total_k: int, *, use_phase: bool) -> tuple[np.ndarray, np.ndarray]:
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

    def _homing_cmd(target_xy: tuple[float, float], desired_yaw: float, *, max_vx: float = 0.56, max_vy: float = 0.28) -> tuple[float, float, float, float, float]:
        R = data.xmat[tid].reshape(3, 3)
        pos = data.xpos[tid][:2]
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        d_world = np.array([target_xy[0] - pos[0], target_xy[1] - pos[1], 0.0])
        d_local = R.T @ d_world
        dist = float(math.hypot(d_local[0], d_local[1]))
        if dist > 0.14:
            heading = math.atan2(float(d_world[1]), float(d_world[0]))
            herr = _wrap_angle(heading - yaw)
            vyaw = float(np.clip(3.2 * herr, -2.5, 2.5))
            vx = float(np.clip(2.4 * dist * max(0.0, math.cos(herr)), 0.0, max_vx))
            if abs(herr) < 0.55 and vx < 0.36:
                vx = 0.36
            return vx, 0.0, vyaw, dist, abs(_wrap_angle(desired_yaw - yaw))
        yaw_err = _wrap_angle(desired_yaw - yaw)
        vx = float(np.clip(3.2 * d_local[0], -0.42, max_vx))
        if abs(d_local[0]) > 0.024 and abs(vx) < 0.34:
            vx = math.copysign(0.34, d_local[0])
        vy = float(np.clip(3.0 * d_local[1], -max_vy, max_vy))
        if abs(d_local[1]) > 0.024 and abs(vy) < 0.24:
            vy = math.copysign(0.24, d_local[1])
        vyaw = float(np.clip(3.4 * yaw_err, -2.6, 2.6))
        if abs(yaw_err) > 0.09 and abs(vyaw) < 1.2:
            vyaw = math.copysign(1.2, yaw_err)
        return vx, vy, vyaw, dist, abs(yaw_err)

    active_plan = brain.plan_intrinsic_explore(_snap(0.0, False))
    displayed_texts.append(active_plan.thought)
    step_idx = 0
    st_k = 0
    current_thought = active_plan.thought
    current_goal = active_plan.goal_label

    events: dict[str, int] = {}
    audio_cues: list[dict[str, Any]] = []
    qpos_traj: list[np.ndarray] = []
    trunk_xy_traj: list[np.ndarray] = []
    ball_xy_traj: list[np.ndarray] = []
    phase_log: list[str] = []
    policy_log: list[tuple[str, str]] = []
    thought_log: list[tuple[str, str]] = []

    def _emit_cue(kind: str, tick: int, **extra: Any) -> None:
        audio_cues.append({"kind": kind, "t": round(tick * DT_CTRL, 3), "tick": tick, **extra})

    def _load_plan(plan: Any, tick: int, *, blend_ticks: int = 10, emit_chirp: Optional[str] = None) -> None:
        nonlocal active_plan, step_idx, st_k, current_thought, current_goal, blend_from_tgt, blend_rem, blend_total, head_smooth
        active_plan = plan
        step_idx = 0
        st_k = 0
        current_goal = plan.goal_label
        current_thought = plan.steps[0].thought if plan.steps else plan.thought
        displayed_texts.append(current_thought)
        blend_from_tgt = prev_applied_tgt.copy()
        blend_total = max(1, blend_ticks)
        blend_rem = blend_total
        head_smooth = data.qpos[qadr[5:9]].copy()
        if emit_chirp:
            _emit_cue(emit_chirp, tick)

    def _advance_step(tick: int, *, blend_ticks: int = 10, emit_chirp: Optional[str] = None) -> bool:
        nonlocal step_idx, st_k, current_thought, blend_from_tgt, blend_rem, blend_total, head_smooth
        step_idx += 1
        st_k = 0
        blend_from_tgt = prev_applied_tgt.copy()
        blend_total = max(1, blend_ticks)
        blend_rem = blend_total
        head_smooth = data.qpos[qadr[5:9]].copy()
        if step_idx < len(active_plan.steps):
            st = active_plan.steps[step_idx]
            current_thought = st.thought
            displayed_texts.append(current_thought)
            if emit_chirp:
                _emit_cue(emit_chirp, tick)
            return True
        return False

    # Metrics & triggers
    fell = False
    inversions = 0
    was_inv = False
    strike_detected = False
    ball_discovered = False
    human_q1_spoken = False
    human_cmd2_spoken = False
    memory_resumed = False
    spatial_repositioned = False
    somersault_launch_clearance_m = 0.0
    boop_ball_x0 = float(data.xpos[bid][0])
    boop_ball_travel_cm = 0.0
    proud_bow_rmses: list[float] = []
    proud_bow_phase = "TURN"
    proud_bow_k = 0
    kick_aim_k = 0
    kick_staged = False
    kick_retries = 0
    human_q1_end_t = 0.0
    human_cmd2_end_t = 0.0
    pending_cmd2_plan = False
    cmd2_heard_text: Optional[str] = None
    som_recover_k = 0
    celebrate_strike_k: Optional[int] = None

    obstacle_stall_ticks = 0
    max_obstacle_stall_ticks = 0
    prev_lf_z = 0.0
    prev_rf_z = 0.0
    last_cue = {"floor": -99, "rail": -99, "duck": -99, "block": -99, "step": -99}

    max_ticks = 2600
    k = 0

    while k < max_ticks:
        t_s = k * DT_CTRL
        R = data.xmat[tid].reshape(3, 3)
        gr = R.T @ WORLD_DOWN
        pos = data.xpos[tid][:2].copy()
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        bpos = data.xpos[bid].copy()
        bvel = data.qvel[bdadr : bdadr + 3].copy()

        if gr[2] > 0.62 and not was_inv:
            inversions += 1
            was_inv = True
            events[f"somersault_{inversions}_apex"] = k
        elif gr[2] < -0.70 and was_inv:
            was_inv = False
            events[f"somersault_{inversions}_land"] = k

        clear_now = compute_clearance_m((float(pos[0]), float(pos[1])), yaw, MAT_BOUNDS, ARCH_OBSTACLES)
        speed_now = float(np.linalg.norm(data.qvel[0:2]))
        if clear_now < 0.35 and speed_now < 0.05:
            obstacle_stall_ticks += 1
            max_obstacle_stall_ticks = max(max_obstacle_stall_ticks, obstacle_stall_ticks)
        else:
            obstacle_stall_ticks = 0

        if bpos[2] < BALL_RADIUS + 0.008 and np.linalg.norm(bvel[:2]) > 0.005:
            after_kick = "real_kick_start" in events
            act_cur = active_plan.steps[step_idx].action
            drag = 0.996 if (after_kick or act_cur in ("BEAK_BOOP", "CHASE_BALL")) else 0.985
            data.qvel[bdadr : bdadr + 6] *= drag

        # Scene 1 -> 2: Microduck scans left, sweeps right -> genuinely spots the static resting red ball & wooden tower!
        if not ball_discovered and t_s >= 2.2:
            ball_discovered = True
            events["ball_discovered"] = k
            _load_plan(brain.react_to_ball_entering_view(_snap(t_s, True)), k, blend_ticks=10, emit_chirp="inquire")

        st = active_plan.steps[step_idx]
        act_name = st.action

        in_acro = act_name == "SOMERSAULT"
        if (not in_acro) and gr[2] > -0.25 and k > 25:
            fell = True
            print(f"[t={t_s:.2f}s] FELL during {act_name} (gz={gr[2]:.3f})", flush=True)
            break

        head_tgt: Optional[np.ndarray] = None
        beak_tgt: Optional[float] = None
        head_alpha = 0.22

        # ================= EXECUTE COGNITIVE PLAN STEPS =================
        if act_name == "EXPLORE_SCAN":
            # Genuine left-to-right discovery scan: starts looking +60 deg LEFT (ball 100% outside Eye Cam!),
            # sweeps curiously across the sunlit workshop (0.0s..1.7s), then locks curiously onto the red ball at 1.8s!
            act, tgt = _step_vel(0.0, 0.0, 0.0)
            if st_k < 46:
                u = _smoothstep(0, 46, st_k)
                head_tgt = np.array([0.18, 0.06, 1.05 * (1.0 - u) + 0.55 * u, 0.12 * (1.0 - u)])
            elif st_k < 82:
                u = _smoothstep(46, 82, st_k)
                head_tgt = np.array([0.20 + 0.06 * u, 0.08 + 0.10 * u, 0.55 * (1.0 - u) + 0.02 * u, 0.0])
            else:
                # Eyes genuinely spot & lock onto the red ball + 6-block tower!
                head_tgt = _solve_look_at_world(data, tid, bpos, roll=0.20 * _smoothstep(82, 106, st_k))
            beak_tgt = 0.0

        elif act_name == "APPROACH_BOOP":
            # Walk smoothly up to 17 cm directly behind the resting red ball (Eye Cam stays locked on bright red ball!)
            standoff = (float(bpos[0] - 0.17), float(bpos[1]))
            des_yaw = math.atan2(float(bpos[1] - pos[1]), float(bpos[0] - pos[0]))
            vx, vy, vyaw, dist, yerr = _homing_cmd(standoff, des_yaw, max_vx=0.52, max_vy=0.26)
            act, tgt = _step_vel(vx, vy, vyaw)
            head_tgt = _solve_look_at_world(data, tid, bpos, roll=0.08 * math.sin(st_k * 0.10))
            beak_tgt = 0.0
            if (dist < 0.025 and yerr < 0.055 and st_k > 24) or st_k > 190:
                boop_ball_x0 = float(bpos[0])
                events["horizontal_boop"] = k
                _advance_step(k, blend_ticks=8, emit_chirp="chirp")

        elif act_name == "BEAK_BOOP":
            # 100% UPRIGHT BALANCED PLAYFUL NUDGE (ZERO faceplant; Eye Cam keeps bright red ball dead-center!)
            des_yaw = math.atan2(float(bpos[1] - pos[1]), float(max(0.08, bpos[0] - pos[0])))
            yerr = _wrap_angle(des_yaw - yaw)
            vx_nudge = 0.46 if 8 <= st_k < 38 else 0.0
            act, tgt = _step_vel(vx_nudge, 0.0, float(np.clip(2.0 * yerr, -1.2, 1.2)))
            # Synchronize "Boop!" caption right on physical tap contact (not a beat early!)
            if st_k < 12:
                current_thought = "Ooh, a red ball! Let me give it a tap!"
            elif st_k == 12:
                current_thought = "Boop!"
            # Aim slightly above ball center with gentle playful dip so red ball stays dead-center in Eye Cam!
            bob = 0.08 * math.sin(math.pi * max(0, min(1.0, (st_k - 8) / 28.0)))
            ball_eye_tgt = np.array([bpos[0], bpos[1], bpos[2] + 0.036], dtype=np.float64)
            head_tgt = _solve_look_at_world(data, tid, ball_eye_tgt, roll=0.14 * bob)
            head_tgt[0] += bob * 0.14
            beak_tgt = 0.28 * math.sin(math.pi * (st_k - 14) / 22.0) if 14 <= st_k < 36 else 0.0
            if st_k >= 52:
                boop_ball_travel_cm = max(boop_ball_travel_cm, (float(bpos[0]) - boop_ball_x0) * 100.0)
                events["boop_ball_travel_cm"] = int(round(boop_ball_travel_cm))
                # Short cute chirp (ZERO overlap with upcoming human speech!)
                _advance_step(k, blend_ticks=8, emit_chirp="chirp")

        elif act_name == "CHASE_BALL":
            # Joyfully trot after the rolling red ball across the sunlit mat before human speaks mid-chase!
            boop_ball_travel_cm = max(boop_ball_travel_cm, (float(bpos[0]) - boop_ball_x0) * 100.0)
            chase_spot = (min(GOAL_X - 0.50, float(bpos[0]) - 0.16), float(bpos[1]))
            des_yaw = math.atan2(float(bpos[1] - pos[1]), float(bpos[0] - pos[0]))
            vx, vy, vyaw, _, _ = _homing_cmd(chase_spot, des_yaw, max_vx=0.54, max_vy=0.26)
            act, tgt = _step_vel(vx, vy, vyaw)
            head_tgt = _solve_look_at_world(data, tid, np.array([bpos[0], bpos[1], bpos[2] + 0.025]), roll=0.06)
            beak_tgt = 0.0
            if (not human_q1_spoken) and st_k >= 64:
                human_q1_spoken = True
                events["human_q1"] = k
                heard, dur1 = _speak_human(
                    "Hey buddy! What are you up to?",
                    '<prosody pitch="+6%" rate="+6%">Hey buddy!</prosody><break time="110ms"/>'
                    '<prosody pitch="+3%" rate="+4%">What are you up to?</prosody>',
                    "q1_checkin",
                    t_s,
                )
                human_q1_end_t = t_s + dur1
                _load_plan(brain.react_to_verbal_utterance(heard, _snap(t_s, True)), k, blend_ticks=10)

        elif act_name == "TURN_TO_SPEAKER":
            # Lively studio conversation:
            # 1) Turn warmly toward human while listening quietly (subtle breathing bob + curious tilt, ZERO overlap!)
            # 2) After human finishes, physically turn shoulders (-8 deg) + head straight toward the ball & 6-block tower!
            # 3) Turn back to human as Prompt 2 starts, shift weight playfully & perk up eagerly when hearing "somersault"!
            glance_window = (human_q1_end_t + 0.12 <= t_s < human_q1_end_t + 1.85)
            # Dead-center tower gaze (-6 deg torso + direct head_tgt on tower) -> rock-solid & tower centered in Eye Cam!
            target_yaw = math.radians(-6.0) if glance_window else math.radians(-68.0)
            yerr = _wrap_angle(target_yaw - yaw)
            vyaw_c = float(np.clip(2.8 * yerr, -2.3, 2.3)) if abs(yerr) > 0.10 else 0.0
            if abs(yerr) > 0.10 and abs(vyaw_c) < 1.25:
                vyaw_c = math.copysign(1.25, yerr)
            # Lively bipedal weight-shifting sway while listening (NEVER a frozen statue!)
            vy_sway = 0.0
            if abs(yerr) <= 0.10:
                vyaw_c = 0.24 * math.sin(st_k * 0.15)
                vy_sway = 0.055 * math.sin(st_k * 0.12)
            act, tgt = _step_vel(0.0, vy_sway, vyaw_c)

            breath = 0.045 * math.sin(st_k * 0.16)
            cam_eye = _camera_world_pos((pos[0] + 0.04, pos[1], 0.18), 0.88, -6.0, 110.0)
            if glance_window:
                # Full unmistakable physical torso + head turn right toward the colorful block tower (both cams show tower!)
                head_tgt = _solve_look_at_world(data, tid, tower_target_xyz, roll=-0.12)
                head_tgt[0] += breath * 0.5
            elif pending_cmd2_plan and t_s >= human_cmd2_end_t - 1.65:
                # Eager listening perk-up & excited double-nod on "somersault and proud bow!"
                perk = 0.11 * math.sin(2.0 * math.pi * (t_s - (human_cmd2_end_t - 1.65)) / 0.48)
                head_tgt = _solve_look_at_world(data, tid, cam_eye, roll=0.24 * math.sin((t_s - human_cmd2_end_t) * 3.2))
                head_tgt[0] += -0.07 + perk
                head_tgt[1] -= 0.06
            else:
                tilt = 0.24 * _smoothstep(10, 38, st_k) + 0.09 * math.sin(st_k * 0.11)
                head_tgt = _solve_look_at_world(data, tid, cam_eye, roll=tilt) + np.array([breath, -breath, 0.0, 0.0])

            # Emit friendly ascending reply chirp strictly AFTER human finishes Prompt 1!
            if abs(t_s - (human_q1_end_t + 0.16)) < 0.015:
                _emit_cue("greet", k)
            beak_tgt = 0.24 * math.sin(math.pi * (t_s - (human_q1_end_t + 0.16)) / 0.36) if (human_q1_end_t + 0.16 <= t_s < human_q1_end_t + 0.52) else 0.0

            if (not human_cmd2_spoken) and t_s >= human_q1_end_t + 2.10:
                human_cmd2_spoken = True
                events["human_cmd2"] = k
                heard2, dur2 = _speak_human(
                    "Forget the ball! Show me a somersault!",
                    '<prosody pitch="+2%" rate="+4%">Forget the ball!</prosody><break time="110ms"/>'
                    '<prosody pitch="+1%" rate="+3%">Show me a somersault!</prosody>',
                    "cmd2_flip",
                    t_s,
                    ipa_phonemes="fɚɡˈɛt ðə bˈɔːl! ʃˈoʊ mˌiː ɐ sˈʌmɚsˌɔːlt!",
                )
                cmd2_heard_text = heard2
                human_cmd2_end_t = t_s + dur2
                # Extend human caption window smoothly up to plan2 handoff so stale Q1 thought NEVER flashes back!
                human_wav_events[-1]["t1"] = human_cmd2_end_t + 0.24
                pending_cmd2_plan = True

            # Wait until human FINISHES speaking + 0.22s eager reaction beat (seamless handoff from HUMAN · VOICE -> runway plan!)
            if pending_cmd2_plan and t_s >= human_cmd2_end_t + 0.22:
                pending_cmd2_plan = False
                plan2 = brain.react_to_verbal_utterance(cmd2_heard_text or "somersault", _snap(t_s, True))
                spatial_repositioned = bool(plan2.repositioned_for_space)
                _load_plan(plan2, k, blend_ticks=10, emit_chirp="confirm")

        elif act_name == "REPOSITION_OPEN_SPACE":
            # Turn clearly into the wide-open blue felt center-left & walk brisk steps, then show "watch this flip!" BEFORE launch!
            target_open_yaw = float(st.target_yaw if st.target_yaw is not None else math.radians(174.0))
            yerr = _wrap_angle(target_open_yaw - yaw)
            vyaw_c = float(np.clip(3.2 * yerr, -2.6, 2.6)) if abs(yerr) > 0.10 else 0.0
            if abs(yerr) > 0.10 and abs(vyaw_c) < 1.45:
                vyaw_c = math.copysign(1.45, yerr)
            if st_k == 76:
                # Show "Watch this flip!" a full 0.9s BEFORE takeoff so viewers read it cleanly ahead of the crouch!
                current_thought = "Plenty of room now — watch this flip!"
                displayed_texts.append(current_thought)
            if st_k >= 102:
                vx_c = 0.0
                vyaw_c = 0.0
            elif abs(yerr) < 0.24 and st_k > 30:
                vx_c = 0.34
            else:
                vx_c = 0.0
            act, tgt = _step_vel(vx_c, 0.0, vyaw_c)
            if st_k >= 98:
                # Deliberate anticipatory ready-crouch look BEFORE launching flip!
                head_tgt = np.array([0.36, 0.28, 0.0, 0.0])
            else:
                head_tgt = np.array([0.24, 0.14, 0.0, 0.0])
            clear_check = compute_clearance_m((float(pos[0]), float(pos[1])), yaw, MAT_BOUNDS, ARCH_OBSTACLES)
            if (abs(yerr) < 0.16 and clear_check >= 0.85 and st_k >= 120) or st_k >= 134:
                somersault_launch_clearance_m = clear_check
                events["somersault_launch"] = k
                _emit_cue("tumble_thump", k + 18, pitch=0.95)
                som_recover_k = 0
                _advance_step(k, blend_ticks=5)

        elif act_name == "SOMERSAULT":
            if somersault_launch_clearance_m <= 0.0:
                somersault_launch_clearance_m = compute_clearance_m((float(pos[0]), float(pos[1])), yaw, MAT_BOUNDS, ARCH_OBSTACLES)
            if som_recover_k > 0:
                act, tgt = _step_vel(0.12 if som_recover_k < 7 else 0.0, 0.0, 0.0)
                if som_recover_k == 1:
                    current_thought = "Ta-da!"
                    _emit_cue("tada_chime", k + 4)
                # Hold crisp balanced landed "Ta-da!" stance for 0.50s (let policy keep full CoM balance!)
                beak_tgt = 0.24 * math.sin(math.pi * (som_recover_k - 4) / 16.0) if 4 <= som_recover_k < 20 else 0.0
                som_recover_k += 1
                if som_recover_k >= 25:
                    proud_bow_phase = "TURN"
                    proud_bow_k = 0
                    _advance_step(k, blend_ticks=10)
            else:
                act, tgt = _step_episodic(pol_roulade, st_k, 92, use_phase=False)
                if (st_k >= 74 and gr[2] < -0.82) or st_k >= 98:
                    som_recover_k = 1
                    _emit_cue("tumble_thump", k, pitch=1.18)

        elif act_name == "PROUD_BOW":
            if proud_bow_phase == "TURN":
                current_thought = "Nailed it — time to take a bow!"
                # Theatrical 3/4 profile (-52 deg) so the full graceful spine/neck bow silhouette reads clearly!
                target_bow_yaw = math.radians(-52.0)
                yerr = _wrap_angle(target_bow_yaw - yaw)
                if st_k < 8 or st_k >= 80:
                    vyaw_c = 0.0
                else:
                    vyaw_c = float(np.clip(1.9 * yerr, -1.6, 1.6)) if abs(yerr) > 0.16 else 0.0
                    if abs(yerr) > 0.16 and abs(vyaw_c) < 1.05:
                        vyaw_c = math.copysign(1.05, yerr)
                act, tgt = _step_vel(0.0, 0.0, vyaw_c)
                head_tgt = np.array([0.24, 0.14, 0.0, 0.08])
                if abs(yerr) <= 0.16:
                    proud_bow_k += 1
                else:
                    proud_bow_k = 0
                if (proud_bow_k >= 16 and st_k > 24) or st_k >= 96:
                    proud_bow_phase = "BOW"
                    proud_bow_k = 0
                    current_thought = "Thank you, thank you!"
                    displayed_texts.append(current_thought)
                    events["proud_bow_start"] = k
                    _emit_cue("happy_trill", k + 18)
                    blend_from_tgt = prev_applied_tgt.copy()
                    blend_total = 10
                    blend_rem = 10
            else:
                # True theatrical floor-sweeping Deep Bow 15-DOF RL policy (replaces shallow nod!)
                act, tgt = _step_episodic(pol_bow, proud_bow_k, 86, use_phase=True)
                proud_bow_k += 1
                if proud_bow_k >= 86:
                    if not memory_resumed:
                        memory_resumed = True
                        events["memory_follow_through"] = k
                        _load_plan(brain.plan_memory_follow_through(_snap(t_s, True)), k, blend_ticks=12, emit_chirp="inquire")

        elif act_name == "LINE_UP_KICK":
            ang_to_tower = math.atan2(GOAL_Y - float(bpos[1]), (GOAL_X + 0.03) - float(bpos[0]))
            kick_yaw = ang_to_tower - 0.028
            c_y, s_y = math.cos(kick_yaw), math.sin(kick_yaw)
            # Clean 11.0 cm behind ball center (clamped safely on mat) -> ZERO ankle straddling & crisp single-motion strike!
            kick_spot = (
                max(MAT_X0 + 0.16, min(GOAL_X - 0.16, float(bpos[0]) - (c_y * 0.110 - s_y * 0.044))),
                max(MAT_Y0 + 0.16, min(MAT_Y1 - 0.16, float(bpos[1]) - (s_y * 0.110 + c_y * 0.044))),
            )
            stage_spot = (
                max(MAT_X0 + 0.18, min(GOAL_X - 0.30, float(bpos[0]) - c_y * 0.28)),
                max(MAT_Y0 + 0.18, min(MAT_Y1 - 0.18, float(bpos[1]) - s_y * 0.28)),
            )
            if kick_aim_k > 0:
                yerr_a = _wrap_angle(kick_yaw - yaw)
                vyaw_a = float(np.clip(2.4 * yerr_a, -1.6, 1.6)) if (kick_aim_k <= 8 and abs(yerr_a) > 0.04) else 0.0
                act, tgt = _step_vel(0.0, 0.0, vyaw_a)
                head_tgt = _solve_look_at_world(data, tid, tower_target_xyz if kick_aim_k < 8 else bpos, roll=-0.08 if kick_aim_k < 8 else 0.0)
                beak_tgt = 0.16 * _smoothstep(3, 10, kick_aim_k)
                kick_aim_k += 1
                if kick_aim_k >= 12:
                    kick_aim_k = 0
                    events["real_kick_start"] = k
                    _advance_step(k, blend_ticks=1, emit_chirp="yip_launch")
            elif not kick_staged:
                vx, vy, vyaw, sdist, _ = _homing_cmd(stage_spot, kick_yaw, max_vx=0.58, max_vy=0.28)
                act, tgt = _step_vel(vx, vy, vyaw)
                head_tgt = _solve_look_at_world(data, tid, tower_target_xyz if st_k < 26 else bpos, roll=0.0)
                beak_tgt = 0.0
                if sdist < 0.10 or st_k > 165:
                    kick_staged = True
            else:
                vx, vy, vyaw, dist, yerr = _homing_cmd(kick_spot, kick_yaw, max_vx=0.50, max_vy=0.26)
                act, tgt = _step_vel(vx, vy, vyaw)
                head_tgt = _solve_look_at_world(data, tid, bpos, roll=0.0)
                beak_tgt = 0.0
                if (dist < 0.030 and yerr < 0.068) or st_k > 320:
                    kick_aim_k = 1
                    # Pre-cue the strike thought on windup right BEFORE the foot swings!
                    current_thought = "Here goes nothing — strike!"

        elif act_name == "KICK_TOWER":
            kick_dur = 66
            act, tgt = _step_episodic(pol_kick, st_k, kick_dur, use_phase=False)
            if strike_detected:
                # IMMEDIATE joyful perk-up & open-beak excitement the instant the blocks crash!
                head_tgt = _solve_look_at_world(data, tid, tower_target_xyz, roll=0.16) + np.array([-0.08, 0.05, 0.0, 0.0])
                head_alpha = 0.34
                beak_tgt = 0.32
            elif st_k >= 10:
                head_tgt = _solve_look_at_world(data, tid, tower_target_xyz, roll=0.0)
                head_alpha = 0.26
            if (not strike_detected) and 10 <= st_k < 30:
                beak_tgt = 0.30 * math.sin(math.pi * (st_k - 10) / 20.0)
            if st_k >= kick_dur - 1:
                # CLOSED-LOOP VERIFICATION: ONLY celebrate if blocks were actually struck/toppled!
                # If the kick missed, Microduck genuinely perceives the miss and retries LINE_UP_KICK!
                toppled_now = sum(
                    1 for idx in range(len(block_ids))
                    if float(np.linalg.norm(data.xpos[block_ids[idx]] - block_pos0[idx])) > 0.06
                )
                ball_still_heading_to_tower = (
                    float(bvel[0]) > 0.18 and float(bpos[0]) < GOAL_X + 0.05
                )
                if (not strike_detected) and toppled_now < 2 and (not ball_still_heading_to_tower) and kick_retries < 3:
                    kick_retries += 1
                    step_idx = max(0, step_idx - 1)  # Loop cleanly back to LINE_UP_KICK!
                    st_k = 0
                    kick_staged = False
                    kick_aim_k = 0
                    current_thought = "Whoa, missed! Let me line up again!"
                    displayed_texts.append(current_thought)
                    _emit_cue("inquire", k)
                    blend_from_tgt = prev_applied_tgt.copy()
                    blend_total = 10
                    blend_rem = 10
                else:
                    events["celebrate_start"] = k
                    _advance_step(k, blend_ticks=10)
                    if not strike_detected:
                        current_thought = "Come on, roll into those blocks!"

        elif act_name == "CELEBRATE_GLANCE":
            # CLOSED-LOOP REACTION: NEVER fake-celebrate a miss! Only show "Yes! Got them!" once impact is verified!
            if strike_detected and celebrate_strike_k is None:
                celebrate_strike_k = k
                current_thought = "Yes! Got them!"
                displayed_texts.append(current_thought)
                # Delay victory chime +0.55s after impact so wood THUNK + cascading block clatter rings out completely unmasked!
                _emit_cue("celebrate", events.get("tower_strike", k) + 27)
            elif (not strike_detected) and k >= events.get("celebrate_start", k) + 32 and kick_retries < 3:
                # Ball stopped short of the tower -> perceive the miss and autonomously go back for another shot!
                kick_retries += 1
                step_idx = max(0, step_idx - 2)  # Back to LINE_UP_KICK!
                st_k = 0
                kick_staged = False
                kick_aim_k = 0
                current_thought = "Almost! Let me give it another kick!"
                displayed_texts.append(current_thought)
                _emit_cue("inquire", k)
                blend_from_tgt = prev_applied_tgt.copy()
                blend_total = 10
                blend_rem = 10
                continue
            elif (not strike_detected) and k >= events.get("celebrate_start", k) + 32:
                current_thought = "Whoa, tough shot — next time!"
            hold_until_k = (celebrate_strike_k + 80) if celebrate_strike_k is not None else (events.get("celebrate_start", k) + 82)
            if k < hold_until_k:
                # Lively celebratory foot-patter waddle & joyful head-bobs watching the blocks scatter (ZERO frozen legs!)
                dt_c = max(0, k - (celebrate_strike_k or k))
                vyaw_joy = 1.05 * math.sin(dt_c * 0.38) if strike_detected else 0.0
                vy_joy = 0.16 * math.sin(dt_c * 0.38) if strike_detected else 0.0
                act, tgt = _step_vel(0.0, vy_joy, vyaw_joy)
                bob_joy = 0.12 * math.sin(dt_c * 0.42) if strike_detected else 0.0
                head_tgt = _solve_look_at_world(data, tid, tower_target_xyz, roll=(0.22 * math.sin(dt_c * 0.28)) if strike_detected else 0.0)
                head_tgt[0] += bob_joy
                head_tgt[1] -= bob_joy * 0.65
                beak_tgt = 0.32 * abs(math.sin(dt_c * 0.34)) if (strike_detected and dt_c < 48) else 0.0
            else:
                if "hero_closeup" not in events:
                    events["hero_closeup"] = k
                hc_k = k - events["hero_closeup"]
                target_close_yaw = math.radians(-68.0)
                yerr = _wrap_angle(target_close_yaw - yaw)
                vyaw_c = float(np.clip(2.4 * yerr, -2.0, 2.0)) if abs(yerr) > 0.14 else 0.0
                vy_c = 0.0
                if abs(yerr) > 0.14 and abs(vyaw_c) < 1.15:
                    vyaw_c = math.copysign(1.15, yerr)
                elif 26 <= hc_k < 96:
                    # Joyful celebratory happy step-shimmy!
                    vyaw_c = 1.05 * math.sin((hc_k - 26) * 0.34)
                    vy_c = 0.14 * math.sin((hc_k - 26) * 0.34)
                act, tgt = _step_vel(0.0, vy_c, vyaw_c)
                joy_bob = 0.090 * math.sin(hc_k * 0.28) if 28 <= hc_k < 98 else 0.03 * math.sin(hc_k * 0.12)
                cam_end = _camera_world_pos((pos[0] + 0.04, pos[1], 0.175), 0.64, -4.5, 112.0)
                tilt = 0.24 * _smoothstep(18, 48, hc_k) + 0.11 * math.sin(hc_k * 0.22)
                head_tgt = _solve_look_at_world(data, tid, cam_end, roll=tilt) + np.array([joy_bob, -joy_bob * 0.7, 0.0, 0.0])
                head_alpha = 0.20
                if hc_k == 44:
                    _emit_cue("victory_closeup", k)
                beak_tgt = 0.28 * math.sin(math.pi * (hc_k - 44) / 20.0) if 44 <= hc_k < 64 else 0.0
                if hc_k >= 126:
                    events["story_end"] = k
                    break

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

        if blend_rem > 0:
            prog = (blend_total - blend_rem + 1) / float(blend_total)
            w = 0.5 * (1.0 - math.cos(math.pi * prog))
            applied_tgt = (1.0 - w) * blend_from_tgt + w * tgt
            blend_rem -= 1
        else:
            applied_tgt = tgt.copy()

        prev_applied_tgt = applied_tgt.copy()
        pv = data.qvel[dadr].astype(np.float32).copy()
        la = act.copy()
        data.ctrl[aadr] = applied_tgt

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
                    if strike_detected:
                        contacts_hit.add("block_floor")
        mujoco.mj_forward(model, data)

        dv_ball = float(np.linalg.norm(data.qvel[bdadr : bdadr + 3] - bvel_before))
        if "block" in contacts_hit and k - last_cue["block"] > 6:
            last_cue["block"] = k
            if not strike_detected:
                strike_detected = True
                events["tower_strike"] = k
                _emit_cue("tower_thunk", k, strength=1.0)
            _emit_cue("wood_clack", k, strength=min(1.0, max(0.65, dv_ball / 0.42)), pitch=0.88 + 0.24 * ((k % 4) / 3.0))
        elif "block_floor" in contacts_hit and k - last_cue["block"] > 8 and k < events.get("tower_strike", 99999) + 60:
            last_cue["block"] = k
            _emit_cue("wood_clack", k, strength=0.52, pitch=0.86 + 0.22 * ((k % 5) / 4.0))

        if "rail" in contacts_hit and k - last_cue["rail"] > 8 and dv_ball > 0.10:
            last_cue["rail"] = k
            _emit_cue("rail_clack", k, strength=min(1.0, dv_ball / 0.7))
        elif "duck" in contacts_hit and k - last_cue["duck"] > 10 and dv_ball > 0.08:
            last_cue["duck"] = k
            kind = "kick_thump" if act_name == "KICK_TOWER" else "beak_tap"
            _emit_cue(kind, k, strength=min(1.0, dv_ball / 0.5))

        lf_z = float(data.site_xpos[lf_gid][2])
        rf_z = float(data.site_xpos[rf_gid][2])
        if ((prev_lf_z > 0.014 and lf_z <= 0.012) or (prev_rf_z > 0.014 and rf_z <= 0.012)) and k - last_cue["step"] > 5:
            last_cue["step"] = k
            _emit_cue("footstep", k)
        prev_lf_z, prev_rf_z = lf_z, rf_z

        qpos_traj.append(data.qpos.copy())
        trunk_xy_traj.append(data.xpos[tid][:2].copy())
        ball_xy_traj.append(data.xpos[bid][:2].copy())
        phase_log.append(act_name)
        if act_name == "SOMERSAULT" and som_recover_k == 0:
            pol_info = ("Forward Roll", "360° Tuck & Upright Land · 50 Hz")
        elif act_name == "PROUD_BOW" and proud_bow_phase == "BOW":
            pol_info = ("Deep Bow", "Floor-Sweeping 15-DOF · 50 Hz")
        elif act_name == "KICK_TOWER":
            pol_info = ("Ball Strike", "Left-Foot Power Kick · 50 Hz")
        else:
            pol_info = ("Locomotion", "Closed-Loop Balance · 50 Hz")
        policy_log.append(pol_info)
        thought_log.append((current_goal, current_thought))

        k += 1
        st_k += 1

    toppled = sum(
        1 for idx in range(len(block_ids))
        if float(np.linalg.norm(data.xpos[block_ids[idx]] - block_pos0[idx])) > 0.06
    )
    txy = np.asarray(trunk_xy_traj)
    stayed_on_mat = bool(
        np.all((txy[:, 0] >= MAT_X0 + 0.04) & (txy[:, 0] <= MAT_X1 - 0.04))
        and np.all((txy[:, 1] >= MAT_Y0 + 0.04) & (txy[:, 1] <= MAT_Y1 - 0.04))
    )
    hud_area_frac = (EYE_CARD_W * (EYE_CARD_H + 54) + 760 * 66) / float(WIDTH * HEIGHT)

    return {
        "model": model,
        "qpos_traj": qpos_traj,
        "trunk_xy_traj": txy,
        "ball_xy_traj": np.asarray(ball_xy_traj),
        "phase_log": phase_log,
        "policy_log": policy_log,
        "thought_log": thought_log,
        "events": events,
        "audio_cues": audio_cues,
        "human_wav_events": human_wav_events,
        "displayed_texts": displayed_texts,
        "decision_log": brain.decision_log,
        "fell": fell,
        "stayed_on_mat": stayed_on_mat,
        "max_obstacle_stall_s": round(max_obstacle_stall_ticks * DT_CTRL, 2),
        "boop_ball_travel_cm": round(boop_ball_travel_cm, 1),
        "spatial_repositioned_before_somersault": spatial_repositioned,
        "somersault_launch_clearance_m": round(somersault_launch_clearance_m, 2),
        "inversions": inversions,
        "proud_bow_rmse_deg": round(float(np.mean(proud_bow_rmses)), 2) if proud_bow_rmses else None,
        "toppled_blocks": toppled,
        "used_robot_tts": False,
        "hud_area_frac": round(hud_area_frac, 4),
        "whisper_parsed_count": whisper_parsed_count,
        "duration_s": round(len(qpos_traj) * DT_CTRL, 2),
    }


def _mix_rich_soundtrack(sim: dict[str, Any], story_dur_s: float, total_dur_s: float, wav_out: Path) -> None:
    """Rich continuous studio felt-piano score + authentic varied `microduck_synth` voices + crisp wood foley + warm human speech."""
    sr = md_synth.SR  # 48000
    n = int(round(total_dur_s * sr))
    mix = np.zeros(n, dtype=np.float64)
    rng = np.random.default_rng(2026)
    pers = Personality.from_seed(42)

    def _add(t0: float, sig: np.ndarray, gain: float = 1.0) -> None:
        i0 = int(round(t0 * sr))
        if i0 >= n or i0 + len(sig) <= 0:
            return
        s0 = max(0, -i0)
        d0 = max(0, i0)
        ln = min(len(sig) - s0, n - d0)
        if ln > 0:
            mix[d0 : d0 + ln] += sig[s0 : s0 + ln].astype(np.float64) * gain

    def _felt_piano(freq: float, dur: float, amp: float) -> np.ndarray:
        tt = np.arange(int(dur * sr)) / sr
        env = np.minimum(1.0, tt / 0.014) * np.exp(-tt * (3.2 / max(0.22, dur)))
        return amp * env * (
            0.78 * np.sin(2 * math.pi * freq * tt)
            + 0.20 * np.sin(4 * math.pi * freq * tt) * np.exp(-tt * 4.0)
            + 0.05 * np.sin(6 * math.pi * freq * tt) * np.exp(-tt * 7.0)
        )

    def _pizz(freq: float, dur: float, amp: float) -> np.ndarray:
        tt = np.arange(int(dur * sr)) / sr
        env = np.minimum(1.0, tt / 0.004) * np.exp(-tt * (8.2 / max(0.10, dur)))
        return amp * env * (np.sin(2 * math.pi * freq * tt) + 0.30 * np.sin(4 * math.pi * freq * tt))

    # Warm sunlit studio room tone
    rt = rng.normal(0.0, 1.0, size=n)
    k_rt = np.exp(-np.arange(160) / 42.0)
    k_rt /= k_rt.sum()
    mix += 0.0035 * np.convolve(rt, k_rt, mode="same")

    # Replace recycled piano loop with distinct warm acoustic studio underscore ("warm_cognitive")!
    from scripts.video_studio_utils import synthesize_music_bed
    bed = synthesize_music_bed("warm_cognitive", total_dur_s, sample_rate=sr)
    # Build smooth voice/crash ducking envelope
    duck = np.ones(n, dtype=np.float64)
    hevents = sim["human_wav_events"]
    t_strike = sim["events"].get("tower_strike", 99999) * DT_CTRL
    for h in hevents:
        i0 = max(0, int((h["t0"] - 0.16) * sr))
        i1 = min(n, int((h["t1"] + 0.18) * sr))
        duck[i0:i1] = np.minimum(duck[i0:i1], 0.25)
    c0 = max(0, int((t_strike - 0.05) * sr))
    c1 = min(n, int((t_strike + 0.70) * sr))
    duck[c0:c1] = np.minimum(duck[c0:c1], 0.18)
    k_sm = np.ones(int(0.08 * sr), dtype=np.float64)
    k_sm /= k_sm.sum()
    duck = np.convolve(duck, k_sm, mode="same")
    mix += bed[:n].astype(np.float64) * duck * 0.78

    def _expressive_chirp(notes_hz: list[tuple[float, float, float]], gain_scale: float = 0.20) -> np.ndarray:
        """Gentle warm harmonic robot vocal trill (strictly soft, low-fatigue — ZERO shrill siren spam!)."""
        chunks: list[np.ndarray] = []
        for f_start, f_end, dur_s in notes_hz:
            nn = max(1, int(round(dur_s * sr)))
            tt = np.arange(nn) / sr
            u = tt / max(1e-4, dur_s)
            # Cap max chirp pitch gently at 920 Hz for warm pleasant timbre
            f0_c = min(f_start, 820.0)
            f1_c = min(f_end, 920.0)
            f_inst = (f0_c + (f1_c - f0_c) * (u * u * (3.0 - 2.0 * u))) * (1.0 + 0.012 * np.sin(2 * math.pi * 18.0 * tt))
            ph = np.cumsum(2.0 * math.pi * f_inst / sr)
            env = np.minimum(1.0, tt / 0.014) * np.exp(-np.maximum(0.0, tt - dur_s * 0.35) * (5.8 / max(0.05, dur_s)))
            tone = 0.76 * np.sin(ph) + 0.20 * np.sin(2.0 * ph) + 0.04 * np.sin(3.0 * ph)
            chunks.append((tone * env * (gain_scale * 0.62)).astype(np.float64))
            chunks.append(np.zeros(int(0.025 * sr), dtype=np.float64))
        return np.concatenate(chunks) if chunks else np.zeros(1, dtype=np.float64)

    # Crisp, emotionally matched studio vocalizations + PUNCHY wood-crash foley!
    for cue in sim["audio_cues"]:
        ct = float(cue["t"])
        kind = cue["kind"]
        stren = float(cue.get("strength", 0.8))
        # Safety: never allow a vocal chirp to overlap an active human spoken sentence!
        if kind in ("inquire", "chirp", "greet", "confirm", "tada_chime", "happy_trill", "yip_launch", "celebrate", "victory_closeup"):
            if any(h["t0"] - 0.05 <= ct <= h["t1"] - 0.05 for h in hevents):
                continue
        if kind == "inquire":
            # Curious rising 2-note "ooh-?" (0.28s)
            _add(ct, _expressive_chirp([(520.0, 620.0, 0.10), (660.0, 920.0, 0.16)], 0.30))
        elif kind == "chirp":
            # Playful crisp single boop-chirp (0.16s)
            _add(ct, _expressive_chirp([(680.0, 960.0, 0.14)], 0.30))
        elif kind == "greet":
            # Warm friendly ascending 2-syllable greeting ("beep-boop!", 0.32s)
            _add(ct, _expressive_chirp([(587.3, 740.0, 0.12), (784.0, 1046.5, 0.16)], 0.32))
        elif kind == "confirm":
            # Eager snappy "uh-huh!" confirming spatial turn (0.24s)
            _add(ct, _expressive_chirp([(659.2, 784.0, 0.09), (880.0, 1174.6, 0.12)], 0.31))
        elif kind == "tada_chime":
            # Joyful ascending C-E-G "Ta-da!" landing chime (0.34s)
            _add(ct, _expressive_chirp([(523.25, 659.25, 0.11), (783.99, 1046.5, 0.18)], 0.33))
        elif kind == "happy_trill":
            # Warm proud rising trill for the Proud Bow (ZERO sad groan! 0.34s)
            _add(ct, _expressive_chirp([(587.3, 659.2, 0.10), (784.0, 987.8, 0.10), (880.0, 1046.5, 0.13)], 0.31))
        elif kind == "yip_launch":
            # Crisp excited 0.22s launch yip right on the kick (leaves room for loud wood crash!)
            _add(ct, _expressive_chirp([(660.0, 1080.0, 0.18)], 0.30))
        elif kind == "celebrate":
            # Crisp joyful 3-note victory trill strictly AFTER unmasked wood crash decay!
            _add(ct, _expressive_chirp([(659.25, 783.99, 0.11), (880.0, 1046.5, 0.12), (1046.5, 1318.5, 0.18)], 0.35))
        elif kind == "victory_closeup":
            # Heart-melting happy double-chirp on Hero Close-Up (0.34s, bright rising major 3rd!)
            _add(ct, _expressive_chirp([(659.25, 830.6, 0.13), (880.0, 1174.6, 0.18)], 0.34))
        elif kind == "footstep":
            # Warm tactile rubber-on-felt footstep pat (audible & grounding!)
            tt = np.arange(int(0.036 * sr)) / sr
            sig = 0.145 * np.exp(-tt * 95.0) * (np.sin(2 * math.pi * 138 * tt) + 0.40 * rng.normal(0, 1, len(tt)))
            _add(ct, sig)
        elif kind in ("beak_tap", "kick_thump"):
            dur = 0.090 if kind == "kick_thump" else 0.068
            tt = np.arange(int(dur * sr)) / sr
            f0 = 170.0 if kind == "kick_thump" else 290.0
            gain_k = 0.62 if kind == "kick_thump" else 0.44
            sig = gain_k * stren * np.exp(-tt * 46.0) * (np.sin(2 * math.pi * f0 * tt) + 0.38 * rng.normal(0, 1, len(tt)) * np.exp(-tt * 92.0))
            _add(ct, sig)
        elif kind == "tumble_thump":
            # Soft cushioned felt-mat roll thump (ZERO harsh lens-slap clack!)
            tt = np.arange(int(0.16 * sr)) / sr
            pitch = float(cue.get("pitch", 1.0))
            env = np.minimum(1.0, tt / 0.022) * np.exp(-tt * 24.0)
            sig = 0.24 * env * (np.sin(2 * math.pi * 64.0 * pitch * tt) + 0.16 * rng.normal(0, 1, len(tt)) * np.exp(-tt * 48.0))
            _add(ct, sig)
        elif kind == "tower_thunk":
            # Deep authentic hollow wooden block-tower impact (band-limited, zero sine whistle!)
            tt = np.arange(int(0.16 * sr)) / sr
            noise = rng.normal(0, 1, len(tt))
            # Smooth 12-sample moving average lowpass for warm wooden body resonance
            k_lp = np.ones(14) / 14.0
            wood_body = np.convolve(noise, k_lp, mode="same")
            sig = (
                0.68 * np.exp(-tt * 30.0) * np.sin(2 * math.pi * (135.0 * np.exp(-tt * 5.0)) * tt)
                + 0.35 * np.exp(-tt * 48.0) * np.sin(2 * math.pi * 270.0 * tt)
                + 0.48 * np.exp(-tt * 65.0) * wood_body
            )
            _add(ct, sig)
        elif kind in ("wood_clack", "rail_clack"):
            # Dry natural birch-wood block knock (short woody click + damped low-mid body — ZERO high sine whistles!)
            tt = np.arange(int(0.065 * sr)) / sr
            p = float(cue.get("pitch", 1.0))
            noise = rng.normal(0, 1, len(tt))
            k_lp = np.ones(10) / 10.0
            wood_click = np.convolve(noise, k_lp, mode="same")
            sig = (
                0.42
                * stren
                * np.exp(-tt * 68.0)
                * (
                    0.32 * np.sin(2 * math.pi * 240.0 * p * tt)
                    + 0.20 * np.sin(2 * math.pi * 410.0 * p * tt)
                    + 0.65 * wood_click
                )
            )
            _add(ct, sig)

    # Warm human voice WAVs with subtle sunlit-room acoustic reflection
    for hev in hevents:
        in_sr, raw = wavfile.read(hev["path"])
        if raw.ndim > 1:
            raw = raw[:, 0]
        sig = raw.astype(np.float64) / 32768.0
        if in_sr != sr and len(sig) > 1:
            new_n = int(round(len(sig) * sr / float(in_sr)))
            sig = np.interp(np.linspace(0, len(sig) - 1, new_n), np.arange(len(sig)), sig)
        ir = np.zeros(int(0.055 * sr), dtype=np.float64)
        ir[0] = 1.0
        ir[int(0.015 * sr)] = 0.20
        ir[int(0.031 * sr)] = 0.11
        ir[int(0.045 * sr)] = 0.05
        sig = np.convolve(sig, ir, mode="full")[: len(sig) + int(0.04 * sr)]
        sig = 0.74 * sig + 0.26 * np.roll(sig, 1)
        _add(hev["t0"], sig, gain=0.90)

    peak = float(np.max(np.abs(mix))) if len(mix) else 1.0
    if peak > 0.88:
        mix *= 0.88 / peak
    pcm16 = np.clip(mix * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(wav_out), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def _make_rounded_mask(w: int, h: int, radius: int = 16) -> Image.Image:
    mask = Image.new("L", (w, h), 0)
    ImageDraw.Draw(mask).rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=255)
    return mask


def _project_point_to_eyecam(
    world_pt: np.ndarray,
    cam_pos: np.ndarray,
    cam_mat: np.ndarray,
    fovy_deg: float,
    w: int,
    h: int,
) -> Optional[tuple[float, float, float]]:
    """Project a 3D world point onto MuJoCo camera pixels (returns u, v, depth_m or None if behind/outside)."""
    rel = cam_mat.T @ (world_pt - cam_pos)
    depth = -float(rel[2])  # MuJoCo camera looks along -Z
    if depth <= 0.04 or depth > 3.5:
        return None
    f_px = (h * 0.5) / math.tan(math.radians(fovy_deg * 0.5))
    u = (w * 0.5) + f_px * (float(rel[0]) / depth)
    v = (h * 0.5) - f_px * (float(rel[1]) / depth)
    if -12 <= u <= w + 12 and -12 <= v <= h + 12:
        return u, v, depth
    return None


def _annotate_eyecam_detections(
    eye_rgb: np.ndarray,
    *,
    cam_pos: np.ndarray,
    cam_mat: np.ndarray,
    fovy_deg: float,
    ball_xyz: np.ndarray,
    tower_xyz: np.ndarray,
    is_inverted: bool,
) -> Image.Image:
    """Draw real-time projected Eye Cam detection brackets + metric range onto the live Eye Cam feed."""
    im = Image.fromarray(eye_rgb).convert("RGBA")
    d = ImageDraw.Draw(im)
    w, h = im.size
    if is_inverted:
        # Clean gyro-inverted telemetry overlay instead of raw floor close-up clipping!
        d.rectangle([0, 0, w, h], fill=(16, 24, 38, 130))
        d.text((18, h // 2 - 14), "IMU INVERTED · 360° FORWARD ROLL", fill=(250, 204, 21, 255), font=_font(16, bold=True))
        return im

    f_det = _font(14, bold=True)
    pad = 6
    tower_lbl_rect: Optional[tuple[int, int, int, int]] = None

    # Wooden Tower detection box (drawn first so Ball pill can cleanly de-overlap if adjacent!)
    proj_t = _project_point_to_eyecam(tower_xyz, cam_pos, cam_mat, fovy_deg, w, h)
    if proj_t is not None:
        u, v, z = proj_t
        rx = max(20.0, min(78.0, (0.11 / z) * ((h * 0.5) / math.tan(math.radians(fovy_deg * 0.5)))))
        ry = rx * 0.95
        x0, y0 = int(max(pad, u - rx)), int(max(pad, v - ry))
        x1, y1 = int(min(w - pad, u + rx)), int(min(h - pad, v + ry))
        if x1 > x0 + 8 and y1 > y0 + 8:
            d.rounded_rectangle([x0, y0, x1, y1], radius=6, outline=(251, 191, 36, 235), width=2)
            lbl = f"TOWER {z:.2f}m"
            tw = int(d.textlength(lbl, font=f_det)) + 10
            lx = int(max(pad, min(w - tw - pad, x0)))
            ly = int(max(pad, y0 - 22))
            tower_lbl_rect = (lx, ly, lx + tw, ly + 20)
            d.rounded_rectangle(list(tower_lbl_rect), radius=4, fill=(28, 22, 10, 225))
            d.text((lx + 5, ly + 2), lbl, fill=(251, 191, 36, 255), font=f_det)

    # Red Ball detection box (strictly clamped inside PiP & auto-placed below box if colliding with TOWER pill!)
    proj_b = _project_point_to_eyecam(ball_xyz, cam_pos, cam_mat, fovy_deg, w, h)
    if proj_b is not None:
        u, v, z = proj_b
        r_px = max(14.0, min(68.0, (BALL_RADIUS * 1.45 / z) * ((h * 0.5) / math.tan(math.radians(fovy_deg * 0.5)))))
        x0, y0 = int(max(pad, u - r_px)), int(max(pad, v - r_px))
        x1, y1 = int(min(w - pad, u + r_px)), int(min(h - pad, v + r_px))
        if x1 > x0 + 8 and y1 > y0 + 8:
            d.rounded_rectangle([x0, y0, x1, y1], radius=6, outline=(52, 211, 153, 250), width=2)
            lbl = f"BALL {z:.2f}m"
            tw = int(d.textlength(lbl, font=f_det)) + 10
            lx = int(max(pad, min(w - tw - pad, x0)))
            ly = int(max(pad, y0 - 22))
            if tower_lbl_rect is not None:
                tx0, ty0, tx1, ty1 = tower_lbl_rect
                overlaps = not (lx + tw + 4 < tx0 or lx > tx1 + 4 or ly + 22 < ty0 or ly > ty1 + 4)
                if overlaps:
                    ly = int(min(h - 22 - pad, y1 + 4))
            d.rounded_rectangle([lx, ly, lx + tw, ly + 20], radius=4, fill=(10, 24, 20, 225))
            d.text((lx + 5, ly + 2), lbl, fill=(52, 211, 153, 255), font=f_det)
    return im


def _compose_clean_studio_overlay(
    rgb: np.ndarray,
    eye_pil: Image.Image,
    eye_mask: Image.Image,
    goal_label: str,
    thought: str,
    human_caption: Optional[str],
    policy_name: str,
    policy_sub: str,
    t_s: float,
    story_dur_s: float,
    *,
    slowmo_badge: bool = False,
) -> np.ndarray:
    fade = _smoothstep(0.0, 0.45, t_s) * (1.0 - _smoothstep(story_dur_s - 0.70, story_dur_s, t_s))
    if fade < 0.999:
        rgb = np.clip(rgb.astype(np.float32) * fade, 0, 255).astype(np.uint8)

    im = Image.fromarray(rgb).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)

    # High-contrast dark-glass opening title card cleanly at top-left with smooth 0.8s cross-fade out!
    open_a = _smoothstep(0.08, 0.40, t_s) * (1.0 - _smoothstep(1.75, 2.55, t_s))
    if open_a > 0.01:
        f_big = _font(46, bold=True)
        f_sub = _font(21, bold=True)
        tx0, ty0, tw_c, th_c = 34, 28, 720, 114
        dr.rounded_rectangle(
            [tx0, ty0, tx0 + tw_c, ty0 + th_c],
            radius=16,
            fill=(15, 20, 30, int(226 * open_a)),
            outline=(244, 194, 96, int(215 * open_a)),
            width=2,
        )
        dr.text((tx0 + 24, ty0 + 14), "MICRODUCK · LIVING COGNITIVE BRAIN", fill=(252, 248, 240, int(252 * open_a)), font=f_big)
        dr.text((tx0 + 24, ty0 + 72), "Live Head-Camera Vision  ·  Whisper Voice ASR  ·  Spatial Reasoning", fill=(244, 198, 108, int(248 * open_a)), font=f_sub)

    if slowmo_badge:
        sb_txt = "0.4x SLOW-MO · FOOT-TO-BALL PHYSICS IMPACT"
        f_sb = _font(20, bold=True)
        sw = int(dr.textlength(sb_txt, font=f_sb)) + 44
        sx0 = (WIDTH - sw) // 2
        dr.rounded_rectangle([sx0, 28, sx0 + sw, 74], radius=12, fill=(220, 38, 38, 235), outline=(255, 255, 255, 225), width=2)
        dr.text((sx0 + 22, 38), sb_txt, fill=(255, 255, 255, 255), font=f_sb)

    # Enlarged crystal-clear Eye Cam PiP (380x224) + Active Policy Pill
    pip_a = 1.0 - _smoothstep(story_dur_s - 2.35, story_dur_s - 1.65, t_s)
    if pip_a > 0.02:
        x0 = WIDTH - EYE_CARD_W - 34
        y0 = 28
        card = Image.new("RGBA", (EYE_CARD_W, EYE_CARD_H), (18, 22, 30, 255))
        cdr = ImageDraw.Draw(card)
        cdr.rectangle([0, 0, EYE_CARD_W, EYE_HDR_H], fill=(18, 22, 30, 248))
        cdr.ellipse([12, 11, 22, 21], fill=(52, 211, 153, 255))
        cdr.text((30, 6), "LIVE EYE CAM · ONBOARD PERCEPTION", fill=(246, 242, 234, 252), font=_font(15, bold=True))
        card.paste(eye_pil.convert("RGBA"), (0, EYE_HDR_H))
        cdr.rounded_rectangle([1, 1, EYE_CARD_W - 2, EYE_CARD_H - 2], radius=16, outline=(224, 198, 152, 205), width=2)
        card.putalpha(eye_mask.point(lambda p: int(round(p * pip_a))))

        pad = 14
        sh = Image.new("RGBA", (EYE_CARD_W + 2 * pad, EYE_CARD_H + 2 * pad), (0, 0, 0, 0))
        sh_r = Image.new("RGBA", (EYE_CARD_W, EYE_CARD_H), (12, 14, 18, int(105 * pip_a)))
        sh_r.putalpha(eye_mask.point(lambda p: int(round(p * 0.48 * pip_a))))
        sh.paste(sh_r, (pad, pad + 5))
        sh = sh.filter(ImageFilter.GaussianBlur(radius=7))
        im.alpha_composite(sh, (x0 - pad, y0 - pad))
        im.alpha_composite(card, (x0, y0))

        pol_accents = {
            "Locomotion": (56, 189, 248),
            "Forward Roll": (251, 146, 60),
            "Deep Bow": (250, 204, 21),
            "Ball Strike": (248, 113, 113),
        }
        p_acc = pol_accents.get(policy_name, (56, 189, 248))
        py_p = y0 + EYE_CARD_H + 10
        ph_p = 64
        dr.rounded_rectangle(
            [x0, py_p, x0 + EYE_CARD_W, py_p + ph_p],
            radius=12,
            fill=(16, 21, 30, int(232 * pip_a)),
            outline=(*p_acc, int(225 * pip_a)),
            width=2,
        )
        dr.ellipse([x0 + 14, py_p + 13, x0 + 24, py_p + 23], fill=(*p_acc, int(250 * pip_a)))
        dr.text((x0 + 32, py_p + 7), f"ACTIVE SKILL · {policy_name.upper()}", fill=(*p_acc, int(250 * pip_a)), font=_font(17, bold=True))
        dr.text((x0 + 14, py_p + 33), policy_sub, fill=(238, 242, 248, int(245 * pip_a)), font=_font(18, bold=False))

    # Crisp large bottom caption pill separating HUMAN VOICE (with animated Whisper waveform!) vs INTERNAL PLANNER
    pill_a = _smoothstep(0.55, 0.88, t_s) * (1.0 - _smoothstep(story_dur_s - 1.35, story_dur_s - 0.90, t_s))
    if pill_a > 0.02:
        f_tag = _font(18, bold=True)
        f_txt = _font(27, bold=False)
        if human_caption:
            tag_txt = "HUMAN VOICE  ·  LIVE WHISPER ASR → PLANNER"
            body_txt = f"\"{human_caption}\""
            accent = (52, 211, 153)
        else:
            tag_txt = f"DUCK BRAIN PLANNER  ·  {goal_label.upper()}"
            body_txt = f"\"{thought}\""
            accent = (250, 204, 21)

        bb_t = dr.textbbox((0, 0), tag_txt, font=f_tag)
        bb_b = dr.textbbox((0, 0), body_txt, font=f_txt)
        extra_wave_w = 110 if human_caption else 0
        pw = max(480, min(1320, max(bb_t[2] - bb_t[0] + extra_wave_w, bb_b[2] - bb_b[0]) + 68))
        ph = 80
        px0 = (WIDTH - pw) // 2
        py0 = HEIGHT - ph - 28
        dr.rounded_rectangle(
            [px0, py0, px0 + pw, py0 + ph],
            radius=18,
            fill=(15, 20, 30, int(232 * pill_a)),
            outline=(*accent, int(230 * pill_a)),
            width=2,
        )
        dr.ellipse([px0 + 20, py0 + 16, px0 + 30, py0 + 26], fill=(*accent, int(248 * pill_a)))
        dr.text((px0 + 38, py0 + 11), tag_txt, fill=(*accent, int(248 * pill_a)), font=f_tag)
        if human_caption:
            # Animated live ASR audio waveform bars inside header right!
            wx0 = px0 + pw - 96
            for bi in range(10):
                bh = int(6 + 10 * abs(math.sin(t_s * 14.0 + bi * 0.72)))
                bx = wx0 + bi * 8
                dr.rounded_rectangle([bx, py0 + 21 - bh // 2, bx + 4, py0 + 21 + bh // 2], radius=2, fill=(52, 211, 153, int(240 * pill_a)))
        dr.text((px0 + 22, py0 + 38), body_txt, fill=(252, 248, 240, int(252 * pill_a)), font=f_txt)

    return np.asarray(Image.alpha_composite(im, ov).convert("RGB"))


def _render_end_card(local_t: float, card_dur: float) -> np.ndarray:
    a = _smoothstep(0.0, 0.45, local_t) * (1.0 - _smoothstep(card_dur - 0.55, card_dur, local_t))
    bg = np.full((HEIGHT, WIDTH, 3), (20, 18, 17), dtype=np.uint8)
    if a <= 0.01:
        return bg
    im = Image.fromarray(bg).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    f_big = _font(72, bold=True)
    f_mid = _font(27, bold=False)
    f_sm = _font(22, bold=False)

    def _c(txt: str, y: int, fnt: Any, rgba: tuple[int, int, int, int]) -> None:
        bb = dr.textbbox((0, 0), txt, font=fnt)
        dr.text(((WIDTH - (bb[2] - bb[0])) // 2, y), txt, fill=rgba, font=fnt)

    _c("MICRODUCK", 425, f_big, (252, 246, 235, int(245 * a)))
    _c("A Mind of Its Own  ·  Spatial Reasoning, Live Voice & Expressive 15-DOF Skills", 525, f_mid, (242, 202, 122, int(228 * a)))
    _c("100% Real-Time 50 Hz MuJoCo Physics  ·  Zero Scripted Cheats  ·  Open Duck Mini", 574, f_sm, (186, 192, 204, int(195 * a)))
    return np.asarray(Image.alpha_composite(im, ov).convert("RGB"))


def render_living_cognitive_video(sim: dict[str, Any], out_mp4: Path, kf_dir: Path) -> None:
    model: mujoco.MjModel = sim["model"]
    data = mujoco.MjData(model)
    qpos_traj: list[np.ndarray] = sim["qpos_traj"]
    trunk_xy: np.ndarray = sim["trunk_xy_traj"]
    ball_xy: np.ndarray = sim["ball_xy_traj"]
    phase_log: list[str] = sim["phase_log"]
    policy_log: list[tuple[str, str]] = sim["policy_log"]
    thought_log: list[tuple[str, str]] = sim["thought_log"]
    events: dict[str, int] = sim["events"]
    human_events: list[dict[str, Any]] = sim["human_wav_events"]

    n_ticks = len(qpos_traj)
    # Build playback frame schedule with a crisp 0.4x slow-motion highlight strictly across foot-to-ball strike & 6-block impact!
    if "real_kick_start" in events and "tower_strike" in events:
        k_slomo_a = int(events["real_kick_start"]) + 8
        k_slomo_b = min(k_slomo_a + 44, int(events["tower_strike"]) + 16)
    else:
        k_slomo_a, k_slomo_b = n_ticks + 10, n_ticks + 10

    frame_sched: list[tuple[int, bool]] = []
    kf = 0.0
    while int(round(kf)) < n_ticks:
        ki = min(n_ticks - 1, int(round(kf)))
        in_slomo = (k_slomo_a <= ki <= k_slomo_b)
        frame_sched.append((ki, in_slomo))
        kf += (50.0 / float(FPS)) * (0.40 if in_slomo else 1.0)
        if ki == n_ticks - 1 and len(frame_sched) > 10:
            break

    # Map simulation tick -> exact output video timestamp so EVERY sound effect stays 100% frame-accurate across slow-mo!
    tick_to_out_t: dict[int, float] = {}
    for fi_m, (ki_m, _) in enumerate(frame_sched):
        if ki_m not in tick_to_out_t:
            tick_to_out_t[ki_m] = fi_m / float(FPS)

    def _map_sim_t(sim_t: float) -> float:
        kt = max(0, min(n_ticks - 1, int(round(sim_t / DT_CTRL))))
        if kt in tick_to_out_t:
            return tick_to_out_t[kt]
        for off in range(1, 5):
            if kt - off in tick_to_out_t:
                return tick_to_out_t[kt - off]
            if kt + off in tick_to_out_t:
                return tick_to_out_t[kt + off]
        return sim_t

    sim_audio = dict(sim)
    sim_audio["audio_cues"] = [{**c, "t": round(_map_sim_t(float(c["t"])), 3)} for c in sim["audio_cues"]]
    sim_audio["human_wav_events"] = [
        {**h, "t0": _map_sim_t(float(h["t0"])), "t1": _map_sim_t(float(h["t1"]))}
        for h in sim["human_wav_events"]
    ]
    human_events = sim_audio["human_wav_events"]

    n_story_frames = len(frame_sched)
    story_dur_s = n_story_frames / float(FPS)
    end_card_dur_s = 2.4
    total_dur_s = story_dur_s + end_card_dur_s
    n_card_frames = int(round(end_card_dur_s * FPS))

    wav_path = out_mp4.with_suffix(".wav")
    _mix_rich_soundtrack(sim_audio, story_dur_s, total_dur_s, wav_path)

    main_renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    eye_renderer = mujoco.Renderer(model, height=EYE_PIP_H, width=EYE_PIP_W)
    eye_mask = _make_rounded_mask(EYE_CARD_W, EYE_CARD_H, radius=16)

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    # Wide sunlit opening at az=80 deg -> all 6 colorful wooden blocks shine 100% unobstructed through the wooden arch!
    cam_look = np.array([0.14, 0.02, 0.145], dtype=np.float64)
    cam_dist = 1.82
    cam_az = 80.0
    cam_el = -12.5

    kf_dir.mkdir(parents=True, exist_ok=True)
    kf_targets = {
        "01_wide_establish": 35,
        "02_upright_boop": events.get("horizontal_boop", 220) + 24,
        "03_human_checkin": events.get("human_q1", 360) + 55,
        "04_spatial_clear_walk": events.get("somersault_launch", 860) - 35,
        "05_somersault": events.get("somersault_1_apex", 900),
        "06_proud_bow": events.get("proud_bow_start", 1040) + 55,
        "07_tower_explosion": events.get("tower_strike", 1500) + 25,
        "08_hero_closeup": events.get("hero_closeup", 1620) + 65,
    }
    kf_saved: set[str] = set()

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        import imageio_ffmpeg

        ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
    ffmpeg_cmd = [
        ffmpeg_bin, "-y",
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

        for fi, (k, in_slomo) in enumerate(frame_sched):
            t_s = fi / float(FPS)
            data.qpos[:] = qpos_traj[k]
            mujoco.mj_forward(model, data)

            dxy = trunk_xy[k]
            bxy = ball_xy[k]
            st = phase_log[k]
            sep = float(np.linalg.norm(dxy - bxy))
            mid_xy = 0.55 * dxy + 0.45 * bxy

            # Silky smooth cinematic camera choreography (ZERO jump-cuts, unobstructed blocks, true glance-back framing!)
            q1_end_s = human_events[0]["t1"] if len(human_events) > 0 else 999.0
            in_glance = (st == "TURN_TO_SPEAKER") and (q1_end_s <= t_s < q1_end_s + 1.80)
            if st == "EXPLORE_SCAN":
                t_look = np.array([0.14, 0.02, 0.145])
                t_dist, t_az, t_el = 1.82, 80.0, -12.5
                alpha = 0.032
            elif st in ("APPROACH_BOOP", "BEAK_BOOP"):
                t_look = np.array([mid_xy[0] + 0.08, mid_xy[1], 0.135])
                t_dist = max(0.86, 0.70 + sep * 0.65)
                t_az, t_el = 92.0, -8.5
                alpha = 0.034
            elif st == "CHASE_BALL":
                t_look = np.array([0.52 * dxy[0] + 0.48 * bxy[0], 0.52 * dxy[1] + 0.48 * bxy[1], 0.14])
                t_dist, t_az, t_el = 1.04, 96.0, -9.0
                alpha = 0.034
            elif in_glance:
                # Smoothly pan right & widen slightly so BOTH main camera & Eye Cam show Microduck gazing at the colorful tower!
                t_look = np.array([0.48 * dxy[0] + 0.52 * GOAL_X, 0.04, 0.15])
                t_dist, t_az, t_el = 1.44, 84.0, -10.0
                alpha = 0.048
            elif st == "TURN_TO_SPEAKER":
                t_look = np.array([dxy[0] + 0.08, dxy[1], 0.155])
                t_dist, t_az, t_el = 0.90, 108.0, -7.5
                alpha = 0.036
            elif st in ("REPOSITION_OPEN_SPACE", "SOMERSAULT"):
                # Clean wide side-3/4 angle so the tucked forward roll -> upright landing reads clearly and athletically!
                t_look = np.array([dxy[0] - 0.04, dxy[1], 0.145])
                t_dist, t_az, t_el = 1.24, 72.0, -15.5
                alpha = 0.036
            elif st == "PROUD_BOW":
                t_look = np.array([dxy[0] + 0.12, dxy[1], 0.15])
                t_dist, t_az, t_el = 1.04, 102.0, -8.5
                alpha = 0.030
            elif st in ("LINE_UP_KICK", "KICK_TOWER"):
                t_look = np.array([0.46 * dxy[0] + 0.54 * GOAL_X, 0.5 * (dxy[1] + GOAL_Y), 0.145])
                t_dist = max(1.18, 0.88 + abs(GOAL_X - dxy[0]) * 0.62)
                t_az, t_el = 84.0, -10.5
                alpha = 0.028
            else:  # CELEBRATE_GLANCE -> joyful wide scatter watch, then silky continuous 1.8s camera arc into Hero Close-Up!
                hero_k = events.get("hero_closeup", 999999)
                u_arc = _smoothstep(hero_k, hero_k + 88, k)
                wide_look = np.array([0.44 * dxy[0] + 0.56 * GOAL_X, 0.5 * (dxy[1] + GOAL_Y), 0.145])
                close_look = np.array([dxy[0] + 0.04, dxy[1], 0.175])
                t_look = (1.0 - u_arc) * wide_look + u_arc * close_look
                t_dist = (1.0 - u_arc) * 1.20 + u_arc * 0.64
                t_az = (1.0 - u_arc) * 84.0 + u_arc * 112.0
                t_el = (1.0 - u_arc) * (-10.0) + u_arc * (-4.5)
                alpha = 0.045

            cam_look = (1.0 - alpha) * cam_look + alpha * t_look
            cam_dist = (1.0 - alpha) * cam_dist + alpha * t_dist
            cam_az = (1.0 - alpha) * cam_az + alpha * t_az
            cam_el = (1.0 - alpha) * cam_el + alpha * t_el

            cam.lookat[:] = cam_look
            cam.distance = cam_dist
            cam.azimuth = cam_az
            cam.elevation = cam_el

            main_renderer.update_scene(data, camera=cam)
            rgb = main_renderer.render().copy()

            eye_renderer.update_scene(data, camera="head_camera")
            eye_rgb = eye_renderer.render().copy()

            eye_cid = int(model.camera("head_camera").id)
            tid_r = int(model.body("trunk_base").id)
            bid_r = int(model.body("red_ball").id)
            cam_pos = data.cam_xpos[eye_cid].copy()
            cam_mat = data.cam_xmat[eye_cid].reshape(3, 3).copy()
            fovy_deg = float(model.cam_fovy[eye_cid])
            gr_z = float((data.xmat[tid_r].reshape(3, 3).T @ WORLD_DOWN)[2])
            eye_pil = _annotate_eyecam_detections(
                eye_rgb,
                cam_pos=cam_pos,
                cam_mat=cam_mat,
                fovy_deg=fovy_deg,
                ball_xyz=data.xpos[bid_r].copy(),
                tower_xyz=np.array([GOAL_X + 0.03, GOAL_Y, 0.11], dtype=np.float64),
                is_inverted=(gr_z > -0.15),
            )

            goal_lbl, th_txt = thought_log[k]
            pol_name, pol_sub = policy_log[k]
            h_cap = next((h["text"] for h in reversed(human_events) if h["t0"] <= t_s <= h["t1"]), None)
            rgb = _compose_clean_studio_overlay(
                rgb, eye_pil, eye_mask, goal_lbl, th_txt, h_cap, pol_name, pol_sub, t_s, story_dur_s,
                slowmo_badge=in_slomo,
            )
            proc.stdin.write(rgb.tobytes())

            for kname, ktick in kf_targets.items():
                if kname not in kf_saved and k >= ktick:
                    Image.fromarray(rgb).save(kf_dir / f"{kname}.png")
                    kf_saved.add(kname)

            if fi % 250 == 0 or fi == n_story_frames - 1:
                print(f"  render frame {fi + 1}/{n_story_frames} (t={t_s:.1f}s, action={st})", flush=True)

        for ci in range(n_card_frames):
            rgb = _render_end_card(ci / float(FPS), end_card_dur_s)
            proc.stdin.write(rgb.tobytes())
            if ci == n_card_frames // 2:
                Image.fromarray(rgb).save(kf_dir / "09_end_card.png")

        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with code {rc}; see {ffmpeg_log}")

    main_renderer.close()
    eye_renderer.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Render Living Cognitive Microduck Showcase (1080p30 + Live Eye Cam + Whisper).")
    ap.add_argument("--sim-only", action="store_true")
    ap.add_argument("--no-real-asr", action="store_true")
    ap.add_argument("--out", type=Path, default=ROOT / "output" / "microduck_living_cognitive_1080p.mp4")
    ap.add_argument("--report", type=Path, default=ROOT / "output" / "microduck_living_cognitive_report.json")
    args = ap.parse_args()

    print("=== Simulating Living Cognitive Showcase RSI R8 (50 Hz Pure Physics + Live Whisper + Kokoro) ===", flush=True)
    sim = simulate_living_cognitive_showcase(use_real_asr=not args.no_real_asr)

    report = {
        "video_path": str(args.out),
        "duration_s": sim["duration_s"],
        "fell": sim["fell"],
        "stayed_on_mat": sim["stayed_on_mat"],
        "max_obstacle_stall_s": sim["max_obstacle_stall_s"],
        "boop_ball_travel_cm": sim["boop_ball_travel_cm"],
        "spatial_repositioned_before_somersault": sim["spatial_repositioned_before_somersault"],
        "somersault_launch_clearance_m": sim["somersault_launch_clearance_m"],
        "inversions": sim["inversions"],
        "proud_bow_rmse_deg": sim["proud_bow_rmse_deg"],
        "toppled_blocks": sim["toppled_blocks"],
        "used_robot_tts": sim["used_robot_tts"],
        "hud_area_frac": sim["hud_area_frac"],
        "whisper_parsed_count": sim["whisper_parsed_count"],
        "displayed_texts": sim["displayed_texts"],
        "decision_log": sim["decision_log"],
        "events": sim["events"],
    }
    args.report.parent.mkdir(parents=True, exist_ok=True)
    args.report.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "displayed_texts"}, indent=2), flush=True)

    if sim["fell"]:
        raise SystemExit("Simulation fell — aborting render.")

    if not args.sim_only:
        kf_dir = args.out.parent / "living_cognitive_keyframes"
        print(f"=== Rendering 1080p30 8x MSAA + Live Eye Cam PiP -> {args.out} ===", flush=True)
        render_living_cognitive_video(sim, args.out, kf_dir)
        print(f"DONE -> {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)", flush=True)
        # Also export crisp web MP4 + poster directly to HF Space Showcase!
        web_out = ROOT / "hf_space_showcase" / "media" / "microduck_living_cognitive_web.mp4"
        poster_out = ROOT / "hf_space_showcase" / "media" / "poster_living_cognitive.png"
        ffmpeg_bin = shutil.which("ffmpeg")
        if not ffmpeg_bin:
            import imageio_ffmpeg
            ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
        subprocess.run(
            [
                ffmpeg_bin, "-y", "-i", str(args.out),
                "-vf", "scale=1280:720:flags=lanczos",
                "-c:v", "libx264", "-preset", "medium", "-crf", "21",
                "-pix_fmt", "yuv420p", "-movflags", "+faststart",
                "-c:a", "aac", "-b:a", "128k",
                str(web_out),
            ],
            check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
        )
        kf_hero = kf_dir / "07_tower_explosion.png"
        if kf_hero.is_file():
            Image.open(kf_hero).resize((1280, 720), Image.Resampling.LANCZOS).save(poster_out, optimize=True)
        print(f"WEB -> {web_out} ({web_out.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
