"""Render the 1080p @ 30fps Microduck Interactive Studio & Sim-to-Real Lab Showcase.

100% real 50 Hz MuJoCo physics driven directly by `LiveMicroduckSandbox` across all four arenas:
  - Act 1 (Living Room): Bayesian 2D occupancy mapping + 8-connected A* obstacle-avoiding navigation
  - Act 2 (Slalom):      Harsh Sim-to-Real perturbation twin (backlash, latency, mu=0.55, +4.5 deg IMU bias)
                         + live HardwareCalibration recovery + 50 Hz oscilloscope & 15-DOF XL330 bars + deep bow
  - Act 3 (Workshop):    Goal-aligned striker kick (`ball_kick_left_mouth_v1`) -> unscripted 6-block knockdown
  - Act 4 (Soccer Pitch):Embodied AI Human Scene Partner (`comedy` mode) + two-way dialogue + ball play

Outputs:
  - output/microduck_interactive_studio_1080p.mp4 (1920x1080 @ 30fps, H.264 + AAC)
  - hf_space_showcase/media/microduck_interactive_studio_web.mp4 (1280x720 web-optimized <= 8 MiB)
  - hf_space_showcase/media/poster_interactive_studio.png
  - docs/assets/interactive_studio_showcase_strip.png (4-panel horizontal contact strip)
"""

from __future__ import annotations

import argparse
import io
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any, Optional

import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont
import scipy.io.wavfile as wavfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from microduck_brain.audio import microduck_synth as md_synth
from microduck_brain.live_sandbox import LiveMicroduckSandbox
from scripts.render_living_cognitive_showcase_1080p import _synthesize_expressive_human_voice

WIDTH, HEIGHT = 1920, 1080
FPS = 30
SIM_HZ = 50
SAMPLE_RATE = 48000

OUT_1080P = ROOT / "output" / "microduck_interactive_studio_1080p.mp4"
OUT_WEB = ROOT / "hf_space_showcase" / "media" / "microduck_interactive_studio_web.mp4"
OUT_POSTER = ROOT / "hf_space_showcase" / "media" / "poster_interactive_studio.png"
OUT_STRIP = ROOT / "docs" / "assets" / "interactive_studio_showcase_strip.png"
OUT_SUMMARY = ROOT / "output" / "interactive_studio_showcase_summary.json"


_FONT_CACHE: dict[tuple[int, bool], ImageFont.FreeTypeFont | ImageFont.ImageFont] = {}


def _get_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    key = (size, bold)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    candidates = (
        [
            "C:/Windows/Fonts/segoeuib.ttf",
            "C:/Windows/Fonts/arialbd.ttf",
            "C:/Windows/Fonts/consolab.ttf",
        ]
        if bold
        else [
            "C:/Windows/Fonts/segoeui.ttf",
            "C:/Windows/Fonts/arial.ttf",
            "C:/Windows/Fonts/consola.ttf",
        ]
    )
    for c in candidates:
        p = Path(c)
        if p.is_file():
            try:
                f = ImageFont.truetype(str(p), size=size)
                _FONT_CACHE[key] = f
                return f
            except Exception:
                pass
    f = ImageFont.load_default()
    _FONT_CACHE[key] = f
    return f


def _get_mono_font(size: int, bold: bool = False) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    key = (size + 1000, bold)
    if key in _FONT_CACHE:
        return _FONT_CACHE[key]
    candidates = (
        ["C:/Windows/Fonts/consolab.ttf", "C:/Windows/Fonts/lucon.ttf"]
        if bold
        else ["C:/Windows/Fonts/consola.ttf", "C:/Windows/Fonts/lucon.ttf"]
    )
    for c in candidates:
        p = Path(c)
        if p.is_file():
            try:
                f = ImageFont.truetype(str(p), size=size)
                _FONT_CACHE[key] = f
                return f
            except Exception:
                pass
    return _get_font(size, bold=bold)


def _wrap_text(draw: ImageDraw.ImageDraw, text: str, font: Any, max_w: int) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        cand = f"{cur} {w}".strip()
        if draw.textlength(cand, font=font) <= max_w:
            cur = cand
        else:
            if cur:
                lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _draw_rounded_card(
    overlay: Image.Image,
    box: tuple[int, int, int, int],
    *,
    fill: tuple[int, int, int, int] = (11, 17, 32, 214),
    outline: tuple[int, int, int, int] = (51, 65, 85, 225),
    radius: int = 12,
    width: int = 2,
) -> None:
    d = ImageDraw.Draw(overlay)
    d.rounded_rectangle(box, radius=radius, fill=fill, outline=outline, width=width)


def _draw_bayesian_map(
    overlay: Image.Image,
    x0: int,
    y0: int,
    w: int,
    h: int,
    smap: dict[str, Any],
    *,
    title: str = "BAYESIAN 2D OCCUPANCY & A*",
) -> None:
    _draw_rounded_card(overlay, (x0, y0, x0 + w, y0 + h))
    d = ImageDraw.Draw(overlay)
    f_hdr = _get_font(14, bold=True)
    f_sm = _get_mono_font(12, bold=False)

    d.text((x0 + 12, y0 + 10), title, fill=(148, 163, 184, 255), font=f_hdr)
    ate_cm = float(smap.get("odom_ate_m", 0.0)) * 100.0
    cov = float(smap.get("coverage_pct", 0.0))
    d.text(
        (x0 + 12, y0 + 30),
        f"Cov {cov:4.1f}% | ATE {ate_cm:4.1f}cm | {smap.get('pose_source', 'gt').upper()}",
        fill=(226, 232, 240, 255),
        font=f_sm,
    )

    pad = 12
    map_top = y0 + 52
    map_side = min(w - 2 * pad, h - 66)
    mx0 = x0 + (w - map_side) // 2
    my0 = map_top

    grid_n = int(smap.get("grid_n", 40))
    size_m = float(smap.get("size_m", 3.6))
    half_m = size_m * 0.5
    grid_str = str(smap.get("grid_str", ""))

    # Background grid panel
    d.rectangle((mx0, my0, mx0 + map_side, my0 + map_side), fill=(15, 23, 42, 255), outline=(51, 65, 85, 255))

    cell = map_side / max(1, grid_n)
    if len(grid_str) >= grid_n * grid_n:
        for r in range(grid_n):
            row_off = r * grid_n
            py = my0 + r * cell
            for c in range(grid_n):
                ch = grid_str[row_off + c]
                if ch == "0":
                    continue
                px = mx0 + c * cell
                if ch == "1":
                    col = (24, 48, 82, 255)  # free
                elif ch == "2":
                    col = (14, 116, 144, 210)  # visited corridor
                elif ch == "3":
                    col = (249, 115, 22, 250)  # occupied obstacle
                else:
                    col = (71, 85, 105, 200)
                d.rectangle((px, py, px + cell + 0.6, py + cell + 0.6), fill=col)

    def w2p(wx: float, wy: float) -> tuple[float, float]:
        nx = (wx + half_m) / size_m
        ny = 1.0 - (wy + half_m) / size_m
        return (
            mx0 + max(0.0, min(1.0, nx)) * map_side,
            my0 + max(0.0, min(1.0, ny)) * map_side,
        )

    # Robot trail (amber)
    trail = smap.get("trail", [])
    if len(trail) >= 2:
        pts = [w2p(float(p[0]), float(p[1])) for p in trail[-120:]]
        d.line(pts, fill=(251, 191, 36, 220), width=2)

    # Planned A* path (cyan)
    path = smap.get("planned_path", [])
    if len(path) >= 2:
        pts = [w2p(float(p[0]), float(p[1])) for p in path]
        d.line(pts, fill=(34, 211, 238, 255), width=3)
        gx, gy = pts[-1]
        d.ellipse((gx - 6, gy - 6, gx + 6, gy + 6), outline=(34, 211, 238, 255), width=2)

    # Landmarks (dict of {name: {x, y}} or list of dicts)
    landmarks = smap.get("landmarks", {})
    lm_items = landmarks.items() if isinstance(landmarks, dict) else [(str(x.get("name", "")), x) for x in landmarks if isinstance(x, dict)]
    for name, lm in lm_items:
        if not isinstance(lm, dict):
            continue
        lx, ly = w2p(float(lm.get("x", 0.0)), float(lm.get("y", 0.0)))
        col = (239, 68, 68, 255) if "ball" in str(name) else (34, 197, 94, 255) if "goal" in str(name) else (56, 189, 248, 255)
        d.ellipse((lx - 5, ly - 5, lx + 5, ly + 5), fill=col, outline=(255, 255, 255, 230), width=1)

    def _extract_xy_yaw(p: Any) -> tuple[float, float, float]:
        if isinstance(p, dict):
            return float(p.get("x", 0.0)), float(p.get("y", 0.0)), float(p.get("yaw", 0.0))
        if isinstance(p, (list, tuple)) and len(p) >= 2:
            return float(p[0]), float(p[1]), float(p[2]) if len(p) >= 3 else 0.0
        return 0.0, 0.0, 0.0

    # Onboard odom pose (cyan ring) & GT pose (gold dot + heading vector)
    odom_pose = smap.get("odom_pose")
    if odom_pose:
        ox_w, oy_w, _ = _extract_xy_yaw(odom_pose)
        ox, oy = w2p(ox_w, oy_w)
        d.ellipse((ox - 6, oy - 6, ox + 6, oy + 6), outline=(34, 211, 238, 255), width=2)

    pose = smap.get("gt_pose") or smap.get("pose")
    rx_w, ry_w, yaw = _extract_xy_yaw(pose)
    rx, ry = w2p(rx_w, ry_w)
    d.ellipse((rx - 5, ry - 5, rx + 5, ry + 5), fill=(250, 204, 21, 255), outline=(15, 23, 42, 255), width=2)
    hx = rx + math.cos(yaw) * 12.0
    hy = ry - math.sin(yaw) * 12.0
    d.line((rx, ry, hx, hy), fill=(250, 204, 21, 255), width=2)


def _draw_oscilloscope_and_dofs(
    overlay: Image.Image,
    x0: int,
    y0: int,
    w: int,
    h: int,
    snap: dict[str, Any],
) -> None:
    _draw_rounded_card(overlay, (x0, y0, x0 + w, y0 + h))
    d = ImageDraw.Draw(overlay)
    f_hdr = _get_font(14, bold=True)
    f_sm = _get_mono_font(12, bold=False)
    f_bold = _get_mono_font(13, bold=True)

    diag = snap.get("diagnostics", {})
    s2r = snap.get("sim2real", {})
    cal_on = bool(diag.get("calibration_active", False))
    true_tilt = float(snap.get("tilt_deg", 0.0))
    perc_tilt = float(diag.get("perceived_tilt_deg", true_tilt))
    tilt_err = abs(perc_tilt - true_tilt)

    d.text((x0 + 12, y0 + 10), "50 Hz RESEARCH LAB & SIM2REAL TWIN", fill=(148, 163, 184, 255), font=f_hdr)

    # Perturbation status pill
    pill_col = (20, 83, 45, 240) if cal_on else (127, 29, 29, 240)
    pill_border = (34, 197, 94, 255) if cal_on else (248, 113, 113, 255)
    d.rounded_rectangle((x0 + 12, y0 + 32, x0 + w - 12, y0 + 78), radius=8, fill=pill_col, outline=pill_border, width=2)
    cal_label = "CALIBRATION: ACTIVE (BIAS CANCELLED)" if cal_on else "CALIBRATION: OFF (UNCOMPENSATED BIAS)"
    d.text((x0 + 20, y0 + 38), cal_label, fill=(255, 255, 255, 255), font=f_bold)
    d.text(
        (x0 + 20, y0 + 57),
        f"True {true_tilt:4.1f}° | Perc {perc_tilt:4.1f}° | Err {tilt_err:4.2f}°",
        fill=(226, 232, 240, 255),
        font=f_sm,
    )

    d.text(
        (x0 + 12, y0 + 86),
        f"Backlash ±{s2r.get('backlash_deg', 0):.1f}° · Lat {int(s2r.get('latency_ticks', 0))*20}ms · μ={s2r.get('floor_friction', 0.9):.2f} · Bias +{s2r.get('imu_bias_deg', 0):.1f}°",
        fill=(251, 191, 36, 255),
        font=f_sm,
    )

    # Oscilloscope: Roll / Pitch (+30 to -30 deg) + Foot GRFs (0..18 N)
    sx0, sy0, sx1, sy1 = x0 + 12, y0 + 110, x0 + w - 12, y0 + 258
    d.rectangle((sx0, sy0, sx1, sy1), fill=(15, 23, 42, 255), outline=(51, 65, 85, 255))
    mid_y = (sy0 + sy1) * 0.5
    d.line((sx0, mid_y, sx1, mid_y), fill=(51, 65, 85, 200), width=1)
    # +/- 25 deg balance arrest guides
    for deg_mark in (-25.0, 25.0):
        gy = mid_y - (deg_mark / 32.0) * ((sy1 - sy0) * 0.48)
        d.line((sx0, gy, sx1, gy), fill=(239, 68, 68, 120), width=1)

    scope = diag.get("scope", [])
    if len(scope) >= 2:
        pts_roll, pts_pitch, pts_lf, pts_rf = [], [], [], []
        n = len(scope)
        for i, row in enumerate(scope):
            px = sx0 + (i / max(1, n - 1)) * (sx1 - sx0)
            roll_v = float(row[1]) if len(row) > 1 else 0.0
            pitch_v = float(row[2]) if len(row) > 2 else 0.0
            lf_v = float(row[3]) if len(row) > 3 else 0.0
            rf_v = float(row[4]) if len(row) > 4 else 0.0
            pts_roll.append((px, max(sy0 + 2, min(sy1 - 2, mid_y - (roll_v / 32.0) * ((sy1 - sy0) * 0.48)))))
            pts_pitch.append((px, max(sy0 + 2, min(sy1 - 2, mid_y - (pitch_v / 32.0) * ((sy1 - sy0) * 0.48)))))
            pts_lf.append((px, max(sy0 + 2, min(sy1 - 2, sy1 - 4 - (min(18.0, lf_v) / 18.0) * ((sy1 - sy0) * 0.42)))))
            pts_rf.append((px, max(sy0 + 2, min(sy1 - 2, sy1 - 4 - (min(18.0, rf_v) / 18.0) * ((sy1 - sy0) * 0.42)))))
        d.line(pts_lf, fill=(34, 197, 94, 180), width=2)
        d.line(pts_rf, fill=(168, 85, 247, 180), width=2)
        d.line(pts_roll, fill=(56, 189, 248, 255), width=2)
        d.line(pts_pitch, fill=(250, 204, 21, 255), width=2)

    d.text((sx0 + 6, sy0 + 4), "Roll  Pitch  L-GRF  R-GRF (±25° arrest)", fill=(148, 163, 184, 235), font=f_sm)
    d.text(
        (sx0 + 6, sy1 - 18),
        f"LF {diag.get('lf_force_n', 0.0):4.1f}N | RF {diag.get('rf_force_n', 0.0):4.1f}N | {diag.get('gait_phase', 'DS')}",
        fill=(226, 232, 240, 245),
        font=f_sm,
    )

    # 15-DOF XL330 Error Bars
    bx0, by0 = x0 + 12, y0 + 270
    bw = w - 24
    bh = max(70, y0 + h - by0 - 16)
    d.text(
        (bx0, by0),
        f"15-DOF XL330 TRACKING ERROR (RMS {diag.get('rms_joint_err_deg', 0.0):.2f}° · {diag.get('policy_ms', 0.0):.2f}ms)",
        fill=(148, 163, 184, 255),
        font=f_sm,
    )
    errs = diag.get("joint_err_deg", [0.0] * 15)[:15]
    bar_top = by0 + 20
    bar_h = max(44, bh - 24)
    gap = 4
    bar_w = (bw - gap * 14) / 15.0
    for idx, err in enumerate(errs):
        ex = bx0 + idx * (bar_w + gap)
        frac = min(1.0, abs(float(err)) / 12.0)
        cur_h = max(3.0, frac * bar_h)
        col = (34, 197, 94, 235) if err < 3.5 else (250, 204, 21, 245) if err < 7.0 else (239, 68, 68, 250)
        d.rectangle((ex, bar_top, ex + bar_w, bar_top + bar_h), fill=(30, 41, 59, 190))
        d.rectangle((ex, bar_top + bar_h - cur_h, ex + bar_w, bar_top + bar_h), fill=col)


def _draw_human_dialogue_panel(
    overlay: Image.Image,
    x0: int,
    y0: int,
    w: int,
    h: int,
    snap: dict[str, Any],
) -> None:
    _draw_rounded_card(overlay, (x0, y0, x0 + w, y0 + h))
    d = ImageDraw.Draw(overlay)
    f_hdr = _get_font(14, bold=True)
    f_role = _get_font(13, bold=True)
    f_body = _get_font(14, bold=False)
    f_sm = _get_mono_font(12, bold=False)

    hum = snap.get("human", {})
    mode = str(hum.get("mode", "comedy")).upper()
    premise = hum.get("premise", {})
    d.text((x0 + 12, y0 + 10), f"AI HUMAN SCENE PARTNER · {mode}", fill=(56, 189, 248, 255), font=f_hdr)
    title = str(premise.get("title", "Live Improv Scene"))
    d.text((x0 + 12, y0 + 30), title[:44], fill=(226, 232, 240, 255), font=f_sm)

    cur_y = y0 + 54
    raw_transcript = hum.get("transcript", [])
    transcript = []
    for entry in raw_transcript:
        txt = str(entry.get("text", "")).strip()
        if not txt:
            continue
        if transcript and transcript[-1].get("text") == txt:
            continue
        transcript.append(entry)
    transcript = transcript[-4:]
    for entry in transcript:
        if cur_y > y0 + h - 50:
            break
        speaker = str(entry.get("speaker", "human")).lower()
        text = str(entry.get("text", "")).strip()
        if not text:
            continue
        is_human = speaker == "human"
        bg = (30, 58, 138, 195) if is_human else (120, 53, 15, 195)
        border = (96, 165, 250, 220) if is_human else (251, 191, 36, 220)
        lines = _wrap_text(d, text, f_body, w - 42)[:3]
        box_h = 26 + len(lines) * 19 + 8
        if cur_y + box_h > y0 + h - 10:
            break
        d.rounded_rectangle((x0 + 12, cur_y, x0 + w - 12, cur_y + box_h), radius=9, fill=bg, outline=border, width=1)
        d.text(
            (x0 + 20, cur_y + 6),
            "AI HUMAN PARTNER" if is_human else "MICRODUCK (BRAIN v2)",
            fill=(191, 219, 254, 255) if is_human else (254, 243, 199, 255),
            font=f_role,
        )
        for li, line in enumerate(lines):
            d.text((x0 + 20, cur_y + 24 + li * 19), line, fill=(248, 250, 252, 255), font=f_body)
        cur_y += box_h + 8


def _compose_frame(
    arena_img: Image.Image,
    eye_img: Image.Image,
    eye_caption: str,
    snap: dict[str, Any],
    *,
    act_num: int,
    act_title: str,
    panel_mode: str,
    subtitle: str,
) -> np.ndarray:
    base = arena_img.convert("RGBA")
    if base.size != (WIDTH, HEIGHT):
        base = base.resize((WIDTH, HEIGHT), Image.Resampling.BILINEAR)

    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    # Top broadcast header bar
    d.rectangle((0, 0, WIDTH, 56), fill=(11, 17, 32, 225))
    d.line((0, 56, WIDTH, 56), fill=(51, 65, 85, 255), width=2)

    f_act = _get_font(18, bold=True)
    f_pol = _get_mono_font(15, bold=True)
    f_stat = _get_mono_font(14, bold=False)

    # Act badge
    d.rounded_rectangle((18, 11, 114, 45), radius=8, fill=(232, 155, 34, 255))
    d.text((31, 17), f"ACT {act_num}/4", fill=(15, 23, 42, 255), font=f_act)
    d.text((128, 17), act_title, fill=(248, 250, 252, 255), font=f_act)

    # Center active policy + step
    pol = str(snap.get("active_policy", "velocity_mouth_v1"))
    step = str(snap.get("current_step", "IDLE"))
    pol_txt = f"POLICY: {pol}  |  STEP: {step}"
    d.text((760, 19), pol_txt, fill=(56, 189, 248, 255), font=f_pol)

    # Right telemetry summary
    tilt = float(snap.get("tilt_deg", 0.0))
    smap = snap.get("spatial_map", {})
    ate_cm = float(smap.get("odom_ate_m", 0.0)) * 100.0
    tower = int(snap.get("tower_intact", 6))
    stat_txt = f"50 Hz BAM M6 | TILT {tilt:4.1f}° | ATE {ate_cm:3.1f}cm | TOWER {tower}/6"
    d.text((1375, 20), stat_txt, fill=(226, 232, 240, 255), font=f_stat)

    # Top-right Eye Cam PiP Card
    rx0 = WIDTH - 384
    ry0 = 72
    rw = 364
    eye_w, eye_h = 348, 196
    _draw_rounded_card(overlay, (rx0, ry0, rx0 + rw, ry0 + eye_h + 44))
    d.text((rx0 + 12, ry0 + 8), "HEAD EYE CAM · ONNX", fill=(148, 163, 184, 255), font=_get_font(13, bold=True))
    eye_resized = eye_img.convert("RGBA").resize((eye_w, eye_h), Image.Resampling.BILINEAR)
    overlay.paste(eye_resized, (rx0 + 8, ry0 + 28))
    d.text((rx0 + 12, ry0 + 28 + eye_h + 2), eye_caption[:46], fill=(226, 232, 240, 245), font=_get_mono_font(12))

    # Right-edge live telemetry panel below Eye Cam
    py0 = ry0 + eye_h + 56
    ph = HEIGHT - py0 - 22
    if panel_mode == "map":
        _draw_bayesian_map(overlay, rx0, py0, rw, ph, smap)
    elif panel_mode == "lab":
        _draw_oscilloscope_and_dofs(overlay, rx0, py0, rw, ph, snap)
    elif panel_mode == "human":
        _draw_human_dialogue_panel(overlay, rx0, py0, rw, ph, snap)

    # Bottom-left subtitle bar
    if subtitle:
        f_sub = _get_font(22, bold=False)
        lines = _wrap_text(d, subtitle, f_sub, 1340)[:2]
        lh = 30
        box_h = 20 + len(lines) * lh
        sy0 = HEIGHT - box_h - 24
        d.rounded_rectangle((24, sy0, 24 + 1390, sy0 + box_h), radius=12, fill=(11, 17, 32, 218), outline=(71, 85, 105, 220), width=1)
        for i, ln in enumerate(lines):
            d.text((44, sy0 + 11 + i * lh), ln, fill=(248, 250, 252, 255), font=f_sub)

    comp = Image.alpha_composite(base, overlay).convert("RGB")
    return np.asarray(comp, dtype=np.uint8)


def _mix_wav_into(mix: np.ndarray, wav_path: Path, start_s: float, gain: float = 0.92) -> None:
    if not wav_path.is_file():
        return
    sr, data = wavfile.read(str(wav_path))
    if data.dtype == np.int16:
        arr = data.astype(np.float32) / 32768.0
    elif data.dtype == np.int32:
        arr = data.astype(np.float32) / 2147483648.0
    else:
        arr = data.astype(np.float32)
    if arr.ndim == 2:
        arr = arr.mean(axis=1)
    if sr != SAMPLE_RATE:
        n_new = int(round(len(arr) * SAMPLE_RATE / sr))
        x_old = np.linspace(0.0, 1.0, len(arr), endpoint=False)
        x_new = np.linspace(0.0, 1.0, n_new, endpoint=False)
        arr = np.interp(x_new, x_old, arr).astype(np.float32)
    idx0 = int(round(start_s * SAMPLE_RATE))
    idx1 = min(len(mix), idx0 + len(arr))
    if idx1 > idx0 >= 0:
        mix[idx0:idx1] += arr[: idx1 - idx0] * gain


def _synth_thump(duration_s: float = 0.14, freq_hz: float = 95.0, amp: float = 0.25) -> np.ndarray:
    n = int(duration_s * SAMPLE_RATE)
    t = np.linspace(0.0, duration_s, n, endpoint=False)
    env = np.exp(-t * 28.0)
    sig = np.sin(2.0 * math.pi * freq_hz * t * np.exp(-t * 6.0)) * env * amp
    return sig.astype(np.float32)


def _synth_wood_clatter(duration_s: float = 0.45, amp: float = 0.35) -> np.ndarray:
    rng = np.random.default_rng(77)
    n = int(duration_s * SAMPLE_RATE)
    out = np.zeros(n, dtype=np.float32)
    for k in range(7):
        off = int(k * 0.045 * SAMPLE_RATE)
        hit_n = int(0.08 * SAMPLE_RATE)
        if off + hit_n >= n:
            break
        t = np.linspace(0.0, 0.08, hit_n, endpoint=False)
        f0 = float(rng.uniform(420.0, 920.0))
        env = np.exp(-t * 45.0)
        sig = (np.sin(2.0 * math.pi * f0 * t) + 0.45 * rng.normal(0.0, 1.0, hit_n)) * env * amp * (0.9 ** k)
        out[off : off + hit_n] += sig.astype(np.float32)
    return out


def _add_mono_clip(mix: np.ndarray, clip: np.ndarray, start_s: float) -> None:
    idx0 = int(round(start_s * SAMPLE_RATE))
    idx1 = min(len(mix), idx0 + len(clip))
    if idx1 > idx0 >= 0:
        mix[idx0:idx1] += clip[: idx1 - idx0]


def main() -> int:
    parser = argparse.ArgumentParser(description="Render 1080p Interactive Studio Showcase")
    parser.add_argument("--dry-run", action="store_true", help="Run fast 1.5s/act sanity check")
    args = parser.parse_args()

    t0 = time.perf_counter()
    tmp_dir = ROOT / "output" / "_studio_showcase_tmp"
    tmp_dir.mkdir(parents=True, exist_ok=True)
    OUT_1080P.parent.mkdir(parents=True, exist_ok=True)
    OUT_WEB.parent.mkdir(parents=True, exist_ok=True)
    OUT_STRIP.parent.mkdir(parents=True, exist_ok=True)

    # Narration cues (using warm male voice am_liam + explicit IPA for "bow" = baʊ)
    act_dur = 2.0 if args.dry_run else 7.5
    narration_plan = [
        (
            0.35,
            "In the Living Room arena, Duck Brain maps obstacles into a Bayesian occupancy grid and plans an eight-connected A-star path around clutter.",
            None,
        ),
        (
            act_dur + 0.35,
            "In the Research Lab, we inject gear backlash, latency, slippery floors, and four-point-five degrees of IMU bias. Enabling hardware calibration cancels the drift live through a deep bow.",
            "ɪn ðə ˈɹisɜːtʃ læb, wiː ɪnˈdʒɛkt ɡɪə ˈbæklæʃ, ˈleɪtənsi, ˈslɪpəɹi flɔːz, ænd fɔː pɔɪnt faɪv dɪˈɡɹiːz ʌv aɪ ɛm juː ˈbaɪəs. ɪˈneɪblɪŋ ˈhɑːdwɛə ˌkælɪˈbɹeɪʃən ˈkænsəlz ðə dɹɪft laɪv θɹuː ə diːp baʊ.",
        ),
        (
            2 * act_dur + 0.35,
            "On the Workshop floor, Microduck aligns behind the red ball, stabilizes on both feet, and drives an unscripted kick straight through the wooden block tower.",
            None,
        ),
        (
            3 * act_dur + 0.35,
            "Finally, on the Soccer Pitch, an embodied AI Human partner converses with Microduck in real time, tossing the ball and issuing dynamic goals.",
            None,
        ),
    ]

    wav_files: list[tuple[float, Path, str]] = []
    for idx, (start_s, text, ipa) in enumerate(narration_plan):
        wp = tmp_dir / f"narr_act_{idx + 1}.wav"
        _synthesize_expressive_human_voice(
            text,
            text,
            wp,
            ipa_phonemes=ipa,
            kokoro_voice="am_liam",
            speed=1.04,
        )
        wav_files.append((start_s, wp, text))

    ffmpeg_exe = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    # Open ffmpeg stdin pipe for 1920x1080 RGB24 frames -> raw video mp4
    raw_vid = tmp_dir / "video_no_audio.mp4"
    ffmpeg_cmd = [
        ffmpeg_exe,
        "-y",
        "-f", "rawvideo",
        "-vcodec", "rawvideo",
        "-pix_fmt", "rgb24",
        "-s", f"{WIDTH}x{HEIGHT}",
        "-r", str(FPS),
        "-i", "-",
        "-c:v", "libx264",
        "-preset", "medium",
        "-crf", "18",
        "-pix_fmt", "yuv420p",
        str(raw_vid),
    ]
    proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

    total_frames_written = 0
    total_sim_s = 4 * act_dur
    audio_mix = np.zeros(int((total_sim_s + 1.5) * SAMPLE_RATE), dtype=np.float32)

    for start_s, wp, _ in wav_files:
        _mix_wav_into(audio_mix, wp, start_s, gain=0.95)

    strip_frames: list[Image.Image] = []
    poster_frame: Optional[Image.Image] = None
    metrics: dict[str, Any] = {}

    def subtitle_at(global_t: float) -> str:
        for i, (st, _, txt) in enumerate(wav_files):
            end = (wav_files[i + 1][0] - 0.15) if i + 1 < len(wav_files) else total_sim_s
            if st <= global_t <= min(st + 6.9, end):
                return txt
        return ""

    def run_act(
        act_num: int,
        env_key: str,
        act_title: str,
        panel_mode: str,
        setup_fn,
        tick_hook,
    ) -> dict[str, Any]:
        nonlocal total_frames_written, poster_frame
        sb = LiveMicroduckSandbox(
            enable_render=True,
            enable_vision_onnx=True,
            enable_gguf=False,
            arena_size=(WIDTH, HEIGHT),
            eyecam_size=(384, 216),
            environment_key=env_key,
        )
        setup_fn(sb)
        frames_in_act = int(round(act_dur * FPS))
        sim_accum = 0.0
        step_i = 0
        falls = 0
        min_tower = 6
        prev_tower = 6
        best_frame_pil: Optional[Image.Image] = None
        topple_capture_countdown = -1

        for fi in range(frames_in_act):
            target_sim_t = (fi + 1) / FPS
            snap = None
            while sim_accum < target_sim_t - 1e-6:
                is_last_sub = (sim_accum + 1.0 / SIM_HZ) >= (target_sim_t - 1e-6)
                tick_hook(sb, step_i, sim_accum)
                snap = sb.step_once(force_render=is_last_sub)
                if sb.runtime.world.is_fallen:
                    falls += 1
                cur_tower = int(snap.get("tower_intact", 6))
                if cur_tower < prev_tower:
                    global_t = (act_num - 1) * act_dur + sim_accum
                    _add_mono_clip(audio_mix, _synth_wood_clatter(0.45, 0.34), global_t)
                    if topple_capture_countdown < 0:
                        topple_capture_countdown = 8
                    prev_tower = cur_tower
                min_tower = min(min_tower, cur_tower)
                # Subtle footstep tactile thump on stance transition
                if step_i % 14 == 0 and float(snap.get("diagnostics", {}).get("lin_vel_mps", 0.0)) > 0.06:
                    global_t = (act_num - 1) * act_dur + sim_accum
                    _add_mono_clip(audio_mix, _synth_thump(0.09, 105.0, 0.12), global_t)
                step_i += 1
                sim_accum += 1.0 / SIM_HZ

            if snap is None:
                snap = sb.step_once(force_render=True)
            arena_jpg = sb.get_arena_jpeg()
            eye_jpg, eye_cap = sb.get_eyecam_frame_and_caption()
            arena_pil = Image.open(io.BytesIO(arena_jpg))
            eye_pil = Image.open(io.BytesIO(eye_jpg))
            global_t = (act_num - 1) * act_dur + fi / FPS
            frame_rgb = _compose_frame(
                arena_pil,
                eye_pil,
                eye_cap,
                snap,
                act_num=act_num,
                act_title=act_title,
                panel_mode=panel_mode,
                subtitle=subtitle_at(global_t),
            )
            assert proc.stdin is not None
            proc.stdin.write(frame_rgb.tobytes())
            total_frames_written += 1

            # Capture hero keyframe per act for contact strip / poster
            if topple_capture_countdown > 0:
                topple_capture_countdown -= 1
                if topple_capture_countdown == 0 and act_num == 3:
                    best_frame_pil = Image.fromarray(frame_rgb)
            if fi == int(frames_in_act * 0.68):
                if best_frame_pil is None:
                    best_frame_pil = Image.fromarray(frame_rgb)
                if act_num == 4:
                    poster_frame = Image.fromarray(frame_rgb)

        final_snap = sb.get_telemetry_snapshot()
        sb.close()
        if best_frame_pil is not None:
            strip_frames.append(best_frame_pil)
        return {
            "env": env_key,
            "steps": step_i,
            "falls": falls,
            "min_tower_intact": min_tower,
            "final_duck_xyz": final_snap["duck_xyz"],
            "final_tilt_deg": final_snap["tilt_deg"],
            "odom_ate_m": final_snap["spatial_map"]["odom_ate_m"],
            "coverage_pct": final_snap["spatial_map"]["coverage_pct"],
        }

    # ACT 1: Living Room — Bayesian 2D SLAM + A* Navigation
    def setup_act1(sb: LiveMicroduckSandbox) -> None:
        sb.configure_sim2real({"pose_source": "odom"})
        sb.navigate_to_world_xy(0.68, -0.52)

    metrics["act1_living_room_astar"] = run_act(
        1,
        "living_room",
        "LIVING ROOM · BAYESIAN 2D SLAM & A* NAVIGATION",
        "map",
        setup_act1,
        lambda sb, i, t: None,
    )

    # ACT 2: Slalom — Harsh Sim2Real Perturbations + Live Calibration Recovery + Deep Bow
    cal_enabled = {"done": False, "bow_sent": False}

    def setup_act2(sb: LiveMicroduckSandbox) -> None:
        sb.configure_sim2real({
            "backlash_deg": 1.5,
            "latency_ticks": 1,
            "floor_friction": 0.55,
            "imu_bias_deg": 4.5,
            "apply_calibration": False,
            "pose_source": "odom",
        })
        sb.handle_command("walk forward")

    def tick_act2(sb: LiveMicroduckSandbox, i: int, t: float) -> None:
        if not cal_enabled["done"] and t >= (act_dur * 0.34):
            sb.configure_sim2real({"apply_calibration": True})
            cal_enabled["done"] = True
        if not cal_enabled["bow_sent"] and t >= (act_dur * 0.50):
            sb.handle_command("take a bow")
            cal_enabled["bow_sent"] = True

    metrics["act2_slalom_sim2real_lab"] = run_act(
        2,
        "slalom",
        "SLALOM · SIM-TO-REAL PERTURBATIONS & CALIBRATION",
        "lab",
        setup_act2,
        tick_act2,
    )

    # ACT 3: Workshop — Striker Alignment & Unscripted 6-Block Tower Knockdown
    def setup_act3(sb: LiveMicroduckSandbox) -> None:
        sb.run_research_experiment("striker_drill")

    metrics["act3_workshop_striker"] = run_act(
        3,
        "workshop",
        "WORKSHOP · STRIKER ALIGNMENT & UNSCRIPTED KICK",
        "map",
        setup_act3,
        lambda sb, i, t: None,
    )

    # ACT 4: Soccer Pitch — Embodied AI Human Scene Partner & Conversational Play
    hum_flags = {"turn1": False, "toss": False, "turn2": False}

    def setup_act4(sb: LiveMicroduckSandbox) -> None:
        sb.configure_human({"enabled": True, "mode": "comedy", "action": "next_turn"})
        hum_flags["turn1"] = True

    def tick_act4(sb: LiveMicroduckSandbox, i: int, t: float) -> None:
        if not hum_flags["toss"] and t >= (act_dur * 0.28):
            sb.configure_human({"action": "toss_ball"})
            sb.handle_command("kick the red ball")
            hum_flags["toss"] = True

    metrics["act4_soccer_ai_human"] = run_act(
        4,
        "soccer_pitch",
        "SOCCER PITCH · EMBODIED AI HUMAN SCENE PARTNER",
        "human",
        setup_act4,
        tick_act4,
    )

    assert proc.stdin is not None
    proc.stdin.close()
    proc.wait()

    # Add a cheerful duck quack during Act 3 knockdown celebration & Act 4 reply
    try:
        quack_wav = md_synth.synthesize_quack(sample_rate=SAMPLE_RATE)
        if quack_wav is not None and len(quack_wav) > 0:
            q_arr = np.asarray(quack_wav, dtype=np.float32)
            if np.max(np.abs(q_arr)) > 1.0:
                q_arr = q_arr / 32768.0
            _add_mono_clip(audio_mix, q_arr * 0.35, 2 * act_dur + min(act_dur - 1.2, 5.2))
            _add_mono_clip(audio_mix, q_arr * 0.30, 3 * act_dur + min(act_dur - 1.2, 3.2))
    except Exception:
        pass

    # Normalize & write audio WAV
    peak = float(np.max(np.abs(audio_mix)))
    if peak > 0.92:
        audio_mix = audio_mix * (0.92 / peak)
    audio_i16 = np.clip(audio_mix * 32767.0, -32767, 32767).astype(np.int16)
    mix_wav = tmp_dir / "mix_48k.wav"
    wavfile.write(str(mix_wav), SAMPLE_RATE, audio_i16)

    # Mux 1080p master MP4
    subprocess.run(
        [
            ffmpeg_exe, "-y",
            "-i", str(raw_vid),
            "-i", str(mix_wav),
            "-c:v", "copy",
            "-c:a", "aac", "-b:a", "192k",
            "-shortest",
            "-movflags", "+faststart",
            str(OUT_1080P),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # Encode 720p web-optimized MP4 for HF Space
    subprocess.run(
        [
            ffmpeg_exe, "-y",
            "-i", str(OUT_1080P),
            "-vf", "scale=1280:720:flags=lanczos",
            "-c:v", "libx264", "-preset", "slow", "-crf", "23",
            "-pix_fmt", "yuv420p",
            "-c:a", "aac", "-b:a", "128k",
            "-movflags", "+faststart",
            str(OUT_WEB),
        ],
        check=True,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    # Save poster & 4-panel strip
    if poster_frame is not None:
        poster_frame.resize((1280, 720), Image.Resampling.LANCZOS).save(OUT_POSTER, optimize=True)
    if len(strip_frames) == 4:
        tw, th = 480, 270
        strip = Image.new("RGB", (tw * 4, th), (11, 17, 32))
        for idx, fr in enumerate(strip_frames):
            strip.paste(fr.resize((tw, th), Image.Resampling.LANCZOS), (idx * tw, 0))
        strip.save(OUT_STRIP, optimize=True)

    elapsed = time.perf_counter() - t0
    summary = {
        "output_1080p": str(OUT_1080P),
        "size_1080p_mib": round(OUT_1080P.stat().st_size / (1024 * 1024), 2),
        "output_web": str(OUT_WEB),
        "size_web_mib": round(OUT_WEB.stat().st_size / (1024 * 1024), 2),
        "total_frames": total_frames_written,
        "duration_s": round(total_frames_written / FPS, 2),
        "render_wall_s": round(elapsed, 1),
        "acts": metrics,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
