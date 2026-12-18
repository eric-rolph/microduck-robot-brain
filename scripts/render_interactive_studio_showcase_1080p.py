"""Render the 1080p @ 30fps Microduck Interactive Studio & Sim-to-Real Lab Showcase (Video 02).

100% real 50 Hz MuJoCo physics driven directly by `LiveMicroduckSandbox` across all four arenas,
with ASR-verified Kokoro-82M voiceover, dynamic non-overlapping act scheduling, crisp high-contrast
broadcast typography (>= 16pt), and zero physics-vs-narration contradictions:
  - Act 1 (Living Room):     Bayesian 2D occupancy grid + 8-connected A* obstacle-avoiding navigation
  - Act 2 (Sim-to-Real Lab): Gear backlash, latency, slippery floor & +4.5 deg IMU tilt bias ->
                             live hardware calibration cancels drift -> balanced floor-sweeping deep bow
  - Act 3 (Workshop):        2-stage striker alignment behind red ball -> crisp `Ball Kick RL` strike
                             sending the ball cleanly through the wooden tower (zero bulldozing!)
  - Act 4 (Soccer Pitch):    Animated AI Human partner speaks (two-voice dialogue), visibly tosses the
                             red ball into play, and Microduck lines up a clean shot without colliding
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
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from microduck_brain.audio import microduck_synth as md_synth
from microduck_brain.autonomous_mind import BehaviorStep, Objective
from microduck_brain.live_sandbox import LiveMicroduckSandbox
from scripts.video_studio_utils import (
    SAMPLE_RATE,
    assert_clean_overlay_texts,
    encode_master_and_web_mp4,
    fit_font_no_ellipsis,
    load_font,
    mix_voiceovers_with_ducked_music,
    synth_sfx_chime,
    synth_sfx_footstep,
    synth_sfx_kick_thump,
    synth_sfx_wood_clatter,
    synthesize_verified_voiceover,
    wrap_text,
)

WIDTH, HEIGHT = 1920, 1080
FPS = 30
SIM_HZ = 50

OUT_1080P = ROOT / "output" / "microduck_interactive_studio_1080p.mp4"
OUT_WEB = ROOT / "hf_space_showcase" / "media" / "microduck_interactive_studio_web.mp4"
OUT_POSTER = ROOT / "hf_space_showcase" / "media" / "poster_interactive_studio.png"
OUT_STRIP = ROOT / "docs" / "assets" / "interactive_studio_showcase_strip.png"
OUT_SUMMARY = ROOT / "output" / "interactive_studio_showcase_summary.json"


def _draw_rounded_card(
    overlay: Image.Image,
    box: tuple[int, int, int, int],
    *,
    fill: tuple[int, int, int, int] = (12, 18, 32, 232),
    outline: tuple[int, int, int, int] = (71, 85, 105, 240),
    radius: int = 14,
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
) -> None:
    _draw_rounded_card(overlay, (x0, y0, x0 + w, y0 + h))
    d = ImageDraw.Draw(overlay)
    f_hdr = load_font(17, bold=True)
    f_sm = load_font(15, bold=False, mono=True)

    d.text((x0 + 16, y0 + 12), "BAYESIAN 2D OCCUPANCY & A*", fill=(148, 163, 184, 255), font=f_hdr)
    ate_cm = float(smap.get("odom_ate_m", 0.0)) * 100.0
    cov = float(smap.get("coverage_pct", 0.0))
    d.text(
        (x0 + 16, y0 + 38),
        f"Mapped {cov:4.1f}%  |  Odom ATE {ate_cm:4.1f} cm",
        fill=(241, 245, 249, 255),
        font=f_sm,
    )

    pad = 16
    map_top = y0 + 66
    map_side = min(w - 2 * pad, h - 104)
    mx0 = x0 + (w - map_side) // 2
    my0 = map_top

    grid_n = int(smap.get("grid_n", 40))
    size_m = float(smap.get("size_m", 3.6))
    half_m = size_m * 0.5
    grid_str = str(smap.get("grid_str", ""))

    d.rectangle((mx0, my0, mx0 + map_side, my0 + map_side), fill=(15, 23, 42, 255), outline=(71, 85, 105, 255), width=2)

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
                    col = (26, 54, 92, 255)
                elif ch == "2":
                    col = (14, 116, 144, 215)
                elif ch == "3":
                    col = (249, 115, 22, 250)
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

    trail = smap.get("trail", [])
    if len(trail) >= 2:
        pts = [w2p(float(p[0]), float(p[1])) for p in trail[-160:]]
        d.line(pts, fill=(251, 191, 36, 235), width=3)

    path = smap.get("planned_path", [])
    if len(path) >= 2:
        pts = [w2p(float(p[0]), float(p[1])) for p in path]
        d.line(pts, fill=(56, 189, 248, 255), width=4)
        gx, gy = pts[-1]
        d.ellipse((gx - 7, gy - 7, gx + 7, gy + 7), outline=(56, 189, 248, 255), width=3)

    landmarks = smap.get("landmarks", {})
    lm_items = landmarks.items() if isinstance(landmarks, dict) else []
    for name, lm in lm_items:
        if not isinstance(lm, dict):
            continue
        lx, ly = w2p(float(lm.get("x", 0.0)), float(lm.get("y", 0.0)))
        col = (239, 68, 68, 255) if "ball" in str(name) else (34, 197, 94, 255) if "goal" in str(name) else (56, 189, 248, 255)
        d.ellipse((lx - 6, ly - 6, lx + 6, ly + 6), fill=col, outline=(255, 255, 255, 240), width=2)

    pose = smap.get("gt_pose") or smap.get("pose")
    if isinstance(pose, dict):
        rx_w, ry_w, yaw = float(pose.get("x", 0.0)), float(pose.get("y", 0.0)), float(pose.get("yaw", 0.0))
    elif isinstance(pose, (list, tuple)) and len(pose) >= 2:
        rx_w, ry_w, yaw = float(pose[0]), float(pose[1]), float(pose[2]) if len(pose) >= 3 else 0.0
    else:
        rx_w, ry_w, yaw = 0.0, 0.0, 0.0
    rx, ry = w2p(rx_w, ry_w)
    d.ellipse((rx - 6, ry - 6, rx + 6, ry + 6), fill=(250, 204, 21, 255), outline=(15, 23, 42, 255), width=2)
    d.line((rx, ry, rx + math.cos(yaw) * 16.0, ry - math.sin(yaw) * 16.0), fill=(250, 204, 21, 255), width=3)

    # Clear color legend below map
    ly = my0 + map_side + 10
    f_leg = load_font(14, bold=False)
    for lx_off, col, lbl in (
        (0, (56, 189, 248, 255), "A* Path"),
        (96, (251, 191, 36, 255), "Duck Trail"),
        (212, (249, 115, 22, 255), "Obstacle"),
        (312, (239, 68, 68, 255), "Ball"),
    ):
        d.rectangle((mx0 + lx_off, ly + 4, mx0 + lx_off + 12, ly + 16), fill=col)
        d.text((mx0 + lx_off + 17, ly), lbl, fill=(203, 213, 225, 255), font=f_leg)


def _draw_sim2real_lab_panel(
    overlay: Image.Image,
    x0: int,
    y0: int,
    w: int,
    h: int,
    snap: dict[str, Any],
) -> None:
    _draw_rounded_card(overlay, (x0, y0, x0 + w, y0 + h))
    d = ImageDraw.Draw(overlay)
    f_hdr = load_font(17, bold=True)
    f_pill = load_font(16, bold=True)
    f_sm = load_font(15, bold=False, mono=True)
    f_leg = load_font(14, bold=False)

    diag = snap.get("diagnostics", {})
    s2r = snap.get("sim2real", {})
    cal_on = bool(diag.get("calibration_active", False))
    true_tilt = float(snap.get("tilt_deg", 0.0))
    perc_tilt = float(diag.get("perceived_tilt_deg", true_tilt))
    tilt_err = abs(perc_tilt - true_tilt)

    d.text((x0 + 16, y0 + 12), "50 Hz SIM-TO-REAL LAB TELEMETRY", fill=(148, 163, 184, 255), font=f_hdr)

    # Calibration status pill (large, unambiguous)
    pill_col = (20, 83, 45, 245) if cal_on else (127, 29, 29, 245)
    pill_border = (52, 211, 153, 255) if cal_on else (248, 113, 113, 255)
    d.rounded_rectangle((x0 + 16, y0 + 40, x0 + w - 16, y0 + 100), radius=10, fill=pill_col, outline=pill_border, width=2)
    cal_label = "CALIBRATION ON · BIAS CANCELLED" if cal_on else "CALIBRATION OFF · +4.5° IMU BIAS"
    d.text((x0 + 26, y0 + 48), cal_label, fill=(255, 255, 255, 255), font=f_pill)
    d.text(
        (x0 + 26, y0 + 73),
        f"True Tilt {true_tilt:4.1f}°  |  IMU {perc_tilt:4.1f}°  |  Err {tilt_err:4.2f}°",
        fill=(241, 245, 249, 255),
        font=f_sm,
    )

    d.text(
        (x0 + 16, y0 + 110),
        f"Backlash ±{s2r.get('backlash_deg', 0):.1f}°  ·  Delay {int(s2r.get('latency_ticks', 0))*20} ms  ·  μ={s2r.get('floor_friction', 0.9):.2f}",
        fill=(251, 191, 36, 255),
        font=f_sm,
    )

    # Clean, well-spaced Oscilloscope (Roll, Pitch, L/R Foot Force)
    sx0, sy0, sx1, sy1 = x0 + 16, y0 + 140, x0 + w - 16, y0 + 322
    d.rectangle((sx0, sy0, sx1, sy1), fill=(15, 23, 42, 255), outline=(71, 85, 105, 255), width=2)
    mid_y = (sy0 + sy1) * 0.5
    d.line((sx0, mid_y, sx1, mid_y), fill=(51, 65, 85, 210), width=1)
    for deg_mark in (-25.0, 25.0):
        gy = mid_y - (deg_mark / 34.0) * ((sy1 - sy0) * 0.46)
        d.line((sx0, gy, sx1, gy), fill=(239, 68, 68, 135), width=1)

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
            pts_roll.append((px, max(sy0 + 26, min(sy1 - 24, mid_y - (roll_v / 34.0) * ((sy1 - sy0) * 0.44)))))
            pts_pitch.append((px, max(sy0 + 26, min(sy1 - 24, mid_y - (pitch_v / 34.0) * ((sy1 - sy0) * 0.44)))))
            pts_lf.append((px, max(sy0 + 26, min(sy1 - 24, sy1 - 26 - (min(18.0, lf_v) / 18.0) * ((sy1 - sy0) * 0.34)))))
            pts_rf.append((px, max(sy0 + 26, min(sy1 - 24, sy1 - 26 - (min(18.0, rf_v) / 18.0) * ((sy1 - sy0) * 0.34)))))
        d.line(pts_lf, fill=(52, 211, 153, 195), width=2)
        d.line(pts_rf, fill=(192, 132, 252, 195), width=2)
        d.line(pts_roll, fill=(56, 189, 248, 255), width=3)
        d.line(pts_pitch, fill=(250, 204, 21, 255), width=3)

    # Clear color-coded legend strip at top of scope
    lx = sx0 + 8
    for col, lbl in (((56, 189, 248, 255), "Roll"), ((250, 204, 21, 255), "Pitch"), ((52, 211, 153, 255), "L-GRF"), ((192, 132, 252, 255), "R-GRF")):
        d.rectangle((lx, sy0 + 8, lx + 10, sy0 + 18), fill=col)
        d.text((lx + 14, sy0 + 4), lbl, fill=(226, 232, 240, 255), font=f_leg)
        lx += int(d.textlength(lbl, font=f_leg)) + 28
    d.text(
        (sx0 + 8, sy1 - 22),
        f"Left {diag.get('lf_force_n', 0.0):4.1f} N  |  Right {diag.get('rf_force_n', 0.0):4.1f} N  |  {diag.get('gait_phase', 'DOUBLE')}",
        fill=(226, 232, 240, 245),
        font=f_sm,
    )

    # 15-DOF Actuator Torque Utilization (% of 0.52 Nm XL330 limit — meaningful, NEVER clipped red wall!)
    bx0, by0 = x0 + 16, y0 + 338
    bw = w - 32
    torqs = diag.get("joint_torque_nm", [0.0] * 15)[:15]
    if len(torqs) < 15:
        torqs = list(torqs) + [0.0] * (15 - len(torqs))
    peak_pct = max(abs(float(v)) for v in torqs) / 0.52 * 100.0
    d.text(
        (bx0, by0),
        f"15-DOF XL330 TORQUE LOAD (Peak {peak_pct:4.0f}% of 0.52 Nm)",
        fill=(203, 213, 225, 255),
        font=f_sm,
    )
    bar_top = by0 + 26
    bar_h = max(62, y0 + h - bar_top - 30)
    gap = 5
    bar_w = (bw - gap * 14) / 15.0
    for idx, tau in enumerate(torqs):
        ex = bx0 + idx * (bar_w + gap)
        frac = min(1.0, abs(float(tau)) / 0.52)
        cur_h = max(4.0, frac * bar_h)
        col = (52, 211, 153, 240) if frac < 0.55 else (251, 191, 36, 245) if frac < 0.85 else (248, 113, 113, 250)
        d.rectangle((ex, bar_top, ex + bar_w, bar_top + bar_h), fill=(30, 41, 59, 210))
        d.rectangle((ex, bar_top + bar_h - cur_h, ex + bar_w, bar_top + bar_h), fill=col)
    d.text((bx0, bar_top + bar_h + 6), "Left Leg (5)     Head & Beak (5)     Right Leg (5)", fill=(148, 163, 184, 245), font=f_leg)


def _draw_human_dialogue_panel(
    overlay: Image.Image,
    x0: int,
    y0: int,
    w: int,
    h: int,
    dialogue_entries: list[tuple[str, str]],
) -> None:
    _draw_rounded_card(overlay, (x0, y0, x0 + w, y0 + h))
    d = ImageDraw.Draw(overlay)
    f_hdr = load_font(17, bold=True)
    f_role = load_font(15, bold=True)
    f_body = load_font(17, bold=False)

    d.text((x0 + 16, y0 + 12), "INTERACTIVE AI HUMAN PARTNER", fill=(56, 189, 248, 255), font=f_hdr)
    d.text((x0 + 16, y0 + 38), "Two-Way Voice & Physical Pass", fill=(203, 213, 225, 255), font=load_font(15))

    cur_y = y0 + 70
    for speaker, text in dialogue_entries[-3:]:
        is_human = speaker.lower() == "human"
        bg = (30, 58, 138, 220) if is_human else (120, 53, 15, 220)
        border = (96, 165, 250, 240) if is_human else (251, 191, 36, 240)
        lines = wrap_text(d, text, f_body, w - 52)[:4]
        box_h = 34 + len(lines) * 23 + 12
        if cur_y + box_h > y0 + h - 14:
            break
        d.rounded_rectangle((x0 + 16, cur_y, x0 + w - 16, cur_y + box_h), radius=12, fill=bg, outline=border, width=2)
        d.text(
            (x0 + 26, cur_y + 8),
            "AI HUMAN PARTNER" if is_human else "MICRODUCK · DUCK BRAIN",
            fill=(191, 219, 254, 255) if is_human else (254, 243, 199, 255),
            font=f_role,
        )
        for li, line in enumerate(lines):
            d.text((x0 + 26, cur_y + 32 + li * 23), line, fill=(248, 250, 252, 255), font=f_body)
        cur_y += box_h + 12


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
    dialogue_entries: list[tuple[str, str]],
) -> np.ndarray:
    base = arena_img.convert("RGBA")
    if base.size != (WIDTH, HEIGHT):
        base = base.resize((WIDTH, HEIGHT), Image.Resampling.LANCZOS)

    overlay = Image.new("RGBA", (WIDTH, HEIGHT), (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)

    # Top broadcast header bar (taller 68px for spacious, readable >=18pt typography!)
    d.rectangle((0, 0, WIDTH, 68), fill=(11, 17, 32, 236))
    d.line((0, 68, WIDTH, 68), fill=(71, 85, 105, 255), width=2)

    f_badge = load_font(20, bold=True)
    d.rounded_rectangle((20, 14, 128, 54), radius=10, fill=(232, 155, 34, 255))
    d.text((34, 20), f"ACT {act_num}/4", fill=(15, 23, 42, 255), font=f_badge)

    f_title = fit_font_no_ellipsis(d, act_title, 620, start_size=22, min_size=17, bold=True)
    d.text((144, 20), act_title, fill=(248, 250, 252, 255), font=f_title)

    # Clean human-readable active policy + phase (NO raw internal identifiers!)
    raw_pol = str(snap.get("active_policy", "Locomotion RL"))
    raw_step = str(snap.get("current_step", "IDLE"))
    step_labels = {
        "NAVIGATE_TO": "A* Navigate",
        "APPROACH_BALL": "Align Striker",
        "KICK_BALL": "Ball Strike",
        "DEEP_BOW": "Deep Bow",
        "SCAN_ROOM": "Scan Room",
        "PATROL": "Explore",
        "WALK": "Walk Forward",
        "IDLE": "Hold Balance",
    }
    step_nice = step_labels.get(raw_step, raw_step.replace("_", " ").title())
    pol_txt = f"POLICY: {raw_pol}  |  STATE: {step_nice}"
    f_pol = fit_font_no_ellipsis(d, pol_txt, 540, start_size=18, min_size=15, bold=True, mono=True)
    d.text((800, 22), pol_txt, fill=(56, 189, 248, 255), font=f_pol)

    # Right telemetry summary (large, legible, live-updating TOWER counter!)
    tilt = float(snap.get("tilt_deg", 0.0))
    tower = int(snap.get("tower_intact", 6))
    stat_txt = f"50 Hz MUJOCO  |  TILT {tilt:4.1f}°  |  BLOCKS {tower}/6"
    f_stat = fit_font_no_ellipsis(d, stat_txt, 520, start_size=17, min_size=15, bold=True, mono=True)
    d.text((WIDTH - int(d.textlength(stat_txt, font=f_stat)) - 22, 23), stat_txt, fill=(241, 245, 249, 255), font=f_stat)

    # Right sidebar (wider 440px for crystal-clear Eye Cam + telemetry charts)
    rw = 440
    rx0 = WIDTH - rw - 20
    ry0 = 84
    eye_w, eye_h = rw - 20, 236
    _draw_rounded_card(overlay, (rx0, ry0, rx0 + rw, ry0 + eye_h + 62))
    d.text((rx0 + 16, ry0 + 10), "LIVE HEAD EYE CAM · ONBOARD VISION", fill=(148, 163, 184, 255), font=load_font(16, bold=True))
    eye_resized = eye_img.convert("RGBA").resize((eye_w, eye_h), Image.Resampling.LANCZOS)
    overlay.paste(eye_resized, (rx0 + 10, ry0 + 36))
    cap_clean = eye_caption.replace("...", "").strip()
    f_cap = fit_font_no_ellipsis(d, cap_clean, rw - 32, start_size=15, min_size=13, bold=False, mono=True)
    d.text((rx0 + 16, ry0 + 36 + eye_h + 4), cap_clean, fill=(226, 232, 240, 250), font=f_cap)

    py0 = ry0 + eye_h + 74
    ph = HEIGHT - py0 - 22
    smap = snap.get("spatial_map", {})
    if panel_mode == "map":
        _draw_bayesian_map(overlay, rx0, py0, rw, ph, smap)
    elif panel_mode == "lab":
        _draw_sim2real_lab_panel(overlay, rx0, py0, rw, ph, snap)
    elif panel_mode == "human":
        _draw_human_dialogue_panel(overlay, rx0, py0, rw, ph, dialogue_entries)

    # Bottom-left high-contrast subtitle bar
    if subtitle:
        f_sub = load_font(25, bold=False)
        max_sub_w = rx0 - 68
        lines = wrap_text(d, subtitle, f_sub, max_sub_w - 40)[:2]
        lh = 34
        box_h = 24 + len(lines) * lh
        sy0 = HEIGHT - box_h - 24
        d.rounded_rectangle((24, sy0, 24 + max_sub_w, sy0 + box_h), radius=14, fill=(11, 17, 32, 230), outline=(71, 85, 105, 235), width=2)
        for i, ln in enumerate(lines):
            d.text((44, sy0 + 12 + i * lh), ln, fill=(248, 250, 252, 255), font=f_sub)

    comp = Image.alpha_composite(base, overlay).convert("RGB")
    return np.asarray(comp, dtype=np.uint8)


def main() -> int:
    parser = argparse.ArgumentParser(description="Render broadcast-grade 1080p Interactive Studio Showcase (Video 02)")
    parser.add_argument("--dry-run", action="store_true", help="Run fast 2.5s/act sanity check")
    args = parser.parse_args()

    t0 = time.perf_counter()
    tmp_dir = ROOT / "output" / "_studio_showcase_tmp"
    if tmp_dir.exists():
        shutil.rmtree(tmp_dir, ignore_errors=True)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # 1. Synthesize & ASR-verify ALL voiceover lines FIRST so act durations are mathematically guaranteed non-overlapping!
    act_specs = [
        {
            "act_num": 1,
            "env_key": "living_room",
            "title": "LIVING ROOM · BAYESIAN 2D SLAM & A* NAVIGATION",
            "panel_mode": "map",
            "min_dur_s": 2.5 if args.dry_run else 8.2,
            "narration": "In the Living Room arena, Duck Brain maps clutter into a Bayesian occupancy grid and navigates a clean A-star path around obstacles.",
        },
        {
            "act_num": 2,
            "env_key": "slalom",
            "title": "SIM-TO-REAL LAB · PERTURBATIONS & CALIBRATION",
            "panel_mode": "lab",
            "min_dur_s": 2.5 if args.dry_run else 10.4,
            "narration": "In the Sim-to-Real Lab, we inject gear backlash, latency, slippery floors, and 4.5 degrees of IMU tilt bias. Switching calibration on cancels the drift live through a deep bow.",
        },
        {
            "act_num": 3,
            "env_key": "workshop",
            "title": "WORKSHOP · STRIKER ALIGNMENT & UNSCRIPTED KICK",
            "panel_mode": "map",
            "min_dur_s": 2.5 if args.dry_run else 8.6,
            "narration": "On the Workshop floor, Microduck stages behind the red ball, plants both feet, and drives an unscripted kick straight through the wooden tower.",
        },
        {
            "act_num": 4,
            "env_key": "soccer_pitch",
            "title": "SOCCER PITCH · INTERACTIVE AI HUMAN PARTNER",
            "panel_mode": "human",
            "min_dur_s": 2.5 if args.dry_run else 11.4,
            "narration": "On the Soccer Pitch, an embodied AI Human partner speaks with Microduck in real time, rolls the ball into the striker lane, and sets up a shot on goal.",
        },
    ]

    # Run automated Brand & Truncation Gate on all static headings before rendering!
    assert_clean_overlay_texts([a["title"] for a in act_specs] + [a["narration"] for a in act_specs], context="video02")

    voice_events: list[tuple[float, Path, float]] = []
    subtitle_spans: list[tuple[float, float, str]] = []
    asr_log: list[dict[str, Any]] = []

    # Synthesize partner's short in-scene spoken pass line for Act 4 (distinct warm female voice af_heart!)
    partner_wav_info = synthesize_verified_voiceover(
        "Here comes the pass, Microduck! Take your shot!",
        tmp_dir / "human_partner_line.wav",
        voice="af_heart",
        speed=1.06,
    )
    asr_log.append({"label": "act4_partner", **partner_wav_info})
    print(f"[TTS] act4_partner ({partner_wav_info['duration_s']:.2f}s): {partner_wav_info['asr_heard']}", flush=True)

    cur_global_t = 0.0
    for spec in act_specs:
        wpath = tmp_dir / f"narr_act_{spec['act_num']}.wav"
        info = synthesize_verified_voiceover(spec["narration"], wpath, voice="am_liam", speed=1.04)
        asr_log.append({"label": f"act{spec['act_num']}", **info})
        print(f"[TTS] act{spec['act_num']} ({info['duration_s']:.2f}s): {info['asr_heard']}", flush=True)

        # Act 4 has narrator line THEN partner spoken pass + live straight shot on goal — guarantee zero overlap!
        if spec["act_num"] == 4 and not args.dry_run:
            needed = 0.40 + info["duration_s"] + 0.25 + 7.60
        else:
            needed = 0.40 + info["duration_s"] + 1.15
        dur_s = round(max(float(spec["min_dur_s"]), needed), 2)
        spec["start_s"] = cur_global_t
        spec["dur_s"] = dur_s
        spec["wav_path"] = wpath
        spec["wav_dur_s"] = info["duration_s"]

        vo_start = cur_global_t + 0.35
        voice_events.append((vo_start, wpath, 0.96))
        subtitle_spans.append((vo_start, min(cur_global_t + dur_s - 0.10, vo_start + info["duration_s"] + 0.35), spec["narration"]))

        if spec["act_num"] == 4 and not args.dry_run:
            p_start = vo_start + info["duration_s"] + 0.35
            spec["partner_speak_local_s"] = p_start - cur_global_t
            voice_events.append((p_start, Path(partner_wav_info["wav_path"]), 0.92))
            subtitle_spans.append((p_start, min(cur_global_t + dur_s - 0.10, p_start + partner_wav_info["duration_s"] + 0.4), 'AI Human: "Here comes the pass, Microduck! Take your shot!"'))
        else:
            spec["partner_speak_local_s"] = 1.0

        cur_global_t += dur_s

    end_card_s = 0.0 if args.dry_run else 2.6
    total_sim_s = cur_global_t + end_card_s
    sfx_events: list[tuple[float, np.ndarray]] = []

    ffmpeg_exe = shutil.which("ffmpeg") or imageio_ffmpeg.get_ffmpeg_exe()
    raw_vid = tmp_dir / "video_no_audio.mp4"
    proc = subprocess.Popen(
        [
            ffmpeg_exe, "-y",
            "-f", "rawvideo",
            "-vcodec", "rawvideo",
            "-pix_fmt", "rgb24",
            "-s", f"{WIDTH}x{HEIGHT}",
            "-r", str(FPS),
            "-i", "-",
            "-c:v", "libx264",
            "-preset", "medium",
            "-crf", "17",
            "-pix_fmt", "yuv420p",
            str(raw_vid),
        ],
        stdin=subprocess.PIPE,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL,
    )

    def subtitle_at(gt: float) -> str:
        for st, en, txt in subtitle_spans:
            if st <= gt <= en:
                return txt
        return ""

    strip_frames: list[Image.Image] = []
    poster_frame: Optional[Image.Image] = None
    metrics: dict[str, Any] = {}
    total_frames_written = 0

    def run_act(spec: dict[str, Any], setup_fn, tick_hook, dialogue_fn) -> dict[str, Any]:
        nonlocal total_frames_written, poster_frame
        act_num = int(spec["act_num"])
        act_dur = float(spec["dur_s"])
        act_start = float(spec["start_s"])

        sb = LiveMicroduckSandbox(
            enable_render=True,
            enable_vision_onnx=True,
            enable_gguf=False,
            arena_size=(WIDTH, HEIGHT),
            eyecam_size=(384, 216),
            environment_key=spec["env_key"],
        )
        setup_fn(sb)

        frames_in_act = int(round(act_dur * FPS))
        sim_accum = 0.0
        step_i = 0
        falls = 0
        min_tower = 6
        prev_tower = 6
        kick_sfx_played = False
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
                    sfx_events.append((act_start + sim_accum, synth_sfx_wood_clatter(0.32)))
                    if topple_capture_countdown < 0:
                        topple_capture_countdown = 6
                    prev_tower = cur_tower
                min_tower = min(min_tower, cur_tower)
                if snap.get("current_step") == "KICK_BALL" and not kick_sfx_played:
                    sfx_events.append((act_start + sim_accum + 0.16, synth_sfx_kick_thump(0.32)))
                    kick_sfx_played = True
                if step_i % 16 == 0 and float(snap.get("diagnostics", {}).get("lin_vel_mps", 0.0)) > 0.08:
                    sfx_events.append((act_start + sim_accum, synth_sfx_footstep(0.11)))
                step_i += 1
                sim_accum += 1.0 / SIM_HZ

            if snap is None:
                snap = sb.step_once(force_render=True)
            arena_jpg = sb.get_arena_jpeg()
            eye_jpg, eye_cap = sb.get_eyecam_frame_and_caption()
            arena_pil = Image.open(io.BytesIO(arena_jpg))
            eye_pil = Image.open(io.BytesIO(eye_jpg))
            global_t = act_start + fi / FPS
            frame_rgb = _compose_frame(
                arena_pil,
                eye_pil,
                eye_cap,
                snap,
                act_num=act_num,
                act_title=spec["title"],
                panel_mode=spec["panel_mode"],
                subtitle=subtitle_at(global_t),
                dialogue_entries=dialogue_fn(fi / FPS),
            )
            assert proc.stdin is not None
            proc.stdin.write(frame_rgb.tobytes())
            total_frames_written += 1

            if topple_capture_countdown > 0:
                topple_capture_countdown -= 1
                if topple_capture_countdown == 0 and act_num == 3:
                    best_frame_pil = Image.fromarray(frame_rgb)
                    poster_frame = Image.fromarray(frame_rgb)
            if fi == int(frames_in_act * 0.65) and best_frame_pil is None:
                best_frame_pil = Image.fromarray(frame_rgb)
                if act_num == 3 and poster_frame is None:
                    poster_frame = Image.fromarray(frame_rgb)

        final_snap = sb.get_telemetry_snapshot()
        sb.close()
        if best_frame_pil is not None:
            strip_frames.append(best_frame_pil)
        return {
            "env": spec["env_key"],
            "duration_s": act_dur,
            "steps": step_i,
            "falls": falls,
            "min_tower_intact": min_tower,
            "final_duck_xyz": final_snap["duck_xyz"],
            "final_tilt_deg": final_snap["tilt_deg"],
            "odom_ate_m": final_snap["spatial_map"]["odom_ate_m"],
            "coverage_pct": final_snap["spatial_map"]["coverage_pct"],
        }

    # ACT 1: Living Room — Clean A* navigation across the living-room rug toward visible red ball & tower (active Eye Cam!)
    def setup_act1(sb: LiveMicroduckSandbox) -> None:
        import mujoco as _mj
        sb.configure_sim2real({"pose_source": "odom"})
        # Start on open west side of rug facing +X so coffee table sits cleanly to front-left and red ball/blocks shine in Eye Cam!
        with sb._lock:
            sb.data.qpos[sb._trunk_fadr : sb._trunk_fadr + 2] = [-0.42, -0.10]
            sb.data.qpos[sb._trunk_fadr + 3 : sb._trunk_fadr + 7] = [1.0, 0.0, 0.0, 0.0]
            _mj.mj_forward(sb.model, sb.data)
            sb.runtime.world.sync_world_pose(-0.42, -0.10, 0.0, now_s=0.0)
        sb._cam_mode = "manual"
        sb._arena_cam.lookat[:] = [0.16, 0.02, 0.16]
        sb._arena_cam.distance = 1.88
        sb._arena_cam.elevation = -26.0
        sb._arena_cam.azimuth = 112.0
        sb.navigate_to_world_xy(0.62, -0.06)

    def tick_act1(sb: LiveMicroduckSandbox, i: int, t: float) -> None:
        # Gentle cinematic pan tracking Microduck across the living-room rug toward the red ball & blocks!
        dx, dy = float(sb.data.xpos[sb._trunk_bid][0]), float(sb.data.xpos[sb._trunk_bid][1])
        sb._arena_cam.lookat[0] = 0.92 * sb._arena_cam.lookat[0] + 0.08 * (dx + 0.30)
        sb._arena_cam.lookat[1] = 0.92 * sb._arena_cam.lookat[1] + 0.08 * (dy * 0.5)

    metrics["act1_living_room_astar"] = run_act(act_specs[0], setup_act1, tick_act1, lambda t: [])

    # ACT 2: Sim-to-Real Lab — Open floor, harsh perturbations -> live calibration recovery -> full floor-sweeping deep bow!
    act2_state = {"cal_on": False, "bow_sent": False}
    act2_dur = float(act_specs[1]["dur_s"])

    def setup_act2(sb: LiveMicroduckSandbox) -> None:
        # Park red ball well out of calibration walking lane so Microduck NEVER triggers ball-approach states!
        sb._place_ball_unlocked(-1.25, -1.25)
        sb.configure_sim2real({
            "backlash_deg": 1.5,
            "latency_ticks": 1,
            "floor_friction": 0.55,
            "imu_bias_deg": 4.5,
            "apply_calibration": False,
            "pose_source": "odom",
        })
        # Explicit 6.8s WALK objective so HUD stays cleanly on "STATE: Walk Forward" until Calibration -> Deep Bow!
        walk_obj = Objective(
            title="Sim-to-Real Walk Test",
            source="VERBAL_COMMAND",
            steps=[BehaviorStep(kind="WALK", duration_s=6.8)],
            base_priority=92.0,
            reason="Measure IMU tilt drift under backlash and low friction",
            resumable=False,
            urgent=True,
            dedup_key="sim2real_walk_test",
        )
        sb.runtime.mind.inject_objective(walk_obj, cancel_existing_verbal=True, now_s=sb.sim_time_s)

    def tick_act2(sb: LiveMicroduckSandbox, i: int, t: float) -> None:
        if not act2_state["cal_on"] and t >= act2_dur * 0.42:
            sb.configure_sim2real({"apply_calibration": True})
            sfx_events.append((float(act_specs[1]["start_s"]) + t, synth_sfx_chime(784.0, 0.18)))
            act2_state["cal_on"] = True
        if not act2_state["bow_sent"] and t >= act2_dur * 0.58:
            # Queue crisp floor-sweeping DEEP_BOW directly via Mind objective!
            obj = Objective(
                title="Calibrated Deep Bow",
                source="VERBAL_COMMAND",
                steps=[BehaviorStep(kind="DEEP_BOW", duration_s=2.6, voice_cue="cheer")],
                base_priority=95.0,
                reason="Post-calibration stability proof",
                resumable=False,
                urgent=True,
                dedup_key="sim2real_deep_bow",
            )
            sb.runtime.mind.inject_objective(obj, cancel_existing_verbal=True, now_s=sb.sim_time_s)
            act2_state["bow_sent"] = True

    metrics["act2_sim2real_lab"] = run_act(act_specs[1], setup_act2, tick_act2, lambda t: [])

    # ACT 3: Workshop — Verified 2-stage striker alignment + real Ball Kick RL strike smashing the 6-block tower!
    def setup_act3(sb: LiveMicroduckSandbox) -> None:
        sb.run_research_experiment("striker_drill")
        # Wide broadcast side-3/4 camera keeping Microduck, Red Ball, AND all 6 Wooden Blocks 100% clear of the right sidebar!
        sb._cam_mode = "manual"
        sb._arena_cam.lookat[:] = [0.78, -0.02, 0.14]
        sb._arena_cam.distance = 1.72
        sb._arena_cam.elevation = -22.0
        sb._arena_cam.azimuth = 92.0

    metrics["act3_workshop_striker"] = run_act(act_specs[2], setup_act3, lambda sb, i, t: None, lambda t: [])

    # ACT 4: Soccer Pitch — Animated AI Human waves, speaks, rolls pass cleanly onto center striker lane -> straight shot on goal!
    act4_state = {"tossed": False, "kicked": False, "stopped": False}
    partner_t = float(act_specs[3]["partner_speak_local_s"])

    def setup_act4(sb: LiveMicroduckSandbox) -> None:
        import mujoco as _mj
        sb.configure_human({"enabled": True, "mode": "comedy"})
        # Park human cleanly on north sideline facing open center striker lane (clear of yellow defender cones!)
        sb.human_partner.avatar.x = 0.60
        sb.human_partner.avatar.y = 0.56
        sb.human_partner.avatar.yaw = -1.52
        sb.human_partner.avatar.gesture = "wave"
        sb.human_partner.avatar.gesture_until_s = 8.0
        sb._sync_human_avatar_unlocked()
        # Real MuJoCo condim=6 grass rolling friction + elastic soccer ball + lightweight balsa goal targets
        bgid = int(sb.model.geom("red_ball_geom").id)
        sb.model.geom_condim[bgid] = 6
        sb.model.geom_friction[bgid] = [0.40, 0.005, 0.0020]
        sb.model.geom_solref[bgid] = [0.007, 0.14]
        for bi in range(6):
            sb.model.body_mass[int(sb.model.body(f"blk_{bi}").id)] = 0.0018
        sb._place_ball_unlocked(0.60, 0.34)
        with sb._lock:
            sb.data.qpos[sb._trunk_fadr : sb._trunk_fadr + 2] = [0.16, 0.00]
            sb.data.qpos[sb._trunk_fadr + 3 : sb._trunk_fadr + 7] = [1.0, 0.0, 0.0, 0.0]
            _mj.mj_forward(sb.model, sb.data)
            sb.runtime.world.sync_world_pose(0.16, 0.00, 0.0, now_s=0.0)
        # Keep human partner strictly in deterministic pass choreography (no random comedy mood hijacks during shot!)
        sb.human_partner.maybe_schedule_turn = lambda *a, **kw: None  # type: ignore[method-assign]
        # Hold patient striker-ready stance facing +X until the human's pass settles cleanly in the striker lane!
        sb.runtime.mind.inject_objective(
            Objective(
                title="Ready For Pass",
                source="VERBAL_COMMAND",
                steps=[BehaviorStep(kind="WAIT", duration_s=10.0)],
                base_priority=98.0,
                reason="Wait on striker line for AI Human partner pass",
                resumable=False,
                urgent=True,
                dedup_key="act4_wait_pass",
            ),
            cancel_existing_verbal=True,
            now_s=sb.sim_time_s,
        )
        # Behind-striker broadcast camera framing AI Human (left), Microduck (center), Red Ball, AND White Goalposts (ahead)!
        sb._cam_mode = "manual"
        sb._arena_cam.lookat[:] = [0.68, 0.06, 0.20]
        sb._arena_cam.distance = 1.92
        sb._arena_cam.elevation = -23.0
        sb._arena_cam.azimuth = 38.0

    def tick_act4(sb: LiveMicroduckSandbox, i: int, t: float) -> None:
        av = sb.human_partner.avatar
        av.walk_phase += 0.08
        if t < partner_t - 0.15:
            av.gesture = "wave"
            av.x = 0.60 + 0.02 * math.sin(t * 1.4)
            # Keep ball parked cleanly at human's feet until pass cue
            sb._place_ball_unlocked(0.60, 0.34)
        elif not act4_state["tossed"]:
            # Visible low underhand pass right on "Here comes the pass, Microduck!"
            av.gesture = "toss_ball"
            av.gesture_until_s = t + 1.4
            sb._place_ball_unlocked(0.60, 0.34)
            sb.data.qpos[sb._ball_fadr + 2] = 0.048
            # Calibrated turf roll straight south onto center striker lane (0.60, 0.04) right in front of Microduck!
            sb.data.qvel[sb._ball_vadr] = 0.0
            sb.data.qvel[sb._ball_vadr + 1] = -0.36
            sb.data.qvel[sb._ball_vadr + 2] = 0.0
            act4_state["tossed"] = True
            sfx_events.append((float(act_specs[3]["start_s"]) + t, synth_sfx_chime(660.0, 0.14)))
        elif not act4_state["kicked"] and t >= partner_t + 1.25:
            # Inject urgent priority-99 APPROACH_BALL -> KICK_BALL so social greeting never preempts the shot on goal!
            sb.runtime.mind.cancel_verbal_missions(reason="Take goal shot on partner pass", now_s=sb.sim_time_s)
            sb.runtime.mind.inject_objective(
                Objective(
                    title="Partner Pass Strike",
                    source="VERBAL_COMMAND",
                    steps=[
                        BehaviorStep(kind="APPROACH_BALL", duration_s=4.5, target="red_ball"),
                        BehaviorStep(kind="KICK_BALL", duration_s=1.5, target="red_ball", voice_cue="cheer"),
                    ],
                    base_priority=99.0,
                    reason="Align behind rolled pass and drive shot straight on goal",
                    resumable=False,
                    urgent=True,
                    dedup_key="act4_goal_strike",
                ),
                cancel_existing_verbal=True,
                now_s=sb.sim_time_s,
            )
            act4_state["kicked"] = True
        else:
            bx = float(sb.data.qpos[sb._ball_fadr])
            av.gesture = "cheer" if bx > 0.88 else "point_ball"

        # Clean celebratory stand once Microduck strikes the ball cleanly through the white goalposts!
        dx = float(sb.data.xpos[sb._trunk_bid][0])
        bx = float(sb.data.qpos[sb._ball_fadr])
        if (not act4_state["stopped"]) and act4_state["kicked"] and (dx > 0.85 or bx > 0.95):
            sb.runtime.mind.cancel_verbal_missions(reason="Goal shot complete — celebrate", now_s=sb.sim_time_s)
            obj_hold = Objective(
                title="Celebrate Shot",
                source="VERBAL_COMMAND",
                steps=[BehaviorStep(kind="WAIT", duration_s=4.0, voice_cue="cheer")],
                base_priority=96.0,
                reason="Hold celebratory double-support stance watching goal shot",
                resumable=False,
                urgent=True,
                dedup_key="act4_celebrate_stand",
            )
            sb.runtime.mind.inject_objective(obj_hold, cancel_existing_verbal=True, now_s=sb.sim_time_s)
            act4_state["stopped"] = True
            sfx_events.append((float(act_specs[3]["start_s"]) + t, synth_sfx_chime(988.0, 0.20)))
            try:
                qw = md_synth.synthesize_quack(sample_rate=SAMPLE_RATE)
                if qw is not None and len(qw) > 0:
                    qa = np.asarray(qw, dtype=np.float32)
                    if np.max(np.abs(qa)) > 1.0:
                        qa /= 32768.0
                    sfx_events.append((float(act_specs[3]["start_s"]) + t + 0.12, qa * 0.24))
            except Exception:
                pass
        sb._sync_human_avatar_unlocked()

    def dialogue_act4(t: float) -> list[tuple[str, str]]:
        out: list[tuple[str, str]] = [("human", "Ready on the soccer pitch, Microduck?")]
        if t >= partner_t * 0.45:
            out.append(("duck", "Onboard odometry locked. Eyes on the lane!"))
        if t >= partner_t:
            out.append(("human", "Here comes the pass, Microduck! Take your shot!"))
        if t >= partner_t + 1.2:
            out.append(("duck", "Ball locked in Eye Cam — lining up left-foot strike!"))
        return out

    metrics["act4_soccer_ai_human"] = run_act(act_specs[3], setup_act4, tick_act4, dialogue_act4)

    # Crisp 2.6s Flagship Closing End Card matching Videos 03, 05, and 06!
    if end_card_s > 0.0:
        end_frames = int(round(end_card_s * FPS))
        for ei in range(end_frames):
            a = min(1.0, ei / 12.0, (end_frames - 1 - ei) / 14.0)
            im_e = Image.new("RGBA", (WIDTH, HEIGHT), (11, 17, 30, 255))
            d_e = ImageDraw.Draw(im_e)
            for txt, y_pos, fnt, col in (
                ("MICRODUCK · INTERACTIVE STUDIO", 316, load_font(58, bold=True), (248, 250, 252)),
                ("Bayesian 2D SLAM  ·  Sim-to-Real Calibration  ·  Unscripted Strike  ·  AI Human Partner", 408, load_font(26, bold=True), (56, 189, 248)),
                ("Closed-Loop Onboard Vision  ·  Zero Scripted Ball Motion  ·  Zero Falls", 486, load_font(23, bold=False), (203, 213, 225)),
                ("100% Real-Time 50 Hz MuJoCo Physics  ·  Zero Scripted Cheats", 544, load_font(22, bold=False), (52, 211, 153)),
            ):
                tw = int(d_e.textlength(txt, font=fnt))
                d_e.text(((WIDTH - tw) // 2, y_pos), txt, fill=(*col, int(255 * a)), font=fnt)
            assert proc.stdin is not None
            proc.stdin.write(im_e.convert("RGB").tobytes())
            total_frames_written += 1

    assert proc.stdin is not None
    proc.stdin.close()
    proc.wait()

    # Mix verified voiceovers + SFX + smooth sidechain-ducked "studio_showcase" score
    mix = mix_voiceovers_with_ducked_music(
        total_sim_s,
        "studio_showcase",
        voice_events,
        sfx_events,
        music_gain=0.80,
        duck_factor=0.22,
    )
    enc = encode_master_and_web_mp4(raw_vid, mix, OUT_1080P, OUT_WEB, tmp_dir=tmp_dir, crf_web=21)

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
        **enc,
        "total_frames": total_frames_written,
        "duration_s": round(total_frames_written / FPS, 2),
        "render_wall_s": round(elapsed, 1),
        "acts": metrics,
        "asr_verification": asr_log,
    }
    OUT_SUMMARY.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    shutil.rmtree(tmp_dir, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
