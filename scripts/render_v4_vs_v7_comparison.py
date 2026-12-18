"""Render a side-by-side 50 Hz BAM M6 MuJoCo physics proof video & keyframe strip:
Universal DuckMotion v4_pi_fast (left) vs Universal DuckMotion v7_pi_fast (right).

Both policies execute the EXACT same held-out clips from the same initial state under
identical ±1.0 deg XL330 gear backlash, friction DR, and mid-clip 0.15 m/s lateral push,
with live telemetry overlays (net displacement, foot clearance mm, swing F1, joint RMSE).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path
import sys
from typing import Any

import imageio.v2 as imageio
import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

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


def _load_font(size: int) -> Any:
    for cand in (
        "C:/Windows/Fonts/consola.ttf",
        "C:/Windows/Fonts/segoeui.ttf",
        "/usr/share/fonts/truetype/dejavu/DejaVuSansMono.ttf",
    ):
        if Path(cand).is_file():
            try:
                return ImageFont.truetype(cand, size=size)
            except Exception:
                pass
    return ImageFont.load_default()


def _make_side_camera(lookat_xyz: np.ndarray, *, dist: float = 0.72, elev: float = -16.0, azim: float = 128.0) -> mujoco.MjvCamera:
    cam = mujoco.MjvCamera()
    mujoco.mjv_defaultCamera(cam)
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [float(lookat_xyz[0]), float(lookat_xyz[1]), 0.11]
    cam.distance = float(dist)
    cam.elevation = float(elev)
    cam.azimuth = float(azim)
    return cam


def _rollout_clip_frames(
    onnx_path: Path,
    clip: Any,
    *,
    max_frames: int = 160,
    seed: int = 101,
    width: int = 960,
    height: int = 960,
    backlash_deg: float = 1.0,
    push_mps: float = 0.15,
) -> tuple[list[np.ndarray], list[dict[str, Any]], dict[str, Any]]:
    dr = DomainRandomizationConfig(
        friction_scale=0.95,
        backlash_deg=backlash_deg,
        latency_ticks=1,
        sensor_noise_scale=0.35,
    )
    plant = MicroduckPlant(robot_variant="mouth_v1", dr_config=dr, seed=seed)
    player = UniversalDuckMotionPlayer(onnx_path)
    frames: list[np.ndarray] = []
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
            sim_xy = gt["pos_xyz"][:2]
            net_disp = float(np.linalg.norm(sim_xy - p0))
            lz = float(plant.data.site_xpos[lf_sid, 2]) if lf_sid >= 0 else 0.0
            rz = float(plant.data.site_xpos[rf_sid, 2]) if rf_sid >= 0 else 0.0
            sim_fz.append([lz, rz])
            ref_fz.append(clip.foot_z_ref[cf].tolist())
            sim_c.append([1.0 if lz < STANCE_Z_THRESH_M else 0.0, 1.0 if rz < STANCE_Z_THRESH_M else 0.0])
            if clip.foot_contact_ref is not None:
                ref_c.append(clip.foot_contact_ref[cf].tolist())
            else:
                ref_c.append([1.0 if clip.foot_z_ref[cf, 0] < STANCE_Z_THRESH_M else 0.0, 1.0 if clip.foot_z_ref[cf, 1] < STANCE_Z_THRESH_M else 0.0])
            sim_q14 = np.concatenate([sensor.qpos[:9], sensor.qpos[10:15]])
            sim_qs.append(sim_q14)
            ref_qs.append(clip.qpos[cf, 7:21])

            # Fixed wide origin camera (dist=1.08) keeps 0.35 m travel 100% framed while making displacement unmistakable!
            cam = _make_side_camera(np.array([0.08, 0.0, 0.11]), dist=1.08, elev=-20.0, azim=132.0)
            rgb = plant.render_camera(cam, width=width, height=height)
            frames.append(rgb)
            per_tick.append({
                "tick": f,
                "net_disp_m": net_disp,
                "max_fz_mm": max(lz, rz) * 1000.0,
                "ref_fz_mm": float(max(clip.foot_z_ref[cf, 0], clip.foot_z_ref[cf, 1])) * 1000.0,
                "pushed": f == push_tick,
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
    }
    return frames, per_tick, summary


def render_comparison(
    v4_onnx: Path,
    v7_onnx: Path,
    bank_npz: Path,
    out_mp4: Path,
    out_strip_png: Path,
    clip_ids: list[str],
    *,
    max_frames_per_clip: int = 160,
) -> dict[str, Any]:
    bank = MotionBankIndex(bank_npz)
    font_h = _load_font(22)
    font_m = _load_font(21)
    font_s = _load_font(20)
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    out_strip_png.parent.mkdir(parents=True, exist_ok=True)

    writer = imageio.get_writer(
        str(out_mp4),
        fps=50,
        codec="libx264",
        quality=8,
        macro_block_size=8,
        output_params=["-movflags", "+faststart", "-pix_fmt", "yuv420p"],
    )
    strip_panels: list[Image.Image] = []
    report: list[dict[str, Any]] = []
    try:
        for cid in clip_ids:
            clip = bank.get_clip(cid)
            f_v4, t_v4, s_v4 = _rollout_clip_frames(v4_onnx, clip, max_frames=max_frames_per_clip, width=960, height=960)
            f_v7, t_v7, s_v7 = _rollout_clip_frames(v7_onnx, clip, max_frames=max_frames_per_clip, width=960, height=960)
            n = min(len(f_v4), len(f_v7))
            report.append({"clip_id": cid, "v4": s_v4, "v7": s_v7})

            # Pick peak mid-swing frame for locomotion clips (or peak expressive pose at 60%) for the keyframe strip!
            win_lo, win_hi = int(0.25 * n), max(int(0.25 * n) + 1, int(0.82 * n))
            if s_v7["ref_lift_mm"] >= 16.0:
                best_strip_i = max(range(win_lo, win_hi), key=lambda k: t_v7[k]["max_fz_mm"])
            else:
                best_strip_i = int(0.60 * n)

            for i in range(n):
                canvas = Image.new("RGB", (1920, 1080), (14, 18, 26))
                canvas.paste(Image.fromarray(f_v4[i]), (0, 124))
                canvas.paste(Image.fromarray(f_v7[i]), (960, 124))
                draw = ImageDraw.Draw(canvas)
                # Full-width top banner ABOVE the vertical divider so center line never intersects header text!
                draw.rectangle([(0, 0), (1920, 42)], fill=(12, 17, 28))
                draw.rectangle([(0, 42), (1920, 124)], fill=(18, 25, 38))
                draw.line([(0, 42), (1920, 42)], fill=(56, 72, 98), width=2)
                draw.line([(960, 42), (960, 1080)], fill=(56, 72, 98), width=3)

                z_v4_mm = max(0.0, float(t_v4[i]["max_fz_mm"]))
                z_v7_mm = max(0.0, float(t_v7[i]["max_fz_mm"]))
                draw.text(
                    (24, 10),
                    f"CLIP: {cid}  |  50 Hz BAM M6 + 1.0 deg Total (+/-0.5 deg) Backlash + 0.15 m/s Lateral Push",
                    fill=(241, 245, 249),
                    font=font_m,
                )
                draw.text(
                    (24, 52),
                    f"v4_pi_fast (124-D)   net={t_v4[i]['net_disp_m']:.3f}m   z={z_v4_mm:4.1f}mm   swF1={s_v4['swing_f1']:.2f}",
                    fill=(251, 191, 106),
                    font=font_h,
                )
                draw.text(
                    (984, 52),
                    f"v7_pi_fast (330-D)   net={t_v7[i]['net_disp_m']:.3f}m   z={z_v7_mm:4.1f}mm   swF1={s_v7['swing_f1']:.2f}",
                    fill=(110, 231, 183),
                    font=font_h,
                )
                draw.text(
                    (24, 88),
                    f"Final: net={s_v4['net_disp_m']:.3f}m | lift={s_v4['sim_lift_mm']:.1f}/{s_v4['ref_lift_mm']:.1f}mm | RMSE={s_v4['rmse_deg']:.1f} deg",
                    fill=(226, 232, 240),
                    font=font_s,
                )
                draw.text(
                    (984, 88),
                    f"Final: net={s_v7['net_disp_m']:.3f}m | lift={s_v7['sim_lift_mm']:.1f}/{s_v7['ref_lift_mm']:.1f}mm | RMSE={s_v7['rmse_deg']:.1f} deg",
                    fill=(209, 250, 229),
                    font=font_s,
                )
                writer.append_data(np.asarray(canvas))
                if i == best_strip_i:
                    strip_panels.append(canvas.resize((1280, 720), Image.LANCZOS))
    finally:
        writer.close()

    if strip_panels:
        strip = Image.new("RGB", (1280, 720 * len(strip_panels)), (14, 18, 26))
        for idx, panel in enumerate(strip_panels):
            strip.paste(panel, (0, idx * 720))
        strip.save(out_strip_png)
    return {"out_mp4": str(out_mp4), "out_strip_png": str(out_strip_png), "clips": report}


def main() -> int:
    parser = argparse.ArgumentParser(description="Render side-by-side v4 vs v7 MuJoCo proof video")
    parser.add_argument("--v4", type=Path, default=DEFAULT_UNIVERSAL_V4_PI_ONNX)
    parser.add_argument("--v7", type=Path, default=DEFAULT_UNIVERSAL_V7_PI_ONNX)
    parser.add_argument(
        "--bank",
        type=Path,
        default=ROOT / "models/universal_duckmotion/v7_pi_fast/universal_mocap_5k_held_out_v7_filtered.npz",
    )
    parser.add_argument("--out-mp4", type=Path, default=ROOT / "output/v4_vs_v7_breakthrough_1080p.mp4")
    parser.add_argument("--out-strip", type=Path, default=ROOT / "output/v4_vs_v7_breakthrough_strip.png")
    parser.add_argument(
        "--clips",
        type=str,
        default="bn_dataset-1_walk-left_tired_001,lafan_aiming2_subject5_p10,bn_dataset-1_walk-back_tired_001,bn_dataset-1_bow_tired_001",
    )
    args = parser.parse_args()
    res = render_comparison(
        args.v4, args.v7, args.bank, args.out_mp4, args.out_strip, [c.strip() for c in args.clips.split(",") if c.strip()]
    )
    print(res)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
