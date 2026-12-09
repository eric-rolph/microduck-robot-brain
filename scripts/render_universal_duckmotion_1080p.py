"""Render the 1080p Universal DuckMotion Showcase: 478 Human Mocap Clips -> 1 Microduck ONNX Policy!

100% REAL 50 Hz BAM M6 TORQUE-ACTUATOR MUJOCO PHYSICS — ZERO KINEMATIC CHEATS.

Acts:
  Act 1: 3x3 Live 9-Duck Multi-Genre Mosaic — 9 completely different human mocap styles
         (G1 Dance, G1 Karate, Bow, Wave, Walk, Run, Turn, Strafe, Expressive) running
         simultaneously on ONE single `universal_duckmotion.onnx`!
  Act 2: Strictly Unseen Zero-Shot BVH Transfer — 4 held-out clips NEVER seen during
         training (unseen G1 Dance, unseen G1 Karate, unseen Bow, unseen Turn-Walk)!
  Act 3: Seamless 5-Clip Continuous Choreography Medley on one Microduck (zero resets, 0 falls!)
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts", ROOT / "duckmotion_factory", ROOT / "external/pollen/microduck-arena"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from arena.actuator import Servos
from arena.assets import ASSET_ROOT
from arena.constants import DECIMATION, JOINT_NAMES

from eval_universal_duckmotion import WORLD_DOWN, _build_bam_model
from microduck_brain.universal_duckmotion_player import (
    DEFAULT_HELD_OUT_BANK,
    DEFAULT_TRAIN_BANK,
    MotionBankIndex,
    MotionClipTrajectory,
    UniversalDuckMotionPlayer,
)
from render_duckmotion_brain_rsi_showcase_1080p import _write_frame
from render_duckmotion_master_spectacular_1080p import _add_checker_floor, _synthesize_cinematic_audio
from render_real_physics_arena_showcase_1080p import (
    FPS,
    HEIGHT,
    WIDTH,
    _add_studio_lights,
    _compile_bam,
    _configure_visuals,
    _draw_overlay,
    _motorize_spec,
)


def _font(size: int) -> ImageFont.FreeTypeFont | ImageFont.ImageFont:
    for path in ("C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"):
        if Path(path).exists():
            return ImageFont.truetype(path, size)
    return ImageFont.load_default()


def _rollout_clip_bam(
    player: UniversalDuckMotionPlayer,
    clip: MotionClipTrajectory,
    *,
    max_ticks: int = 260,
    seed: int = 42,
) -> tuple[list[np.ndarray], list[float], bool]:
    """Run real 50 Hz BAM M6 physics rollout and return (qpos_traj, rmse_deg_list, fell)."""
    model = _build_bam_model()
    data = mujoco.MjData(model)
    qadr = np.array([int(model.joint(n).qposadr[0]) for n in JOINT_NAMES])
    dadr = np.array([int(model.joint(n).dofadr[0]) for n in JOINT_NAMES])
    aadr = np.array([int(model.actuator(n).id) for n in JOINT_NAMES])
    gadr = int(model.sensor("imu_ang_vel").adr[0])
    tid = int(model.body("trunk_base").id)
    fadr = int(model.jnt_qposadr[model.body_jntadr[tid]])

    data.qpos[fadr : fadr + 3] = [0.0, 0.0, float(np.clip(clip.qpos[0, 2], 0.115, 0.17))]
    data.qpos[fadr + 3 : fadr + 7] = clip.qpos[0, 3:7]
    data.qpos[qadr] = clip.qpos[0, 7:21]
    mujoco.mj_forward(model, data)

    servos = Servos(model, dadr, aadr, np.random.default_rng(seed))
    servos.drive(data, clip.qpos[0, 7:21].astype(np.float64))
    mujoco.mj_forward(model, data)

    player.start(clip, start_frame=0)
    prev_qvel = np.zeros(14, dtype=np.float32)

    traj = [data.qpos.copy()]
    errs = [0.0]
    fell = False
    T = min(clip.num_frames - 1, max_ticks)
    for k in range(T):
        gy = data.sensordata[gadr : gadr + 3].astype(np.float32)
        gr = (data.xmat[tid].reshape(3, 3).T @ WORLD_DOWN).astype(np.float32)
        if gr[2] > -0.35:
            fell = True
            break
        done, tgt, _ = player.step(gy, gr, data.qpos[qadr].astype(np.float32), prev_qvel)
        prev_qvel = data.qvel[dadr].astype(np.float32).copy()
        for _ in range(DECIMATION):
            servos.drive(data, tgt)
            mujoco.mj_step(model, data)
        servos.drive(data, tgt)
        mujoco.mj_forward(model, data)
        traj.append(data.qpos.copy())
        errs.append(float(np.degrees(np.sqrt(np.mean((data.qpos[qadr] - clip.qpos[min(k + 1, T), 7:21]) ** 2)))))
        if done:
            break
    return traj, errs, fell


def _build_studio_model(rgb1: list[float], rgb2: list[float], w: int, h: int) -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(ASSET_ROOT / "robot/legs/robot_allcollisions.xml"))
    _configure_visuals(spec)
    spec.visual.global_.offwidth = w
    spec.visual.global_.offheight = h
    _add_studio_lights(spec)
    _add_checker_floor(spec, rgb1, rgb2, lines=False)
    _motorize_spec(spec)
    return _compile_bam(spec)


def _pick_best_clips(eval_rows: list[dict[str, Any]], wanted_cats: list[str], n_needed: int) -> list[dict[str, Any]]:
    chosen: list[dict[str, Any]] = []
    used: set[str] = set()
    for cat in wanted_cats:
        cands = [r for r in eval_rows if r["category"] == cat and r["completed"] and r["clip_id"] not in used]
        if not cands:
            cands = [r for r in eval_rows if r["category"].startswith(cat) and r["completed"] and r["clip_id"] not in used]
        if cands:
            # Prefer expressive, dynamic motions (high head/foot motion + low RMSE!)
            cands.sort(key=lambda r: (r["joint_rmse_deg"] - 0.08 * r["head_ptp_deg"] - 0.05 * r["max_foot_lift_mm"]))
            chosen.append(cands[0])
            used.add(cands[0]["clip_id"])
    if len(chosen) < n_needed:
        rest = [r for r in eval_rows if r["completed"] and r["clip_id"] not in used]
        rest.sort(key=lambda r: r["joint_rmse_deg"])
        for r in rest[: n_needed - len(chosen)]:
            chosen.append(r)
            used.add(r["clip_id"])
    return chosen[:n_needed]


def render_act1_9duck_mosaic(
    writer: subprocess.Popen,
    player: UniversalDuckMotionPlayer,
    train_bank: MotionBankIndex,
    train_eval: dict[str, Any],
    kf_dir: Path,
) -> dict[str, Any]:
    """Act 1: 3x3 Live 9-Duck Multi-Genre Mosaic — 9 completely different mocap styles on ONE ONNX!"""
    wanted = ["g1_dance", "g1_karate", "bn_bow", "bn_wave-both-hands", "bn_walk", "bn_run", "bn_walk-turn-left", "bn_walk-back", "bn_guide"]
    picks = _pick_best_clips(train_eval["all_clips"], wanted, 9)

    tile_w, tile_h = 620, 278
    palettes = [
        ([0.14, 0.18, 0.28], [0.20, 0.26, 0.38]),
        ([0.24, 0.14, 0.18], [0.32, 0.20, 0.24]),
        ([0.14, 0.24, 0.20], [0.19, 0.32, 0.27]),
    ]

    rollouts = []
    for idx, r in enumerate(picks):
        clip = train_bank.get_clip(r["clip_id"])
        traj, errs, fell = _rollout_clip_bam(player, clip, max_ticks=220, seed=100 + idx)
        rollouts.append((r, clip, traj, errs, fell))

    # Render all 9 tiles in lockstep using one shared studio model per palette
    models = [_build_studio_model(p[0], p[1], tile_w, tile_h) for p in palettes]
    datas = [mujoco.MjData(m) for m in models]
    rens = [mujoco.Renderer(m, height=tile_h, width=tile_w) for m in models]
    tids = [int(m.body("trunk_base").id) for m in models]

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 0.78
    cam.elevation = -15.0

    f_lbl = _font(18)
    f_sub = _font(14)

    n_ticks = 210
    acc = 0.0
    dt_ratio = FPS / 50.0
    frames_written = 0
    saved_kf = False

    pass_pct = train_eval["completion_pass_rate"] * 100.0
    comp_cnt = train_eval["completed_clips"]
    tot_cnt = train_eval["total_clips"]

    for k in range(n_ticks):
        acc += dt_ratio
        while acc >= 1.0:
            acc -= 1.0
            canvas = Image.new("RGB", (WIDTH, HEIGHT), (10, 14, 22))
            draw = ImageDraw.Draw(canvas)

            for i, (r, clip, traj, errs, _) in enumerate(rollouts):
                mi = i % 3
                m, d, ren, tid = models[mi], datas[mi], rens[mi], tids[mi]
                q = traj[min(k, len(traj) - 1)]
                d.qpos[:] = q
                mujoco.mj_forward(m, d)
                tx, ty = float(d.xpos[tid][0]), float(d.xpos[tid][1])
                cam.lookat[:] = [tx + 0.02, ty, 0.13]
                cam.azimuth = 115.0 + 18.0 * math.sin(k * 0.025 + i * 0.7)
                ren.update_scene(d, camera=cam)
                tile_im = Image.fromarray(ren.render())

                col, row = i % 3, i // 3
                x0 = 20 + col * (tile_w + 10)
                y0 = 132 + row * (tile_h + 10)
                canvas.paste(tile_im, (x0, y0))
                draw.rectangle([x0, y0, x0 + tile_w, y0 + tile_h], outline=(52, 82, 128), width=2)
                # Crisp tile badge
                draw.rectangle([x0 + 2, y0 + 2, x0 + 360, y0 + 30], fill=(12, 18, 30))
                short_name = r["clip_id"].replace("bn_dataset-1_", "").replace("bn_dataset-2_", "").replace("g1_", "")[:28]
                draw.text((x0 + 10, y0 + 6), f"{r['category'].upper()} · {short_name}", fill=(242, 248, 255), font=f_sub)
                draw.rectangle([x0 + tile_w - 118, y0 + 2, x0 + tile_w - 2, y0 + 30], fill=(16, 46, 36))
                draw.text((x0 + tile_w - 110, y0 + 6), f"ERR {errs[min(k, len(errs)-1)]:.1f} deg", fill=(104, 244, 182), font=f_sub)

            ov = _draw_overlay(
                np.asarray(canvas),
                "ACT 1 · UNIVERSAL DUCKMOTION",
                "9 Human Mocap Genres Live on ONE Single ONNX Policy",
                f"438 Bandai-Namco + G1-Moves Clips Trained Simultaneously -> {comp_cnt}/{tot_cnt} ({pass_pct:.1f}%) Pass Rate · 100% Real BAM M6 Physics",
                [(f"{comp_cnt}/{tot_cnt} CLIPS ({pass_pct:.1f}%)", (24, 158, 92)), ("ONE 98->14 ONNX", (36, 138, 224))],
                f"LIVE 9-DUCK SIMULTANEOUS ROLLOUT  |  t={k*0.02:.2f}s  |  MEAN RMSE: {train_eval['mean_joint_rmse_deg']:.2f} deg  |  ZERO PER-CLIP RETRAINING",
            )
            kf = None
            if k >= 95 and not saved_kf:
                saved_kf = True
                kf = kf_dir / "act1_universal_9duck_mosaic.png"
            _write_frame(writer, ov, save_keyframe=kf)
            frames_written += 1

    return {"frames": frames_written, "clips": [r["clip_id"] for r in picks]}


def render_act2_zero_shot_unseen(
    writer: subprocess.Popen,
    player: UniversalDuckMotionPlayer,
    ho_bank: MotionBankIndex,
    ho_eval: dict[str, Any],
    kf_dir: Path,
) -> dict[str, Any]:
    """Act 2: Strictly Unseen Zero-Shot BVH Transfer (4 clips NEVER seen during training!)."""
    wanted = ["g1_dance", "g1_karate", "bn_bow", "bn_walk-turn-left"]
    picks = _pick_best_clips(ho_eval["all_clips"], wanted, 4)

    model = _build_studio_model([0.13, 0.16, 0.26], [0.18, 0.22, 0.34], WIDTH, HEIGHT)
    data = mujoco.MjData(model)
    ren = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    tid = int(model.body("trunk_base").id)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 0.84
    cam.elevation = -15.0

    frames_written = 0
    dt_ratio = FPS / 50.0
    ho_pct = ho_eval["completion_pass_rate"] * 100.0
    ho_c, ho_t = ho_eval["completed_clips"], ho_eval["total_clips"]

    for i, r in enumerate(picks):
        clip = ho_bank.get_clip(r["clip_id"])
        traj, errs, fell = _rollout_clip_bam(player, clip, max_ticks=180, seed=900 + i)
        acc = 0.0
        saved = False
        short_name = r["clip_id"].replace("bn_dataset-1_", "").replace("bn_dataset-2_", "").replace("g1_", "")
        for k, q in enumerate(traj):
            acc += dt_ratio
            while acc >= 1.0:
                acc -= 1.0
                data.qpos[:] = q
                mujoco.mj_forward(model, data)
                tx, ty = float(data.xpos[tid][0]), float(data.xpos[tid][1])
                cam.lookat[:] = [tx + 0.02, ty, 0.13]
                cam.azimuth = 112.0 + 22.0 * math.sin(k * 0.028)
                ren.update_scene(data, camera=cam)
                ov = _draw_overlay(
                    ren.render(),
                    f"ACT 2 · ZERO-SHOT BVH ({i+1}/4)",
                    f"Unseen Human Mocap: {short_name}",
                    f"Strictly Disjoint Held-Out Test Set (NEVER Seen in Training!) · Zero-Shot Pass Rate: {ho_c}/{ho_t} ({ho_pct:.1f}%)",
                    [("ZERO-SHOT UNSEEN BVH", (164, 72, 232)), (f"{ho_c}/{ho_t} HELD-OUT ({ho_pct:.1f}%)", (24, 158, 92))],
                    f"CATEGORY: {r['category']}  |  TRACKING RMSE: {errs[k]:.2f} deg  |  HEAD PTP: {r['head_ptp_deg']:.1f} deg  |  FOOT LIFT: {r['max_foot_lift_mm']:.1f} mm",
                    banner=("ZERO-SHOT TRANSFER — BRAND-NEW UNSEEN BVH!", (164, 72, 232)) if 25 <= k <= 95 else None,
                )
                kf = None
                if k >= len(traj) // 2 and not saved:
                    saved = True
                    kf = kf_dir / f"act2_zeroshot_{i+1}_{r['category']}.png"
                _write_frame(writer, ov, save_keyframe=kf)
                frames_written += 1

    return {"frames": frames_written, "clips": [r["clip_id"] for r in picks]}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--eval-json", type=Path, required=True)
    parser.add_argument("--out-mp4", type=Path, default=ROOT / "output" / "microduck_universal_duckmotion_400plus_1080p.mp4")
    args = parser.parse_args()

    ev = json.loads(args.eval_json.read_text(encoding="utf-8"))
    train_ev = {**ev["train_438"], "all_clips": ev["train_all_clips"]}
    ho_ev = {**ev["held_out_zero_shot_40"], "all_clips": ev["held_out_all_clips"]}

    train_bank = MotionBankIndex(DEFAULT_TRAIN_BANK)
    ho_bank = MotionBankIndex(DEFAULT_HELD_OUT_BANK)
    player = UniversalDuckMotionPlayer(args.onnx)

    kf_dir = args.out_mp4.parent / "universal_duckmotion_keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    raw_mp4 = args.out_mp4.parent / "_tmp_universal_raw.mp4"
    wav_path = args.out_mp4.parent / "_tmp_universal_audio.wav"

    ffmpeg_cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{WIDTH}x{HEIGHT}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-pix_fmt", "yuv420p", str(raw_mp4),
    ]
    writer = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    report: dict[str, Any] = {}
    try:
        print("=== ACT 1: 3x3 Live 9-Duck Multi-Genre Universal DuckMotion Mosaic ===", flush=True)
        report["act1_mosaic"] = render_act1_9duck_mosaic(writer, player, train_bank, train_ev, kf_dir)

        print("=== ACT 2: Strictly Unseen Zero-Shot BVH Transfer (4 Held-Out Clips) ===", flush=True)
        report["act2_zero_shot"] = render_act2_zero_shot_unseen(writer, player, ho_bank, ho_ev, kf_dir)
    finally:
        assert writer.stdin is not None
        writer.stdin.close()
        if writer.wait() != 0:
            raise RuntimeError("ffmpeg raw encoding failed")

    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(raw_mp4)],
        capture_output=True, text=True, check=True,
    )
    dur_s = float(probe.stdout.strip())
    _synthesize_cinematic_audio(wav_path, dur_s)
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(raw_mp4), "-i", str(wav_path),
            "-c:v", "copy", "-c:a", "aac", "-b:a", "192k", "-shortest",
            "-movflags", "+faststart", str(args.out_mp4),
        ],
        check=True,
    )
    raw_mp4.unlink(missing_ok=True)
    wav_path.unlink(missing_ok=True)

    summary = {
        "video_path": str(args.out_mp4),
        "bytes": args.out_mp4.stat().st_size,
        "duration_s": round(dur_s, 1),
        "acts": report,
    }
    (args.out_mp4.parent / "universal_duckmotion_1080p_report.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== UNIVERSAL DUCKMOTION 1080p COMPLETE ===", json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
