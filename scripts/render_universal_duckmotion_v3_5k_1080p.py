"""Render 1080p Universal DuckMotion v3 (5,102 Clips -> 1 ONNX) Zero-Shot 3-Dataset Showcase.

100% REAL 50 Hz BAM M6 TORQUE-ACTUATOR MUJOCO PHYSICS — ZERO KINEMATIC CHEATS.

Every clip showcased in BOTH acts is from the strictly source-file-disjoint 85-clip
zero-shot held-out bank (`universal_mocap_5k_held_out.npz`) across Bandai-Namco,
Ubisoft LAFAN1, and exptech/g1-moves — NEVER seen during training!
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "scripts", ROOT / "duckmotion_factory", ROOT / "external/pollen/microduck-arena"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from microduck_brain.universal_duckmotion_player import (
    DEFAULT_HELD_OUT_5K_BANK,
    DEFAULT_UNIVERSAL_V3_ONNX,
    MotionBankIndex,
    UniversalDuckMotionPlayer,
)
from render_duckmotion_brain_rsi_showcase_1080p import _write_frame
from render_duckmotion_master_spectacular_1080p import _synthesize_cinematic_audio
from render_real_physics_arena_showcase_1080p import FPS, HEIGHT, WIDTH, _draw_overlay
from render_universal_duckmotion_1080p import _build_studio_model, _font, _rollout_clip_bam

MOSAIC_CLIPS: list[tuple[str, str]] = [
    ("lafan_dance2_subject5_p28", "LAFAN1 · DANCE"),
    ("g1_B_SpinKarate_p2", "G1 · SPIN KARATE"),
    ("g1_J_Dance2_Salsa_p2", "G1 · SALSA DANCE"),
    ("lafan_run2_subject4_p10", "LAFAN1 · SPRINT"),
    ("lafan_obstacles6_subject5_p19", "LAFAN1 · OBSTACLES"),
    ("g1_J_ShortDance14_Disco_p2", "G1 · DISCO DANCE"),
    ("bn_dataset-1_bow_tired_001", "BANDAI · BOW"),
    ("lafan_fallAndGetUp3_subject1_p05", "LAFAN1 · RECOVERY"),
    ("lafan_walk4_subject1_p14", "LAFAN1 · WALK"),
]

HERO_CLIPS: list[tuple[str, str, str]] = [
    ("lafan_dance2_subject5_p28", "Ubisoft LAFAN1 · Unseen Studio Dance", "LAFAN1"),
    ("g1_B_SpinKarate_p2", "G1-Moves · Unseen Spin Karate Kata", "G1-MOVES"),
    ("g1_J_Dance12_LushLife_p2", "G1-Moves · Unseen LushLife Dance", "G1-MOVES"),
    ("lafan_run2_subject4_p10", "Ubisoft LAFAN1 · Unseen High-Speed Run", "LAFAN1"),
]


def render_act1_9duck_unseen_mosaic(
    writer: subprocess.Popen,
    player: UniversalDuckMotionPlayer,
    ho_bank: MotionBankIndex,
    summary: dict[str, Any],
    kf_dir: Path,
) -> dict[str, Any]:
    tile_w, tile_h = 620, 278
    palettes = [
        ([0.14, 0.18, 0.28], [0.20, 0.26, 0.38]),
        ([0.24, 0.14, 0.18], [0.32, 0.20, 0.24]),
        ([0.14, 0.24, 0.20], [0.19, 0.32, 0.27]),
    ]

    rollouts = []
    for idx, (cid, badge) in enumerate(MOSAIC_CLIPS):
        clip = ho_bank.get_clip(cid)
        traj, errs, fell = _rollout_clip_bam(player, clip, max_ticks=220, seed=500 + idx)
        assert not fell, f"Mosaic clip {cid} unexpectedly fell!"
        rollouts.append((cid, badge, clip, traj, errs))

    models = [_build_studio_model(p[0], p[1], tile_w, tile_h) for p in palettes]
    datas = [mujoco.MjData(m) for m in models]
    rens = [mujoco.Renderer(m, height=tile_h, width=tile_w) for m in models]
    tids = [int(m.body("trunk_base").id) for m in models]

    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 0.78
    cam.elevation = -15.0
    f_sub = _font(14)

    n_ticks = 210
    acc = 0.0
    dt_ratio = FPS / 50.0
    frames_written = 0
    saved_kf = False
    ho = summary["bam_eval_held_out_zero_shot"]

    for k in range(n_ticks):
        acc += dt_ratio
        while acc >= 1.0:
            acc -= 1.0
            canvas = Image.new("RGB", (WIDTH, HEIGHT), (10, 14, 22))
            draw = ImageDraw.Draw(canvas)

            for i, (cid, badge, clip, traj, errs) in enumerate(rollouts):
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
                draw.rectangle([x0 + 2, y0 + 2, x0 + 340, y0 + 30], fill=(12, 18, 30))
                draw.text((x0 + 10, y0 + 6), f"ZERO-SHOT · {badge}", fill=(242, 248, 255), font=f_sub)
                draw.rectangle([x0 + tile_w - 118, y0 + 2, x0 + tile_w - 2, y0 + 30], fill=(16, 46, 36))
                draw.text((x0 + tile_w - 110, y0 + 6), f"ERR {errs[min(k, len(errs)-1)]:.1f} deg", fill=(104, 244, 182), font=f_sub)

            ov = _draw_overlay(
                np.asarray(canvas),
                "ACT 1 · DUCKMOTION v3 (5K CLIPS)",
                "9 Unseen Zero-Shot BVHs on ONE 5 MiB ONNX",
                f"4,859 Bandai-Namco + LAFAN1 + G1-Moves Clips · Unseen Zero-Shot: {ho['completed']}/{ho['evaluated']} ({ho['pass_rate']*100:.1f}%)",
                [(f"{ho['completed']}/{ho['evaluated']} ZERO-SHOT ({ho['pass_rate']*100:.1f}%)", (164, 72, 232)), ("ONE 120->14 ONNX", (36, 138, 224))],
                f"ALL 9 TILES ARE UNSEEN HELD-OUT RECORDINGS  |  t={k*0.02:.2f}s  |  MEAN UNSEEN RMSE: {ho['mean_rmse_deg']:.2f} deg",
            )
            kf = None
            if k >= 95 and not saved_kf:
                saved_kf = True
                kf = kf_dir / "v3_5k_act1_9duck_zeroshot_mosaic.png"
            _write_frame(writer, ov, save_keyframe=kf)
            frames_written += 1

    return {"frames": frames_written, "clips": [c for c, _ in MOSAIC_CLIPS]}


def render_act2_hero_unseen(
    writer: subprocess.Popen,
    player: UniversalDuckMotionPlayer,
    ho_bank: MotionBankIndex,
    summary: dict[str, Any],
    kf_dir: Path,
) -> dict[str, Any]:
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
    ho = summary["bam_eval_held_out_zero_shot"]

    for i, (cid, title, src_badge) in enumerate(HERO_CLIPS):
        clip = ho_bank.get_clip(cid)
        traj, errs, fell = _rollout_clip_bam(player, clip, max_ticks=180, seed=900 + i)
        assert not fell, f"Hero clip {cid} unexpectedly fell!"
        acc = 0.0
        saved = False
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
                    f"ACT 2 · 3-DATASET ZERO-SHOT ({i+1}/{len(HERO_CLIPS)})",
                    title,
                    f"Unseen Held-Out ({src_badge}) · v1 Bench: 40/40 (100%) @ 3.96 deg · 3-Dataset: {ho['completed']}/{ho['evaluated']} ({ho['pass_rate']*100:.1f}%)",
                    [(f"UNSEEN {src_badge} BVH", (164, 72, 232)), ("4,859 TRAIN CLIPS", (24, 158, 92))],
                    f"CLIP: {cid}  |  LIVE RMSE: {errs[k]:.2f} deg  |  4-HORIZON (120->14) BAM M6",
                    banner=("ZERO-SHOT UNSEEN BVH — NEVER SEEN IN TRAINING!", (164, 72, 232)) if 22 <= k <= 90 else None,
                )
                kf = None
                if k >= len(traj) // 2 and not saved:
                    saved = True
                    kf = kf_dir / f"v3_5k_act2_hero_{i+1}_{cid}.png"
                _write_frame(writer, ov, save_keyframe=kf)
                frames_written += 1

    return {"frames": frames_written, "clips": [c for c, _, _ in HERO_CLIPS]}


def main() -> None:
    out_mp4 = ROOT / "output" / "microduck_universal_duckmotion_v3_5k_1080p.mp4"
    summary = json.loads((ROOT / "models/universal_duckmotion/v3_5k/v3_5k_summary.json").read_text(encoding="utf-8"))
    ho_bank = MotionBankIndex(DEFAULT_HELD_OUT_5K_BANK)
    player = UniversalDuckMotionPlayer(DEFAULT_UNIVERSAL_V3_ONNX)

    kf_dir = out_mp4.parent / "universal_duckmotion_v3_5k_keyframes"
    kf_dir.mkdir(parents=True, exist_ok=True)
    raw_mp4 = out_mp4.parent / "_tmp_v3_5k_raw.mp4"
    wav_path = out_mp4.parent / "_tmp_v3_5k_audio.wav"

    ffmpeg_cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{WIDTH}x{HEIGHT}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-", "-c:v", "libx264", "-preset", "medium", "-crf", "17",
        "-pix_fmt", "yuv420p", str(raw_mp4),
    ]
    writer = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE)
    report: dict[str, Any] = {}
    try:
        print("=== ACT 1: 3x3 Live 9-Duck Strictly Unseen 3-Dataset Mosaic ===", flush=True)
        report["act1_mosaic"] = render_act1_9duck_unseen_mosaic(writer, player, ho_bank, summary, kf_dir)
        print("=== ACT 2: Full-Screen 1080p Zero-Shot Hero Close-Ups ===", flush=True)
        report["act2_hero"] = render_act2_hero_unseen(writer, player, ho_bank, summary, kf_dir)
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
            "-movflags", "+faststart", str(out_mp4),
        ],
        check=True,
    )
    raw_mp4.unlink(missing_ok=True)
    wav_path.unlink(missing_ok=True)

    rep = {"video_path": str(out_mp4), "bytes": out_mp4.stat().st_size, "duration_s": round(dur_s, 1), "acts": report}
    (out_mp4.parent / "universal_duckmotion_v3_5k_1080p_report.json").write_text(json.dumps(rep, indent=2), encoding="utf-8")
    print("\n=== UNIVERSAL DUCKMOTION V3 5K 1080p COMPLETE ===", json.dumps(rep, indent=2), flush=True)


if __name__ == "__main__":
    main()
