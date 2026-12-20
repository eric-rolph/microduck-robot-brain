"""Export self-contained Static Per-Channel INT8 ONNX + clean pre-overlay MuJoCo calibration set + RKNN converter for RK3566."""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import sys

import mujoco
import numpy as np
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from microduck_brain.rk3566_support import (
    RK3566HardwareProfile,
    generate_rknn_conversion_script,
    quantize_detector_onnx_int8,
)

DEFAULT_DETECTOR_V2 = ROOT / "models" / "rk3566_detector_v2" / "head_camera_detector_v2_320.onnx"
DEFAULT_DETECTOR_LEGACY = ROOT / "models" / "colab_distilled" / "sim2real_vision_act" / "head_camera_detector_sim2real_s.onnx"
DEFAULT_DETECTOR = DEFAULT_DETECTOR_V2 if DEFAULT_DETECTOR_V2.is_file() else DEFAULT_DETECTOR_LEGACY
DEFAULT_OUT_DIR = ROOT / "output" / "rk3566_export"
ARENAS = ("workshop", "slalom", "living_room", "soccer_pitch")


def _letterbox_rgb(raw_hwc: np.ndarray, size_hw: tuple[int, int]) -> np.ndarray:
    th, tw = int(size_hw[0]), int(size_hw[1])
    h, w = raw_hwc.shape[:2]
    scale = min(tw / float(w), th / float(h))
    nw, nh = max(1, int(round(w * scale))), max(1, int(round(h * scale)))
    resized = np.asarray(Image.fromarray(raw_hwc, mode="RGB").resize((nw, nh), Image.BILINEAR), dtype=np.uint8)
    canvas = np.full((th, tw, 3), 114, dtype=np.uint8)
    px, py = (tw - nw) // 2, (th - nh) // 2
    canvas[py : py + nh, px : px + nw] = resized
    return canvas


def _render_clean_eyecam_calibration_frames(
    calib_dir: Path,
    *,
    num_frames: int = 128,
    size_hw: tuple[int, int] = (320, 320),
) -> tuple[list[Path], list[np.ndarray]]:
    """Render CLEAN pre-overlay aspect-preserving letterboxed MuJoCo Eye Cam frames across all 4 arenas."""
    from microduck_brain.live_sandbox import LiveMicroduckSandbox

    if calib_dir.exists():
        shutil.rmtree(calib_dir)
    calib_dir.mkdir(parents=True, exist_ok=True)
    saved_paths: list[Path] = []
    chw_frames: list[np.ndarray] = []
    rng = np.random.default_rng(202612)
    per_arena = max(1, int(math.ceil(num_frames / len(ARENAS))))

    for arena in ARENAS:
        if len(saved_paths) >= num_frames:
            break
        sb = LiveMicroduckSandbox(
            enable_render=True,
            enable_vision_onnx=False,
            enable_gguf=False,
            arena_size=(320, 180),
            eyecam_size=(320, 180),
            environment_key=arena,
        )
        ren = mujoco.Renderer(sb.model, height=180, width=320)
        try:
            for _ in range(per_arena):
                if len(saved_paths) >= num_frames:
                    break
                rx = float(rng.uniform(-0.85, 0.55))
                ry = float(rng.uniform(-0.75, 0.75))
                ryaw = float(rng.uniform(-math.pi, math.pi))
                bd = float(rng.uniform(0.24, 1.25))
                ba = ryaw + float(rng.uniform(-0.55, 0.55))
                bx = float(np.clip(rx + bd * math.cos(ba), -1.35, 1.35))
                by = float(np.clip(ry + bd * math.sin(ba), -1.25, 1.25))
                with sb._lock:
                    sb.data.qpos[sb._trunk_fadr : sb._trunk_fadr + 3] = [rx, ry, 0.148]
                    sb.data.qpos[sb._trunk_fadr + 3 : sb._trunk_fadr + 7] = [
                        math.cos(0.5 * ryaw), 0.0, 0.0, math.sin(0.5 * ryaw)
                    ]
                    sb.data.qvel[:] = 0.0
                    sb._place_ball_unlocked(bx, by)
                    sb.human_partner.avatar.enabled = bool(rng.random() < 0.65)
                    if sb.human_partner.avatar.enabled:
                        sb.human_partner.avatar.x = float(np.clip(rx + 1.15 * math.cos(ryaw + 0.2), -1.3, 1.3))
                        sb.human_partner.avatar.y = float(np.clip(ry + 1.15 * math.sin(ryaw + 0.2), -1.2, 1.2))
                    sb._sync_human_avatar_unlocked()
                    mujoco.mj_forward(sb.model, sb.data)
                    ren.update_scene(sb.data, camera="head_camera")
                    raw_rgb = ren.render().copy()
                # Aspect-preserving letterboxed CLEAN pre-overlay PNG (zero HUD overlays!)
                canvas = _letterbox_rgb(raw_rgb, size_hw)
                out_png = calib_dir / f"eyecam_calib_{len(saved_paths):03d}.png"
                Image.fromarray(canvas, mode="RGB").save(out_png)
                saved_paths.append(out_png)
                arr = (canvas.astype(np.float32).transpose(2, 0, 1) / 255.0)[None, ...]
                chw_frames.append(arr)
        finally:
            ren.close()
            sb.close()
    return saved_paths, chw_frames


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export Static Per-Channel INT8 ONNX & RKNN package for RK3566 Microduck")
    parser.add_argument("--src", type=Path, default=DEFAULT_DETECTOR, help="Source FP32 raw 3-scale detector ONNX")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory")
    parser.add_argument("--calib-frames", type=int, default=128, help="Number of clean pre-overlay MuJoCo calibration frames")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    staged_fp32 = args.out_dir / args.src.name
    if args.src.resolve() != staged_fp32.resolve():
        shutil.copy2(args.src, staged_fp32)

    import onnxruntime as ort

    in_shape = ort.InferenceSession(str(staged_fp32), providers=["CPUExecutionProvider"]).get_inputs()[0].shape
    in_h = int(in_shape[2]) if len(in_shape) == 4 and isinstance(in_shape[2], int) else 320
    in_w = int(in_shape[3]) if len(in_shape) == 4 and isinstance(in_shape[3], int) else 320

    calib_paths, chw_frames = _render_clean_eyecam_calibration_frames(
        args.out_dir / "calib", num_frames=max(8, args.calib_frames), size_hw=(in_h, in_w)
    )
    calib_txt = args.out_dir / "calib_images.txt"
    calib_txt.write_text("\n".join(p.relative_to(args.out_dir).as_posix() for p in calib_paths) + "\n", encoding="utf-8")

    int8_path = args.out_dir / f"{args.src.stem}_int8.onnx"
    report = quantize_detector_onnx_int8(
        staged_fp32,
        int8_path,
        calib_frames_chw=chw_frames,
        eval_frames_chw=chw_frames[: min(32, len(chw_frames))],
        quant_format="QOperator",
    )

    rknn_py = args.out_dir / "convert_to_rknn_rk3566.py"
    rknn_py.write_text(
        generate_rknn_conversion_script(
            staged_fp32.name, f"{args.src.stem}_rk3566_int8.rknn", input_size=(in_w, in_h)
        ),
        encoding="utf-8",
    )

    manifest = {
        "hardware_profile": RK3566HardwareProfile().to_dict(),
        "quantization_report": report,
        "staged_fp32_onnx": staged_fp32.name,
        "staged_int8_onnx": int8_path.name,
        "calib_images_txt": calib_txt.name,
        "calib_image_count": len(calib_paths),
        "calib_clean_pre_overlay": True,
        "rknn_converter_script": rknn_py.name,
    }
    (args.out_dir / "rk3566_detector_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
