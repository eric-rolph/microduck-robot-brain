"""Export self-contained INT8 detector ONNX + real MuJoCo calibration set + RKNN converter for RK3566."""

from __future__ import annotations

import argparse
import io
import json
from pathlib import Path
import shutil
import sys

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

DEFAULT_DETECTOR = ROOT / "models" / "colab_distilled" / "sim2real_vision_act" / "head_camera_detector_sim2real_s.onnx"
DEFAULT_OUT_DIR = ROOT / "output" / "rk3566_export"


def _render_real_eyecam_calibration_frames(calib_dir: Path, *, num_frames: int = 8, size_hw: tuple[int, int] = (480, 480)) -> tuple[list[Path], list[np.ndarray]]:
    """Render real MuJoCo Eye Cam frames across varied ball/arena angles for INT8 quantization & parity."""
    from microduck_brain.live_sandbox import LiveMicroduckSandbox

    calib_dir.mkdir(parents=True, exist_ok=True)
    sb = LiveMicroduckSandbox(
        enable_render=True,
        enable_vision_onnx=False,
        enable_gguf=False,
        arena_size=(320, 240),
        eyecam_size=(size_hw[1], size_hw[0]),
        environment_key="workshop",
    )
    saved_paths: list[Path] = []
    chw_frames: list[np.ndarray] = []
    try:
        ball_spots = [
            (0.42, 0.00), (0.38, 0.14), (0.38, -0.14), (0.55, 0.08),
            (0.55, -0.08), (0.32, 0.04), (0.48, 0.18), (0.48, -0.18),
        ]
        for i in range(num_frames):
            bx, by = ball_spots[i % len(ball_spots)]
            sb.handle_arena_action({"action": "move_ball", "x": bx, "y": by})
            for _ in range(3):
                sb.step_once(force_render=True)
            jpg = sb.get_eyecam_jpeg()
            im = Image.open(io.BytesIO(jpg)).convert("RGB").resize((size_hw[1], size_hw[0]))
            out_jpg = calib_dir / f"eyecam_calib_{i:02d}.jpg"
            im.save(out_jpg, quality=95)
            saved_paths.append(out_jpg)
            arr = np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0
            chw_frames.append(arr[None, ...])
    finally:
        sb.close()
    return saved_paths, chw_frames


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Export self-contained INT8 ONNX & RKNN package for RK3566 Microduck")
    parser.add_argument("--src", type=Path, default=DEFAULT_DETECTOR, help="Source FP32 detector ONNX")
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR, help="Output directory")
    parser.add_argument("--calib-frames", type=int, default=8, help="Number of real MuJoCo eyecam calibration frames")
    args = parser.parse_args(argv)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    # 1. Stage FP32 source ONNX inside out-dir so convert_to_rknn_rk3566.py is 100% self-contained
    staged_fp32 = args.out_dir / args.src.name
    if args.src.resolve() != staged_fp32.resolve():
        shutil.copy2(args.src, staged_fp32)

    # 2. Render real MuJoCo eyecam calibration dataset & write calib_images.txt
    import onnxruntime as ort
    in_shape = ort.InferenceSession(str(staged_fp32), providers=["CPUExecutionProvider"]).get_inputs()[0].shape
    in_h = int(in_shape[2]) if len(in_shape) == 4 and isinstance(in_shape[2], int) else 480
    in_w = int(in_shape[3]) if len(in_shape) == 4 and isinstance(in_shape[3], int) else 480

    calib_paths, chw_frames = _render_real_eyecam_calibration_frames(
        args.out_dir / "calib", num_frames=max(4, args.calib_frames), size_hw=(in_h, in_w)
    )
    calib_txt = args.out_dir / "calib_images.txt"
    calib_txt.write_text("\n".join(p.relative_to(args.out_dir).as_posix() for p in calib_paths) + "\n", encoding="utf-8")

    # 3. Quantize to INT8 ONNX and verify detection parity on REAL rendered eyecam frames
    int8_path = args.out_dir / f"{args.src.stem}_int8.onnx"
    report = quantize_detector_onnx_int8(staged_fp32, int8_path, eval_frames_chw=chw_frames)

    # 4. Write runnable RKNN conversion script & manifest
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
        "calib_images_txt": calib_txt.name,
        "calib_image_count": len(calib_paths),
        "rknn_converter_script": rknn_py.name,
    }
    (args.out_dir / "rk3566_detector_manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
