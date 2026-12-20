#!/usr/bin/env python3
"""Day-1 Real-Camera Capture, Auto-Label Verification, YOLO11n Fine-Tuning & RK3566 INT8 RKNN Export.

Bridges the synthetic-only `models/rk3566_detector_v2` detector to real RK3566 head-camera optics
on Day 1 in four auditable steps:

  1. Capture / Import 200-500 real pre-overlay head-camera frames (`--camera-index`, `--source-dir`,
     or `--mock-frames N` for offline dry-run verification), deduplicating near-identical frames
     and measuring exposure / blur quality.
  2. Auto-Label with the existing synthetic YOLO11n ONNX teacher (`head_camera_detector_v2_320.onnx`)
     across all 6 canonical classes (`ball`, `person`, `goalpost`, `block_tower`, `cone`, `obstacle`)
     and generate a standalone visual QC sheet (`review_sheet.html`) flagging low-confidence or
     empty frames for quick human verification before training.
  3. Build a clean train/val/calib YOLO dataset (80/20 ordered split to avoid adjacent-frame leakage,
     optional synthetic MuJoCo replay mix, plus 128 real-camera 320x320 letterboxed calibration frames
     for INT8 quantization).
  4. Fine-tune YOLO11n, export raw 3-scale FP32 ONNX (`export_raw_3scale_yolo11_onnx`), run static
     per-channel INT8 quantization (`quantize_detector_onnx_int8`) on real calibration frames, and
     stage + run RK3566 `.rknn` conversion + class-stratified simulator verification.

Usage:
  # Offline dry-run smoke test (no physical camera or GPU required):
  python scripts/day1_real_camera_finetune.py --mock-frames 24 --out-dir output/day1_cam_dryrun --dry-run

  # Day-1 real camera capture + auto-label QC review (stop before training so you can inspect review_sheet.html):
  python scripts/day1_real_camera_finetune.py --camera-index 0 --target-frames 300 --out-dir output/day1_real_cam --stop-after-review

  # Fine-tune + export INT8 ONNX & RKNN after verifying review_sheet.html:
  python scripts/day1_real_camera_finetune.py --source-dir output/day1_real_cam/raw_frames --out-dir output/day1_real_cam --epochs 25
"""

from __future__ import annotations

import argparse
import base64
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from typing import Any

import numpy as np
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from microduck_brain.rk3566_support import (
    generate_rknn_conversion_script,
    quantize_detector_onnx_int8,
)
from microduck_brain.vision.head_camera import (
    HeadCameraOnnxDetector,
    STUDIO_CLASS_NAMES,
)

IMGSZ = 320
CLASS_COLORS: tuple[tuple[int, int, int], ...] = (
    (235, 64, 52),   # ball
    (52, 152, 219),  # person
    (241, 196, 15),  # goalpost
    (155, 89, 182),  # block_tower
    (230, 126, 34),  # cone
    (46, 204, 113),  # obstacle
)
DEFAULT_TEACHER_ONNX = ROOT / "models" / "rk3566_detector_v2" / "head_camera_detector_v2_320.onnx"


def letterbox_rgb(rgb: np.ndarray, size: int = IMGSZ) -> np.ndarray:
    """Aspect-preserving letterbox matching `HeadCameraOnnxDetector` and RK3566 RKNN preprocessing."""
    h, w = rgb.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    resized = np.asarray(Image.fromarray(rgb, mode="RGB").resize((nw, nh), Image.BILINEAR), dtype=np.uint8)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    x0 = (size - nw) // 2
    y0 = (size - nh) // 2
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas


def frame_sharpness_laplacian(rgb: np.ndarray) -> float:
    """Compute grayscale Laplacian variance as a fast focus/motion-blur quality score."""
    gray = (0.299 * rgb[..., 0] + 0.587 * rgb[..., 1] + 0.114 * rgb[..., 2]).astype(np.float32)
    if gray.shape[0] < 3 or gray.shape[1] < 3:
        return 0.0
    lap = (
        gray[:-2, 1:-1] + gray[2:, 1:-1] + gray[1:-1, :-2] + gray[1:-1, 2:]
        - 4.0 * gray[1:-1, 1:-1]
    )
    return float(np.var(lap))


def _frame_thumb_sig(rgb: np.ndarray) -> np.ndarray:
    small = np.asarray(Image.fromarray(rgb, mode="RGB").resize((24, 14), Image.BILINEAR), dtype=np.float32)
    return small / 255.0


def synthesize_mock_camera_frames(out_dir: Path, count: int = 24, *, seed: int = 42) -> list[Path]:
    """Generate deterministic mock real-camera frames (320x180) with simple colored primitives for offline testing."""
    rng = np.random.default_rng(seed)
    out_dir.mkdir(parents=True, exist_ok=True)
    paths: list[Path] = []
    for i in range(count):
        # Varied indoor floor/wall gradient + red ball + wooden block/cone shapes
        bg = rng.integers(70, 175, size=(1, 1, 3), dtype=np.uint8)
        arr = np.broadcast_to(bg, (180, 320, 3)).copy()
        img = Image.fromarray(arr, mode="RGB")
        draw = ImageDraw.Draw(img)
        # Floor split
        horizon = int(rng.integers(60, 105))
        floor_c = tuple(int(c) for c in rng.integers(80, 180, size=3))
        draw.rectangle([0, horizon, 320, 180], fill=floor_c)
        # Red ball
        if i % 5 != 4:
            cx, cy = int(rng.integers(50, 270)), int(rng.integers(horizon + 10, 155))
            r = int(rng.integers(12, 26))
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=(220, 42, 36))
        # Orange cone
        if i % 3 == 0:
            cx, cy = int(rng.integers(40, 280)), int(rng.integers(horizon + 5, 145))
            draw.polygon([(cx, cy - 26), (cx - 14, cy + 12), (cx + 14, cy + 12)], fill=(235, 118, 28))
        p = out_dir / f"cam_{i:04d}.jpg"
        img.save(p, quality=92)
        paths.append(p)
    return paths


def ingest_or_capture_frames(
    raw_dir: Path,
    *,
    source_dir: Path | None = None,
    camera_index: int | None = None,
    mock_frames: int = 0,
    target_frames: int = 300,
    min_frame_diff: float = 0.025,
    min_sharpness: float = 8.0,
) -> dict[str, Any]:
    """Capture from V4L2/OpenCV camera, import from directory, or generate mock frames with dedup/QA."""
    raw_dir.mkdir(parents=True, exist_ok=True)
    kept: list[dict[str, Any]] = []
    skipped_dup = 0
    skipped_blur = 0
    prev_sig: np.ndarray | None = None

    if mock_frames > 0:
        src_paths = synthesize_mock_camera_frames(raw_dir / "_mock_src", count=mock_frames)
    elif source_dir is not None:
        exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
        src_paths = sorted(p for p in source_dir.iterdir() if p.is_file() and p.suffix.lower() in exts)
        if not src_paths:
            raise FileNotFoundError(f"No image files found in {source_dir}")
    elif camera_index is not None:
        import cv2  # type: ignore[import-not-found]

        cap = cv2.VideoCapture(int(camera_index))
        if not cap.isOpened():
            raise RuntimeError(f"Failed to open camera index {camera_index}")
        try:
            idx = 0
            attempts = 0
            max_attempts = max(target_frames * 6, 400)
            while len(kept) < target_frames and attempts < max_attempts:
                attempts += 1
                ok, bgr = cap.read()
                if not ok or bgr is None:
                    continue
                rgb = bgr[..., ::-1].copy()
                sharp = frame_sharpness_laplacian(rgb)
                if sharp < min_sharpness:
                    skipped_blur += 1
                    continue
                sig = _frame_thumb_sig(rgb)
                if prev_sig is not None and float(np.mean(np.abs(sig - prev_sig))) < min_frame_diff:
                    skipped_dup += 1
                    continue
                prev_sig = sig
                out_p = raw_dir / f"real_{idx:05d}.jpg"
                Image.fromarray(rgb, mode="RGB").save(out_p, quality=94)
                kept.append({
                    "image": str(out_p),
                    "width": int(rgb.shape[1]),
                    "height": int(rgb.shape[0]),
                    "sharpness": round(sharp, 2),
                    "mean_luma": round(float(np.mean(rgb)), 2),
                })
                idx += 1
        finally:
            cap.release()
        return {
            "kept_frames": len(kept),
            "skipped_duplicate": skipped_dup,
            "skipped_blurry": skipped_blur,
            "frames": kept,
        }
    else:
        raise ValueError("Provide one of --source-dir, --camera-index, or --mock-frames")

    for idx, sp in enumerate(src_paths):
        if len(kept) >= target_frames:
            break
        rgb = np.asarray(Image.open(sp).convert("RGB"), dtype=np.uint8)
        sharp = frame_sharpness_laplacian(rgb)
        if sharp < min_sharpness and mock_frames == 0:
            skipped_blur += 1
            continue
        sig = _frame_thumb_sig(rgb)
        if prev_sig is not None and float(np.mean(np.abs(sig - prev_sig))) < min_frame_diff and mock_frames == 0:
            skipped_dup += 1
            continue
        prev_sig = sig
        dst = raw_dir / f"real_{idx:05d}.jpg"
        if sp.resolve() != dst.resolve():
            Image.fromarray(rgb, mode="RGB").save(dst, quality=94)
        kept.append({
            "image": str(dst),
            "width": int(rgb.shape[1]),
            "height": int(rgb.shape[0]),
            "sharpness": round(sharp, 2),
            "mean_luma": round(float(np.mean(rgb)), 2),
        })

    if mock_frames > 0 and (raw_dir / "_mock_src").exists():
        shutil.rmtree(raw_dir / "_mock_src")

    return {
        "kept_frames": len(kept),
        "skipped_duplicate": skipped_dup,
        "skipped_blurry": skipped_blur,
        "frames": kept,
    }


def autolabel_frames_and_build_review(
    frames: list[dict[str, Any]],
    out_dir: Path,
    *,
    teacher_onnx: Path = DEFAULT_TEACHER_ONNX,
    conf_threshold: float = 0.30,
    low_conf_review_thr: float = 0.50,
    max_review_tiles: int = 80,
) -> dict[str, Any]:
    """Auto-label real frames using synthetic YOLO11n teacher ONNX and emit `review_sheet.html`."""
    labels_dir = out_dir / "autolabels"
    labels_dir.mkdir(parents=True, exist_ok=True)
    det = HeadCameraOnnxDetector(teacher_onnx, conf_threshold=conf_threshold, intra_op_threads=1)
    class_to_id = {name: i for i, name in enumerate(STUDIO_CLASS_NAMES)}

    labeled_records: list[dict[str, Any]] = []
    class_counts = {name: 0 for name in STUDIO_CLASS_NAMES}
    flagged_low_conf = 0
    empty_frames = 0
    html_tiles: list[str] = []

    for rec in frames:
        img_p = Path(rec["image"])
        rgb = np.asarray(Image.open(img_p).convert("RGB"), dtype=np.uint8)
        h, w = rgb.shape[:2]
        dets = det.detect(rgb)

        yolo_lines: list[str] = []
        gt_boxes: list[dict[str, Any]] = []
        has_low_conf = False
        n_det = len(dets.xyxy) if getattr(dets, "xyxy", None) is not None else 0
        for di in range(n_det):
            cid = int(dets.class_id[di]) if dets.class_id is not None else -1
            if cid < 0 or cid >= len(STUDIO_CLASS_NAMES):
                continue
            label_name = STUDIO_CLASS_NAMES[cid]
            conf_val = float(dets.confidence[di]) if dets.confidence is not None else 1.0
            x1, y1, x2, y2 = [float(v) for v in dets.xyxy[di]]
            bw = max(1.0, x2 - x1)
            bh = max(1.0, y2 - y1)
            xc = (x1 + x2) * 0.5 / max(1.0, float(w))
            yc = (y1 + y2) * 0.5 / max(1.0, float(h))
            yolo_lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw / w:.6f} {bh / h:.6f}")
            gt_boxes.append({
                "class_id": cid,
                "label": label_name,
                "confidence": round(conf_val, 4),
                "bbox_xyxy": [round(x1, 1), round(y1, 1), round(x2, 1), round(y2, 1)],
            })
            class_counts[label_name] += 1
            if conf_val < low_conf_review_thr:
                has_low_conf = True

        if not gt_boxes:
            empty_frames += 1
        if has_low_conf:
            flagged_low_conf += 1

        lbl_p = labels_dir / f"{img_p.stem}.txt"
        lbl_p.write_text("\n".join(yolo_lines) + ("\n" if yolo_lines else ""), encoding="utf-8")
        labeled_records.append({
            "image": str(img_p),
            "label": str(lbl_p),
            "width": w,
            "height": h,
            "gt": gt_boxes,
            "needs_review": bool(has_low_conf or not gt_boxes),
        })

        # Render compact annotated thumbnail into standalone review_sheet.html
        if len(html_tiles) < max_review_tiles:
            vis = Image.fromarray(rgb, mode="RGB")
            draw = ImageDraw.Draw(vis)
            for b in gt_boxes:
                x1, y1, x2, y2 = b["bbox_xyxy"]
                col = CLASS_COLORS[b["class_id"] % len(CLASS_COLORS)]
                draw.rectangle([x1, y1, x2, y2], outline=col, width=2)
                draw.text((x1 + 2, max(0, y1 - 11)), f"{b['label']} {b['confidence']:.2f}", fill=col)
            vis.thumbnail((240, 150))
            buf = io.BytesIO()
            vis.save(buf, format="JPEG", quality=78)
            b64 = base64.b64encode(buf.getvalue()).decode("ascii")
            badge = "REVIEW" if (has_low_conf or not gt_boxes) else "OK"
            bcolor = "#d97706" if badge == "REVIEW" else "#16a34a"
            html_tiles.append(
                f"<div style='border:1px solid #334155;border-radius:8px;padding:6px;background:#0f172a'>"
                f"<img src='data:image/jpeg;base64,{b64}' style='width:100%;border-radius:4px'/>"
                f"<div style='font-size:12px;margin-top:4px;display:flex;justify-content:space-between'>"
                f"<span>{img_p.name} ({len(gt_boxes)} dets)</span>"
                f"<span style='color:{bcolor};font-weight:700'>{badge}</span></div></div>"
            )

    review_html = out_dir / "review_sheet.html"
    review_html.write_text(
        "<!doctype html><html><head><meta charset='utf-8'><title>Day-1 Real Camera Auto-Label Review</title></head>"
        "<body style='font-family:system-ui,sans-serif;background:#020617;color:#e2e8f0;padding:16px'>"
        f"<h2>Day-1 Real-Camera Auto-Label Review ({len(labeled_records)} frames)</h2>"
        f"<p>Class detections: {json.dumps(class_counts)} | Empty: {empty_frames} | Flagged low-conf: {flagged_low_conf}</p>"
        "<p>Fix any incorrect boxes in <code>autolabels/*.txt</code> (YOLO format: <code>cls xc yc w h</code>) before running fine-tuning.</p>"
        "<div style='display:grid;grid-template-columns:repeat(auto-fill,minmax(240px,1fr));gap:10px'>"
        + "\n".join(html_tiles)
        + "</div></body></html>\n",
        encoding="utf-8",
    )

    return {
        "teacher_onnx": str(teacher_onnx),
        "total_frames": len(labeled_records),
        "class_counts": class_counts,
        "empty_frames": empty_frames,
        "flagged_low_conf": flagged_low_conf,
        "review_html": str(review_html),
        "records": labeled_records,
    }


def prepare_yolo_and_calib_dataset(
    records: list[dict[str, Any]],
    out_dir: Path,
    *,
    val_fraction: float = 0.20,
    max_calib_frames: int = 128,
    synthetic_replay_dir: Path | None = None,
    max_replay_frames: int = 200,
) -> dict[str, Any]:
    """Build ordered train/val YOLO dataset (zero temporal leakage) + real 320x320 INT8 calibration pack."""
    ds_root = out_dir / "dataset"
    for split in ("train", "val"):
        (ds_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (ds_root / "labels" / split).mkdir(parents=True, exist_ok=True)
    calib_dir = out_dir / "calib"
    calib_dir.mkdir(parents=True, exist_ok=True)

    n = len(records)
    n_val = max(1, int(round(n * val_fraction))) if n >= 5 else max(1, n // 4)
    n_trn = max(1, n - n_val)
    trn_recs = records[:n_trn]
    val_recs = records[n_trn:] or records[-1:]

    val_manifest_rows: list[dict[str, Any]] = []
    for split, subset in (("train", trn_recs), ("val", val_recs)):
        for r in subset:
            img_src = Path(r["image"])
            lbl_src = Path(r["label"])
            img_dst = ds_root / "images" / split / img_src.name
            lbl_dst = ds_root / "labels" / split / lbl_src.name
            shutil.copy2(img_src, img_dst)
            shutil.copy2(lbl_src, lbl_dst)
            if split == "val":
                val_manifest_rows.append({
                    "image": str(img_dst),
                    "gt": r["gt"],
                })

    # Optional synthetic replay mix into train split only (never pollutes real-camera val split)
    replay_added = 0
    if synthetic_replay_dir is not None and (synthetic_replay_dir / "images" / "train").is_dir():
        syn_imgs = sorted((synthetic_replay_dir / "images" / "train").glob("*.*"))[:max_replay_frames]
        for si in syn_imgs:
            sl = synthetic_replay_dir / "labels" / "train" / f"{si.stem}.txt"
            if sl.is_file():
                shutil.copy2(si, ds_root / "images" / "train" / f"syn_{si.name}")
                shutil.copy2(sl, ds_root / "labels" / "train" / f"syn_{sl.name}")
                replay_added += 1

    # Real-camera letterboxed 320x320 INT8 calibration images (uniformly strided across train split)
    stride = max(1, len(trn_recs) // max(1, max_calib_frames))
    calib_paths: list[str] = []
    for ci, r in enumerate(trn_recs[::stride][:max_calib_frames]):
        rgb = np.asarray(Image.open(r["image"]).convert("RGB"), dtype=np.uint8)
        lb = letterbox_rgb(rgb, IMGSZ)
        cp = calib_dir / f"calib_{ci:04d}.png"
        Image.fromarray(lb, mode="RGB").save(cp)
        calib_paths.append(f"calib/{cp.name}")

    (out_dir / "calib_images.txt").write_text("\n".join(calib_paths) + "\n", encoding="utf-8")
    (ds_root / "val_manifest.json").write_text(json.dumps(val_manifest_rows, indent=2) + "\n", encoding="utf-8")
    yaml_lines = [
        f"path: {ds_root.resolve().as_posix()}",
        "train: images/train",
        "val: images/val",
        "names:",
        *[f"  {i}: {name}" for i, name in enumerate(STUDIO_CLASS_NAMES)],
    ]
    yaml_path = ds_root / "dataset.yaml"
    yaml_path.write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    return {
        "dataset_yaml": str(yaml_path),
        "train_real_frames": len(trn_recs),
        "train_synthetic_replay_frames": replay_added,
        "val_real_frames": len(val_recs),
        "calib_real_frames": len(calib_paths),
        "calib_images_txt": str(out_dir / "calib_images.txt"),
        "val_manifest": str(ds_root / "val_manifest.json"),
    }


def finetune_and_export(
    out_dir: Path,
    ds_info: dict[str, Any],
    *,
    base_weights: str = "yolo11n.pt",
    epochs: int = 25,
    batch: int = 32,
    device: str = "0",
    dry_run: bool = False,
    compile_rknn: bool = False,
) -> dict[str, Any]:
    """Fine-tune YOLO11n on real frames, export raw 3-scale FP32 + static INT8 ONNX, and stage RKNN."""
    fp32_onnx = out_dir / "head_camera_detector_day1_320.onnx"
    int8_onnx = out_dir / "head_camera_detector_day1_320_int8.onnx"
    rknn_file = out_dir / "head_camera_detector_day1_rk3566_int8.rknn"
    rknn_script = out_dir / "convert_to_rknn_rk3566.py"
    rknn_script.write_text(
        generate_rknn_conversion_script(fp32_onnx.name, rknn_file.name, input_size=(IMGSZ, IMGSZ)),
        encoding="utf-8",
    )

    if dry_run:
        return {
            "dry_run": True,
            "rknn_converter_script": str(rknn_script),
            "planned_fp32_onnx": str(fp32_onnx),
            "planned_int8_onnx": str(int8_onnx),
            "planned_rknn": str(rknn_file),
            "next_command": (
                f"python scripts/day1_real_camera_finetune.py --source-dir {out_dir / 'raw_frames'} "
                f"--out-dir {out_dir} --epochs {epochs}"
            ),
        }

    from ultralytics import YOLO  # type: ignore[import-not-found]
    from scripts.colab_train_multiclass_yolo11n_rknn import (
        evaluate_detector_map,
        export_raw_3scale_yolo11_onnx,
    )

    model = YOLO(base_weights)
    model.train(
        data=ds_info["dataset_yaml"],
        epochs=epochs,
        imgsz=IMGSZ,
        batch=batch,
        device=device,
        project=str(out_dir / "runs"),
        name="yolo11n_day1_real",
        exist_ok=True,
        lr0=0.002,
        hsv_h=0.02,
        hsv_s=0.40,
        hsv_v=0.40,
        degrees=5.0,
        translate=0.08,
        scale=0.30,
        fliplr=0.5,
        mosaic=0.4,
        patience=10,
        verbose=False,
    )
    best_pt = Path(
        getattr(getattr(model, "trainer", None), "best", "")
        or (out_dir / "runs" / "yolo11n_day1_real" / "weights" / "best.pt")
    )
    if not best_pt.is_file():
        raise FileNotFoundError(f"Fine-tuned YOLO11n weights not found at {best_pt}")

    exp_info = export_raw_3scale_yolo11_onnx(best_pt, fp32_onnx)
    calib_files = sorted((out_dir / "calib").glob("*.png"))
    calib_chw = [
        (np.asarray(Image.open(p).convert("RGB"), dtype=np.float32).transpose(2, 0, 1) / 255.0)[None, ...]
        for p in calib_files
    ]
    val_records = json.loads(Path(ds_info["val_manifest"]).read_text(encoding="utf-8"))
    eval_chw = [
        (np.asarray(Image.open(r["image"]).convert("RGB"), dtype=np.float32).transpose(2, 0, 1) / 255.0)[None, ...]
        for r in val_records[:32]
    ]
    q_report = quantize_detector_onnx_int8(
        fp32_onnx,
        int8_onnx,
        calib_frames_chw=calib_chw,
        eval_frames_chw=eval_chw,
        quant_format="QOperator",
    )

    det_fp32 = HeadCameraOnnxDetector(fp32_onnx, conf_threshold=0.30, intra_op_threads=1)
    det_int8 = HeadCameraOnnxDetector(int8_onnx, conf_threshold=0.30, intra_op_threads=1)
    fp32_val = evaluate_detector_map(det_fp32, val_records)
    int8_val = evaluate_detector_map(det_int8, val_records)

    rknn_status: dict[str, Any] = {"compiled": False, "note": "Run scripts/compile_and_eval_rknn_rk3566.py on Linux x86_64 with rknn-toolkit2"}
    if compile_rknn:
        proc = subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "compile_and_eval_rknn_rk3566.py"), "--out-dir", str(out_dir)],
            capture_output=True,
            text=True,
        )
        rknn_status = {
            "compiled": proc.returncode == 0 and rknn_file.is_file(),
            "exit_code": proc.returncode,
            "tail": (proc.stdout + "\n" + proc.stderr).strip().splitlines()[-8:],
        }

    return {
        "dry_run": False,
        "best_pt": str(best_pt),
        "fp32_onnx": str(fp32_onnx),
        "fp32_sha256_16": hashlib.sha256(fp32_onnx.read_bytes()).hexdigest()[:16],
        "int8_onnx": str(int8_onnx),
        "int8_sha256_16": hashlib.sha256(int8_onnx.read_bytes()).hexdigest()[:16],
        "export_info": exp_info,
        "quantization_report": q_report,
        "fp32_real_val": fp32_val,
        "int8_real_val": int8_val,
        "rknn_converter_script": str(rknn_script),
        "rknn_status": rknn_status,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Day-1 Real-Camera Capture, Auto-Label & YOLO11n/RKNN Fine-Tune Pipeline")
    ap.add_argument("--source-dir", type=Path, default=None, help="Directory of captured real RK3566 head-camera images")
    ap.add_argument("--camera-index", type=int, default=None, help="Live V4L2/OpenCV camera index (e.g. 0 on RK3566)")
    ap.add_argument("--mock-frames", type=int, default=0, help="Generate N mock frames for offline pipeline testing")
    ap.add_argument("--target-frames", type=int, default=300, help="Target real frames to keep (recommended: 200-500)")
    ap.add_argument("--out-dir", type=Path, default=Path("output/day1_real_camera"), help="Working & export directory")
    ap.add_argument("--teacher-onnx", type=Path, default=DEFAULT_TEACHER_ONNX, help="Synthetic YOLO11n teacher ONNX")
    ap.add_argument("--conf-threshold", type=float, default=0.30, help="Auto-label teacher confidence threshold")
    ap.add_argument("--synthetic-replay-dir", type=Path, default=None, help="Optional synthetic YOLO dataset for replay mix")
    ap.add_argument("--base-weights", default="yolo11n.pt", help="Ultralytics starting checkpoint for fine-tuning")
    ap.add_argument("--epochs", type=int, default=25, help="Fine-tuning epochs")
    ap.add_argument("--batch", type=int, default=32, help="Fine-tuning batch size")
    ap.add_argument("--device", default="0", help="Torch/Ultralytics device ('0' for GPU, 'cpu' for CPU)")
    ap.add_argument("--stop-after-review", action="store_true", help="Stop after writing review_sheet.html for human QC")
    ap.add_argument("--dry-run", action="store_true", help="Run ingest/autolabel/dataset/RKNN-staging without GPU training")
    ap.add_argument("--compile-rknn", action="store_true", help="Invoke rknn-toolkit2 compiler (Linux x86_64 venv)")
    args = ap.parse_args(argv)

    out_dir = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    ingest = ingest_or_capture_frames(
        out_dir / "raw_frames",
        source_dir=args.source_dir,
        camera_index=args.camera_index,
        mock_frames=args.mock_frames,
        target_frames=args.target_frames,
    )
    autolabel = autolabel_frames_and_build_review(
        ingest["frames"],
        out_dir,
        teacher_onnx=args.teacher_onnx,
        conf_threshold=args.conf_threshold,
    )
    ds_info = prepare_yolo_and_calib_dataset(
        autolabel["records"],
        out_dir,
        synthetic_replay_dir=args.synthetic_replay_dir,
    )

    if args.stop_after_review:
        train_res: dict[str, Any] = {"stopped_after_review": True, "review_html": autolabel["review_html"]}
    else:
        train_res = finetune_and_export(
            out_dir,
            ds_info,
            base_weights=args.base_weights,
            epochs=args.epochs,
            batch=args.batch,
            device=args.device,
            dry_run=args.dry_run,
            compile_rknn=args.compile_rknn,
        )

    manifest = {
        "schema": "microduck-day1-real-camera-v1",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "ingest": {k: v for k, v in ingest.items() if k != "frames"},
        "autolabel": {k: v for k, v in autolabel.items() if k != "records"},
        "dataset": ds_info,
        "training_and_export": train_res,
    }
    man_path = out_dir / "day1_camera_manifest.json"
    man_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(manifest, indent=2))
    print(f"\nWrote Day-1 Real-Camera manifest -> {man_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
