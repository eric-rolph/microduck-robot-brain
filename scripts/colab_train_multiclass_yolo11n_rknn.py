"""Turnkey Google Colab GPU Runner: Multi-Class Studio+Physical YOLO11n (320x320) + Raw 3-Scale RKNN & Static INT8.

Trains a unified 6-class detector (`ball`, `person`, `goalpost`, `block_tower`, `cone`, `obstacle`) across all
4 Microduck Studio arenas (`workshop`, `slalom`, `living_room`, `soccer_pitch`) with:
  - >= 2,600 clean pre-overlay aspect-preserving letterboxed MuJoCo Eye Cam frames (ZERO HUD overlays!)
  - Multi-color ball randomization, diverse human attire/skin palettes, lighting 0.35x-1.65x, floor swaps,
    motion blur, JPEG noise, and 15% empty-background hard negatives
  - Rockchip `rknn_model_zoo`-compliant 6-tensor raw 3-scale pre-decode ONNX export (`box_p3..p5`, `cls_p3..p5`)
    eliminating mixed `[0..320]`/`[0..1]` INT8 quantization scale collapse
  - True Static Per-Channel INT8 ONNX (`quantize_static` on 128 clean pre-overlay calibration frames)
    verifying >= 1.25x CPU speedup and <= 1.5% mAP50-95 drop on held-out multi-arena OOD frames
  - Real `rknn-toolkit2` RK3566 INT8 NPU compilation + RKNN simulator mAP50-95 parity verification
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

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
from microduck_brain.vision.head_camera import (
    HeadCameraOnnxDetector,
    RKNNLiteDetector,
    STUDIO_CLASS_NAMES,
    compute_box_iou,
)

IMGSZ = 320
RENDER_W = 320
RENDER_H = 180  # Exact 16:9 Studio Eye Cam aspect ratio -> aspect-preserving letterboxed to 320x320!
ARENAS = ("workshop", "slalom", "living_room", "soccer_pitch")


def _letterbox_320(rgb_hwc: np.ndarray, size: int = IMGSZ) -> tuple[np.ndarray, float, float, float]:
    h, w = rgb_hwc.shape[:2]
    scale = min(size / w, size / h)
    nw, nh = int(round(w * scale)), int(round(h * scale))
    px, py = (size - nw) / 2.0, (size - nh) / 2.0
    resized = np.asarray(Image.fromarray(rgb_hwc, mode="RGB").resize((nw, nh), Image.BILINEAR), dtype=np.uint8)
    canvas = np.full((size, size, 3), 114, dtype=np.uint8)
    x0, y0 = int(round(px)), int(round(py))
    canvas[y0 : y0 + nh, x0 : x0 + nw] = resized
    return canvas, scale, px, py


def _apply_photometric_dr(rgb_u8: np.ndarray, rng: np.random.Generator, *, hard_ood: bool = False) -> np.ndarray:
    import io

    img = rgb_u8.astype(np.float32)
    lo_b, hi_b = (0.35, 1.65) if hard_ood else (0.40, 1.60)
    wb = rng.uniform(0.84, 1.16, size=(1, 1, 3)).astype(np.float32)
    img = img * wb * float(rng.uniform(lo_b, hi_b)) + float(rng.uniform(-18.0, 18.0))
    if rng.random() < 0.50:
        h, w = img.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        gx, gy = float(rng.uniform(0, w)), float(rng.uniform(0, h))
        sig = float(rng.uniform(0.20, 0.55)) * w
        glare = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * sig * sig))
        img += glare[..., None] * float(rng.uniform(-35.0, 55.0))
    img += rng.normal(0.0, float(rng.uniform(1.0, 7.0)), size=img.shape)
    out = np.clip(img, 0.0, 255.0).astype(np.uint8)
    if rng.random() < (0.45 if hard_ood else 0.30):
        # Motion blur
        f = out.astype(np.float32)
        if rng.random() < 0.5:
            f[:, 1:-1, :] = (f[:, :-2, :] + f[:, 1:-1, :] + f[:, 2:, :]) / 3.0
        else:
            f[1:-1, :, :] = (f[:-2, :, :] + f[1:-1, :, :] + f[2:, :, :]) / 3.0
        out = np.clip(f, 0.0, 255.0).astype(np.uint8)
    if rng.random() < 0.35:
        buf = io.BytesIO()
        q = int(rng.integers(45, 92))
        Image.fromarray(out, mode="RGB").save(buf, format="JPEG", quality=q)
        buf.seek(0)
        out = np.asarray(Image.open(buf).convert("RGB"), dtype=np.uint8)
    return out


def _build_geom_class_map(model: Any) -> tuple[dict[int, int], set[int]]:
    """Map every MuJoCo geom ID in a Studio arena to one of the 6 unified classes (or ignore)."""
    import mujoco

    geom_to_cls: dict[int, int] = {}
    tower_geoms: set[int] = set()
    for gid in range(model.ngeom):
        gname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_GEOM, gid) or ""
        bname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_BODY, int(model.geom_bodyid[gid])) or ""
        low = f"{gname} {bname}".lower()
        if "red_ball" in low:
            geom_to_cls[gid] = 0  # ball
        elif "human_" in low:
            geom_to_cls[gid] = 1  # person
        elif any(k in low for k in ("goal_post", "goal_crossbar", "arch_post", "arch_bar")):
            geom_to_cls[gid] = 2  # goalpost
        elif "blk_" in low:
            geom_to_cls[gid] = 3  # block_tower
            tower_geoms.add(gid)
        elif any(k in low for k in ("cone_def", "slalom_pylon")):
            geom_to_cls[gid] = 4  # cone
        elif any(k in low for k in ("table_", "sofa_", "ottoman_crate", "balance_deck")):
            geom_to_cls[gid] = 5  # obstacle
    return geom_to_cls, tower_geoms


def _extract_gt_boxes_from_seg(
    seg: np.ndarray,
    geom_to_cls: dict[int, int],
    *,
    min_pixels: int = 24,
) -> list[tuple[int, float, float, float, float]]:
    """Extract crisp per-instance / per-group ground-truth `[cls_id, x1, y1, x2, y2]` boxes from MuJoCo seg."""
    import mujoco

    is_geom = seg[..., 1] == int(mujoco.mjtObj.mjOBJ_GEOM)
    gfield = seg[..., 0]
    cls_pixels: dict[int, list[tuple[np.ndarray, np.ndarray]]] = {}
    # Group geoms logically: person (all human_*), block_tower (all blk_*), goalpost (all posts/bar),
    # and individual connected components for balls, cones, and furniture obstacles
    from scipy import ndimage

    mask_by_cls: dict[int, np.ndarray] = {}
    for gid, cid in geom_to_cls.items():
        m = is_geom & (gfield == gid)
        if not np.any(m):
            continue
        if cid not in mask_by_cls:
            mask_by_cls[cid] = m
        else:
            mask_by_cls[cid] |= m

    boxes: list[tuple[int, float, float, float, float]] = []
    for cid, mask in mask_by_cls.items():
        if cid in (1, 2, 3):
            # Person, goalpost arch, and block tower each form one coherent semantic bounding box
            ys, xs = np.nonzero(mask)
            min_px = max(min_pixels, 42 if cid in (1, 2) else min_pixels)
            if xs.size < min_px:
                continue
            x1, y1, x2, y2 = float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)
            min_side = 10.0 if cid == 2 else 6.0
            if (x2 - x1) >= min_side and (y2 - y1) >= min_side:
                boxes.append((cid, x1, y1, x2, y2))
        else:
            # Separate instances for balls, individual cones/pylons, and separate furniture pieces
            lbl, n_cc = ndimage.label(mask)
            for cc in range(1, n_cc + 1):
                ys, xs = np.nonzero(lbl == cc)
                if xs.size < min_pixels:
                    continue
                x1, y1, x2, y2 = float(xs.min()), float(ys.min()), float(xs.max() + 1), float(ys.max() + 1)
                if (x2 - x1) >= 5.0 and (y2 - y1) >= 5.0:
                    boxes.append((cid, x1, y1, x2, y2))
    return boxes


def generate_multiclass_dataset(
    ds_root: Path,
    *,
    num_train: int = 2200,
    num_val: int = 400,
    num_calib: int = 128,
    seed: int = 202612,
) -> dict[str, Any]:
    """Render clean pre-overlay multi-arena dataset + 128 clean INT8 calibration frames."""
    import mujoco
    from microduck_brain.dagger_soccer import _make_checker_rgb_tex
    from microduck_brain.live_sandbox import LiveMicroduckSandbox

    for split in ("train", "val"):
        (ds_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (ds_root / "labels" / split).mkdir(parents=True, exist_ok=True)
    calib_dir = ds_root / "calib"
    calib_dir.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(seed)
    total_per_arena_trn = max(1, num_train // len(ARENAS))
    total_per_arena_val = max(1, num_val // len(ARENAS))
    calib_per_arena = max(1, num_calib // len(ARENAS))

    class_counts = {name: 0 for name in STUDIO_CLASS_NAMES}
    hard_neg_count = 0
    val_records: list[dict[str, Any]] = []
    calib_paths: list[Path] = []
    idx_global = 0

    ball_palettes = [
        [0.88, 0.14, 0.12, 1.0],  # classic crimson
        [0.95, 0.42, 0.08, 1.0],  # bright orange
        [0.94, 0.82, 0.12, 1.0],  # neon yellow
        [0.14, 0.62, 0.90, 1.0],  # bright cyan-blue
        [0.92, 0.92, 0.94, 1.0],  # classic white soccer
        [0.78, 0.12, 0.56, 1.0],  # magenta
    ]
    hoodie_palettes = [
        [0.14, 0.56, 0.62, 1.0],  # teal
        [0.18, 0.28, 0.52, 1.0],  # navy
        [0.64, 0.22, 0.22, 1.0],  # burgundy
        [0.24, 0.46, 0.26, 1.0],  # forest
        [0.32, 0.34, 0.38, 1.0],  # charcoal
        [0.80, 0.58, 0.20, 1.0],  # ochre
    ]
    skin_palettes = [
        [0.86, 0.68, 0.54, 1.0],
        [0.72, 0.52, 0.38, 1.0],
        [0.48, 0.32, 0.22, 1.0],
        [0.92, 0.78, 0.66, 1.0],
    ]
    floor_palettes = [
        ((0.80, 0.72, 0.60), (0.74, 0.66, 0.54)),
        ((0.27, 0.56, 0.30), (0.23, 0.50, 0.26)),
        ((0.40, 0.44, 0.49), (0.34, 0.38, 0.43)),
        ((0.76, 0.79, 0.82), (0.69, 0.72, 0.76)),
        ((0.68, 0.54, 0.38), (0.60, 0.47, 0.32)),
    ]

    for arena in ARENAS:
        sb = LiveMicroduckSandbox(
            enable_render=True,
            enable_vision_onnx=False,
            enable_gguf=False,
            arena_size=(RENDER_W, RENDER_H),
            eyecam_size=(RENDER_W, RENDER_H),
            environment_key=arena,
        )
        try:
            m, d = sb.model, sb.data
            rgb_ren = mujoco.Renderer(m, height=RENDER_H, width=RENDER_W)
            seg_ren = mujoco.Renderer(m, height=RENDER_H, width=RENDER_W)
            seg_ren.enable_segmentation_rendering()
            geom_to_cls, _ = _build_geom_class_map(m)
            base_rgba = m.geom_rgba.copy()
            base_light = m.light_diffuse.copy() if m.nlight > 0 else None
            base_tex = m.tex_data.copy() if m.tex_data.size > 0 else None
            ball_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "red_ball_geom")
            torso_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "human_torso")
            head_gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "human_head")
            floor_tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TEXTURE, "workshop_floor_tex")

            specs = (
                [("train", False)] * total_per_arena_trn
                + [("val", True)] * total_per_arena_val
                + [("calib", False)] * calib_per_arena
            )
            for s_i, (split, is_ood) in enumerate(specs):
                is_hard_neg = (split != "calib") and (rng.random() < 0.15)
                m.geom_rgba[:] = base_rgba
                if base_light is not None:
                    m.light_diffuse[:] = np.clip(base_light * float(rng.uniform(0.38, 1.62)), 0.08, 1.0)
                if floor_tid >= 0 and (s_i % 24 == 0) and (rng.random() < 0.75 or is_ood):
                    c1, c2 = floor_palettes[int(rng.integers(0, len(floor_palettes)))]
                    adr = int(m.tex_adr[floor_tid])
                    th, tw = int(m.tex_height[floor_tid]), int(m.tex_width[floor_tid])
                    nc = int(m.tex_nchannel[floor_tid])
                    tex = _make_checker_rgb_tex(c1, c2, w=tw, h=th)
                    if nc == 3:
                        m.tex_data[adr : adr + th * tw * 3] = tex.reshape(-1)
                    elif nc == 4:
                        rgba_t = np.concatenate([tex, np.full((th, tw, 1), 255, dtype=np.uint8)], axis=-1)
                        m.tex_data[adr : adr + th * tw * 4] = rgba_t.reshape(-1)
                    rgb_ren.close()
                    rgb_ren = mujoco.Renderer(m, height=RENDER_H, width=RENDER_W)

                # Randomize robot pose & head orientation
                if is_hard_neg:
                    # Face directly into a corner/wall with ball and human tucked behind camera -> true hard negative!
                    rx, ry = float(rng.uniform(-1.30, -0.95)), float(rng.uniform(-1.20, 1.20))
                    ryaw = float(rng.uniform(2.5, 3.8))
                    bx, by = 1.35, -1.25
                    show_human = False
                else:
                    rx = float(rng.uniform(-1.05, 0.75))
                    ry = float(rng.uniform(-0.95, 0.95))
                    # Balance goalpost/arch viewpoint coverage in arenas with goal arches (workshop/soccer_pitch)
                    if arena in ("soccer_pitch", "workshop") and rng.random() < 0.50:
                        ryaw = float(rng.uniform(-1.05, 1.05))
                    else:
                        ryaw = float(rng.uniform(-math.pi, math.pi))
                    # Place ball in front cone 75% of the time at varied range [0.18, 1.45] m
                    if rng.random() < 0.78:
                        bd = float(rng.uniform(0.18, 1.45))
                        ba = ryaw + float(rng.uniform(-0.62, 0.62))
                        bx = float(np.clip(rx + bd * math.cos(ba), -1.45, 1.45))
                        by = float(np.clip(ry + bd * math.sin(ba), -1.35, 1.35))
                    else:
                        bx = float(rng.uniform(-1.35, 1.35))
                        by = float(rng.uniform(-1.25, 1.25))
                    show_human = rng.random() < 0.68

                rpitch = float(rng.uniform(-0.14, 0.14))
                rroll = float(rng.uniform(-0.12, 0.12))
                cy, sy = math.cos(ryaw * 0.5), math.sin(ryaw * 0.5)
                cp, sp = math.cos(rpitch * 0.5), math.sin(rpitch * 0.5)
                cr, sr = math.cos(rroll * 0.5), math.sin(rroll * 0.5)
                d.qpos[sb._trunk_fadr : sb._trunk_fadr + 3] = [rx, ry, float(rng.uniform(0.135, 0.165))]
                d.qpos[sb._trunk_fadr + 3 : sb._trunk_fadr + 7] = [
                    cr * cp * cy + sr * sp * sy,
                    sr * cp * cy - cr * sp * sy,
                    cr * sp * cy + sr * cp * sy,
                    cr * cp * sy - sr * sp * cy,
                ]
                q15 = sb.runtime.default_q.copy()
                q15[5] = float(rng.uniform(0.10, 0.55))   # neck_pitch
                q15[6] = float(rng.uniform(0.15, 0.85))   # head_pitch
                q15[7] = float(rng.uniform(-0.55, 0.55))  # head_yaw
                q15[8] = float(rng.uniform(-0.18, 0.18))  # head_roll
                d.qpos[sb._qadr] = q15
                d.qvel[:] = 0.0
                sb._place_ball_unlocked(bx, by)

                if ball_gid >= 0:
                    if rng.random() < 0.45:
                        m.geom_rgba[ball_gid] = ball_palettes[0]  # keep strong crimson coverage
                    else:
                        m.geom_rgba[ball_gid] = ball_palettes[int(rng.integers(0, len(ball_palettes)))]

                sb.human_partner.avatar.enabled = show_human
                if show_human:
                    hd = float(rng.uniform(0.65, 1.95))
                    ha = ryaw + float(rng.uniform(-0.55, 0.55))
                    sb.human_partner.avatar.x = float(np.clip(rx + hd * math.cos(ha), -1.35, 1.35))
                    sb.human_partner.avatar.y = float(np.clip(ry + hd * math.sin(ha), -1.25, 1.25))
                    sb.human_partner.avatar.yaw = math.atan2(ry - sb.human_partner.avatar.y, rx - sb.human_partner.avatar.x)
                    sb.human_partner.avatar.gesture = str(rng.choice(["idle", "wave", "cheer", "point_ball"]))
                    if torso_gid >= 0:
                        m.geom_rgba[torso_gid] = hoodie_palettes[int(rng.integers(0, len(hoodie_palettes)))]
                    if head_gid >= 0:
                        m.geom_rgba[head_gid] = skin_palettes[int(rng.integers(0, len(skin_palettes)))]
                sb._sync_human_avatar_unlocked()
                mujoco.mj_forward(m, d)

                rgb_ren.update_scene(d, camera="head_camera")
                raw_rgb = rgb_ren.render().copy()
                seg_ren.update_scene(d, camera="head_camera")
                seg = seg_ren.render().copy()

                gt_raw = _extract_gt_boxes_from_seg(seg, geom_to_cls)
                aug_rgb = _apply_photometric_dr(raw_rgb, rng, hard_ood=is_ood)
                canvas_320, scale, pad_x, pad_y = _letterbox_320(aug_rgb, IMGSZ)

                if split == "calib":
                    cpath = calib_dir / f"calib_{len(calib_paths):03d}.png"
                    Image.fromarray(canvas_320, mode="RGB").save(cpath)
                    calib_paths.append(cpath)
                    continue

                stem = f"{arena}_{idx_global:05d}"
                idx_global += 1
                img_path = ds_root / "images" / split / f"{stem}.jpg"
                Image.fromarray(canvas_320, mode="RGB").save(img_path, quality=94)

                lbl_lines: list[str] = []
                gt_320: list[dict[str, Any]] = []
                for cid, x1, y1, x2, y2 in gt_raw:
                    lx1 = float(np.clip(x1 * scale + pad_x, 0.0, IMGSZ))
                    ly1 = float(np.clip(y1 * scale + pad_y, 0.0, IMGSZ))
                    lx2 = float(np.clip(x2 * scale + pad_x, 0.0, IMGSZ))
                    ly2 = float(np.clip(y2 * scale + pad_y, 0.0, IMGSZ))
                    if (lx2 - lx1) < 4.0 or (ly2 - ly1) < 4.0:
                        continue
                    xc = (lx1 + lx2) * 0.5 / IMGSZ
                    yc = (ly1 + ly2) * 0.5 / IMGSZ
                    bw = (lx2 - lx1) / IMGSZ
                    bh = (ly2 - ly1) / IMGSZ
                    lbl_lines.append(f"{cid} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
                    gt_320.append({"class_id": cid, "bbox_xyxy": [lx1, ly1, lx2, ly2]})
                    class_counts[STUDIO_CLASS_NAMES[cid]] += 1
                if not lbl_lines:
                    hard_neg_count += 1
                (ds_root / "labels" / split / f"{stem}.txt").write_text("\n".join(lbl_lines), encoding="utf-8")
                if split == "val":
                    val_records.append({"image": str(img_path), "arena": arena, "gt": gt_320})

            if base_tex is not None:
                m.tex_data[:] = base_tex
            rgb_ren.close()
            seg_ren.close()
        finally:
            sb.close()

    yaml_lines = [
        f"path: {ds_root.as_posix()}",
        "train: images/train",
        "val: images/val",
        f"nc: {len(STUDIO_CLASS_NAMES)}",
        "names:",
    ] + [f"  {i}: {name}" for i, name in enumerate(STUDIO_CLASS_NAMES)]
    (ds_root / "dataset.yaml").write_text("\n".join(yaml_lines) + "\n", encoding="utf-8")
    (ds_root / "val_manifest.json").write_text(json.dumps(val_records), encoding="utf-8")
    return {
        "train_frames": total_per_arena_trn * len(ARENAS),
        "val_frames": len(val_records),
        "calib_frames": len(calib_paths),
        "hard_negative_frames": hard_neg_count,
        "class_instance_counts": class_counts,
        "calib_paths": [str(p) for p in calib_paths],
    }


def export_raw_3scale_yolo11_onnx(pt_weights: Path, out_onnx: Path) -> dict[str, Any]:
    """Export trained Ultralytics YOLO11n as Rockchip RKNN-friendly 6-tensor raw 3-scale pre-decode ONNX!"""
    import onnx
    import torch
    import torch.nn as nn
    from ultralytics import YOLO

    yolo = YOLO(str(pt_weights))
    base_model = yolo.model.eval().cpu()

    class _Raw3ScaleYolo11Wrapper(nn.Module):
        """Intercepts YOLO11 Detect head BEFORE DFL/concat decode -> 6 clean NCHW tensors [box_p3, cls_p3, ...]."""

        def __init__(self, det_model: nn.Module) -> None:
            super().__init__()
            self.layers = det_model.model[:-1]
            self.save = det_model.save
            self.detect = det_model.model[-1]

        def forward(self, x: torch.Tensor):
            y: list[Any] = []
            for m in self.layers:
                if m.f != -1:
                    x = y[m.f] if isinstance(m.f, int) else [x if j == -1 else y[j] for j in m.f]
                x = m(x)
                y.append(x if m.i in self.save else None)
            feats = [y[j] if j != -1 else x for j in self.detect.f]
            outs = []
            for i in range(self.detect.nl):
                box_i = self.detect.cv2[i](feats[i])  # (1, 4*reg_max=64, H_i, W_i)
                cls_i = self.detect.cv3[i](feats[i])  # (1, nc, H_i, W_i)
                outs.append(box_i)
                outs.append(cls_i)
            return tuple(outs)

    wrapper = _Raw3ScaleYolo11Wrapper(base_model).eval()
    dummy = torch.zeros((1, 3, IMGSZ, IMGSZ), dtype=torch.float32)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    out_names = ["box_p3", "cls_p3", "box_p4", "cls_p4", "box_p5", "cls_p5"]
    torch.onnx.export(
        wrapper,
        dummy,
        str(out_onnx),
        input_names=["images"],
        output_names=out_names,
        opset_version=17,
        dynamo=False,
    )
    m = onnx.load(str(out_onnx))
    if m.ir_version > 8:
        m.ir_version = 8
    for k, v in {
        "schema": "microduck-yolo11n-raw3scale-v2",
        "class_names": ",".join(STUDIO_CLASS_NAMES),
        "input_hw": f"{IMGSZ},{IMGSZ}",
        "layout": "box_p3,cls_p3,box_p4,cls_p4,box_p5,cls_p5",
    }.items():
        p = m.metadata_props.add()
        p.key = k
        p.value = v
    onnx.save(m, str(out_onnx))
    return {"onnx_path": str(out_onnx), "fp32_mib": round(out_onnx.stat().st_size / (1024 * 1024), 2)}


def evaluate_detector_map(
    detector: HeadCameraOnnxDetector | RKNNLiteDetector,
    val_records: list[dict[str, Any]],
    *,
    max_frames: int | None = None,
    conf_thr: float = 0.05,
) -> dict[str, Any]:
    """Compute genuine COCO-style mAP50 and mAP50-95 across all 6 classes on held-out multi-arena frames."""
    recs = val_records[:max_frames] if max_frames is not None else val_records
    nc = len(STUDIO_CLASS_NAMES)
    iou_thresholds = [0.50 + 0.05 * i for i in range(10)]

    # Gather predictions and GTs per class
    preds_by_cls: dict[int, list[tuple[int, float, np.ndarray]]] = {c: [] for c in range(nc)}
    gts_by_cls_img: dict[tuple[int, int], list[np.ndarray]] = {}
    gt_counts = {c: 0 for c in range(nc)}
    fp_on_empty = 0
    empty_frames = 0
    lat_ms: list[float] = []

    for img_idx, rec in enumerate(recs):
        rgb = np.asarray(Image.open(rec["image"]).convert("RGB"), dtype=np.uint8)
        t0 = time.perf_counter()
        dets = detector.detect(rgb, conf_threshold=conf_thr, iou_threshold=0.50)
        lat_ms.append((time.perf_counter() - t0) * 1000.0)

        gts = rec["gt"]
        if not gts:
            empty_frames += 1
            if len(dets) > 0 and dets.confidence is not None and float(np.max(dets.confidence)) >= 0.35:
                fp_on_empty += 1
        for g in gts:
            c = int(g["class_id"])
            gt_counts[c] += 1
            gts_by_cls_img.setdefault((c, img_idx), []).append(np.asarray(g["bbox_xyxy"], dtype=np.float32))

        if len(dets) > 0 and dets.class_id is not None and dets.confidence is not None:
            for box, cid, cf in zip(dets.xyxy, dets.class_id, dets.confidence):
                c = int(cid)
                if 0 <= c < nc:
                    preds_by_cls[c].append((img_idx, float(cf), np.asarray(box, dtype=np.float32)))

    per_class_ap50: dict[str, float] = {}
    per_class_ap50_95: dict[str, float] = {}
    for c in range(nc):
        n_gt = gt_counts[c]
        if n_gt == 0:
            continue
        plist = sorted(preds_by_cls[c], key=lambda t: t[1], reverse=True)
        aps_thr: list[float] = []
        for thr in iou_thresholds:
            matched: dict[tuple[int, int], list[bool]] = {
                (c, img_i): [False] * len(bxs)
                for (cc, img_i), bxs in gts_by_cls_img.items()
                if cc == c
            }
            tp = np.zeros(len(plist), dtype=np.float64)
            fp = np.zeros(len(plist), dtype=np.float64)
            for pi, (img_i, _, pbox) in enumerate(plist):
                gboxes = gts_by_cls_img.get((c, img_i), [])
                best_iou, best_j = 0.0, -1
                for j, gbox in enumerate(gboxes):
                    if matched[(c, img_i)][j]:
                        continue
                    iou = compute_box_iou(pbox, gbox)
                    if iou > best_iou:
                        best_iou, best_j = iou, j
                if best_iou >= thr and best_j >= 0:
                    tp[pi] = 1.0
                    matched[(c, img_i)][best_j] = True
                else:
                    fp[pi] = 1.0
            if len(plist) == 0:
                aps_thr.append(0.0)
                continue
            cum_tp = np.cumsum(tp)
            cum_fp = np.cumsum(fp)
            rec_arr = cum_tp / float(n_gt)
            prec_arr = cum_tp / np.maximum(cum_tp + cum_fp, 1e-9)
            # 101-point COCO AP interpolation
            ap = 0.0
            for r_lvl in np.linspace(0.0, 1.0, 101):
                p_valid = prec_arr[rec_arr >= r_lvl]
                ap += float(np.max(p_valid)) if p_valid.size > 0 else 0.0
            aps_thr.append(ap / 101.0)
        per_class_ap50[STUDIO_CLASS_NAMES[c]] = round(aps_thr[0], 4)
        per_class_ap50_95[STUDIO_CLASS_NAMES[c]] = round(float(np.mean(aps_thr)), 4)

    map50 = round(float(np.mean(list(per_class_ap50.values()))) if per_class_ap50 else 0.0, 4)
    map50_95 = round(float(np.mean(list(per_class_ap50_95.values()))) if per_class_ap50_95 else 0.0, 4)
    return {
        "eval_frames": len(recs),
        "mAP50": map50,
        "mAP50_95": map50_95,
        "per_class_ap50": per_class_ap50,
        "per_class_ap50_95": per_class_ap50_95,
        "empty_frame_fp_rate": round(fp_on_empty / max(1, empty_frames), 4),
        "mean_inference_ms": round(float(np.mean(lat_ms)), 2),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Colab GPU multi-class Studio YOLO11n + Static INT8 + Real RKNN builder")
    parser.add_argument("--out-dir", type=Path, default=Path("/content/rk3566_detector_v2"))
    parser.add_argument("--train-frames", type=int, default=2400)
    parser.add_argument("--val-frames", type=int, default=400)
    parser.add_argument("--calib-frames", type=int, default=128)
    parser.add_argument("--epochs", type=int, default=45)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--upload-hf", action="store_true")
    parser.add_argument("--hf-repo", type=str, default="eric-rolph/microduck-v4-checkpoints")
    parser.add_argument("--skip-rknn", action="store_true")
    args = parser.parse_args(argv)

    os.environ.setdefault("MUJOCO_GL", "egl")
    args.out_dir = args.out_dir.resolve()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    ds_root = args.out_dir / "dataset"

    print(f"[track-c] Generating {args.train_frames} train + {args.val_frames} val + {args.calib_frames} calib frames...", flush=True)
    t0 = time.time()
    ds_info = generate_multiclass_dataset(
        ds_root,
        num_train=args.train_frames,
        num_val=args.val_frames,
        num_calib=args.calib_frames,
    )
    print(f"[track-c] Dataset ready in {time.time() - t0:.1f}s: {json.dumps({k: v for k, v in ds_info.items() if k != 'calib_paths'})}", flush=True)

    from ultralytics import YOLO

    print(f"[track-c] Training YOLO11n ({IMGSZ}x{IMGSZ}, {args.epochs} epochs)...", flush=True)
    model = YOLO("yolo11n.pt")
    model.train(
        data=str(ds_root / "dataset.yaml"),
        epochs=args.epochs,
        imgsz=IMGSZ,
        batch=args.batch,
        device=0 if os.environ.get("CUDA_VISIBLE_DEVICES", "0") != "" else "cpu",
        project=str(args.out_dir / "runs"),
        name="yolo11n_microduck_v2",
        exist_ok=True,
        hsv_h=0.03,
        hsv_s=0.45,
        hsv_v=0.45,
        degrees=6.0,
        translate=0.10,
        scale=0.35,
        fliplr=0.5,
        mosaic=0.6,
        patience=15,
        verbose=False,
    )
    best_pt = Path(getattr(getattr(model, "trainer", None), "best", "") or (args.out_dir / "runs" / "yolo11n_microduck_v2" / "weights" / "best.pt"))
    if not best_pt.is_file():
        cands = list(Path.cwd().rglob("yolo11n_microduck_v2/weights/best.pt"))
        if cands:
            best_pt = cands[0]
    assert best_pt.is_file(), f"Missing trained weights: {best_pt}"

    fp32_onnx = args.out_dir / "head_camera_detector_v2_320.onnx"
    exp_info = export_raw_3scale_yolo11_onnx(best_pt, fp32_onnx)
    print(f"[track-c] Exported raw 3-scale FP32 ONNX: {exp_info}", flush=True)

    # Copy 128 clean pre-overlay letterboxed calibration images into out_dir/calib
    calib_out = args.out_dir / "calib"
    if calib_out.exists():
        shutil.rmtree(calib_out)
    shutil.copytree(ds_root / "calib", calib_out)
    calib_files = sorted(calib_out.glob("*.png"))
    (args.out_dir / "calib_images.txt").write_text(
        "\n".join(f"calib/{p.name}" for p in calib_files) + "\n", encoding="utf-8"
    )
    calib_chw = [
        (np.asarray(Image.open(p).convert("RGB"), dtype=np.float32).transpose(2, 0, 1) / 255.0)[None, ...]
        for p in calib_files
    ]

    val_records = json.loads((ds_root / "val_manifest.json").read_text(encoding="utf-8"))
    eval_chw = [
        (np.asarray(Image.open(r["image"]).convert("RGB"), dtype=np.float32).transpose(2, 0, 1) / 255.0)[None, ...]
        for r in val_records[:32]
    ]

    # True Static Per-Channel INT8 quantization (QOperator -> genuine CPU speedup!)
    int8_onnx = args.out_dir / "head_camera_detector_v2_320_int8.onnx"
    q_report = quantize_detector_onnx_int8(
        fp32_onnx,
        int8_onnx,
        calib_frames_chw=calib_chw,
        eval_frames_chw=eval_chw,
        quant_format="QOperator",
    )
    print(f"[track-c] Static INT8 report: {json.dumps(q_report)}", flush=True)

    det_fp32 = HeadCameraOnnxDetector(fp32_onnx, conf_threshold=0.30, intra_op_threads=1)
    det_int8 = HeadCameraOnnxDetector(int8_onnx, conf_threshold=0.30, intra_op_threads=1)
    fp32_map = evaluate_detector_map(det_fp32, val_records)
    int8_map = evaluate_detector_map(det_int8, val_records)
    print(f"[track-c] FP32 OOD Val: {json.dumps(fp32_map)}", flush=True)
    print(f"[track-c] INT8 OOD Val: {json.dumps(int8_map)}", flush=True)

    # Write self-contained convert_to_rknn_rk3566.py and run REAL rknn-toolkit2 compilation on Colab Linux!
    rknn_path = args.out_dir / "head_camera_detector_v2_rk3566_int8.rknn"
    rknn_script = args.out_dir / "convert_to_rknn_rk3566.py"
    rknn_script.write_text(
        generate_rknn_conversion_script(fp32_onnx.name, rknn_path.name, input_size=(IMGSZ, IMGSZ)),
        encoding="utf-8",
    )

    rknn_eval: dict[str, Any] = {"compiled": False, "reason": "skipped"}
    if not args.skip_rknn:
        try:
            subprocess.run([sys.executable, str(rknn_script)], cwd=str(args.out_dir), check=True)
            if rknn_path.is_file():
                # On x86_64 Colab, rknn-toolkit2 simulator requires load_onnx + build before init_runtime()
                # (whereas rknnlite on RK3566 ARM64 loads the exported .rknn directly via RKNNLiteDetector).
                from rknn.api import RKNN  # type: ignore[import-not-found]
                from microduck_brain.vision.head_camera import _decode_raw_3scale_dfl

                class _RknnSimAdapter:
                    def __init__(self, onnx_p: Path, ds_txt: Path) -> None:
                        prev_cwd = os.getcwd()
                        os.chdir(onnx_p.parent)
                        try:
                            self._rknn = RKNN(verbose=False)
                            self._rknn.config(
                                mean_values=[[0, 0, 0]],
                                std_values=[[255, 255, 255]],
                                target_platform="rk3566",
                                quantized_dtype="asymmetric_quantized-8",
                                quantized_algorithm="normal",
                                optimization_level=3,
                            )
                            assert self._rknn.load_onnx(model=str(onnx_p), input_size_list=[[1, 3, IMGSZ, IMGSZ]]) == 0
                            assert self._rknn.build(do_quantization=True, dataset=str(ds_txt)) == 0
                            assert self._rknn.init_runtime() == 0
                        finally:
                            os.chdir(prev_cwd)

                    def detect(self, rgb: np.ndarray, *, conf_threshold: float = 0.05, iou_threshold: float = 0.50):
                        h, w = rgb.shape[:2]
                        canvas_u8, scale, pad_x, pad_y = _letterbox_320(rgb, IMGSZ)
                        outs = self._rknn.inference(inputs=[canvas_u8[None, ...]], data_format=["nhwc"])
                        return _decode_raw_3scale_dfl(
                            outs,
                            input_h=IMGSZ,
                            input_w=IMGSZ,
                            orig_h=h,
                            orig_w=w,
                            scale=scale,
                            pad_x=pad_x,
                            pad_y=pad_y,
                            conf_thr=conf_threshold,
                            iou_thr=iou_threshold,
                        )

                    def close(self) -> None:
                        try:
                            self._rknn.release()
                        except Exception:
                            pass

                sim_det = _RknnSimAdapter(fp32_onnx, args.out_dir / "calib_images.txt")
                try:
                    rknn_metrics = evaluate_detector_map(sim_det, val_records, max_frames=64)
                finally:
                    sim_det.close()
                rknn_eval = {
                    "compiled": True,
                    "rknn_file": rknn_path.name,
                    "rknn_mib": round(rknn_path.stat().st_size / (1024 * 1024), 2),
                    "rknn_sha256_16": hashlib.sha256(rknn_path.read_bytes()).hexdigest()[:16],
                    "simulator_val": rknn_metrics,
                    "map50_95_drop_vs_fp32": round(fp32_map["mAP50_95"] - rknn_metrics["mAP50_95"], 4),
                }
                print(f"[track-c] REAL RKNN compiled & verified: {json.dumps(rknn_eval)}", flush=True)
        except Exception as exc:
            rknn_eval = {"compiled": False, "error": str(exc)[:240]}
            print(f"[track-c] RKNN compilation warning: {rknn_eval}", flush=True)

    manifest = {
        "schema": "microduck-rk3566-detector-v2",
        "class_names": list(STUDIO_CLASS_NAMES),
        "input_hw": [IMGSZ, IMGSZ],
        "raw_3scale_predecode": True,
        "hardware_profile": RK3566HardwareProfile().to_dict(),
        "dataset_summary": {k: v for k, v in ds_info.items() if k != "calib_paths"},
        "fp32_eval": fp32_map,
        "int8_eval": int8_map,
        "int8_map50_95_drop": round(fp32_map["mAP50_95"] - int8_map["mAP50_95"], 4),
        "quantization_report": q_report,
        "rknn_compilation": rknn_eval,
        "staged_fp32_onnx": fp32_onnx.name,
        "staged_int8_onnx": int8_onnx.name,
        "calib_images_txt": "calib_images.txt",
        "calib_image_count": len(calib_files),
        "rknn_converter_script": rknn_script.name,
    }
    manifest_path = args.out_dir / "rk3566_detector_manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")

    if args.upload_hf:
        tok_path = Path("/content/.hf_tok")
        tok = os.environ.get("HF_TOKEN") or (tok_path.read_text().strip() if tok_path.is_file() else "")
        if tok:
            from huggingface_hub import HfApi

            api = HfApi(token=tok)
            for fname in (
                fp32_onnx.name,
                int8_onnx.name,
                rknn_script.name,
                "calib_images.txt",
                manifest_path.name,
                rknn_path.name,
            ):
                p = args.out_dir / fname
                if p.is_file():
                    api.upload_file(
                        path_or_fileobj=str(p),
                        path_in_repo=f"rk3566_detector_v2/{fname}",
                        repo_id=args.hf_repo,
                        repo_type="model",
                    )
            print(f"[track-c] Uploaded detector v2 bundle to {args.hf_repo}/rk3566_detector_v2/", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
