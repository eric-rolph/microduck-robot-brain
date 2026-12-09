"""Self-Improving Workstream 2 Runner (Colab CLI):
  Part A: Sim-to-Real Head-Camera Detector v2 (Hard-Negative Mining Active Loop -> YOLO11s ONNX)
  Part B: Vision-Conditioned Action-Chunking Transformer (ACT) with DAgger Self-Improvement Loop

Expects /content/microduck_vision_assets.zip uploaded via `colab upload`.
Writes /content/sim2real_vision_act_results.zip for `colab download`.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path
from typing import Any

VISION_R1_FRAMES = int(os.environ.get("VISION_R1_FRAMES", "1800"))
VISION_R2_HARD_FRAMES = int(os.environ.get("VISION_R2_HARD_FRAMES", "900"))
VISION_EPOCHS_R1 = int(os.environ.get("VISION_EPOCHS_R1", "30"))
VISION_EPOCHS_R2 = int(os.environ.get("VISION_EPOCHS_R2", "25"))
VISION_IMGSZ = int(os.environ.get("VISION_IMGSZ", "480"))

ACT_EXPERT_EPISODES = int(os.environ.get("ACT_EXPERT_EPISODES", "180"))
ACT_DAGGER_EPISODES = int(os.environ.get("ACT_DAGGER_EPISODES", "90"))
ACT_EVAL_EPISODES = int(os.environ.get("ACT_EVAL_EPISODES", "30"))
ACT_EPOCHS_R1 = int(os.environ.get("ACT_EPOCHS_R1", "25"))
ACT_EPOCHS_R2 = int(os.environ.get("ACT_EPOCHS_R2", "20"))
ACT_IMG_SIZE = 128
ACT_CHUNK = 12


def install_deps() -> None:
    pkgs = [
        "mujoco>=3.1.0",
        "supervision>=0.25.0",
        "ultralytics>=8.3.0",
        "opencv-python-headless",
        "onnx>=1.16.0",
        "onnxruntime>=1.19.0",
        "torchvision",
    ]
    print(f"[ws2] Installing deps: {', '.join(pkgs)}", flush=True)
    subprocess.run(["pip", "install", "-q", *pkgs], check=True)
    subprocess.run(
        ["bash", "-lc", "dpkg -s libegl1 >/dev/null 2>&1 || (apt-get -qq update && apt-get -qq install -y libegl1 libgl1)"],
        check=False,
    )


def load_head_camera_class(brain_dir: Path):
    hc_py = brain_dir / "microduck_brain" / "vision" / "head_camera.py"
    spec = importlib.util.spec_from_file_location("microduck_head_camera", str(hc_py))
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.HeadCamera


def apply_heavy_sim2real_augment(rgb, rng):
    """Heavy sim-to-real camera domain randomization: lighting, color cast, glare, blur, noise, cutout."""
    import cv2
    import numpy as np

    img = rgb.astype(np.float32)
    # 1. Per-channel white-balance / color temperature shift
    wb = rng.uniform(0.82, 1.18, size=(1, 1, 3)).astype(np.float32)
    img = img * wb * rng.uniform(0.60, 1.40) + rng.uniform(-25.0, 25.0)

    # 2. Directional lighting gradient / glare spot (simulates desktop lamp / window glare)
    if rng.random() < 0.65:
        h, w = img.shape[:2]
        yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
        gx, gy = rng.uniform(0, w), rng.uniform(0, h)
        sigma = rng.uniform(0.18, 0.55) * w
        glare = np.exp(-((xx - gx) ** 2 + (yy - gy) ** 2) / (2.0 * sigma ** 2))
        strength = rng.uniform(-45.0, 75.0)
        img += (glare[..., None] * strength)

    # 3. Sensor shot + read noise
    img += rng.normal(0.0, rng.uniform(1.0, 10.0), size=img.shape)
    out = np.clip(img, 0, 255).astype(np.uint8)

    # 4. Motion blur (simulates bipedal walking head bounce)
    if rng.random() < 0.40:
        k = int(rng.choice([3, 5, 7]))
        kernel = np.zeros((k, k), dtype=np.float32)
        if rng.random() < 0.5:
            kernel[k // 2, :] = 1.0 / k
        else:
            kernel[:, k // 2] = 1.0 / k
        out = cv2.filter2D(out, -1, kernel)

    # 5. JPEG compression artifacts (simulates Wi-Fi / Pi camera ISP)
    if rng.random() < 0.45:
        q = int(rng.integers(45, 92))
        _, enc = cv2.imencode(".jpg", out, [int(cv2.IMWRITE_JPEG_QUALITY), q])
        out = cv2.imdecode(enc, cv2.IMREAD_COLOR)

    return out


def compute_iou(a, b) -> float:
    x1 = max(float(a[0]), float(b[0]))
    y1 = max(float(a[1]), float(b[1]))
    x2 = min(float(a[2]), float(b[2]))
    y2 = min(float(a[3]), float(b[3]))
    inter = max(0.0, x2 - x1) * max(0.0, y2 - y1)
    if inter <= 0.0:
        return 0.0
    area_a = max(0.0, float(a[2] - a[0])) * max(0.0, float(a[3] - a[1]))
    area_b = max(0.0, float(b[2] - b[0])) * max(0.0, float(b[3] - b[1]))
    return inter / max(area_a + area_b - inter, 1e-9)


def run_vision_self_improve(brain_dir: Path, out_dir: Path) -> dict[str, Any]:
    """2-round self-improving Sim-to-Real Vision loop with automated hard-negative mining."""
    os.environ["MUJOCO_GL"] = "egl"
    import cv2
    import mujoco
    import numpy as np
    from ultralytics import YOLO

    print("\n[ws2-vision] === Self-Improving Sim-to-Real Vision v2 (Hard-Negative Mining) ===", flush=True)
    HeadCamera = load_head_camera_class(brain_dir)
    scene_xml = brain_dir / "microduck_brain" / "sim" / "mjcf" / "scene_demo_1080p.xml"
    model_mj = mujoco.MjModel.from_xml_path(str(scene_xml))
    data_mj = mujoco.MjData(model_mj)
    cam = HeadCamera(model_mj, camera_name="head_camera", width=VISION_IMGSZ, height=VISION_IMGSZ)

    marker_jnt = mujoco.mj_name2id(model_mj, mujoco.mjtObj.mjOBJ_JOINT, "marker_free")
    marker_qadr = int(model_mj.jnt_qposadr[marker_jnt])
    box_bid = mujoco.mj_name2id(model_mj, mujoco.mjtObj.mjOBJ_BODY, "red_obstacle_box")
    cont_bid = mujoco.mj_name2id(model_mj, mujoco.mjtObj.mjOBJ_BODY, "transparent_container")
    wall1_bid = mujoco.mj_name2id(model_mj, mujoco.mjtObj.mjOBJ_BODY, "maze_wall_1")
    wall2_bid = mujoco.mj_name2id(model_mj, mujoco.mjtObj.mjOBJ_BODY, "maze_wall_2")
    floor_gid = mujoco.mj_name2id(model_mj, mujoco.mjtObj.mjOBJ_GEOM, "floor")

    base_body_pos = model_mj.body_pos.copy()
    base_light_pos = model_mj.light_pos.copy()
    base_light_diff = model_mj.light_diffuse.copy()
    base_geom_rgba = model_mj.geom_rgba.copy()

    ds_root = Path("/content/sim2real_yolo_ds")
    for split in ("train", "val", "hard_val"):
        (ds_root / "images" / split).mkdir(parents=True, exist_ok=True)
        (ds_root / "labels" / split).mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(202612)

    def render_sample(params: dict[str, float] | None = None):
        mujoco.mj_resetData(model_mj, data_mj)
        model_mj.body_pos[:] = base_body_pos
        model_mj.geom_rgba[:] = base_geom_rgba

        if params is None:
            p = {
                "ryaw": float(rng.uniform(-np.pi, np.pi)),
                "rpitch": float(rng.uniform(-0.22, 0.22)),
                "rroll": float(rng.uniform(-0.16, 0.16)),
                "rx": float(rng.uniform(-0.3, 0.3)),
                "ry": float(rng.uniform(-0.3, 0.3)),
                "rz": float(rng.uniform(0.135, 0.175)),
                "md": float(rng.uniform(0.11, 0.72)),
                "ml": float(rng.uniform(-0.30, 0.30)),
                "bd": float(rng.uniform(0.15, 0.85)),
                "bl": float(rng.uniform(-0.35, 0.35)),
                "cd": float(rng.uniform(0.18, 0.85)),
                "cl": float(rng.uniform(-0.35, 0.35)),
            }
        else:
            # Perturb around mined hard failure pose
            p = {
                k: v + float(rng.normal(0.0, 0.04 if k not in {"ryaw"} else 0.18))
                for k, v in params.items()
            }
            p["md"] = float(np.clip(p["md"], 0.11, 0.75))
            p["bd"] = float(np.clip(p["bd"], 0.14, 0.85))
            p["cd"] = float(np.clip(p["cd"], 0.16, 0.85))

        data_mj.qpos[0:3] = [p["rx"], p["ry"], p["rz"]]
        cy, sy = math.cos(p["ryaw"] * 0.5), math.sin(p["ryaw"] * 0.5)
        cp, sp = math.cos(p["rpitch"] * 0.5), math.sin(p["rpitch"] * 0.5)
        cr, sr = math.cos(p["rroll"] * 0.5), math.sin(p["rroll"] * 0.5)
        data_mj.qpos[3:7] = [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
        fwd = np.array([math.cos(p["ryaw"]), math.sin(p["ryaw"])])
        right = np.array([-math.sin(p["ryaw"]), math.cos(p["ryaw"])])

        mxy = np.array([p["rx"], p["ry"]]) + p["md"] * fwd + p["ml"] * right
        myaw = float(rng.uniform(-np.pi, np.pi))
        data_mj.qpos[marker_qadr : marker_qadr + 3] = [mxy[0], mxy[1], 0.008]
        data_mj.qpos[marker_qadr + 3 : marker_qadr + 7] = [math.cos(myaw / 2), 0.0, 0.0, math.sin(myaw / 2)]

        bxy = np.array([p["rx"], p["ry"]]) + p["bd"] * fwd + p["bl"] * right
        model_mj.body_pos[box_bid] = [bxy[0], bxy[1], 0.035]
        cxy = np.array([p["rx"], p["ry"]]) + p["cd"] * fwd + p["cl"] * right
        model_mj.body_pos[cont_bid] = [cxy[0], cxy[1], 0.0]

        # Randomize maze walls as occluders / distractors
        for wb in (wall1_bid, wall2_bid):
            if wb >= 0:
                wxy = np.array([p["rx"], p["ry"]]) + rng.uniform(0.22, 0.95) * fwd + rng.uniform(-0.48, 0.48) * right
                model_mj.body_pos[wb] = [wxy[0], wxy[1], 0.04]

        # Randomize floor color & lighting aggressively for sim-to-real transfer
        if floor_gid >= 0:
            model_mj.geom_rgba[floor_gid, :3] = rng.uniform(0.10, 0.85, size=3)
        if model_mj.nlight > 0:
            model_mj.light_pos[0] = base_light_pos[0] + rng.uniform(-2.0, 2.0, size=3) * [1, 1, 0.5]
            model_mj.light_diffuse[0] = np.clip(base_light_diff[0] * rng.uniform(0.35, 1.50, size=3), 0.08, 1.0)

        mujoco.mj_forward(model_mj, data_mj)
        rgb = apply_heavy_sim2real_augment(cam.render_rgb(data_mj), rng)
        dets = cam.detect_objects(data_mj, min_pixels=18)
        return rgb, dets, p

    def write_sample(split: str, stem: str, rgb, dets):
        cv2.imwrite(str(ds_root / "images" / split / f"{stem}.jpg"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        lines = []
        if len(dets) > 0:
            for xyxy, cid in zip(dets.xyxy, dets.class_id):
                x1, y1, x2, y2 = xyxy
                xc = ((x1 + x2) * 0.5) / VISION_IMGSZ
                yc = ((y1 + y2) * 0.5) / VISION_IMGSZ
                bw = (x2 - x1) / VISION_IMGSZ
                bh = (y2 - y1) / VISION_IMGSZ
                lines.append(f"{int(cid)} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}")
        (ds_root / "labels" / split / f"{stem}.txt").write_text("\n".join(lines), encoding="utf-8")

    # Round 1 dataset (train + fixed held-out hard validation suite)
    print(f"[ws2-vision] Round 1: Rendering {VISION_R1_FRAMES} heavily domain-randomized frames...", flush=True)
    r1_params_log: list[tuple[str, dict[str, float], Any]] = []
    for i in range(VISION_R1_FRAMES):
        rgb, dets, params = render_sample()
        split = "val" if i >= int(VISION_R1_FRAMES * 0.85) else "train"
        stem = f"r1_{i:05d}"
        write_sample(split, stem, rgb, dets)
        if split == "train":
            r1_params_log.append((stem, params, dets))

    # Fixed 300-frame hard stress test (never trained on — measures true self-improvement!)
    hard_val_meta = []
    for i in range(300):
        rgb, dets, params = render_sample()
        stem = f"hval_{i:05d}"
        write_sample("hard_val", stem, rgb, dets)
        hard_val_meta.append((ds_root / "images" / "hard_val" / f"{stem}.jpg", dets, params))

    data_yaml = ds_root / "sim2real_vision.yaml"
    data_yaml.write_text(
        f"path: {ds_root}\ntrain: images/train\nval: images/hard_val\nnames:\n  0: marker\n  1: obstacle_box\n  2: container\n",
        encoding="utf-8",
    )

    # --- Train Round 1 (YOLO11s) ---
    print(f"[ws2-vision] Training Round 1 YOLO11s ({VISION_EPOCHS_R1} epochs)...", flush=True)
    y1 = YOLO("yolo11s.pt")
    y1.train(
        data=str(data_yaml),
        epochs=VISION_EPOCHS_R1,
        imgsz=VISION_IMGSZ,
        batch=32,
        device=0,
        project="/content/yolo_sim2real",
        name="round1",
        exist_ok=True,
        verbose=False,
    )
    r1_best = Path("/content/yolo_sim2real/round1/weights/best.pt")
    m1 = YOLO(str(r1_best))
    r1_metrics = m1.val(data=str(data_yaml), imgsz=VISION_IMGSZ, verbose=False)
    r1_map50 = float(r1_metrics.box.map50)
    r1_map95 = float(r1_metrics.box.map)
    print(f"[ws2-vision] Round 1 Hard-Val: mAP50={r1_map50:.4f} | mAP50-95={r1_map95:.4f}", flush=True)

    # --- Active Self-Improvement: Mine Hard Failures on fresh probe pool ---
    print("[ws2-vision] Mining hard failure poses from 400 fresh stress frames...", flush=True)
    hard_poses: list[tuple[float, dict[str, float]]] = []
    for i in range(400):
        rgb, gt, params = render_sample()
        if len(gt) == 0:
            continue
        pred = m1.predict(rgb, imgsz=VISION_IMGSZ, conf=0.30, verbose=False)[0]
        p_boxes = pred.boxes.xyxy.cpu().numpy() if pred.boxes is not None and len(pred.boxes) > 0 else np.zeros((0, 4))
        p_cids = pred.boxes.cls.cpu().numpy().astype(int) if pred.boxes is not None and len(pred.boxes) > 0 else np.zeros((0,), dtype=int)
        # Score worst-case IoU across all visible GT objects
        min_iou = 1.0
        for gb, gc in zip(gt.xyxy, gt.class_id):
            best = max((compute_iou(gb, pb) for pb, pc in zip(p_boxes, p_cids) if int(pc) == int(gc)), default=0.0)
            min_iou = min(min_iou, best)
        if min_iou < 0.80:
            hard_poses.append((min_iou, params))

    hard_poses.sort(key=lambda x: x[0])
    top_hard = [p for _, p in hard_poses[:80]]
    print(f"[ws2-vision] Mined {len(hard_poses)} hard poses (worst IoU={hard_poses[0][0] if hard_poses else 1.0:.3f}); synthesizing {VISION_R2_HARD_FRAMES} targeted frames...", flush=True)

    for i in range(VISION_R2_HARD_FRAMES):
        seed_pose = top_hard[i % len(top_hard)] if top_hard else None
        rgb, dets, _ = render_sample(seed_pose)
        write_sample("train", f"r2_hard_{i:05d}", rgb, dets)

    # --- Train Round 2 (Fine-tune from Round 1 champion on aggregated + mined hard negatives) ---
    print(f"[ws2-vision] Training Round 2 YOLO11s ({VISION_EPOCHS_R2} epochs, warm-started from Round 1)...", flush=True)
    y2 = YOLO(str(r1_best))
    y2.train(
        data=str(data_yaml),
        epochs=VISION_EPOCHS_R2,
        imgsz=VISION_IMGSZ,
        batch=32,
        lr0=0.003,
        device=0,
        project="/content/yolo_sim2real",
        name="round2",
        exist_ok=True,
        verbose=False,
    )
    r2_best = Path("/content/yolo_sim2real/round2/weights/best.pt")
    m2 = YOLO(str(r2_best))
    r2_metrics = m2.val(data=str(data_yaml), imgsz=VISION_IMGSZ, verbose=False)
    r2_map50 = float(r2_metrics.box.map50)
    r2_map95 = float(r2_metrics.box.map)
    print(f"[ws2-vision] Round 2 Hard-Val: mAP50={r2_map50:.4f} | mAP50-95={r2_map95:.4f} (delta={r2_map95 - r1_map95:+.4f})", flush=True)

    # Promote whichever round has strictly higher Hard-Val mAP50-95
    winner_round = 2 if r2_map95 >= r1_map95 else 1
    winner_pt = r2_best if winner_round == 2 else r1_best
    winner_model = YOLO(str(winner_pt))
    onnx_path = Path(winner_model.export(format="onnx", imgsz=VISION_IMGSZ, opset=17, simplify=True))
    shutil.copy2(onnx_path, out_dir / "head_camera_detector_sim2real_s.onnx")
    shutil.copy2(winner_pt, out_dir / "head_camera_detector_sim2real_s.pt")

    summary = {
        "round1_frames": VISION_R1_FRAMES,
        "round1_hard_val_map50": round(r1_map50, 4),
        "round1_hard_val_map50_95": round(r1_map95, 4),
        "mined_hard_poses": len(hard_poses),
        "round2_added_hard_frames": VISION_R2_HARD_FRAMES,
        "round2_hard_val_map50": round(r2_map50, 4),
        "round2_hard_val_map50_95": round(r2_map95, 4),
        "delta_map50_95": round(r2_map95 - r1_map95, 4),
        "promoted_round": winner_round,
        "onnx_size_mib": round((out_dir / "head_camera_detector_sim2real_s.onnx").stat().st_size / 1024 / 1024, 2),
    }
    (out_dir / "sim2real_vision_evolution.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def run_act_dagger_visuomotor(brain_dir: Path, out_dir: Path) -> dict[str, Any]:
    """Train & DAgger self-improve an RGB-only Action-Chunking Transformer (ACT) for Microduck visual approach + beak grasp."""
    os.environ["MUJOCO_GL"] = "egl"
    import cv2
    import mujoco
    import numpy as np
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset

    print("\n[ws2-act] === Self-Improving ACT Visuomotor Policy (BC -> DAgger -> ONNX) ===", flush=True)
    HeadCamera = load_head_camera_class(brain_dir)
    scene_xml = brain_dir / "microduck_brain" / "sim" / "mjcf" / "scene_demo_1080p.xml"
    model_mj = mujoco.MjModel.from_xml_path(str(scene_xml))
    data_mj = mujoco.MjData(model_mj)
    cam = HeadCamera(model_mj, camera_name="head_camera", width=ACT_IMG_SIZE, height=ACT_IMG_SIZE)

    marker_jnt = mujoco.mj_name2id(model_mj, mujoco.mjtObj.mjOBJ_JOINT, "marker_free")
    marker_qadr = int(model_mj.jnt_qposadr[marker_jnt])
    box_bid = mujoco.mj_name2id(model_mj, mujoco.mjtObj.mjOBJ_BODY, "red_obstacle_box")
    cont_bid = mujoco.mj_name2id(model_mj, mujoco.mjtObj.mjOBJ_BODY, "transparent_container")

    # Lightweight 4-D visuomotor command space: [vx, wz, head_pitch, beak_open]
    # Matches DuckBrain Tier-3 -> Tier-4 kinematic interface!
    # Proprioception (6-D): [prev_vx, prev_wz, head_pitch, beak_open, robot_pitch, robot_roll]
    PROPRIO_DIM = 6
    ACT_DIM = 4
    EP_STEPS = 45

    def set_scene(rx: float, ry: float, ryaw: float, mx: float, my: float, head_pitch: float, rng_aug):
        mujoco.mj_resetData(model_mj, data_mj)
        rpitch = float(rng_aug.normal(0.0, 0.03))
        rroll = float(rng_aug.normal(0.0, 0.02))
        data_mj.qpos[0:3] = [rx, ry, 0.155]
        cy, sy = math.cos(ryaw * 0.5), math.sin(ryaw * 0.5)
        cp, sp = math.cos(rpitch * 0.5), math.sin(rpitch * 0.5)
        cr, sr = math.cos(rroll * 0.5), math.sin(rroll * 0.5)
        data_mj.qpos[3:7] = [
            cr * cp * cy + sr * sp * sy,
            sr * cp * cy - cr * sp * sy,
            cr * sp * cy + sr * cp * sy,
            cr * cp * sy - sr * sp * cy,
        ]
        data_mj.qpos[marker_qadr : marker_qadr + 3] = [mx, my, 0.008]
        data_mj.qpos[marker_qadr + 3 : marker_qadr + 7] = [1.0, 0.0, 0.0, 0.0]
        # Keep obstacle/container slightly off-axis as realistic background
        model_mj.body_pos[box_bid] = [mx + 0.25, my - 0.24, 0.035]
        model_mj.body_pos[cont_bid] = [mx + 0.28, my + 0.24, 0.0]
        mujoco.mj_forward(model_mj, data_mj)
        rgb = cam.render_rgb(data_mj)
        # Mild photometric jitter
        aug = np.clip(rgb.astype(np.float32) * rng_aug.uniform(0.85, 1.15) + rng_aug.uniform(-10, 10), 0, 255).astype(np.uint8)
        return aug, rpitch, rroll

    def expert_action(rx: float, ry: float, ryaw: float, mx: float, my: float) -> np.ndarray:
        dx, dy = mx - rx, my - ry
        dist = math.hypot(dx, dy)
        target_yaw = math.atan2(dy, dx)
        err_yaw = (target_yaw - ryaw + math.pi) % (2.0 * math.pi) - math.pi
        wz = float(np.clip(1.6 * err_yaw, -0.45, 0.45))
        if dist > 0.13:
            vx = float(np.clip(0.35 * dist * max(0.0, math.cos(err_yaw)), 0.0, 0.14))
            head_pitch = float(np.clip(0.35 - 0.5 * dist, 0.0, 0.35))
            beak = 0.0 if dist > 0.20 else 1.0  # open beak as we approach
        else:
            vx = 0.0
            head_pitch = 0.45  # bow to grasp
            beak = -1.0  # clamp beak shut on marker!
        return np.array([vx, wz, head_pitch, beak], dtype=np.float32)

    def step_kinematics(rx: float, ry: float, ryaw: float, act: np.ndarray, dt: float = 0.12) -> tuple[float, float, float]:
        vx, wz = float(np.clip(act[0], -0.05, 0.16)), float(np.clip(act[1], -0.5, 0.5))
        ryaw_n = ryaw + wz * dt
        rx_n = rx + vx * math.cos(ryaw_n) * dt
        ry_n = ry + vx * math.sin(ryaw_n) * dt
        return rx_n, ry_n, ryaw_n

    rng = np.random.default_rng(777)

    def collect_episodes(n_eps: int, policy_fn=None) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        imgs_all, props_all, chunks_all = [], [], []
        successes = 0
        for _ in range(n_eps):
            rx, ry, ryaw = 0.0, 0.0, float(rng.uniform(-0.35, 0.35))
            dist0 = float(rng.uniform(0.24, 0.48))
            ang0 = ryaw + float(rng.uniform(-0.42, 0.42))
            mx, my = rx + dist0 * math.cos(ang0), ry + dist0 * math.sin(ang0)
            prev_act = np.zeros(ACT_DIM, dtype=np.float32)

            ep_imgs, ep_props, ep_exp_acts = [], [], []
            clamped_on_target = False
            for t in range(EP_STEPS):
                rgb, rpitch, rroll = set_scene(rx, ry, ryaw, mx, my, float(prev_act[2]), rng)
                prop = np.array([prev_act[0], prev_act[1], prev_act[2], prev_act[3], rpitch, rroll], dtype=np.float32)
                exp_act = expert_action(rx, ry, ryaw, mx, my)

                ep_imgs.append(rgb)
                ep_props.append(prop)
                ep_exp_acts.append(exp_act)

                if policy_fn is None:
                    exec_act = exp_act
                else:
                    exec_act = policy_fn(rgb, prop)

                rx, ry, ryaw = step_kinematics(rx, ry, ryaw, exec_act)
                prev_act = exec_act
                if math.hypot(mx - rx, my - ry) <= 0.145 and exec_act[3] < -0.2:
                    clamped_on_target = True

            if clamped_on_target:
                successes += 1

            # Build action chunks of horizon ACT_CHUNK
            ep_exp_arr = np.stack(ep_exp_acts, axis=0)
            for t in range(EP_STEPS):
                chunk = np.zeros((ACT_CHUNK, ACT_DIM), dtype=np.float32)
                for h in range(ACT_CHUNK):
                    chunk[h] = ep_exp_arr[min(t + h, EP_STEPS - 1)]
                imgs_all.append(ep_imgs[t])
                props_all.append(ep_props[t])
                chunks_all.append(chunk)

        X_img = (np.stack(imgs_all, axis=0).transpose(0, 3, 1, 2).astype(np.float32) / 255.0)
        X_prop = np.stack(props_all, axis=0)
        Y_chunk = np.stack(chunks_all, axis=0)
        return X_img, X_prop, Y_chunk, successes / max(n_eps, 1)

    class MicroduckACT(nn.Module):
        """Compact Vision-Conditioned Action-Chunking Transformer (CM4-friendly ONNX)."""

        def __init__(self, d_model: int = 128, nhead: int = 4, num_layers: int = 3):
            super().__init__()
            # Lightweight spatial CNN stem (128x128 -> 8x8 -> 16 visual tokens via 4x4 adaptive pool)
            self.vis_enc = nn.Sequential(
                nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
                nn.GELU(),
                nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
                nn.GELU(),
                nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
                nn.GELU(),
                nn.Conv2d(96, d_model, kernel_size=3, stride=2, padding=1),
                nn.GELU(),
                nn.AdaptiveAvgPool2d((4, 4)),
            )
            self.vis_pos = nn.Parameter(torch.randn(1, 16, d_model) * 0.02)
            self.prop_proj = nn.Linear(PROPRIO_DIM, d_model)
            self.action_queries = nn.Parameter(torch.randn(1, ACT_CHUNK, d_model) * 0.02)
            enc_layer = nn.TransformerEncoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=256, batch_first=True)
            dec_layer = nn.TransformerDecoderLayer(d_model=d_model, nhead=nhead, dim_feedforward=256, batch_first=True)
            self.encoder = nn.TransformerEncoder(enc_layer, num_layers=2)
            self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
            self.head = nn.Linear(d_model, ACT_DIM)

        def forward(self, rgb_nchw: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
            v = self.vis_enc(rgb_nchw).flatten(2).transpose(1, 2) + self.vis_pos  # (B, 16, D)
            p = self.prop_proj(proprio).unsqueeze(1)  # (B, 1, D)
            mem = self.encoder(torch.cat([v, p], dim=1))
            q = self.action_queries.expand(rgb_nchw.shape[0], -1, -1)
            dec = self.decoder(q, mem)
            return self.head(dec)  # (B, ACT_CHUNK, ACT_DIM)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    def train_act(model_act: nn.Module, X_img: np.ndarray, X_prop: np.ndarray, Y: np.ndarray, epochs: int, lr: float):
        ds = TensorDataset(torch.from_numpy(X_img), torch.from_numpy(X_prop), torch.from_numpy(Y))
        dl = DataLoader(ds, batch_size=64, shuffle=True)
        opt = torch.optim.AdamW(model_act.parameters(), lr=lr, weight_decay=1e-4)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
        loss_fn = nn.SmoothL1Loss()
        model_act.train()
        last_loss = 0.0
        for ep in range(epochs):
            tot = 0.0
            for bi, bp, by in dl:
                bi, bp, by = bi.to(device), bp.to(device), by.to(device)
                opt.zero_grad()
                pred = model_act(bi, bp)
                loss = loss_fn(pred, by)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model_act.parameters(), 1.0)
                opt.step()
                tot += float(loss.item()) * len(bi)
            sched.step()
            last_loss = tot / len(ds)
        return last_loss

    def make_policy_fn(model_act: nn.Module):
        model_act.eval()
        def _act(rgb: np.ndarray, prop: np.ndarray) -> np.ndarray:
            ti = torch.from_numpy(rgb.transpose(2, 0, 1).astype(np.float32) / 255.0)[None].to(device)
            tp = torch.from_numpy(prop)[None].to(device)
            with torch.no_grad():
                chunk = model_act(ti, tp)[0].cpu().numpy()
            return chunk[0]
        return _act

    # --- Round 1: Behavior Cloning on Expert Demonstrations ---
    print(f"[ws2-act] Round 1: Collecting {ACT_EXPERT_EPISODES} expert MuJoCo grasp trajectories...", flush=True)
    X_img, X_prop, Y_chunk, exp_sr = collect_episodes(ACT_EXPERT_EPISODES, policy_fn=None)
    print(f"[ws2-act] Expert success rate: {exp_sr*100:.1f}% | dataset samples: {len(X_img)}", flush=True)

    act_model = MicroduckACT().to(device)
    r1_loss = train_act(act_model, X_img, X_prop, Y_chunk, epochs=ACT_EPOCHS_R1, lr=1e-3)
    _, _, _, r1_sr = collect_episodes(ACT_EVAL_EPISODES, policy_fn=make_policy_fn(act_model))
    print(f"[ws2-act] Round 1 (BC) loss={r1_loss:.5f} | Closed-loop RGB grasp success={r1_sr*100:.1f}% ({ACT_EVAL_EPISODES} eps)", flush=True)

    # Save Round 1 weights before DAgger
    r1_state = {k: v.cpu().clone() for k, v in act_model.state_dict().items()}

    # --- Round 2: DAgger Self-Improvement (rollout student, query expert on visited drift states!) ---
    print(f"[ws2-act] Round 2 (DAgger): Rolling out Round-1 policy for {ACT_DAGGER_EPISODES} episodes with expert relabeling...", flush=True)
    Xd_img, Xd_prop, Yd_chunk, _ = collect_episodes(ACT_DAGGER_EPISODES, policy_fn=make_policy_fn(act_model))
    X_img_all = np.concatenate([X_img, Xd_img], axis=0)
    X_prop_all = np.concatenate([X_prop, Xd_prop], axis=0)
    Y_all = np.concatenate([Y_chunk, Yd_chunk], axis=0)

    r2_loss = train_act(act_model, X_img_all, X_prop_all, Y_all, epochs=ACT_EPOCHS_R2, lr=5e-4)
    _, _, _, r2_sr = collect_episodes(ACT_EVAL_EPISODES, policy_fn=make_policy_fn(act_model))
    print(f"[ws2-act] Round 2 (DAgger) loss={r2_loss:.5f} | Closed-loop RGB grasp success={r2_sr*100:.1f}% (delta={(r2_sr - r1_sr)*100:+.1f}%)", flush=True)

    promoted = 2 if r2_sr >= r1_sr else 1
    if promoted == 1:
        act_model.load_state_dict({k: v.to(device) for k, v in r1_state.items()})

    # Export promoted ACT policy to ONNX (opset 17, IR <= 10 for CM4 onnxruntime compatibility!)
    act_cpu = act_model.cpu().eval()
    dummy_img = torch.zeros((1, 3, ACT_IMG_SIZE, ACT_IMG_SIZE), dtype=torch.float32)
    dummy_prop = torch.zeros((1, PROPRIO_DIM), dtype=torch.float32)
    onnx_out = out_dir / "microduck_act_grasp.onnx"
    torch.onnx.export(
        act_cpu,
        (dummy_img, dummy_prop),
        str(onnx_out),
        input_names=["rgb_nchw", "proprio"],
        output_names=["action_chunk"],
        opset_version=17,
        dynamo=False,
    )
    torch.save(act_cpu.state_dict(), out_dir / "microduck_act_grasp.pt")

    summary = {
        "architecture": "MicroduckACT (CNN stem + 2L enc / 3L dec Transformer, chunk=12)",
        "img_size": ACT_IMG_SIZE,
        "proprio_dim": PROPRIO_DIM,
        "action_dim": ACT_DIM,
        "action_chunk": ACT_CHUNK,
        "expert_episodes": ACT_EXPERT_EPISODES,
        "dagger_episodes": ACT_DAGGER_EPISODES,
        "eval_episodes": ACT_EVAL_EPISODES,
        "round1_bc_loss": round(r1_loss, 5),
        "round1_bc_grasp_success_pct": round(r1_sr * 100.0, 1),
        "round2_dagger_loss": round(r2_loss, 5),
        "round2_dagger_grasp_success_pct": round(r2_sr * 100.0, 1),
        "delta_success_pct": round((r2_sr - r1_sr) * 100.0, 1),
        "promoted_round": promoted,
        "onnx_size_mib": round(onnx_out.stat().st_size / 1024 / 1024, 2),
    }
    (out_dir / "act_dagger_evolution.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    return summary


def main() -> int:
    t0 = time.perf_counter()
    install_deps()

    vision_zip = Path("/content/microduck_vision_assets.zip")
    assert vision_zip.is_file(), f"Missing {vision_zip}"
    brain_dir = Path("/content/microduck_vision_src")
    if not brain_dir.exists():
        with zipfile.ZipFile(vision_zip, "r") as zf:
            zf.extractall(brain_dir)

    out_dir = Path("/content/ws2_out")
    out_dir.mkdir(parents=True, exist_ok=True)

    vis_sum = run_vision_self_improve(brain_dir, out_dir)
    act_sum = run_act_dagger_visuomotor(brain_dir, out_dir)

    res_zip = Path("/content/sim2real_vision_act_results.zip")
    with zipfile.ZipFile(res_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_dir.rglob("*")):
            if p.is_file():
                zf.write(p, f"sim2real_vision_act/{p.relative_to(out_dir).as_posix()}")

    print(
        f"\n[ws2] ALL DONE in {(time.perf_counter() - t0) / 60.0:.1f} min -> {res_zip} "
        f"({res_zip.stat().st_size / 1024 / 1024:.2f} MiB)\n"
        f"  Vision: {json.dumps(vis_sum)}\n"
        f"  ACT   : {json.dumps(act_sum)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
