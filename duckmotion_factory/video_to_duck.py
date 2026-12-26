"""Video-to-Duck: Translate ANY Real Human Video (.mp4) -> 3D Skeleton + BVH -> Microduck BAM M6!

Pipeline (100% open Apache-2.0 stack, zero gated SMPL logins):
  1. Runs Google MediaPipe Pose Landmarker Heavy (`pose_landmarker_heavy.task`) in VIDEO
     tracking mode on the input `.mp4` to extract metric 3D `pose_world_landmarks` (33 joints)
     and 2D image landmarks `(u, v, visibility)`.
  2. Reconstructs right-handed Z-up metric 3D joint positions & orthonormal 3x3 orientations
     (`Hips`, `Chest`, `Head`, `UpperLeg_L/R`, `Foot_L/R`, `Toes_L/R`) with 2D-calibrated root
     translation, Savitzky-Golay / Butterworth smoothing, and foot-ground contact clamping.
  3. Resamples to 50 Hz and retargets onto Microduck 14-DOF BAM M6 via `dance_retarget`
     (exact `microduck_walk.xml`, `nq=21`).
  4. Exports:
     - `<stem>.bvh` (standard Z-up/Y-up human skeleton BVH for Blender/Unity/Avatar reuse)
     - `<stem>_microduck_clip.npz` (ready for `UniversalDuckMotionPlayer` / `universal_duckmotion_v3_5k.onnx`!)
     - `<stem>_pose2d.npz` (per-frame 2D landmarks & video metadata for split-screen rendering)
"""

from __future__ import annotations

import argparse
import json
import math
import sys
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

import cv2
import mediapipe as mp
import mujoco
import numpy as np
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision
from scipy.signal import butter, filtfilt

_REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (Path("/content"), Path(__file__).resolve().parent, _REPO_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

try:
    from dance_retarget import (  # noqa: E402
        CONTROL_DT_S,
        DEFAULT_POSE,
        JOINT_NAMES,
        RetargetSettings,
        retarget_dance,
    )
except ImportError:
    from duckmotion_factory.dance_retarget import (  # noqa: E402
        CONTROL_DT_S,
        DEFAULT_POSE,
        JOINT_NAMES,
        RetargetSettings,
        retarget_dance,
    )

POSE_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/pose_landmarker/"
    "pose_landmarker_heavy/float16/latest/pose_landmarker_heavy.task"
)

# MediaPipe Pose 33 landmark indices
NOSE = 0
L_EYE = 2
R_EYE = 5
L_EAR = 7
R_EAR = 8
L_SHOULDER = 11
R_SHOULDER = 12
L_HIP = 23
R_HIP = 24
L_KNEE = 25
R_KNEE = 26
L_ANKLE = 27
R_ANKLE = 28
L_HEEL = 29
R_HEEL = 30
L_FOOT_IDX = 31
R_FOOT_IDX = 32

# Right-handed orthonormal transform: OpenCV/MediaPipe (+x right, +y down, +z away)
# -> Z-up canonical (+X toward camera, +Y viewer's right, +Z up), det = +1
MP_TO_ZUP = np.array([[0.0, 0.0, -1.0], [1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)


def ensure_pose_model(model_path: Path) -> Path:
    if not model_path.is_file() or model_path.stat().st_size < 1_000_000:
        model_path.parent.mkdir(parents=True, exist_ok=True)
        print(f"[video2duck] Downloading MediaPipe Pose Landmarker Heavy -> {model_path}", flush=True)
        urllib.request.urlretrieve(POSE_MODEL_URL, str(model_path))
    return model_path


def find_stand_xml() -> Path:
    stand_dir = Path("/content/microduck_stand_xml")
    stand_zip = Path("/content/microduck_stand_xml.zip")
    if stand_zip.is_file() and not (stand_dir / "microduck_walk.xml").is_file():
        stand_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(stand_zip, "r") as zf:
            zf.extractall(stand_dir)
    if (stand_dir / "microduck_walk.xml").is_file():
        return stand_dir / "microduck_walk.xml"
    local_xml = Path(__file__).resolve().parents[1] / "microduck_brain" / "sim" / "mjcf" / "microduck_walk.xml"
    if local_xml.is_file():
        return local_xml
    raise FileNotFoundError("microduck_walk.xml not found")


def _lowpass(arr: np.ndarray, fps: float, cutoff_hz: float = 5.0) -> np.ndarray:
    if len(arr) < 15:
        return arr.copy()
    nyq = 0.5 * fps
    wn = min(0.9, max(0.02, cutoff_hz / nyq))
    b, a = butter(3, wn, btype="low")
    orig_shape = arr.shape
    flat = arr.reshape(len(arr), -1)
    out = np.empty_like(flat)
    for col in range(flat.shape[1]):
        out[:, col] = filtfilt(b, a, flat[:, col])
    return out.reshape(orig_shape)


def _safe_norm(v: np.ndarray, fallback: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    ok = n > 1e-6
    out = np.where(ok, v / np.where(ok, n, 1.0), fallback)
    return out


def _make_frame_from_up_left(up_v: np.ndarray, left_v: np.ndarray) -> np.ndarray:
    """Build right-handed 3x3 frame (T, 3, 3) with columns [fwd, left, up]."""
    T = len(up_v)
    z_axis = _safe_norm(up_v, np.broadcast_to([0.0, 0.0, 1.0], (T, 3)))
    # Project left orthogonal to up
    left_orth = left_v - np.sum(left_v * z_axis, axis=-1, keepdims=True) * z_axis
    y_axis = _safe_norm(left_orth, np.broadcast_to([0.0, 1.0, 0.0], (T, 3)))
    x_axis = np.cross(y_axis, z_axis)
    x_axis = _safe_norm(x_axis, np.broadcast_to([1.0, 0.0, 0.0], (T, 3)))
    y_axis = np.cross(z_axis, x_axis)
    return np.stack([x_axis, y_axis, z_axis], axis=-1)  # (T, 3, 3)


def _make_frame_from_fwd_left(fwd_v: np.ndarray, left_v: np.ndarray) -> np.ndarray:
    """Build right-handed 3x3 frame (T, 3, 3) with columns [fwd, left, up]."""
    T = len(fwd_v)
    x_axis = _safe_norm(fwd_v, np.broadcast_to([1.0, 0.0, 0.0], (T, 3)))
    left_orth = left_v - np.sum(left_v * x_axis, axis=-1, keepdims=True) * x_axis
    y_axis = _safe_norm(left_orth, np.broadcast_to([0.0, 1.0, 0.0], (T, 3)))
    z_axis = np.cross(x_axis, y_axis)
    z_axis = _safe_norm(z_axis, np.broadcast_to([0.0, 0.0, 1.0], (T, 3)))
    y_axis = np.cross(z_axis, x_axis)
    return np.stack([x_axis, y_axis, z_axis], axis=-1)


def _orthonormalize_rot(R: np.ndarray) -> np.ndarray:
    U, _, Vt = np.linalg.svd(R)
    Rn = U @ Vt
    dets = np.linalg.det(Rn)
    neg = dets < 0
    if np.any(neg):
        U[neg, :, -1] *= -1.0
        Rn[neg] = U[neg] @ Vt[neg]
    return Rn


def _write_simple_bvh(
    bvh_path: Path,
    positions: np.ndarray,
    rotations: np.ndarray,
    jnames: tuple[str, ...],
    dt: float,
) -> None:
    """Export a clean Z-up->Y-up human BVH file (centimeters) reusable in Blender/Unity."""
    # Inverse of Y_UP_TO_Z_UP: Z-up (X,Y,Z) -> Y-up (Y,Z,X)
    z_to_y = np.array([[0.0, 1.0, 0.0], [0.0, 0.0, 1.0], [1.0, 0.0, 0.0]], dtype=np.float64)
    pos_cm = np.einsum("ab,tjb->tja", z_to_y, positions) * 100.0
    rot_y = np.einsum("ab,tjbc,dc->tjad", z_to_y, rotations, z_to_y)

    # Hierarchical tree matching canonical joints
    # 0:Hips -> 1:Chest -> 2:Head; 0:Hips -> 3:UpperLeg_L -> 5:Foot_L -> 7:Toes_L; 0:Hips -> 4:UpperLeg_R -> 6:Foot_R -> 8:Toes_R
    idx = {n: i for i, n in enumerate(jnames)}
    p0 = pos_cm[0]

    def _mat_to_zyx_deg(R: np.ndarray) -> tuple[float, float, float]:
        # R = Rz(rz) @ Ry(ry) @ Rx(rx)
        sy = max(-1.0, min(1.0, float(-R[2, 0])))
        ry = math.asin(sy)
        if abs(abs(sy) - 1.0) > 1e-6:
            rx = math.atan2(float(R[2, 1]), float(R[2, 2]))
            rz = math.atan2(float(R[1, 0]), float(R[0, 0]))
        else:
            rx = math.atan2(float(-R[1, 2]), float(R[1, 1]))
            rz = 0.0
        return math.degrees(rz), math.degrees(ry), math.degrees(rx)

    def _off(child: str, parent: str) -> str:
        v = p0[idx[child]] - p0[idx[parent]]
        return f"{v[0]:.3f} {v[1]:.3f} {v[2]:.3f}"

    order = ["Hips", "Chest", "Head", "UpperLeg_L", "Foot_L", "Toes_L", "UpperLeg_R", "Foot_R", "Toes_R"]
    parents = {
        "Hips": None, "Chest": "Hips", "Head": "Chest",
        "UpperLeg_L": "Hips", "Foot_L": "UpperLeg_L", "Toes_L": "Foot_L",
        "UpperLeg_R": "Hips", "Foot_R": "UpperLeg_R", "Toes_R": "Foot_R",
    }
    header = f"""HIERARCHY
ROOT Hips
{{
  OFFSET 0.000 0.000 0.000
  CHANNELS 6 Xposition Yposition Zposition Zrotation Yrotation Xrotation
  JOINT Chest
  {{
    OFFSET {_off("Chest", "Hips")}
    CHANNELS 3 Zrotation Yrotation Xrotation
    JOINT Head
    {{
      OFFSET {_off("Head", "Chest")}
      CHANNELS 3 Zrotation Yrotation Xrotation
      End Site {{ OFFSET 0.000 15.000 0.000 }}
    }}
  }}
  JOINT UpperLeg_L
  {{
    OFFSET {_off("UpperLeg_L", "Hips")}
    CHANNELS 3 Zrotation Yrotation Xrotation
    JOINT Foot_L
    {{
      OFFSET {_off("Foot_L", "UpperLeg_L")}
      CHANNELS 3 Zrotation Yrotation Xrotation
      JOINT Toes_L
      {{
        OFFSET {_off("Toes_L", "Foot_L")}
        CHANNELS 3 Zrotation Yrotation Xrotation
        End Site {{ OFFSET 0.000 0.000 10.000 }}
      }}
    }}
  }}
  JOINT UpperLeg_R
  {{
    OFFSET {_off("UpperLeg_R", "Hips")}
    CHANNELS 3 Zrotation Yrotation Xrotation
    JOINT Foot_R
    {{
      OFFSET {_off("Foot_R", "UpperLeg_R")}
      CHANNELS 3 Zrotation Yrotation Xrotation
      JOINT Toes_R
      {{
        OFFSET {_off("Toes_R", "Foot_R")}
        CHANNELS 3 Zrotation Yrotation Xrotation
        End Site {{ OFFSET 0.000 0.000 10.000 }}
      }}
    }}
  }}
}}
MOTION
Frames: {len(positions)}
Frame Time: {dt:.6f}
"""
    lines = [header]
    for t in range(len(positions)):
        vals: list[str] = []
        hp = pos_cm[t, idx["Hips"]]
        vals.extend([f"{hp[0]:.3f}", f"{hp[1]:.3f}", f"{hp[2]:.3f}"])
        for name in order:
            R_w = rot_y[t, idx[name]]
            p = parents[name]
            R_loc = R_w if p is None else (rot_y[t, idx[p]].T @ R_w)
            rz, ry, rx = _mat_to_zyx_deg(R_loc)
            vals.extend([f"{rz:.3f}", f"{ry:.3f}", f"{rx:.3f}"])
        lines.append(" ".join(vals) + "\n")
    bvh_path.write_text("".join(lines), encoding="utf-8")


def extract_video_to_microduck(
    video_path: Path,
    out_dir: Path,
    *,
    max_duration_s: float = 9.0,
    start_s: float = 0.0,
    model_path: Path = Path("/content/pose_landmarker_heavy.task"),
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    ensure_pose_model(model_path)
    xml_path = find_stand_xml()

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Could not open video: {video_path}")
    src_fps = float(cap.get(cv2.CAP_PROP_FPS) or 30.0)
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_src_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    start_frame = int(round(start_s * src_fps))
    max_frames = int(round(max_duration_s * src_fps))
    if start_frame > 0:
        cap.set(cv2.CAP_PROP_POS_FRAMES, start_frame)

    base_opts = mp_python.BaseOptions(model_asset_path=str(model_path))
    opts = mp_vision.PoseLandmarkerOptions(
        base_options=base_opts,
        running_mode=mp_vision.RunningMode.VIDEO,
        num_poses=1,
        min_pose_detection_confidence=0.4,
        min_pose_presence_confidence=0.4,
        min_tracking_confidence=0.4,
    )

    world_lms: list[np.ndarray] = []
    img_lms: list[np.ndarray] = []
    valid_mask: list[bool] = []
    timestamps_s: list[float] = []

    with mp_vision.PoseLandmarker.create_from_options(opts) as detector:
        f_idx = 0
        while f_idx < max_frames:
            ok, frame_bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_img = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
            ts_ms = int(round((f_idx / src_fps) * 1000.0))
            res = detector.detect_for_video(mp_img, ts_ms)
            timestamps_s.append(f_idx / src_fps)
            if res.pose_world_landmarks and res.pose_landmarks:
                wlm = np.array([[p.x, p.y, p.z] for p in res.pose_world_landmarks[0]], dtype=np.float64)
                ilm = np.array([[p.x, p.y, p.visibility] for p in res.pose_landmarks[0]], dtype=np.float64)
                world_lms.append(wlm)
                img_lms.append(ilm)
                valid_mask.append(True)
            else:
                world_lms.append(world_lms[-1].copy() if world_lms else np.zeros((33, 3), dtype=np.float64))
                img_lms.append(img_lms[-1].copy() if img_lms else np.zeros((33, 3), dtype=np.float64))
                valid_mask.append(False)
            f_idx += 1
    cap.release()

    n_src = len(world_lms)
    det_rate = float(np.mean(valid_mask)) if valid_mask else 0.0
    print(
        f"[video2duck] {video_path.name}: {n_src} frames @ {src_fps:.2f} fps ({width}x{height}), "
        f"pose detection={det_rate*100:.1f}%",
        flush=True,
    )
    if n_src < 25 or det_rate < 0.6:
        raise RuntimeError(f"Insufficient pose detections ({det_rate*100:.1f}%) in {video_path}")

    # Interpolate any missing frames cleanly
    w_arr = np.stack(world_lms, axis=0)  # (F, 33, 3)
    i_arr = np.stack(img_lms, axis=0)  # (F, 33, 3)
    val_idx = np.where(valid_mask)[0]
    for k in range(n_src):
        if not valid_mask[k]:
            nearest = int(val_idx[np.argmin(np.abs(val_idx - k))])
            w_arr[k] = w_arr[nearest]
            i_arr[k] = i_arr[nearest]

    # Convert MediaPipe world landmarks to Z-up meters (right-handed, det=+1)
    pts_zup = np.einsum("ab,fjb->fja", MP_TO_ZUP, w_arr)  # (F, 33, 3)

    # Estimate metric root horizontal (Y_left) & vertical (Z_up) shift from 2D hip motion calibrated by torso height
    hip_2d = 0.5 * (i_arr[:, L_HIP, :2] + i_arr[:, R_HIP, :2])
    sh_2d = 0.5 * (i_arr[:, L_SHOULDER, :2] + i_arr[:, R_SHOULDER, :2])
    torso_px = np.linalg.norm((sh_2d - hip_2d) * np.array([width, height]), axis=-1)
    torso_m = np.linalg.norm(
        0.5 * (pts_zup[:, L_SHOULDER] + pts_zup[:, R_SHOULDER]) - 0.5 * (pts_zup[:, L_HIP] + pts_zup[:, R_HIP]),
        axis=-1,
    )
    m_per_px = float(np.median(torso_m / np.clip(torso_px, 20.0, None)))

    # Smooth hip 2D motion gently (8.5 Hz preserves crisp footwork & lunges!)
    hip_2d_px = hip_2d * np.array([width, height])
    hip_2d_px = _lowpass(hip_2d_px, src_fps, cutoff_hz=7.5)
    dy_root = np.clip((hip_2d_px[:, 0] - hip_2d_px[0, 0]) * m_per_px * 0.95, -1.1, 1.1)

    # Anchor lowest foot to z=0 per frame so squats/bends/foot-lifts are physically grounded!
    min_foot_z = np.minimum(
        np.minimum(pts_zup[:, L_HEEL, 2], pts_zup[:, L_FOOT_IDX, 2]),
        np.minimum(pts_zup[:, R_HEEL, 2], pts_zup[:, R_FOOT_IDX, 2]),
    )
    pts_zup[:, :, 1] += dy_root[:, None]
    pts_zup[:, :, 2] -= min_foot_z[:, None]

    # High-cutoff 9.0 Hz Butterworth preserves explosive beats/kicks while removing raw pixel jitter
    pts_zup = _lowpass(pts_zup, src_fps, cutoff_hz=9.0)

    # Resample 3D landmarks to exact 50 Hz (`CONTROL_DT_S = 0.02s`)
    src_t = np.asarray(timestamps_s, dtype=np.float64)
    n_out = int(math.floor(src_t[-1] / CONTROL_DT_S + 1e-9)) + 1
    out_t = np.arange(n_out, dtype=np.float64) * CONTROL_DT_S
    pts_50 = np.empty((n_out, 33, 3), dtype=np.float64)
    for j in range(33):
        for c in range(3):
            pts_50[:, j, c] = np.interp(out_t, src_t, pts_zup[:, j, c])

    # Build canonical 9-joint positions & orthonormal 3x3 orientations expected by `dance_retarget`
    hips = 0.5 * (pts_50[:, L_HIP] + pts_50[:, R_HIP])
    shoulders = 0.5 * (pts_50[:, L_SHOULDER] + pts_50[:, R_SHOULDER])
    chest = 0.35 * hips + 0.65 * shoulders
    ears = 0.5 * (pts_50[:, L_EAR] + pts_50[:, R_EAR])
    head = ears
    ul_l, ul_r = pts_50[:, L_HIP], pts_50[:, R_HIP]
    foot_l, foot_r = pts_50[:, L_ANKLE], pts_50[:, R_ANKLE]
    toes_l, toes_r = pts_50[:, L_FOOT_IDX], pts_50[:, R_FOOT_IDX]

    jnames = ("Hips", "Chest", "Head", "UpperLeg_L", "UpperLeg_R", "Foot_L", "Foot_R", "Toes_L", "Toes_R")
    positions = np.stack([hips, chest, head, ul_l, ul_r, foot_l, foot_r, toes_l, toes_r], axis=1)

    # Anatomical 3x3 orientation frames [fwd, left, up]
    # Use eye_mid blended with nose (eliminates downward nose-tip droop!) + clamp extreme pitch drift
    eyes = 0.5 * (pts_50[:, L_EYE] + pts_50[:, R_EYE])
    head_fwd = 0.75 * (eyes - ears) + 0.25 * (pts_50[:, NOSE] - ears)
    head_fwd[:, 2] += 0.022  # level neutral human gaze to Microduck's horizon
    R_hips = _make_frame_from_up_left(shoulders - hips, pts_50[:, L_HIP] - pts_50[:, R_HIP])
    R_chest = _make_frame_from_up_left(shoulders - hips, pts_50[:, L_SHOULDER] - pts_50[:, R_SHOULDER])
    R_head = _make_frame_from_fwd_left(head_fwd, pts_50[:, L_EAR] - pts_50[:, R_EAR])
    R_ul_l = _make_frame_from_up_left(pts_50[:, L_HIP] - pts_50[:, L_KNEE], pts_50[:, L_HIP] - pts_50[:, R_HIP])
    R_ul_r = _make_frame_from_up_left(pts_50[:, R_HIP] - pts_50[:, R_KNEE], pts_50[:, L_HIP] - pts_50[:, R_HIP])
    R_foot_l = _make_frame_from_fwd_left(pts_50[:, L_FOOT_IDX] - pts_50[:, L_HEEL], pts_50[:, L_HIP] - pts_50[:, R_HIP])
    R_foot_r = _make_frame_from_fwd_left(pts_50[:, R_FOOT_IDX] - pts_50[:, R_HEEL], pts_50[:, L_HIP] - pts_50[:, R_HIP])

    rotations = np.stack([R_hips, R_chest, R_head, R_ul_l, R_ul_r, R_foot_l, R_foot_r, R_foot_l, R_foot_r], axis=1)
    for j in range(rotations.shape[1]):
        rotations[:, j] = _orthonormalize_rot(_lowpass(rotations[:, j], 50.0, cutoff_hz=9.0))

    # Align frame-0 yaw to +X so Microduck starts cleanly facing forward
    r0_yaw = math.atan2(float(rotations[0, 0, 1, 0]), float(rotations[0, 0, 0, 0]))
    cy, sy = math.cos(-r0_yaw), math.sin(-r0_yaw)
    Rz = np.array([[cy, -sy, 0.0], [sy, cy, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    p0_xy = positions[0, 0, :2].copy()
    positions[:, :, :2] -= p0_xy[None, None, :]
    positions = np.einsum("ab,tjb->tja", Rz, positions)
    rotations = np.einsum("ab,tjbc->tjac", Rz, rotations)

    # Export standard reusable BVH
    stem = video_path.stem
    bvh_out = out_dir / f"{stem}.bvh"
    _write_simple_bvh(bvh_out, positions, rotations, jnames, CONTROL_DT_S)

    # Expressive retargeting preset (unlocked foot lift, torso lean, heading turns & 9.5 Hz crisp filter!)
    settings = RetargetSettings(
        schema="microduck-video2duck-v2-expressive",
        leg_scale=0.155,
        vertical_scale=0.155,
        support_shift=0.42,
        min_swing_clearance_m=0.036,
        foot_clearance_cap_m=0.095,
        foot_offset_scale=0.14,
        tilt_gain=0.95,
        pitch_limits_rad=(-0.48, 0.68),
        roll_limit_rad=0.35,
        head_gain=1.25,
        head_limit_rad=1.15,
        max_heading_rate_rad_s=3.8,
        max_heading_accent_rad=2.6,
        target_cutoff_hz=9.5,
        entry_hold_s=0.16,
        terminal_blend_s=0.18,
        terminal_hold_s=0.22,
        ik_iterations=28,
    )
    res = retarget_dance(positions, rotations, jnames, out_t, xml_path, settings=settings)
    qpos = np.asarray(res.qpos, dtype=np.float32)[:, :21].copy()

    # Compute exact Universal DuckMotion targets (grav_ref, foot_z_ref, root_vel_local, qvel_j)
    model = mujoco.MjModel.from_xml_path(str(xml_path))
    data = mujoco.MjData(model)
    tid = int(model.body("trunk_base").id)
    lf = int(model.site("left_foot").id)
    rf = int(model.site("right_foot").id)
    WD = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    N = len(qpos)
    grav_ref = np.zeros((N, 3), dtype=np.float32)
    foot_z_ref = np.zeros((N, 2), dtype=np.float32)
    root_vel_local = np.zeros((N, 3), dtype=np.float32)
    yaws = np.zeros(N, dtype=np.float64)
    for k in range(N):
        data.qpos[:21] = qpos[k]
        mujoco.mj_kinematics(model, data)
        R = data.xmat[tid].reshape(3, 3)
        grav_ref[k] = (R.T @ WD).astype(np.float32)
        foot_z_ref[k, 0] = float(data.site_xpos[lf][2])
        foot_z_ref[k, 1] = float(data.site_xpos[rf][2])
        yaws[k] = math.atan2(R[1, 0], R[0, 0])

    yaws_u = np.unwrap(yaws)
    dxy = np.gradient(qpos[:, :2].astype(np.float64), CONTROL_DT_S, axis=0)
    dyaw = np.gradient(yaws_u, CONTROL_DT_S)
    c, s = np.cos(yaws_u), np.sin(yaws_u)
    root_vel_local[:, 0] = np.clip(c * dxy[:, 0] + s * dxy[:, 1], -1.2, 1.2).astype(np.float32)
    root_vel_local[:, 1] = np.clip(-s * dxy[:, 0] + c * dxy[:, 1], -0.8, 0.8).astype(np.float32)
    root_vel_local[:, 2] = np.clip(dyaw, -3.5, 3.5).astype(np.float32)
    qvel_j = np.clip(np.gradient(qpos[:, 7:21].astype(np.float64), CONTROL_DT_S, axis=0), -12.0, 12.0).astype(np.float32)

    clip_npz = out_dir / f"{stem}_microduck_clip.npz"
    np.savez_compressed(
        clip_npz,
        qpos=qpos,
        qvel_j=qvel_j,
        grav_ref=grav_ref,
        foot_z_ref=foot_z_ref,
        root_vel_local=root_vel_local,
        clip_offsets=np.asarray([0, N], dtype=np.int64),
        clip_ids=np.asarray([f"video2duck_{stem}"]),
        categories=np.asarray(["video2duck"]),
        source_sets=np.asarray(["video2duck"]),
        default_pose=DEFAULT_POSE.astype(np.float32),
        joint_names=np.asarray(JOINT_NAMES),
    )

    pose2d_npz = out_dir / f"{stem}_pose2d.npz"
    np.savez_compressed(
        pose2d_npz,
        landmarks_2d=i_arr.astype(np.float32),
        src_fps=np.float32(src_fps),
        start_s=np.float32(start_s),
        width=np.int32(width),
        height=np.int32(height),
        entry_hold_s=np.float32(settings.entry_hold_s),
    )

    head_ptp = float(np.degrees(np.max(np.ptp(qpos[:, 7 + 5 : 7 + 9], axis=0))))
    leg_ptp = float(np.degrees(np.max(np.ptp(qpos[:, 7 : 7 + 5], axis=0))))
    meta = {
        "video": str(video_path.name),
        "src_fps": round(src_fps, 2),
        "src_frames": n_src,
        "pose_detection_rate": round(det_rate, 4),
        "microduck_frames_50hz": N,
        "duration_s": round(N * CONTROL_DT_S, 2),
        "head_ptp_deg": round(head_ptp, 1),
        "leg_ptp_deg": round(leg_ptp, 1),
        "bvh_path": str(bvh_out),
        "clip_npz": str(clip_npz),
        "pose2d_npz": str(pose2d_npz),
    }
    (out_dir / f"{stem}_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print(f"[video2duck] OK {stem}: {json.dumps(meta)}", flush=True)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--max-duration-s", type=float, default=9.0)
    parser.add_argument("--start-s", type=float, default=0.0)
    args = parser.parse_args()
    extract_video_to_microduck(args.video, args.out_dir, max_duration_s=args.max_duration_s, start_s=args.start_s)


if __name__ == "__main__":
    main()
