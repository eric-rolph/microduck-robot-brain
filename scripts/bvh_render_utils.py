"""Shared 50 Hz BVH forward-kinematics and MuJoCo human-stick-figure rendering utilities."""

from __future__ import annotations

import math
from pathlib import Path
import subprocess

import mujoco
import numpy as np


def _write_frame(proc: subprocess.Popen, rgb: np.ndarray) -> None:
    """Write one RGB uint8 frame to an active ffmpeg rawvideo stdin pipe."""
    assert proc.stdin is not None
    proc.stdin.write(np.ascontiguousarray(rgb, dtype=np.uint8).tobytes())


def _parse_bvh_50hz(
    bvh_path: Path, max_duration_s: float = 5.5, *, start_s: float = 0.0
) -> tuple[np.ndarray, tuple[int, ...], list[str], np.ndarray]:
    """Unwrapped 50 Hz BVH FK supporting arbitrary start_s + smoothed live root heading yaw."""
    lines = bvh_path.read_text(encoding="utf-8", errors="ignore").splitlines()
    names: list[str] = []
    parents: list[int] = []
    offsets: list[np.ndarray] = []
    channels: list[list[str]] = []
    stack: list[int] = []
    in_end = False
    i = 0
    while i < len(lines):
        toks = lines[i].strip().split()
        i += 1
        if not toks:
            continue
        kw = toks[0].upper()
        if kw in ("ROOT", "JOINT"):
            idx = len(names)
            names.append(toks[1])
            parents.append(stack[-1] if stack else -1)
            offsets.append(np.zeros(3, dtype=np.float64))
            channels.append([])
            stack.append(idx)
            in_end = False
        elif kw == "END":
            in_end = True
            stack.append(-999)
        elif kw == "OFFSET" and not in_end and stack:
            offsets[stack[-1]] = np.array([float(toks[1]), float(toks[2]), float(toks[3])], dtype=np.float64)
        elif kw == "CHANNELS" and not in_end and stack:
            n_ch = int(toks[1])
            channels[stack[-1]] = toks[2 : 2 + n_ch]
        elif kw == "}":
            if stack:
                popped = stack.pop()
                if popped == -999:
                    in_end = False
        elif kw == "MOTION":
            break

    frame_time = 1.0 / 30.0
    motion_rows: list[list[float]] = []
    while i < len(lines):
        ln = lines[i].strip()
        i += 1
        if not ln:
            continue
        if ln.startswith("Frame Time:"):
            frame_time = float(ln.split(":")[1].strip())
        elif ln.startswith("Frames:"):
            continue
        else:
            vals = [float(x) for x in ln.split()]
            if vals:
                motion_rows.append(vals)

    motion_all = np.asarray(motion_rows, dtype=np.float64)
    f0 = max(0, min(len(motion_all) - 10, int(round(start_s / frame_time))))
    f1 = min(len(motion_all), f0 + int(round((max_duration_s + 0.5) / frame_time)))
    motion = motion_all[f0:f1].copy()

    flat_ch = [ch.upper() for j_chs in channels for ch in j_chs]
    for ci, cname in enumerate(flat_ch):
        if "ROTATION" in cname and ci < motion.shape[1]:
            motion[:, ci] = np.unwrap(motion[:, ci], period=360.0)

    n_raw = len(motion)
    dur = min(max_duration_s, (n_raw - 1) * frame_time)
    t_50 = np.arange(0.0, dur + 1e-6, 0.02)
    t_raw = np.arange(n_raw, dtype=np.float64) * frame_time
    motion_50 = np.empty((len(t_50), motion.shape[1]), dtype=np.float64)
    for c in range(motion.shape[1]):
        motion_50[:, c] = np.interp(t_50, t_raw, motion[:, c])

    max_off = max(float(np.linalg.norm(o)) for o in offsets)
    scale = 0.01 if max_off > 5.0 else 1.0
    offsets_m = [o * scale for o in offsets]

    def _rot_axis(axis: str, deg: float) -> np.ndarray:
        r = math.radians(deg)
        c, s = math.cos(r), math.sin(r)
        if axis == "X":
            return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]])
        if axis == "Y":
            return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]])
        return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])

    n_frames = len(motion_50)
    n_joints = len(names)
    pos_y_up = np.zeros((n_frames, n_joints, 3), dtype=np.float64)
    for f in range(n_frames):
        row = motion_50[f]
        ch_i = 0
        g_pos = [np.zeros(3)] * n_joints
        g_rot = [np.eye(3)] * n_joints
        for j in range(n_joints):
            local_t = offsets_m[j].copy()
            local_r = np.eye(3)
            for ch in channels[j]:
                v = row[ch_i]
                ch_i += 1
                u = ch.upper()
                if u == "XPOSITION":
                    local_t[0] = v * scale
                elif u == "YPOSITION":
                    local_t[1] = v * scale
                elif u == "ZPOSITION":
                    local_t[2] = v * scale
                elif u == "XROTATION":
                    local_r = local_r @ _rot_axis("X", v)
                elif u == "YROTATION":
                    local_r = local_r @ _rot_axis("Y", v)
                elif u == "ZROTATION":
                    local_r = local_r @ _rot_axis("Z", v)
            p = parents[j]
            if p < 0:
                g_pos[j] = local_t
                g_rot[j] = local_r
            else:
                g_pos[j] = g_pos[p] + g_rot[p] @ local_t
                g_rot[j] = g_rot[p] @ local_r
            pos_y_up[f, j] = g_pos[j]

    pos_z = np.stack([pos_y_up[:, :, 2], pos_y_up[:, :, 0], pos_y_up[:, :, 1]], axis=-1)
    pos_z[:, :, 2] -= float(np.percentile(pos_z[:, :, 2], 1.5))
    pos_z[:, :, 0] -= float(pos_z[0, 0, 0])
    pos_z[:, :, 1] -= float(pos_z[0, 0, 1])

    hips_xy = pos_z[:, 0, :2]
    dxy = np.gradient(hips_xy, axis=0)
    k_win = 15
    ker = np.ones(k_win) / k_win
    dx_s = np.convolve(dxy[:, 0], ker, mode="same")
    dy_s = np.convolve(dxy[:, 1], ker, mode="same")
    yaw_deg = np.degrees(np.unwrap(np.arctan2(dy_s, dx_s)))
    return pos_z.astype(np.float32), tuple(parents), names, yaw_deg.astype(np.float32)


def _pose_human_model(
    model: mujoco.MjModel,
    j_gids: list[tuple[int, int]],
    b_gids: list[tuple[int, int, int]],
    pts: np.ndarray,
) -> None:
    for j, gid in j_gids:
        model.geom_pos[gid] = pts[j]
    z_axis = np.array([0.0, 0.0, 1.0], dtype=np.float64)
    for p, j, gid in b_gids:
        a = pts[p].astype(np.float64)
        b = pts[j].astype(np.float64)
        d = b - a
        length = float(np.linalg.norm(d))
        model.geom_pos[gid] = 0.5 * (a + b)
        model.geom_size[gid, 1] = max(0.005, 0.5 * length)
        if length > 1e-5:
            u = d / length
            dot = float(np.clip(np.dot(z_axis, u), -1.0, 1.0))
            if dot > 0.9999:
                model.geom_quat[gid] = [1.0, 0.0, 0.0, 0.0]
            elif dot < -0.9999:
                model.geom_quat[gid] = [0.0, 1.0, 0.0, 0.0]
            else:
                cr = np.cross(z_axis, u)
                q = np.array([1.0 + dot, cr[0], cr[1], cr[2]], dtype=np.float64)
                model.geom_quat[gid] = q / np.linalg.norm(q)
