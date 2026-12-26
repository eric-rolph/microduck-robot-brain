"""Universal Multi-Dataset BVH -> Microduck 14-DOF BAM M6 Batch Retargeting Factory.

Ingests arbitrary human BVH mocap files (Bandai-Namco Motion Dataset, exptech/g1-moves,
Mixamo, LAFAN1, CMU) with automatic Euler-order decoding, unit auto-detection, canonical
Z-up alignment, and parallel 24-core contact-aware Microduck IK (`dance_retarget`), then
packs a GPU-ready `universal_mocap_bank.npz` (train + disjoint unseen zero-shot test split).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DUCKMOTION_SRC = Path(os.environ.get("MICRODUCK_DUCKMOTION_REPO", str(Path(__file__).resolve().parents[1]))) / "src"
ARENA_ROOT = ROOT / "external" / "pollen" / "microduck-arena"
ROBOT_XML = ROOT / "microduck_brain" / "sim" / "mjcf" / "microduck_walk.xml"

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(DUCKMOTION_SRC) not in sys.path:
    sys.path.insert(0, str(DUCKMOTION_SRC))

try:
    from microduck_duckmotion.dance_retarget import (  # noqa: E402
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

# Bandai-Namco canonical basis: source +Y up, +Z forward -> canonical +Z up, +X forward
Y_UP_TO_Z_UP = np.array([[0.0, 0.0, 1.0], [1.0, 0.0, 0.0], [0.0, 1.0, 0.0]], dtype=np.float64)

CANONICAL_JOINT_ALIASES: dict[str, tuple[str, ...]] = {
    "Hips": ("Hips", "hips", "Pelvis", "pelvis", "Root", "mixamorig:Hips"),
    "Chest": ("Chest", "Chest2", "Spine2", "Spine1", "Spine3", "UpperChest", "spine_02", "mixamorig:Spine2"),
    "Head": ("Head", "head", "Neck1", "mixamorig:Head"),
    "UpperLeg_L": ("UpperLeg_L", "LeftUpLeg", "LeftHip", "LeftThigh", "L_Hip", "l_thigh", "mixamorig:LeftUpLeg"),
    "UpperLeg_R": ("UpperLeg_R", "RightUpLeg", "RightHip", "RightThigh", "R_Hip", "r_thigh", "mixamorig:RightUpLeg"),
    "Foot_L": ("Foot_L", "LeftFoot", "LeftAnkle", "L_Foot", "l_foot", "mixamorig:LeftFoot"),
    "Foot_R": ("Foot_R", "RightFoot", "RightAnkle", "R_Foot", "r_foot", "mixamorig:RightFoot"),
    "Toes_L": ("Toes_L", "LeftToeBase", "LeftToe", "L_Toe", "l_toe", "mixamorig:LeftToeBase"),
    "Toes_R": ("Toes_R", "RightToeBase", "RightToe", "R_Toe", "r_toe", "mixamorig:RightToeBase"),
}


@dataclass
class ParsedBVH:
    joint_names: tuple[str, ...]
    parents: tuple[int, ...]
    offsets: np.ndarray  # (J, 3)
    channels: tuple[tuple[str, ...], ...]
    frame_time: float
    motion: np.ndarray  # (F, C)


def parse_bvh_fast(path: Path) -> ParsedBVH:
    """Fast format-agnostic BVH parser supporting arbitrary 3- or 6-channel joints and Euler orders."""
    raw = path.read_text(encoding="utf-8", errors="ignore")
    motion_idx = raw.find("MOTION")
    if motion_idx < 0:
        raise ValueError(f"No MOTION section in {path}")
    header_tokens = raw[:motion_idx].split()

    names: list[str] = []
    parents: list[int] = []
    offsets: list[list[float]] = []
    channels: list[tuple[str, ...]] = []

    stack: list[int] = []
    in_end_site = False
    i = 0
    n_tok = len(header_tokens)
    while i < n_tok:
        tok = header_tokens[i]
        if tok in ("ROOT", "JOINT"):
            j_idx = len(names)
            names.append(header_tokens[i + 1])
            parents.append(stack[-1] if stack else -1)
            offsets.append([0.0, 0.0, 0.0])
            channels.append(())
            stack.append(j_idx)
            in_end_site = False
            i += 2
        elif tok == "End" and i + 1 < n_tok and header_tokens[i + 1] == "Site":
            in_end_site = True
            stack.append(-999)
            i += 2
        elif tok == "OFFSET":
            if not in_end_site and stack and stack[-1] >= 0:
                offsets[stack[-1]] = [
                    float(header_tokens[i + 1]),
                    float(header_tokens[i + 2]),
                    float(header_tokens[i + 3]),
                ]
            i += 4
        elif tok == "CHANNELS":
            cnt = int(header_tokens[i + 1])
            ch = tuple(header_tokens[i + 2 : i + 2 + cnt])
            if not in_end_site and stack and stack[-1] >= 0:
                channels[stack[-1]] = ch
            i += 2 + cnt
        elif tok == "}":
            if stack:
                popped = stack.pop()
                if popped == -999:
                    in_end_site = False
            i += 1
        else:
            i += 1

    motion_lines = [ln.strip() for ln in raw[motion_idx:].splitlines() if ln.strip()]
    frame_count = 0
    frame_time = 1.0 / 60.0
    data_start = 1
    for idx, ln in enumerate(motion_lines):
        if ln.startswith("Frames:"):
            frame_count = int(ln.split(":", 1)[1].strip())
        elif ln.startswith("Frame Time:"):
            frame_time = float(ln.split(":", 1)[1].strip())
            data_start = idx + 1
            break

    total_ch = sum(len(c) for c in channels)
    flat = np.fromstring(" ".join(motion_lines[data_start:]), sep=" ", dtype=np.float64)
    if flat.size < frame_count * total_ch:
        frame_count = flat.size // total_ch
    motion = flat[: frame_count * total_ch].reshape(frame_count, total_ch)
    return ParsedBVH(
        joint_names=tuple(names),
        parents=tuple(parents),
        offsets=np.asarray(offsets, dtype=np.float64),
        channels=tuple(channels),
        frame_time=frame_time,
        motion=motion,
    )


def _rot_axis_batch(axis: str, angles: np.ndarray) -> np.ndarray:
    """Vectorized (T, 3, 3) rotation matrices for X/Y/Z axis."""
    c = np.cos(angles)
    s = np.sin(angles)
    R = np.zeros((len(angles), 3, 3), dtype=np.float64)
    if axis == "X":
        R[:, 0, 0] = 1.0
        R[:, 1, 1] = c
        R[:, 1, 2] = -s
        R[:, 2, 1] = s
        R[:, 2, 2] = c
    elif axis == "Y":
        R[:, 0, 0] = c
        R[:, 0, 2] = s
        R[:, 1, 1] = 1.0
        R[:, 2, 0] = -s
        R[:, 2, 2] = c
    elif axis == "Z":
        R[:, 0, 0] = c
        R[:, 0, 1] = -s
        R[:, 1, 0] = s
        R[:, 1, 1] = c
        R[:, 2, 2] = 1.0
    else:
        raise ValueError(axis)
    return R


def bvh_to_50hz_canonical(path: Path, max_duration_s: float = 10.0, start_s: float = 0.0) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], np.ndarray]:
    """Load BVH, resample to 50 Hz, run vectorized FK in Z-up meters, and alias canonical joints."""
    bvh = parse_bvh_fast(path)
    src_times = np.arange(len(bvh.motion), dtype=np.float64) * bvh.frame_time
    t_end = min(float(src_times[-1]), start_s + max_duration_s)
    if t_end - start_s < 0.8:
        raise ValueError(f"Clip too short ({t_end - start_s:.2f}s)")

    n_out = int(math.floor((t_end - start_s) / CONTROL_DT_S + 1e-9)) + 1
    times = np.arange(n_out, dtype=np.float64) * CONTROL_DT_S
    query_t = start_s + times

    # Fast channel-level resampling (unwrap Euler angles before linear interp -> smooth & 50x faster!)
    ch_names_flat: list[str] = [c for chs in bvh.channels for c in chs]
    motion_resamp = np.empty((n_out, bvh.motion.shape[1]), dtype=np.float64)
    for col, cname in enumerate(ch_names_flat):
        vals = bvh.motion[:, col]
        if cname.endswith("rotation"):
            rad = np.unwrap(np.deg2rad(vals))
            motion_resamp[:, col] = np.interp(query_t, src_times, rad)
        else:
            motion_resamp[:, col] = np.interp(query_t, src_times, vals)

    # Auto-detect units (cm vs m) from total bone offset magnitude
    rest_span = float(np.max(np.abs(bvh.offsets)))
    metres_per_unit = 0.01 if rest_span > 2.0 else 1.0

    # Vectorized FK in source frame
    J = len(bvh.joint_names)
    pos_src = np.zeros((n_out, J, 3), dtype=np.float64)
    rot_src = np.zeros((n_out, J, 3, 3), dtype=np.float64)

    col_cursor = 0
    for j in range(J):
        chs = bvh.channels[j]
        local_pos = np.broadcast_to(bvh.offsets[j] * metres_per_unit, (n_out, 3)).copy()
        local_rot = np.broadcast_to(np.eye(3, dtype=np.float64), (n_out, 3, 3)).copy()

        has_pos = any(c.endswith("position") for c in chs)
        pos_override = np.zeros((n_out, 3), dtype=np.float64)
        for c in chs:
            vec = motion_resamp[:, col_cursor]
            col_cursor += 1
            if c == "Xposition":
                pos_override[:, 0] = vec * metres_per_unit
            elif c == "Yposition":
                pos_override[:, 1] = vec * metres_per_unit
            elif c == "Zposition":
                pos_override[:, 2] = vec * metres_per_unit
            elif c == "Xrotation":
                local_rot = local_rot @ _rot_axis_batch("X", vec)
            elif c == "Yrotation":
                local_rot = local_rot @ _rot_axis_batch("Y", vec)
            elif c == "Zrotation":
                local_rot = local_rot @ _rot_axis_batch("Z", vec)

        if has_pos:
            # Bandai-Namco stores absolute local bone positions in X/Y/Zposition; standard BVH stores root pos
            local_pos = pos_override

        p = bvh.parents[j]
        if p < 0:
            pos_src[:, j] = local_pos
            rot_src[:, j] = local_rot
        else:
            pos_src[:, j] = pos_src[:, p] + np.einsum("tij,tj->ti", rot_src[:, p], local_pos)
            rot_src[:, j] = rot_src[:, p] @ local_rot

    # Convert source Y-up -> canonical Z-up
    positions = np.einsum("ab,tjb->tja", Y_UP_TO_Z_UP, pos_src)
    rotations = np.einsum("ab,tjbc,dc->tjad", Y_UP_TO_Z_UP, rot_src, Y_UP_TO_Z_UP)

    # Alias canonical landmarks onto the 9 names expected by dance_retarget.extract_human_features
    name_to_idx = {n: idx for idx, n in enumerate(bvh.joint_names)}
    out_names = list(bvh.joint_names)
    for canon, aliases in CANONICAL_JOINT_ALIASES.items():
        if canon in name_to_idx:
            continue
        for al in aliases:
            if al in name_to_idx:
                out_names[name_to_idx[al]] = canon
                break

    return positions, rotations, tuple(out_names), times


def retarget_single_bvh_worker(task: dict[str, Any]) -> dict[str, Any]:
    """Worker-process function: retarget one BVH segment onto Microduck 14-DOF BAM M6."""
    clip_id = task["clip_id"]
    bvh_path = Path(task["bvh_path"])
    start_s = float(task.get("start_s", 0.0))
    max_dur_s = float(task.get("max_dur_s", 8.0))
    category = str(task.get("category", "misc"))
    source_set = str(task.get("source_set", "unknown"))

    try:
        positions, rotations, jnames, times = bvh_to_50hz_canonical(
            bvh_path, max_duration_s=max_dur_s, start_s=start_s
        )
        # Compact, balance-shifted, duck-visible retargeting settings
        settings = RetargetSettings(
            schema="microduck-universal-duckmotion-v1",
            support_shift=0.45,
            min_swing_clearance_m=0.022,
            entry_hold_s=0.30,
            terminal_blend_s=0.30,
            terminal_hold_s=0.40,
            ik_iterations=28,
        )
        res = retarget_dance(positions, rotations, jnames, times, ROBOT_XML, settings=settings)
        qpos = np.asarray(res.qpos, dtype=np.float32)  # (N, 21)
        stance = np.asarray(res.stance, dtype=np.bool_)  # (N, 2)

        # Compute clean reference velocities, trunk gravity vector, and foot heights via MuJoCo FK
        model = mujoco.MjModel.from_xml_path(str(ROBOT_XML))
        data = mujoco.MjData(model)
        tid = int(model.body("trunk_base").id)
        lf = int(model.site("left_foot").id)
        rf = int(model.site("right_foot").id)
        WD = np.array([0.0, 0.0, -1.0], dtype=np.float64)

        N = len(qpos)
        grav_ref = np.zeros((N, 3), dtype=np.float32)
        foot_z_ref = np.zeros((N, 2), dtype=np.float32)
        root_vel_local = np.zeros((N, 3), dtype=np.float32)  # [vx_local, vy_local, yaw_rate]

        yaws = np.zeros(N, dtype=np.float64)
        for k in range(N):
            data.qpos[:] = qpos[k]
            mujoco.mj_kinematics(model, data)
            R = data.xmat[tid].reshape(3, 3)
            grav_ref[k] = (R.T @ WD).astype(np.float32)
            foot_z_ref[k, 0] = float(data.site_xpos[lf][2])
            foot_z_ref[k, 1] = float(data.site_xpos[rf][2])
            yaws[k] = math.atan2(R[1, 0], R[0, 0])

        yaws_u = np.unwrap(yaws)
        xy = qpos[:, :2].astype(np.float64)
        dxy = np.gradient(xy, CONTROL_DT_S, axis=0)
        dyaw = np.gradient(yaws_u, CONTROL_DT_S)
        c, s = np.cos(yaws_u), np.sin(yaws_u)
        root_vel_local[:, 0] = (c * dxy[:, 0] + s * dxy[:, 1]).astype(np.float32)
        root_vel_local[:, 1] = (-s * dxy[:, 0] + c * dxy[:, 1]).astype(np.float32)
        root_vel_local[:, 2] = dyaw.astype(np.float32)

        qvel_j = np.gradient(qpos[:, 7:].astype(np.float64), CONTROL_DT_S, axis=0).astype(np.float32)

        # Quality metrics for feasibility filter
        min_gz = float(np.min(grav_ref[:, 2]))
        max_gz = float(np.max(grav_ref[:, 2]))
        max_foot_lift_mm = float(np.max(foot_z_ref) * 1000.0)
        head_ptp_deg = float(np.degrees(np.max(np.ptp(qpos[:, 7 + 5 : 7 + 9], axis=0))))
        leg_ptp_deg = float(np.degrees(np.max(np.ptp(qpos[:, 7 : 7 + 5], axis=0))))
        root_disp_m = float(np.linalg.norm(qpos[-1, :2] - qpos[0, :2]))
        ik_summary = res.residuals.get("summary", {})

        # Reject severely inverted/broken clips or static non-motions
        feasible = bool(
            np.all(np.isfinite(qpos))
            and max_gz < -0.35  # stays within ~70 deg of upright (allows deep bows & lunges!)
            and (head_ptp_deg >= 4.0 or leg_ptp_deg >= 6.0 or root_disp_m >= 0.08)
        )

        return {
            "ok": True,
            "feasible": feasible,
            "clip_id": clip_id,
            "category": category,
            "source_set": source_set,
            "bvh_path": str(bvh_path),
            "start_s": start_s,
            "frames": N,
            "qpos": qpos,
            "qvel_j": qvel_j,
            "grav_ref": grav_ref,
            "foot_z_ref": foot_z_ref,
            "root_vel_local": root_vel_local,
            "stance": stance,
            "metrics": {
                "frames": N,
                "duration_s": round(N * CONTROL_DT_S, 2),
                "max_grav_z": round(max_gz, 3),
                "min_grav_z": round(min_gz, 3),
                "max_foot_lift_mm": round(max_foot_lift_mm, 1),
                "head_ptp_deg": round(head_ptp_deg, 1),
                "leg_ptp_deg": round(leg_ptp_deg, 1),
                "root_disp_m": round(root_disp_m, 3),
                "ik_p95_mm": round(float(ik_summary.get("feet_position_error_m", {}).get("p95", 0.0)) * 1000.0, 2),
            },
        }
    except Exception as exc:
        return {"ok": False, "feasible": False, "clip_id": clip_id, "error": f"{type(exc).__name__}: {exc}"}


def build_curated_task_list(raw_root: Path, *, max_per_large_cat: int = 24) -> list[dict[str, Any]]:
    """Select a rich, balanced 350-450 clip curriculum across Bandai-Namco + exptech/g1-moves."""
    tasks: list[dict[str, Any]] = []

    # 1. ALL exptech/g1-moves dance & karate captures (59 files; split long dances into 8s phrases!)
    g1_dir = raw_root / "g1_moves"
    if g1_dir.exists():
        for bvh in sorted(g1_dir.glob("*.bvh")):
            stem = bvh.stem
            cat = "g1_karate" if ("karate" in stem.lower() or "chop" in stem.lower() or "fence" in stem.lower() or stem.startswith("M_")) else "g1_dance"
            try:
                parsed = parse_bvh_fast(bvh)
                dur = len(parsed.motion) * parsed.frame_time
            except Exception:
                continue
            if dur <= 10.5:
                tasks.append({"clip_id": f"g1_{stem}", "bvh_path": str(bvh), "start_s": 0.0, "max_dur_s": 10.0, "category": cat, "source_set": "g1_moves"})
            else:
                # Up to 3 distinct 8s choreographic phrases from long dance/kata recordings
                n_seg = min(3, max(1, int(dur // 8.0)))
                stride = max(6.0, (dur - 8.0) / max(1, n_seg - 1)) if n_seg > 1 else 0.0
                for seg in range(n_seg):
                    s0 = round(seg * stride, 2)
                    tasks.append({
                        "clip_id": f"g1_{stem}_p{seg+1}",
                        "bvh_path": str(bvh),
                        "start_s": s0,
                        "max_dur_s": 8.0,
                        "category": cat,
                        "source_set": "g1_moves",
                    })

    # 2. Bandai-Namco Datasets 1 & 2: keep ALL rare/expressive categories, balanced-sample large categories
    bn_dir = raw_root / "bandai_namco"
    if bn_dir.exists():
        by_cat: dict[str, list[Path]] = {}
        for bvh in sorted(bn_dir.rglob("*.bvh")):
            parts = bvh.stem.split("_")
            cat = parts[1] if len(parts) > 2 else parts[0]
            by_cat.setdefault(cat, []).append(bvh)

        for cat, files in sorted(by_cat.items()):
            # Skip redundant hand-only arm-raise duplicates beyond 10 diverse styles
            cap = 10 if cat.startswith("raise-up") else max_per_large_cat
            if len(files) <= cap:
                chosen = files
            else:
                # Evenly spaced across all personality styles & variants!
                idxs = np.linspace(0, len(files) - 1, cap, dtype=int)
                chosen = [files[int(i)] for i in sorted(set(idxs))]
            for bvh in chosen:
                tasks.append({
                    "clip_id": f"bn_{bvh.stem}",
                    "bvh_path": str(bvh),
                    "start_s": 0.0,
                    "max_dur_s": 9.0,
                    "category": f"bn_{cat}",
                    "source_set": "bandai_namco",
                })

    return tasks


def pack_bank(items: list[dict[str, Any]], out_npz: Path) -> dict[str, Any]:
    """Pack a list of retargeted clips into a single contiguous GPU-ready .npz bank."""
    qpos_list, qvel_list, grav_list, foot_list, rvel_list, stance_list = [], [], [], [], [], []
    offsets = [0]
    clip_ids, categories, source_sets, meta_rows = [], [], [], []

    for it in items:
        qpos_list.append(it["qpos"])
        qvel_list.append(it["qvel_j"])
        grav_list.append(it["grav_ref"])
        foot_list.append(it["foot_z_ref"])
        rvel_list.append(it["root_vel_local"])
        stance_list.append(it["stance"])
        offsets.append(offsets[-1] + int(it["frames"]))
        clip_ids.append(it["clip_id"])
        categories.append(it["category"])
        source_sets.append(it["source_set"])
        meta_rows.append({"clip_id": it["clip_id"], "category": it["category"], "source_set": it["source_set"], **it["metrics"]})

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        qpos=np.concatenate(qpos_list, axis=0).astype(np.float32),
        qvel_j=np.concatenate(qvel_list, axis=0).astype(np.float32),
        grav_ref=np.concatenate(grav_list, axis=0).astype(np.float32),
        foot_z_ref=np.concatenate(foot_list, axis=0).astype(np.float32),
        root_vel_local=np.concatenate(rvel_list, axis=0).astype(np.float32),
        stance=np.concatenate(stance_list, axis=0).astype(np.uint8),
        clip_offsets=np.asarray(offsets, dtype=np.int64),
        clip_ids=np.asarray(clip_ids),
        categories=np.asarray(categories),
        source_sets=np.asarray(source_sets),
        default_pose=DEFAULT_POSE.astype(np.float32),
        joint_names=np.asarray(JOINT_NAMES),
    )
    return {
        "npz_path": str(out_npz),
        "bytes": out_npz.stat().st_size,
        "num_clips": len(items),
        "total_frames": int(offsets[-1]),
        "total_duration_min": round(offsets[-1] * CONTROL_DT_S / 60.0, 2),
        "clips": meta_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=ROOT / "data" / "raw_mocap")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "data" / "universal_duckmotion")
    parser.add_argument("--workers", type=int, default=min(16, max(1, (os.cpu_count() or 8) - 2)))
    parser.add_argument("--max-per-large-cat", type=int, default=26)
    parser.add_argument("--smoke", action="store_true", help="Test 4 clips only (2 g1_moves + 2 bandai_namco)")
    args = parser.parse_args()

    t0 = time.time()
    tasks = build_curated_task_list(args.raw_root, max_per_large_cat=args.max_per_large_cat)
    if args.smoke:
        g1_t = [t for t in tasks if t["source_set"] == "g1_moves"][:2]
        bn_t = [t for t in tasks if t["source_set"] == "bandai_namco"][:2]
        tasks = g1_t + bn_t
    print(f"[factory] Retargeting {len(tasks)} human mocap clips on {args.workers} CPU workers...", flush=True)

    results: list[dict[str, Any]] = []
    errors: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futs = [pool.submit(retarget_single_bvh_worker, t) for t in tasks]
        done_n = 0
        for fut in as_completed(futs):
            r = fut.result()
            done_n += 1
            if r["ok"] and r["feasible"]:
                results.append(r)
            else:
                errors.append({"clip_id": r["clip_id"], "ok": r["ok"], "error": r.get("error", "filtered_infeasible")})
            if done_n % 40 == 0 or done_n == len(tasks):
                print(f"[factory] {done_n}/{len(tasks)} processed | feasible={len(results)} | rejected={len(errors)} ({time.time()-t0:.1f}s)", flush=True)

    results.sort(key=lambda r: r["clip_id"])
    if args.smoke:
        print(json.dumps([{"clip_id": r["clip_id"], "category": r["category"], **r["metrics"]} for r in results], indent=2))
        if errors:
            print("ERRORS:", json.dumps(errors, indent=2))
        return

    # Deterministic stratified Train / Disjoint Held-Out Zero-Shot Split (~10% held out per category!)
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        by_cat.setdefault(r["category"], []).append(r)

    train_items, held_out_items = [], []
    for cat, items in sorted(by_cat.items()):
        if len(items) >= 5:
            # Hold out ~12% (at least 1, up to 4 per category) strictly unseen during training!
            n_ho = max(1, min(4, len(items) // 8))
            step = max(1, len(items) // n_ho)
            ho_idxs = set(range(step - 1, len(items), step)[:n_ho])
            for idx, it in enumerate(items):
                (held_out_items if idx in ho_idxs else train_items).append(it)
        else:
            train_items.extend(items)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    train_summary = pack_bank(train_items, args.out_dir / "universal_mocap_train.npz")
    held_summary = pack_bank(held_out_items, args.out_dir / "universal_mocap_held_out.npz")

    manifest = {
        "elapsed_s": round(time.time() - t0, 1),
        "total_attempted": len(tasks),
        "total_feasible": len(results),
        "total_rejected": len(errors),
        "train": {k: v for k, v in train_summary.items() if k != "clips"},
        "held_out_zero_shot": {k: v for k, v in held_summary.items() if k != "clips"},
        "categories": {cat: len(items) for cat, items in sorted(by_cat.items())},
        "rejected_samples": errors[:25],
    }
    (args.out_dir / "bank_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    (args.out_dir / "train_clips_meta.json").write_text(json.dumps(train_summary["clips"], indent=2), encoding="utf-8")
    (args.out_dir / "held_out_clips_meta.json").write_text(json.dumps(held_summary["clips"], indent=2), encoding="utf-8")
    print("\n=== UNIVERSAL MOCAP BANK BUILT ===", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
