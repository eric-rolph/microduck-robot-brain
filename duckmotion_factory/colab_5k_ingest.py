"""100%-Colab 5,000+ Clip Multi-Dataset BVH -> Microduck 14-DOF BAM M6 Retargeting Factory.

Runs completely on Colab (zero local GPU/CPU load!):
  1. Clones Bandai-Namco Motion Dataset 1 & 2 (3,077 BVH files)
  2. Clones Ubisoft LAFAN1 (77 long 30fps studio sequences via Git LFS -> ~2,000+ 7s phrases!)
  3. Downloads exptech/g1-moves (59 long dance/karate sequences -> ~170+ 8s phrases!)
  4. Parallel-retargets 5,000+ clips onto Microduck 14-DOF BAM M6 using `dance_retarget`
     (with automatic Euler decoding, unit auto-detection, Y-up->Z-up alignment, and
      feasibility filtering).
  5. Packs `universal_mocap_5k_train.npz` (~4,900+ clips) + strictly disjoint
     `universal_mocap_5k_held_out.npz` (100 unseen zero-shot clips across all 3 datasets!).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import subprocess
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

os.environ["PYTHONUNBUFFERED"] = "1"

# Ensure `/content` and repo root are on sys.path so `dance_retarget.py` imports cleanly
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


def _run(cmd: str) -> None:
    print(f"\n>>> $ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


def find_stand_robot_xml() -> Path:
    """Locate exact 14-DOF (nq=21) Microduck XML with STAND keyframe.

    Prefers uploaded `/content/microduck_stand_xml.zip` (`microduck_walk.xml`, nq=21)
    which guarantees identical geometry to our verified local retargeter.
    """
    stand_dir = Path("/content/microduck_stand_xml")
    stand_zip = Path("/content/microduck_stand_xml.zip")
    if stand_zip.is_file() and not (stand_dir / "microduck_walk.xml").is_file():
        stand_dir.mkdir(parents=True, exist_ok=True)
        with zipfile.ZipFile(stand_zip, "r") as zf:
            zf.extractall(stand_dir)
    if (stand_dir / "microduck_walk.xml").is_file():
        return stand_dir / "microduck_walk.xml"

    import mjlab_microduck

    pkg_root = Path(mjlab_microduck.__file__).resolve().parent
    for rel in (
        "robot/microduck/scene_walk.xml",
        "robot/microduck/scene_allcollisions.xml",
        "robot/microduck/scene.xml",
    ):
        cand = pkg_root / rel
        if cand.is_file() and 'name="STAND"' in cand.read_text(encoding="utf-8", errors="ignore"):
            return cand
    for cand in pkg_root.rglob("*.xml"):
        txt = cand.read_text(encoding="utf-8", errors="ignore")
        if 'name="STAND"' in txt and "trunk_base" in txt:
            return cand
    raise FileNotFoundError(f"Could not find STAND Microduck XML under {pkg_root}")


@dataclass
class ParsedBVH:
    joint_names: tuple[str, ...]
    parents: tuple[int, ...]
    offsets: np.ndarray
    channels: tuple[tuple[str, ...], ...]
    frame_time: float
    motion: np.ndarray


def parse_bvh_fast(path: Path) -> ParsedBVH:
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


def bvh_to_50hz_canonical(
    path: Path, max_duration_s: float = 8.0, start_s: float = 0.0
) -> tuple[np.ndarray, np.ndarray, tuple[str, ...], np.ndarray]:
    bvh = parse_bvh_fast(path)
    src_times = np.arange(len(bvh.motion), dtype=np.float64) * bvh.frame_time
    t_end = min(float(src_times[-1]), start_s + max_duration_s)
    if t_end - start_s < 0.8:
        raise ValueError(f"Clip too short ({t_end - start_s:.2f}s)")

    n_out = int(math.floor((t_end - start_s) / CONTROL_DT_S + 1e-9)) + 1
    times = np.arange(n_out, dtype=np.float64) * CONTROL_DT_S
    query_t = start_s + times

    ch_names_flat: list[str] = [c for chs in bvh.channels for c in chs]
    motion_resamp = np.empty((n_out, bvh.motion.shape[1]), dtype=np.float64)
    for col, cname in enumerate(ch_names_flat):
        vals = bvh.motion[:, col]
        if cname.endswith("rotation"):
            rad = np.unwrap(np.deg2rad(vals))
            motion_resamp[:, col] = np.interp(query_t, src_times, rad)
        else:
            motion_resamp[:, col] = np.interp(query_t, src_times, vals)

    rest_span = float(np.max(np.abs(bvh.offsets)))
    metres_per_unit = 0.01 if rest_span > 2.0 else 1.0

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
            local_pos = pos_override

        p = bvh.parents[j]
        if p < 0:
            pos_src[:, j] = local_pos
            rot_src[:, j] = local_rot
        else:
            pos_src[:, j] = pos_src[:, p] + np.einsum("tij,tj->ti", rot_src[:, p], local_pos)
            rot_src[:, j] = rot_src[:, p] @ local_rot

    positions = np.einsum("ab,tjb->tja", Y_UP_TO_Z_UP, pos_src)
    rotations = np.einsum("ab,tjbc,dc->tjad", Y_UP_TO_Z_UP, rot_src, Y_UP_TO_Z_UP)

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


_WORKER_MODEL: mujoco.MjModel | None = None
_WORKER_XML: Path | None = None


def _init_worker(xml_str: str) -> None:
    global _WORKER_MODEL, _WORKER_XML
    _WORKER_XML = Path(xml_str)
    _WORKER_MODEL = mujoco.MjModel.from_xml_path(xml_str)


def _retarget_worker(task: dict[str, Any]) -> dict[str, Any]:
    assert _WORKER_MODEL is not None and _WORKER_XML is not None
    clip_id = task["clip_id"]
    bvh_path = Path(task["bvh_path"])
    start_s = float(task.get("start_s", 0.0))
    max_dur_s = float(task.get("max_dur_s", 7.5))
    category = str(task.get("category", "misc"))
    source_set = str(task.get("source_set", "unknown"))

    try:
        positions, rotations, jnames, times = bvh_to_50hz_canonical(
            bvh_path, max_duration_s=max_dur_s, start_s=start_s
        )
        settings = RetargetSettings(
            schema="microduck-universal-duckmotion-v3",
            support_shift=0.45,
            min_swing_clearance_m=0.022,
            entry_hold_s=0.20,
            terminal_blend_s=0.20,
            terminal_hold_s=0.30,
            ik_iterations=24,
        )
        res = retarget_dance(positions, rotations, jnames, times, _WORKER_XML, settings=settings)
        qpos_full = np.asarray(res.qpos, dtype=np.float32)  # (N, 21+)
        qpos = qpos_full[:, :21].copy()

        model = _WORKER_MODEL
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

        nq_set = min(model.nq, qpos.shape[1])
        for k in range(N):
            data.qpos[:nq_set] = qpos[k, :nq_set]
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
        root_vel_local[:, 0] = np.clip(c * dxy[:, 0] + s * dxy[:, 1], -1.2, 1.2).astype(np.float32)
        root_vel_local[:, 1] = np.clip(-s * dxy[:, 0] + c * dxy[:, 1], -0.8, 0.8).astype(np.float32)
        root_vel_local[:, 2] = np.clip(dyaw, -3.5, 3.5).astype(np.float32)
        qvel_j = np.clip(np.gradient(qpos[:, 7:21].astype(np.float64), CONTROL_DT_S, axis=0), -12.0, 12.0).astype(np.float32)

        max_gz = float(np.max(grav_ref[:, 2]))
        head_ptp_deg = float(np.degrees(np.max(np.ptp(qpos[:, 7 + 5 : 7 + 9], axis=0))))
        leg_ptp_deg = float(np.degrees(np.max(np.ptp(qpos[:, 7 : 7 + 5], axis=0))))
        root_disp_m = float(np.linalg.norm(qpos[-1, :2] - qpos[0, :2]))

        feasible = bool(
            np.all(np.isfinite(qpos))
            and max_gz < -0.35
            and (head_ptp_deg >= 3.5 or leg_ptp_deg >= 5.0 or root_disp_m >= 0.06)
        )
        if not feasible:
            return {"ok": True, "feasible": False, "clip_id": clip_id, "error": "filtered_infeasible"}

        return {
            "ok": True,
            "feasible": True,
            "clip_id": clip_id,
            "source_file": f"{source_set}::{bvh_path.stem}",
            "category": category,
            "source_set": source_set,
            "frames": N,
            "qpos": qpos,
            "qvel_j": qvel_j,
            "grav_ref": grav_ref,
            "foot_z_ref": foot_z_ref,
            "root_vel_local": root_vel_local,
        }
    except Exception as exc:
        return {"ok": False, "feasible": False, "clip_id": clip_id, "error": f"{type(exc).__name__}: {exc}"}


def download_all_mocap_datasets(raw_root: Path) -> None:
    raw_root.mkdir(parents=True, exist_ok=True)

    # 1. Bandai-Namco (3,077 BVHs)
    bn_dir = raw_root / "bandai_namco"
    if not bn_dir.exists():
        _run(f"git clone --depth 1 https://github.com/BandaiNamcoResearchInc/Bandai-Namco-Research-Motiondataset.git {bn_dir}")

    # 2. Ubisoft LAFAN1 (77 long studio BVHs via direct 137 MB zip — fast, zero git-lfs hang!)
    lafan_bvh_dir = raw_root / "lafan1_bvh"
    if not lafan_bvh_dir.exists() or len(list(lafan_bvh_dir.rglob("*.bvh"))) < 50:
        lafan_zip = raw_root / "lafan1.zip"
        if not lafan_zip.is_file() or lafan_zip.stat().st_size < 50_000_000:
            _run(
                "curl -fL --retry 4 --connect-timeout 20 --max-time 300 "
                "https://media.githubusercontent.com/media/ubisoft/ubisoft-laforge-animation-dataset/master/lafan1/lafan1.zip "
                f"-o {lafan_zip}"
            )
        if lafan_zip.is_file() and lafan_zip.stat().st_size >= 50_000_000:
            lafan_bvh_dir.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(lafan_zip, "r") as zf:
                zf.extractall(lafan_bvh_dir)

    # 3. exptech/g1-moves (59 dance & karate BVHs)
    g1_dir = raw_root / "g1_moves"
    if not g1_dir.exists() or len(list(g1_dir.glob("*.bvh"))) < 50:
        from huggingface_hub import HfApi, hf_hub_download

        g1_dir.mkdir(parents=True, exist_ok=True)
        api = HfApi()
        files = [f for f in api.list_repo_files("exptech/g1-moves", repo_type="dataset") if f.lower().endswith(".bvh")]
        for f in files:
            out = g1_dir / Path(f).name
            if not out.exists():
                p = hf_hub_download("exptech/g1-moves", filename=f, repo_type="dataset")
                out.write_bytes(Path(p).read_bytes())


def build_5k_task_list(raw_root: Path, target_clips: int = 5200) -> list[dict[str, Any]]:
    tasks: list[dict[str, Any]] = []

    # 1. ALL exptech/g1-moves (up to 4 phrases per long dance/kata -> ~180 clips)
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
            if dur <= 9.5:
                tasks.append({"clip_id": f"g1_{stem}", "bvh_path": str(bvh), "start_s": 0.0, "max_dur_s": 9.0, "category": cat, "source_set": "g1_moves"})
            else:
                n_seg = min(5, max(2, int(dur // 7.5)))
                stride = max(6.0, (dur - 7.5) / max(1, n_seg - 1))
                for seg in range(n_seg):
                    tasks.append({
                        "clip_id": f"g1_{stem}_p{seg+1}",
                        "bvh_path": str(bvh),
                        "start_s": round(seg * stride, 2),
                        "max_dur_s": 7.5,
                        "category": cat,
                        "source_set": "g1_moves",
                    })

    # 2. Ubisoft LAFAN1 (77 long 3-5 min studio captures -> ~2,100 rich 7s locomotion/dance/fight/sprint phrases!)
    lafan_dir = raw_root / "lafan1_bvh"
    if lafan_dir.exists():
        for bvh in sorted(lafan_dir.rglob("*.bvh")):
            stem = bvh.stem
            # e.g. dance1_subject1 -> lafan_dance
            theme = "".join(ch for ch in stem.split("_")[0] if not ch.isdigit()).lower() or "misc"
            try:
                parsed = parse_bvh_fast(bvh)
                dur = len(parsed.motion) * parsed.frame_time
            except Exception:
                continue
            # Sample non-overlapping 7.0s phrases (up to 28 phrases per long 4-minute capture)
            n_seg = min(28, max(1, int(dur // 7.5)))
            stride = max(7.0, (dur - 7.0) / max(1, n_seg - 1)) if n_seg > 1 else 0.0
            for seg in range(n_seg):
                tasks.append({
                    "clip_id": f"lafan_{stem}_p{seg+1:02d}",
                    "bvh_path": str(bvh),
                    "start_s": round(seg * stride, 2),
                    "max_dur_s": 7.0,
                    "category": f"lafan_{theme}",
                    "source_set": "lafan1",
                })

    # 3. ALL Bandai-Namco Datasets 1 & 2 (3,077 BVHs!)
    bn_dir = raw_root / "bandai_namco"
    if bn_dir.exists():
        for bvh in sorted(bn_dir.rglob("*.bvh")):
            parts = bvh.stem.split("_")
            cat = parts[1] if len(parts) > 2 else parts[0]
            tasks.append({
                "clip_id": f"bn_{bvh.stem}",
                "bvh_path": str(bvh),
                "start_s": 0.0,
                "max_dur_s": 8.0,
                "category": f"bn_{cat}",
                "source_set": "bandai_namco",
            })

    # Trim if > target_clips while preserving ALL g1_moves + ALL LAFAN1 + balanced Bandai-Namco
    if len(tasks) > target_clips:
        priority = [t for t in tasks if t["source_set"] != "bandai_namco"]
        bn_all = [t for t in tasks if t["source_set"] == "bandai_namco"]
        need_bn = max(500, target_clips - len(priority))
        # Prioritize non-raise-up Bandai-Namco clips first, then sample raise-up clips
        bn_core = [t for t in bn_all if not t["category"].startswith("bn_raise-up")]
        bn_raise = [t for t in bn_all if t["category"].startswith("bn_raise-up")]
        if len(bn_core) >= need_bn:
            idxs = np.linspace(0, len(bn_core) - 1, need_bn, dtype=int)
            bn_keep = [bn_core[int(i)] for i in sorted(set(idxs))]
        else:
            rem = need_bn - len(bn_core)
            idxs = np.linspace(0, len(bn_raise) - 1, min(rem, len(bn_raise)), dtype=int)
            bn_keep = bn_core + [bn_raise[int(i)] for i in sorted(set(idxs))]
        tasks = priority + bn_keep

    return tasks


def pack_bank(items: list[dict[str, Any]], out_npz: Path) -> dict[str, Any]:
    qpos_list, qvel_list, grav_list, foot_list, rvel_list = [], [], [], [], []
    offsets = [0]
    clip_ids, categories, source_sets = [], [], []
    for it in items:
        qpos_list.append(it["qpos"])
        qvel_list.append(it["qvel_j"])
        grav_list.append(it["grav_ref"])
        foot_list.append(it["foot_z_ref"])
        rvel_list.append(it["root_vel_local"])
        offsets.append(offsets[-1] + int(it["frames"]))
        clip_ids.append(it["clip_id"])
        categories.append(it["category"])
        source_sets.append(it["source_set"])

    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        qpos=np.concatenate(qpos_list, axis=0).astype(np.float32),
        qvel_j=np.concatenate(qvel_list, axis=0).astype(np.float32),
        grav_ref=np.concatenate(grav_list, axis=0).astype(np.float32),
        foot_z_ref=np.concatenate(foot_list, axis=0).astype(np.float32),
        root_vel_local=np.concatenate(rvel_list, axis=0).astype(np.float32),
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
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("/content/raw_mocap_5k"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/universal_mocap_5k"))
    parser.add_argument("--target-clips", type=int, default=5400)
    parser.add_argument("--workers", type=int, default=max(2, (os.cpu_count() or 8)))
    args = parser.parse_args()

    t0 = time.time()
    xml_path = find_stand_robot_xml()
    print(f"[5k-factory] Using Microduck XML: {xml_path}", flush=True)
    download_all_mocap_datasets(args.raw_root)

    tasks = build_5k_task_list(args.raw_root, target_clips=args.target_clips)
    by_src: dict[str, int] = {}
    for t in tasks:
        by_src[t["source_set"]] = by_src.get(t["source_set"], 0) + 1
    print(f"[5k-factory] Retargeting {len(tasks)} clips ({by_src}) across {args.workers} CPU workers...", flush=True)

    results: list[dict[str, Any]] = []
    rejected = 0
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(str(xml_path),)) as pool:
        futs = [pool.submit(_retarget_worker, t) for t in tasks]
        done_n = 0
        for fut in as_completed(futs):
            r = fut.result()
            done_n += 1
            if r["ok"] and r["feasible"]:
                results.append(r)
            else:
                rejected += 1
            if done_n % 250 == 0 or done_n == len(tasks):
                print(
                    f"[5k-factory] {done_n}/{len(tasks)} processed | feasible={len(results)} | rejected={rejected} ({time.time()-t0:.1f}s)",
                    flush=True,
                )

    results.sort(key=lambda r: r["clip_id"])
    # Strictly source-file-disjoint stratified Train / Zero-Shot Held-Out split!
    # Every held-out clip comes from a 100% unseen source .bvh recording (zero phrase leakage).
    by_source_file: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        by_source_file.setdefault(r["source_file"], []).append(r)

    # Group source files by (source_set, category)
    files_by_group: dict[tuple[str, str], list[str]] = {}
    for sf, clips in sorted(by_source_file.items()):
        grp = (clips[0]["source_set"], clips[0]["category"])
        files_by_group.setdefault(grp, []).append(sf)

    held_out_files: set[str] = set()
    for (src_set, _cat), sfs in sorted(files_by_group.items()):
        if src_set == "lafan1":
            # 77 long BVH files (~25 clips each): hold out 1 whole subject file when >=4 files in theme
            if len(sfs) >= 4:
                held_out_files.add(sfs[-1])
        elif src_set == "g1_moves":
            # 59 dance/karate BVH files: hold out ~10% of whole BVH files (~6-8 recordings -> ~18-25 unseen clips)
            n_ho = max(1, len(sfs) // 9) if len(sfs) >= 5 else 0
            if n_ho > 0:
                step = max(1, len(sfs) // n_ho)
                for idx in range(step - 1, len(sfs), step)[:n_ho]:
                    held_out_files.add(sfs[idx])
        else:
            # Bandai-Namco: 1 clip per BVH file; hold out ~2.2% per category (1-3 files)
            if len(sfs) >= 15:
                n_ho = max(1, min(3, len(sfs) // 45))
                step = max(1, len(sfs) // n_ho)
                for idx in range(step - 1, len(sfs), step)[:n_ho]:
                    held_out_files.add(sfs[idx])

    # Cap held-out LAFAN1 phrases per unseen file to at most 4 representative clips so held-out stays ~120 balanced clips
    train_items: list[dict[str, Any]] = []
    held_out_items: list[dict[str, Any]] = []
    for sf, clips in sorted(by_source_file.items()):
        if sf in held_out_files:
            if clips[0]["source_set"] == "lafan1" and len(clips) > 4:
                idxs = [int(i) for i in np.linspace(0, len(clips) - 1, 4, dtype=int)]
                held_out_items.extend([clips[i] for i in idxs])
            else:
                held_out_items.extend(clips)
        else:
            train_items.extend(clips)

    by_cat = sorted({r["category"] for r in results})
    args.out_dir.mkdir(parents=True, exist_ok=True)
    tr_sum = pack_bank(train_items, args.out_dir / "universal_mocap_5k_train.npz")
    ho_sum = pack_bank(held_out_items, args.out_dir / "universal_mocap_5k_held_out.npz")
    tr_sum["by_source"] = {s: sum(1 for r in train_items if r["source_set"] == s) for s in sorted({r["source_set"] for r in train_items})}
    ho_sum["by_source"] = {s: sum(1 for r in held_out_items if r["source_set"] == s) for s in sorted({r["source_set"] for r in held_out_items})}
    ho_sum["held_out_source_files"] = len(held_out_files)

    manifest = {
        "elapsed_s": round(time.time() - t0, 1),
        "total_attempted": len(tasks),
        "total_feasible": len(results),
        "total_rejected": rejected,
        "by_source": {s: sum(1 for r in results if r["source_set"] == s) for s in sorted({r["source_set"] for r in results})},
        "num_categories": len(by_cat),
        "train": tr_sum,
        "held_out_zero_shot": ho_sum,
    }
    (args.out_dir / "bank_5k_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n=== 5K UNIVERSAL MOCAP BANK COMPLETE ===", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
