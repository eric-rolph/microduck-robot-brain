"""100%-Colab Unlocked Expressive Character Bank Factory (~700 High-Energy Clips -> Microduck 15-DOF).

Fixes Root Cause #1 (retargeting compression):
  - Replaces cautious in-place dance clamps (45mm foot cap, +-34 deg turn cap, 5 Hz smearing)
    with unlocked Expressive RetargetSettings:
      * foot_clearance_cap_m = 0.095 (95 mm high kicks & hops!)
      * min_swing_clearance_m = 0.036 (crisp swing lift!)
      * target_cutoff_hz = 9.5 (sharp accents & anticipation!)
      * tilt_gain = 0.95, pitch_limits = (-0.48, 0.68), head_gain = 1.25
      * max_heading_rate = 3.8 rad/s, max_heading_accent = 2.6 rad (real spins & turns!)
  - Preserves TRUE scaled horizontal human locomotion (`root_vel_local` from raw BVH hips XY
    scaled by 0.25x so sprints actually travel 0.5-0.9 m/s instead of 0.06 m!).
  - Computes explicit binary foot-contact targets `foot_contact_ref` (N, 2) so v5 RL can
    enforce exact single-support / swing / flight phases without foot-dragging cheats!
  - Curates ~700 high-energy dynamic clips (LAFAN1 dance/run/obstacles/fight/walk, ALL
    exptech/g1-moves dance & karate, dynamic Bandai-Namco bow/run/dash/turn/wave — ZERO
    static raise-up clips!).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

os.environ["PYTHONUNBUFFERED"] = "1"
_REPO_ROOT = Path(__file__).resolve().parents[1]
for p in (Path("/content"), Path(__file__).resolve().parent, _REPO_ROOT):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from colab_5k_ingest import (  # noqa: E402
    bvh_to_50hz_canonical,
    download_all_mocap_datasets,
    find_stand_robot_xml,
    parse_bvh_fast,
)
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

EXPRESSIVE_SETTINGS = RetargetSettings(
    schema="microduck-v5-expressive",
    leg_scale=0.155,
    vertical_scale=0.155,
    foot_offset_scale=0.14,
    support_shift=0.42,
    min_swing_clearance_m=0.036,
    foot_clearance_cap_m=0.095,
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
    ik_iterations=24,
)

_WORKER_MODEL: mujoco.MjModel | None = None
_WORKER_XML: Path | None = None


def _init_worker(xml_str: str) -> None:
    global _WORKER_MODEL, _WORKER_XML
    _WORKER_XML = Path(xml_str)
    _WORKER_MODEL = mujoco.MjModel.from_xml_path(xml_str)


def _retarget_expressive_worker(task: dict[str, Any]) -> dict[str, Any]:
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
        res = retarget_dance(positions, rotations, jnames, times, _WORKER_XML, settings=EXPRESSIVE_SETTINGS)
        qpos = np.asarray(res.qpos, dtype=np.float32)[:, :21].copy()

        # Recover true scaled human locomotion XY velocity from raw BVH Hips!
        hips_idx = jnames.index("Hips") if "Hips" in jnames else 0
        hips_xy = positions[:, hips_idx, :2].astype(np.float64)
        hips_R = rotations[:, hips_idx]
        raw_yaws = np.unwrap(np.arctan2(hips_R[:, 1, 0], hips_R[:, 0, 0]))
        raw_dxy = np.gradient(hips_xy, CONTROL_DT_S, axis=0) * 0.26  # Microduck leg-length scale (~0.26x human)
        raw_dyaw = np.gradient(raw_yaws, CONTROL_DT_S)
        rc, rs = np.cos(raw_yaws), np.sin(raw_yaws)
        raw_vx = rc * raw_dxy[:, 0] + rs * raw_dxy[:, 1]
        raw_vy = -rs * raw_dxy[:, 0] + rc * raw_dxy[:, 1]

        model = _WORKER_MODEL
        data = mujoco.MjData(model)
        tid = int(model.body("trunk_base").id)
        lf = int(model.site("left_foot").id)
        rf = int(model.site("right_foot").id)
        WD = np.array([0.0, 0.0, -1.0], dtype=np.float64)

        N = len(qpos)
        grav_ref = np.zeros((N, 3), dtype=np.float32)
        foot_z_ref = np.zeros((N, 2), dtype=np.float32)
        yaws = np.zeros(N, dtype=np.float64)
        for k in range(N):
            data.qpos[:21] = qpos[k]
            mujoco.mj_kinematics(model, data)
            R = data.xmat[tid].reshape(3, 3)
            grav_ref[k] = (R.T @ WD).astype(np.float32)
            foot_z_ref[k, 0] = max(0.0, float(data.site_xpos[lf][2]))
            foot_z_ref[k, 1] = max(0.0, float(data.site_xpos[rf][2]))
            yaws[k] = math.atan2(R[1, 0], R[0, 0])

        # Align raw human velocity timeline (which lacks entry_hold/terminal_hold) cleanly to qpos length N
        n_entry = int(round(EXPRESSIVE_SETTINGS.entry_hold_s / CONTROL_DT_S))
        n_src = len(raw_vx)
        root_vel_local = np.zeros((N, 3), dtype=np.float32)
        yaws_u = np.unwrap(yaws)
        ret_dyaw = np.gradient(yaws_u, CONTROL_DT_S)
        for k in range(N):
            sk = min(max(0, k - n_entry), n_src - 1)
            in_hold = k < n_entry or (k - n_entry) >= n_src
            if in_hold:
                root_vel_local[k] = [0.0, 0.0, 0.0]
            else:
                root_vel_local[k, 0] = float(np.clip(raw_vx[sk], -0.60, 0.95))
                root_vel_local[k, 1] = float(np.clip(raw_vy[sk], -0.50, 0.50))
                # Blend retargeted yaw rate + raw human yaw rate so spins & turns stay vivid!
                root_vel_local[k, 2] = float(np.clip(0.5 * ret_dyaw[k] + 0.5 * raw_dyaw[sk], -3.6, 3.6))

        # Re-integrate true scaled world XY into qpos[:, :2] so reference travel matches root_vel_local!
        xy_int = np.zeros((N, 2), dtype=np.float64)
        for k in range(1, N):
            cy, sy = math.cos(yaws_u[k - 1]), math.sin(yaws_u[k - 1])
            vx, vy = float(root_vel_local[k - 1, 0]), float(root_vel_local[k - 1, 1])
            xy_int[k, 0] = xy_int[k - 1, 0] + (cy * vx - sy * vy) * CONTROL_DT_S
            xy_int[k, 1] = xy_int[k - 1, 1] + (sy * vx + cy * vy) * CONTROL_DT_S
        qpos[:, :2] = xy_int.astype(np.float32)

        qvel_j = np.clip(np.gradient(qpos[:, 7:21].astype(np.float64), CONTROL_DT_S, axis=0), -14.0, 14.0).astype(np.float32)
        # Explicit binary foot-contact target: 1.0 when foot sole is near ground (<18 mm), 0.0 in swing!
        foot_contact_ref = (foot_z_ref < 0.018).astype(np.float32)

        max_gz = float(np.max(grav_ref[:, 2]))
        head_ptp = float(np.degrees(np.max(np.ptp(qpos[:, 12:16], axis=0))))
        leg_ptp = float(np.degrees(np.max(np.ptp(qpos[:, 7:12], axis=0))))
        foot_lift_mm = float(np.max(foot_z_ref) * 1000.0)
        travel_m = float(np.linalg.norm(xy_int[-1] - xy_int[0]))

        # Keep genuinely dynamic, feasible expressive clips!
        feasible = bool(
            np.all(np.isfinite(qpos))
            and max_gz < -0.32
            and (foot_lift_mm >= 24.0 or head_ptp >= 22.0 or leg_ptp >= 28.0 or travel_m >= 0.20)
        )
        if not feasible:
            return {"ok": True, "feasible": False, "clip_id": clip_id}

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
            "foot_contact_ref": foot_contact_ref,
            "root_vel_local": root_vel_local,
            "foot_lift_mm": round(foot_lift_mm, 1),
            "travel_m": round(travel_m, 2),
        }
    except Exception as exc:
        return {"ok": False, "feasible": False, "clip_id": clip_id, "error": str(exc)}


def build_expressive_task_list(raw_root: Path) -> list[dict[str, Any]]:
    """Curate ~750 high-energy, dynamic clips (ZERO boring static hand-raises!)."""
    tasks: list[dict[str, Any]] = []

    # 1. ALL exptech/g1-moves (~197 high-energy dance + karate clips!)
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
                        "clip_id": f"g1_{stem}_p{seg+1}", "bvh_path": str(bvh),
                        "start_s": round(seg * stride, 2), "max_dur_s": 7.5,
                        "category": cat, "source_set": "g1_moves",
                    })

    # 2. High-energy Ubisoft LAFAN1 (dance, run, sprint, fight, obstacles, jumps, walk, fallAndGetUp -> ~360 clips)
    lafan_dir = raw_root / "lafan1_bvh"
    keep_themes = ("dance", "run", "sprint", "fight", "jumps", "obstacles", "walk", "fallandgetup", "multipleactions")
    if lafan_dir.exists():
        for bvh in sorted(lafan_dir.rglob("*.bvh")):
            stem = bvh.stem
            theme = "".join(ch for ch in stem.split("_")[0] if not ch.isdigit()).lower()
            if not any(theme.startswith(k) for k in keep_themes):
                continue
            try:
                parsed = parse_bvh_fast(bvh)
                dur = len(parsed.motion) * parsed.frame_time
            except Exception:
                continue
            n_seg = min(3, max(1, int(dur // 35.0)))
            stride = max(10.0, (dur - 7.5) / max(1, n_seg - 1)) if n_seg > 1 else 0.0
            for seg in range(n_seg):
                tasks.append({
                    "clip_id": f"lafan_{stem}_p{seg+1:02d}", "bvh_path": str(bvh),
                    "start_s": round(seg * stride, 2), "max_dur_s": 7.0,
                    "category": f"lafan_{theme}", "source_set": "lafan1",
                })

    # 3. Dynamic Bandai-Namco (bow, dash, run, walk, turn, wave, guide — EXCLUDE static raise-up & tired/sad!)
    bn_dir = raw_root / "bandai_namco"
    keep_bn = ("bow", "dash", "run", "walk", "turn", "wave", "bye", "guide")
    bad_mood = ("tired", "sad", "exhausted", "elderly", "depressed")
    if bn_dir.exists():
        bn_cands = []
        for bvh in sorted(bn_dir.rglob("*.bvh")):
            st = bvh.stem.lower()
            if any(m in st for m in bad_mood) or "raise-up" in st:
                continue
            parts = bvh.stem.split("_")
            cat = parts[1] if len(parts) > 2 else parts[0]
            if any(cat.lower().startswith(k) for k in keep_bn):
                bn_cands.append({
                    "clip_id": f"bn_{bvh.stem}", "bvh_path": str(bvh),
                    "start_s": 0.0, "max_dur_s": 7.5,
                    "category": f"bn_{cat}", "source_set": "bandai_namco",
                })
        if len(bn_cands) > 100:
            idxs = [int(i) for i in np.linspace(0, len(bn_cands) - 1, 100, dtype=int)]
            bn_cands = [bn_cands[i] for i in idxs]
        tasks.extend(bn_cands)

    return tasks


def pack_expressive_bank(items: list[dict[str, Any]], out_npz: Path) -> dict[str, Any]:
    offsets = [0]
    for it in items:
        offsets.append(offsets[-1] + int(it["frames"]))
    out_npz.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_npz,
        qpos=np.concatenate([it["qpos"] for it in items], axis=0).astype(np.float32),
        qvel_j=np.concatenate([it["qvel_j"] for it in items], axis=0).astype(np.float32),
        grav_ref=np.concatenate([it["grav_ref"] for it in items], axis=0).astype(np.float32),
        foot_z_ref=np.concatenate([it["foot_z_ref"] for it in items], axis=0).astype(np.float32),
        foot_contact_ref=np.concatenate([it["foot_contact_ref"] for it in items], axis=0).astype(np.float32),
        root_vel_local=np.concatenate([it["root_vel_local"] for it in items], axis=0).astype(np.float32),
        clip_offsets=np.asarray(offsets, dtype=np.int64),
        clip_ids=np.asarray([it["clip_id"] for it in items]),
        categories=np.asarray([it["category"] for it in items]),
        source_sets=np.asarray([it["source_set"] for it in items]),
        default_pose=DEFAULT_POSE.astype(np.float32),
        joint_names=np.asarray(JOINT_NAMES),
    )
    return {
        "npz_path": str(out_npz),
        "bytes": out_npz.stat().st_size,
        "num_clips": len(items),
        "total_frames": int(offsets[-1]),
        "mean_foot_lift_mm": round(float(np.mean([it["foot_lift_mm"] for it in items])), 1),
        "max_foot_lift_mm": round(float(np.max([it["foot_lift_mm"] for it in items])), 1),
        "mean_travel_m": round(float(np.mean([it["travel_m"] for it in items])), 2),
        "max_travel_m": round(float(np.max([it["travel_m"] for it in items])), 2),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--raw-root", type=Path, default=Path("/content/raw_mocap_5k"))
    parser.add_argument("--out-dir", type=Path, default=Path("/content/expressive_bank_v5"))
    parser.add_argument("--workers", type=int, default=min(4, max(2, (os.cpu_count() or 4))))
    args = parser.parse_args()

    t0 = time.time()
    xml_path = find_stand_robot_xml()
    download_all_mocap_datasets(args.raw_root)
    tasks = build_expressive_task_list(args.raw_root)
    print(f"[v5-bank] Retargeting {len(tasks)} expressive clips (unlocked 95mm lift, 9.5Hz, true stride)...", flush=True)

    results: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=args.workers, initializer=_init_worker, initargs=(str(xml_path),)) as pool:
        futs = [pool.submit(_retarget_expressive_worker, t) for t in tasks]
        done_n = 0
        for fut in as_completed(futs):
            r = fut.result()
            done_n += 1
            if r["ok"] and r["feasible"]:
                results.append(r)
            if done_n % 50 == 0 or done_n == len(tasks):
                print(f"[v5-bank] {done_n}/{len(tasks)} | feasible={len(results)} ({time.time()-t0:.1f}s)", flush=True)

    results.sort(key=lambda r: r["clip_id"])
    # Strictly source-file-disjoint Train / ~60-Clip Zero-Shot Held-Out split!
    by_sf: dict[str, list[dict[str, Any]]] = {}
    for r in results:
        by_sf.setdefault(r["source_file"], []).append(r)
    by_grp: dict[tuple[str, str], list[str]] = {}
    for sf, clips in sorted(by_sf.items()):
        by_grp.setdefault((clips[0]["source_set"], clips[0]["category"]), []).append(sf)

    ho_files: set[str] = set()
    for (_src, _cat), sfs in sorted(by_grp.items()):
        if len(sfs) >= 4:
            ho_files.add(sfs[-1])

    train_items, ho_items = [], []
    for sf, clips in sorted(by_sf.items()):
        if sf in ho_files:
            ho_items.extend(clips[:3])
        else:
            train_items.extend(clips)

    args.out_dir.mkdir(parents=True, exist_ok=True)
    tr_s = pack_expressive_bank(train_items, args.out_dir / "expressive_bank_train.npz")
    ho_s = pack_expressive_bank(ho_items, args.out_dir / "expressive_bank_held_out.npz")
    manifest = {"elapsed_s": round(time.time() - t0, 1), "train": tr_s, "held_out": ho_s}
    (args.out_dir / "expressive_bank_manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    print("\n=== EXPRESSIVE V5 BANK COMPLETE ===", json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
