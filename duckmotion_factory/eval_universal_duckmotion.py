"""Full-Library BAM M6 Evaluator & Visual-Critic Contact-Sheet Auditor for Universal DuckMotion.

Evaluates `universal_duckmotion.onnx` across ALL 438 training clips + ALL 40 strictly unseen
zero-shot held-out clips in parallel on exact 50 Hz BAM M6 MuJoCo physics (`arena.actuator.Servos`).
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(ROOT / "external" / "pollen" / "microduck-arena") not in sys.path:
    sys.path.insert(0, str(ROOT / "external" / "pollen" / "microduck-arena"))
if str(ROOT / "visual_critic_rsi") not in sys.path:
    sys.path.insert(0, str(ROOT / "visual_critic_rsi"))

from arena.actuator import ARMATURE, FORCE_LIMIT, SOLIMP_FRICTION, SOLREF_FRICTION, Servos
from arena.assets import ASSET_ROOT
from arena.constants import DECIMATION, JOINT_NAMES, TIMESTEP

from microduck_brain.universal_duckmotion_player import MotionBankIndex, UniversalDuckMotionPlayer

WORLD_DOWN = np.array([0.0, 0.0, -1.0], dtype=np.float64)


def _build_bam_model() -> mujoco.MjModel:
    spec = mujoco.MjSpec.from_file(str(ASSET_ROOT / "robot/legs/robot_allcollisions.xml"))
    spec.option.timestep = TIMESTEP
    fl = spec.worldbody.add_geom()
    fl.name = "floor"
    fl.type = mujoco.mjtGeom.mjGEOM_PLANE
    fl.size = [16, 16, 0.05]
    fl.rgba = [0.18, 0.22, 0.28, 1.0]
    fl.friction = [1.0, 0.005, 0.0001]
    for act in spec.actuators:
        act.set_to_motor()
        act.forcelimited = True
        act.forcerange = (-FORCE_LIMIT, FORCE_LIMIT)
        act.ctrllimited = False
        act.gear = [1.0, 0, 0, 0, 0, 0]
    for j in spec.joints:
        if j.name in JOINT_NAMES:
            j.armature = ARMATURE
            j.damping = np.zeros((3, 1))
            j.frictionloss = 0.0
            j.solref_friction = SOLREF_FRICTION
            j.solimp_friction = SOLIMP_FRICTION
    model = spec.compile()
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model.opt.iterations = 10
    model.opt.ls_iterations = 20
    return model


def _eval_chunk_worker(args: tuple[str, str, list[int], int]) -> list[dict[str, Any]]:
    onnx_path, bank_path, indices, seed = args
    bank = MotionBankIndex(bank_path)
    player = UniversalDuckMotionPlayer(onnx_path)
    model = _build_bam_model()
    data = mujoco.MjData(model)

    qadr = np.array([int(model.joint(n).qposadr[0]) for n in JOINT_NAMES])
    dadr = np.array([int(model.joint(n).dofadr[0]) for n in JOINT_NAMES])
    aadr = np.array([int(model.actuator(n).id) for n in JOINT_NAMES])
    gadr = int(model.sensor("imu_ang_vel").adr[0])
    tid = int(model.body("trunk_base").id)
    fadr = int(model.jnt_qposadr[model.body_jntadr[tid]])
    lf = int(model.site("left_foot").id)
    rf = int(model.site("right_foot").id)

    rows: list[dict[str, Any]] = []
    for idx in indices:
        clip = bank.get_clip(idx)
        mujoco.mj_resetData(model, data)
        # Spawn upright at clip's frame 0 (clamped safe height)
        data.qpos[fadr : fadr + 3] = [0.0, 0.0, float(np.clip(clip.qpos[0, 2], 0.115, 0.17))]
        data.qpos[fadr + 3 : fadr + 7] = clip.qpos[0, 3:7]
        data.qpos[qadr] = clip.qpos[0, 7:21]
        mujoco.mj_forward(model, data)

        servos = Servos(model, dadr, aadr, np.random.default_rng(seed + idx))
        servos.drive(data, clip.qpos[0, 7:21].astype(np.float64))
        mujoco.mj_forward(model, data)

        player.start(clip, start_frame=0)
        prev_qvel = np.zeros(14, dtype=np.float32)

        fell = False
        steps_ok = 0
        q_errs = []
        head_errs = []
        grav_errs = []
        max_foot_mm = 0.0
        max_head_deg = 0.0
        q_hist = []

        T = clip.num_frames - 1
        for k in range(T):
            gyro = data.sensordata[gadr : gadr + 3].astype(np.float32)
            grav = (data.xmat[tid].reshape(3, 3).T @ WORLD_DOWN).astype(np.float32)
            if grav[2] > -0.35:
                fell = True
                break
            q_curr = data.qpos[qadr].astype(np.float32)
            done, tgt, _ = player.step(gyro, grav, q_curr, prev_qvel)
            prev_qvel = data.qvel[dadr].astype(np.float32).copy()
            for _ in range(DECIMATION):
                servos.drive(data, tgt)
                mujoco.mj_step(model, data)
            servos.drive(data, tgt)
            mujoco.mj_forward(model, data)

            steps_ok += 1
            q_now = data.qpos[qadr].astype(np.float32)
            q_ref = clip.qpos[min(k + 1, T), 7:21]
            q_errs.append(float(np.sqrt(np.mean((q_now - q_ref) ** 2))))
            head_errs.append(float(np.sqrt(np.mean((q_now[5:9] - q_ref[5:9]) ** 2))))
            grav_now = (data.xmat[tid].reshape(3, 3).T @ WORLD_DOWN).astype(np.float32)
            grav_errs.append(float(np.linalg.norm(grav_now - clip.grav_ref[min(k + 1, T)])))
            fz = max(float(data.site_xpos[lf][2]), float(data.site_xpos[rf][2])) * 1000.0
            max_foot_mm = max(max_foot_mm, fz)
            q_hist.append(q_now)
            if done:
                break

        if len(q_hist) > 1:
            max_head_deg = float(np.degrees(np.max(np.ptp(np.asarray(q_hist)[:, 5:9], axis=0))))

        comp = steps_ok / max(1, T)
        rows.append({
            "clip_id": clip.clip_id,
            "category": clip.category,
            "frames": clip.num_frames,
            "fell": fell,
            "completed": (not fell) and comp >= 0.98,
            "completion": round(comp, 4),
            "joint_rmse_deg": round(float(np.degrees(np.mean(q_errs))) if q_errs else 99.0, 2),
            "head_rmse_deg": round(float(np.degrees(np.mean(head_errs))) if head_errs else 99.0, 2),
            "grav_err": round(float(np.mean(grav_errs)) if grav_errs else 2.0, 4),
            "max_foot_lift_mm": round(max_foot_mm, 1),
            "head_ptp_deg": round(max_head_deg, 1),
        })
    return rows


def evaluate_bank(onnx_path: Path, bank_path: Path, *, workers: int = 16, seed: int = 100) -> dict[str, Any]:
    bank = MotionBankIndex(bank_path)
    n = len(bank)
    chunks = [list(range(i, n, workers)) for i in range(workers)]
    chunks = [c for c in chunks if c]

    all_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
        futs = [pool.submit(_eval_chunk_worker, (str(onnx_path), str(bank_path), c, seed)) for c in chunks]
        for fut in as_completed(futs):
            all_rows.extend(fut.result())

    all_rows.sort(key=lambda r: r["clip_id"])
    n_comp = sum(1 for r in all_rows if r["completed"])
    n_nofall = sum(1 for r in all_rows if not r["fell"])
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for r in all_rows:
        by_cat.setdefault(r["category"], []).append(r)

    cat_summary = {
        cat: {
            "total": len(rs),
            "completed": sum(1 for r in rs if r["completed"]),
            "pass_rate": round(sum(1 for r in rs if r["completed"]) / len(rs), 3),
            "mean_rmse_deg": round(float(np.mean([r["joint_rmse_deg"] for r in rs])), 2),
        }
        for cat, rs in sorted(by_cat.items())
    }
    weakest = sorted(all_rows, key=lambda r: (r["completed"], -r["joint_rmse_deg"]))[:20]

    return {
        "bank": str(bank_path),
        "total_clips": n,
        "completed_clips": n_comp,
        "completion_pass_rate": round(n_comp / max(1, n), 4),
        "no_fall_rate": round(n_nofall / max(1, n), 4),
        "mean_completion": round(float(np.mean([r["completion"] for r in all_rows])), 4),
        "mean_joint_rmse_deg": round(float(np.mean([r["joint_rmse_deg"] for r in all_rows])), 2),
        "mean_head_rmse_deg": round(float(np.mean([r["head_rmse_deg"] for r in all_rows])), 2),
        "by_category": cat_summary,
        "weakest_20": weakest,
        "all_clips": all_rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--train-bank", type=Path, default=ROOT / "data/universal_duckmotion/universal_mocap_train.npz")
    parser.add_argument("--held-out-bank", type=Path, default=ROOT / "data/universal_duckmotion/universal_mocap_held_out.npz")
    parser.add_argument("--out-json", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=min(16, max(1, (os.cpu_count() or 8) - 2)))
    args = parser.parse_args()

    t0 = time.time()
    print(f"[eval] Evaluating {args.onnx.name} on 438 train + 40 unseen zero-shot clips ({args.workers} workers)...", flush=True)
    train_ev = evaluate_bank(args.onnx, args.train_bank, workers=args.workers, seed=100)
    ho_ev = evaluate_bank(args.onnx, args.held_out_bank, workers=args.workers, seed=900)

    out = {
        "onnx": str(args.onnx),
        "elapsed_s": round(time.time() - t0, 1),
        "train_438": {k: v for k, v in train_ev.items() if k != "all_clips"},
        "held_out_zero_shot_40": {k: v for k, v in ho_ev.items() if k != "all_clips"},
        "train_all_clips": train_ev["all_clips"],
        "held_out_all_clips": ho_ev["all_clips"],
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2), encoding="utf-8")
    print(
        json.dumps(
            {
                "elapsed_s": out["elapsed_s"],
                "train_438_pass_rate": f"{train_ev['completed_clips']}/{train_ev['total_clips']} ({train_ev['completion_pass_rate']*100:.1f}%)",
                "train_438_rmse_deg": train_ev["mean_joint_rmse_deg"],
                "held_out_zero_shot_40_pass_rate": f"{ho_ev['completed_clips']}/{ho_ev['total_clips']} ({ho_ev['completion_pass_rate']*100:.1f}%)",
                "held_out_zero_shot_40_rmse_deg": ho_ev["mean_joint_rmse_deg"],
            },
            indent=2,
        ),
        flush=True,
    )


if __name__ == "__main__":
    main()
