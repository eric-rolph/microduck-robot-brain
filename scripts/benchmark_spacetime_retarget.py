#!/usr/bin/env python3
"""Benchmark the Gleicher-style Spacetime Cubic B-Spline Retargeting Optimizer on held-out banks.

Reads the frozen 51-clip held-out bank strictly read-only, writes the spacetime-optimized bank
and JSON benchmark summary in a fresh `output/spacetime_v2_*/` directory and evaluates 50 Hz BAM M6
tracking for both frozen v7 Pareto checkpoints (`v7_r16_unified` and `v7_r39_slew_safe`)
under `--max-slew 0.24` on a stratified 8-clip subset (before vs. after references).
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import sys
import tempfile
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

HELD_OUT_BANK = ROOT / "models" / "universal_duckmotion" / "v7_pi_fast" / "universal_mocap_5k_held_out_v7_filtered.npz"

CANDIDATES = {
    "v7_r16_unified": ROOT / "models" / "universal_duckmotion" / "v7_pi_fast" / "universal_duckmotion_v7_pi_fast.onnx",
    "v7_r39_slew_safe": ROOT / "models" / "universal_duckmotion" / "v7_pi_fast" / "universal_duckmotion_v7_r39_slew_safe.onnx",
}
RESET_SEED = 101
MAX_FRAMES = 180
BACKLASH_DEG = 1.0
MAX_SLEW_RAD = 0.24


def _sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _start_rollout(plant: Any, player: Any, clip: Any, *, seed: int, dr: Any) -> Any:
    # Both references begin in the same settled stance, like the primary audit.
    # Reset owns the joint pose, command queue, backlash state and initial packet.
    sensor = plant.reset(seed=seed, dr_config=dr)
    player.start(clip, start_frame=0)
    return sensor


def _control_tick(plant: Any, player: Any, sensor: Any, *, max_slew_rad: float) -> tuple[bool, Any]:
    # SensorPacket.qvel already contains the previous velocity from the plant.
    # Storing it across calls would introduce an extra control tick of delay.
    done, target, action = player.step(
        gyro=sensor.gyro.astype("float32"),
        grav=sensor.grav.astype("float32"),
        qpos=sensor.qpos.astype("float32"),
        prev_qvel=sensor.qvel.astype("float32"),
        max_action_slew=max_slew_rad,
        clamp_joint_limits=True,
    )
    return done, plant.step(target, raw_action=action)


def _select_subset(clip_ids: list[str], labels: list[str], before: list[dict[str, Any]]) -> list[int]:
    """Choose once using only the input labels and pre-optimization slew."""
    if len(set(clip_ids)) != len(clip_ids) or len(labels) != len(clip_ids) or len(before) != len(clip_ids):
        raise ValueError("Expected unique clip IDs with one frozen label and measurement each")
    groups = ("locomotion", "expressive")
    if set(labels) != set(groups) or min(labels.count(k) for k in groups) < 4:
        raise ValueError("Need at least four clips in each frozen motion class")
    picks = []
    for name in groups:
        indices = [i for i, label in enumerate(labels) if label == name]
        picks.extend(sorted(indices, key=lambda i: -before[i]["max_slew_rad_per_tick"])[:4])
    return picks


def _agg_stats(vals: list[float]) -> dict[str, float]:
    import numpy as np

    arr = np.asarray(vals, dtype=np.float64)
    return {
        "median": round(float(np.median(arr)), 3),
        "p90": round(float(np.percentile(arr, 90)), 3),
        "max": round(float(np.max(arr)), 3),
        "mean": round(float(np.mean(arr)), 3),
    }


def _quat_yaw(q: Any) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _eval_closed_loop_subset(
    onnx_path: Path,
    bank_path: Path,
    clip_indices: list[int],
    *,
    max_slew_rad: float = MAX_SLEW_RAD,
    max_frames: int = MAX_FRAMES,
    seed: int = RESET_SEED,
) -> dict[str, Any]:
    import numpy as np

    from microduck_brain.benchmark.motion_audit import compute_contact_and_swing_f1
    from microduck_brain.sim.exact_bam_plant import CONTROL_DT_S
    from microduck_brain.sim.plant import DomainRandomizationConfig, MicroduckPlant
    from microduck_brain.universal_duckmotion_player import MotionBankIndex, UniversalDuckMotionPlayer

    bank = MotionBankIndex(bank_path)
    player = UniversalDuckMotionPlayer(onnx_path)
    dr = DomainRandomizationConfig(backlash_deg=BACKLASH_DEG)
    plant = MicroduckPlant(robot_variant="mouth_v1", dr_config=dr)
    try:
        lf_sid, rf_sid = plant.left_foot_site_id, plant.right_foot_site_id
        if min(lf_sid, rf_sid) < 0:
            raise ValueError("Missing foot site for closed-loop tracking")
        surv, rmse_list, swing_f1_list, sndr_list, lift_ratio_list, slip_list = [], [], [], [], [], []
        for idx in clip_indices:
            clip = bank.get_clip(idx)
            n = min(clip.num_frames, max_frames)
            if n < 2:
                raise ValueError(f"Clip {idx} has no control transition")
            ref_q = clip.qpos[:n]
            sens = _start_rollout(plant, player, clip, seed=seed + idx, dr=dr)
            initial = plant.get_ground_truth_base_state()
            sim_orig_xy = initial["pos_xyz"][:2].copy()
            ref_orig_xy = ref_q[0, :2].copy()
            yaw0_delta = _quat_yaw(initial["quat_wxyz"]) - _quat_yaw(ref_q[0, 3:7])

            fell = False
            sq_errs = []
            pred_ct = []
            ref_ct = []
            sim_fz = []
            ref_fz = []
            prev_fxy = np.stack([plant.data.site_xpos[lf_sid][:2], plant.data.site_xpos[rf_sid][:2]], axis=0)
            sim_slips = []

            for t in range(n - 1):
                done, sens = _control_tick(plant, player, sens, max_slew_rad=max_slew_rad)
                gt = plant.get_ground_truth_base_state()
                if gt["is_fallen"]:
                    fell = True
                    break

                ref14 = ref_q[t + 1, 7:21]
                sim14 = np.concatenate([sens.qpos[:9], sens.qpos[10:15]])
                sq_errs.append(float(np.mean((sim14 - ref14) ** 2)))

                f_l = plant.data.site_xpos[lf_sid].copy()
                f_r = plant.data.site_xpos[rf_sid].copy()
                sim_fz.append([f_l[2], f_r[2]])
                ref_fz.append(clip.foot_z_ref[t + 1])
                ct_now = [f_l[2] < 0.018, f_r[2] < 0.018]
                pred_ct.append(ct_now)
                ref_ct.append((clip.foot_contact_ref[t + 1] > 0.5) if clip.foot_contact_ref is not None else (clip.foot_z_ref[t + 1] < 0.018))
                cur_fxy = np.stack([f_l[:2], f_r[:2]], axis=0)
                for f in (0, 1):
                    if ct_now[f]:
                        sim_slips.append(float(np.linalg.norm(cur_fxy[f] - prev_fxy[f]) / CONTROL_DT_S * 1000.0))
                prev_fxy = cur_fxy
                if done:
                    break

            surv.append(0.0 if fell else 1.0)
            if sq_errs:
                rmse_list.append(math.degrees(math.sqrt(float(np.mean(sq_errs)))))
            if pred_ct:
                _, sw_f1, _ = compute_contact_and_swing_f1(np.asarray(pred_ct), np.asarray(ref_ct))
                swing_f1_list.append(sw_f1)
                sim_lift = float(np.mean(np.max(np.asarray(sim_fz), axis=1)))
                ref_lift = float(np.mean(np.max(np.asarray(ref_fz), axis=1)))
                if ref_lift > 0.005:
                    lift_ratio_list.append(sim_lift / ref_lift)
            if sim_slips:
                slip_list.append(float(np.mean(sim_slips)))

            ref_net = ref_q[n - 1, :2] - ref_orig_xy
            ref_net_norm = float(np.linalg.norm(ref_net))
            if ref_net_norm >= 0.15:
                c_y, s_y = math.cos(yaw0_delta), math.sin(yaw0_delta)
                ref_rot = np.array([c_y * ref_net[0] - s_y * ref_net[1], s_y * ref_net[0] + c_y * ref_net[1]])
                sim_net = plant.get_ground_truth_base_state()["pos_xyz"][:2] - sim_orig_xy
                sndr_list.append(float(np.dot(sim_net, ref_rot) / (ref_net_norm * ref_net_norm)))

        return {
            "counts": {
                "attempted": len(surv), "survived": int(sum(surv)), "rmse": len(rmse_list),
                "swing_f1": len(swing_f1_list), "signed_ndr": len(sndr_list),
                "lift_ratio": len(lift_ratio_list), "sim_slip": len(slip_list),
            },
            "survival_rate": round(float(np.mean(surv)), 4),
            "mean_rmse_deg": round(float(np.mean(rmse_list)), 2) if rmse_list else None,
            "mean_swing_f1": round(float(np.mean(swing_f1_list)), 3) if swing_f1_list else None,
            "mean_signed_ndr": round(float(np.mean(sndr_list)), 3) if sndr_list else None,
            "mean_lift_ratio": round(float(np.mean(lift_ratio_list)), 3) if lift_ratio_list else None,
            "mean_sim_slip_mm_s": round(float(np.mean(slip_list)), 1) if slip_list else None,
        }
    finally:
        plant.close()


def _compare_policies(out_bank: Path, subset: list[int]) -> dict[str, Any]:
    results = {}
    for name, onnx_p in CANDIDATES.items():
        if not onnx_p.is_file():
            continue
        policy_sha = _sha256(onnx_p)
        results[name] = {
            "policy_sha256": policy_sha,
            "before_bank": _eval_closed_loop_subset(onnx_p, HELD_OUT_BANK, subset),
            "after_spacetime_bank": _eval_closed_loop_subset(onnx_p, out_bank, subset),
        }
        if _sha256(onnx_p) != policy_sha:
            raise RuntimeError(f"Policy changed during comparison: {name}")
    return results


def main() -> int:
    import mujoco
    import numpy as np

    from duckmotion_factory.spacetime_retarget_optimizer import (
        ROBOT_XML,
        SpacetimeBSplineConfig,
        optimize_clip_spacetime_bspline,
    )

    input_sha = _sha256(HELD_OUT_BANK)
    with np.load(HELD_OUT_BANK, allow_pickle=False) as raw:
        offsets = raw["clip_offsets"].astype(np.int64)
        qpos_all = raw["qpos"].astype(np.float32)
        clip_ids = [str(x) for x in raw["clip_ids"].tolist()]
        categories = [str(x) for x in raw["categories"].tolist()]
        source_sets = [str(x) for x in raw["source_sets"].tolist()] if "source_sets" in raw else ["unknown"] * len(clip_ids)
        motion_classes = [str(x) for x in raw["motion_classes"].tolist()]
        default_pose = raw["default_pose"] if "default_pose" in raw else np.zeros(14, dtype=np.float32)
        joint_names = raw["joint_names"] if "joint_names" in raw else np.asarray([])

    model = mujoco.MjModel.from_xml_path(str(ROBOT_XML))
    cfg = SpacetimeBSplineConfig()

    n_clips = len(clip_ids)
    opt_qpos, opt_qvel, opt_grav, opt_fz, opt_fc, opt_rv = [], [], [], [], [], []
    new_offsets = [0]
    before_rows: list[dict[str, Any]] = []
    after_rows: list[dict[str, Any]] = []
    solve_times: list[float] = []

    t0 = time.perf_counter()
    for i in range(n_clips):
        s, e = int(offsets[i]), int(offsets[i + 1])
        res = optimize_clip_spacetime_bspline(qpos_all[s:e], model=model, config=cfg)
        opt_qpos.append(res.qpos)
        opt_qvel.append(res.qvel_j)
        opt_grav.append(res.grav_ref)
        opt_fz.append(res.foot_z_ref)
        opt_fc.append(res.foot_contact_ref)
        opt_rv.append(res.root_vel_local)
        new_offsets.append(new_offsets[-1] + len(res.qpos))
        solve_times.append(res.solve_time_s)
        before_rows.append({"clip_id": clip_ids[i], "motion_class": motion_classes[i], **res.before.to_dict()})
        after_rows.append({"clip_id": clip_ids[i], "motion_class": motion_classes[i], **res.after.to_dict()})

    total_time_s = round(time.perf_counter() - t0, 2)
    subset = _select_subset(clip_ids, motion_classes, before_rows)

    output = ROOT / "output"
    output.mkdir(parents=True, exist_ok=True)
    run_dir = Path(tempfile.mkdtemp(prefix="spacetime_v2_", dir=output))
    out_bank = run_dir / "spacetime_frozen_labels.npz"
    out_json = run_dir / "spacetime_retarget_benchmark.json"
    np.savez_compressed(
        out_bank,
        qpos=np.concatenate(opt_qpos, axis=0).astype(np.float32),
        qvel_j=np.concatenate(opt_qvel, axis=0).astype(np.float32),
        grav_ref=np.concatenate(opt_grav, axis=0).astype(np.float32),
        foot_z_ref=np.concatenate(opt_fz, axis=0).astype(np.float32),
        foot_contact_ref=np.concatenate(opt_fc, axis=0).astype(np.float32),
        root_vel_local=np.concatenate(opt_rv, axis=0).astype(np.float32),
        clip_offsets=np.asarray(new_offsets, dtype=np.int64),
        clip_ids=np.asarray(clip_ids),
        categories=np.asarray(categories),
        source_sets=np.asarray(source_sets),
        motion_classes=np.asarray(motion_classes),
        default_pose=default_pose,
        joint_names=joint_names,
    )

    def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
        loco = [r for r in rows if r["motion_class"] == "locomotion"]
        return {
            "clips_over_0_24_slew": sum(1 for r in rows if r["max_slew_rad_per_tick"] > 0.24),
            "max_slew_rad_per_tick": _agg_stats([r["max_slew_rad_per_tick"] for r in rows]),
            "p99_slew_rad_per_tick": _agg_stats([r["p99_slew_rad_per_tick"] for r in rows]),
            "max_root_step_mm": _agg_stats([r["max_root_step_mm"] for r in rows]),
            "stance_slip_mean_mm_s": _agg_stats([r["stance_slip_mean_mm_s"] for r in rows]),
            "stance_slip_p95_mm_s": _agg_stats([r["stance_slip_p95_mm_s"] for r in rows]),
            "com_p90_dist_mm": _agg_stats([r["com_p90_dist_mm"] for r in rows]),
            "zmp_p90_dist_mm": _agg_stats([r["zmp_p90_dist_mm"] for r in rows]),
            "mean_foot_lift_mm_all": _agg_stats([r["mean_foot_lift_mm"] for r in rows]),
            "mean_foot_lift_mm_loco": _agg_stats([r["mean_foot_lift_mm"] for r in loco]) if loco else {},
            "net_disp_m_loco": _agg_stats([r["net_disp_m"] for r in loco]) if loco else {},
            "head_fidelity_rmse_deg": _agg_stats([r["head_fidelity_rmse_deg"] for r in rows]),
            "leg_displacement_rmse_deg": _agg_stats([r["leg_displacement_rmse_deg"] for r in rows]),
        }

    before_sum = _summarize(before_rows)
    after_sum = _summarize(after_rows)

    output_sha = _sha256(out_bank)
    closed_loop = _compare_policies(out_bank, subset)

    if _sha256(HELD_OUT_BANK) != input_sha or _sha256(out_bank) != output_sha:
        raise RuntimeError("Motion bank changed during comparison")

    report = {
        "schema": "microduck-spacetime-diagnostic-v2",
        "input_bank": str(HELD_OUT_BANK),
        "input_bank_sha256": input_sha,
        "output_bank": str(out_bank),
        "output_bank_sha256": output_sha,
        "num_clips": n_clips,
        "total_solve_time_s": total_time_s,
        "per_clip_solve_time_s": _agg_stats(solve_times),
        "before": before_sum,
        "after": after_sum,
        "closed_loop_8clip_max_slew_0_24": {
            "reset": "plant_settled_default",
            "velocity": "current_sensor_packet_qvel",
            "max_frames": MAX_FRAMES,
            "backlash_deg": BACKLASH_DEG,
            "max_slew_rad": MAX_SLEW_RAD,
            "selection": "highest input slew within each frozen input class",
            "missing_policies": sorted(set(CANDIDATES) - set(closed_loop)),
            "clip_ids": [clip_ids[i] for i in subset],
            "clip_classes": [motion_classes[i] for i in subset],
            "reset_seeds": [RESET_SEED + i for i in subset],
            "results": closed_loop,
        },
    }
    out_json.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Wrote {out_json}")

    print(f"=== Spacetime B-Spline Benchmark ({n_clips} clips, {total_time_s:.2f}s total, median {report['per_clip_solve_time_s']['median']:.3f}s/clip) ===")
    for k in (
        "clips_over_0_24_slew",
        "max_slew_rad_per_tick",
        "max_root_step_mm",
        "stance_slip_mean_mm_s",
        "com_p90_dist_mm",
        "zmp_p90_dist_mm",
        "mean_foot_lift_mm_loco",
        "net_disp_m_loco",
        "head_fidelity_rmse_deg",
        "leg_displacement_rmse_deg",
    ):
        print(f"  {k:26s} BEFORE={before_sum[k]}  |  AFTER={after_sum[k]}")
    print("=== Closed-Loop v2 (settled reset, max slew 0.24, 1.0 deg backlash, seed 101 + clip index) ===")
    for name, res in closed_loop.items():
        print(f"  {name}:")
        print(f"    BEFORE: {res['before_bank']}")
        print(f"    AFTER:  {res['after_spacetime_bank']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
