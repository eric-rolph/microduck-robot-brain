#!/usr/bin/env python3
"""Benchmark the Gleicher-style Spacetime Cubic B-Spline Retargeting Optimizer on held-out banks.

Reads the frozen 51-clip held-out bank strictly read-only, writes the spacetime-optimized bank
and JSON benchmark summary under `output/`, and evaluates closed-loop 50 Hz BAM M6 MuJoCo
tracking for both frozen v7 Pareto checkpoints (`v7_r16_unified` and `v7_r39_slew_safe`)
under `--max-slew 0.24` on a stratified 8-clip subset (before vs. after references).
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from duckmotion_factory.spacetime_retarget_optimizer import (
    ROBOT_XML,
    SpacetimeBSplineConfig,
    optimize_clip_spacetime_bspline,
)
from microduck_brain.benchmark.motion_audit import (
    compute_contact_and_swing_f1,
    compute_root_drift_m,
)
from microduck_brain.sim.exact_bam_plant import CONTROL_DT_S
from microduck_brain.sim.plant import DomainRandomizationConfig, MicroduckPlant
from microduck_brain.universal_duckmotion_player import (
    MotionBankIndex,
    UniversalDuckMotionPlayer,
)

HELD_OUT_BANK = ROOT / "models" / "universal_duckmotion" / "v7_pi_fast" / "universal_mocap_5k_held_out_v7_filtered.npz"
OUT_BANK = ROOT / "output" / "universal_mocap_5k_held_out_v7_spacetime.npz"
OUT_JSON = ROOT / "output" / "spacetime_retarget_benchmark.json"

CANDIDATES = {
    "v7_r16_unified": ROOT / "models" / "universal_duckmotion" / "v7_pi_fast" / "universal_duckmotion_v7_pi_fast.onnx",
    "v7_r39_slew_safe": ROOT / "models" / "universal_duckmotion" / "v7_pi_fast" / "universal_duckmotion_v7_r39_slew_safe.onnx",
}


def _agg_stats(vals: list[float]) -> dict[str, float]:
    arr = np.asarray(vals, dtype=np.float64)
    return {
        "median": round(float(np.median(arr)), 3),
        "p90": round(float(np.percentile(arr, 90)), 3),
        "max": round(float(np.max(arr)), 3),
        "mean": round(float(np.mean(arr)), 3),
    }


def _quat_yaw(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _eval_closed_loop_subset(
    onnx_path: Path,
    bank_path: Path,
    clip_indices: list[int],
    *,
    max_slew_rad: float = 0.24,
    max_frames: int = 180,
    seed: int = 101,
) -> dict[str, Any]:
    bank = MotionBankIndex(bank_path)
    player = UniversalDuckMotionPlayer(onnx_path)
    dr = DomainRandomizationConfig(backlash_deg=1.0)
    plant = MicroduckPlant(robot_variant="mouth_v1", dr_config=dr)
    try:
        lf_sid = mujoco.mj_name2id(plant.model, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
        rf_sid = mujoco.mj_name2id(plant.model, mujoco.mjtObj.mjOBJ_SITE, "right_foot")
        surv, rmse_list, swing_f1_list, sndr_list, lift_ratio_list, slip_list = [], [], [], [], [], []
        for idx in clip_indices:
            clip = bank.get_clip(idx)
            n = min(clip.num_frames, max_frames)
            ref_q = clip.qpos[:n]
            q0 = np.insert(ref_q[0, 7:21], 9, 0.0)
            init_full = plant.default_qpos.copy()
            init_full[:] = q0
            sens = plant.reset(seed=seed + idx, dr_config=dr)
            # Align initial pose to clip frame 0
            plant.data.qpos[:2] = ref_q[0, :2]
            plant.data.qpos[3:7] = ref_q[0, 3:7]
            plant.data.qpos[plant.qadr] = q0
            plant.data.qvel[:] = 0.0
            mujoco.mj_forward(plant.model, plant.data)
            sim_orig_xy = plant.data.qpos[:2].copy()
            ref_orig_xy = ref_q[0, :2].copy()
            yaw0_delta = _quat_yaw(plant.data.qpos[3:7]) - _quat_yaw(ref_q[0, 3:7])

            player.start(clip, start_frame=0)
            fell = False
            sq_errs = []
            pred_ct = []
            ref_ct = []
            sim_fz = []
            ref_fz = []
            prev_fxy = np.stack([plant.data.site_xpos[lf_sid][:2], plant.data.site_xpos[rf_sid][:2]], axis=0)
            sim_slips = []
            prev_qvel = np.zeros(15, dtype=np.float32)

            for t in range(n - 1):
                q15 = sens.qpos[:15].astype(np.float32)
                done, tgt15, _ = player.step(
                    gyro=sens.gyro.astype(np.float32),
                    grav=sens.grav.astype(np.float32),
                    qpos=q15,
                    prev_qvel=prev_qvel,
                    max_action_slew=max_slew_rad,
                    clamp_joint_limits=True,
                )
                prev_qvel = sens.qvel[:15].astype(np.float32)
                sens = plant.step(tgt15)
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
                sim_net = plant.data.qpos[:2] - sim_orig_xy
                sndr_list.append(float(np.dot(sim_net, ref_rot) / (ref_net_norm * ref_net_norm)))

        return {
            "survival_rate": round(float(np.mean(surv)), 4),
            "mean_rmse_deg": round(float(np.mean(rmse_list)), 2) if rmse_list else None,
            "mean_swing_f1": round(float(np.mean(swing_f1_list)), 3) if swing_f1_list else None,
            "mean_signed_ndr": round(float(np.mean(sndr_list)), 3) if sndr_list else None,
            "mean_lift_ratio": round(float(np.mean(lift_ratio_list)), 3) if lift_ratio_list else None,
            "mean_sim_slip_mm_s": round(float(np.mean(slip_list)), 1) if slip_list else None,
        }
    finally:
        plant.close()


def main() -> int:
    assert HELD_OUT_BANK.is_file(), f"Missing held-out bank: {HELD_OUT_BANK}"
    raw = np.load(HELD_OUT_BANK, allow_pickle=False)
    offsets = raw["clip_offsets"].astype(np.int64)
    qpos_all = raw["qpos"].astype(np.float32)
    clip_ids = [str(x) for x in raw["clip_ids"].tolist()]
    categories = [str(x) for x in raw["categories"].tolist()]
    source_sets = [str(x) for x in raw["source_sets"].tolist()] if "source_sets" in raw else ["unknown"] * len(clip_ids)
    motion_classes = [str(x) for x in raw["motion_classes"].tolist()] if "motion_classes" in raw else ["unknown"] * len(clip_ids)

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

    OUT_BANK.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        OUT_BANK,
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
        default_pose=raw["default_pose"] if "default_pose" in raw else np.zeros(14, dtype=np.float32),
        joint_names=raw["joint_names"] if "joint_names" in raw else np.asarray([]),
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

    # Pick stratified 8-clip subset (4 locomotion + 4 expressive, prioritizing high-slew clips)
    loco_idx = sorted(
        [i for i, c in enumerate(motion_classes) if c == "locomotion"],
        key=lambda i: -before_rows[i]["max_slew_rad_per_tick"],
    )[:4]
    expr_idx = sorted(
        [i for i, c in enumerate(motion_classes) if c != "locomotion"],
        key=lambda i: -before_rows[i]["max_slew_rad_per_tick"],
    )[:4]
    subset = loco_idx + expr_idx

    closed_loop: dict[str, Any] = {}
    for name, onnx_p in CANDIDATES.items():
        if onnx_p.is_file():
            closed_loop[name] = {
                "before_bank": _eval_closed_loop_subset(onnx_p, HELD_OUT_BANK, subset, max_slew_rad=0.24),
                "after_spacetime_bank": _eval_closed_loop_subset(onnx_p, OUT_BANK, subset, max_slew_rad=0.24),
            }

    report = {
        "input_bank": str(HELD_OUT_BANK),
        "output_bank": str(OUT_BANK),
        "num_clips": n_clips,
        "total_solve_time_s": total_time_s,
        "per_clip_solve_time_s": _agg_stats(solve_times),
        "before": before_sum,
        "after": after_sum,
        "closed_loop_8clip_max_slew_0_24": {
            "clip_ids": [clip_ids[i] for i in subset],
            "results": closed_loop,
        },
    }
    OUT_JSON.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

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
    print("=== Closed-Loop 8-Clip (--max-slew 0.24, 1.0 deg backlash, seed 101) ===")
    for name, res in closed_loop.items():
        print(f"  {name}:")
        print(f"    BEFORE: {res['before_bank']}")
        print(f"    AFTER:  {res['after_spacetime_bank']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
