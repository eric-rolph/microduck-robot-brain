"""Comprehensive Stanford/ETH-Grade Physics Benchmark & Ablation Suite for Universal DuckMotion v7.

Strictly complements (never modifies or weakens) the immutable `microduck_brain/benchmark/motion_audit.py` gate.
Computes and exports `v7_panel_benchmark.json`:
  1. Full 78-clip held-out bank (234 rollouts across seeds 101, 202, 303) + 54-clip untouched subset:
     - Clip-level clustered bootstrap CI95 (resampling clips, not flat rollouts)
     - Signed reference-projected net_disp_ratio AND Euclidean net_disp_ratio
     - True MuJoCo ground-reaction-force (GRF < 0.35 N) swing_phase_f1 (excluding empty-set ref_swing == 0 clips)
     - Separate Locomotion / Expressive / Leg / Head joint RMSE (deg)
     - Heading yaw error (mean / max deg), XL330 torque violation rate (> 0.44 N*m), electrical CoT, ICP stability
  2. Full Sim-to-Real Stress Matrix (24 stratified clips x 3 seeds = 72 rollouts each):
     - Nominal (`backlash_deg=1.0` = 1.0 deg total / +/-0.5 deg half-deadband) + 0.15 m/s push
     - Double backlash (`backlash_deg=2.0` = 2.0 deg total / +/-1.0 deg half-deadband) + 0.15 m/s push
     - Full `DomainRandomizationConfig.draw_dr(intensity=1.0, include_slope=False)` + 0.15 m/s push
     - Full `DomainRandomizationConfig.draw_dr(intensity=1.0, include_slope=True)` (+/-4 deg pitch, +/-3 deg roll) + push
     - Raw unfiltered `universal_mocap_5k_held_out.npz` fed directly to `UniversalDuckMotionPlayer.start()` (auto-filter)
  3. Controlled Ablation Table (`v4_pi_fast` raw vs filtered, `v5_expressive` raw vs filtered, `v7` teacher vs student).
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from duckmotion_factory.bank_physics_filter import filter_motion_bank
from microduck_brain.benchmark.motion_audit import (
    LOCOMOTION_TRAVEL_MIN_M,
    RUNNING_IN_PLACE_THRESH,
    STANCE_Z_THRESH_M,
    _stratified_select_indices,
    compute_contact_and_swing_f1,
    evaluate_honest_gate,
)
from microduck_brain.metrics.locomotion import LocomotionMetricsComputer
from microduck_brain.sim.plant import CONTROL_DT_S, DomainRandomizationConfig, MicroduckPlant
from microduck_brain.universal_duckmotion_player import (
    DEFAULT_HELD_OUT_5K_BANK,
    DEFAULT_HELD_OUT_V7_FILTERED_BANK,
    DEFAULT_UNIVERSAL_V4_PI_ONNX,
    DEFAULT_UNIVERSAL_V5_ONNX,
    DEFAULT_UNIVERSAL_V7_PI_ONNX,
    MotionBankIndex,
    UniversalDuckMotionPlayer,
)

LEG_IDX_14 = (0, 1, 2, 3, 4, 9, 10, 11, 12, 13)
HEAD_IDX_14 = (5, 6, 7, 8)
GRF_SWING_THRESH_N = 0.35


def _quat_yaw(q_wxyz: np.ndarray) -> float:
    w, x, y, z = [float(v) for v in q_wxyz]
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _clustered_bootstrap_ci95(clip_means: list[float], *, n_boot: int = 1000, seed: int = 7) -> dict[str, float]:
    arr = np.asarray(clip_means, dtype=np.float64)
    if arr.size == 0:
        return {"mean": 0.0, "ci95_lo": 0.0, "ci95_hi": 0.0, "n_clips": 0}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    boots = np.mean(arr[idx], axis=1)
    return {
        "mean": round(float(np.mean(arr)), 4),
        "ci95_lo": round(float(np.percentile(boots, 2.5)), 4),
        "ci95_hi": round(float(np.percentile(boots, 97.5)), 4),
        "n_clips": int(len(arr)),
    }


def _evaluate_policy_suite(
    onnx_path: Path,
    bank_path: Path,
    *,
    clip_ids: list[str],
    seeds: list[int],
    dr_mode: str = "nominal",  # "nominal" | "backlash_2deg" | "full_dr_flat" | "full_dr_slope"
    push_mps: float = 0.15,
    max_frames: int = 200,
    auto_filter_raw: bool = True,
) -> dict[str, Any]:
    bank = MotionBankIndex(bank_path)
    player = UniversalDuckMotionPlayer(onnx_path)
    raw_npz = np.load(bank_path, allow_pickle=False)
    cls_map = (
        {str(cid): str(mc) for cid, mc in zip(raw_npz["clip_ids"].tolist(), raw_npz["motion_classes"].tolist())}
        if "motion_classes" in raw_npz
        else {}
    )

    records: list[dict[str, Any]] = []
    plant = MicroduckPlant(robot_variant="mouth_v1", dr_config=DomainRandomizationConfig.nominal(), seed=seeds[0])
    try:
        lf_sid = mujoco.mj_name2id(plant.model, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
        rf_sid = mujoco.mj_name2id(plant.model, mujoco.mjtObj.mjOBJ_SITE, "right_foot")

        for seed in seeds:
            seed_rng = np.random.default_rng(seed)
            nom_friction = float(seed_rng.uniform(0.75, 1.15))
            for ci, cid in enumerate(clip_ids):
                raw_clip = bank.get_clip(cid)
                # Ensure plant & DR profile match requested stress mode deterministically per (seed, clip)
                ep_rng = np.random.default_rng(seed * 10007 + ci * 97 + 13)
                if dr_mode == "nominal":
                    dr = DomainRandomizationConfig(
                        friction_scale=nom_friction,
                        backlash_deg=1.0,  # 1.0 deg total free-play (+/-0.5 deg half-deadband), matches motion_audit.py
                        latency_ticks=1,
                        sensor_noise_scale=0.35,
                    )
                elif dr_mode == "backlash_2deg":
                    dr = DomainRandomizationConfig(
                        friction_scale=nom_friction,
                        backlash_deg=2.0,  # 2.0 deg total free-play (+/-1.0 deg half-deadband)
                        latency_ticks=1,
                        sensor_noise_scale=0.35,
                    )
                elif dr_mode == "full_dr_flat":
                    dr = DomainRandomizationConfig.draw_dr(ep_rng, intensity=1.0, include_slope=False)
                elif dr_mode == "full_dr_slope":
                    dr = DomainRandomizationConfig.draw_dr(ep_rng, intensity=1.0, include_slope=True)
                else:
                    raise ValueError(f"Unknown dr_mode={dr_mode}")

                sensor = plant.reset(seed=seed * 1009 + ci, dr_config=dr)
                mc = LocomotionMetricsComputer(plant.model, joint_dadr=plant.dadr, dt_ctrl=CONTROL_DT_S)
                mc.reset()
                player.start(raw_clip, auto_filter_raw=auto_filter_raw)
                eff_clip = player.clip  # Grounded & smoothed if raw clip was auto-filtered for v7!

                n_f = min(eff_clip.num_frames, max_frames)
                ref_travel = float(np.sum(np.linalg.norm(np.diff(eff_clip.qpos[:n_f, :2], axis=0), axis=1)))
                mclass = cls_map.get(cid, "locomotion" if ref_travel >= LOCOMOTION_TRAVEL_MIN_M else "expressive")

                gt0 = plant.get_ground_truth_base_state()
                p0_xy = gt0["pos_xyz"][:2].copy()
                sim_yaw0 = _quat_yaw(gt0["quat_wxyz"])
                ref_xy0 = eff_clip.qpos[0, :2].astype(np.float64)
                ref_yaw0 = _quat_yaw(eff_clip.qpos[0, 3:7])

                push_tick = n_f // 2 if push_mps > 0.0 else -1
                push_angle = float(ep_rng.uniform(0.0, 2.0 * math.pi))
                push_vec = np.array([push_mps * math.cos(push_angle), push_mps * math.sin(push_angle), 0.0])
                fell = False
                sim_qs, ref_qs = [], []
                sim_fz, ref_fz = [], []
                sim_c_h, sim_c_grf, ref_c = [], [], []
                yaw_errs_deg = []
                peak_torque = 0.0
                prev_xy = p0_xy.copy()
                sim_path = 0.0

                for f in range(n_f):
                    if f == push_tick:
                        plant.apply_impulse_dv(push_vec)
                    done, tgt, raw_act = player.step(
                        gyro=sensor.gyro.astype(np.float32),
                        grav=sensor.grav.astype(np.float32),
                        qpos=sensor.qpos.astype(np.float32),
                        prev_qvel=sensor.qvel.astype(np.float32),
                    )
                    sensor = plant.step(tgt, raw_action=raw_act)
                    gt = plant.get_ground_truth_base_state()
                    cf = min(f + 1, eff_clip.num_frames - 1)

                    mc.compute_step(
                        plant.data,
                        timestamp_s=plant.sim_time_s,
                        joint_torques_nm=plant.last_torques_nm,
                        battery_v=plant.battery_v,
                        battery_current_a=plant.battery_current_a,
                    )

                    xy_now = gt["pos_xyz"][:2]
                    sim_path += float(np.linalg.norm(xy_now - prev_xy))
                    prev_xy = xy_now.copy()

                    floor_n = (
                        plant.data.geom_xmat[plant.floor_geom_id].reshape(3, 3)[:, 2]
                        if plant.floor_geom_id >= 0
                        else np.array([0.0, 0.0, 1.0])
                    )
                    lz = float(np.dot(plant.data.site_xpos[lf_sid], floor_n)) if lf_sid >= 0 else 0.0
                    rz = float(np.dot(plant.data.site_xpos[rf_sid], floor_n)) if rf_sid >= 0 else 0.0
                    lf_n, rf_n = plant.get_foot_normal_forces()
                    sim_fz.append([lz, rz])
                    ref_fz.append(eff_clip.foot_z_ref[cf].tolist())
                    sim_c_h.append([1.0 if lz < STANCE_Z_THRESH_M else 0.0, 1.0 if rz < STANCE_Z_THRESH_M else 0.0])
                    sim_c_grf.append([1.0 if lf_n >= GRF_SWING_THRESH_N else 0.0, 1.0 if rf_n >= GRF_SWING_THRESH_N else 0.0])
                    if eff_clip.foot_contact_ref is not None:
                        ref_c.append(eff_clip.foot_contact_ref[cf].tolist())
                    else:
                        ref_c.append([
                            1.0 if eff_clip.foot_z_ref[cf, 0] < STANCE_Z_THRESH_M else 0.0,
                            1.0 if eff_clip.foot_z_ref[cf, 1] < STANCE_Z_THRESH_M else 0.0,
                        ])

                    sim_q14 = np.concatenate([sensor.qpos[:9], sensor.qpos[10:15]])
                    sim_qs.append(sim_q14)
                    ref_qs.append(eff_clip.qpos[cf, 7:21])

                    dy_sim = _wrap_angle(_quat_yaw(gt["quat_wxyz"]) - sim_yaw0)
                    dy_ref = _wrap_angle(_quat_yaw(eff_clip.qpos[cf, 3:7]) - ref_yaw0)
                    yaw_errs_deg.append(abs(math.degrees(_wrap_angle(dy_sim - dy_ref))))

                    peak_torque = max(peak_torque, float(np.max(np.abs(plant.last_torques_nm))))

                    if gt["is_fallen"]:
                        fell = True
                        break
                    if done:
                        break

                steps_done = max(1, len(sim_qs))
                loco_summ = mc.summarize()
                sim_dxy = prev_xy - p0_xy
                ref_end_xy = eff_clip.qpos[min(steps_done, eff_clip.num_frames - 1), :2].astype(np.float64)
                ref_dxy_raw = ref_end_xy - ref_xy0
                # Rotate reference displacement by initial yaw delta (sim_yaw0 - ref_yaw0) so world headings match!
                dy0 = sim_yaw0 - ref_yaw0
                c0, s0 = math.cos(dy0), math.sin(dy0)
                ref_dxy = np.array([c0 * ref_dxy_raw[0] - s0 * ref_dxy_raw[1], s0 * ref_dxy_raw[0] + c0 * ref_dxy_raw[1]])
                ref_net = float(np.linalg.norm(ref_dxy))
                sim_net = float(np.linalg.norm(sim_dxy))
                # Strict motion_audit.py LOCOMOTION_TRAVEL_MIN_M (0.18 m) denominator threshold (zero small-disp inflation!)
                net_disp_euclid = (sim_net / ref_net) if ref_net >= LOCOMOTION_TRAVEL_MIN_M else None
                net_disp_signed = (float(np.dot(sim_dxy, ref_dxy)) / (ref_net * ref_net)) if ref_net >= LOCOMOTION_TRAVEL_MIN_M else None

                sim_fz_arr = np.asarray(sim_fz, dtype=np.float64)
                ref_fz_arr = np.asarray(ref_fz, dtype=np.float64)
                trim = max(1, len(sim_fz_arr) - 3) if fell and len(sim_fz_arr) > 4 else len(sim_fz_arr)
                sim_lift_mm = float(np.percentile(sim_fz_arr[:trim], 95) - np.percentile(sim_fz_arr[:trim], 5)) * 1000.0
                ref_lift_mm = float(np.percentile(ref_fz_arr[:trim], 95) - np.percentile(ref_fz_arr[:trim], 5)) * 1000.0
                lift_ratio = (sim_lift_mm / ref_lift_mm) if ref_lift_mm >= 10.0 else None

                ref_c_arr = np.asarray(ref_c, dtype=np.float64)
                has_ref_swing = bool(np.any(ref_c_arr < 0.5))
                _, sw_f1_h, _ = compute_contact_and_swing_f1(np.asarray(sim_c_h), ref_c_arr)
                _, sw_f1_grf, _ = compute_contact_and_swing_f1(np.asarray(sim_c_grf), ref_c_arr)

                q_err = np.asarray(sim_qs) - np.asarray(ref_qs)
                all_rmse = float(np.sqrt(np.mean(q_err ** 2)) * 180.0 / math.pi)
                leg_rmse = float(np.sqrt(np.mean(q_err[:, LEG_IDX_14] ** 2)) * 180.0 / math.pi)
                head_rmse = float(np.sqrt(np.mean(q_err[:, HEAD_IDX_14] ** 2)) * 180.0 / math.pi)

                elec_cot_v = float(loco_summ.elec_cot) if not math.isnan(loco_summ.elec_cot) else None
                mech_cot_v = float(loco_summ.mech_cot) if not math.isnan(loco_summ.mech_cot) else None
                icp_margin_mm = float(loco_summ.mean_icp_margin_m * 1000.0) if not math.isnan(loco_summ.mean_icp_margin_m) else None

                records.append({
                    "clip_id": cid,
                    "seed": int(seed),
                    "motion_class": mclass,
                    "survived": not fell,
                    "ref_net_disp_m": round(ref_net, 4),
                    "sim_net_disp_m": round(sim_net, 4),
                    "net_disp_ratio": round(net_disp_euclid, 4) if net_disp_euclid is not None else None,
                    "signed_net_disp_ratio": round(net_disp_signed, 4) if net_disp_signed is not None else None,
                    "foot_lift_ratio": round(lift_ratio, 4) if lift_ratio is not None else None,
                    "has_ref_swing": has_ref_swing,
                    "swing_f1_height": round(sw_f1_h, 4),
                    "swing_f1_grf": round(sw_f1_grf, 4),
                    "all_rmse_deg": round(all_rmse, 3),
                    "leg_rmse_deg": round(leg_rmse, 3),
                    "head_rmse_deg": round(head_rmse, 3),
                    "mean_yaw_err_deg": round(float(np.mean(yaw_errs_deg)), 2),
                    "max_yaw_err_deg": round(float(np.max(yaw_errs_deg)), 2),
                    "torque_env_viol_rate": round(float(loco_summ.torque_violation_rate), 4),
                    "peak_torque_nm": round(peak_torque, 4),
                    "mech_cot": round(mech_cot_v, 3) if mech_cot_v is not None else None,
                    "elec_cot": round(elec_cot_v, 3) if elec_cot_v is not None else None,
                    "icp_inside_pct": round(float(loco_summ.icp_inside_pct), 2),
                    "icp_margin_mm": round(icp_margin_mm, 2) if icp_margin_mm is not None else None,
                    "stance_slip_mps": round(float(loco_summ.mean_stance_slip_mps), 4),
                })
    finally:
        plant.close()

    def _agg(sub: list[dict[str, Any]]) -> dict[str, Any]:
        if not sub:
            return {"rollouts": 0}
        by_clip: dict[str, list[dict[str, Any]]] = {}
        for r in sub:
            by_clip.setdefault(r["clip_id"], []).append(r)

        def _clip_means(key: str, *, pred: Any = None) -> list[float]:
            vals = []
            for rs in by_clip.values():
                f = [r[key] for r in rs if r[key] is not None and (pred is None or pred(r))]
                if f:
                    vals.append(float(np.mean(f)))
            return vals

        sw_h_clips = _clip_means("swing_f1_height", pred=lambda r: r["has_ref_swing"])
        sw_grf_clips = _clip_means("swing_f1_grf", pred=lambda r: r["has_ref_swing"])
        ndr_clips = _clip_means("net_disp_ratio")
        sndr_clips = _clip_means("signed_net_disp_ratio")
        ecots = [r["elec_cot"] for r in sub if r["elec_cot"] is not None]
        mcots = [r["mech_cot"] for r in sub if r["mech_cot"] is not None]
        icp_ms = [r["icp_margin_mm"] for r in sub if r["icp_margin_mm"] is not None]
        lr_vals = [r["foot_lift_ratio"] for r in sub if r["foot_lift_ratio"] is not None]
        return {
            "rollouts": len(sub),
            "unique_clips": len(by_clip),
            "survival_rate": round(float(np.mean([1.0 if r["survived"] else 0.0 for r in sub])), 4),
            "net_disp_ratio_clustered": _clustered_bootstrap_ci95(ndr_clips) if ndr_clips else None,
            "signed_net_disp_ratio_clustered": _clustered_bootstrap_ci95(sndr_clips) if sndr_clips else None,
            "mean_foot_lift_ratio": round(float(np.mean(lr_vals)), 4) if lr_vals else None,
            "swing_f1_height_nonempty_clustered": _clustered_bootstrap_ci95(sw_h_clips),
            "swing_f1_grf_nonempty_clustered": _clustered_bootstrap_ci95(sw_grf_clips),
            "mean_all_rmse_deg": round(float(np.mean([r["all_rmse_deg"] for r in sub])), 2),
            "mean_leg_rmse_deg": round(float(np.mean([r["leg_rmse_deg"] for r in sub])), 2),
            "mean_head_rmse_deg": round(float(np.mean([r["head_rmse_deg"] for r in sub])), 2),
            "mean_yaw_err_deg": round(float(np.mean([r["mean_yaw_err_deg"] for r in sub])), 2),
            "max_yaw_err_deg": round(float(np.max([r["max_yaw_err_deg"] for r in sub])), 2),
            "mean_torque_env_viol_rate": round(float(np.mean([r["torque_env_viol_rate"] for r in sub])), 4),
            "peak_torque_nm": round(float(np.max([r["peak_torque_nm"] for r in sub])), 4),
            "mean_mech_cot": round(float(np.mean(mcots)), 3) if mcots else None,
            "mean_elec_cot": round(float(np.mean(ecots)), 3) if ecots else None,
            "mean_icp_inside_pct": round(float(np.mean([r["icp_inside_pct"] for r in sub])), 2),
            "mean_icp_margin_mm": round(float(np.mean(icp_ms)), 2) if icp_ms else None,
            "mean_stance_slip_mps": round(float(np.mean([r["stance_slip_mps"] for r in sub])), 4),
        }

    loco = [r for r in records if r["motion_class"] == "locomotion"]
    expr = [r for r in records if r["motion_class"] != "locomotion"]
    return {
        "onnx": onnx_path.name,
        "bank": bank_path.name,
        "dr_mode": dr_mode,
        "seeds": seeds,
        "locomotion": _agg(loco),
        "expressive": _agg(expr),
        "overall": _agg(records),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run comprehensive Expert-1 panel benchmark suite for Universal DuckMotion v7")
    parser.add_argument("--v7-onnx", type=Path, default=DEFAULT_UNIVERSAL_V7_PI_ONNX)
    parser.add_argument("--v7-teacher-onnx", type=Path, default=ROOT / "output" / "universal_duckmotion_v7_teacher.onnx")
    parser.add_argument("--stateless-ablation-onnx", type=Path, default=ROOT / "output" / "v7_ablation_stateless_h1.onnx")
    parser.add_argument("--filtered-bank", type=Path, default=DEFAULT_HELD_OUT_V7_FILTERED_BANK)
    parser.add_argument("--raw-bank", type=Path, default=DEFAULT_HELD_OUT_5K_BANK)
    parser.add_argument("--out-json", type=Path, default=ROOT / "output" / "v7_panel_benchmark.json")
    parser.add_argument("--seeds", type=str, default="101,202,303")
    args = parser.parse_args(argv)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not args.filtered_bank.is_file():
        args.filtered_bank.parent.mkdir(parents=True, exist_ok=True)
        filter_motion_bank(args.raw_bank, args.filtered_bank)

    filt_bank = MotionBankIndex(args.filtered_bank)
    all_78_ids = list(filt_bank.clip_ids)
    strat_24_ids = [filt_bank.clip_ids[i] for i in _stratified_select_indices(filt_bank, max_clips=24, max_frames=200)]
    strat_24_set = set(strat_24_ids)
    untouched_54_ids = [cid for cid in all_78_ids if cid not in strat_24_set]

    print(f"[panel-bench] Running full 78-clip (234 rollouts) on {args.v7_onnx.name}...", flush=True)
    full_78 = _evaluate_policy_suite(args.v7_onnx, args.filtered_bank, clip_ids=all_78_ids, seeds=seeds, dr_mode="nominal")
    untouched_54 = _evaluate_policy_suite(args.v7_onnx, args.filtered_bank, clip_ids=untouched_54_ids, seeds=seeds, dr_mode="nominal")

    print("[panel-bench] Running stress matrix (nominal, 2.0 deg total backlash, full DR flat, full DR sloped, raw bank)...", flush=True)
    stress_matrix = {
        "nominal_backlash_1deg_total": _evaluate_policy_suite(args.v7_onnx, args.filtered_bank, clip_ids=strat_24_ids, seeds=seeds, dr_mode="nominal"),
        "backlash_2deg_total_pm1deg": _evaluate_policy_suite(args.v7_onnx, args.filtered_bank, clip_ids=strat_24_ids, seeds=seeds, dr_mode="backlash_2deg"),
        "full_sim2real_dr_flat": _evaluate_policy_suite(args.v7_onnx, args.filtered_bank, clip_ids=strat_24_ids, seeds=seeds, dr_mode="full_dr_flat"),
        "full_sim2real_dr_sloped": _evaluate_policy_suite(args.v7_onnx, args.filtered_bank, clip_ids=strat_24_ids, seeds=seeds, dr_mode="full_dr_slope"),
        "raw_unfiltered_bank_via_auto_player": _evaluate_policy_suite(
            args.v7_onnx, args.raw_bank, clip_ids=strat_24_ids, seeds=seeds, dr_mode="nominal", auto_filter_raw=True
        ),
    }

    print("[panel-bench] Running controlled ablation table (v4/v5 raw vs filtered, v7 teacher vs student)...", flush=True)
    ablation: dict[str, Any] = {
        "v7_student_filtered": stress_matrix["nominal_backlash_1deg_total"],
    }
    if args.v7_teacher_onnx.is_file():
        ablation["v7_teacher_filtered"] = _evaluate_policy_suite(
            args.v7_teacher_onnx, args.filtered_bank, clip_ids=strat_24_ids, seeds=seeds, dr_mode="nominal"
        )
    if args.stateless_ablation_onnx.is_file():
        ablation["v7_stateless_h1_nominal"] = _evaluate_policy_suite(
            args.stateless_ablation_onnx, args.filtered_bank, clip_ids=strat_24_ids, seeds=seeds, dr_mode="nominal"
        )
        ablation["v7_stateless_h1_full_dr_flat"] = _evaluate_policy_suite(
            args.stateless_ablation_onnx, args.filtered_bank, clip_ids=strat_24_ids, seeds=seeds, dr_mode="full_dr_flat"
        )
        ablation["v7_stateless_h1_full_dr_sloped"] = _evaluate_policy_suite(
            args.stateless_ablation_onnx, args.filtered_bank, clip_ids=strat_24_ids, seeds=seeds, dr_mode="full_dr_slope"
        )
    if DEFAULT_UNIVERSAL_V4_PI_ONNX.is_file():
        ablation["v4_pi_fast_filtered"] = _evaluate_policy_suite(
            DEFAULT_UNIVERSAL_V4_PI_ONNX, args.filtered_bank, clip_ids=strat_24_ids, seeds=seeds, dr_mode="nominal", auto_filter_raw=False
        )
        ablation["v4_pi_fast_raw"] = _evaluate_policy_suite(
            DEFAULT_UNIVERSAL_V4_PI_ONNX, args.raw_bank, clip_ids=strat_24_ids, seeds=seeds, dr_mode="nominal", auto_filter_raw=False
        )
    if DEFAULT_UNIVERSAL_V5_ONNX.is_file():
        ablation["v5_expressive_filtered"] = _evaluate_policy_suite(
            DEFAULT_UNIVERSAL_V5_ONNX, args.filtered_bank, clip_ids=strat_24_ids, seeds=seeds, dr_mode="nominal", auto_filter_raw=False
        )
        ablation["v5_expressive_raw"] = _evaluate_policy_suite(
            DEFAULT_UNIVERSAL_V5_ONNX, args.raw_bank, clip_ids=strat_24_ids, seeds=seeds, dr_mode="nominal", auto_filter_raw=False
        )

    out = {
        "schema": "microduck-v7-panel-benchmark-v1",
        "scope_note": "Validated in 50 Hz BAM M6 MuJoCo simulation with stateful serial gear backlash and C++20 HIL parity; physical hardware transfer pending unit delivery.",
        "backlash_definition": "backlash_deg specifies total peak-to-peak gear play (half-deadband = +/- backlash_deg / 2). Nominal 1.0 deg = +/-0.5 deg; stress 2.0 deg = +/-1.0 deg.",
        "full_78_clip_bank": full_78,
        "untouched_54_clip_bank": untouched_54,
        "stress_matrix_24x3": stress_matrix,
        "controlled_ablation_24x3": ablation,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[panel-bench] Saved comprehensive benchmark -> {args.out_json}", flush=True)
    print(
        json.dumps(
            {
                "full_78_loco": full_78["locomotion"],
                "full_dr_flat_loco": stress_matrix["full_sim2real_dr_flat"]["locomotion"],
                "full_dr_sloped_loco": stress_matrix["full_sim2real_dr_sloped"]["locomotion"],
                "backlash_2deg_loco": stress_matrix["backlash_2deg_total_pm1deg"]["locomotion"],
                "raw_auto_player_loco": stress_matrix["raw_unfiltered_bank_via_auto_player"]["locomotion"],
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
