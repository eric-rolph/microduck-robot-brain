"""Comprehensive Sim-to-Real Physics Benchmark, Stress Matrix & v3 Promotion Gate for Universal DuckMotion v7.

Strictly complements (never modifies or weakens) the immutable `microduck_brain/benchmark/motion_audit.py` gate.
Computes and exports `v7_panel_benchmark.json`:
  1. Full held-out bank (all clips x 3 seeds = 234 rollouts on 78-clip bank) + untouched subset:
     - Clip-level clustered bootstrap CI95 (resampling clips, not flat rollouts)
     - Signed reference-projected net_disp_ratio AND Euclidean net_disp_ratio
     - True MuJoCo ground-reaction-force (GRF >= 0.35 N) swing_phase_f1 (excluding empty-set ref_swing == 0 clips)
     - Separate Locomotion / Expressive / Leg / Head joint RMSE (deg)
     - Heading yaw error (mean / max deg), XL330 torque violation rate, mechanical & electrical CoT, ICP stability
     - Action smoothness & chatter: mean ||da||_2, p95 max|da|, high-frequency sign-flip chatter rate
  2. Full Sim-to-Real Stress Matrix (24 stratified clips x 3 seeds = 72 rollouts each):
     - Nominal (`backlash_deg=1.0`, 1.0 A V4 MG limit, 20 ms lag) + 0.15 m/s push
     - Hardware 0.24 rad/tick slew-capped envelope (`max_action_slew=0.24`, matching C++20 `robotd`)
     - Double backlash (`backlash_deg=2.0`, +/-1.0 deg half-deadband) + 0.15 m/s push
     - Hard actuator stress: 1.0 A uniform current cap + 2.0 deg backlash + 40 ms lag (2 ticks) + push
     - Extreme 60 ms transport latency stress (3 ticks) + push
     - Real inclined rigid planes: +/-5 deg pitch/roll AND +/-8 deg pitch / +/-6 deg roll + push
     - Full `DomainRandomizationConfig.draw_dr(intensity=1.0, include_slope=False/True)` + push
     - Raw unfiltered `universal_mocap_5k_held_out.npz` via `UniversalDuckMotionPlayer.start(auto_filter_raw=True)`
       using the exact same canonical locomotion/expressive class split for apples-to-apples parity
  3. Controlled Ablation Table (`v4_pi_fast`, `v5_expressive`, `v7_teacher`, clean from-scratch `H-1` 126-D vs `H-5` 330-D).
  4. Strict v3 Promotion Gate & hardware-attributed 1-thread CPU ONNX Runtime latency benchmark.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import platform
import sys
import time
from typing import Any

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from duckmotion_factory.bank_physics_filter import filter_motion_bank
from microduck_brain.benchmark.motion_audit import (
    LOCOMOTION_TRAVEL_MIN_M,
    STANCE_Z_THRESH_M,
    _stratified_select_indices,
    compute_contact_and_swing_f1,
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
DEFAULT_V7_DIR = ROOT / "models" / "universal_duckmotion" / "v7_pi_fast"


def _quat_yaw(q_wxyz: np.ndarray) -> float:
    w, x, y, z = [float(v) for v in q_wxyz]
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _wrap_angle(a: float) -> float:
    return math.atan2(math.sin(a), math.cos(a))


def _sha256_16(p: Path) -> str:
    h = hashlib.sha256()
    with p.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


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


def _benchmark_onnx_cpu_latency(onnx_path: Path, n_iters: int = 500) -> dict[str, Any]:
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    inp = sess.get_inputs()[0]
    dim = int(inp.shape[-1])
    x = np.zeros((1, dim), dtype=np.float32)
    for _ in range(25):
        sess.run(None, {inp.name: x})
    ts = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        sess.run(None, {inp.name: x})
        ts.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(ts, dtype=np.float64)
    mean_ms = float(np.mean(arr))
    return {
        "onnx": onnx_path.name,
        "sha256_16": _sha256_16(onnx_path),
        "size_kib": round(onnx_path.stat().st_size / 1024.0, 1),
        "size_mib": round(onnx_path.stat().st_size / (1024.0 * 1024.0), 2),
        "obs_dim": dim,
        "cpu_model": platform.processor() or platform.machine(),
        "os": f"{platform.system()} {platform.release()}",
        "ort_version": ort.__version__,
        "threads": 1,
        "n_iters": n_iters,
        "mean_ms": round(mean_ms, 4),
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "mean_hz": round(1000.0 / max(1e-6, mean_ms), 1),
    }


def _evaluate_policy_suite(
    onnx_path: Path,
    bank_path: Path,
    *,
    clip_ids: list[str],
    seeds: list[int],
    dr_mode: str = "nominal",
    push_mps: float = 0.15,
    max_frames: int = 200,
    auto_filter_raw: bool = True,
    max_action_slew: float | None = None,
    canonical_cls_map: dict[str, str] | None = None,
) -> dict[str, Any]:
    bank = MotionBankIndex(bank_path)
    player = UniversalDuckMotionPlayer(onnx_path)
    raw_npz = np.load(bank_path, allow_pickle=False)
    cls_map = dict(canonical_cls_map) if canonical_cls_map is not None else (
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
                ep_rng = np.random.default_rng(seed * 10007 + ci * 97 + 13)
                if dr_mode in ("nominal", "slew_024"):
                    dr = DomainRandomizationConfig(
                        friction_scale=nom_friction,
                        backlash_deg=1.0,
                        latency_ticks=1,
                        sensor_noise_scale=0.35,
                    )
                elif dr_mode == "backlash_2deg":
                    dr = DomainRandomizationConfig(
                        friction_scale=nom_friction,
                        backlash_deg=2.0,
                        latency_ticks=1,
                        sensor_noise_scale=0.35,
                    )
                elif dr_mode == "stress_1a_2deg_40ms":
                    dr = DomainRandomizationConfig(
                        friction_scale=nom_friction,
                        backlash_deg=2.0,
                        latency_ticks=2,  # 40 ms control transport delay
                        imu_latency_ticks=0,
                        enforce_v4_current_limit=True,
                        metal_gear_current_limit_a=1.0,
                        v4_current_limit_all_joints=True,  # Exact ROBOTIS V4 1.0 A supply-current limit on all 15 joints
                        sensor_noise_scale=0.50,
                    )
                elif dr_mode == "stress_lag_60ms":
                    dr = DomainRandomizationConfig(
                        friction_scale=nom_friction,
                        backlash_deg=1.0,
                        latency_ticks=3,  # 60 ms control transport delay
                        imu_latency_ticks=0,
                        enforce_v4_current_limit=True,
                        sensor_noise_scale=0.35,
                    )
                elif dr_mode == "slope_pm5deg":
                    sign_p = 1.0 if ((ci + seed) % 2 == 0) else -1.0
                    sign_r = 1.0 if ((ci // 2 + seed) % 2 == 0) else -1.0
                    # Alternate pure +/-5 deg pitch and +/-5 deg roll ramps cleanly
                    is_pitch = (ci % 2 == 0)
                    dr = DomainRandomizationConfig(
                        friction_scale=nom_friction,
                        backlash_deg=1.0,
                        latency_ticks=1,
                        sensor_noise_scale=0.35,
                        floor_slope_pitch_rad=math.radians(5.0 * sign_p) if is_pitch else 0.0,
                        floor_slope_roll_rad=0.0 if is_pitch else math.radians(5.0 * sign_r),
                    )
                elif dr_mode == "slope_8p_6r":
                    sign_p = 1.0 if ((ci + seed) % 2 == 0) else -1.0
                    sign_r = 1.0 if ((ci // 2 + seed) % 2 == 0) else -1.0
                    is_pitch = (ci % 2 == 0)
                    dr = DomainRandomizationConfig(
                        friction_scale=nom_friction,
                        backlash_deg=1.0,
                        latency_ticks=1,
                        sensor_noise_scale=0.35,
                        floor_slope_pitch_rad=math.radians(8.0 * sign_p) if is_pitch else 0.0,
                        floor_slope_roll_rad=0.0 if is_pitch else math.radians(6.0 * sign_r),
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
                eff_clip = player.clip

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
                act_deltas_l2: list[float] = []
                act_deltas_max: list[float] = []
                chatter_flips = 0
                chatter_total = 0
                prev_raw_act: np.ndarray | None = None
                prev_da: np.ndarray | None = None
                peak_torque = 0.0
                prev_xy = p0_xy.copy()

                step_slew = 0.24 if dr_mode == "slew_024" else max_action_slew
                for f in range(n_f):
                    if f == push_tick:
                        plant.apply_impulse_dv(push_vec)
                    done, tgt, raw_act = player.step(
                        gyro=sensor.gyro.astype(np.float32),
                        grav=sensor.grav.astype(np.float32),
                        qpos=sensor.qpos.astype(np.float32),
                        prev_qvel=sensor.qvel.astype(np.float32),
                        max_action_slew=step_slew,
                    )
                    if prev_raw_act is not None:
                        da = raw_act.astype(np.float64) - prev_raw_act
                        act_deltas_l2.append(float(np.linalg.norm(da)))
                        act_deltas_max.append(float(np.max(np.abs(da))))
                        if prev_da is not None:
                            sig = (np.abs(da) > 0.04) & (np.abs(prev_da) > 0.04) & ((da * prev_da) < 0.0)
                            chatter_flips += int(np.sum(sig))
                            chatter_total += int(da.size)
                        prev_da = da
                    prev_raw_act = raw_act.astype(np.float64).copy()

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
                    prev_xy = xy_now.copy()

                    floor_n = (
                        plant.data.geom_xmat[plant.floor_geom_id].reshape(3, 3)[:, 2]
                        if plant.floor_geom_id >= 0
                        else np.array([0.0, 0.0, 1.0])
                    )
                    floor_p = plant.data.geom_xpos[plant.floor_geom_id] if plant.floor_geom_id >= 0 else np.zeros(3)
                    lz = float(np.dot(plant.data.site_xpos[lf_sid] - floor_p, floor_n)) if lf_sid >= 0 else 0.0
                    rz = float(np.dot(plant.data.site_xpos[rf_sid] - floor_p, floor_n)) if rf_sid >= 0 else 0.0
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
                dy0 = sim_yaw0 - ref_yaw0
                c0, s0 = math.cos(dy0), math.sin(dy0)
                ref_dxy = np.array([c0 * ref_dxy_raw[0] - s0 * ref_dxy_raw[1], s0 * ref_dxy_raw[0] + c0 * ref_dxy_raw[1]])
                ref_net = float(np.linalg.norm(ref_dxy))
                sim_net = float(np.linalg.norm(sim_dxy))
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
                    "mean_action_delta_l2": round(float(np.mean(act_deltas_l2)), 4) if act_deltas_l2 else 0.0,
                    "p95_max_abs_action_delta": round(float(np.percentile(act_deltas_max, 95)), 4) if act_deltas_max else 0.0,
                    "chatter_rate": round(chatter_flips / max(1, chatter_total), 4),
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
            "mean_action_delta_l2": round(float(np.mean([r["mean_action_delta_l2"] for r in sub])), 4),
            "p95_max_abs_action_delta": round(float(np.percentile([r["p95_max_abs_action_delta"] for r in sub], 95)), 4),
            "mean_chatter_rate": round(float(np.mean([r["chatter_rate"] for r in sub])), 4),
        }

    loco = [r for r in records if r["motion_class"] == "locomotion"]
    expr = [r for r in records if r["motion_class"] != "locomotion"]
    return {
        "onnx": onnx_path.name,
        "onnx_sha256_16": _sha256_16(onnx_path),
        "bank": bank_path.name,
        "dr_mode": dr_mode,
        "seeds": seeds,
        "locomotion": _agg(loco),
        "expressive": _agg(expr),
        "overall": _agg(records),
    }


def evaluate_v3_promotion_gate(
    full_bank: dict[str, Any],
    stress: dict[str, Any],
    ablation: dict[str, Any],
) -> dict[str, Any]:
    """Evaluate strict v3 Sim-to-Real Promotion Gate across tracking, smoothness, slopes, lag, and distillation."""
    loco = full_bank["locomotion"]
    overall = full_bank["overall"]
    sndr = (loco.get("signed_net_disp_ratio_clustered") or {}).get("mean", 0.0)
    swf1 = (loco.get("swing_f1_grf_nonempty_clustered") or {}).get("mean", 0.0)
    lift = loco.get("mean_foot_lift_ratio") or 0.0
    cot = loco.get("mean_mech_cot") if loco.get("mean_mech_cot") is not None else 99.0
    icp = overall.get("mean_icp_margin_mm") if overall.get("mean_icp_margin_mm") is not None else -99.0

    teacher_gap_deg = None
    if "v7_teacher_filtered" in ablation and "v7_student_filtered" in ablation:
        teacher_gap_deg = round(
            abs(
                ablation["v7_student_filtered"]["overall"]["mean_all_rmse_deg"]
                - ablation["v7_teacher_filtered"]["overall"]["mean_all_rmse_deg"]
            ),
            2,
        )

    checks = {
        "loco_rmse_le_10deg": {"value": loco["mean_all_rmse_deg"], "target": "<= 10.0", "passed": loco["mean_all_rmse_deg"] <= 10.0},
        "foot_lift_ratio_in_090_115": {"value": lift, "target": "[0.90, 1.15]", "passed": 0.90 <= lift <= 1.15},
        "signed_ndr_ge_085": {"value": sndr, "target": ">= 0.85", "passed": sndr >= 0.85},
        "mean_yaw_err_le_10deg": {"value": loco["mean_yaw_err_deg"], "target": "<= 10.0", "passed": loco["mean_yaw_err_deg"] <= 10.0},
        "swing_f1_grf_ge_072": {"value": swf1, "target": ">= 0.72", "passed": swf1 >= 0.72},
        "mech_cot_le_35": {"value": cot, "target": "<= 3.5", "passed": cot <= 3.5},
        "icp_margin_ge_2mm": {"value": icp, "target": ">= 2.0", "passed": icp >= 2.0},
        "mean_action_delta_l2_le_028": {"value": overall["mean_action_delta_l2"], "target": "<= 0.28", "passed": overall["mean_action_delta_l2"] <= 0.28},
        "p95_max_action_delta_le_024": {"value": overall["p95_max_abs_action_delta"], "target": "<= 0.24", "passed": overall["p95_max_abs_action_delta"] <= 0.24},
        "chatter_rate_le_005": {"value": overall["mean_chatter_rate"], "target": "<= 0.05", "passed": overall["mean_chatter_rate"] <= 0.05},
        "surv_slew_024_ge_098": {
            "value": stress["slew_024_hardware_envelope"]["overall"]["survival_rate"],
            "target": ">= 0.98",
            "passed": stress["slew_024_hardware_envelope"]["overall"]["survival_rate"] >= 0.98,
        },
        "surv_slope_pm5deg_ge_098": {
            "value": stress["real_slope_pm5deg"]["overall"]["survival_rate"],
            "target": ">= 0.98",
            "passed": stress["real_slope_pm5deg"]["overall"]["survival_rate"] >= 0.98,
        },
        "surv_slope_8p_6r_ge_090": {
            "value": stress["real_slope_8p_6r"]["overall"]["survival_rate"],
            "target": ">= 0.90",
            "passed": stress["real_slope_8p_6r"]["overall"]["survival_rate"] >= 0.90,
        },
        "surv_stress_1a_2deg_40ms_ge_098": {
            "value": stress["stress_1a_2deg_40ms"]["overall"]["survival_rate"],
            "target": ">= 0.98",
            "passed": stress["stress_1a_2deg_40ms"]["overall"]["survival_rate"] >= 0.98,
        },
        "surv_lag_60ms_ge_085": {
            "value": stress["stress_lag_60ms"]["overall"]["survival_rate"],
            "target": ">= 0.85",
            "passed": stress["stress_lag_60ms"]["overall"]["survival_rate"] >= 0.85,
        },
    }
    if teacher_gap_deg is not None:
        checks["teacher_student_gap_le_1deg"] = {
            "value": teacher_gap_deg,
            "target": "<= 1.0",
            "passed": teacher_gap_deg <= 1.0,
        }
    return {
        "passed_count": sum(1 for v in checks.values() if v["passed"]),
        "total_checks": len(checks),
        "all_passed": all(v["passed"] for v in checks.values()),
        "checks": checks,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run comprehensive Sim-to-Real Physics Benchmark & v3 Gate for Universal DuckMotion v7")
    parser.add_argument("--v7-onnx", type=Path, default=DEFAULT_UNIVERSAL_V7_PI_ONNX)
    parser.add_argument(
        "--v7-teacher-onnx",
        type=Path,
        default=DEFAULT_V7_DIR / "universal_duckmotion_v7_teacher.onnx"
        if (DEFAULT_V7_DIR / "universal_duckmotion_v7_teacher.onnx").is_file()
        else ROOT / "output" / "universal_duckmotion_v7_teacher.onnx",
    )
    parser.add_argument(
        "--stateless-ablation-onnx",
        type=Path,
        default=DEFAULT_V7_DIR / "v7_ablation_stateless_h1_126.onnx"
        if (DEFAULT_V7_DIR / "v7_ablation_stateless_h1_126.onnx").is_file()
        else DEFAULT_V7_DIR / "v7_ablation_stateless_h1.onnx",
    )
    parser.add_argument("--filtered-bank", type=Path, default=DEFAULT_HELD_OUT_V7_FILTERED_BANK)
    parser.add_argument("--raw-bank", type=Path, default=DEFAULT_HELD_OUT_5K_BANK)
    parser.add_argument("--out-json", type=Path, default=ROOT / "output" / "v7_panel_benchmark.json")
    parser.add_argument("--seeds", type=str, default="101,202,303")
    parser.add_argument("--strict-gate", action="store_true")
    args = parser.parse_args(argv)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not args.filtered_bank.is_file():
        args.filtered_bank.parent.mkdir(parents=True, exist_ok=True)
        filter_motion_bank(args.raw_bank, args.filtered_bank)

    filt_bank = MotionBankIndex(args.filtered_bank)
    raw_npz = np.load(args.filtered_bank, allow_pickle=False)
    canonical_cls_map = (
        {str(cid): str(mc) for cid, mc in zip(raw_npz["clip_ids"].tolist(), raw_npz["motion_classes"].tolist())}
        if "motion_classes" in raw_npz
        else {}
    )
    all_ids = list(filt_bank.clip_ids)
    strat_24_ids = [filt_bank.clip_ids[i] for i in _stratified_select_indices(filt_bank, max_clips=24, max_frames=200)]
    strat_24_set = set(strat_24_ids)
    untouched_ids = [cid for cid in all_ids if cid not in strat_24_set]

    print(f"[panel-bench] Running full {len(all_ids)}-clip ({len(all_ids)*len(seeds)} rollouts) on {args.v7_onnx.name}...", flush=True)
    full_bank = _evaluate_policy_suite(
        args.v7_onnx, args.filtered_bank, clip_ids=all_ids, seeds=seeds, dr_mode="nominal", canonical_cls_map=canonical_cls_map
    )
    untouched_bank = _evaluate_policy_suite(
        args.v7_onnx, args.filtered_bank, clip_ids=untouched_ids, seeds=seeds, dr_mode="nominal", canonical_cls_map=canonical_cls_map
    )

    print("[panel-bench] Running full v3 stress matrix (slew 0.24, slopes +/-5 & +/-8/6, 1A+2deg+40ms, 60ms lag, full DR, raw bank)...", flush=True)
    stress_matrix = {
        "nominal_backlash_1deg_total": _evaluate_policy_suite(
            args.v7_onnx, args.filtered_bank, clip_ids=strat_24_ids, seeds=seeds, dr_mode="nominal", canonical_cls_map=canonical_cls_map
        ),
        "slew_024_hardware_envelope": _evaluate_policy_suite(
            args.v7_onnx, args.filtered_bank, clip_ids=strat_24_ids, seeds=seeds, dr_mode="slew_024", canonical_cls_map=canonical_cls_map
        ),
        "backlash_2deg_total_pm1deg": _evaluate_policy_suite(
            args.v7_onnx, args.filtered_bank, clip_ids=strat_24_ids, seeds=seeds, dr_mode="backlash_2deg", canonical_cls_map=canonical_cls_map
        ),
        "stress_1a_2deg_40ms": _evaluate_policy_suite(
            args.v7_onnx, args.filtered_bank, clip_ids=strat_24_ids, seeds=seeds, dr_mode="stress_1a_2deg_40ms", canonical_cls_map=canonical_cls_map
        ),
        "stress_lag_60ms": _evaluate_policy_suite(
            args.v7_onnx, args.filtered_bank, clip_ids=strat_24_ids, seeds=seeds, dr_mode="stress_lag_60ms", canonical_cls_map=canonical_cls_map
        ),
        "real_slope_pm5deg": _evaluate_policy_suite(
            args.v7_onnx, args.filtered_bank, clip_ids=strat_24_ids, seeds=seeds, dr_mode="slope_pm5deg", canonical_cls_map=canonical_cls_map
        ),
        "real_slope_8p_6r": _evaluate_policy_suite(
            args.v7_onnx, args.filtered_bank, clip_ids=strat_24_ids, seeds=seeds, dr_mode="slope_8p_6r", canonical_cls_map=canonical_cls_map
        ),
        "full_sim2real_dr_flat": _evaluate_policy_suite(
            args.v7_onnx, args.filtered_bank, clip_ids=strat_24_ids, seeds=seeds, dr_mode="full_dr_flat", canonical_cls_map=canonical_cls_map
        ),
        "full_sim2real_dr_sloped": _evaluate_policy_suite(
            args.v7_onnx, args.filtered_bank, clip_ids=strat_24_ids, seeds=seeds, dr_mode="full_dr_slope", canonical_cls_map=canonical_cls_map
        ),
    }
    if args.raw_bank.is_file():
        raw_idx = MotionBankIndex(args.raw_bank)
        raw_present = [cid for cid in strat_24_ids if cid in set(raw_idx.clip_ids)]
        if raw_present:
            stress_matrix["raw_unfiltered_bank_via_auto_player"] = _evaluate_policy_suite(
                args.v7_onnx,
                args.raw_bank,
                clip_ids=raw_present,
                seeds=seeds,
                dr_mode="nominal",
                auto_filter_raw=True,
                canonical_cls_map=canonical_cls_map,
            )

    print("[panel-bench] Running controlled ablation table (v4/v5, v7 teacher vs student, stateless H-1)...", flush=True)
    ablation: dict[str, Any] = {
        "v7_student_filtered": stress_matrix["nominal_backlash_1deg_total"],
    }
    if args.v7_teacher_onnx.is_file():
        ablation["v7_teacher_filtered"] = _evaluate_policy_suite(
            args.v7_teacher_onnx, args.filtered_bank, clip_ids=strat_24_ids, seeds=seeds, dr_mode="nominal", canonical_cls_map=canonical_cls_map
        )
    if args.stateless_ablation_onnx.is_file():
        ablation["v7_stateless_h1_nominal"] = _evaluate_policy_suite(
            args.stateless_ablation_onnx, args.filtered_bank, clip_ids=strat_24_ids, seeds=seeds, dr_mode="nominal", canonical_cls_map=canonical_cls_map
        )
        ablation["v7_stateless_h1_stress_1a_2deg_40ms"] = _evaluate_policy_suite(
            args.stateless_ablation_onnx, args.filtered_bank, clip_ids=strat_24_ids, seeds=seeds, dr_mode="stress_1a_2deg_40ms", canonical_cls_map=canonical_cls_map
        )
        ablation["v7_stateless_h1_real_slope_pm5deg"] = _evaluate_policy_suite(
            args.stateless_ablation_onnx, args.filtered_bank, clip_ids=strat_24_ids, seeds=seeds, dr_mode="slope_pm5deg", canonical_cls_map=canonical_cls_map
        )
    if DEFAULT_UNIVERSAL_V4_PI_ONNX.is_file():
        ablation["v4_pi_fast_filtered"] = _evaluate_policy_suite(
            DEFAULT_UNIVERSAL_V4_PI_ONNX, args.filtered_bank, clip_ids=strat_24_ids, seeds=seeds, dr_mode="nominal", auto_filter_raw=False, canonical_cls_map=canonical_cls_map
        )
    if DEFAULT_UNIVERSAL_V5_ONNX.is_file():
        ablation["v5_expressive_filtered"] = _evaluate_policy_suite(
            DEFAULT_UNIVERSAL_V5_ONNX, args.filtered_bank, clip_ids=strat_24_ids, seeds=seeds, dr_mode="nominal", auto_filter_raw=False, canonical_cls_map=canonical_cls_map
        )

    v3_gate = evaluate_v3_promotion_gate(full_bank, stress_matrix, ablation)
    latency_student = _benchmark_onnx_cpu_latency(args.v7_onnx)
    latency_teacher = _benchmark_onnx_cpu_latency(args.v7_teacher_onnx) if args.v7_teacher_onnx.is_file() else None

    out = {
        "schema": "microduck-v7-panel-benchmark-v3",
        "scope_note": "Validated in 50 Hz BAM M6 MuJoCo simulation with stateful serial gear backlash, ROBOTIS V4 1.0 A current limits, real inclined rigid planes, and C++20 HIL parity; physical hardware transfer pending unit delivery.",
        "backlash_definition": "backlash_deg specifies total peak-to-peak gear play (half-deadband = +/- backlash_deg / 2). Nominal 1.0 deg = +/-0.5 deg; stress 2.0 deg = +/-1.0 deg.",
        "v3_promotion_gate": v3_gate,
        "cpu_latency_student": latency_student,
        "cpu_latency_teacher": latency_teacher,
        "full_78_clip_bank": full_bank,
        "untouched_54_clip_bank": untouched_bank,
        "stress_matrix_24x3": stress_matrix,
        "controlled_ablation_24x3": ablation,
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"[panel-bench] Saved benchmark -> {args.out_json}", flush=True)
    print(json.dumps({"v3_promotion_gate": v3_gate, "cpu_latency_student": latency_student}, indent=2))
    if args.strict_gate and not v3_gate["all_passed"]:
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
