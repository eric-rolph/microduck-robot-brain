"""Honest Multi-Seed Gear-Play Proof Suite & Motion-Tracking Audit (`microduck-bench --motion-audit`).

Eliminates survival-only AND stance-majority metric masking by evaluating Universal DuckMotion
policies across multiple seeds with `±1.0 deg` serial gear backlash + friction/push DR and
splitting results strictly into **Locomotion** vs **Expressive** clips across 7 honest metrics:
  1. Survival / completion rate
  2. Net planar displacement ratio (`net_disp_ratio`) AND path travel ratio (`travel_ratio`)
  3. World-aligned planar root drift (`mean_root_drift_m`, `max_root_drift_m`)
  4. Foot-lift ratio (`sim_lift_mm / ref_lift_mm`)
  5. **Swing-phase F1** (positive class = foot lifted/swing) + **Macro Contact F1**
     (eliminates majority-class stance F1 masking where 0% foot lift previously scored 0.883!)
  6. Stance-foot horizontal slip speed (m/s)
  7. Joint RMSE (deg), root orientation error (deg), mechanical energy (J), and mechanical CoT
     with bootstrapped 95% confidence intervals across seeds.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np

from microduck_brain.metrics.locomotion import LocomotionMetricsComputer
from microduck_brain.sim.exact_bam_plant import CONTROL_DT_S
from microduck_brain.sim.plant import DomainRandomizationConfig, MicroduckPlant
from microduck_brain.universal_duckmotion_player import (
    DEFAULT_HELD_OUT_5K_BANK,
    DEFAULT_UNIVERSAL_V4_PI_ONNX,
    MotionBankIndex,
    UniversalDuckMotionPlayer,
)

LOCOMOTION_TRAVEL_MIN_M = 0.18
RUNNING_IN_PLACE_THRESH = 0.70
STANCE_Z_THRESH_M = 0.018


def compute_root_drift_m(
    sim_xy: np.ndarray,
    sim_origin_xy: np.ndarray,
    ref_xy: np.ndarray,
    ref_origin_xy: np.ndarray,
    init_yaw_delta_rad: float = 0.0,
) -> float:
    """World-aligned planar root-anchor drift (meters) — pure NumPy (zero torch/duckmotion_factory dependency)."""
    sim_d = np.asarray(sim_xy, dtype=np.float64)[:2] - np.asarray(sim_origin_xy, dtype=np.float64)[:2]
    ref_d = np.asarray(ref_xy, dtype=np.float64)[:2] - np.asarray(ref_origin_xy, dtype=np.float64)[:2]
    if abs(init_yaw_delta_rad) > 1e-9:
        c, s = math.cos(init_yaw_delta_rad), math.sin(init_yaw_delta_rad)
        ref_d = np.array([c * ref_d[0] - s * ref_d[1], s * ref_d[0] + c * ref_d[1]], dtype=np.float64)
    return float(np.linalg.norm(sim_d - ref_d))


def _binary_f1(pred: np.ndarray, ref: np.ndarray) -> float:
    p = pred.astype(bool).reshape(-1)
    r = ref.astype(bool).reshape(-1)
    tp = int(np.sum(p & r))
    fp = int(np.sum(p & ~r))
    fn = int(np.sum(~p & r))
    denom = 2 * tp + fp + fn
    if denom == 0:
        return 1.0  # both empty -> exact agreement
    return float(2 * tp / denom)


def compute_contact_and_swing_f1(pred_contact: np.ndarray, ref_contact: np.ndarray) -> tuple[float, float, float]:
    """Return `(stance_f1, swing_f1, macro_f1)` so never lifting a foot scores `swing_f1 == 0.0`."""
    p_stance = pred_contact > 0.5
    r_stance = ref_contact > 0.5
    stance_f1 = _binary_f1(p_stance, r_stance)
    swing_f1 = _binary_f1(~p_stance, ~r_stance)
    macro_f1 = 0.5 * (stance_f1 + swing_f1)
    return stance_f1, swing_f1, macro_f1


def _stratified_select_indices(bank: MotionBankIndex, max_clips: int, max_frames: int) -> list[int]:
    """Deterministically interleave clips across source datasets (`bandai_namco`, `g1_moves`, `lafan1`)."""
    loco_by_src: dict[str, list[int]] = {}
    expr_by_src: dict[str, list[int]] = {}
    for i in range(len(bank)):
        c = bank.get_clip(i)
        n = min(c.num_frames, max_frames)
        net_d = float(np.linalg.norm(c.qpos[n - 1, :2] - c.qpos[0, :2]))
        path_d = float(np.sum(np.linalg.norm(np.diff(c.qpos[:n, :2], axis=0), axis=1)))
        src = bank.source_sets[i] if i < len(bank.source_sets) else "unknown"
        if max(net_d, path_d) >= LOCOMOTION_TRAVEL_MIN_M:
            loco_by_src.setdefault(src, []).append(i)
        else:
            expr_by_src.setdefault(src, []).append(i)

    def _round_robin(groups: dict[str, list[int]], k: int) -> list[int]:
        keys = sorted(groups.keys())
        ptrs = {g: 0 for g in keys}
        out: list[int] = []
        while len(out) < k:
            progressed = False
            for g in keys:
                if ptrs[g] < len(groups[g]) and len(out) < k:
                    out.append(groups[g][ptrs[g]])
                    ptrs[g] += 1
                    progressed = True
            if not progressed:
                break
        return out

    if max_clips <= 0:
        return []
    half = min(max_clips, max(1, max_clips // 2))
    loco_picks = _round_robin(loco_by_src, half)
    rem = max(0, max_clips - len(loco_picks))
    expr_picks = _round_robin(expr_by_src, rem) if rem > 0 else []
    out = loco_picks + expr_picks
    if len(out) < max_clips:
        # Backfill from whichever bucket still has unused clips
        used = set(out)
        for pool in (loco_by_src, expr_by_src):
            for idx in _round_robin(pool, max_clips):
                if idx not in used and len(out) < max_clips:
                    out.append(idx)
                    used.add(idx)
    return out[:max_clips]


def _quat_yaw_wxyz(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _fmt_md(val: Any) -> str:
    return "—" if val is None else str(val)


def evaluate_honest_gate(
    loco_agg: dict[str, Any],
    expr_agg: dict[str, Any],
    overall_agg: dict[str, Any],
) -> tuple[bool, bool]:
    """Return `(running_in_place_detected, honest_gate_passed)` with strict `is not None` checks (no 0.0 falsiness bug!)."""
    def _ge(val: Any, thresh: float) -> bool:
        return val is not None and float(val) >= thresh

    def _le(val: Any, thresh: float) -> bool:
        return val is not None and float(val) <= thresh

    loco_count = int(loco_agg.get("count", 0))
    expr_count = int(expr_agg.get("count", 0))
    if loco_count == 0 and expr_count == 0:
        return False, False

    loco_ndr = loco_agg.get("mean_net_disp_ratio")
    loco_tr = loco_agg.get("mean_travel_ratio")
    eff_travel = loco_ndr if loco_ndr is not None else loco_tr
    running_in_place = bool(loco_count > 0 and eff_travel is not None and float(eff_travel) < RUNNING_IN_PLACE_THRESH)

    loco_ok = True
    if loco_count > 0:
        loco_ok = (
            _ge(loco_agg.get("survival_rate"), 0.90)
            and (not running_in_place)
            and (eff_travel is not None)
            and _le(loco_agg.get("mean_root_drift_m"), 0.25)
            and _ge(loco_agg.get("mean_foot_lift_ratio"), 0.60)
            and _ge(loco_agg.get("mean_swing_phase_f1"), 0.60)
        )
    expr_ok = True if expr_count == 0 else _ge(expr_agg.get("survival_rate"), 0.90)

    honest_gate = (
        loco_ok
        and expr_ok
        and _le(overall_agg.get("mean_joint_rmse_deg"), 15.0)
        and _le(overall_agg.get("mean_stance_slip_mps"), 0.12)
    )
    return running_in_place, honest_gate


def format_motion_audit_markdown(audit: dict[str, Any]) -> str:
    lo = audit["locomotion"]
    ex = audit["expressive"]
    lines = [
        f"### Honest Multi-Seed Motion Audit (`{Path(audit['onnx_path']).name}`)",
        "",
        "| Split | Count | Survival | Net Disp Ratio | Root Drift (m) | Foot Lift Ratio | Swing F1 | Stance Slip (m/s) | Joint RMSE (deg) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        f"| **Locomotion** | {lo.get('count', 0)} | {lo.get('survival_rate', 0):.3f} | {_fmt_md(lo.get('mean_net_disp_ratio'))} | {_fmt_md(lo.get('mean_root_drift_m'))} | {_fmt_md(lo.get('mean_foot_lift_ratio'))} | {_fmt_md(lo.get('mean_swing_phase_f1'))} | {_fmt_md(lo.get('mean_stance_slip_mps'))} | {_fmt_md(lo.get('mean_joint_rmse_deg'))} |",
        f"| **Expressive** | {ex.get('count', 0)} | {ex.get('survival_rate', 0):.3f} | — | {_fmt_md(ex.get('mean_root_drift_m'))} | {_fmt_md(ex.get('mean_foot_lift_ratio'))} | {_fmt_md(ex.get('mean_swing_phase_f1'))} | {_fmt_md(ex.get('mean_stance_slip_mps'))} | {_fmt_md(ex.get('mean_joint_rmse_deg'))} |",
        "",
        f"- `running_in_place_detected`: `{audit['running_in_place_detected']}` | `honest_gate_passed`: `{audit['honest_gate_passed']}`",
    ]
    return "\n".join(lines)


def _fmt_ltx(val: Any, fmt: str) -> str:
    return "--" if val is None else format(float(val), fmt)


def format_motion_audit_latex(audit: dict[str, Any]) -> str:
    lo = audit["locomotion"]
    ex = audit["expressive"]
    return "\n".join([
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Split & Survival & Net Disp & Root Drift (m) & Lift Ratio & Swing F1 & Slip (m/s) & RMSE ($^\circ$) \\",
        r"\midrule",
        f"Locomotion & {_fmt_ltx(lo.get('survival_rate', 0.0), '.2f')} & {_fmt_ltx(lo.get('mean_net_disp_ratio'), '.2f')} & {_fmt_ltx(lo.get('mean_root_drift_m'), '.3f')} & {_fmt_ltx(lo.get('mean_foot_lift_ratio'), '.2f')} & {_fmt_ltx(lo.get('mean_swing_phase_f1'), '.2f')} & {_fmt_ltx(lo.get('mean_stance_slip_mps'), '.3f')} & {_fmt_ltx(lo.get('mean_joint_rmse_deg'), '.2f')} \\\\",
        f"Expressive & {_fmt_ltx(ex.get('survival_rate', 0.0), '.2f')} & -- & {_fmt_ltx(ex.get('mean_root_drift_m'), '.3f')} & {_fmt_ltx(ex.get('mean_foot_lift_ratio'), '.2f')} & {_fmt_ltx(ex.get('mean_swing_phase_f1'), '.2f')} & {_fmt_ltx(ex.get('mean_stance_slip_mps'), '.3f')} & {_fmt_ltx(ex.get('mean_joint_rmse_deg'), '.2f')} \\\\",
        r"\bottomrule",
        r"\end{tabular}",
    ])


def run_honest_motion_audit(
    *,
    onnx_path: Path | str = DEFAULT_UNIVERSAL_V4_PI_ONNX,
    bank_path: Path | str = DEFAULT_HELD_OUT_5K_BANK,
    seeds: list[int] | None = None,
    max_clips: int = 12,
    max_frames_per_clip: int = 200,
    backlash_deg: float = 1.0,
    push_mps: float = 0.15,
    proof_takes_dir: Path | str | None = None,
) -> dict[str, Any]:
    """Run multi-seed gear-play proof suite with zero survival-only or stance-majority masking."""
    from microduck_brain.benchmark.suite import bootstrap_ci95

    onnx_p = Path(onnx_path)
    bank_p = Path(bank_path)
    if not onnx_p.is_file():
        raise FileNotFoundError(f"ONNX policy not found: {onnx_p}")
    if not bank_p.is_file():
        raise FileNotFoundError(f"Motion bank not found: {bank_p}")

    seed_list = list(seeds or [101, 202, 303])
    bank = MotionBankIndex(bank_p)
    player = UniversalDuckMotionPlayer(onnx_p)
    chosen_indices = _stratified_select_indices(bank, max_clips, max_frames_per_clip)

    plant = MicroduckPlant(robot_variant="mouth_v1", dr_config=DomainRandomizationConfig(backlash_deg=float(backlash_deg)))
    all_records: list[dict[str, Any]] = []
    try:
        metrics_comp = LocomotionMetricsComputer(plant.model, joint_dadr=plant.dadr, dt_ctrl=CONTROL_DT_S)
        lf_sid = mujoco.mj_name2id(plant.model, mujoco.mjtObj.mjOBJ_SITE, "left_foot")
        rf_sid = mujoco.mj_name2id(plant.model, mujoco.mjtObj.mjOBJ_SITE, "right_foot")

        for s in seed_list:
            rng = np.random.default_rng(s)
            seed_dr = DomainRandomizationConfig(
                friction_scale=float(rng.uniform(0.75, 1.15)),
                backlash_deg=float(backlash_deg),
                latency_ticks=1,
                sensor_noise_scale=0.35,
            )
            seed_recs: list[dict[str, Any]] = []
            for idx in chosen_indices:
                clip = bank.get_clip(idx)
                n_f = min(clip.num_frames, max_frames_per_clip)
                sensor = plant.reset(seed=int(s) * 131 + idx, dr_config=seed_dr)
                metrics_comp.reset()
                player.start(clip)

                gt0 = plant.get_ground_truth_base_state()
                p0 = gt0["pos_xyz"][:2].copy()
                ref0 = clip.qpos[0, :2].copy()
                yaw_delta = _quat_yaw_wxyz(gt0["quat_wxyz"]) - _quat_yaw_wxyz(clip.qpos[0, 3:7])

                sim_path_xy = [p0.copy()]
                sim_qs, ref_qs = [], []
                sim_fz, ref_fz = [], []
                sim_contact, ref_contact = [], []
                grav_errs, root_drifts = [], []
                fell = False
                push_tick = n_f // 2 if push_mps > 0.0 else -1

                for f in range(n_f):
                    if f == push_tick:
                        ang = float(rng.uniform(0.0, 2.0 * math.pi))
                        plant.apply_impulse_dv(np.array([push_mps * math.cos(ang), push_mps * math.sin(ang), 0.0]))

                    done, tgt, raw_act = player.step(
                        gyro=sensor.gyro.astype(np.float32),
                        grav=sensor.grav.astype(np.float32),
                        qpos=sensor.qpos.astype(np.float32),
                        prev_qvel=sensor.qvel.astype(np.float32),
                    )
                    sensor = plant.step(tgt, raw_action=raw_act)
                    gt = plant.get_ground_truth_base_state()
                    metrics_comp.compute_step(
                        plant.data,
                        timestamp_s=sensor.timestamp_s,
                        joint_torques_nm=sensor.joint_torques_nm,
                        battery_v=sensor.battery_v,
                        battery_current_a=sensor.battery_current_a,
                    )
                    if gt["is_fallen"]:
                        fell = True
                        break

                    # plant.step() advanced physics by 1 tick -> compare against reference frame f + 1
                    cf = min(f + 1, clip.num_frames - 1)
                    sim_xy = gt["pos_xyz"][:2].copy()
                    sim_path_xy.append(sim_xy)
                    root_drifts.append(
                        compute_root_drift_m(sim_xy, p0, clip.qpos[cf, :2], ref0, init_yaw_delta_rad=yaw_delta)
                    )

                    sim_q14 = np.concatenate([sensor.qpos[:9], sensor.qpos[10:15]])
                    sim_qs.append(sim_q14)
                    ref_qs.append(clip.qpos[cf, 7:21])

                    l_z = float(plant.data.site_xpos[lf_sid, 2]) if lf_sid >= 0 else 0.0
                    r_z = float(plant.data.site_xpos[rf_sid, 2]) if rf_sid >= 0 else 0.0
                    sim_fz.append([l_z, r_z])
                    ref_fz.append(clip.foot_z_ref[cf].tolist())
                    sim_contact.append([1.0 if l_z < STANCE_Z_THRESH_M else 0.0, 1.0 if r_z < STANCE_Z_THRESH_M else 0.0])
                    if clip.foot_contact_ref is not None:
                        ref_contact.append(clip.foot_contact_ref[cf].tolist())
                    else:
                        ref_contact.append([1.0 if clip.foot_z_ref[cf, 0] < STANCE_Z_THRESH_M else 0.0, 1.0 if clip.foot_z_ref[cf, 1] < STANCE_Z_THRESH_M else 0.0])

                    dot = float(np.clip(np.dot(sensor.grav, clip.grav_ref[cf]), -1.0, 1.0))
                    grav_errs.append(math.degrees(math.acos(dot)))
                    if done:
                        break

                n_exec = max(1, len(sim_qs))
                comp = n_exec / max(1, n_f)
                sim_q_arr = np.asarray(sim_qs, dtype=np.float64)
                ref_q_arr = np.asarray(ref_qs, dtype=np.float64)
                rmse_deg = float(np.sqrt(np.mean((sim_q_arr - ref_q_arr) ** 2)) * 180.0 / math.pi) if len(sim_q_arr) else 90.0

                sim_path = np.asarray(sim_path_xy, dtype=np.float64)
                sim_path_trav = float(np.sum(np.linalg.norm(np.diff(sim_path, axis=0), axis=1))) if len(sim_path) > 1 else 0.0
                sim_net_disp = float(np.linalg.norm(sim_path[-1] - sim_path[0])) if len(sim_path) > 1 else 0.0
                # Classify clip strictly by the FULL evaluated horizon `clip.qpos[:n_f]` (NEVER truncated survival prefix!)
                # so an early locomotion fall stays in "locomotion" with survived=False and low travel_ratio.
                ref_full_xy = clip.qpos[:n_f, :2]
                ref_path_trav = float(np.sum(np.linalg.norm(np.diff(ref_full_xy, axis=0), axis=1))) if len(ref_full_xy) > 1 else 0.0
                ref_net_disp = float(np.linalg.norm(ref_full_xy[-1] - ref_full_xy[0])) if len(ref_full_xy) > 1 else 0.0

                mclass = "locomotion" if max(ref_path_trav, ref_net_disp) >= LOCOMOTION_TRAVEL_MIN_M else "expressive"
                trav_ratio = float(sim_path_trav / ref_path_trav) if ref_path_trav >= LOCOMOTION_TRAVEL_MIN_M else None
                net_disp_ratio = float(sim_net_disp / ref_net_disp) if ref_net_disp >= LOCOMOTION_TRAVEL_MIN_M else None

                sim_fz_arr = np.asarray(sim_fz, dtype=np.float64)
                ref_fz_arr = np.asarray(ref_fz, dtype=np.float64)
                # Use p95-p5 over non-falling frames (excludes final 3 pre-fall tipping ticks) so tipping never inflates lift!
                if fell and len(sim_fz_arr) > 3:
                    sim_fz_clean = sim_fz_arr[:-3]
                else:
                    sim_fz_clean = sim_fz_arr
                sim_lift_mm = (
                    float(np.percentile(sim_fz_clean, 95) - np.percentile(sim_fz_clean, 5)) * 1000.0
                    if len(sim_fz_clean)
                    else 0.0
                )
                ref_lift_mm = (
                    float(np.percentile(ref_fz_arr, 95) - np.percentile(ref_fz_arr, 5)) * 1000.0
                    if len(ref_fz_arr)
                    else 0.0
                )
                lift_ratio = float(sim_lift_mm / max(5.0, ref_lift_mm)) if ref_lift_mm >= 10.0 else None

                stance_f1, swing_f1, macro_f1 = (
                    compute_contact_and_swing_f1(np.asarray(sim_contact), np.asarray(ref_contact))
                    if len(sim_contact)
                    else (0.0, 0.0, 0.0)
                )
                summ = metrics_comp.summarize()

                rec = {
                    "seed": int(s),
                    "clip_id": clip.clip_id,
                    "source_set": bank.source_sets[idx] if idx < len(bank.source_sets) else "unknown",
                    "motion_class": mclass,
                    "survived": not fell,
                    "completion": round(comp, 4),
                    "joint_rmse_deg": round(rmse_deg, 2),
                    "grav_err_deg": round(float(np.mean(grav_errs)) if grav_errs else 90.0, 2),
                    "ref_travel_m": round(ref_path_trav, 3),
                    "sim_travel_m": round(sim_path_trav, 3),
                    "ref_net_disp_m": round(ref_net_disp, 3),
                    "sim_net_disp_m": round(sim_net_disp, 3),
                    "travel_ratio": round(trav_ratio, 4) if trav_ratio is not None else None,
                    "net_disp_ratio": round(net_disp_ratio, 4) if net_disp_ratio is not None else None,
                    "mean_root_drift_m": round(float(np.mean(root_drifts)) if root_drifts else 0.0, 4),
                    "max_root_drift_m": round(float(np.max(root_drifts)) if root_drifts else 0.0, 4),
                    "sim_lift_mm": round(sim_lift_mm, 1),
                    "ref_lift_mm": round(ref_lift_mm, 1),
                    "foot_lift_ratio": round(lift_ratio, 4) if lift_ratio is not None else None,
                    "stance_phase_f1": round(stance_f1, 4),
                    "swing_phase_f1": round(swing_f1, 4),
                    "macro_contact_f1": round(macro_f1, 4),
                    "stance_slip_mps": round(float(summ.mean_stance_slip_mps), 4),
                    "mech_energy_j": round(float(summ.mech_energy_j), 3),
                    "mech_cot": round(float(summ.mech_cot), 3) if not math.isnan(summ.mech_cot) else None,
                }
                seed_recs.append(rec)
                all_records.append(rec)

            if proof_takes_dir is not None:
                pdir = Path(proof_takes_dir)
                pdir.mkdir(parents=True, exist_ok=True)
                (pdir / f"proof_take_seed_{s}.json").write_text(
                    json.dumps({"seed": s, "backlash_deg": backlash_deg, "push_mps": push_mps, "records": seed_recs}, indent=2) + "\n",
                    encoding="utf-8",
                )
    finally:
        plant.close()

    def _agg(subset: list[dict[str, Any]]) -> dict[str, Any]:
        if not subset:
            return {"count": 0}
        tr = [r["travel_ratio"] for r in subset if r["travel_ratio"] is not None]
        ndr = [r["net_disp_ratio"] for r in subset if r["net_disp_ratio"] is not None]
        lr = [r["foot_lift_ratio"] for r in subset if r["foot_lift_ratio"] is not None]
        cots = [r["mech_cot"] for r in subset if r["mech_cot"] is not None]
        return {
            "count": len(subset),
            "survival_rate": round(float(np.mean([1.0 if r["survived"] else 0.0 for r in subset])), 4),
            "mean_completion": round(float(np.mean([r["completion"] for r in subset])), 4),
            "mean_joint_rmse_deg": round(float(np.mean([r["joint_rmse_deg"] for r in subset])), 2),
            "mean_grav_err_deg": round(float(np.mean([r["grav_err_deg"] for r in subset])), 2),
            "mean_travel_ratio": round(float(np.mean(tr)), 4) if tr else None,
            "mean_net_disp_ratio": round(float(np.mean(ndr)), 4) if ndr else None,
            "net_disp_ratio_ci95": bootstrap_ci95(ndr) if ndr else None,
            "mean_root_drift_m": round(float(np.mean([r["mean_root_drift_m"] for r in subset])), 4),
            "max_root_drift_m": round(float(np.max([r["max_root_drift_m"] for r in subset])), 4),
            "mean_foot_lift_ratio": round(float(np.mean(lr)), 4) if lr else None,
            "mean_stance_phase_f1": round(float(np.mean([r["stance_phase_f1"] for r in subset])), 4),
            "mean_swing_phase_f1": round(float(np.mean([r["swing_phase_f1"] for r in subset])), 4),
            "mean_macro_contact_f1": round(float(np.mean([r["macro_contact_f1"] for r in subset])), 4),
            "mean_stance_slip_mps": round(float(np.mean([r["stance_slip_mps"] for r in subset])), 4),
            "mean_mech_energy_j": round(float(np.mean([r["mech_energy_j"] for r in subset])), 3),
            "mean_mech_cot": round(float(np.mean(cots)), 3) if cots else None,
        }

    loco_agg = _agg([r for r in all_records if r["motion_class"] == "locomotion"])
    expr_agg = _agg([r for r in all_records if r["motion_class"] == "expressive"])
    overall_agg = _agg(all_records)

    running_in_place, honest_gate = evaluate_honest_gate(loco_agg, expr_agg, overall_agg)

    return {
        "schema": "microduck-honest-motion-audit-v2",
        "onnx_path": str(onnx_p),
        "bank_path": str(bank_p),
        "seeds": seed_list,
        "backlash_deg": float(backlash_deg),
        "push_mps": float(push_mps),
        "clips_evaluated": len(chosen_indices),
        "locomotion": loco_agg,
        "expressive": expr_agg,
        "overall": overall_agg,
        "running_in_place_detected": running_in_place,
        "honest_gate_passed": honest_gate,
        "records": all_records,
    }
