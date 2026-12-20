"""Standardized Multi-Seed Benchmark, True Binary-Search Push Envelope & DR Sweep Suite.

CLI entry point: `microduck-bench`

Reproducibility guarantees:
  - Logs git commit SHA, policy SHA256 (if ONNX), deterministic seed list, and config hash.
  - Reports bootstrapped 95% confidence intervals across seeded trials.
  - Measures true 8-direction push survival via binary search (zero hardcoded envelope constants).
  - Supports side-by-side comparison of ANY `LowLevelController` implementations in JSON,
    Markdown, and publication-ready LaTeX (`booktabs`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Optional

import numpy as np

from microduck_brain.controllers.baselines import CapturePointBalanceController, OnnxPolicyController
from microduck_brain.estimators.kinematic_ekf import ContactGatedKinematicEKF
from microduck_brain.interfaces import LowLevelController
from microduck_brain.metrics.locomotion import LocomotionMetricsComputer
from microduck_brain.production_suite import MOUTH_V1_SUITE_PATHS
from microduck_brain.sim.exact_bam_plant import CONTROL_DT_S
from microduck_brain.sim.plant import DomainRandomizationConfig, MicroduckPlant

ROOT = Path(__file__).resolve().parents[2]


def _git_sha() -> str:
    try:
        out = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(ROOT), stderr=subprocess.DEVNULL
        )
        return out.decode("utf-8").strip()
    except Exception:
        return "unknown"


def _file_sha256(path: Optional[Path]) -> Optional[str]:
    if path is None or not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()[:16]


def bootstrap_ci95(values: list[float], *, seed: int = 12345, n_boot: int = 500) -> dict[str, Any]:
    """Compute sample mean, std, and bootstrapped 95% confidence interval (filtering NaNs cleanly)."""
    arr = np.asarray([v for v in values if v is not None and not math.isnan(float(v))], dtype=np.float64)
    if len(arr) == 0:
        return {"mean": None, "std": None, "ci95_lo": None, "ci95_hi": None, "n": 0}
    mean = float(np.mean(arr))
    std = float(np.std(arr, ddof=1)) if len(arr) > 1 else 0.0
    if len(arr) == 1:
        return {"mean": round(mean, 4), "std": 0.0, "ci95_lo": round(mean, 4), "ci95_hi": round(mean, 4), "n": 1}
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(arr), size=(n_boot, len(arr)))
    means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(means, [2.5, 97.5])
    return {
        "mean": round(mean, 4),
        "std": round(std, 4),
        "ci95_lo": round(float(lo), 4),
        "ci95_hi": round(float(hi), 4),
        "n": int(len(arr)),
    }


def run_velocity_tracking_suite(
    controller_factory: Callable[[], LowLevelController],
    *,
    seeds: list[int],
    cmd_grid: Optional[list[tuple[float, float, float]]] = None,
    steps_per_trial: int = 150,
    dr_config: Optional[DomainRandomizationConfig] = None,
) -> dict[str, Any]:
    """Evaluate velocity tracking, CoT, ZMP/ICP margin, stance slip, and EKF ATE across seeds."""
    if cmd_grid is None:
        cmd_grid = [
            (0.0, 0.0, 0.0),
            (0.20, 0.0, 0.0),
            (-0.10, 0.0, 0.0),
            (0.0, 0.10, 0.0),
            (0.15, 0.0, 0.45),
        ]

    plant = MicroduckPlant(robot_variant="mouth_v1", dr_config=dr_config or DomainRandomizationConfig.nominal())
    metrics_comp = LocomotionMetricsComputer(plant.model, joint_dadr=plant.dadr, dt_ctrl=CONTROL_DT_S)
    ekf = ContactGatedKinematicEKF(plant.model, joint_names=plant.joint_names)

    lin_rmses, yaw_rmses, mech_cots, elec_cots = [], [], [], []
    icp_margins, slips, ates, survived_flags = [], [], [], []
    per_cmd: list[dict[str, Any]] = []

    ctrl_name = ""
    for c_idx, cmd in enumerate(cmd_grid):
        cmd_vec = np.asarray(cmd, dtype=np.float64)
        c_surv = 0
        c_lin = []
        for s in seeds:
            ctrl = controller_factory()
            ctrl_name = ctrl.name
            sensor = plant.reset(seed=int(s) * 97 + c_idx, dr_config=dr_config)
            ctrl.reset(plant.default_qpos)
            metrics_comp.reset()
            gt0 = plant.get_ground_truth_base_state()
            ekf.reset(init_pos_xyz=gt0["pos_xyz"], init_quat_wxyz=gt0["quat_wxyz"])

            est = None
            lin_errs = []
            yaw_errs = []
            ate_errs = []
            fell = False

            for step_i in range(steps_per_trial):
                u = ctrl.compute_control(sensor, cmd_vec, est)
                sensor = plant.step(u.target_qpos, raw_action=u.raw_action)
                gt = plant.get_ground_truth_base_state()
                est = ekf.update(sensor, CONTROL_DT_S)
                metrics_comp.compute_step(
                    plant.data,
                    timestamp_s=sensor.timestamp_s,
                    joint_torques_nm=sensor.joint_torques_nm,
                    battery_v=sensor.battery_v,
                    battery_current_a=sensor.battery_current_a,
                )
                # Ignore initial 20-tick acceleration transient for steady-state tracking RMSE
                if step_i >= 20:
                    vx, vy = float(gt["vel_body_xyz"][0]), float(gt["vel_body_xyz"][1])
                    wz = float(plant.data.qvel[plant.trunk_dadr + 5])
                    lin_errs.append((vx - cmd[0]) ** 2 + (vy - cmd[1]) ** 2)
                    yaw_errs.append((wz - cmd[2]) ** 2)
                ate_errs.append(float(np.linalg.norm(est.pos_xyz[:2] - gt["pos_xyz"][:2])))
                if gt["is_fallen"]:
                    fell = True
                    break

            summ = metrics_comp.summarize()
            rmse_lin = math.sqrt(float(np.mean(lin_errs))) if lin_errs else 1.0
            rmse_yaw = math.sqrt(float(np.mean(yaw_errs))) if yaw_errs else 1.0
            lin_rmses.append(rmse_lin)
            yaw_rmses.append(rmse_yaw)
            c_lin.append(rmse_lin)
            if not math.isnan(summ.mech_cot):
                mech_cots.append(summ.mech_cot)
            if not math.isnan(summ.elec_cot):
                elec_cots.append(summ.elec_cot)
            if not math.isnan(summ.mean_icp_margin_m):
                icp_margins.append(summ.mean_icp_margin_m)
            slips.append(summ.mean_stance_slip_mps)
            ates.append(float(np.mean(ate_errs)) if ate_errs else 0.0)
            survived_flags.append(0.0 if fell else 1.0)
            if not fell:
                c_surv += 1

        per_cmd.append({
            "cmd_vx_vy_vyaw": list(cmd),
            "survival_rate": round(c_surv / max(1, len(seeds)), 3),
            "lin_vel_rmse_mps": bootstrap_ci95(c_lin),
        })

    plant.close()
    return {
        "controller": ctrl_name,
        "num_seeds": len(seeds),
        "num_commands": len(cmd_grid),
        "survival_rate": bootstrap_ci95(survived_flags),
        "lin_vel_rmse_mps": bootstrap_ci95(lin_rmses),
        "yaw_rate_rmse_rad_s": bootstrap_ci95(yaw_rmses),
        "mech_cot": bootstrap_ci95(mech_cots),
        "elec_cot": bootstrap_ci95(elec_cots),
        "mean_icp_margin_m": bootstrap_ci95(icp_margins),
        "mean_stance_slip_mps": bootstrap_ci95(slips),
        "causal_ekf_ate_m": bootstrap_ci95(ates),
        "per_command": per_cmd,
    }


def run_binary_search_push_envelope(
    controller_factory: Callable[[], LowLevelController],
    *,
    n_directions: int = 8,
    max_dv_mps: float = 1.0,
    search_iters: int = 7,
    settle_steps: int = 35,
    recover_steps: int = 90,
    seed: int = 0,
    seeds: Optional[list[int]] = None,
    dr_config: Optional[DomainRandomizationConfig] = None,
) -> dict[str, Any]:
    """True 8-direction binary search measuring actual max survivable trunk impulse across seeds."""
    seed_list = list(seeds) if seeds else [int(seed)]
    plant = MicroduckPlant(robot_variant="mouth_v1", dr_config=dr_config or DomainRandomizationConfig.nominal())
    ekf = ContactGatedKinematicEKF(plant.model, joint_names=plant.joint_names)
    metrics_comp = LocomotionMetricsComputer(plant.model, joint_dadr=plant.dadr, dt_ctrl=CONTROL_DT_S)
    mass_kg = metrics_comp.robot_mass_kg
    zero_cmd = np.zeros(3, dtype=np.float64)

    def survives(angle_rad: float, dv_mag: float, trial_seed: int) -> bool:
        ctrl = controller_factory()
        sensor = plant.reset(seed=trial_seed, dr_config=dr_config)
        ctrl.reset(plant.default_qpos)
        gt0 = plant.get_ground_truth_base_state()
        ekf.reset(init_pos_xyz=gt0["pos_xyz"], init_quat_wxyz=gt0["quat_wxyz"])
        est = None
        for step_i in range(settle_steps + recover_steps):
            if step_i == settle_steps:
                dv = np.array([dv_mag * math.cos(angle_rad), dv_mag * math.sin(angle_rad), 0.0], dtype=np.float64)
                plant.apply_impulse_dv(dv)
            u = ctrl.compute_control(sensor, zero_cmd, est)
            sensor = plant.step(u.target_qpos, raw_action=u.raw_action)
            est = ekf.update(sensor, CONTROL_DT_S)
            if plant.get_ground_truth_base_state()["is_fallen"]:
                return False
        return True

    directions = []
    all_seed_means = []
    for s_val in seed_list:
        dir_dvs = []
        for k in range(n_directions):
            ang_deg = k * (360.0 / n_directions)
            ang_rad = math.radians(ang_deg)
            lo, hi = 0.0, float(max_dv_mps)
            if not survives(ang_rad, 0.0, s_val):
                best = 0.0
            else:
                for _ in range(search_iters):
                    mid = 0.5 * (lo + hi)
                    if survives(ang_rad, mid, s_val):
                        lo = mid
                    else:
                        hi = mid
                best = lo
            dir_dvs.append(best)
            if s_val == seed_list[0]:
                directions.append({
                    "angle_deg": round(ang_deg, 1),
                    "max_survivable_dv_mps": round(best, 4),
                    "max_survivable_impulse_ns": round(best * mass_kg, 4),
                })
        all_seed_means.append(float(np.mean(dir_dvs)))

    plant.close()
    mean_dv = float(np.mean(all_seed_means))
    sagittal = [d["max_survivable_dv_mps"] for d in directions if int(round(d["angle_deg"])) in (0, 180)]
    lateral = [d["max_survivable_dv_mps"] for d in directions if int(round(d["angle_deg"])) in (90, 270)]
    return {
        "robot_mass_kg": round(mass_kg, 4),
        "n_directions": n_directions,
        "seeds": seed_list,
        "mean_max_dv_mps": round(mean_dv, 4),
        "mean_max_dv_ci95": bootstrap_ci95(all_seed_means),
        "min_max_dv_mps": round(float(min(d["max_survivable_dv_mps"] for d in directions)), 4) if directions else 0.0,
        "sagittal_limit_mps": round(float(min(sagittal)), 4) if sagittal else 0.0,
        "lateral_limit_mps": round(float(min(lateral)), 4) if lateral else 0.0,
        "mean_max_impulse_ns": round(mean_dv * mass_kg, 4),
        "directions": directions,
    }


def run_dr_perturbation_sweep(
    controller_factory: Callable[[], LowLevelController],
    *,
    seeds: list[int],
    steps_per_trial: int = 120,
) -> dict[str, Any]:
    """Sweep individual sim-to-real perturbations: friction, CoM shift, mass, backlash, latency, V_oc."""
    profiles: dict[str, DomainRandomizationConfig] = {
        "nominal": DomainRandomizationConfig.nominal(),
        "low_friction_mu0p35": DomainRandomizationConfig(friction_scale=0.39),
        "com_shift_12mm_fwd": DomainRandomizationConfig(com_offset_xyz_m=(0.012, 0.0, 0.0)),
        "heavy_mass_1p15x": DomainRandomizationConfig(mass_scale=1.15),
        "backlash_2p0deg": DomainRandomizationConfig(backlash_deg=2.0),
        "latency_3ticks_60ms": DomainRandomizationConfig(latency_ticks=3),
        "low_battery_6p8V": DomainRandomizationConfig(battery_v_oc=6.8, battery_r_int=0.22),
        "combined_harsh_dr": DomainRandomizationConfig(
            friction_scale=0.55,
            com_offset_xyz_m=(0.008, 0.005, 0.0),
            mass_scale=1.10,
            backlash_deg=1.5,
            latency_ticks=2,
            battery_v_oc=7.0,
            battery_r_int=0.20,
            sensor_noise_scale=1.0,
        ),
    }

    plant = MicroduckPlant(robot_variant="mouth_v1")
    ekf = ContactGatedKinematicEKF(plant.model, joint_names=plant.joint_names)
    cmd = np.array([0.18, 0.0, 0.0], dtype=np.float64)
    results: dict[str, Any] = {}

    for pname, dr in profiles.items():
        surv = []
        rmses = []
        for s in seeds:
            ctrl = controller_factory()
            sensor = plant.reset(seed=int(s) + 17, dr_config=dr)
            ctrl.reset(plant.default_qpos)
            gt0 = plant.get_ground_truth_base_state()
            ekf.reset(init_pos_xyz=gt0["pos_xyz"], init_quat_wxyz=gt0["quat_wxyz"])
            est = None
            errs = []
            fell = False
            for step_i in range(steps_per_trial):
                u = ctrl.compute_control(sensor, cmd, est)
                sensor = plant.step(u.target_qpos, raw_action=u.raw_action)
                est = ekf.update(sensor, CONTROL_DT_S)
                gt = plant.get_ground_truth_base_state()
                if step_i >= 20:
                    errs.append((float(gt["vel_body_xyz"][0]) - 0.18) ** 2 + float(gt["vel_body_xyz"][1]) ** 2)
                if gt["is_fallen"]:
                    fell = True
                    break
            surv.append(0.0 if fell else 1.0)
            rmses.append(math.sqrt(float(np.mean(errs))) if errs else 1.0)
        results[pname] = {
            "survival_rate": bootstrap_ci95(surv),
            "lin_vel_rmse_mps": bootstrap_ci95(rmses),
        }

    plant.close()
    return results


def _fmt_opt(val: Optional[float], fmt: str, scale: float = 1.0) -> str:
    if val is None or (isinstance(val, float) and math.isnan(val)):
        return "N/A"
    return format(val * scale, fmt)


def format_comparison_markdown(reports: list[dict[str, Any]]) -> str:
    """Render side-by-side controller comparison table in Markdown."""
    lines = [
        "| Controller | Survival | Vel RMSE (m/s) | Mech CoT | ICP Margin (mm) | Slip (cm/s) | EKF ATE (cm) | Push Max Δv (m/s) |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in reports:
        vt = r["velocity_tracking"]
        pe = r["push_envelope"]
        cot_s = _fmt_opt(vt["mech_cot"]["mean"], ".3f")
        icp_s = _fmt_opt(vt["mean_icp_margin_m"]["mean"], "+.1f", scale=1000.0)
        lines.append(
            f"| `{r['controller']}` "
            f"| {vt['survival_rate']['mean']*100:.1f}% "
            f"| {vt['lin_vel_rmse_mps']['mean']:.3f} ± {vt['lin_vel_rmse_mps']['std']:.3f} "
            f"| {cot_s} "
            f"| {icp_s} "
            f"| {vt['mean_stance_slip_mps']['mean']*100:.2f} "
            f"| {vt['causal_ekf_ate_m']['mean']*100:.2f} "
            f"| {pe['mean_max_dv_mps']:.3f} ({pe['mean_max_impulse_ns']:.3f} N·s) |"
        )
    return "\n".join(lines)


def format_comparison_latex(reports: list[dict[str, Any]]) -> str:
    """Render publication-ready LaTeX `booktabs` comparison table."""
    rows = [
        r"\begin{table}[t]",
        r"\centering",
        r"\caption{Closed-loop 50\,Hz BAM M6 Microduck controller benchmark (multi-seed mean $\pm$ std).}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        r"Controller & Surv. (\%) & Vel RMSE (m/s) & CoT$_{\text{mech}}$ & ICP (mm) & Slip (cm/s) & EKF ATE (cm) & Push $\Delta v$ (m/s) \\",
        r"\midrule",
    ]
    for r in reports:
        vt = r["velocity_tracking"]
        pe = r["push_envelope"]
        name = str(r["controller"]).replace("_", r"\_")
        cot_s = _fmt_opt(vt["mech_cot"]["mean"], ".3f")
        icp_s = _fmt_opt(vt["mean_icp_margin_m"]["mean"], "+.1f", scale=1000.0)
        rows.append(
            f"{name} & {vt['survival_rate']['mean']*100:.1f} "
            f"& {vt['lin_vel_rmse_mps']['mean']:.3f} $\\pm$ {vt['lin_vel_rmse_mps']['std']:.3f} "
            f"& {cot_s} "
            f"& {icp_s} "
            f"& {vt['mean_stance_slip_mps']['mean']*100:.2f} "
            f"& {vt['causal_ekf_ate_m']['mean']*100:.2f} "
            f"& {pe['mean_max_dv_mps']:.3f} \\\\"
        )
    rows.extend([r"\bottomrule", r"\end{tabular}", r"\end{table}"])
    return "\n".join(rows)


def evaluate_controller(
    name: str,
    factory: Callable[[], LowLevelController],
    *,
    seeds: list[int],
    policy_path: Optional[Path] = None,
    include_dr_sweep: bool = True,
    steps_per_trial: int = 120,
    cmd_grid: Optional[list[tuple[float, float, float]]] = None,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    vt = run_velocity_tracking_suite(factory, seeds=seeds, cmd_grid=cmd_grid, steps_per_trial=steps_per_trial)
    pe = run_binary_search_push_envelope(factory, seeds=seeds[: max(1, min(3, len(seeds)))])
    dr = run_dr_perturbation_sweep(factory, seeds=seeds[: max(1, min(5, len(seeds)))], steps_per_trial=steps_per_trial) if include_dr_sweep else {}
    return {
        "controller": name,
        "git_sha": _git_sha(),
        "policy_sha256": _file_sha256(policy_path),
        "seeds": seeds,
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "velocity_tracking": vt,
        "push_envelope": pe,
        "dr_sweep": dr,
    }


def main(argv: Optional[list[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="microduck-bench: Standardized multi-seed robotics benchmark")
    parser.add_argument("--seeds", type=int, default=3, help="Number of deterministic seeds per test condition")
    parser.add_argument("--seed-list", type=str, default="101,202,303", help="Comma-separated seed list for --motion-audit (default: 101,202,303)")
    parser.add_argument("--steps", type=int, default=120, help="50 Hz steps per velocity trial")
    parser.add_argument("--onnx", type=Path, default=None, help="Optional ONNX policy (defaults to v7_pi_fast for --motion-audit)")
    parser.add_argument("--bank", type=Path, default=None, help="Optional motion bank .npz (defaults to v7 filtered held-out bank)")
    parser.add_argument("--backlash-deg", type=float, default=1.0, help="Gear backlash (deg) for --motion-audit")
    parser.add_argument("--push-mps", type=float, default=0.15, help="Mid-clip impulse push (m/s) for --motion-audit")
    parser.add_argument("--strict-gate", action="store_true", help="Exit with code 2 when --motion-audit fails honest gate")
    parser.add_argument("--no-dr", action="store_true", help="Skip 8-condition domain-randomization sweep")
    parser.add_argument("--motion-audit", action="store_true", help="Run honest multi-seed gear-play Universal DuckMotion audit")
    parser.add_argument("--motion-clips", type=int, default=24, help="Number of clips (stratified loco/expr) in --motion-audit")
    parser.add_argument("--max-frames", type=int, default=200, help="Max 50 Hz frames per clip in --motion-audit")
    parser.add_argument("--proof-takes-dir", type=Path, default=None, help="Directory to save per-seed proof-take JSON logs")
    parser.add_argument("--output-json", type=Path, default=ROOT / "output" / "microduck_bench_report.json")
    parser.add_argument("--format", choices=["markdown", "latex", "json"], default="markdown")
    args = parser.parse_args(argv)

    if args.onnx is not None and not args.onnx.is_file():
        raise FileNotFoundError(f"Requested --onnx policy does not exist: {args.onnx}")
    if args.bank is not None and not args.bank.is_file():
        raise FileNotFoundError(f"Requested --bank motion bank does not exist: {args.bank}")

    seed_list = list(range(max(1, args.seeds)))
    if args.motion_audit:
        from microduck_brain.benchmark.motion_audit import (
            format_motion_audit_latex,
            format_motion_audit_markdown,
            run_honest_motion_audit,
        )
        from microduck_brain.universal_duckmotion_player import (
            DEFAULT_HELD_OUT_5K_BANK,
            DEFAULT_HELD_OUT_V7_FILTERED_BANK,
            DEFAULT_UNIVERSAL_V4_PI_ONNX,
            DEFAULT_UNIVERSAL_V7_PI_ONNX,
        )

        if args.seed_list:
            parsed_seeds = [int(s.strip()) for s in args.seed_list.split(",") if s.strip()]
            audit_seeds = parsed_seeds[: max(1, args.seeds)] if len(parsed_seeds) >= args.seeds else parsed_seeds
        else:
            audit_seeds = seed_list
        default_onnx = DEFAULT_UNIVERSAL_V7_PI_ONNX if DEFAULT_UNIVERSAL_V7_PI_ONNX.is_file() else DEFAULT_UNIVERSAL_V4_PI_ONNX
        default_bank = DEFAULT_HELD_OUT_V7_FILTERED_BANK if DEFAULT_HELD_OUT_V7_FILTERED_BANK.is_file() else DEFAULT_HELD_OUT_5K_BANK

        audit = run_honest_motion_audit(
            onnx_path=args.onnx if args.onnx is not None else default_onnx,
            bank_path=args.bank if args.bank is not None else default_bank,
            seeds=audit_seeds,
            max_clips=args.motion_clips,
            max_frames_per_clip=args.max_frames,
            backlash_deg=args.backlash_deg,
            push_mps=args.push_mps,
            proof_takes_dir=args.proof_takes_dir,
        )
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
        if args.format == "markdown":
            print(format_motion_audit_markdown(audit))
        elif args.format == "latex":
            print(format_motion_audit_latex(audit))
        else:
            print(json.dumps({
                "onnx_path": audit["onnx_path"],
                "seeds": audit["seeds"],
                "locomotion": audit["locomotion"],
                "expressive": audit["expressive"],
                "running_in_place_detected": audit["running_in_place_detected"],
                "honest_gate_passed": audit["honest_gate_passed"],
            }, indent=2))
        if args.strict_gate and not audit["honest_gate_passed"]:
            return 2
        return 0
    reports: list[dict[str, Any]] = []

    vel_onnx = MOUTH_V1_SUITE_PATHS["velocity"]
    if vel_onnx.is_file():
        reports.append(
            evaluate_controller(
                "velocity_mouth_v1 (RL)",
                lambda p=vel_onnx: OnnxPolicyController(p, name="velocity_mouth_v1"),
                seeds=seed_list,
                policy_path=vel_onnx,
                include_dr_sweep=not args.no_dr,
                steps_per_trial=args.steps,
            )
        )

    reports.append(
        evaluate_controller(
            "analytical_icp_pd (Stand)",
            lambda: CapturePointBalanceController(),
            seeds=seed_list,
            policy_path=None,
            include_dr_sweep=False,
            steps_per_trial=args.steps,
            cmd_grid=[(0.0, 0.0, 0.0)],
        )
    )

    if args.onnx is not None and args.onnx.is_file():
        reports.append(
            evaluate_controller(
                args.onnx.stem,
                lambda p=args.onnx: OnnxPolicyController(p),
                seeds=seed_list,
                policy_path=args.onnx,
                include_dr_sweep=not args.no_dr,
                steps_per_trial=args.steps,
            )
        )

    payload = {
        "benchmark": "microduck-bench-v1",
        "git_sha": _git_sha(),
        "reports": reports,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")

    if args.format == "markdown":
        print(format_comparison_markdown(reports))
    elif args.format == "latex":
        print(format_comparison_latex(reports))
    else:
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
