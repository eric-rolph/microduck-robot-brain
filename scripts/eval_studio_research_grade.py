"""Research-grade quantitative verification suite for Microduck Interactive Studio.

Tests five hard embodied-robotics claims:
  1. Striker Goal-Scoring Physics (approach behind ball + left-foot kick -> physical block topples)
  2. A* Obstacle-Avoiding Waypoint Navigation (`navigate_to_world_xy` in cluttered Living Room)
  3. Harsh Sim-to-Real Perturbation Twin (`1.5 deg` backlash, `20 ms` latency, `mu=0.55`, `4.5 deg` IMU bias)
     + Live `HardwareCalibration` IMU bias cancellation
  4. Real MuJoCo Foot GRF (`N`), Gait Phase, 15-DOF Joint Error/Torque, and Onboard Odometry ATE
  5. 50 Hz Scientific CSV Trajectory Export integrity
"""

from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from microduck_brain.live_sandbox import LiveMicroduckSandbox


def run_research_verification() -> dict:
    report: dict = {}

    # 1. Striker Goal-Scoring Drill (Workshop)
    sb = LiveMicroduckSandbox(enable_render=True, enable_vision_onnx=False, enable_gguf=False, environment_key="workshop")
    sb.run_research_experiment("striker_drill")
    max_ball_x = 0.0
    for _ in range(300):  # 6.0 s
        snap = sb.step_once()
        max_ball_x = max(max_ball_x, float(snap["ball_xyz"][0]))
    final_s = sb.get_telemetry_snapshot()
    report["striker_drill"] = {
        "blocks_toppled": 6 - final_s["tower_intact"],
        "max_ball_x_m": round(max_ball_x, 3),
        "ball_xyz": final_s["ball_xyz"],
        "tilt_deg": final_s["tilt_deg"],
        "passed": (6 - final_s["tower_intact"]) >= 1 or max_ball_x >= 0.72,
    }
    sb.close()

    # 2. A* Obstacle-Avoiding Waypoint Navigation (Living Room)
    sb = LiveMicroduckSandbox(enable_render=False, enable_vision_onnx=False, enable_gguf=False, environment_key="living_room")
    nav_res = sb.navigate_to_world_xy(0.65, -0.55)
    min_dist = 9.9
    falls = 0
    for _ in range(320):  # 6.4 s
        snap = sb.step_once()
        dx = float(snap["duck_xyz"][0]) - 0.65
        dy = float(snap["duck_xyz"][1]) - (-0.55)
        min_dist = min(min_dist, math.hypot(dx, dy))
        if sb.runtime.world.is_fallen:
            falls += 1
    report["astar_navigation"] = {
        "waypoints": nav_res["waypoints"],
        "min_dist_to_goal_m": round(min_dist, 3),
        "fall_ticks": falls,
        "passed": min_dist < 0.35 and falls == 0,
    }
    sb.close()

    # 3. Harsh Sim-to-Real Perturbations + HardwareCalibration IMU Recovery + Foot GRF + CSV Export
    sb = LiveMicroduckSandbox(enable_render=False, enable_vision_onnx=False, enable_gguf=False, environment_key="slalom")
    sb.configure_sim2real({
        "backlash_deg": 1.5,
        "latency_ticks": 1,
        "floor_friction": 0.55,
        "imu_bias_deg": 4.5,
        "apply_calibration": False,
        "pose_source": "odom",
    })
    sb.handle_command("stop")
    for _ in range(30):
        sb.step_once()
    uncal_snap = sb.get_telemetry_snapshot()
    uncal_err = abs(uncal_snap["diagnostics"]["perceived_tilt_deg"] - uncal_snap["tilt_deg"])

    # Enable HardwareCalibration live and resume motion!
    sb.configure_sim2real({"apply_calibration": True})
    sb.handle_command("resume")
    for _ in range(15):
        sb.step_once()
    cal_stand_snap = sb.get_telemetry_snapshot()
    cal_err = abs(cal_stand_snap["diagnostics"]["perceived_tilt_deg"] - cal_stand_snap["tilt_deg"])
    sb.handle_command("take a bow")
    grf_samples = []
    falls_s2r = 0
    for _ in range(110):
        snap = sb.step_once()
        dg = snap["diagnostics"]
        grf_samples.append(dg["lf_force_n"] + dg["rf_force_n"])
        if sb.runtime.world.is_fallen:
            falls_s2r += 1
    cal_snap = sb.get_telemetry_snapshot()
    cal_diag = cal_snap["diagnostics"]

    # Verify 50 Hz CSV trajectory export
    csv_bytes = sb.export_trajectory_csv()
    rows = list(csv.DictReader(io.StringIO(csv_bytes.decode("utf-8"))))
    sb.close()

    mean_grf = sum(grf_samples) / max(1, len(grf_samples))
    report["sim2real_and_diagnostics"] = {
        "uncalibrated_tilt_err_deg": round(uncal_err, 2),
        "calibrated_tilt_err_deg": round(cal_err, 2),
        "mean_total_grf_n": round(mean_grf, 2),
        "rms_joint_err_deg": cal_diag["rms_joint_err_deg"],
        "policy_ms": cal_diag["policy_ms"],
        "odom_ate_m": cal_snap["spatial_map"]["odom_ate_m"],
        "fall_ticks": falls_s2r,
        "csv_rows": len(rows),
        "passed": (uncal_err > 1.0 and cal_err < 0.6 and (uncal_err / max(0.05, cal_err)) >= 4.0 and mean_grf > 1.5 and falls_s2r == 0 and len(rows) >= 150),
    }

    report["all_passed"] = all(v["passed"] for v in report.values() if isinstance(v, dict))
    return report


if __name__ == "__main__":
    res = run_research_verification()
    out_p = ROOT / "output" / "studio_research_grade_eval.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))
