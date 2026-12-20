"""Observable 4-Environment Cognitive, 2D SLAM (Odom-Mode) & AI-Human Interaction Benchmark for Microduck Studio.

Runs all 4 Studio environments (`workshop`, `slalom`, `living_room`, `soccer_pitch`) strictly in
realistic onboard `pose_source="odom"` mode (2D scan-matching + EKF odometry, zero GT pose leakage!)
with real MuJoCo furniture collision counting, and reports observable KPIs:
  - Objective completion rate & failure taxonomy
  - Retry recovery rate
  - 2D Allocentric Spatial Map coverage %, pinned landmarks, odom ATE (m), and SLAM yaw error (deg)
  - Physical furniture/obstacle collision ticks (strictly 0 in living_room & slalom)
  - Upright survival & two-way Human <-> Microduck conversation turns
"""

from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any

import mujoco

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from microduck_brain.live_sandbox import LiveMicroduckSandbox


def _count_furniture_collision(sb: LiveMicroduckSandbox) -> bool:
    """Return True if any Microduck robot geom is currently in contact with arena furniture/pylons."""
    m, d = sb.model, sb.data
    obstacle_tokens = ("table_", "sofa_", "ottoman_", "slalom_pylon", "cone_def")
    for ci in range(int(d.ncon)):
        c = d.contact[ci]
        g1 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom1)) or ""
        g2 = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_GEOM, int(c.geom2)) or ""
        g1_obs = any(tok in g1 for tok in obstacle_tokens)
        g2_obs = any(tok in g2 for tok in obstacle_tokens)
        if g1_obs ^ g2_obs:
            other = g2 if g1_obs else g1
            if "floor" not in other and "ball" not in other and "human_" not in other and "blk_" not in other:
                return True
    return False


def run_benchmark(*, duration_s: float = 24.0, pose_source: str = "odom") -> dict[str, Any]:
    plan = (
        ("workshop", "coach"),
        ("slalom", "comedy"),
        ("living_room", "drama"),
        ("soccer_pitch", "random_mix"),
    )
    ticks = int(round(duration_s * 50.0))
    results: dict[str, Any] = {}

    for env_key, h_mode in plan:
        sb = LiveMicroduckSandbox(
            enable_render=True,
            enable_vision_onnx=True,
            enable_gguf=False,
            environment_key=env_key,
        )
        sb.configure_sim2real({"pose_source": pose_source})
        sb.configure_human({"enabled": True, "mode": h_mode, "turn_interval_s": 5.5})
        falls = 0
        furniture_collisions = 0
        yaw_errs_deg: list[float] = []
        for k in range(ticks):
            sb.step_once()
            if sb.runtime.world.is_fallen:
                falls += 1
            if _count_furniture_collision(sb):
                furniture_collisions += 1
            rmat = sb.data.xmat[sb._trunk_bid].reshape(3, 3)
            gt_yaw = math.atan2(float(rmat[1, 0]), float(rmat[0, 0]))
            est_yaw = float(sb.runtime.world.spatial_map.pose_yaw)
            yerr = abs(math.degrees(math.atan2(math.sin(est_yaw - gt_yaw), math.cos(est_yaw - gt_yaw))))
            yaw_errs_deg.append(yerr)
            if k % 50 == 0 and sb.human_partner._thinking:
                time.sleep(0.05)

        final = sb.get_telemetry_snapshot()
        led = final["telemetry_ledger"]
        sm = final["spatial_map"]
        hm = final["human"]
        human_turns = sum(1 for m in hm["transcript"] if m["speaker"] == "HUMAN")
        duck_turns = sum(1 for m in hm["transcript"] if m["speaker"] == "MICRODUCK")
        results[env_key] = {
            "mode": h_mode,
            "pose_source": pose_source,
            "completion_rate_pct": led["completion_rate_pct"],
            "succeeded": led["succeeded"],
            "failed": led["failed"],
            "total_retries": led["total_retries"],
            "retry_recovery_rate_pct": led["retry_recovery_rate_pct"],
            "failure_taxonomy": led["failure_taxonomy"],
            "map_coverage_pct": sm["coverage_pct"],
            "visited_pct": sm["visited_pct"],
            "obstacle_cells": sm["obstacle_cells"],
            "odom_ate_m": sm["odom_ate_m"],
            "mean_slam_yaw_err_deg": round(sum(yaw_errs_deg) / max(1, len(yaw_errs_deg)), 2),
            "furniture_collision_ticks": furniture_collisions,
            "landmarks": sorted(sm["landmarks"].keys()),
            "blocks_toppled": 6 - final["tower_intact"],
            "fall_ticks": falls,
            "human_turns": human_turns,
            "duck_turns": duck_turns,
            "mood": final["mood"],
            "drives": final["drives"],
            "sample_dialogue": hm["transcript"][-4:],
        }
        sb.close()

    mean_comp = round(sum(r["completion_rate_pct"] for r in results.values()) / len(results), 1)
    mean_cov = round(sum(r["map_coverage_pct"] for r in results.values()) / len(results), 1)
    mean_ate = round(sum(r["odom_ate_m"] for r in results.values()) / len(results), 4)
    mean_yaw = round(sum(r["mean_slam_yaw_err_deg"] for r in results.values()) / len(results), 2)
    total_falls = sum(r["fall_ticks"] for r in results.values())
    total_furn_col = sum(r["furniture_collision_ticks"] for r in results.values())
    return {
        "pose_source": pose_source,
        "mean_completion_rate_pct": mean_comp,
        "mean_map_coverage_pct": mean_cov,
        "mean_odom_ate_m": mean_ate,
        "mean_slam_yaw_err_deg": mean_yaw,
        "total_furniture_collision_ticks": total_furn_col,
        "total_fall_ticks": total_falls,
        "environments": results,
    }


if __name__ == "__main__":
    out = run_benchmark(duration_s=24.0, pose_source="odom")
    out_path = ROOT / "output" / "studio_cognition_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print("=== 4-Environment Observable Benchmark (pose_source=odom) ===")
    print(
        f"Mean Completion: {out['mean_completion_rate_pct']}% | "
        f"Mean Spatial Map Coverage: {out['mean_map_coverage_pct']}% | "
        f"Mean Odom ATE: {out['mean_odom_ate_m']:.4f} m | "
        f"Mean Yaw Err: {out['mean_slam_yaw_err_deg']:.2f} deg | "
        f"Furniture Collisions: {out['total_furniture_collision_ticks']} | "
        f"Total Fall Ticks: {out['total_fall_ticks']}"
    )
    for k, r in out["environments"].items():
        print(
            f"  [{k:12s} | {r['mode']:10s}] comp={r['completion_rate_pct']:5.1f}% ({r['succeeded']}/{r['succeeded']+r['failed']}) "
            f"ate={r['odom_ate_m']:.4f}m yaw={r['mean_slam_yaw_err_deg']:.2f}d col={r['furniture_collision_ticks']} "
            f"map={r['map_coverage_pct']:4.1f}% (obs={r['obstacle_cells']}) "
            f"landmarks={r['landmarks']} dialogue=H:{r['human_turns']}/D:{r['duck_turns']}"
        )
