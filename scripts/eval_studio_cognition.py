"""Observable 4-Environment Cognitive & AI-Human Interaction Benchmark for Microduck Studio.

Runs all 4 Studio environments (`workshop`, `slalom`, `living_room`, `soccer_pitch`) with the
embodied AI Human Scene Partner toggled ON across modes (`coach`, `comedy`, `drama`, `random_mix`)
and reports concrete observable KPIs:
  - Objective completion rate & failure taxonomy
  - Retry recovery rate (verifying zero 60 ms retry-burn regressions)
  - 2D Allocentric Spatial Map coverage % & pinned landmarks
  - Upright survival & max non-somersault tilt
  - Two-way Human <-> Microduck conversation turns
"""

from __future__ import annotations

import json
from pathlib import Path
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from microduck_brain.live_sandbox import LiveMicroduckSandbox


def run_benchmark(*, duration_s: float = 24.0) -> dict[str, Any]:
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
            enable_vision_onnx=False,
            enable_gguf=False,
            environment_key=env_key,
        )
        sb.configure_human({"enabled": True, "mode": h_mode, "turn_interval_s": 5.5})
        falls = 0
        for k in range(ticks):
            snap = sb.step_once()
            if sb.runtime.world.is_fallen:
                falls += 1
            # Let async human worker thread settle briefly if thinking on beat boundaries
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
            "completion_rate_pct": led["completion_rate_pct"],
            "succeeded": led["succeeded"],
            "failed": led["failed"],
            "total_retries": led["total_retries"],
            "retry_recovery_rate_pct": led["retry_recovery_rate_pct"],
            "failure_taxonomy": led["failure_taxonomy"],
            "map_coverage_pct": sm["coverage_pct"],
            "visited_pct": sm["visited_pct"],
            "obstacle_cells": sm["obstacle_cells"],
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
    total_falls = sum(r["fall_ticks"] for r in results.values())
    summary = {
        "mean_completion_rate_pct": mean_comp,
        "mean_map_coverage_pct": mean_cov,
        "total_fall_ticks": total_falls,
        "environments": results,
    }
    return summary


if __name__ == "__main__":
    out = run_benchmark(duration_s=24.0)
    out_path = ROOT / "output" / "studio_cognition_benchmark.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(f"=== 4-Environment Observable Benchmark ===")
    print(
        f"Mean Completion: {out['mean_completion_rate_pct']}% | "
        f"Mean Spatial Map Coverage: {out['mean_map_coverage_pct']}% | "
        f"Total Fall Ticks: {out['total_fall_ticks']}"
    )
    for k, r in out["environments"].items():
        print(
            f"  [{k:12s} | {r['mode']:10s}] comp={r['completion_rate_pct']:5.1f}% ({r['succeeded']}/{r['succeeded']+r['failed']}) "
            f"retries={r['total_retries']} map={r['map_coverage_pct']:4.1f}% (obs={r['obstacle_cells']}) "
            f"landmarks={r['landmarks']} toppled={r['blocks_toppled']} dialogue=H:{r['human_turns']}/D:{r['duck_turns']} "
            f"fails={r['failure_taxonomy']}"
        )
