"""Standalone OOD Visual Domain-Shift & Causal Vision Evaluator for Hierarchical ACT Soccer v5.

Architecture note:
  `HierarchicalActSoccerV5` is a 4-D high-level visual command policy (`[vx, vy, vyaw, kick_prob]`)
  running over frozen low-level 50 Hz RL balance/kick policies (`velocity_mouth_v1.onnx` +
  `ball_kick_left_mouth_v1.onnx`), NOT end-to-end 15-DOF balance control. That hierarchical split
  is why upright survival stays 100% even under blind_zero / blind_gray vision ablations.

Evaluates a trained `headcam_act_soccer_policy_v5.onnx` across:
  - Nominal wide-spawn soccer pitch (`bx in [0.30, 0.85], by in [-0.25, 0.25], yaw in [-0.60, 0.60]`)
  - All 9 visual modes (`OOD_VISUAL_PERTURBATIONS`: nominal + 8 OOD visual perturbations)
  - Lateral ball steering sweep (`by = -0.20` vs `by = +0.20`)
  - Blind (`blind_zero`, `blind_gray`) causal ablations
  - Measured 1-thread CPU ONNX latency with hardware/OS/MuJoCo/ORT provenance
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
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

from microduck_brain.autonomous_runtime import RobotObservation
from microduck_brain.dagger_soccer import (
    GOAL_HALF_WIDTH_Y,
    GOAL_LINE_X,
    IMG_H,
    IMG_W,
    OOD_VISUAL_PERTURBATIONS,
    PROPRIO_DIM_SOCCER,
    RENDER_H,
    RENDER_W,
    SOCCER_ENV_KEY,
    HierarchicalActSoccerController,
    _capture_pre_step_obs,
    apply_image_corruption,
    apply_visual_domain_perturbation,
    restore_visual_domain,
)
from microduck_brain.live_sandbox import LiveMicroduckSandbox


def run_onnx_episode(
    ctrl: HierarchicalActSoccerController,
    sb: LiveMicroduckSandbox,
    *,
    seed: int,
    visual_mode: str,
    max_steps: int = 380,
    wide_spawn: bool = True,
    ball_xy_override: tuple[float, float] | None = None,
    init_yaw_override: float | None = None,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    sb.reset_arena()
    saved_vis = apply_visual_domain_perturbation(sb, visual_mode, rng)
    ctrl.reset()

    if ball_xy_override is not None:
        bx, by = float(ball_xy_override[0]), float(ball_xy_override[1])
    elif wide_spawn:
        bx = float(rng.uniform(0.30, 0.85))
        by = float(rng.uniform(-0.25, 0.25))
    else:
        bx = float(rng.uniform(0.34, 0.62))
        by = float(rng.uniform(-0.22, 0.22))
    init_yaw = (
        float(init_yaw_override)
        if init_yaw_override is not None
        else float(rng.uniform(-0.60, 0.60) if wide_spawn else rng.uniform(-0.25, 0.25))
    )

    with sb._lock:
        sb.data.qpos[sb._trunk_fadr : sb._trunk_fadr + 3] = [0.0, 0.0, 0.148]
        sb.data.qpos[sb._trunk_fadr + 3 : sb._trunk_fadr + 7] = [
            math.cos(0.5 * init_yaw),
            0.0,
            0.0,
            math.sin(0.5 * init_yaw),
        ]
        sb.data.qvel[sb._trunk_vadr : sb._trunk_vadr + 6] = 0.0
        sb.data.qpos[sb._qadr] = sb.runtime.default_q
        sb.data.qvel[sb._dadr] = 0.0
        sb.data.ctrl[:15] = sb.runtime.default_q
        sb._place_ball_unlocked(bx, by)
        mujoco.mj_forward(sb.model, sb.data)
        sb.runtime.world.sync_world_pose(0.0, 0.0, init_yaw, now_s=0.0)

    max_bx = bx
    crossed = False
    try:
        for tick in range(max_steps):
            rgb_clean, prop_t = _capture_pre_step_obs(sb)
            rgb_t = apply_image_corruption(rgb_clean, visual_mode, rng)
            with sb._lock:
                rmat = sb.data.xmat[sb._trunk_bid].reshape(3, 3)
                grav_b = rmat.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
                tilt_deg = math.degrees(math.acos(float(np.clip(-grav_b[2], -1.0, 1.0))))
                obs = RobotObservation(
                    qpos_15=sb.data.qpos[sb._qadr].astype(np.float64).copy(),
                    qvel_15=sb.data.qvel[sb._dadr].astype(np.float64).copy(),
                    gyro_3=sb.data.qvel[sb._trunk_vadr + 3 : sb._trunk_vadr + 6].astype(np.float32).copy(),
                    grav_3=grav_b.astype(np.float32),
                    now_s=tick * 0.02,
                )
            ctrl_15 = ctrl.step(rgb_t, prop_t, obs, tilt_deg=tilt_deg, sim_tick=tick)
            sb.step_once(force_render=False, override_ctrl_15=ctrl_15)
            b_now = sb.data.qpos[sb._ball_fadr : sb._ball_fadr + 2]
            max_bx = max(max_bx, float(b_now[0]))
            if float(b_now[0]) >= GOAL_LINE_X and abs(float(b_now[1])) <= GOAL_HALF_WIDTH_Y:
                crossed = True
                break
            if sb.runtime.world.is_fallen:
                break
        b_fin = sb.data.qpos[sb._ball_fadr : sb._ball_fadr + 2]
        ball_moved = float(np.hypot(float(b_fin[0]) - bx, float(b_fin[1]) - by))
        duck_y = float(sb.data.qpos[sb._trunk_fadr + 1])
        is_fallen = bool(sb.runtime.world.is_fallen)
    finally:
        restore_visual_domain(sb, saved_vis)

    return {
        "goal_line_crossed": bool(crossed),
        "survived": not is_fallen,
        "ball_contact": bool(ball_moved >= 0.08),
        "ball_forward_m": round(max(0.0, max_bx - bx), 3),
        "duck_final_y": round(duck_y, 4),
    }


def eval_mode(
    ctrl: HierarchicalActSoccerController,
    sb: LiveMicroduckSandbox,
    *,
    visual_mode: str,
    episodes: int,
    seed_offset: int,
    max_steps: int = 380,
    ball_xy_override: tuple[float, float] | None = None,
    init_yaw_override: float | None = None,
) -> dict[str, Any]:
    rows = [
        run_onnx_episode(
            ctrl,
            sb,
            seed=seed_offset + i,
            visual_mode=visual_mode,
            max_steps=max_steps,
            ball_xy_override=ball_xy_override,
            init_yaw_override=init_yaw_override,
        )
        for i in range(episodes)
    ]
    n = max(1, len(rows))
    return {
        "visual_mode": visual_mode,
        "episodes": len(rows),
        "goal_line_rate": round(sum(r["goal_line_crossed"] for r in rows) / n, 4),
        "survival_rate": round(sum(r["survived"] for r in rows) / n, 4),
        "ball_contact_rate": round(sum(r["ball_contact"] for r in rows) / n, 4),
        "mean_ball_forward_m": round(float(np.mean([r["ball_forward_m"] for r in rows])), 3),
        "mean_duck_final_y": round(float(np.mean([r["duck_final_y"] for r in rows])), 4),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Evaluate Hierarchical ACT Soccer v5 ONNX across OOD Visual Shifts")
    parser.add_argument(
        "--onnx",
        type=Path,
        default=Path("models/colab_distilled/dagger_act_soccer_v5/headcam_act_soccer_policy_v5.onnx"),
    )
    parser.add_argument("--nominal-episodes", type=int, default=30)
    parser.add_argument("--ood-episodes", type=int, default=10)
    parser.add_argument("--max-steps", type=int, default=380)
    parser.add_argument("--out-json", type=Path, default=Path("output/visuomotor_ood_eval_v5.json"))
    args = parser.parse_args(argv)

    sb = LiveMicroduckSandbox(
        enable_render=True,
        enable_vision_onnx=False,
        enable_gguf=False,
        arena_size=(RENDER_W, RENDER_H),
        eyecam_size=(RENDER_W, RENDER_H),
        environment_key=SOCCER_ENV_KEY,
    )
    try:
        ctrl = HierarchicalActSoccerController(args.onnx, sb.runtime)
        nominal = eval_mode(ctrl, sb, visual_mode="nominal_green_pitch", episodes=args.nominal_episodes, seed_offset=9000, max_steps=args.max_steps)
        ood: dict[str, Any] = {}
        for idx, mode in enumerate(OOD_VISUAL_PERTURBATIONS):
            ood[mode] = eval_mode(ctrl, sb, visual_mode=mode, episodes=args.ood_episodes, seed_offset=9500 + idx * 100, max_steps=args.max_steps)
        blind_z = eval_mode(ctrl, sb, visual_mode="blind_zero", episodes=min(10, args.nominal_episodes), seed_offset=9000, max_steps=args.max_steps)
        blind_g = eval_mode(ctrl, sb, visual_mode="blind_gray", episodes=min(10, args.nominal_episodes), seed_offset=9000, max_steps=args.max_steps)
        steer_r = eval_mode(ctrl, sb, visual_mode="nominal_green_pitch", episodes=min(8, args.nominal_episodes), seed_offset=9300, max_steps=args.max_steps, ball_xy_override=(0.50, -0.20), init_yaw_override=0.0)
        steer_l = eval_mode(ctrl, sb, visual_mode="nominal_green_pitch", episodes=min(8, args.nominal_episodes), seed_offset=9400, max_steps=args.max_steps, ball_xy_override=(0.50, +0.20), init_yaw_override=0.0)
    finally:
        sb.close()

    import onnxruntime as ort
    x_rgb = np.zeros((1, 3, IMG_H, IMG_W), dtype=np.float32)
    x_prop = np.zeros((1, PROPRIO_DIM_SOCCER), dtype=np.float32)
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(args.onnx), opts, providers=["CPUExecutionProvider"])
    for _ in range(10):
        sess.run(None, {"rgb": x_rgb, "proprio": x_prop})
    t_ms = []
    for _ in range(200):
        t0 = time.perf_counter()
        sess.run(None, {"rgb": x_rgb, "proprio": x_prop})
        t_ms.append((time.perf_counter() - t0) * 1000.0)

    out = {
        "onnx": str(args.onnx),
        "onnx_sha256_16": hashlib.sha256(args.onnx.read_bytes()).hexdigest()[:16],
        "architecture": (
            "4-D high-level visual command policy ([vx, vy, vyaw, kick_prob]) over frozen "
            "velocity_mouth_v1 + ball_kick_left_mouth_v1 (not end-to-end 15-DOF balance control)"
        ),
        "sim_provenance": {
            "mujoco_version": mujoco.__version__,
            "mujoco_gl": os.environ.get("MUJOCO_GL", "default_wgl_or_glfw"),
            "ort_version": ort.__version__,
            "os": f"{platform.system()} {platform.release()}",
            "cpu_model": platform.processor() or platform.machine(),
        },
        "nominal": nominal,
        "ood_suite": ood,
        "ood_mean_goal_line_rate": round(float(np.mean([v["goal_line_rate"] for v in ood.values()])), 4),
        "ood_mean_survival_rate": round(float(np.mean([v["survival_rate"] for v in ood.values()])), 4),
        "causal_ablations": {
            "blind_zero": blind_z,
            "blind_gray": blind_g,
            "steer_right_by_neg020": steer_r,
            "steer_left_by_pos020": steer_l,
            "lateral_duck_y_separation_m": round(float(steer_l["mean_duck_final_y"] - steer_r["mean_duck_final_y"]), 4),
        },
        "cpu_latency_1thread": {
            "cpu_model": platform.processor() or platform.machine(),
            "os": f"{platform.system()} {platform.release()}",
            "ort_version": ort.__version__,
            "p50_ms": round(float(np.percentile(t_ms, 50)), 3),
            "p95_ms": round(float(np.percentile(t_ms, 95)), 3),
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
