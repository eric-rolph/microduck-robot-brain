"""Train & export Universal Multi-Motion DuckMotion (`universal_duckmotion.onnx`: 98-D -> 14-D).

Works identically on:
  - Local WSL2 RTX 5090 (fast smoke tests & parallel rounds at 0 CCUs)
  - Google Colab A100 / H100 / L4 (full 4,096-env x 3,000-iter Universal Tracker runs!)
"""

from __future__ import annotations

import argparse
from dataclasses import asdict
import json
import os
import sys
import time
from pathlib import Path

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["WANDB_MODE"] = "disabled"

import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn

# Ensure sibling duckmotion_factory module is importable
THIS_DIR = Path(__file__).resolve().parent
if str(THIS_DIR) not in sys.path:
    sys.path.insert(0, str(THIS_DIR))

from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner

from universal_duckmotion_task import (
    ACTUATED_JOINT_NAMES,
    LOOKAHEAD_STEPS,
    make_universal_duckmotion_env_cfg,
    make_universal_duckmotion_rl_cfg,
)


class _OnnxActorWrapper(nn.Module):
    """Self-contained deterministic actor (obs_normalizer + MLP) for ONNX export."""

    def __init__(self, actor_module: nn.Module) -> None:
        super().__init__()
        self.obs_norm = getattr(actor_module, "obs_normalizer", nn.Identity())
        self.mlp = actor_module.mlp

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.obs_norm(obs))


def export_universal_onnx(
    runner: OnPolicyRunner,
    out_onnx: Path,
    *,
    default_pose: list[float],
    meta_extra: dict[str, str] | None = None,
) -> dict[str, object]:
    """Export trained rsl_rl actor (98-D -> 14-D) to self-contained ONNX (ir_version <= 10)."""
    actor_mod = runner.alg.actor if hasattr(runner.alg, "actor") else runner.alg.policy
    wrapper = _OnnxActorWrapper(actor_mod).eval().cpu()

    dummy = torch.zeros((1, 98), dtype=torch.float32)
    out_onnx.parent.mkdir(parents=True, exist_ok=True)
    torch.onnx.export(
        wrapper,
        dummy,
        str(out_onnx),
        input_names=["obs"],
        output_names=["actions"],
        opset_version=17,
        dynamo=False,
    )
    m = onnx.load(str(out_onnx))
    if m.ir_version > 10:
        m.ir_version = 10
    meta = {
        "schema": "universal-duckmotion-v1",
        "obs_dim": "98",
        "action_dim": "14",
        "action_scale": "1.0",
        "lookahead_steps": ",".join(str(x) for x in LOOKAHEAD_STEPS),
        "joint_names": ",".join(ACTUATED_JOINT_NAMES),
        "default_joint_pos": ",".join(f"{x:.6f}" for x in default_pose),
        **(meta_extra or {}),
    }
    for k, v in meta.items():
        p = m.metadata_props.add()
        p.key = k
        p.value = str(v)
    onnx.save(m, str(out_onnx))

    # Immediate ORT smoke check
    sess = ort.InferenceSession(str(out_onnx), providers=["CPUExecutionProvider"])
    y = sess.run(None, {"obs": np.zeros((1, 98), dtype=np.float32)})[0]
    assert y.shape == (1, 14) and np.all(np.isfinite(y)), f"Bad ONNX output: {y.shape}"
    return {"onnx_path": str(out_onnx), "bytes": out_onnx.stat().st_size, "ir_version": int(m.ir_version), "valid": True}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bank", type=Path, required=True, help="Path to universal_mocap_train.npz")
    parser.add_argument("--out-dir", type=Path, required=True, help="Output directory for checkpoints & ONNX")
    parser.add_argument("--num-envs", type=int, default=4096)
    parser.add_argument("--iterations", type=int, default=3000)
    parser.add_argument("--save-interval", type=int, default=500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--resume", type=Path, default=None, help="Optional .pt checkpoint to resume/fine-tune from")
    parser.add_argument("--r2-polish", action="store_true", help="Enable tighter RSI Round 2 tracking rewards")
    parser.add_argument("--tag", type=str, default="v1")
    args = parser.parse_args()

    t0 = time.time()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = args.out_dir / f"run_{args.tag}"
    log_dir.mkdir(parents=True, exist_ok=True)

    env_cfg = make_universal_duckmotion_env_cfg(str(args.bank), play=False, r2_polish=args.r2_polish)
    env_cfg.scene.num_envs = args.num_envs
    env_cfg.seed = args.seed

    rl_cfg = make_universal_duckmotion_rl_cfg()
    rl_cfg.max_iterations = args.iterations
    rl_cfg.save_interval = args.save_interval
    rl_cfg.seed = args.seed
    rl_cfg.run_name = f"universal_duckmotion_{args.tag}"

    print(f"[universal-duckmotion] Building ManagerBasedRlEnv (num_envs={args.num_envs}, bank={args.bank})...", flush=True)
    raw_env = ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0")
    robot = raw_env.scene["robot"]
    act_jids = [robot.joint_names.index(n) for n in ACTUATED_JOINT_NAMES]
    default_pose = [float(x) for x in robot.data.default_joint_pos[0, act_jids].cpu().tolist()]

    vec_env = RslRlVecEnvWrapper(raw_env, clip_actions=rl_cfg.clip_actions)
    cfg_dict = asdict(rl_cfg)
    _mlp_keys = {"class_name", "hidden_dims", "activation", "obs_normalization", "distribution_cfg", "stochastic"}
    for k in ("actor", "critic"):
        if isinstance(cfg_dict.get(k), dict):
            cfg_dict[k] = {fk: fv for fk, fv in cfg_dict[k].items() if fk in _mlp_keys and fv is not None}
    runner = OnPolicyRunner(vec_env, cfg_dict, log_dir=str(log_dir), device="cuda:0")
    if args.resume and args.resume.is_file():
        print(f"[universal-duckmotion] Resuming from {args.resume}", flush=True)
        runner.load(str(args.resume))

    print(f"[universal-duckmotion] Starting PPO training ({args.iterations} iters, {args.num_envs} envs)...", flush=True)
    runner.learn(num_learning_iterations=args.iterations, init_at_random_ep_len=True)

    # Read final PHC clip completion stats
    cmd = raw_env.command_manager.get_term("mocap")
    ema = cmd.clip_ema_completion.detach().cpu().numpy()

    out_onnx = args.out_dir / f"universal_duckmotion_{args.tag}.onnx"
    onnx_info = export_universal_onnx(
        runner,
        out_onnx,
        default_pose=default_pose,
        meta_extra={
            "tag": args.tag,
            "iterations": str(args.iterations),
            "num_clips": str(cmd.num_clips),
        },
    )

    summary = {
        "tag": args.tag,
        "elapsed_s": round(time.time() - t0, 1),
        "num_envs": args.num_envs,
        "iterations": args.iterations,
        "num_train_clips": int(cmd.num_clips),
        "mean_ema_completion": round(float(np.mean(ema)), 4),
        "p25_ema_completion": round(float(np.percentile(ema, 25)), 4),
        "p50_ema_completion": round(float(np.percentile(ema, 50)), 4),
        "p90_ema_completion": round(float(np.percentile(ema, 90)), 4),
        "onnx": onnx_info,
    }
    (args.out_dir / f"train_summary_{args.tag}.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== UNIVERSAL DUCKMOTION TRAIN COMPLETE ===", json.dumps(summary, indent=2), flush=True)
    raw_env.close()


if __name__ == "__main__":
    main()
