"""100%-Colab Turnkey GPU Runner: Universal DuckMotion v7_pi_fast (330-D -> 15-D, ~730 KiB).

Fixes every weakness exposed by our physics audit:
  1. Runs `bank_physics_filter.py` to strip physically infeasible human clips and apply
     Froude-bounded linear velocity scaling (0.52 m/s Microduck stride ceiling).
  2. Trains the v7 Teacher (1024-768-512, default 25,000 PPO iters on Colab L4/A100)
     with hard root-drift early termination (> 0.22 m), anchor-frame root tracking,
     stance-foot slip penalty, and 5-tick proprioception history (330-D obs).
  3. Distills with on-policy DAgger rollouts into a compact 256-256-128 Pi-Fast student
     (~730 KiB ONNX, > 20 kHz single-thread CPU).
  4. Evaluates with honest split Locomotion vs Expressive metrics (survival, root travel %,
     foot-lift ratio, contact F1, stance slip, joint RMSE) and uploads to Hugging Face.

Local zero-GPU smoke test (verifies student ONNX export + UniversalDuckMotionPlayer 330-D contract):
    python scripts/colab_universal_duckmotion_v7_pi_fast.py --smoke-test
"""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np

_THIS = Path(__file__).resolve()
ROOT = _THIS.parents[1] if (_THIS.parents[1] / "duckmotion_factory").is_dir() else _THIS.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from duckmotion_factory.universal_duckmotion_v7_task import (
    ACT_DIM_V7,
    HISTORY_LEN_V7,
    LOOKAHEAD_STEPS_V7,
    OBS_DIM_V7,
)

MOUTH_V1_DEFAULT_15 = (
    0.0, -0.087, -0.458, -0.005, 0.453,
    0.349, 0.349, 0.0, 0.0, 0.0,
    0.0, 0.087, 0.458, 0.005, -0.453,
)


def build_v7_pi_fast_student(obs_dim: int = OBS_DIM_V7, act_dim: int = ACT_DIM_V7) -> Any:
    """Construct the compact 330-D -> 256 -> 256 -> 128 -> 15 Pi-Fast student module."""
    import torch
    import torch.nn as nn

    class PiFastStudentV7(nn.Module):
        def __init__(self, in_dim: int, out_dim: int) -> None:
            super().__init__()
            self.register_buffer("obs_mean", torch.zeros(in_dim, dtype=torch.float32))
            self.register_buffer("obs_std", torch.ones(in_dim, dtype=torch.float32))
            self.net = nn.Sequential(
                nn.Linear(in_dim, 256),
                nn.ELU(),
                nn.Linear(256, 256),
                nn.ELU(),
                nn.Linear(256, 128),
                nn.ELU(),
                nn.Linear(128, out_dim),
            )

        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            x = (obs - self.obs_mean) / torch.clamp(self.obs_std, min=1e-4)
            return self.net(x)

    return PiFastStudentV7(obs_dim, act_dim)


def export_v7_student_onnx(student: Any, out_path: Path, *, extra_meta: dict[str, str] | None = None) -> int:
    """Export v7 330-D student ONNX with complete UniversalDuckMotionPlayer metadata."""
    import onnx
    import torch

    out_path.parent.mkdir(parents=True, exist_ok=True)
    mod_cpu = student.eval().cpu()
    torch.onnx.export(
        mod_cpu,
        torch.zeros((1, OBS_DIM_V7), dtype=torch.float32),
        str(out_path),
        input_names=["obs"],
        output_names=["actions"],
        opset_version=17,
        dynamo=False,
    )
    m = onnx.load(str(out_path))
    if m.ir_version > 8:
        m.ir_version = 8
    meta = {
        "schema": "universal-duckmotion-v7-pi-fast",
        "obs_dim": str(OBS_DIM_V7),
        "action_dim": str(ACT_DIM_V7),
        "history_len": str(HISTORY_LEN_V7),
        "has_contact_target": "1",
        "action_scale": "1.0",
        "lookahead_steps": ",".join(str(x) for x in LOOKAHEAD_STEPS_V7),
        "far_horizon_step": "10",
        "default_joint_pos": ",".join(f"{x:.6f}" for x in MOUTH_V1_DEFAULT_15),
    }
    if extra_meta:
        meta.update(extra_meta)
    for k, v in meta.items():
        prop = m.metadata_props.add()
        prop.key = k
        prop.value = str(v)
    onnx.save(m, str(out_path))
    return int(out_path.stat().st_size)


def run_smoke_test(out_dir: Path) -> dict[str, Any]:
    """Fast CPU-only contract verification (zero local GPU load)."""
    import onnxruntime as ort
    from duckmotion_factory.bank_physics_filter import filter_motion_bank
    from microduck_brain.universal_duckmotion_player import (
        DEFAULT_HELD_OUT_5K_BANK,
        MotionBankIndex,
        UniversalDuckMotionPlayer,
    )

    out_dir.mkdir(parents=True, exist_ok=True)
    filtered_npz = out_dir / "held_out_v7_filtered.npz"
    filt_summary = filter_motion_bank(
        DEFAULT_HELD_OUT_5K_BANK,
        filtered_npz,
        report_json=out_dir / "held_out_v7_filter_report.json",
    )

    student = build_v7_pi_fast_student()
    onnx_path = out_dir / "universal_duckmotion_v7_pi_fast_smoke.onnx"
    n_bytes = export_v7_student_onnx(student, onnx_path, extra_meta={"smoke_test": "1"})

    player = UniversalDuckMotionPlayer(onnx_path)
    assert player.obs_dim == OBS_DIM_V7, f"Expected {OBS_DIM_V7}, got {player.obs_dim}"
    assert player.action_dim == ACT_DIM_V7, f"Expected {ACT_DIM_V7}, got {player.action_dim}"
    assert player.history_len == HISTORY_LEN_V7, f"Expected history_len={HISTORY_LEN_V7}, got {player.history_len}"

    bank = MotionBankIndex(filtered_npz)
    clip = bank.get_clip(0)
    player.start(clip)
    for _ in range(10):
        done, tgt, act = player.step(
            gyro=np.zeros(3, dtype=np.float32),
            grav=np.array([0.0, 0.0, -1.0], dtype=np.float32),
            qpos=player.default_pose[:15],
            prev_qvel=np.zeros(15, dtype=np.float32),
        )
        assert tgt.shape == (15,) and act.shape == (15,)
        assert np.all(np.isfinite(tgt))

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    x = np.zeros((1, OBS_DIM_V7), dtype=np.float32)
    t0 = time.perf_counter()
    for _ in range(500):
        sess.run(None, {in_name: x})
    mean_ms = (time.perf_counter() - t0) * 1000.0 / 500.0

    result = {
        "smoke_passed": True,
        "onnx_bytes": n_bytes,
        "onnx_kib": round(n_bytes / 1024.0, 1),
        "obs_dim": player.obs_dim,
        "action_dim": player.action_dim,
        "history_len": player.history_len,
        "cpu_1thread_ms": round(mean_ms, 4),
        "cpu_1thread_hz": round(1000.0 / max(1e-6, mean_ms), 1),
        "filtered_held_out": {
            "input_clips": filt_summary["input_clips"],
            "retained_clips": filt_summary["retained_clips"],
            "locomotion_clips": filt_summary["locomotion_clips"],
            "expressive_clips": filt_summary["expressive_clips"],
            "rejected_clips": filt_summary["rejected_clips"],
        },
    }
    (out_dir / "v7_smoke_summary.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return result


def run_colab_training(*, max_iterations: int = 3000, distill_steps: int = 1200, stage_iters: int = 300) -> None:
    """Full Google Colab T4/L4/A100 GPU pipeline (invoked inside Colab runtime)."""
    from dataclasses import asdict
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from huggingface_hub import HfApi, hf_hub_download

    work_dir = Path("/content/universal_duckmotion_v7_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    log_dir = work_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    hf_tok = Path("/content/.hf_tok").read_text(encoding="utf-8-sig").strip() if Path("/content/.hf_tok").is_file() else os.environ.get("HF_TOKEN")
    api = HfApi(token=hf_tok) if hf_tok else None

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    gpu_name = torch.cuda.get_device_name(0)
    default_envs = 6144 if vram_gb >= 36.0 else (4096 if vram_gb >= 20.0 else 2048)
    num_envs = int(os.environ.get("V7_NUM_ENVS", str(default_envs)))
    print(f"[v7] GPU={gpu_name} ({vram_gb:.1f} GB) -> num_envs={num_envs}, max_iters={max_iterations}", flush=True)
    train_raw = Path(
        hf_hub_download("SilentMrE/microduck-v4-checkpoints", "bank_5k/universal_mocap_5k_train.npz", token=hf_tok)
    )
    ho_raw = Path(
        hf_hub_download("SilentMrE/microduck-universal-duckmotion", "v3_5k/universal_mocap_5k_held_out.npz", token=hf_tok)
    )

    from duckmotion_factory.bank_physics_filter import filter_motion_bank

    train_v7 = work_dir / "universal_mocap_5k_train_v7_filtered.npz"
    ho_v7 = work_dir / "universal_mocap_5k_held_out_v7_filtered.npz"
    filter_motion_bank(train_raw, train_v7, report_json=work_dir / "train_filter_report.json")
    filter_motion_bank(ho_raw, ho_v7, report_json=work_dir / "held_out_filter_report.json")

    from mjlab.envs import ManagerBasedRlEnv
    from mjlab.rl import RslRlVecEnvWrapper
    from rsl_rl.runners import OnPolicyRunner
    from duckmotion_factory.universal_duckmotion_v7_task import (
        make_universal_duckmotion_v7_env_cfg,
        make_universal_duckmotion_v7_rl_cfg,
    )

    cfg = make_universal_duckmotion_v7_env_cfg(str(train_v7), play=False, max_iterations=max_iterations)
    cfg.scene.num_envs = num_envs
    raw_env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    env = RslRlVecEnvWrapper(raw_env, clip_actions=10.0)
    rl_cfg = make_universal_duckmotion_v7_rl_cfg(max_iterations=max_iterations)
    rl_dict = asdict(rl_cfg)
    _mlp_keys = {"class_name", "hidden_dims", "activation", "obs_normalization", "distribution_cfg", "stochastic"}
    for _role in ("actor", "critic"):
        if isinstance(rl_dict.get(_role), dict):
            rl_dict[_role] = {k: v for k, v in rl_dict[_role].items() if k in _mlp_keys and v is not None}
    runner = OnPolicyRunner(env, rl_dict, log_dir=str(log_dir), device="cuda:0")

    done_iters = 0
    if hf_tok:
        try:
            ckpt_local = hf_hub_download("SilentMrE/microduck-v4-checkpoints", "v7_pi_fast/model_latest.pt", token=hf_tok)
            runner.load(ckpt_local)
            done_iters = int(getattr(runner, "current_learning_iteration", 0))
            if done_iters <= 0:
                raw_ckpt = torch.load(ckpt_local, map_location="cpu", weights_only=False)
                done_iters = int(raw_ckpt.get("iter", 0))
                runner.current_learning_iteration = done_iters
            raw_env.common_step_counter = done_iters * int(rl_cfg.num_steps_per_env)
            print(f"[v7] Resumed from HF checkpoint iter={done_iters} (step_counter={raw_env.common_step_counter})", flush=True)
        except Exception as exc:
            print(f"[v7] Starting fresh 330-D -> 15-D v7 training (no resume ckpt: {exc})...", flush=True)

    while done_iters < max_iterations:
        chunk = min(max(1, int(stage_iters)), max_iterations - done_iters)
        runner.learn(num_learning_iterations=chunk, init_at_random_ep_len=True)
        done_iters += chunk
        ckpt_path = log_dir / f"model_{done_iters}.pt"
        runner.save(str(ckpt_path))
        if api is not None:
            api.upload_file(
                path_or_fileobj=str(ckpt_path),
                path_in_repo="v7_pi_fast/model_latest.pt",
                repo_id="SilentMrE/microduck-v4-checkpoints",
                repo_type="model",
                commit_message=f"Universal DuckMotion v7 checkpoint iter {done_iters}",
            )

    # On-policy DAgger distillation into compact 330-D -> 15-D v7_pi_fast student
    alg = getattr(runner, "alg", None)
    policy_mod = getattr(alg, "policy", None)
    actor_sub = getattr(alg, "actor", None) or getattr(policy_mod, "actor", None)

    class _TeacherWrap(nn.Module):
        def __init__(self, mod: nn.Module) -> None:
            super().__init__()
            self.obs_norm = getattr(mod, "obs_normalizer", nn.Identity())
            self.mlp = getattr(mod, "mlp", mod)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.mlp(self.obs_norm(x))

    teacher_fn: Any
    if actor_sub is not None and hasattr(actor_sub, "mlp"):
        teacher_fn = _TeacherWrap(actor_sub).eval().to("cuda:0")
    else:
        teacher_fn = runner.get_inference_policy(device="cuda:0")
    student = build_v7_pi_fast_student().to("cuda:0")

    def _extract_actor_obs(raw_obs: Any) -> torch.Tensor:
        if isinstance(raw_obs, tuple):
            raw_obs = raw_obs[0]
        if hasattr(raw_obs, "keys") and "actor" in raw_obs:
            return raw_obs["actor"]
        return raw_obs

    # Copy teacher obs normalizer stats (checks alg.actor first for microduck_rl rsl_rl, then policy.actor)
    obs_norm = (
        getattr(actor_sub, "obs_normalizer", None)
        or getattr(policy_mod, "actor_obs_normalizer", None)
        or getattr(policy_mod, "obs_normalizer", None)
    )
    if obs_norm is not None and hasattr(obs_norm, "_mean") and hasattr(obs_norm, "_std"):
        raw_std = obs_norm._std.detach().reshape(-1)[:OBS_DIM_V7].to("cuda:0")
        student.obs_mean.copy_(obs_norm._mean.detach().reshape(-1)[:OBS_DIM_V7].to("cuda:0"))
        student.obs_std.copy_(torch.where(raw_std < 1e-2, torch.ones_like(raw_std), raw_std))
    else:
        obs_init = _extract_actor_obs(env.get_observations())
        raw_std = obs_init.std(dim=0)
        student.obs_mean.copy_(obs_init.mean(dim=0))
        student.obs_std.copy_(torch.where(raw_std < 1e-2, torch.ones_like(raw_std), raw_std))

    opt = torch.optim.AdamW(student.parameters(), lr=2e-3, weight_decay=1e-4)
    raw_obs = env.get_observations()
    obs = _extract_actor_obs(raw_obs)
    try:
        for step_i in range(distill_steps):
            with torch.no_grad():
                try:
                    t_act = teacher_fn(obs)
                except (TypeError, KeyError, AttributeError):
                    t_act = teacher_fn(raw_obs)
            s_act = student(obs)
            loss = F.mse_loss(s_act, t_act)
            opt.zero_grad()
            loss.backward()
            opt.step()
            beta = max(0.05, 1.0 - step_i / max(1, distill_steps))
            act_exec = t_act if (np.random.rand() < beta) else s_act.detach()
            step_out = env.step(act_exec)
            raw_obs = step_out[0]
            obs = _extract_actor_obs(raw_obs)
            if step_i % 200 == 0 or step_i == distill_steps - 1:
                print(f"[v7 distill] step={step_i}/{distill_steps} mse={loss.item():.5f}", flush=True)
    finally:
        env.close()

    onnx_out = work_dir / "universal_duckmotion_v7_pi_fast.onnx"
    n_bytes = export_v7_student_onnx(student, onnx_out, extra_meta={"trained_iterations": str(max_iterations)})
    print(f"[v7] Exported {onnx_out} ({n_bytes / 1024.0:.1f} KiB)", flush=True)

    # Mandatory honest multi-seed split evaluation post-export (Locomotion vs Expressive)
    from microduck_brain.benchmark.motion_audit import run_honest_motion_audit

    audit = run_honest_motion_audit(
        onnx_path=onnx_out,
        bank_path=ho_v7,
        seeds=[101, 202, 303],
        max_clips=24,
        proof_takes_dir=work_dir / "proof_takes",
    )
    audit_path = work_dir / "v7_honest_motion_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(
        f"[v7 honest audit] loco_travel={audit['locomotion'].get('mean_net_disp_ratio')} "
        f"swing_f1={audit['locomotion'].get('mean_swing_phase_f1')} gate={audit['honest_gate_passed']}",
        flush=True,
    )

    if api is not None:
        api.upload_file(
            path_or_fileobj=str(onnx_out),
            path_in_repo="v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx",
            repo_id="SilentMrE/microduck-v4-checkpoints",
            repo_type="model",
            commit_message=f"Upload Universal DuckMotion v7_pi_fast ({max_iterations} iters)",
        )
        api.upload_file(
            path_or_fileobj=str(audit_path),
            path_in_repo="v7_pi_fast/v7_honest_motion_audit.json",
            repo_id="SilentMrE/microduck-v4-checkpoints",
            repo_type="model",
            commit_message="Upload honest multi-seed audit for Universal DuckMotion v7_pi_fast",
        )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Universal DuckMotion v7 Colab GPU trainer & smoke verifier")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast local CPU contract & filter smoke test")
    parser.add_argument("--iters", type=int, default=3000, help="PPO iterations on Colab GPU")
    parser.add_argument("--stage-iters", type=int, default=300, help="HF checkpoint upload cadence (iters)")
    parser.add_argument("--distill-steps", type=int, default=1200, help="On-policy DAgger distillation steps")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "output" / "v7_smoke", help="Smoke test output dir")
    args = parser.parse_args(argv)
    if args.smoke_test:
        res = run_smoke_test(args.out_dir)
        print(json.dumps(res, indent=2))
        return 0
    run_colab_training(max_iterations=args.iters, distill_steps=args.distill_steps, stage_iters=args.stage_iters)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
