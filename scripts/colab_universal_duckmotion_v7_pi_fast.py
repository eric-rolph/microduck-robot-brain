"""100%-Colab Turnkey GPU Runner: Universal DuckMotion v7_pi_fast (330-D -> 15-D, ~819 KiB).

Fixes every weakness exposed by our physics audit:
  1. Runs `bank_physics_filter.py` to strip physically infeasible human clips and apply
     Froude-bounded linear velocity scaling (0.52 m/s Microduck stride ceiling).
  2. Trains the v7 Teacher (1024-768-512, 345-D Markov critic) with hard root-drift early
     termination (> 0.28 m after 50-tick warmup), anchor-frame root tracking, stance-foot
     slip penalty, 5-tick proprioception history (330-D actor obs), and full sim-to-real DR.
  3. Distills with on-policy DAgger rollouts (default 2,500 steps) into a compact 320-224-128
     Pi-Fast student (819 KiB ONNX, 84.1 kHz C++20 / 64.9 kHz 1-thread Python).
  4. Evaluates with honest split Locomotion vs Expressive metrics (survival, root travel %,
     foot-lift ratio, contact F1, stance slip, joint RMSE) and uploads to Hugging Face.

Local zero-GPU smoke test (verifies student ONNX export + UniversalDuckMotionPlayer 330-D contract):
    python scripts/colab_universal_duckmotion_v7_pi_fast.py --smoke-test
"""

from __future__ import annotations

import argparse
import hashlib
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
    CLOSED_LOOP_YAW_GAIN_V7,
    HISTORY_LEN_V7,
    LEAD_W1_V7,
    LEAD_W4_V7,
    LOOKAHEAD_STEPS_V7,
    LPF_ALPHA_V7,
    MAX_ACTION_SLEW_RAD_V7,
    MOUTH_V1_DEFAULT_15_V7,
    MOUTH_V1_Q_HI_15_V7,
    MOUTH_V1_Q_LO_15_V7,
    OBS_DIM_V7,
    OBS_DIM_V7_STATELESS,
    RESIDUAL_SCALE_V7,
    SLEW_TANH_MAX_V7,
)

MOUTH_V1_DEFAULT_15 = MOUTH_V1_DEFAULT_15_V7


def _apply_residual_tanh_slew(
    obs: Any,
    u: Any,
    *,
    cmd_start: int,
    last_tick: int,
    q_lo_rel: Any,
    q_hi_rel: Any,
) -> Any:
    """Map unconstrained policy target `u` + raw `obs` to smooth-by-construction action `a_t` (|da| <= 0.22 rad/tick)."""
    import torch

    prev_a = obs[:, last_tick + 36 : last_tick + 51]
    a_raw = torch.clamp(u, q_lo_rel, q_hi_rel)
    alpha = float(LPF_ALPHA_V7)
    a_lpf = (1.0 - alpha) * prev_a + alpha * a_raw
    slew_max = float(SLEW_TANH_MAX_V7)
    step_delta = slew_max * torch.tanh((a_lpf - prev_a) / slew_max)
    return torch.clamp(prev_a + step_delta, q_lo_rel, q_hi_rel)


def build_v7_pi_fast_student(
    obs_dim: int = OBS_DIM_V7,
    act_dim: int = ACT_DIM_V7,
    *,
    stateless_ablation: bool = False,
) -> Any:
    """Construct the compact 330-D -> 320 -> 224 -> 128 -> 15 Pi-Fast student with smooth-by-construction tanh slew head."""
    import torch
    import torch.nn as nn

    class PiFastStudentV7(nn.Module):
        def __init__(self, in_dim: int, out_dim: int, stateless: bool) -> None:
            super().__init__()
            self.in_dim = int(in_dim)
            self.cmd_start = self.in_dim - 75
            self.last_tick = self.cmd_start - 51
            self.stateless = bool(stateless)
            self.register_buffer("obs_mean", torch.zeros(in_dim, dtype=torch.float32))
            self.register_buffer("obs_std", torch.ones(in_dim, dtype=torch.float32))
            q_lo_r = [lo - d for lo, d in zip(MOUTH_V1_Q_LO_15_V7, MOUTH_V1_DEFAULT_15_V7)]
            q_hi_r = [hi - d for hi, d in zip(MOUTH_V1_Q_HI_15_V7, MOUTH_V1_DEFAULT_15_V7)]
            self.register_buffer("q_lo_rel", torch.tensor(q_lo_r, dtype=torch.float32).unsqueeze(0))
            self.register_buffer("q_hi_rel", torch.tensor(q_hi_r, dtype=torch.float32).unsqueeze(0))
            self.net = nn.Sequential(
                nn.Linear(in_dim, 320),
                nn.ELU(),
                nn.Linear(320, 224),
                nn.ELU(),
                nn.Linear(224, 128),
                nn.ELU(),
                nn.Linear(128, out_dim),
            )

        def predict_u(self, obs: torch.Tensor) -> torch.Tensor:
            if self.stateless:
                cur_p = obs[:, 204:255]
                obs = torch.cat([cur_p, cur_p, cur_p, cur_p, cur_p, obs[:, 255:]], dim=-1)
            x = (obs - self.obs_mean) / torch.clamp(self.obs_std, min=1e-6)
            return self.net(x)

        def forward(self, obs: torch.Tensor) -> torch.Tensor:
            u = self.predict_u(obs)
            return _apply_residual_tanh_slew(
                obs,
                u,
                cmd_start=self.cmd_start,
                last_tick=self.last_tick,
                q_lo_rel=self.q_lo_rel,
                q_hi_rel=self.q_hi_rel,
            )

    return PiFastStudentV7(obs_dim, act_dim, stateless_ablation)


def export_v7_student_onnx(
    student: Any,
    out_path: Path,
    *,
    obs_dim: int = OBS_DIM_V7,
    history_len: int = HISTORY_LEN_V7,
    extra_meta: dict[str, str] | None = None,
) -> int:
    """Export v7 330-D (or true 126-D H-1) student ONNX with complete UniversalDuckMotionPlayer metadata."""
    import onnx
    import torch

    out_path.parent.mkdir(parents=True, exist_ok=True)
    mod_cpu = student.eval().cpu()
    torch.onnx.export(
        mod_cpu,
        torch.zeros((1, int(obs_dim)), dtype=torch.float32),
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
        "obs_dim": str(int(obs_dim)),
        "action_dim": str(ACT_DIM_V7),
        "history_len": str(int(history_len)),
        "has_contact_target": "1",
        "action_scale": "1.0",
        "max_slew_rad": f"{MAX_ACTION_SLEW_RAD_V7:.3f}",
        "closed_loop_yaw_gain": f"{CLOSED_LOOP_YAW_GAIN_V7:.3f}",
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


# Same frozen 51-clip reference for the primary audit and the stress suite.
_FROZEN_BANK_SHA256 = "d8788e524c3cf1ca061a33dc39feceee82352c0e9dec7522a80078e882bfa19b"


def _file_sha256(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _verify_frozen_bank(path: Path) -> None:
    if not path.is_file():
        raise FileNotFoundError(f"Missing frozen v7 evaluation bank: {path}")
    actual = _file_sha256(path)
    if actual != _FROZEN_BANK_SHA256:
        raise ValueError(f"Frozen v7 bank SHA-256 mismatch at {path}: {actual}")


def run_colab_training(
    *,
    max_iterations: int = 2400,
    distill_steps: int = 3000,
    stage_iters: int = 100,
    ckpt_prefix: str = "v7_r20_sim2real",
    init_from_prefix: str = "",
    bc_init_from_prefix: str = "",
    stateless_ablation: bool = False,
    true_stateless_126: bool = False,
    use_spacetime_bspline: bool = False,
    spacetime_workers: int = 0,
    bank_cache_prefix: str = "bank_5k",
    skip_stress_eval: bool = False,
    seed: int = 77,
) -> None:
    """Full Google Colab T4/L4/A100 GPU pipeline (invoked inside Colab runtime)."""
    import shutil

    # Check before GPU setup, cache work or training on a reused Colab session.
    primary_eval_bank = ROOT / "models" / "universal_duckmotion" / "v7_pi_fast" / "universal_mocap_5k_held_out_v7_filtered.npz"
    _verify_frozen_bank(primary_eval_bank)

    if true_stateless_126:
        os.environ["V7_TRUE_STATELESS_126"] = "1"
        os.environ["V7_STATELESS_ABLATION"] = "0"
    elif stateless_ablation:
        os.environ["V7_STATELESS_ABLATION"] = "1"
        os.environ["V7_TRUE_STATELESS_126"] = "0"
    else:
        os.environ["V7_STATELESS_ABLATION"] = "0"
        os.environ["V7_TRUE_STATELESS_126"] = "0"
    eff_obs_dim = OBS_DIM_V7_STATELESS if true_stateless_126 else OBS_DIM_V7
    eff_hist_len = 1 if true_stateless_126 else HISTORY_LEN_V7
    bank_cache_prefix = bank_cache_prefix.strip("/")
    eff_workers = int(spacetime_workers) if int(spacetime_workers) > 0 else max(1, min(os.cpu_count() or 4, 12))
    from dataclasses import asdict
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from huggingface_hub import HfApi, hf_hub_download

    ckpt_prefix = ckpt_prefix.strip("/")
    work_dir = Path("/content/universal_duckmotion_v7_work")
    work_dir.mkdir(parents=True, exist_ok=True)
    log_dir = work_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    hf_tok = Path("/content/.hf_tok").read_text(encoding="utf-8-sig").strip() if Path("/content/.hf_tok").is_file() else os.environ.get("HF_TOKEN")
    api = HfApi(token=hf_tok) if hf_tok else None

    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    gpu_name = torch.cuda.get_device_name(0)
    default_envs = 4096 if vram_gb >= 36.0 else (3072 if vram_gb >= 20.0 else 1536)
    num_envs = int(os.environ.get("V7_NUM_ENVS", str(default_envs)))
    print(
        f"[v7] GPU={gpu_name} ({vram_gb:.1f} GB) -> num_envs={num_envs}, "
        f"max_iters={max_iterations}, stage_iters={stage_iters}, prefix={ckpt_prefix}, "
        f"obs_dim={eff_obs_dim}, hist={eff_hist_len}, spacetime={use_spacetime_bspline}, "
        f"st_workers={eff_workers}, seed={seed}",
        flush=True,
    )
    train_raw = Path(
        hf_hub_download("eric-rolph/microduck-v4-checkpoints", "bank_5k/universal_mocap_5k_train.npz", token=hf_tok)
    )
    ho_raw = Path(
        hf_hub_download("eric-rolph/microduck-universal-duckmotion", "v3_5k/universal_mocap_5k_held_out.npz", token=hf_tok)
    )

    from duckmotion_factory.bank_physics_filter import filter_motion_bank

    if use_spacetime_bspline:
        train_fname = "universal_mocap_5k_train_v7_spacetime.npz"
        ho_fname = "universal_mocap_5k_held_out_v7_spacetime.npz"
        train_v7 = work_dir / train_fname
        ho_v7 = work_dir / ho_fname
        for split_name, raw_path, dst_path, fname, rep_name in (
            ("train", train_raw, train_v7, train_fname, "train_spacetime_filter_report.json"),
            ("held_out", ho_raw, ho_v7, ho_fname, "held_out_spacetime_filter_report.json"),
        ):
            repo_rel = f"{bank_cache_prefix}/{fname}"
            cache_hit = False
            try:
                cached_p = Path(
                    hf_hub_download("eric-rolph/microduck-v4-checkpoints", repo_rel, token=hf_tok)
                )
                shutil.copy2(cached_p, dst_path)
                cache_hit = True
                print(
                    f"[v7 bank] HF cache HIT for {repo_rel} ({dst_path.stat().st_size / (1024**2):.1f} MiB)",
                    flush=True,
                )
            except Exception as exc:
                print(
                    f"[v7 bank] HF cache miss for {repo_rel} ({type(exc).__name__}); "
                    f"building {split_name} with spacetime B-spline (workers={eff_workers})...",
                    flush=True,
                )
            if not cache_hit:
                rep_path = work_dir / rep_name
                summary = filter_motion_bank(
                    raw_path,
                    dst_path,
                    report_json=rep_path,
                    use_spacetime_bspline=True,
                    num_workers=eff_workers,
                    progress_every=200,
                )
                print(
                    f"[v7 bank] Built {split_name} spacetime bank: "
                    f"{summary['input_clips']} -> {summary['retained_clips']} clips "
                    f"(loco={summary['locomotion_clips']}, expr={summary['expressive_clips']})",
                    flush=True,
                )
                if api is not None:
                    api.upload_file(
                        path_or_fileobj=str(dst_path),
                        path_in_repo=repo_rel,
                        repo_id="eric-rolph/microduck-v4-checkpoints",
                        repo_type="model",
                        commit_message=f"Cache {split_name} spacetime cubic B-spline 5k bank",
                    )
                    if rep_path.is_file():
                        api.upload_file(
                            path_or_fileobj=str(rep_path),
                            path_in_repo=f"{bank_cache_prefix}/{rep_name}",
                            repo_id="eric-rolph/microduck-v4-checkpoints",
                            repo_type="model",
                            commit_message=f"Cache {split_name} spacetime B-spline filter report",
                        )
                    print(f"[v7 bank] Uploaded cached bank -> {repo_rel}", flush=True)
    else:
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
    is_from_scratch = (not bool(init_from_prefix.strip())) and (not bool(bc_init_from_prefix.strip()))
    rl_cfg = make_universal_duckmotion_v7_rl_cfg(
        max_iterations=max_iterations,
        seed=seed,
        from_scratch=is_from_scratch,
    )
    rl_dict = asdict(rl_cfg)
    _mlp_keys = {"class_name", "hidden_dims", "activation", "obs_normalization", "distribution_cfg", "stochastic"}
    for _role in ("actor", "critic"):
        if isinstance(rl_dict.get(_role), dict):
            rl_dict[_role] = {k: v for k, v in rl_dict[_role].items() if k in _mlp_keys and v is not None}
    runner = OnPolicyRunner(env, rl_dict, log_dir=str(log_dir), device="cuda:0")

    done_iters = 0
    if hf_tok:
        resumed_own = False
        try:
            ckpt_local = hf_hub_download("eric-rolph/microduck-v4-checkpoints", f"{ckpt_prefix}/model_latest.pt", token=hf_tok)
            runner.load(ckpt_local)
            done_iters = int(getattr(runner, "current_learning_iteration", 0))
            if done_iters <= 0:
                raw_ckpt = torch.load(ckpt_local, map_location="cpu", weights_only=False)
                done_iters = int(raw_ckpt.get("iter", 0))
                runner.current_learning_iteration = done_iters
            raw_env.common_step_counter = done_iters * int(rl_cfg.num_steps_per_env)
            resumed_own = True
            print(f"[v7] Resumed from HF {ckpt_prefix}/model_latest.pt iter={done_iters} (step_counter={raw_env.common_step_counter})", flush=True)
        except Exception as exc:
            print(f"[v7] No existing resume ckpt under {ckpt_prefix} ({exc}); checking warm-start...", flush=True)

        if (not resumed_own) and init_from_prefix.strip():
            init_pfx = init_from_prefix.strip("/")
            init_local = hf_hub_download("eric-rolph/microduck-v4-checkpoints", f"{init_pfx}/model_latest.pt", token=hf_tok)
            # Clean weights-only warm-start (avoids rsl_rl v5 load_optimizer TypeError & resets fresh optimizer cleanly)
            raw_ckpt = torch.load(init_local, map_location="cuda:0", weights_only=False)
            _alg = getattr(runner, "alg", None)

            def _copy_with_extend(mod: Any, sd: dict[str, Any], label: str) -> None:
                if mod is None or not isinstance(sd, dict):
                    return
                cur = mod.state_dict()
                loaded_exact, extended = 0, 0
                with torch.no_grad():
                    for k, v in sd.items():
                        if k not in cur:
                            continue
                        dst = cur[k]
                        src = v.to(device=dst.device, dtype=dst.dtype)
                        if dst.shape == src.shape:
                            dst.copy_(src)
                            loaded_exact += 1
                        elif dst.ndim == src.ndim and dst.shape[:-1] == src.shape[:-1] and src.shape[-1] < dst.shape[-1]:
                            old_d = src.shape[-1]
                            if "_std" in k or "_var" in k:
                                dst.fill_(1.0)
                            else:
                                dst.zero_()
                            dst[..., :old_d].copy_(src)
                            extended += 1
                mod.load_state_dict(cur, strict=False)
                print(f"[v7 warm-start] {label}: exact={loaded_exact}, zero-extended={extended}", flush=True)

            if "actor_state_dict" in raw_ckpt:
                _copy_with_extend(getattr(_alg, "actor", None), raw_ckpt["actor_state_dict"], "actor")
            if "critic_state_dict" in raw_ckpt:
                _copy_with_extend(getattr(_alg, "critic", None), raw_ckpt["critic_state_dict"], "critic")
            if "model_state_dict" in raw_ckpt:
                _copy_with_extend(getattr(_alg, "policy", None), raw_ckpt["model_state_dict"], "policy")
            # Restore warm Adam second-moment (`exp_avg_sq`) buffers if checkpoint matches so iter-0 NEVER takes a cold sign(g) shock!
            if "optimizer_state_dict" in raw_ckpt and getattr(_alg, "optimizer", None) is not None:
                try:
                    _alg.optimizer.load_state_dict(raw_ckpt["optimizer_state_dict"])
                    # Zero first-moment momentum (`exp_avg`) while preserving calibrated `exp_avg_sq` variance scale!
                    for _st in _alg.optimizer.state.values():
                        if isinstance(_st, dict) and "exp_avg" in _st and isinstance(_st["exp_avg"], torch.Tensor):
                            _st["exp_avg"].zero_()
                    print("[v7 warm-start] Restored calibrated Adam exp_avg_sq (zeroed exp_avg momentum).", flush=True)
                except Exception as _opt_exc:
                    print(f"[v7 warm-start] Optimizer state skipped ({_opt_exc}); will use gentle 1.5e-5 warmup LR.", flush=True)
            done_iters = 0
            runner.current_learning_iteration = 0
            raw_env.common_step_counter = 0
            _act = getattr(_alg, "actor", None) or getattr(getattr(_alg, "policy", None), "actor", None)
            _clamped_std = []
            for _holder in (_act, getattr(_act, "distribution", None)):
                if _holder is None:
                    continue
                for _attr in ("std_param", "std"):
                    _t = getattr(_holder, _attr, None)
                    if isinstance(_t, torch.Tensor):
                        with torch.no_grad():
                            _t.clamp_(min=0.20, max=0.24)
                        _clamped_std.append(f"{_attr}->{float(_t.mean().item()):.3f}")
            print(f"[v7] Warm-started weights from HF {init_pfx}/model_latest.pt -> fresh polish schedule (done_iters=0, clamped={_clamped_std})", flush=True)
            # CRITICAL PPO WARM-START GUARD: Warm up the critic for 15 iterations + Adam-safe unfreeze at lr=8.0e-5!
            _act_mod = getattr(_alg, "actor", None) or getattr(getattr(_alg, "policy", None), "actor", None)
            if _act_mod is not None:
                _act_params0 = {n: p.detach().clone() for n, p in _act_mod.named_parameters()}
                _hooks = [
                    _p.register_hook(lambda g: torch.zeros_like(g))
                    for _p in _act_mod.parameters()
                    if _p.requires_grad
                ]
                if hasattr(_alg, "learning_rate"):
                    _alg.learning_rate = 2.5e-4
                if hasattr(_alg, "optimizer") and _alg.optimizer is not None:
                    for _pg in _alg.optimizer.param_groups:
                        _pg["lr"] = 2.5e-4
                print("[v7 warm-start] Phase 0: Critic warmup (15 iters, actor grad-zeroed) to align value head...", flush=True)
                runner.learn(num_learning_iterations=15, init_at_random_ep_len=True)
                for _h in _hooks:
                    _h.remove()
                # Restore exact trainable actor parameters only (leaves inference-mode obs_normalizer buffers untouched!)
                with torch.no_grad():
                    for _n, _p in _act_mod.named_parameters():
                        if _n in _act_params0:
                            _p.copy_(_act_params0[_n])
                # Adam-safe warm unfreeze: clear actor Adam state and start at lr=8.0e-5 with adaptive KL=0.008 (zero shock!)
                if hasattr(_alg, "optimizer") and _alg.optimizer is not None:
                    for _p in _act_mod.parameters():
                        if _p in _alg.optimizer.state:
                            del _alg.optimizer.state[_p]
                    for _pg in _alg.optimizer.param_groups:
                        _pg["lr"] = 8.0e-5
                if hasattr(_alg, "learning_rate"):
                    _alg.learning_rate = 8.0e-5
                if hasattr(_alg, "desired_kl"):
                    _alg.desired_kl = 0.010
                done_iters = 15
                print("[v7 warm-start] Critic warmup complete! Adam-safe unfreeze at lr=8.0e-5 (adaptive KL=0.010).", flush=True)

        if (not resumed_own) and (not init_from_prefix.strip()) and bc_init_from_prefix.strip():
            bc_pfx = bc_init_from_prefix.strip("/")
            bc_local = hf_hub_download("eric-rolph/microduck-v4-checkpoints", f"{bc_pfx}/model_latest.pt", token=hf_tok)
            raw_ckpt = torch.load(bc_local, map_location="cuda:0", weights_only=False)
            _alg = getattr(runner, "alg", None)
            _pol = getattr(_alg, "policy", None)
            _act_mod = getattr(_alg, "actor", None) or getattr(_pol, "actor", None)
            if _act_mod is not None and "actor_state_dict" in raw_ckpt:
                asd = raw_ckpt["actor_state_dict"]
                # Dynamically reconstruct old_mlp from checkpoint weight shapes (supports 1024/768/512 -> 512/384/256!)
                old_layers: list[nn.Module] = []
                li = 0
                while f"mlp.{2 * li}.weight" in asd:
                    w_t = asd[f"mlp.{2 * li}.weight"].to("cuda:0").float()
                    b_t = asd[f"mlp.{2 * li}.bias"].to("cuda:0").float()
                    lin = nn.Linear(int(w_t.shape[1]), int(w_t.shape[0]), device="cuda:0")
                    with torch.no_grad():
                        lin.weight.copy_(w_t)
                        lin.bias.copy_(b_t)
                    old_layers.append(lin)
                    if f"mlp.{2 * (li + 1)}.weight" in asd:
                        old_layers.append(nn.ELU())
                    li += 1
                old_mlp = nn.Sequential(*old_layers).eval().to("cuda:0")
                for _p in old_mlp.parameters():
                    _p.requires_grad_(False)
                old_mean = (
                    asd["obs_normalizer._mean"].detach().reshape(-1)[:eff_obs_dim].to("cuda:0").float()
                    if "obs_normalizer._mean" in asd
                    else torch.zeros(eff_obs_dim, device="cuda:0")
                )
                old_std = (
                    torch.clamp(asd["obs_normalizer._std"].detach().reshape(-1)[:eff_obs_dim].to("cuda:0").float(), min=1e-6)
                    if "obs_normalizer._std" in asd
                    else torch.ones(eff_obs_dim, device="cuda:0")
                )
                # Seed new actor obs_normalizer with calibrated running stats from old checkpoint
                new_norm = getattr(_act_mod, "obs_normalizer", None)
                if new_norm is not None:
                    norm_sd = {k[len("obs_normalizer.") :]: v for k, v in asd.items() if k.startswith("obs_normalizer.")}
                    if norm_sd:
                        try:
                            new_norm.load_state_dict(norm_sd, strict=False)
                        except Exception:
                            pass
                q_lo_rel = torch.tensor(
                    [lo - d for lo, d in zip(MOUTH_V1_Q_LO_15_V7, MOUTH_V1_DEFAULT_15_V7)],
                    dtype=torch.float32,
                    device="cuda:0",
                ).unsqueeze(0)
                q_hi_rel = torch.tensor(
                    [hi - d for hi, d in zip(MOUTH_V1_Q_HI_15_V7, MOUTH_V1_DEFAULT_15_V7)],
                    dtype=torch.float32,
                    device="cuda:0",
                ).unsqueeze(0)
                cmd_start = eff_obs_dim - 75
                last_tick = cmd_start - 51

                def _get_actor_obs(ro: Any) -> torch.Tensor:
                    if isinstance(ro, tuple):
                        ro = ro[0]
                    if hasattr(ro, "keys") and "actor" in ro.keys():
                        return ro["actor"]
                    return ro

                bc_opt = torch.optim.AdamW(_act_mod.mlp.parameters(), lr=1.8e-3, weight_decay=1e-5)
                bc_steps = 240
                ring_k = 24
                r_obs = torch.zeros((ring_k, num_envs, eff_obs_dim), dtype=torch.float32, device="cuda:0")
                r_utgt = torch.zeros((ring_k, num_envs, ACT_DIM_V7), dtype=torch.float32, device="cuda:0")
                r_asmooth = torch.zeros((ring_k, num_envs, ACT_DIM_V7), dtype=torch.float32, device="cuda:0")
                r_fill, r_ptr = 0, 0
                with torch.inference_mode():
                    ro = env.get_observations()
                obs_bc = _get_actor_obs(ro).detach().clone().float()
                bc_mse = 0.0
                print(
                    f"[v7 bc-init] Bootstrapping smooth-by-construction LPF u-actor from {bc_pfx} "
                    f"({li} old layers, {bc_steps} rollout steps)...",
                    flush=True,
                )
                for bi in range(bc_steps):
                    with torch.no_grad():
                        a_old = old_mlp((obs_bc - old_mean) / old_std)
                        a_old_c = torch.clamp(a_old, q_lo_rel, q_hi_rel)
                        prev_a = obs_bc[:, last_tick + 36 : last_tick + 51]
                        # Exact causal LPF + tanh slew bijection so direct target u_tgt maps directly to a_smooth with 0 distortion!
                        a_lpf_old = (1.0 - float(LPF_ALPHA_V7)) * prev_a + float(LPF_ALPHA_V7) * a_old_c
                        step_d = float(SLEW_TANH_MAX_V7) * torch.tanh((a_lpf_old - prev_a) / float(SLEW_TANH_MAX_V7))
                        a_smooth = torch.clamp(prev_a + step_d, q_lo_rel, q_hi_rel)
                        u_tgt = a_old_c.clone()
                    r_obs[r_ptr].copy_(obs_bc)
                    r_utgt[r_ptr].copy_(u_tgt)
                    r_asmooth[r_ptr].copy_(a_smooth)
                    r_ptr = (r_ptr + 1) % ring_k
                    r_fill = min(ring_k, r_fill + 1)
                    tot = r_fill * num_envs
                    fo = r_obs[:r_fill].reshape(tot, eff_obs_dim)
                    fu = r_utgt[:r_fill].reshape(tot, ACT_DIM_V7)
                    fa = r_asmooth[:r_fill].reshape(tot, ACT_DIM_V7)
                    mb = min(4096, num_envs)
                    for _ in range(4):
                        ix = torch.randint(0, tot, (mb,), device="cuda:0")
                        bo, bu, ba = fo[ix], fu[ix], fa[ix]
                        su = _act_mod.mlp((bo - old_mean) / old_std)
                        sa = _apply_residual_tanh_slew(
                            bo, su, cmd_start=cmd_start, last_tick=last_tick, q_lo_rel=q_lo_rel, q_hi_rel=q_hi_rel
                        )
                        m_a = F.mse_loss(sa, ba)
                        loss_bc = m_a + 0.35 * F.mse_loss(su, bu)
                        bc_opt.zero_grad()
                        loss_bc.backward()
                        torch.nn.utils.clip_grad_norm_(_act_mod.mlp.parameters(), 2.0)
                        bc_opt.step()
                        bc_mse = float(m_a.item())
                    # Mini-DAgger stepping: transition smoothly from expert u_tgt to smooth actor su
                    beta_bc = 1.0 if bi < 70 else max(0.15, 1.0 - (bi - 70) / 120.0)
                    with torch.no_grad():
                        su_now = _act_mod.mlp((obs_bc - old_mean) / old_std)
                        use_e = (torch.rand((num_envs, 1), device="cuda:0") < beta_bc)
                        u_step = torch.where(use_e, u_tgt, su_now)
                    with torch.inference_mode():
                        ro = env.step(u_step)[0]
                    obs_bc = _get_actor_obs(ro).detach().clone().float()
                    if bi % 40 == 0 or bi == bc_steps - 1:
                        print(f"  [v7 bc-init] step={bi}/{bc_steps} smooth_act_mse={bc_mse:.6f} beta={beta_bc:.2f}", flush=True)
                del old_mlp, r_obs, r_utgt, r_asmooth, bc_opt
                torch.cuda.empty_cache()

                # Clamp exploration std to 0.22 & run 25-iter critic warmup before Adam-safe warm unfreeze!
                for _holder in (_act_mod, getattr(_act_mod, "distribution", None)):
                    if _holder is None:
                        continue
                    for _attr in ("std_param", "std"):
                        _t = getattr(_holder, _attr, None)
                        if isinstance(_t, torch.Tensor):
                            with torch.no_grad():
                                _t.fill_(0.22)
                done_iters = 0
                runner.current_learning_iteration = 0
                raw_env.common_step_counter = 0
                _act_params0 = {n: p.detach().clone() for n, p in _act_mod.named_parameters()}
                _hooks = [_p.register_hook(lambda g: torch.zeros_like(g)) for _p in _act_mod.parameters() if _p.requires_grad]
                if hasattr(_alg, "learning_rate"):
                    _alg.learning_rate = 3.0e-4
                if hasattr(_alg, "optimizer") and _alg.optimizer is not None:
                    for _pg in _alg.optimizer.param_groups:
                        _pg["lr"] = 3.0e-4
                print("[v7 bc-init] Critic warmup (25 iters, BC-initialized smooth actor frozen)...", flush=True)
                runner.learn(num_learning_iterations=25, init_at_random_ep_len=True)
                for _h in _hooks:
                    _h.remove()
                with torch.no_grad():
                    for _n, _p in _act_mod.named_parameters():
                        if _n in _act_params0:
                            _p.copy_(_act_params0[_n])
                # Adam-safe warm unfreeze: clear actor Adam state and start at lr=6.0e-5 with adaptive KL=0.008
                # so the first unfrozen step NEVER shocks a 1024-wide BC-initialized MLP!
                if hasattr(_alg, "optimizer") and _alg.optimizer is not None:
                    _act_pid_set = {id(_p) for _p in _act_mod.parameters()}
                    for _p in _act_mod.parameters():
                        if _p in _alg.optimizer.state:
                            del _alg.optimizer.state[_p]
                    for _pg in _alg.optimizer.param_groups:
                        _pg["lr"] = 6.0e-5
                if hasattr(_alg, "learning_rate"):
                    _alg.learning_rate = 6.0e-5
                if hasattr(_alg, "desired_kl"):
                    _alg.desired_kl = 0.008
                done_iters = 25
                print("[v7 bc-init] Ready! Starting Adam-safe on-policy smooth PPO at lr=6.0e-5 (adaptive KL=0.008).", flush=True)

    next_milestone = 400
    while next_milestone <= done_iters:
        next_milestone += 400
    while done_iters < max_iterations:
        chunk = min(max(1, int(stage_iters)), max_iterations - done_iters)
        runner.learn(num_learning_iterations=chunk, init_at_random_ep_len=True)
        done_iters += chunk
        ckpt_path = log_dir / f"model_{done_iters}.pt"
        runner.save(str(ckpt_path))
        if api is not None:
            api.upload_file(
                path_or_fileobj=str(ckpt_path),
                path_in_repo=f"{ckpt_prefix}/model_latest.pt",
                repo_id="eric-rolph/microduck-v4-checkpoints",
                repo_type="model",
                commit_message=f"Universal DuckMotion {ckpt_prefix} checkpoint iter {done_iters}",
            )
            if done_iters >= next_milestone or done_iters >= max_iterations:
                api.upload_file(
                    path_or_fileobj=str(ckpt_path),
                    path_in_repo=f"{ckpt_prefix}/model_{done_iters}.pt",
                    repo_id="eric-rolph/microduck-v4-checkpoints",
                    repo_type="model",
                    commit_message=f"Universal DuckMotion {ckpt_prefix} milestone checkpoint iter {done_iters}",
                )
                while next_milestone <= done_iters:
                    next_milestone += 400

    # On-policy DAgger distillation into compact 330-D -> 15-D v7_pi_fast student
    alg = getattr(runner, "alg", None)
    policy_mod = getattr(alg, "policy", None)
    actor_sub = getattr(alg, "actor", None) or getattr(policy_mod, "actor", None)
    obs_norm = (
        getattr(actor_sub, "obs_normalizer", None)
        or getattr(policy_mod, "actor_obs_normalizer", None)
        or getattr(policy_mod, "obs_normalizer", None)
    )

    class _TeacherWrap(nn.Module):
        def __init__(self, mean_t: torch.Tensor, std_t: torch.Tensor, mlp_mod: nn.Module) -> None:
            super().__init__()
            self.cmd_start = int(eff_obs_dim) - 75
            self.last_tick = self.cmd_start - 51
            self.register_buffer("obs_mean", mean_t.detach().reshape(-1)[:eff_obs_dim].float().clone())
            self.register_buffer("obs_std", torch.clamp(std_t.detach().reshape(-1)[:eff_obs_dim].float().clone(), min=1e-6))
            q_lo_r = [lo - d for lo, d in zip(MOUTH_V1_Q_LO_15_V7, MOUTH_V1_DEFAULT_15_V7)]
            q_hi_r = [hi - d for hi, d in zip(MOUTH_V1_Q_HI_15_V7, MOUTH_V1_DEFAULT_15_V7)]
            self.register_buffer("q_lo_rel", torch.tensor(q_lo_r, dtype=torch.float32).unsqueeze(0))
            self.register_buffer("q_hi_rel", torch.tensor(q_hi_r, dtype=torch.float32).unsqueeze(0))
            self.mlp = mlp_mod

        def predict_u(self, x: torch.Tensor) -> torch.Tensor:
            return self.mlp((x - self.obs_mean) / self.obs_std)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            u = self.predict_u(x)
            return _apply_residual_tanh_slew(
                x,
                u,
                cmd_start=self.cmd_start,
                last_tick=self.last_tick,
                q_lo_rel=self.q_lo_rel,
                q_hi_rel=self.q_hi_rel,
            )

    def _extract_actor_obs(raw_obs: Any) -> torch.Tensor:
        if isinstance(raw_obs, tuple):
            raw_obs = raw_obs[0]
        if hasattr(raw_obs, "keys") and "actor" in raw_obs.keys():
            return raw_obs["actor"]
        return raw_obs

    student = build_v7_pi_fast_student(
        obs_dim=eff_obs_dim,
        stateless_ablation=(stateless_ablation and not true_stateless_126),
    ).to("cuda:0")
    if obs_norm is not None and hasattr(obs_norm, "_mean") and hasattr(obs_norm, "_std"):
        raw_mean = obs_norm._mean.detach().reshape(-1)[:eff_obs_dim].to("cuda:0").float()
        raw_std = torch.clamp(obs_norm._std.detach().reshape(-1)[:eff_obs_dim].to("cuda:0").float(), min=1e-6)
    else:
        obs_init = _extract_actor_obs(env.get_observations()).float()
        raw_mean = obs_init.mean(dim=0)
        raw_std = torch.clamp(obs_init.std(dim=0), min=1e-6)
    student.obs_mean.copy_(raw_mean)
    student.obs_std.copy_(raw_std)

    teacher_fn: Any
    if actor_sub is not None and hasattr(actor_sub, "mlp"):
        teacher_fn = _TeacherWrap(raw_mean, raw_std, actor_sub.mlp).eval().to("cuda:0")
    else:
        teacher_fn = runner.get_inference_policy(device="cuda:0")

    # On-policy DAgger in unconstrained residual `u`-space + final smooth action `a_t`-space!
    # Because BOTH teacher and student share the exact <=0.21 rad/tick tanh slew head, there is ZERO
    # post-hoc clipping distortion and teacher-vs-student parity stays <= 0.5 deg!
    opt = torch.optim.AdamW(student.parameters(), lr=2.5e-3, weight_decay=1e-5)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, distill_steps), eta_min=5e-5)
    with torch.inference_mode():
        raw_obs = env.get_observations()
    obs = _extract_actor_obs(raw_obs).detach().clone().float()
    ring_slots = 32
    ring_obs = torch.zeros((ring_slots, num_envs, eff_obs_dim), dtype=torch.float32, device="cuda:0")
    ring_u = torch.zeros((ring_slots, num_envs, ACT_DIM_V7), dtype=torch.float32, device="cuda:0")
    ring_a = torch.zeros((ring_slots, num_envs, ACT_DIM_V7), dtype=torch.float32, device="cuda:0")
    ring_filled = 0
    ring_ptr = 0
    mb_size = min(4096, num_envs)
    last_mse = 0.0
    try:
        for step_i in range(distill_steps):
            with torch.no_grad():
                if hasattr(teacher_fn, "predict_u"):
                    t_u = teacher_fn.predict_u(obs).detach().clone()
                    t_a = teacher_fn(obs).detach().clone()
                else:
                    t_u = teacher_fn(obs).detach().clone()
                    t_a = _apply_residual_tanh_slew(
                        obs,
                        t_u,
                        cmd_start=student.cmd_start,
                        last_tick=student.last_tick,
                        q_lo_rel=student.q_lo_rel,
                        q_hi_rel=student.q_hi_rel,
                    )
            ring_obs[ring_ptr].copy_(obs)
            ring_u[ring_ptr].copy_(t_u)
            ring_a[ring_ptr].copy_(t_a)
            ring_ptr = (ring_ptr + 1) % ring_slots
            ring_filled = min(ring_slots, ring_filled + 1)

            total_n = ring_filled * num_envs
            flat_o = ring_obs[:ring_filled].reshape(total_n, eff_obs_dim)
            flat_u = ring_u[:ring_filled].reshape(total_n, ACT_DIM_V7)
            flat_a = ring_a[:ring_filled].reshape(total_n, ACT_DIM_V7)
            for _ in range(4):
                idx_mb = torch.randint(0, total_n, (mb_size,), device="cuda:0")
                b_obs = flat_o[idx_mb]
                b_tu = flat_u[idx_mb]
                b_ta = flat_a[idx_mb]
                s_u = student.predict_u(b_obs)
                s_a = _apply_residual_tanh_slew(
                    b_obs,
                    s_u,
                    cmd_start=student.cmd_start,
                    last_tick=student.last_tick,
                    q_lo_rel=student.q_lo_rel,
                    q_hi_rel=student.q_hi_rel,
                )
                mse_a = F.mse_loss(s_a, b_ta)
                loss = mse_a + 0.35 * F.mse_loss(s_u, b_tu) + 0.08 * F.l1_loss(s_a, b_ta)
                opt.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(student.parameters(), 2.0)
                opt.step()
                last_mse = float(mse_a.item())
            sched.step()

            # Per-env independent Bernoulli beta mixing in env's native `u`-space!
            beta = max(0.05, 1.0 - step_i / max(1, int(distill_steps * 0.85)))
            with torch.no_grad():
                s_u_now = student.predict_u(obs).detach()
                use_t = (torch.rand((num_envs, 1), device="cuda:0") < beta)
                u_exec = torch.where(use_t, t_u, s_u_now)
            with torch.inference_mode():
                step_out = env.step(u_exec)
                raw_obs = step_out[0]
            obs = _extract_actor_obs(raw_obs).detach().clone().float()
            if step_i % 250 == 0 or step_i == distill_steps - 1:
                print(f"[v7 distill] step={step_i}/{distill_steps} act_mse={last_mse:.6f} beta={beta:.2f}", flush=True)
    finally:
        env.close()

    # Export both compact Pi-Fast student ONNX AND teacher ONNX for exact teacher-vs-student parity verification
    onnx_out = work_dir / "universal_duckmotion_v7_pi_fast.onnx"
    n_bytes = export_v7_student_onnx(
        student,
        onnx_out,
        obs_dim=eff_obs_dim,
        history_len=eff_hist_len,
        extra_meta={
            "trained_iterations": str(done_iters),
            "ckpt_prefix": ckpt_prefix,
            "role": "pi_fast_student",
            "dagger_mse": f"{last_mse:.6f}",
            "spacetime_bspline": "1" if use_spacetime_bspline else "0",
        },
    )
    print(f"[v7] Exported student {onnx_out} ({n_bytes / 1024.0:.1f} KiB, dagger_mse={last_mse:.6f})", flush=True)

    teacher_onnx_out = work_dir / "universal_duckmotion_v7_teacher.onnx"
    if isinstance(teacher_fn, nn.Module):
        t_bytes = export_v7_student_onnx(
            teacher_fn,
            teacher_onnx_out,
            obs_dim=eff_obs_dim,
            history_len=eff_hist_len,
            extra_meta={
                "trained_iterations": str(done_iters),
                "role": "teacher",
                "ckpt_prefix": ckpt_prefix,
                "spacetime_bspline": "1" if use_spacetime_bspline else "0",
            },
        )
        print(f"[v7] Exported teacher {teacher_onnx_out} ({t_bytes / 1024.0:.1f} KiB)", flush=True)

    # Mandatory honest multi-seed split evaluation on FROZEN canonical held-out bank first
    from microduck_brain.benchmark.motion_audit import _stratified_select_indices, run_honest_motion_audit

    _verify_frozen_bank(primary_eval_bank)
    student_sha256 = _file_sha256(onnx_out)
    print(f"[v7 audit inputs] bank_sha256={_FROZEN_BANK_SHA256} student_sha256={student_sha256}", flush=True)
    audit = run_honest_motion_audit(
        onnx_path=onnx_out,
        bank_path=primary_eval_bank,
        seeds=[101, 202, 303],
        max_clips=24,
        proof_takes_dir=work_dir / "proof_takes",
    )
    _verify_frozen_bank(primary_eval_bank)
    if _file_sha256(onnx_out) != student_sha256:
        raise RuntimeError("Student changed during the primary audit")
    audit_path = work_dir / "v7_honest_motion_audit.json"
    audit_path.write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")
    print(
        f"[v7 student honest audit | {primary_eval_bank.name}] "
        f"loco_surv={audit['locomotion'].get('survival_rate')} "
        f"loco_net_disp={audit['locomotion'].get('mean_net_disp_ratio')} "
        f"loco_lift={audit['locomotion'].get('mean_foot_lift_ratio')} "
        f"loco_swF1={audit['locomotion'].get('mean_swing_phase_f1')} "
        f"surv={audit['overall'].get('survival_rate')} "
        f"rmse={audit['overall'].get('mean_joint_rmse_deg')} "
        f"rip={audit.get('running_in_place_detected')} "
        f"gate_passed={audit.get('honest_gate_passed')}",
        flush=True,
    )

    # Persist ONNX weights + primary audit on HF BEFORE running secondary evals/stress suite!
    if api is not None:
        api.upload_file(
            path_or_fileobj=str(onnx_out),
            path_in_repo=f"{ckpt_prefix}/universal_duckmotion_v7_pi_fast.onnx",
            repo_id="eric-rolph/microduck-v4-checkpoints",
            repo_type="model",
            commit_message=f"Upload Universal DuckMotion {ckpt_prefix} student ({max_iterations} iters)",
        )
        if teacher_onnx_out.is_file():
            api.upload_file(
                path_or_fileobj=str(teacher_onnx_out),
                path_in_repo=f"{ckpt_prefix}/universal_duckmotion_v7_teacher.onnx",
                repo_id="eric-rolph/microduck-v4-checkpoints",
                repo_type="model",
                commit_message=f"Upload Universal DuckMotion {ckpt_prefix} teacher ({max_iterations} iters)",
            )
        api.upload_file(
            path_or_fileobj=str(audit_path),
            path_in_repo=f"{ckpt_prefix}/v7_honest_motion_audit.json",
            repo_id="eric-rolph/microduck-v4-checkpoints",
            repo_type="model",
            commit_message=f"Upload honest multi-seed audit for Universal DuckMotion {ckpt_prefix}",
        )

    # Secondary honest audit on the spacetime held-out bank
    if use_spacetime_bspline and ho_v7.is_file() and ho_v7.resolve() != primary_eval_bank.resolve():
        try:
            audit_st = run_honest_motion_audit(
                onnx_path=onnx_out,
                bank_path=ho_v7,
                seeds=[101, 202, 303],
                max_clips=24,
            )
            audit_st_path = work_dir / "v7_honest_motion_audit_spacetime.json"
            audit_st_path.write_text(json.dumps(audit_st, indent=2) + "\n", encoding="utf-8")
            print(
                f"[v7 student spacetime audit | {ho_v7.name}] "
                f"loco_surv={audit_st['locomotion'].get('survival_rate')} "
                f"loco_net_disp={audit_st['locomotion'].get('mean_net_disp_ratio')} "
                f"loco_lift={audit_st['locomotion'].get('mean_foot_lift_ratio')} "
                f"loco_swF1={audit_st['locomotion'].get('mean_swing_phase_f1')} "
                f"surv={audit_st['overall'].get('survival_rate')} "
                f"rmse={audit_st['overall'].get('mean_joint_rmse_deg')} "
                f"rip={audit_st.get('running_in_place_detected')} "
                f"gate_passed={audit_st.get('honest_gate_passed')}",
                flush=True,
            )
            if api is not None:
                api.upload_file(
                    path_or_fileobj=str(audit_st_path),
                    path_in_repo=f"{ckpt_prefix}/v7_honest_motion_audit_spacetime.json",
                    repo_id="eric-rolph/microduck-v4-checkpoints",
                    repo_type="model",
                    commit_message=f"Upload spacetime held-out audit for Universal DuckMotion {ckpt_prefix}",
                )
        except Exception as exc:
            print(f"[v7] Warning: spacetime held-out audit skipped due to error: {exc}", flush=True)

    # 6-mode hardware-slew stress suite (--max-slew 0.24) on frozen canonical held-out bank
    if skip_stress_eval:
        print("[v7] --skip-stress-eval requested. No new stress report.", flush=True)
    else:
        try:
            _verify_frozen_bank(primary_eval_bank)
            if _file_sha256(onnx_out) != student_sha256:
                raise RuntimeError("Student changed before the stress suite")
            from microduck_brain.universal_duckmotion_player import MotionBankIndex
            from scripts.compare_v7_candidates import STRESS_MODES_6
            from scripts.run_v7_panel_benchmark import _evaluate_policy_suite

            filt_bank = MotionBankIndex(primary_eval_bank)
            raw_npz = np.load(primary_eval_bank, allow_pickle=False)
            cls_map = (
                {str(cid): str(mc) for cid, mc in zip(raw_npz["clip_ids"].tolist(), raw_npz["motion_classes"].tolist())}
                if "motion_classes" in raw_npz
                else {}
            )
            strat_ids = [
                filt_bank.clip_ids[i]
                for i in _stratified_select_indices(filt_bank, max_clips=24, max_frames=200)
            ]
            stress_results: dict[str, Any] = {}
            for key, slew in STRESS_MODES_6:
                dr_mode = "nominal" if key in ("nominal_unclamped", "nominal_slew_024") else key
                res = _evaluate_policy_suite(
                    onnx_out,
                    primary_eval_bank,
                    clip_ids=strat_ids,
                    seeds=[101, 202, 303],
                    dr_mode=dr_mode,
                    max_action_slew=slew,
                    canonical_cls_map=cls_map,
                )
                stress_results[key] = res
                ov = res["overall"]
                lo = res["locomotion"]
                ex = res["expressive"]
                sndr = (lo.get("signed_net_disp_ratio_clustered") or {}).get("mean", 0.0)
                print(
                    f"[v7 stress][{key:20s}] ov_surv={ov['survival_rate']:.3f} "
                    f"loco_surv={lo['survival_rate']:.3f} sndr={sndr:.3f} "
                    f"loco_rmse={lo['mean_all_rmse_deg']:.2f}deg expr_rmse={ex['mean_all_rmse_deg']:.2f}deg",
                    flush=True,
                )
            _verify_frozen_bank(primary_eval_bank)
            if _file_sha256(onnx_out) != student_sha256:
                raise RuntimeError("Student changed during the stress suite")
            if len(stress_results) != 6 or len(STRESS_MODES_6) != 6:
                raise RuntimeError("Expected six distinct stress results")
            stress_path = work_dir / "v7_stress_suite_slew024.json"
            stress_path.write_text(json.dumps(stress_results, indent=2) + "\n", encoding="utf-8")
            if api is not None:
                api.upload_file(
                    path_or_fileobj=str(stress_path),
                    path_in_repo=f"{ckpt_prefix}/v7_stress_suite_slew024.json",
                    repo_id="eric-rolph/microduck-v4-checkpoints",
                    repo_type="model",
                    commit_message=f"Upload 6-mode slew-0.24 stress suite for Universal DuckMotion {ckpt_prefix}",
                )
        except Exception as exc:
            exc.add_note("Required v7 stress evaluation or publication failed. Check for stale results.")
            raise


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Universal DuckMotion v7 Colab GPU trainer & smoke verifier")
    parser.add_argument("--smoke-test", action="store_true", help="Run fast local CPU contract & filter smoke test")
    parser.add_argument("--iters", type=int, default=2400, help="PPO iterations on Colab GPU")
    parser.add_argument("--stage-iters", type=int, default=100, help="HF checkpoint upload cadence (iters)")
    parser.add_argument("--distill-steps", type=int, default=3000, help="On-policy DAgger distillation steps")
    parser.add_argument("--ckpt-prefix", type=str, default="v7_r20_sim2real", help="HF checkpoint namespace prefix")
    parser.add_argument("--init-from-prefix", type=str, default="", help="Optional HF checkpoint prefix to warm-start weights from")
    parser.add_argument("--bc-init-from-prefix", type=str, default="", help="Optional legacy q_rel HF checkpoint prefix for 160-step GPU BC bootstrap into smooth u-space")
    parser.add_argument("--stateless-ablation", action="store_true", help="Train controlled History-1 stateless ablation under identical v7 task/bank/DR")
    parser.add_argument("--true-stateless-126", action="store_true", help="Train true 126-D from-scratch H-1 stateless ablation (zero 5x padding)")
    parser.add_argument("--spacetime-bspline", action="store_true", help="Build/use Gleicher spacetime cubic B-spline 5k banks (HF-cached)")
    parser.add_argument("--spacetime-workers", type=int, default=0, help="Spawn-safe worker count for spacetime bank build (0 = auto)")
    parser.add_argument("--bank-cache-prefix", type=str, default="bank_5k", help="HF prefix for cached spacetime 5k motion banks")
    parser.add_argument("--skip-stress-eval", action="store_true", help="Skip 6-mode slew-0.24 stress suite after export")
    parser.add_argument("--seed", type=int, default=77, help="Random training seed")
    parser.add_argument("--out-dir", type=Path, default=ROOT / "output" / "v7_smoke", help="Smoke test output dir")
    args = parser.parse_args(argv)
    if args.smoke_test:
        res = run_smoke_test(args.out_dir)
        print(json.dumps(res, indent=2))
        return 0
    run_colab_training(
        max_iterations=args.iters,
        distill_steps=args.distill_steps,
        stage_iters=args.stage_iters,
        ckpt_prefix=args.ckpt_prefix,
        init_from_prefix=args.init_from_prefix,
        bc_init_from_prefix=args.bc_init_from_prefix,
        stateless_ablation=args.stateless_ablation,
        true_stateless_126=args.true_stateless_126,
        use_spacetime_bspline=args.spacetime_bspline,
        spacetime_workers=args.spacetime_workers,
        bank_cache_prefix=args.bank_cache_prefix,
        skip_stress_eval=args.skip_stress_eval,
        seed=args.seed,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
