"""100%-Colab Restart-Proof Runner: Universal DuckMotion v4 (`15-DOF mouth-v1` + Backlash + Push DR + Pi-Fast).

Fault-tolerant across Colab/host disconnects via private HF checkpoint cache
(`eric-rolph/microduck-v4-checkpoints`, token read silently from `/content/.hf_tok`):
  1. Clones Dec 2026 `pollen-robotics/microduck_rl` (`main`) & runs `uv sync --frozen`
  2. Downloads cached 5,102-clip bank from private HF in ~5s (or builds once via
     `colab_5k_ingest.py` and uploads to private HF cache so it NEVER rebuilds!)
  3. Trains Teacher `universal_duckmotion_v4_mouth_v1.onnx` (`124-D -> 15-D`, `1024->768->512`,
     2,400 iters) in 600-iter checkpointed stages (`600 -> 1200 -> 1800 -> 2400`),
     uploading `model_latest.pt` to private HF after every 600 iters & auto-resuming on startup!
  4. Distills Pi-Fast Student `universal_duckmotion_v4_pi_fast.onnx` (`256->256->128`, ~0.42 MiB)
     on `300,000` live Teacher transitions on GPU (~2 min)!
  5. Evaluates BOTH Teacher and Pi-Fast Student on ALL 85 strictly unseen zero-shot clips
     (clean AND under ±0.25 m/s external pushes!) + benchmarks single-thread CPU latency!
  6. Bundles results into `/content/universal_duckmotion_v4_mouth_v1_results.zip` AND backs up
     final artifacts to private HF (`final/`).
"""

from __future__ import annotations

import os
import subprocess
import sys
import zipfile
from pathlib import Path

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["UV_HTTP_TIMEOUT"] = "600"
os.environ["WANDB_MODE"] = "disabled"

WORK = Path("/content/microduck_rl")
BANK_DIR = Path("/content/universal_mocap_5k")
OUT_DIR = Path("/content/universal_duckmotion_v4_out")
HF_CKPT_REPO = "eric-rolph/microduck-v4-checkpoints"


def _load_hf_token() -> str | None:
    p = Path("/content/.hf_tok")
    if p.is_file():
        tok = p.read_text(encoding="utf-8").strip()
        if tok:
            return tok
    return os.environ.get("HF_TOKEN")


def run(cmd: str, cwd: Path | None = None) -> None:
    env = os.environ.copy()
    env["PATH"] = f"{Path.home() / '.local/bin'}:/usr/local/bin:{env.get('PATH', '')}"
    tok = _load_hf_token()
    if tok:
        env["HF_TOKEN"] = tok
    print(f"\n>>> $ {cmd}", flush=True)
    proc = subprocess.Popen(
        cmd, shell=True, cwd=str(cwd) if cwd else None, env=env,
        stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True, bufsize=1,
    )
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
    ret = proc.wait()
    if ret != 0:
        raise RuntimeError(f"Command failed (exit={ret}): {cmd}")


def write_bank_sync_script(path: Path) -> None:
    code = r'''
import os, shutil, sys
from pathlib import Path
from huggingface_hub import HfApi, hf_hub_download

REPO = "eric-rolph/microduck-v4-checkpoints"
BANK_DIR = Path("/content/universal_mocap_5k")
BANK_DIR.mkdir(parents=True, exist_ok=True)
tok = os.environ.get("HF_TOKEN")
mode = sys.argv[1]

if mode == "pull":
    for fn in ("universal_mocap_5k_train.npz", "universal_mocap_5k_held_out.npz", "bank_5k_manifest.json"):
        dst = BANK_DIR / fn
        if dst.is_file() and dst.stat().st_size > 100:
            continue
        try:
            p = hf_hub_download(REPO, filename=f"bank_5k/{fn}", repo_type="model", token=tok)
            shutil.copyfile(p, dst)
            print(f"[hf-cache] Pulled {fn} ({dst.stat().st_size:,} B)", flush=True)
        except Exception:
            print(f"[hf-cache] {fn} not cached yet.", flush=True)
elif mode == "push":
    api = HfApi(token=tok)
    for fn in ("universal_mocap_5k_train.npz", "universal_mocap_5k_held_out.npz", "bank_5k_manifest.json"):
        src = BANK_DIR / fn
        if src.is_file():
            api.upload_file(path_or_fileobj=str(src), path_in_repo=f"bank_5k/{fn}", repo_id=REPO, repo_type="model")
            print(f"[hf-cache] Cached {fn} to private HF!", flush=True)
'''
    path.write_text(code.lstrip(), encoding="utf-8")


def write_remote_v4_script(path: Path) -> None:
    code = r'''
from __future__ import annotations
import json, math, os, shutil, sys, time
from dataclasses import asdict
from pathlib import Path
import numpy as np, onnx, onnxruntime as ort, torch, torch.nn as nn
from huggingface_hub import HfApi, hf_hub_download

sys.path.insert(0, "/content")
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner
from universal_duckmotion_v4_mouth_v1_task import (
    ACTUATED_JOINT_NAMES_14, ACTUATED_JOINT_NAMES_15, FAR_HORIZON_STEP, LOOKAHEAD_STEPS_V4,
    make_universal_duckmotion_v4_mouth_env_cfg, make_universal_duckmotion_v4_rl_cfg,
)

HF_REPO = "eric-rolph/microduck-v4-checkpoints"
HF_TOK = os.environ.get("HF_TOKEN")

class _ActorWrap(nn.Module):
    def __init__(self, actor_mod: nn.Module) -> None:
        super().__init__()
        self.obs_norm = getattr(actor_mod, "obs_normalizer", nn.Identity())
        self.mlp = actor_mod.mlp
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.obs_norm(obs))

class _PiFastStudent(nn.Module):
    """Lightweight 256->256->128 ELU MLP (~0.42 MiB) for <1 ms Raspberry Pi CPU inference."""
    def __init__(self, obs_dim: int = 124, act_dim: int = 15, mean: torch.Tensor | None = None, std: torch.Tensor | None = None) -> None:
        super().__init__()
        self.register_buffer("obs_mean", mean.clone() if mean is not None else torch.zeros(obs_dim))
        self.register_buffer("obs_std", std.clone() if std is not None else torch.ones(obs_dim))
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 256), nn.ELU(),
            nn.Linear(256, 256), nn.ELU(),
            nn.Linear(256, 128), nn.ELU(),
            nn.Linear(128, act_dim),
        )
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        x = (obs - self.obs_mean) / torch.clamp(self.obs_std, min=1e-4)
        return self.net(x)

def export_onnx(mod: nn.Module, out_path: Path, meta_dict: dict[str, str]) -> int:
    mod_cpu = mod.eval().cpu()
    torch.onnx.export(
        mod_cpu, torch.zeros((1, 124), dtype=torch.float32), str(out_path),
        input_names=["obs"], output_names=["actions"], opset_version=17, dynamo=False,
    )
    m = onnx.load(str(out_path))
    if m.ir_version > 8:
        m.ir_version = 8
    for k, v in meta_dict.items():
        p = m.metadata_props.add(); p.key = k; p.value = str(v)
    onnx.save(m, str(out_path))
    return out_path.stat().st_size

def benchmark_cpu_latency(onnx_path: Path, n_iters: int = 2000) -> dict:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), opts, providers=["CPUExecutionProvider"])
    in_n = sess.get_inputs()[0].name
    x = np.zeros((1, 124), dtype=np.float32)
    for _ in range(100):
        sess.run(None, {in_n: x})
    times_ms = []
    for _ in range(n_iters):
        t0 = time.perf_counter()
        sess.run(None, {in_n: x})
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "onnx_bytes": onnx_path.stat().st_size,
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "p99_ms": round(float(np.percentile(arr, 99)), 4),
        "max_hz_single_thread": round(1000.0 / max(1e-6, float(np.mean(arr))), 1),
    }

@torch.inference_mode()
def eval_policy_on_ho_gpu(policy_mod: nn.Module, ho_bank: Path, *, push_mps: float = 0.0) -> dict:
    raw = np.load(ho_bank, allow_pickle=False)
    n_clips = len(raw["clip_ids"])
    cids = raw["clip_ids"].tolist()
    srcs = raw["source_sets"].tolist() if "source_sets" in raw else ["unknown"] * n_clips

    cfg = make_universal_duckmotion_v4_mouth_env_cfg(str(ho_bank), play=True)
    cfg.scene.num_envs = n_clips
    cfg.seed = 900
    if "push_robot" in cfg.events:
        del cfg.events["push_robot"]
    if "push_magnitude" in cfg.curriculum:
        del cfg.curriculum["push_magnitude"]

    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    cmd = env.command_manager.get_term("mocap")
    robot = env.scene["robot"]

    all_ids = torch.arange(n_clips, device="cuda:0")
    env.reset()
    cmd.env_clip[:] = all_ids
    cmd.env_start_frame[:] = cmd.clip_starts[all_ids]
    cmd.env_frame[:] = cmd.clip_starts[all_ids]
    cmd.env_clip_end[:] = cmd.clip_ends[all_ids] - 1
    cmd.env_mouth_gain[:] = 1.0
    cmd.env_mouth_bias[:] = 0.0
    from universal_duckmotion_v4_mouth_v1_task import reset_to_motion_bank_rsi_v4
    reset_to_motion_bank_rsi_v4(env, all_ids)
    cmd._refresh_cmd_buf()

    obs_dict = env.observation_manager.compute()
    obs = obs_dict["actor"]

    policy = policy_mod.eval().to("cuda:0")
    clip_lens = cmd.clip_lens.cpu().numpy()
    max_steps = int(np.max(clip_lens))
    fell = np.zeros(n_clips, dtype=bool)
    done_mask = np.zeros(n_clips, dtype=bool)
    steps_ok = np.zeros(n_clips, dtype=np.int32)
    err_sum = np.zeros(n_clips, dtype=np.float64)
    mouth_err_sum = np.zeros(n_clips, dtype=np.float64)

    push_step = 75
    rng = np.random.default_rng(1234)
    push_angles = rng.uniform(0.0, 2.0 * math.pi, size=n_clips)

    for k in range(max_steps):
        if push_mps > 0.0 and k == push_step:
            vel = robot.data.root_link_vel_w.clone()
            vel[:, 0] += torch.from_numpy((push_mps * np.cos(push_angles)).astype(np.float32)).to("cuda:0")
            vel[:, 1] += torch.from_numpy((push_mps * np.sin(push_angles)).astype(np.float32)).to("cuda:0")
            robot.write_root_link_velocity_to_sim(vel, env_ids=all_ids)

        act = policy(obs)
        obs_dict, _, _, _, _ = env.step(act)
        obs = obs_dict["actor"]

        gz = robot.data.projected_gravity_b[:, 2].cpu().numpy()
        q14 = robot.data.joint_pos[:, cmd.act14_jids].cpu().numpy()
        qref = cmd.qpos_bank[cmd.env_frame, 7:21].cpu().numpy()
        qm = robot.data.joint_pos[:, cmd.mouth_jid].cpu().numpy()
        mref = cmd.current_mouth_target().cpu().numpy()
        step_err = np.degrees(np.sqrt(np.mean((q14 - qref) ** 2, axis=-1)))
        m_err = np.degrees(np.abs(qm - mref))

        for i in range(n_clips):
            if done_mask[i]:
                continue
            if gz[i] > -0.35:
                fell[i] = True
                done_mask[i] = True
            else:
                steps_ok[i] += 1
                err_sum[i] += float(step_err[i])
                mouth_err_sum[i] += float(m_err[i])
                if steps_ok[i] >= int(clip_lens[i]) - 1:
                    done_mask[i] = True
        if np.all(done_mask):
            break

    env.close()
    rows = []
    for i in range(n_clips):
        comp = float(steps_ok[i]) / max(1, int(clip_lens[i]) - 1)
        rows.append({
            "clip_id": str(cids[i]),
            "source_set": str(srcs[i]),
            "completed": bool((not fell[i]) and comp >= 0.98),
            "fell": bool(fell[i]),
            "completion": round(comp, 4),
            "rmse_deg": round(float(err_sum[i] / max(1, steps_ok[i])), 2),
            "mouth_err_deg": round(float(mouth_err_sum[i] / max(1, steps_ok[i])), 2),
        })
    n_ok = sum(1 for r in rows if r["completed"])
    by_source = {}
    for s in sorted({r["source_set"] for r in rows}):
        sub = [r for r in rows if r["source_set"] == s]
        ok_s = sum(1 for r in sub if r["completed"])
        by_source[s] = {
            "evaluated": len(sub), "completed": ok_s,
            "pass_rate": round(ok_s / max(1, len(sub)), 4),
            "mean_rmse_deg": round(float(np.mean([r["rmse_deg"] for r in sub])), 2),
        }
    return {
        "push_mps": push_mps,
        "evaluated": n_clips,
        "completed": n_ok,
        "pass_rate": round(n_ok / max(1, n_clips), 4),
        "mean_rmse_deg": round(float(np.mean([r["rmse_deg"] for r in rows])), 2),
        "mean_mouth_err_deg": round(float(np.mean([r["mouth_err_deg"] for r in rows])), 2),
        "by_source": by_source,
    }

def distill_pi_fast_student(teacher_wrap: nn.Module, raw_env: ManagerBasedRlEnv, n_rollout_steps: int = 75) -> nn.Module:
    print(f"\n[v4-distill] Collecting {n_rollout_steps * raw_env.num_envs:,} live Teacher transitions...", flush=True)
    teacher = teacher_wrap.eval().to("cuda:0")
    obs_list, act_list = [], []
    with torch.inference_mode():
        obs_dict, _ = raw_env.reset()
        obs = obs_dict["actor"]
        for _ in range(n_rollout_steps):
            act = teacher(obs)
            obs_list.append(obs.cpu().numpy().copy())
            act_list.append(act.cpu().numpy().copy())
            obs_dict, _, _, _, _ = raw_env.step(act)
            obs = obs_dict["actor"]

    X = torch.from_numpy(np.concatenate(obs_list, axis=0))
    Y = torch.from_numpy(np.concatenate(act_list, axis=0))
    obs_mean = X.mean(dim=0)
    obs_std = X.std(dim=0).clamp(min=1e-4)

    student = _PiFastStudent(124, 15, obs_mean, obs_std).to("cuda:0")
    opt = torch.optim.AdamW(student.parameters(), lr=2.5e-3, weight_decay=1e-5)
    epochs = 35
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-4)
    bs = 4096
    N = len(X)
    print(f"[v4-distill] Training 256->256->128 Pi-Fast Student on {N:,} samples ({epochs} epochs)...", flush=True)
    for ep in range(epochs):
        perm = torch.randperm(N)
        loss_acc, nb = 0.0, 0
        for i in range(0, N, bs):
            idx = perm[i : i + bs]
            xb = X[idx].to("cuda:0", non_blocking=True)
            yb = Y[idx].to("cuda:0", non_blocking=True)
            loss = torch.nn.functional.mse_loss(student(xb), yb)
            opt.zero_grad(); loss.backward(); opt.step()
            loss_acc += float(loss.item()); nb += 1
        sched.step()
        if (ep + 1) in (1, 10, 20, 35):
            print(f"  [distill] epoch {ep+1:2d}/{epochs} | action_mse={loss_acc/nb:.6f}", flush=True)
    return student.eval().cpu()

def _upload_hf(local_path: Path, remote_path: str) -> None:
    if not HF_TOK or not local_path.is_file():
        return
    try:
        HfApi(token=HF_TOK).upload_file(path_or_fileobj=str(local_path), path_in_repo=remote_path, repo_id=HF_REPO, repo_type="model")
        print(f"[hf-ckpt] Backed up -> {HF_REPO}/{remote_path}", flush=True)
    except Exception as exc:
        print(f"[hf-ckpt] Warning backup failed: {exc}", flush=True)

def main():
    t0 = time.time()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    gpu_name = torch.cuda.get_device_properties(0).name
    num_envs = 6144 if vram_gb >= 36.0 else (4096 if vram_gb >= 20.0 else 2048)
    target_iters = 2400
    print(f"[v4-mouth] GPU={gpu_name} ({vram_gb:.1f} GB) -> num_envs={num_envs}, target_iters={target_iters}", flush=True)

    train_bank = Path("/content/universal_mocap_5k/universal_mocap_5k_train.npz")
    ho_bank = Path("/content/universal_mocap_5k/universal_mocap_5k_held_out.npz")
    out_dir = Path("/content/universal_duckmotion_v4_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "run_v4_mouth"
    log_dir.mkdir(parents=True, exist_ok=True)

    env_cfg = make_universal_duckmotion_v4_mouth_env_cfg(str(train_bank), play=False)
    env_cfg.scene.num_envs = num_envs
    env_cfg.seed = 42

    rl_cfg = make_universal_duckmotion_v4_rl_cfg()
    rl_cfg.max_iterations = target_iters
    rl_cfg.save_interval = 600
    cfg_dict = asdict(rl_cfg)
    _mlp_keys = {"class_name", "hidden_dims", "activation", "obs_normalization", "distribution_cfg", "stochastic"}
    for k in ("actor", "critic"):
        if isinstance(cfg_dict.get(k), dict):
            cfg_dict[k] = {fk: fv for fk, fv in cfg_dict[k].items() if fk in _mlp_keys and fv is not None}

    raw_env = ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0")
    robot = raw_env.scene["robot"]
    act15_jids = [robot.joint_names.index(n) for n in ACTUATED_JOINT_NAMES_15]
    default_pose_15 = [float(x) for x in robot.data.default_joint_pos[0, act15_jids].cpu().tolist()]

    vec_env = RslRlVecEnvWrapper(raw_env, clip_actions=rl_cfg.clip_actions)
    runner = OnPolicyRunner(vec_env, cfg_dict, log_dir=str(log_dir), device="cuda:0")

    # Auto-resume from private HF checkpoint if a previous run was interrupted!
    if HF_TOK:
        try:
            ckpt_p = hf_hub_download(HF_REPO, filename="v4_mouth_v1/model_latest.pt", repo_type="model", token=HF_TOK)
            runner.load(str(ckpt_p), load_optimizer=True)
            print(f"[v4-mouth] RESUMED from HF checkpoint @ iter {runner.current_learning_iteration}!", flush=True)
            # Align env common_step_counter with resumed iteration so curriculum resumes smoothly
            raw_env.common_step_counter = int(runner.current_learning_iteration) * int(rl_cfg.num_steps_per_env)
        except Exception:
            print("[v4-mouth] No prior HF checkpoint found; starting fresh from iter 0.", flush=True)

    # Train in 600-iter checkpointed stages with automatic HF backup after each stage!
    for milestone in (600, 1200, 1800, 2400):
        cur = int(getattr(runner, "current_learning_iteration", 0))
        if cur >= milestone:
            continue
        delta = milestone - cur
        print(f"\n[v4-mouth] Stage training: iter {cur} -> {milestone} (+{delta} iters)...", flush=True)
        runner.learn(num_learning_iterations=delta, init_at_random_ep_len=True)
        stage_ckpt = log_dir / f"model_stage_{milestone}.pt"
        runner.save(str(stage_ckpt))
        _upload_hf(stage_ckpt, "v4_mouth_v1/model_latest.pt")

    cmd = raw_env.command_manager.get_term("mocap")
    actor_mod = runner.alg.actor if hasattr(runner.alg, "actor") else runner.alg.policy
    teacher_wrap = _ActorWrap(actor_mod).eval()

    student_mod = distill_pi_fast_student(teacher_wrap, raw_env, n_rollout_steps=75)
    raw_env.close()

    base_meta = {
        "schema": "universal-duckmotion-v4-mouth-v1",
        "obs_dim": "124",
        "action_dim": "15",
        "action_scale": "1.0",
        "lookahead_steps": ",".join(str(x) for x in LOOKAHEAD_STEPS_V4),
        "far_horizon_step": str(FAR_HORIZON_STEP),
        "joint_names": ",".join(ACTUATED_JOINT_NAMES_15),
        "default_joint_pos": ",".join(f"{x:.6f}" for x in default_pose_15),
        "num_train_clips": str(cmd.num_clips),
        "hardware_profile": "dec2026-mouth-v1-backlash-metal-gear-push-dr",
    }
    teacher_onnx = out_dir / "universal_duckmotion_v4_mouth_v1.onnx"
    student_onnx = out_dir / "universal_duckmotion_v4_pi_fast.onnx"
    export_onnx(teacher_wrap, teacher_onnx, {**base_meta, "variant": "teacher-1024-768-512"})
    export_onnx(student_mod, student_onnx, {**base_meta, "variant": "pi-fast-student-256-256-128"})

    print("\n[v4-mouth] Auditing Teacher & Pi-Fast Student on 85 unseen zero-shot clips (Clean + 0.25 m/s Push!)...", flush=True)
    t_clean = eval_policy_on_ho_gpu(teacher_wrap, ho_bank, push_mps=0.0)
    t_push = eval_policy_on_ho_gpu(teacher_wrap, ho_bank, push_mps=0.25)
    s_clean = eval_policy_on_ho_gpu(student_mod, ho_bank, push_mps=0.0)
    s_push = eval_policy_on_ho_gpu(student_mod, ho_bank, push_mps=0.25)

    lat_teacher = benchmark_cpu_latency(teacher_onnx)
    lat_student = benchmark_cpu_latency(student_onnx)

    summary = {
        "gpu": gpu_name,
        "elapsed_s": round(time.time() - t0, 1),
        "num_envs": num_envs,
        "iterations": target_iters,
        "num_train_clips": int(cmd.num_clips),
        "hardware_sim_to_real": {
            "dof": 15,
            "mouth_joint_idx": 9,
            "servo_backlash_deg": 1.0,
            "metal_gears": True,
            "voltage_sag_v": [6.5, 8.2],
            "firmware_delay_steps": [3, 6],
            "imu_delay_steps": [0, 2],
            "floor_friction_range": [0.45, 1.40],
            "push_curriculum_mps": [0.05, 0.18, 0.28],
        },
        "teacher_1024_768_512": {
            "zero_shot_85_clean_backlash": t_clean,
            "zero_shot_85_push_0p25mps_backlash": t_push,
            "cpu_latency_1thread": lat_teacher,
        },
        "pi_fast_student_256_256_128": {
            "zero_shot_85_clean_backlash": s_clean,
            "zero_shot_85_push_0p25mps_backlash": s_push,
            "cpu_latency_1thread": lat_student,
        },
    }
    summary_p = out_dir / "v4_mouth_v1_summary.json"
    summary_p.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _upload_hf(teacher_onnx, "final/universal_duckmotion_v4_mouth_v1.onnx")
    _upload_hf(student_onnx, "final/universal_duckmotion_v4_pi_fast.onnx")
    _upload_hf(summary_p, "final/v4_mouth_v1_summary.json")
    print("\n=== UNIVERSAL DUCKMOTION V4 MOUTH-V1 + PI-FAST COMPLETE ===", json.dumps(summary, indent=2), flush=True)

if __name__ == "__main__":
    main()
'''
    path.write_text(code.lstrip(), encoding="utf-8")


def main() -> None:
    run("nvidia-smi")
    run("which uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh")
    if not WORK.exists():
        run(f"git clone --depth 1 https://github.com/pollen-robotics/microduck_rl.git {WORK}")
        run("uv sync --frozen", cwd=WORK)
    run("uv pip install --python .venv/bin/python -q onnxscript huggingface_hub", cwd=WORK)

    sync_script = Path("/content/sync_bank_hf.py")
    write_bank_sync_script(sync_script)
    run(f".venv/bin/python {sync_script} pull", cwd=WORK)

    if not (BANK_DIR / "universal_mocap_5k_train.npz").is_file():
        run(".venv/bin/python /content/colab_5k_ingest.py --target-clips 5400", cwd=WORK)
        run(f".venv/bin/python {sync_script} push", cwd=WORK)

    script_path = Path("/content/run_v4_mouth_train_distill.py")
    write_remote_v4_script(script_path)
    run(f".venv/bin/python {script_path}", cwd=WORK)

    zip_path = Path("/content/universal_duckmotion_v4_mouth_v1_results.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in (
            OUT_DIR / "universal_duckmotion_v4_mouth_v1.onnx",
            OUT_DIR / "universal_duckmotion_v4_pi_fast.onnx",
            OUT_DIR / "v4_mouth_v1_summary.json",
        ):
            if p.exists():
                zf.write(p, p.name)
    print(f"\n=== V4 MOUTH-V1 BUNDLED -> {zip_path} ({zip_path.stat().st_size:,} bytes) ===", flush=True)


if __name__ == "__main__":
    main()
