"""100%-Colab Turnkey Runner: Universal DuckMotion v6_pi_fast (`126-D -> 15-D`, 521 KiB Flagship).

Merges v4 (4,859 clips + ±1° backlash + metal-gear XL330 + voltage sag + 0.25 m/s push DR)
and v5 (explicit 2-D foot-contact targets + 10 mm foot-lift tracking + peak-energy weighting),
then distills into ONE 521 KiB `256->256->128` Pi-Fast ONNX policy and publishes results to HF.

Launch via:
    colab upload -s duckmotion-v6 duckmotion_factory/universal_duckmotion_v6_task.py /content/universal_duckmotion_v6_task.py
    colab exec -s duckmotion-v6 -f scripts/colab_universal_duckmotion_v6_pi_fast.py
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
OUT_DIR = Path("/content/universal_duckmotion_v6_out")


def _load_hf_token() -> str | None:
    p = Path("/content/.hf_tok")
    return p.read_text(encoding="utf-8").strip() if p.is_file() else os.environ.get("HF_TOKEN")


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


def write_remote_v6_script(path: Path) -> None:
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
from universal_duckmotion_v6_task import (
    ACTUATED_JOINT_NAMES_15, FAR_HORIZON_STEP, LOOKAHEAD_STEPS_V6,
    make_universal_duckmotion_v6_env_cfg, make_universal_duckmotion_v6_rl_cfg,
    reset_to_motion_bank_rsi_v6,
)

CKPT_REPO = "eric-rolph/microduck-v4-checkpoints"
PUB_REPO = "eric-rolph/microduck-universal-duckmotion"
HF_TOK = os.environ.get("HF_TOKEN")


class _ActorWrap(nn.Module):
    def __init__(self, actor_mod: nn.Module) -> None:
        super().__init__()
        self.obs_norm = getattr(actor_mod, "obs_normalizer", nn.Identity())
        self.mlp = actor_mod.mlp

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.obs_norm(obs))


class _PiFastStudent126(nn.Module):
    def __init__(self, obs_dim: int = 126, act_dim: int = 15, mean: torch.Tensor | None = None, std: torch.Tensor | None = None) -> None:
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
        mod_cpu, torch.zeros((1, 126), dtype=torch.float32), str(out_path),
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
    x = np.zeros((1, 126), dtype=np.float32)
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
    srcs = raw["source_sets"].tolist() if "source_sets" in raw else ["unknown"] * n_clips

    cfg = make_universal_duckmotion_v6_env_cfg(str(ho_bank), play=True)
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
    reset_to_motion_bank_rsi_v6(env, all_ids)
    cmd._refresh_cmd_buf()

    obs = env.observation_manager.compute()["actor"]
    policy = policy_mod.eval().to("cuda:0")
    clip_lens = cmd.clip_lens.cpu().numpy()
    max_steps = int(np.max(clip_lens))

    fell = np.zeros(n_clips, dtype=bool)
    done_mask = np.zeros(n_clips, dtype=bool)
    steps_ok = np.zeros(n_clips, dtype=np.int32)
    err_sum = np.zeros(n_clips, dtype=np.float64)
    m_err_sum = np.zeros(n_clips, dtype=np.float64)
    sim_fz_max = np.zeros(n_clips, dtype=np.float64)
    ref_fz_max = np.zeros(n_clips, dtype=np.float64)

    for step_k in range(max_steps):
        if push_mps > 0.0 and step_k in (35, 95, 160):
            vel = robot.data.root_link_vel_w.clone()
            ang = torch.linspace(0.0, 2.0 * math.pi, n_clips, device="cuda:0") + step_k
            vel[:, 0] += push_mps * torch.cos(ang)
            vel[:, 1] += push_mps * torch.sin(ang)
            robot.write_root_velocity_to_sim(vel, env_ids=all_ids)

        act = policy(obs)
        obs_dict, _, _, _, _ = env.step(act)
        obs = obs_dict["actor"]

        gz = robot.data.projected_gravity_b[:, 2].cpu().numpy()
        q14 = robot.data.joint_pos[:, cmd.act14_jids].cpu().numpy()
        qref = cmd.qpos_bank[cmd.env_frame, 7:21].cpu().numpy()
        qm = robot.data.joint_pos[:, cmd.mouth_jid].cpu().numpy()
        mref = cmd.current_mouth_target().cpu().numpy()
        sim_fz = np.max(robot.data.site_pos_w[:, [cmd.lf_sid, cmd.rf_sid], 2].cpu().numpy(), axis=-1)
        ref_fz = np.max(cmd.foot_z_bank[cmd.env_frame].cpu().numpy(), axis=-1)

        step_err = np.degrees(np.sqrt(np.mean((q14 - qref) ** 2, axis=-1)))
        m_err = np.degrees(np.abs(qm - mref))
        active = ~done_mask
        fell |= active & (gz > -0.34)
        done_mask |= fell | (steps_ok >= (clip_lens - 2))
        still = ~done_mask
        steps_ok += still.astype(np.int32)
        err_sum += np.where(still, step_err, 0.0)
        m_err_sum += np.where(still, m_err, 0.0)
        sim_fz_max = np.maximum(sim_fz_max, np.where(still, sim_fz, 0.0))
        ref_fz_max = np.maximum(ref_fz_max, np.where(still, ref_fz, 0.0))
        if np.all(done_mask):
            break

    env.close()
    completed = ~fell
    rmses = err_sum / np.maximum(steps_ok, 1)
    m_rmses = m_err_sum / np.maximum(steps_ok, 1)
    lift_ratios = sim_fz_max / np.maximum(ref_fz_max, 0.015)

    by_src = {}
    for s in sorted(set(srcs)):
        idx = [i for i, x in enumerate(srcs) if x == s]
        by_src[s] = {
            "evaluated": len(idx),
            "completed": int(np.sum(completed[idx])),
            "pass_rate": round(float(np.mean(completed[idx])), 4),
            "mean_rmse_deg": round(float(np.mean(rmses[idx])), 2),
        }

    return {
        "push_mps": push_mps,
        "evaluated": n_clips,
        "completed": int(np.sum(completed)),
        "pass_rate": round(float(np.mean(completed)), 4),
        "mean_rmse_deg": round(float(np.mean(rmses)), 2),
        "mean_mouth_err_deg": round(float(np.mean(m_rmses)), 2),
        "mean_foot_lift_ratio": round(float(np.mean(lift_ratios)), 3),
        "mean_sim_foot_mm": round(float(np.mean(sim_fz_max) * 1000.0), 1),
        "by_source": by_src,
    }


def distill_student(teacher: nn.Module, train_bank: Path, *, num_envs: int = 1024, rollouts: int = 240, epochs: int = 18) -> nn.Module:
    cfg = make_universal_duckmotion_v6_env_cfg(str(train_bank), play=False)
    cfg.scene.num_envs = num_envs
    cfg.seed = 777
    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    obs = env.reset()[0]["actor"]
    teacher = teacher.eval().to("cuda:0")

    obs_buf, act_buf = [], []
    with torch.inference_mode():
        for _ in range(rollouts):
            a = teacher(obs)
            obs_buf.append(obs.cpu())
            act_buf.append(a.cpu())
            obs_d, _, _, _, _ = env.step(a)
            obs = obs_d["actor"]
    env.close()

    X = torch.cat(obs_buf, dim=0)
    Y = torch.cat(act_buf, dim=0)
    mean, std = X.mean(dim=0), X.std(dim=0).clamp(min=1e-4)
    student = _PiFastStudent126(126, 15, mean, std).to("cuda:0")
    opt = torch.optim.AdamW(student.parameters(), lr=2.5e-3, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)

    n = len(X)
    bs = 4096
    for ep in range(epochs):
        perm = torch.randperm(n)
        loss_acc = 0.0
        steps = 0
        for i in range(0, n, bs):
            idx = perm[i : i + bs]
            bx = X[idx].to("cuda:0")
            by = Y[idx].to("cuda:0")
            pred = student(bx)
            loss = torch.nn.functional.mse_loss(pred, by)
            opt.zero_grad()
            loss.backward()
            opt.step()
            loss_acc += float(loss.item())
            steps += 1
        sched.step()
        if (ep + 1) % 6 == 0 or ep == epochs - 1:
            print(f"[v6-distill] epoch {ep + 1}/{epochs} mse={loss_acc / max(1, steps):.6f}", flush=True)
    return student.eval()


def main() -> None:
    t0 = time.perf_counter()
    out_dir = Path("/content/universal_duckmotion_v6_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    api = HfApi(token=HF_TOK)

    bank_dir = Path("/content/universal_mocap_5k")
    bank_dir.mkdir(parents=True, exist_ok=True)
    train_bank = Path(hf_hub_download(CKPT_REPO, "bank_5k/universal_mocap_5k_train.npz", local_dir=str(bank_dir), token=HF_TOK))
    ho_bank = Path(hf_hub_download(CKPT_REPO, "bank_5k/universal_mocap_5k_held_out.npz", local_dir=str(bank_dir), token=HF_TOK))

    cfg = make_universal_duckmotion_v6_env_cfg(str(train_bank), play=False)
    num_envs = int(os.environ.get("V6_NUM_ENVS", "4096"))
    total_iters = int(os.environ.get("V6_ITERATIONS", "2400"))
    stage_iters = 600
    cfg.scene.num_envs = num_envs

    env = ManagerBasedRlEnv(cfg=cfg, device="cuda:0")
    default_q15 = env.scene["robot"].data.default_joint_pos[0, :15].cpu().numpy().tolist()
    vec_env = RslRlVecEnvWrapper(env, clip_actions=10.0)

    rl_cfg = make_universal_duckmotion_v6_rl_cfg()
    rl_cfg.max_iterations = total_iters
    log_dir = Path("/content/v6_logs")
    log_dir.mkdir(parents=True, exist_ok=True)
    runner = OnPolicyRunner(vec_env, asdict(rl_cfg), log_dir=str(log_dir), device="cuda:0")

    done_iters = 0
    try:
        ckpt_local = hf_hub_download(CKPT_REPO, "v6_pi_fast/model_latest.pt", token=HF_TOK)
        runner.load(ckpt_local)
        done_iters = int(runner.current_learning_iteration)
        print(f"[v6] Resumed from HF checkpoint iter={done_iters}", flush=True)
    except Exception:
        print("[v6] Starting fresh 126-D -> 15-D v6 training on 4,859 clips!", flush=True)

    while done_iters < total_iters:
        chunk = min(stage_iters, total_iters - done_iters)
        runner.learn(num_learning_iterations=chunk, init_at_random_ep_len=True)
        done_iters += chunk
        ckpt_path = log_dir / f"model_{done_iters}.pt"
        runner.save(str(ckpt_path))
        if HF_TOK:
            api.upload_file(
                path_or_fileobj=str(ckpt_path),
                path_in_repo="v6_pi_fast/model_latest.pt",
                repo_id=CKPT_REPO,
                repo_type="model",
                commit_message=f"v6 checkpoint iter {done_iters}",
            )

    teacher = _ActorWrap(runner.alg.policy.actor).eval().cpu()
    vec_env.close()

    meta_common = {
        "schema": "universal-duckmotion-v6-contact-backlash",
        "obs_dim": "126",
        "action_dim": "15",
        "action_scale": "1.0",
        "lookahead_steps": ",".join(str(x) for x in LOOKAHEAD_STEPS_V6),
        "far_horizon_step": str(FAR_HORIZON_STEP),
        "has_contact_target": "1",
        "joint_names": ",".join(ACTUATED_JOINT_NAMES_15),
        "default_joint_pos": ",".join(f"{x:.6f}" for x in default_q15),
    }

    teacher_onnx = out_dir / "universal_duckmotion_v6_teacher.onnx"
    export_onnx(teacher, teacher_onnx, {**meta_common, "arch": "1024-768-512"})

    student = distill_student(teacher, train_bank)
    student_onnx = out_dir / "universal_duckmotion_v6_pi_fast.onnx"
    export_onnx(student, student_onnx, {**meta_common, "arch": "256-256-128-pi-fast"})

    summary = {
        "gpu": torch.cuda.get_device_name(0),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "iterations": total_iters,
        "num_envs": num_envs,
        "teacher_1024_768_512": {
            "zero_shot_85_clean_backlash": eval_policy_on_ho_gpu(teacher, ho_bank, push_mps=0.0),
            "zero_shot_85_push_0p25mps_backlash": eval_policy_on_ho_gpu(teacher, ho_bank, push_mps=0.25),
            "cpu_latency_1thread": benchmark_cpu_latency(teacher_onnx),
        },
        "pi_fast_student_256_256_128": {
            "zero_shot_85_clean_backlash": eval_policy_on_ho_gpu(student, ho_bank, push_mps=0.0),
            "zero_shot_85_push_0p25mps_backlash": eval_policy_on_ho_gpu(student, ho_bank, push_mps=0.25),
            "cpu_latency_1thread": benchmark_cpu_latency(student_onnx),
        },
    }
    sum_path = out_dir / "v6_pi_fast_summary.json"
    sum_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)

    if HF_TOK:
        for local_p, rel in (
            (student_onnx, "v6_pi_fast/universal_duckmotion_v6_pi_fast.onnx"),
            (teacher_onnx, "v6_pi_fast/universal_duckmotion_v6_teacher.onnx"),
            (sum_path, "v6_pi_fast/v6_pi_fast_summary.json"),
        ):
            api.upload_file(path_or_fileobj=str(local_p), path_in_repo=rel, repo_id=PUB_REPO, repo_type="model")
            print(f"[v6] Published -> {PUB_REPO}/{rel}", flush=True)


if __name__ == "__main__":
    main()
'''
    path.write_text(code.lstrip(), encoding="utf-8")


def main() -> int:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run("nvidia-smi")
    run("which uv || curl -LsSf https://astral.sh/uv/install.sh | sh")
    if not WORK.exists():
        run(f"git clone --depth 1 https://github.com/pollen-robotics/microduck_rl.git {WORK}")
    run("uv sync --frozen || uv sync", cwd=WORK)
    run("uv pip install -q onnx onnxruntime onnxscript huggingface_hub", cwd=WORK)

    remote_py = Path("/content/run_v6_remote.py")
    write_remote_v6_script(remote_py)
    run(f"uv run python {remote_py}", cwd=WORK)

    zip_path = Path("/content/universal_duckmotion_v6_pi_fast_results.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT_DIR.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(OUT_DIR))
    print(f"\nBundled results -> {zip_path} ({zip_path.stat().st_size / 1e6:.2f} MB)", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
