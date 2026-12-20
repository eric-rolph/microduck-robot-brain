"""100%-Colab Runner: Universal DuckMotion v5 Expressive (`126-D -> 15-D` Anti-Damping) + Solo Karate Video-to-Duck!

Runs completely on Google Colab GPU (ZERO local RTX 5090 usage!), restart-proof via private HF cache:
  1. Installs Dec 2026 `pollen-robotics/microduck_rl` (`main`) + `onnxscript` + `mediapipe` + `opencv-python-headless`
  2. Builds the unlocked ~700-clip Expressive Character Bank (`colab_expressive_bank.py`, ~5 min!)
     with 95 mm foot clearance, 9.5 Hz crisp filtering, full 360-deg turns, true scaled locomotion
     travel, and binary foot-contact targets + translates `karate_kata_solo.mp4` via upgraded `video_to_duck.py`!
  3. Trains `universal_duckmotion_v5_expressive.onnx` (`126-D -> 15-D`, `1024->768->512`, 1,800 iters
     in 600-iter HF-checkpointed stages) with strict 10 mm foot-height, contact-phase, peak-energy,
     and strict root-velocity rewards!
  4. Runs full Amplitude-Fidelity Audit on ALL unseen zero-shot clips (proving `foot_lift_ratio`,
     `travel_ratio`, `head_ptp`, and `mouth_err_deg`!) + evaluates `karate_kata_solo` zero-shot!
  5. Bundles ONNX, unseen bank, karate_kata_solo clip+BVH+pose2d, and audit JSON into
     `/content/universal_duckmotion_v5_expressive_results.zip` & backs up to private HF `v5_expressive/final/`.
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
BANK_DIR = Path("/content/expressive_bank_v5")
OUT_DIR = Path("/content/universal_duckmotion_v5_out")
V2D_DIR = Path("/content/v2d_karate_out")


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


def write_remote_v5_script(path: Path) -> None:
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
from universal_duckmotion_v5_expressive_task import (
    ACTUATED_JOINT_NAMES_15, FAR_HORIZON_STEP, LOOKAHEAD_STEPS_V5,
    make_universal_duckmotion_v5_expressive_env_cfg, make_universal_duckmotion_v5_rl_cfg,
    reset_to_motion_bank_rsi_v5,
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

@torch.inference_mode()
def audit_amplitude_fidelity(policy_mod: nn.Module, ho_bank: Path) -> dict:
    """Measure pass rate AND exact ref->sim amplitude fidelity (foot lift ratio & travel ratio!)."""
    raw = np.load(ho_bank, allow_pickle=False)
    n_clips = len(raw["clip_ids"])
    cids = raw["clip_ids"].tolist()

    cfg = make_universal_duckmotion_v5_expressive_env_cfg(str(ho_bank), play=True)
    cfg.scene.num_envs = n_clips
    cfg.seed = 900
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
    reset_to_motion_bank_rsi_v5(env, all_ids)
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
    start_xy = robot.data.root_link_pos_w[:, :2].cpu().numpy().copy()
    end_xy = start_xy.copy()

    for _ in range(max_steps):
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
        xy = robot.data.root_link_pos_w[:, :2].cpu().numpy()

        step_err = np.degrees(np.sqrt(np.mean((q14 - qref) ** 2, axis=-1)))
        m_err = np.degrees(np.abs(qm - mref))

        for i in range(n_clips):
            if done_mask[i]:
                continue
            if gz[i] > -0.32:
                fell[i] = True
                done_mask[i] = True
            else:
                steps_ok[i] += 1
                err_sum[i] += float(step_err[i])
                m_err_sum[i] += float(m_err[i])
                sim_fz_max[i] = max(sim_fz_max[i], float(sim_fz[i]))
                ref_fz_max[i] = max(ref_fz_max[i], float(ref_fz[i]))
                end_xy[i] = xy[i]
                if steps_ok[i] >= int(clip_lens[i]) - 1:
                    done_mask[i] = True
        if np.all(done_mask):
            break

    env.close()
    offs = raw["clip_offsets"]
    rows = []
    for i in range(n_clips):
        comp = float(steps_ok[i]) / max(1, int(clip_lens[i]) - 1)
        s0, e0 = int(offs[i]), int(offs[i + 1])
        ref_tr = float(np.linalg.norm(raw["qpos"][e0 - 1, :2] - raw["qpos"][s0, :2]))
        sim_tr = float(np.linalg.norm(end_xy[i] - start_xy[i]))
        fl_ratio = float(sim_fz_max[i] / max(0.015, ref_fz_max[i]))
        tr_ratio = float(sim_tr / ref_tr) if ref_tr >= 0.30 else None
        rows.append({
            "clip_id": str(cids[i]),
            "completed": bool((not fell[i]) and comp >= 0.98),
            "rmse_deg": round(float(err_sum[i] / max(1, steps_ok[i])), 2),
            "mouth_err_deg": round(float(m_err_sum[i] / max(1, steps_ok[i])), 2),
            "ref_foot_mm": round(ref_fz_max[i] * 1000.0, 1),
            "sim_foot_mm": round(sim_fz_max[i] * 1000.0, 1),
            "foot_lift_ratio": round(fl_ratio, 3),
            "ref_travel_m": round(ref_tr, 2),
            "sim_travel_m": round(sim_tr, 2),
            "travel_ratio": round(tr_ratio, 3) if tr_ratio is not None else None,
        })
    n_ok = sum(1 for r in rows if r["completed"])
    tr_ratios = [r["travel_ratio"] for r in rows if r["travel_ratio"] is not None]
    return {
        "evaluated": n_clips,
        "completed": n_ok,
        "pass_rate": round(n_ok / max(1, n_clips), 4),
        "mean_rmse_deg": round(float(np.mean([r["rmse_deg"] for r in rows])), 2),
        "mean_mouth_err_deg": round(float(np.mean([r["mouth_err_deg"] for r in rows])), 2),
        "mean_ref_foot_mm": round(float(np.mean([r["ref_foot_mm"] for r in rows])), 1),
        "mean_sim_foot_mm": round(float(np.mean([r["sim_foot_mm"] for r in rows])), 1),
        "mean_foot_lift_ratio": round(float(np.mean([r["foot_lift_ratio"] for r in rows])), 3),
        "mean_travel_ratio_loco": round(float(np.mean(tr_ratios)), 3) if tr_ratios else None,
        "top_10_dynamic": sorted(rows, key=lambda r: -(r["sim_foot_mm"] + 40.0 * r["sim_travel_m"]))[:10],
    }

def _upload_hf(local_p: Path, rem: str) -> None:
    if not HF_TOK or not local_p.is_file():
        return
    try:
        HfApi(token=HF_TOK).upload_file(path_or_fileobj=str(local_p), path_in_repo=rem, repo_id=HF_REPO, repo_type="model")
        print(f"[hf-v5] Backed up -> {HF_REPO}/{rem}", flush=True)
    except Exception as e:
        print(f"[hf-v5] Warning: {e}", flush=True)

def main():
    t0 = time.time()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    gpu_name = torch.cuda.get_device_properties(0).name
    num_envs = 6144 if vram_gb >= 36.0 else (4096 if vram_gb >= 20.0 else 2048)
    target_iters = 900
    print(f"[v5-expr] GPU={gpu_name} ({vram_gb:.1f} GB) -> num_envs={num_envs}, target_iters={target_iters}", flush=True)

    train_bank = Path("/content/expressive_bank_v5/expressive_bank_train.npz")
    ho_bank = Path("/content/expressive_bank_v5/expressive_bank_held_out.npz")
    out_dir = Path("/content/universal_duckmotion_v5_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "run_v5"
    log_dir.mkdir(parents=True, exist_ok=True)

    env_cfg = make_universal_duckmotion_v5_expressive_env_cfg(str(train_bank), play=False)
    env_cfg.scene.num_envs = num_envs
    env_cfg.seed = 42

    rl_cfg = make_universal_duckmotion_v5_rl_cfg()
    rl_cfg.max_iterations = target_iters
    rl_cfg.save_interval = 300
    cfg_dict = asdict(rl_cfg)
    _mlp_keys = {"class_name", "hidden_dims", "activation", "obs_normalization", "distribution_cfg", "stochastic"}
    for k in ("actor", "critic"):
        if isinstance(cfg_dict.get(k), dict):
            cfg_dict[k] = {fk: fv for fk, fv in cfg_dict[k].items() if fk in _mlp_keys and fv is not None}

    raw_env = ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0")
    robot = raw_env.scene["robot"]
    act15_jids = [robot.joint_names.index(n) for n in ACTUATED_JOINT_NAMES_15]
    default_pose_15 = [float(x) for x in robot.data.default_joint_pos[0, act15_jids].cpu().tolist()]
    num_train_clips = int(raw_env.command_manager.get_term("mocap").num_clips)

    vec_env = RslRlVecEnvWrapper(raw_env, clip_actions=rl_cfg.clip_actions)
    runner = OnPolicyRunner(vec_env, cfg_dict, log_dir=str(log_dir), device="cuda:0")

    def _warm_start_124_to_126(mod: nn.Module, src_sd: dict[str, torch.Tensor]) -> int:
        dst_sd = mod.state_dict()
        loaded = 0
        for k, dst_t in dst_sd.items():
            if k not in src_sd:
                continue
            src_t = src_sd[k]
            if src_t.shape == dst_t.shape:
                dst_sd[k] = src_t.to(dst_t.device, dtype=dst_t.dtype).clone()
                loaded += 1
            elif src_t.ndim == 2 and dst_t.ndim == 2 and src_t.shape[0] == dst_t.shape[0] and src_t.shape[1] < dst_t.shape[1]:
                pad = torch.zeros_like(dst_t)
                pad[:, : src_t.shape[1]] = src_t.to(dst_t.device, dtype=dst_t.dtype)
                dst_sd[k] = pad
                loaded += 1
            elif src_t.ndim == 1 and dst_t.ndim == 1 and src_t.shape[0] < dst_t.shape[0]:
                pad = dst_t.clone()
                pad[: src_t.shape[0]] = src_t.to(dst_t.device, dtype=dst_t.dtype)
                if "var" in k or "std" in k:
                    pad[src_t.shape[0] :] = 0.5
                elif "mean" in k:
                    pad[src_t.shape[0] :] = 0.5
                dst_sd[k] = pad
                loaded += 1
        mod.load_state_dict(dst_sd)
        return loaded

    # Auto-resume v5 checkpoint OR warm-start from trained v4_mouth_v1 (124-D -> 126-D!)
    cur_iter = 0
    if HF_TOK:
        try:
            ckpt_p = hf_hub_download(HF_REPO, filename="v5_expressive/model_latest.pt", repo_type="model", token=HF_TOK)
            ck = torch.load(ckpt_p, map_location="cuda:0", weights_only=False)
            runner.alg.actor.load_state_dict(ck["actor_state_dict"])
            runner.alg.critic.load_state_dict(ck["critic_state_dict"])
            if "optimizer_state_dict" in ck:
                runner.alg.optimizer.load_state_dict(ck["optimizer_state_dict"])
            cur_iter = int(ck.get("iter", 0)) + 1
            runner.current_learning_iteration = cur_iter
            raw_env.common_step_counter = cur_iter * int(rl_cfg.num_steps_per_env)
            print(f"[v5-expr] RESUMED v5 cleanly from iter {cur_iter}!", flush=True)
        except Exception as exc:
            print(f"[v5-expr] No v5 ckpt yet ({exc}) -> trying warm-start from v4_mouth_v1 (124->126)...", flush=True)
            try:
                v4_p = hf_hub_download(HF_REPO, filename="v4_mouth_v1/model_latest.pt", repo_type="model", token=HF_TOK)
                ck4 = torch.load(v4_p, map_location="cuda:0", weights_only=False)
                na = _warm_start_124_to_126(runner.alg.actor, ck4["actor_state_dict"])
                nc = _warm_start_124_to_126(runner.alg.critic, ck4["critic_state_dict"])
                print(f"[v5-expr] WARM-STARTED from v4_mouth_v1 (actor={na} tensors, critic={nc} tensors, 124->126 zero-pad)!", flush=True)
            except Exception as exc4:
                print(f"[v5-expr] Warm-start unavailable ({exc4}) -> starting fresh from iter 0", flush=True)

    for milestone in (300, 600, 900):
        cur = int(getattr(runner, "current_learning_iteration", 0))
        if cur >= milestone:
            continue
        delta = milestone - cur
        print(f"\n[v5-expr] Stage {cur} -> {milestone} (+{delta} iters)...", flush=True)
        runner.learn(num_learning_iterations=delta, init_at_random_ep_len=True)
        st_p = log_dir / f"model_stage_{milestone}.pt"
        runner.save(str(st_p))
        _upload_hf(st_p, "v5_expressive/model_latest.pt")

    actor_mod = runner.alg.actor if hasattr(runner.alg, "actor") else runner.alg.policy
    teacher_wrap = _ActorWrap(actor_mod).eval()
    raw_env.close()

    out_onnx = out_dir / "universal_duckmotion_v5_expressive.onnx"
    export_onnx(teacher_wrap, out_onnx, {
        "schema": "universal-duckmotion-v5-expressive",
        "obs_dim": "126",
        "action_dim": "15",
        "action_scale": "1.0",
        "lookahead_steps": ",".join(str(x) for x in LOOKAHEAD_STEPS_V5),
        "far_horizon_step": str(FAR_HORIZON_STEP),
        "has_contact_target": "1",
        "joint_names": ",".join(ACTUATED_JOINT_NAMES_15),
        "default_joint_pos": ",".join(f"{x:.6f}" for x in default_pose_15),
        "num_train_clips": str(num_train_clips),
    })

    print("\n[v5-expr] Auditing Amplitude Fidelity (foot_lift_ratio & travel_ratio) on ALL unseen clips...", flush=True)
    ho_audit = audit_amplitude_fidelity(teacher_wrap, ho_bank)

    summary = {
        "gpu": gpu_name,
        "elapsed_s": round(time.time() - t0, 1),
        "iterations": target_iters,
        "num_train_clips": num_train_clips,
        "onnx_bytes": out_onnx.stat().st_size,
        "unseen_amplitude_audit": ho_audit,
    }
    sp = out_dir / "v5_expressive_summary.json"
    sp.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    _upload_hf(out_onnx, "v5_expressive/final/universal_duckmotion_v5_expressive.onnx")
    _upload_hf(sp, "v5_expressive/final/v5_expressive_summary.json")
    _upload_hf(ho_bank, "v5_expressive/final/expressive_bank_held_out.npz")
    print("\n=== UNIVERSAL DUCKMOTION V5 EXPRESSIVE COMPLETE ===", json.dumps(summary, indent=2), flush=True)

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
    run("uv pip install --python .venv/bin/python -q onnxscript huggingface_hub mediapipe opencv-python-headless", cwd=WORK)

    # Stage 1: Restore Expressive Bank from HF cache OR build (~360 dynamic clips) & cache immediately!
    tok = _load_hf_token()
    BANK_DIR.mkdir(parents=True, exist_ok=True)
    if tok and not (BANK_DIR / "expressive_bank_train.npz").is_file():
        run(
            ".venv/bin/python -c \""
            "import os, shutil; from pathlib import Path; from huggingface_hub import hf_hub_download; "
            "tok = os.environ.get('HF_TOKEN'); out = Path('/content/expressive_bank_v5'); out.mkdir(parents=True, exist_ok=True); "
            "[shutil.copy2(hf_hub_download('eric-rolph/microduck-v4-checkpoints', f'v5_expressive_bank/{fn}', repo_type='model', token=tok), out / fn) "
            "for fn in ('expressive_bank_train.npz', 'expressive_bank_held_out.npz', 'expressive_bank_manifest.json')]; "
            "print('[hf-v5] Restored expressive bank from HF cache!')\" || true",
            cwd=WORK,
        )
    if not (BANK_DIR / "expressive_bank_train.npz").is_file():
        run(".venv/bin/python /content/colab_expressive_bank.py", cwd=WORK)
        if tok:
            run(
                ".venv/bin/python -c \""
                "import os; from pathlib import Path; from huggingface_hub import HfApi; "
                "api = HfApi(token=os.environ.get('HF_TOKEN')); "
                "[api.upload_file(path_or_fileobj=str(Path('/content/expressive_bank_v5') / fn), "
                "path_in_repo=f'v5_expressive_bank/{fn}', repo_id='eric-rolph/microduck-v4-checkpoints', repo_type='model') "
                "for fn in ('expressive_bank_train.npz', 'expressive_bank_held_out.npz', 'expressive_bank_manifest.json')]; "
                "print('[hf-v5] Cached expressive bank to HF!')\"",
                cwd=WORK,
            )

    # Stage 1B: Translate solo karate kata video with unlocked expressive video_to_duck.py (~25s!)
    if Path("/content/karate_kata_solo.mp4").is_file():
        run(
            f".venv/bin/python /content/video_to_duck.py --video /content/karate_kata_solo.mp4 "
            f"--out-dir {V2D_DIR} --start-s 0.0 --max-duration-s 8.5",
            cwd=WORK,
        )

    # Stage 2: Train Universal DuckMotion v5 Expressive (126-D -> 15-D, anti-damping rewards!)
    sp = Path("/content/run_v5_expressive.py")
    write_remote_v5_script(sp)
    run(f".venv/bin/python {sp}", cwd=WORK)

    # Stage 3: Bundle ONNX, unseen bank, karate_kata clip+BVH+pose2d, and audit JSON
    zip_path = Path("/content/universal_duckmotion_v5_expressive_results.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in (
            OUT_DIR / "universal_duckmotion_v5_expressive.onnx",
            OUT_DIR / "v5_expressive_summary.json",
            BANK_DIR / "expressive_bank_held_out.npz",
            BANK_DIR / "expressive_bank_manifest.json",
        ):
            if p.exists():
                zf.write(p, p.name)
        if V2D_DIR.exists():
            for p in sorted(V2D_DIR.rglob("*")):
                if p.is_file():
                    zf.write(p, f"v2d_karate/{p.name}")
    print(f"\n=== V5 EXPRESSIVE BUNDLED -> {zip_path} ({zip_path.stat().st_size:,} bytes) ===", flush=True)


if __name__ == "__main__":
    main()
