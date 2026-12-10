"""100%-Colab Runner: 5,000+ Clip Retargeting + Universal DuckMotion v3 (120-D -> 14-D) Training & Audit.

Runs ENTIRELY on Google Colab GPU (zero local RTX 5090 / CPU load!):
  1. Installs `microduck-challenges` (mjlab + mujoco-warp + BAM M6) + `onnxscript` + `huggingface_hub`
  2. Runs `colab_5k_ingest.py` to download & retarget 5,000+ Bandai-Namco + LAFAN1 + G1-Moves clips
     into `/content/universal_mocap_5k/universal_mocap_5k_{train,held_out}.npz`
  3. Trains `Universal DuckMotion v3` (`1024->768->512`, `120-D -> 14-D`, 4-horizon lookahead,
     dual-signal PHC hard-clip sampling, annealed tight-tracking curriculum) for 4,000 iterations
     (auto-scales to 6,144 envs on A100/H100/G4 >=38GB VRAM or 4,096 envs on L4 24GB!)
  4. Exports `universal_duckmotion_v3_5k.onnx` (`120->14`, `ir_version=8`)
  5. Evaluates `universal_duckmotion_v3_5k.onnx` on ALL 100+ strictly unseen zero-shot held-out clips
     AND a 400-clip stratified sample of train clips on exact 50 Hz BAM M6 MuJoCo physics right on Colab!
  6. Bundles ONNX, summaries, held-out 100-clip bank, and final checkpoint into
     `/content/universal_duckmotion_v3_5k_results.zip`.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import time
import zipfile
from dataclasses import asdict
from pathlib import Path

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["UV_HTTP_TIMEOUT"] = "600"
os.environ["WANDB_MODE"] = "disabled"

WORK = Path("/content/microduck-challenges")
BANK_DIR = Path("/content/universal_mocap_5k")
OUT_DIR = Path("/content/universal_duckmotion_v3_out")


def run(cmd: str, cwd: Path | None = None) -> None:
    env = os.environ.copy()
    env["PATH"] = f"{Path.home() / '.local/bin'}:/usr/local/bin:{env.get('PATH', '')}"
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


def write_remote_train_and_eval_script(path: Path) -> None:
    code = r'''
from __future__ import annotations
import json, math, os, sys, time
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from pathlib import Path
import mujoco, numpy as np, onnx, onnxruntime as ort, torch, torch.nn as nn

sys.path.insert(0, "/content")
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from rsl_rl.runners import OnPolicyRunner
from universal_duckmotion_v3_task import (
    ACTUATED_JOINT_NAMES, FAR_HORIZON_STEP, LOOKAHEAD_STEPS_V3,
    make_universal_duckmotion_v3_env_cfg, make_universal_duckmotion_v3_rl_cfg,
)

class _ActorWrap(nn.Module):
    def __init__(self, actor_mod: nn.Module) -> None:
        super().__init__()
        self.obs_norm = getattr(actor_mod, "obs_normalizer", nn.Identity())
        self.mlp = actor_mod.mlp
    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        return self.mlp(self.obs_norm(obs))

def _eval_chunk(args):
    onnx_p, bank_p, idxs, seed = args
    from arena.actuator import ARMATURE, FORCE_LIMIT, SOLIMP_FRICTION, SOLREF_FRICTION, Servos
    from arena.assets import ASSET_ROOT
    from arena.constants import DECIMATION, JOINT_NAMES, TIMESTEP

    m_onnx = onnx.load(onnx_p)
    meta = {p.key: p.value for p in m_onnx.metadata_props}
    def_pose = np.array([float(x) for x in meta["default_joint_pos"].split(",")], dtype=np.float32)
    look_steps = tuple(int(x) for x in meta["lookahead_steps"].split(","))
    far_step = int(meta.get("far_horizon_step", "10"))
    act_scale = float(meta.get("action_scale", "1.0"))

    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1; opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(onnx_p, opts, providers=["CPUExecutionProvider"])
    in_n = sess.get_inputs()[0].name

    raw = np.load(bank_p, allow_pickle=False)
    qpos_b = raw["qpos"].astype(np.float32)
    grav_b = raw["grav_ref"].astype(np.float32)
    rvel_b = raw["root_vel_local"].astype(np.float32)
    fz_b = raw["foot_z_ref"].astype(np.float32)
    offs = raw["clip_offsets"].astype(np.int64)
    cids = raw["clip_ids"].tolist()
    cats = raw["categories"].tolist()
    srcs = raw["source_sets"].tolist() if "source_sets" in raw else ["unknown"] * len(cids)

    spec = mujoco.MjSpec.from_file(str(ASSET_ROOT / "robot/legs/robot_allcollisions.xml"))
    spec.option.timestep = TIMESTEP
    fl = spec.worldbody.add_geom(); fl.name="floor"; fl.type=mujoco.mjtGeom.mjGEOM_PLANE; fl.size=[16,16,0.05]; fl.friction=[1.0,0.005,0.0001]
    for a in spec.actuators:
        a.set_to_motor(); a.forcelimited=True; a.forcerange=(-FORCE_LIMIT,FORCE_LIMIT); a.ctrllimited=False; a.gear=[1,0,0,0,0,0]
    for j in spec.joints:
        if j.name in JOINT_NAMES:
            j.armature=ARMATURE; j.damping=np.zeros((3,1)); j.frictionloss=0.0; j.solref_friction=SOLREF_FRICTION; j.solimp_friction=SOLIMP_FRICTION
    model = spec.compile(); model.opt.integrator=mujoco.mjtIntegrator.mjINT_IMPLICITFAST; model.opt.iterations=10; model.opt.ls_iterations=20
    data = mujoco.MjData(model)
    qadr = np.array([int(model.joint(n).qposadr[0]) for n in JOINT_NAMES])
    dadr = np.array([int(model.joint(n).dofadr[0]) for n in JOINT_NAMES])
    aadr = np.array([int(model.actuator(n).id) for n in JOINT_NAMES])
    gadr = int(model.sensor("imu_ang_vel").adr[0])
    tid = int(model.body("trunk_base").id)
    fadr = int(model.jnt_qposadr[model.body_jntadr[tid]])
    WD = np.array([0.0, 0.0, -1.0], dtype=np.float64)

    rows = []
    for idx in idxs:
        s, e = int(offs[idx]), int(offs[idx + 1])
        cq, cg, cr, cf = qpos_b[s:e], grav_b[s:e], rvel_b[s:e], fz_b[s:e]
        N = len(cq); T = N - 1
        mujoco.mj_resetData(model, data)
        data.qpos[fadr:fadr+3] = [0.0, 0.0, float(np.clip(cq[0, 2], 0.115, 0.17))]
        data.qpos[fadr+3:fadr+7] = cq[0, 3:7]
        data.qpos[qadr] = cq[0, 7:21]
        mujoco.mj_forward(model, data)
        servos = Servos(model, dadr, aadr, np.random.default_rng(seed + idx))
        servos.drive(data, cq[0, 7:21].astype(np.float64))
        mujoco.mj_forward(model, data)

        la = np.zeros(14, np.float32); pv = np.zeros(14, np.float32)
        fell = False; steps_ok = 0; q_errs = []
        for k in range(T):
            gy = data.sensordata[gadr:gadr+3].astype(np.float32)
            gr = (data.xmat[tid].reshape(3,3).T @ WD).astype(np.float32)
            if gr[2] > -0.35:
                fell = True; break
            qc = data.qpos[qadr].astype(np.float32)
            look = [cq[min(k + dh, T), 7:21] - qc for dh in look_steps]
            i1, i10 = min(k + 1, T), min(k + far_step, T)
            obs = np.concatenate([gy, gr, qc - def_pose, pv, la, *look, cg[i1], cg[i10], cr[i1], cr[i10], cf[i1], cf[i10]]).astype(np.float32)
            act = sess.run(None, {in_n: obs[None, :]})[0][0][:14].astype(np.float32)
            pv = data.qvel[dadr].astype(np.float32).copy()
            la = act.copy()
            tgt = (def_pose + act_scale * act).astype(np.float64)
            for _ in range(DECIMATION):
                servos.drive(data, tgt); mujoco.mj_step(model, data)
            servos.drive(data, tgt); mujoco.mj_forward(model, data)
            steps_ok += 1
            q_errs.append(float(np.degrees(np.sqrt(np.mean((data.qpos[qadr] - cq[min(k+1, T), 7:21])**2)))))
        comp = steps_ok / max(1, T)
        rows.append({"clip_id": str(cids[idx]), "category": str(cats[idx]), "source_set": str(srcs[idx]), "completed": (not fell) and comp >= 0.98, "fell": fell, "completion": round(comp, 4), "rmse_deg": round(float(np.mean(q_errs)) if q_errs else 99.0, 2)})
    return rows

def run_eval(onnx_p: Path, bank_p: Path, max_clips: int | None = None, seed: int = 100) -> tuple[dict, list[dict]]:
    raw = np.load(bank_p, allow_pickle=False)
    n = len(raw["clip_ids"])
    if max_clips and n > max_clips:
        idxs = [int(i) for i in np.linspace(0, n - 1, max_clips, dtype=int)]
    else:
        idxs = list(range(n))
    w = min(12, max(2, os.cpu_count() or 4))
    chunks = [idxs[i::w] for i in range(w) if idxs[i::w]]
    rows = []
    with ProcessPoolExecutor(max_workers=len(chunks)) as pool:
        for fut in as_completed([pool.submit(_eval_chunk, (str(onnx_p), str(bank_p), c, seed)) for c in chunks]):
            rows.extend(fut.result())
    rows.sort(key=lambda r: r["clip_id"])
    n_ok = sum(1 for r in rows if r["completed"])
    by_source = {}
    for s in sorted({r["source_set"] for r in rows}):
        sub = [r for r in rows if r["source_set"] == s]
        ok_s = sum(1 for r in sub if r["completed"])
        by_source[s] = {
            "evaluated": len(sub),
            "completed": ok_s,
            "pass_rate": round(ok_s / max(1, len(sub)), 4),
            "mean_rmse_deg": round(float(np.mean([r["rmse_deg"] for r in sub])), 2),
        }
    return {
        "evaluated": len(rows),
        "total_in_bank": n,
        "completed": n_ok,
        "pass_rate": round(n_ok / max(1, len(rows)), 4),
        "mean_rmse_deg": round(float(np.mean([r["rmse_deg"] for r in rows])), 2),
        "by_source": by_source,
        "weakest_15": sorted(rows, key=lambda r: (r["completed"], -r["rmse_deg"]))[:15],
    }, rows

def main():
    t0 = time.time()
    vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
    gpu_name = torch.cuda.get_device_properties(0).name
    num_envs = 6144 if vram_gb >= 36.0 else 4096
    iters = 4000
    print(f"[v3-5k] GPU={gpu_name} ({vram_gb:.1f} GB) -> num_envs={num_envs}, iterations={iters}", flush=True)

    train_bank = Path("/content/universal_mocap_5k/universal_mocap_5k_train.npz")
    ho_bank = Path("/content/universal_mocap_5k/universal_mocap_5k_held_out.npz")
    out_dir = Path("/content/universal_duckmotion_v3_out")
    out_dir.mkdir(parents=True, exist_ok=True)
    log_dir = out_dir / "run_v3_5k"
    log_dir.mkdir(parents=True, exist_ok=True)

    env_cfg = make_universal_duckmotion_v3_env_cfg(str(train_bank), play=False)
    env_cfg.scene.num_envs = num_envs
    env_cfg.seed = 42

    rl_cfg = make_universal_duckmotion_v3_rl_cfg()
    rl_cfg.max_iterations = iters
    rl_cfg.save_interval = 1000
    cfg_dict = asdict(rl_cfg)
    _mlp_keys = {"class_name", "hidden_dims", "activation", "obs_normalization", "distribution_cfg", "stochastic"}
    for k in ("actor", "critic"):
        if isinstance(cfg_dict.get(k), dict):
            cfg_dict[k] = {fk: fv for fk, fv in cfg_dict[k].items() if fk in _mlp_keys and fv is not None}

    raw_env = ManagerBasedRlEnv(cfg=env_cfg, device="cuda:0")
    robot = raw_env.scene["robot"]
    act_jids = [robot.joint_names.index(n) for n in ACTUATED_JOINT_NAMES]
    default_pose = [float(x) for x in robot.data.default_joint_pos[0, act_jids].cpu().tolist()]

    vec_env = RslRlVecEnvWrapper(raw_env, clip_actions=rl_cfg.clip_actions)
    runner = OnPolicyRunner(vec_env, cfg_dict, log_dir=str(log_dir), device="cuda:0")
    runner.learn(num_learning_iterations=iters, init_at_random_ep_len=True)

    cmd = raw_env.command_manager.get_term("mocap")
    ema = cmd.clip_ema_completion.detach().cpu().numpy()
    ema_err = cmd.clip_ema_err.detach().cpu().numpy()

    actor_mod = runner.alg.actor if hasattr(runner.alg, "actor") else runner.alg.policy
    wrapper = _ActorWrap(actor_mod).eval().cpu()
    out_onnx = out_dir / "universal_duckmotion_v3_5k.onnx"
    torch.onnx.export(wrapper, torch.zeros((1, 120), dtype=torch.float32), str(out_onnx),
                      input_names=["obs"], output_names=["actions"], opset_version=17, dynamo=False)
    m = onnx.load(str(out_onnx))
    if m.ir_version > 8:
        m.ir_version = 8
    for k, v in {
        "schema": "universal-duckmotion-v3",
        "obs_dim": "120",
        "action_dim": "14",
        "action_scale": "1.0",
        "lookahead_steps": ",".join(str(x) for x in LOOKAHEAD_STEPS_V3),
        "far_horizon_step": str(FAR_HORIZON_STEP),
        "joint_names": ",".join(ACTUATED_JOINT_NAMES),
        "default_joint_pos": ",".join(f"{x:.6f}" for x in default_pose),
        "num_train_clips": str(cmd.num_clips),
        "iterations": str(iters),
    }.items():
        p = m.metadata_props.add(); p.key = k; p.value = v
    onnx.save(m, str(out_onnx))
    raw_env.close()

    print("\n[v3-5k] Running BAM M6 audit on ALL unseen zero-shot clips + 400 stratified train clips...", flush=True)
    ev_ho, ho_rows = run_eval(out_onnx, ho_bank, max_clips=None, seed=900)
    ev_tr, _ = run_eval(out_onnx, train_bank, max_clips=400, seed=100)
    (out_dir / "v3_5k_held_out_rows.json").write_text(json.dumps(ho_rows, indent=2), encoding="utf-8")

    summary = {
        "gpu": gpu_name,
        "elapsed_s": round(time.time() - t0, 1),
        "num_envs": num_envs,
        "iterations": iters,
        "num_train_clips": int(cmd.num_clips),
        "train_ema_completion_mean": round(float(np.mean(ema)), 4),
        "train_ema_err_deg_mean": round(float(np.degrees(np.mean(ema_err))), 2),
        "onnx_bytes": out_onnx.stat().st_size,
        "bam_eval_train_400": ev_tr,
        "bam_eval_held_out_zero_shot": ev_ho,
    }
    (out_dir / "v3_5k_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("\n=== UNIVERSAL DUCKMOTION V3 (5,000+ CLIPS) COMPLETE ===", json.dumps(summary, indent=2), flush=True)

if __name__ == "__main__":
    main()
'''
    path.write_text(code.lstrip(), encoding="utf-8")


def main() -> None:
    run("nvidia-smi")
    run("which uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh")
    if not WORK.exists():
        run(f"git clone --depth 1 https://github.com/pollen-robotics/microduck-challenges.git {WORK}")
        run("uv sync --frozen --group workshop", cwd=WORK)
    run("uv pip install --python .venv/bin/python -q onnxscript huggingface_hub", cwd=WORK)

    # Stage 1: Build 5,000+ clip bank directly on Colab CPU!
    if not (BANK_DIR / "universal_mocap_5k_train.npz").is_file():
        run(".venv/bin/python /content/colab_5k_ingest.py --target-clips 5400", cwd=WORK)

    # Stage 2: Train Universal DuckMotion v3 (120-D -> 14-D, 1024-768-512) & evaluate on BAM M6!
    train_script = Path("/content/run_v3_5k_train_eval.py")
    write_remote_train_and_eval_script(train_script)
    run(f".venv/bin/python {train_script}", cwd=WORK)

    # Stage 3: Bundle ONNX, evals, 5k manifest, 100-clip zero-shot bank, and final checkpoint
    zip_path = Path("/content/universal_duckmotion_v3_5k_results.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in (
            OUT_DIR / "universal_duckmotion_v3_5k.onnx",
            OUT_DIR / "v3_5k_summary.json",
            OUT_DIR / "v3_5k_held_out_rows.json",
            BANK_DIR / "bank_5k_manifest.json",
            BANK_DIR / "universal_mocap_5k_held_out.npz",
        ):
            if p.exists():
                zf.write(p, p.name)
        ckpts = sorted((OUT_DIR / "run_v3_5k").glob("model_*.pt"))
        if ckpts:
            zf.write(ckpts[-1], f"checkpoints/{ckpts[-1].name}")
    print(f"\n=== V3 5K BUNDLED -> {zip_path} ({zip_path.stat().st_size:,} bytes) ===", flush=True)


if __name__ == "__main__":
    main()
