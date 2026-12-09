"""Remote Colab CLI runner for Microduck RL Overflow (Project 1).

Intended to be executed via:
    colab exec -s rl-bow -f scripts/colab_cli_run_rl.py

Expects /content/microduck_rl_bundle.zip to be uploaded first via `colab upload`.
Writes final deliverables archive to /content/rl_<JOB_ID>_results.zip for `colab download`.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

JOB_ID = os.environ.get("MICRODUCK_JOB_ID", "bow_normal")
NUM_ENVS = int(os.environ.get("MICRODUCK_NUM_ENVS", "4096"))
ITERATIONS = int(os.environ.get("MICRODUCK_ITERATIONS", "3000"))
STAGE1_ITERATIONS = int(os.environ.get("MICRODUCK_STAGE1_ITERATIONS", "2000"))
SEED = int(os.environ.get("MICRODUCK_SEED", "1729"))
GATE_P1 = int(os.environ.get("MICRODUCK_GATE_P1", "20"))
GATE_P1X15 = int(os.environ.get("MICRODUCK_GATE_P1X15", "10"))
GATE_PUSHES = int(os.environ.get("MICRODUCK_GATE_PUSHES", "5"))
SETTINGS_JSON = os.environ.get("MICRODUCK_SETTINGS_JSON", "{}")
RUN_SUFFIX = os.environ.get("MICRODUCK_RUN_SUFFIX", "")

JOB_SPECS = {
    "bow_normal": {
        "job_rel": "work/gpu-lane-residual/bow_normal/job",
        "mode": "single_stage",
        "recipe": "standing_v2",
        "skill_name": "bow",
    },
    "byebye_happy": {
        "job_rel": "work/gpu-lane/byebye_happy/job",
        "mode": "single_stage",
        "recipe": "standing_v2",
        "skill_name": "wave",
    },
    "call_normal": {
        "job_rel": "work/gpu-lane/call_normal/job",
        "mode": "single_stage",
        "recipe": "standing_v2",
        "skill_name": "call",
    },
    "g1_jazzwalk": {
        "job_rel": "work/variety-002/g1_jazzwalk",
        "mode": "two_stage",
        "recipe": "stepping_2stage",
        "skill_name": "jazzwalk",
    },
    "g1_karate_kicks13": {
        "job_rel": "work/gpu-lane/g1_karate_kicks13/job",
        "mode": "two_stage",
        "recipe": "stepping_2stage",
        "skill_name": "karate_kicks",
    },
}


def main() -> int:
    t_total = time.perf_counter()
    spec = JOB_SPECS[JOB_ID]
    bundle_zip = Path("/content/microduck_rl_bundle.zip")
    assert bundle_zip.is_file(), f"Missing {bundle_zip} — upload it first with `colab upload`."

    work_dir = Path("/content/microduck_work")
    duckmotion_dir = work_dir / "microduck-duckmotion"
    out_dir = work_dir / "run_output" / JOB_ID

    if not duckmotion_dir.exists():
        work_dir.mkdir(parents=True, exist_ok=True)
        print(f"[rl-cli] Extracting {bundle_zip} -> {work_dir}", flush=True)
        with zipfile.ZipFile(bundle_zip, "r") as zf:
            zf.extractall(work_dir)

    job_dir = duckmotion_dir / spec["job_rel"]
    assert job_dir.exists(), f"Missing job dir: {job_dir}"

    # 1. Install uv + EGL libraries
    subprocess.run(["bash", "-lc", "which uv || curl -LsSf https://astral.sh/uv/install.sh | sh"], check=True)
    os.environ["PATH"] = f"{Path.home() / '.local/bin'}:{os.environ['PATH']}"
    subprocess.run(
        ["bash", "-lc", "dpkg -s libegl1 >/dev/null 2>&1 || (apt-get -qq update && apt-get -qq install -y libegl1 libgl1 libosmesa6)"],
        check=False,
    )

    # 2. Clone & pin pollen-robotics/microduck_rl
    upstream_commit = "29e887ecfbf5d37144759e5a9f8a176dfb83d547"
    probe_dir = duckmotion_dir / "work" / "gate2_upstream_probe"
    if not (probe_dir / ".git").exists():
        probe_dir.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["git", "clone", "https://github.com/pollen-robotics/microduck_rl.git", str(probe_dir)],
            check=True,
        )
    subprocess.run(["git", "-C", str(probe_dir), "checkout", upstream_commit], check=True)

    # 3. Provision pinned uv venv
    venv_dir = duckmotion_dir / ".venv-motion-native"
    venv_py = venv_dir / "bin" / "python"
    if not venv_py.exists():
        print("[rl-cli] Provisioning .venv-motion-native via uv sync --frozen ...", flush=True)
        subprocess.run(["uv", "venv", "--python", "3.12", str(venv_dir)], check=True)
        env_sync = {**os.environ, "UV_PROJECT_ENVIRONMENT": str(venv_dir)}
        subprocess.run(["uv", "sync", "--frozen", "--project", str(probe_dir)], env=env_sync, check=True)

    # 4. Probe CUDA execution inside venv (auto-patch Torch to cu128 if Blackwell sm_120 fails on pinned wheel)
    def probe_cuda() -> tuple[bool, str]:
        res = subprocess.run(
            [
                str(venv_py),
                "-c",
                "import torch; x=torch.randn(64,64,device='cuda'); y=x@x; torch.cuda.synchronize(); "
                "p=torch.cuda.get_device_properties(0); "
                "print(f'{p.name} | {p.total_memory/1024**3:.1f}GB | sm_{p.major}{p.minor} | torch {torch.__version__}')",
            ],
            capture_output=True,
            text=True,
        )
        return res.returncode == 0, (res.stdout + res.stderr).strip()

    ok, msg = probe_cuda()
    print(f"[rl-cli] Venv CUDA probe: ok={ok} | {msg}", flush=True)
    if not ok:
        print("[rl-cli] Upgrading torch wheel to cu128 for GPU arch compatibility...", flush=True)
        subprocess.run(
            [
                "uv", "pip", "install", "--python", str(venv_py), "--upgrade",
                "--index-url", "https://download.pytorch.org/whl/cu128",
                "torch", "torchvision",
            ],
            check=True,
        )
        ok2, msg2 = probe_cuda()
        print(f"[rl-cli] Post-upgrade CUDA probe: ok={ok2} | {msg2}", flush=True)
        assert ok2, f"CUDA failed inside venv: {msg2}"

    # 5. Run RL training
    if out_dir.exists():
        shutil.rmtree(out_dir)

    env_run = {
        **os.environ,
        "MUJOCO_GL": "egl",
        "PYTHONPATH": ".:src",
        "PYTHONUNBUFFERED": "1",
    }

    if spec["mode"] == "single_stage":
        cmd = [
            str(venv_py),
            "scripts/train_clip_tracking.py",
            "--job-dir", str(job_dir),
            "--output", str(out_dir),
            "--recipe", spec["recipe"],
            "--num-envs", str(NUM_ENVS),
            "--iterations", str(ITERATIONS),
            "--seed", str(SEED),
            "--settings", SETTINGS_JSON,
        ]
    else:
        cmd = [
            str(venv_py),
            "scripts/run_two_stage_duckmotion.py",
            "--job-dir", str(job_dir),
            "--output", str(out_dir),
            "--num-envs", str(NUM_ENVS),
            "--stage1-iterations", str(STAGE1_ITERATIONS),
            "--stage2-iterations", str(ITERATIONS),
            "--seed", str(SEED),
        ]

    print(f"[rl-cli] Launching training: {' '.join(cmd)}", flush=True)
    t_train = time.perf_counter()
    train_log = work_dir / f"{JOB_ID}_train.log"
    with train_log.open("w", encoding="utf-8") as lf:
        proc = subprocess.Popen(
            cmd,
            cwd=duckmotion_dir,
            env=env_run,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        line_count = 0
        for line in proc.stdout:
            lf.write(line)
            line_count += 1
            # Stream key progress lines without flooding stdout
            if (
                "Learning iteration" in line
                or "Mean reward" in line
                or "export" in line.lower()
                or "error" in line.lower()
                or "traceback" in line.lower()
                or line_count <= 40
            ):
                sys.stdout.write(line)
                sys.stdout.flush()
        rc = proc.wait()

    train_min = (time.perf_counter() - t_train) / 60.0
    print(f"[rl-cli] Training exited rc={rc} in {train_min:.1f} min", flush=True)
    if out_dir.exists():
        shutil.copy2(train_log, out_dir / train_log.name)
    if rc != 0:
        tail = train_log.read_text(encoding="utf-8", errors="replace").splitlines()[-40:]
        print("\n".join(tail), flush=True)
        return rc

    # 6. Run CPU evaluation gate (quick_skill_gate.py)
    if spec["mode"] == "single_stage":
        onnx_path = out_dir / "export" / "policy.onnx"
        motion_path = out_dir / "motion.npz"
    else:
        onnx_path = out_dir / "stage2" / "export" / "policy.onnx"
        motion_path = out_dir / "stage2" / "motion.npz"
    target_path = job_dir / "trajopt" / "target.npz"

    gate_stdout = ""
    if onnx_path.is_file() and motion_path.is_file():
        gate_cmd = [
            str(venv_py),
            "scripts/quick_skill_gate.py",
            "--onnx", str(onnx_path),
            "--motion", str(motion_path),
            "--contract", "residual61",
            "--p1", str(GATE_P1),
            "--p1x15", str(GATE_P1X15),
            "--pushes-per-slot", str(GATE_PUSHES),
        ]
        if target_path.is_file():
            gate_cmd += ["--target", str(target_path)]
        print(f"[rl-cli] Running CPU gate: {' '.join(gate_cmd)}", flush=True)
        gate_res = subprocess.run(
            gate_cmd,
            cwd=duckmotion_dir,
            env={**os.environ, "MUJOCO_GL": "disable", "PYTHONPATH": ".:src"},
            capture_output=True,
            text=True,
        )
        gate_stdout = gate_res.stdout + ("\n" + gate_res.stderr if gate_res.stderr else "")
        (out_dir / "quick_skill_gate.log").write_text(gate_stdout, encoding="utf-8")
        print(gate_stdout[-2500:], flush=True)

    # 7. Package results into single zip for `colab download`
    tag = f"{JOB_ID}_{RUN_SUFFIX}" if RUN_SUFFIX else JOB_ID
    result_zip = Path(f"/content/rl_{tag}_results.zip")
    keep_exts = {".onnx", ".npz", ".json", ".log", ".txt", ".csv"}
    with zipfile.ZipFile(result_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_dir.rglob("*")):
            if p.is_file() and p.suffix.lower() in keep_exts:
                zf.write(p, f"{JOB_ID}/{p.relative_to(out_dir).as_posix()}")
        # Also include latest checkpoint .pt if small enough (< 80 MB)
        pts = sorted(out_dir.rglob("model_*.pt"), key=lambda x: x.stat().st_mtime)
        if pts and pts[-1].stat().st_size < 80 * 1024 * 1024:
            zf.write(pts[-1], f"{JOB_ID}/{pts[-1].relative_to(out_dir).as_posix()}")

    total_min = (time.perf_counter() - t_total) / 60.0
    print(
        f"[rl-cli] DONE in {total_min:.1f} min -> {result_zip} "
        f"({result_zip.stat().st_size / 1024 / 1024:.2f} MiB)",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
