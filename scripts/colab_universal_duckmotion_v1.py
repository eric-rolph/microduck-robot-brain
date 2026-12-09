"""Colab A100 Runner: Universal Multi-Motion DuckMotion (438 Human Mocap Clips -> 1 ONNX Policy).

Uploads:
  - /content/universal_mocap_train.npz (438 retargeted clips, 157,975 frames)
  - /content/universal_duckmotion_task.py
  - /content/train_universal_duckmotion.py

Runs 4,096 GPU envs x 3,000 PPO iterations (~295M BAM M6 physics steps) on Colab A100,
exports `universal_duckmotion_v1.onnx` (98->14, ir_version=8) + checkpoint + summary into
`/content/universal_duckmotion_v1_results.zip`.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import zipfile
from pathlib import Path

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["UV_HTTP_TIMEOUT"] = "600"
os.environ["WANDB_MODE"] = "disabled"

WORK = Path("/content/microduck-challenges")
OUT_DIR = Path("/content/universal_duckmotion_out")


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


def main() -> None:
    run("nvidia-smi")
    run("which uv >/dev/null 2>&1 || curl -LsSf https://astral.sh/uv/install.sh | sh")
    if not WORK.exists():
        run(f"git clone --depth 1 https://github.com/pollen-robotics/microduck-challenges.git {WORK}")
        run("uv sync --frozen --group workshop", cwd=WORK)
    # Ensure onnxscript is present for PyTorch ONNX export
    run("uv pip install --python .venv/bin/python -q onnxscript", cwd=WORK)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    run(
        ".venv/bin/python /content/train_universal_duckmotion.py "
        "--bank /content/universal_mocap_train.npz "
        f"--out-dir {OUT_DIR} "
        "--num-envs 4096 --iterations 3000 --save-interval 1000 --seed 42 --tag v1",
        cwd=WORK,
    )

    # Package ONNX, summary, and final checkpoint for warm-start Round 2
    zip_path = Path("/content/universal_duckmotion_v1_results.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for fn in ("universal_duckmotion_v1.onnx", "train_summary_v1.json"):
            p = OUT_DIR / fn
            if p.exists():
                zf.write(p, fn)
        ckpts = sorted((OUT_DIR / "run_v1").glob("model_*.pt"))
        if ckpts:
            zf.write(ckpts[-1], f"checkpoints/{ckpts[-1].name}")
    print(f"\n=== UNIVERSAL DUCKMOTION V1 BUNDLED -> {zip_path} ({zip_path.stat().st_size:,} bytes) ===", flush=True)


if __name__ == "__main__":
    main()
