"""Verify and promote completed Colab GPU artifacts (`v6_pi_fast` & `headcam_soccer_policy_v4`).

Sources (checked in order):
  1. Local zip archives downloaded by `scripts/launch_colab_v6_and_soccer.ps1`:
     - output/universal_duckmotion_v6_pi_fast_results.zip
     - output/visuomotor_v4_results.zip
  2. Hugging Face Hub (`eric-rolph/microduck-universal-duckmotion`):
     - v6_pi_fast/universal_duckmotion_v6_pi_fast.onnx
     - v6_pi_fast/v6_pi_fast_summary.json
     - visuomotor_v4/headcam_soccer_policy_v4.onnx
     - visuomotor_v4/visuomotor_v4_eval.json

Actions:
  - Installs ONNX models into `models/universal_duckmotion/v6_pi_fast/` & `models/colab_visuomotor/`
  - Verifies 126-D -> 15-D contract via `UniversalDuckMotionPlayer` + 1-thread ONNX CPU latency
  - Verifies 64x64 RGB + 9-D proprio -> 4-D command contract for `headcam_soccer_policy_v4.onnx`
  - Stages `v6_pi_fast_summary.json` in `hf_space_showcase/data/`
  - Rebuilds SHA256-manifested `output/microduck_cm4_bundle.tar.gz`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shutil
import subprocess
import sys
import time
import zipfile
from typing import Any

import numpy as np
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from microduck_brain.universal_duckmotion_player import MotionBankIndex, UniversalDuckMotionPlayer

PUB_REPO = "eric-rolph/microduck-universal-duckmotion"
V6_ZIP = ROOT / "output" / "universal_duckmotion_v6_pi_fast_results.zip"
SOCCER_ZIP = ROOT / "output" / "visuomotor_v4_results.zip"

V6_DIR = ROOT / "models" / "universal_duckmotion" / "v6_pi_fast"
SOCCER_DIR = ROOT / "models" / "colab_visuomotor"
SHOWCASE_DATA_DIR = ROOT / "hf_space_showcase" / "data"


def _extract_matching(zip_path: Path, dst_dir: Path, names: tuple[str, ...]) -> list[Path]:
    extracted: list[Path] = []
    if not zip_path.is_file():
        return extracted
    dst_dir.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "r") as zf:
        for member in zf.namelist():
            base = Path(member).name
            if base in names:
                out_p = dst_dir / base
                out_p.write_bytes(zf.read(member))
                extracted.append(out_p)
    return extracted


def _try_hf_download(repo_rel: str, dst_path: Path) -> bool:
    try:
        from huggingface_hub import hf_hub_download

        local = Path(hf_hub_download(PUB_REPO, repo_rel))
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(local, dst_path)
        return True
    except Exception:
        return False


def _benchmark_onnx_1thread(onnx_path: Path, feeds: dict[str, np.ndarray], iters: int = 1000) -> dict[str, float]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    for _ in range(30):
        sess.run(None, feeds)
    times_ms = []
    for _ in range(iters):
        t0 = time.perf_counter()
        sess.run(None, feeds)
        times_ms.append((time.perf_counter() - t0) * 1000.0)
    arr = np.asarray(times_ms, dtype=np.float64)
    return {
        "p50_ms": round(float(np.percentile(arr, 50)), 4),
        "p95_ms": round(float(np.percentile(arr, 95)), 4),
        "max_hz": round(1000.0 / max(1e-6, float(np.percentile(arr, 50))), 1),
        "bytes": int(onnx_path.stat().st_size),
    }


def verify_v6(onnx_path: Path) -> dict[str, Any]:
    player = UniversalDuckMotionPlayer(onnx_path)
    bank_path = ROOT / "models" / "universal_duckmotion" / "v3_5k" / "universal_mocap_5k_held_out.npz"
    bank = MotionBankIndex(bank_path)
    player.start(bank.get_clip(0))
    done, q15, act15 = player.step(
        gyro=np.zeros(3, dtype=np.float32),
        grav=np.array([0.0, 0.0, -1.0], dtype=np.float32),
        qpos=player.default_pose[:15],
        prev_qvel=np.zeros(15, dtype=np.float32),
    )
    assert len(q15) == 15 and len(act15) == 15
    assert np.all(np.isfinite(q15)) and np.all(np.isfinite(act15))
    in_name = player.session.get_inputs()[0].name
    in_dim = int(player.session.get_inputs()[0].shape[-1])
    lat = _benchmark_onnx_1thread(onnx_path, {in_name: np.zeros((1, in_dim), dtype=np.float32)})
    return {
        "obs_dim": in_dim,
        "action_dim": len(act15),
        "finite_step": True,
        "local_cpu_1thread": lat,
    }


def verify_soccer_v4(onnx_path: Path) -> dict[str, Any]:
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    sess = ort.InferenceSession(str(onnx_path), sess_options=opts, providers=["CPUExecutionProvider"])
    feeds = {
        "rgb_64x64": np.zeros((1, 3, 64, 64), dtype=np.float32),
        "proprio_9": np.zeros((1, 9), dtype=np.float32),
    }
    out = sess.run(None, feeds)[0]
    assert out.shape == (1, 4) and np.all(np.isfinite(out))
    lat = _benchmark_onnx_1thread(onnx_path, feeds, iters=300)
    return {
        "output_shape": list(out.shape),
        "finite_step": True,
        "local_cpu_1thread": lat,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="Verify and promote Colab v6 & soccer v4 policies")
    parser.add_argument("--pull-hf", action="store_true", help="Fallback to downloading from HF Hub if local zip missing")
    parser.add_argument("--skip-bundle", action="store_true", help="Skip rebuilding CM4 tar.gz bundle")
    args = parser.parse_args()

    report: dict[str, Any] = {"v6_pi_fast": None, "headcam_soccer_v4": None}

    # 1. Universal DuckMotion v6_pi_fast
    v6_files = ("universal_duckmotion_v6_pi_fast.onnx", "universal_duckmotion_v6_teacher.onnx", "v6_pi_fast_summary.json")
    _extract_matching(V6_ZIP, V6_DIR, v6_files)
    v6_onnx = V6_DIR / "universal_duckmotion_v6_pi_fast.onnx"
    v6_sum = V6_DIR / "v6_pi_fast_summary.json"
    if args.pull_hf and not v6_onnx.is_file():
        _try_hf_download("v6_pi_fast/universal_duckmotion_v6_pi_fast.onnx", v6_onnx)
        _try_hf_download("v6_pi_fast/v6_pi_fast_summary.json", v6_sum)

    if v6_onnx.is_file():
        v6_ver = verify_v6(v6_onnx)
        if v6_sum.is_file():
            SHOWCASE_DATA_DIR.mkdir(parents=True, exist_ok=True)
            shutil.copy2(v6_sum, SHOWCASE_DATA_DIR / "v6_pi_fast_summary.json")
            v6_ver["colab_summary"] = json.loads(v6_sum.read_text(encoding="utf-8"))
        report["v6_pi_fast"] = v6_ver
    else:
        report["v6_pi_fast"] = {"status": "pending_colab_output"}

    # 2. Headcam Visuomotor Soccer v4
    soccer_files = ("headcam_soccer_policy_v4.onnx", "visuomotor_v4_eval.json")
    _extract_matching(SOCCER_ZIP, SOCCER_DIR, soccer_files)
    s4_onnx = SOCCER_DIR / "headcam_soccer_policy_v4.onnx"
    s4_eval = SOCCER_DIR / "visuomotor_v4_eval.json"
    if args.pull_hf and not s4_onnx.is_file():
        _try_hf_download("visuomotor_v4/headcam_soccer_policy_v4.onnx", s4_onnx)
        _try_hf_download("visuomotor_v4/visuomotor_v4_eval.json", s4_eval)

    if s4_onnx.is_file():
        s4_ver = verify_soccer_v4(s4_onnx)
        if s4_eval.is_file():
            s4_ver["colab_eval"] = json.loads(s4_eval.read_text(encoding="utf-8"))
        report["headcam_soccer_v4"] = s4_ver
    else:
        report["headcam_soccer_v4"] = {"status": "pending_colab_output"}

    # 3. Rebuild CM4 bundle if at least one new policy landed
    if not args.skip_bundle and (v6_onnx.is_file() or s4_onnx.is_file()):
        subprocess.run(
            [sys.executable, str(ROOT / "scripts" / "build_cm4_bundle.py"), "--output", str(ROOT / "output" / "microduck_cm4_bundle.tar.gz")],
            check=True,
        )
        report["cm4_bundle_rebuilt"] = True

    out_report = ROOT / "output" / "colab_promotion_report.json"
    out_report.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
