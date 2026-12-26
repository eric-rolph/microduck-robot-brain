"""One-command canonical benchmark reproduction harness for Microduck Robot Brain & Universal DuckMotion.

Runs the immutable motion audit, v7 full-DR/stress/ablation panel benchmark, C++20 golden-vector parity
check (when built), studio cognitive/SLAM verification, and visuomotor OOD evaluation, emitting a
single consolidated SHA-256-fingerprinted reproduction manifest under `output/reproduce_all_manifest.json`.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import platform
import subprocess
import sys
import time
from typing import Any

ROOT = Path(__file__).resolve().parents[1]


def _sha256_file(path: Path) -> str | None:
    if not path.is_file():
        return None
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _run_step(name: str, cmd: list[str], *, cwd: Path = ROOT) -> dict[str, Any]:
    t0 = time.perf_counter()
    print(f"\n=== [{name}] {' '.join(cmd)} ===", flush=True)
    proc = subprocess.run(cmd, cwd=str(cwd), capture_output=True, text=True)
    dt_s = round(time.perf_counter() - t0, 2)
    tail = (proc.stdout + "\n" + proc.stderr).strip().splitlines()[-12:]
    print(f"[{name}] exit={proc.returncode} ({dt_s:.2f}s)", flush=True)
    for ln in tail[-5:]:
        print(f"  {ln}", flush=True)
    return {
        "name": name,
        "cmd": cmd,
        "exit_code": int(proc.returncode),
        "passed": proc.returncode == 0,
        "duration_s": dt_s,
        "tail": tail,
    }


def main() -> int:
    ap = argparse.ArgumentParser(description="Reproduce all Microduck quantitative benchmarks from clean checkout.")
    ap.add_argument("--quick", action="store_true", help="Run fast smoke subsets (useful for CI dry runs).")
    ap.add_argument("--skip-cpp", action="store_true", help="Skip C++20 robotd golden-vector check.")
    ap.add_argument("--allow-skip", action="store_true", help="Allow skipped optional checks without failing all_passed.")
    ap.add_argument("--out", default=str(ROOT / "output" / "reproduce_all_manifest.json"))
    args = ap.parse_args()

    py = sys.executable
    steps: list[dict[str, Any]] = []
    skipped_steps: list[str] = []

    # 1. Core Python unit & parity test suite
    steps.append(_run_step("pytest", [py, "-m", "pytest", "-p", "no:xonsh", "tests/", "-q"]))

    # 2. Immutable 50 Hz BAM M6 Motion Audit (`microduck-bench --motion-audit`)
    audit_cmd = [
        py, "-m", "microduck_brain.benchmark.suite",
        "--motion-audit",
        "--strict-gate",
        "--motion-clips", "8" if args.quick else "24",
        "--seed-list", "101" if args.quick else "101,202,303",
        "--output-json", str(ROOT / "output" / "repro_motion_audit.json"),
    ]
    steps.append(_run_step("immutable_motion_audit", audit_cmd))

    # 3. Full v7 panel benchmark (51-clip held-out + stress matrix + teacher-student parity + CPU latency)
    if not args.quick:
        panel_cmd = [
            py, str(ROOT / "scripts" / "run_v7_panel_benchmark.py"),
            "--out-json", str(ROOT / "output" / "repro_v7_panel_benchmark.json"),
        ]
        steps.append(_run_step("v7_panel_benchmark", panel_cmd))
        r16_onnx = ROOT / "models" / "universal_duckmotion" / "v7_pi_fast" / "universal_duckmotion_v7_pi_fast.onnx"
        r39_onnx = ROOT / "models" / "universal_duckmotion" / "v7_pi_fast" / "universal_duckmotion_v7_r39_slew_safe.onnx"
        if r16_onnx.is_file() and r39_onnx.is_file() and (ROOT / "scripts" / "compare_v7_candidates.py").is_file():
            steps.append(_run_step("v7_pareto_stress_comparison", [
                py, str(ROOT / "scripts" / "compare_v7_candidates.py"),
                "--candidate", f"v7_r16={r16_onnx}",
                "--candidate", f"v7_r39={r39_onnx}",
                "--out-json", str(ROOT / "output" / "repro_v7_side_by_side.json"),
            ]))
    else:
        skipped_steps.append("v7_panel_benchmark")

    # 4. Studio cognitive, A* navigation, 60 s odom SLAM, & Sim2Real research-grade verification
    steps.append(_run_step("studio_research_grade", [py, str(ROOT / "scripts" / "eval_studio_research_grade.py")]))

    # 5. Visuomotor Soccer v5 OOD benchmark (if v5 ONNX is present)
    v5_onnx = ROOT / "models" / "colab_distilled" / "dagger_act_soccer_v5" / "headcam_act_soccer_policy_v5.onnx"
    if v5_onnx.is_file() and (ROOT / "scripts" / "eval_visuomotor_ood.py").is_file():
        ood_cmd = [
            py, str(ROOT / "scripts" / "eval_visuomotor_ood.py"),
            "--onnx", str(v5_onnx),
            "--nominal-episodes", "5" if args.quick else "30",
            "--ood-episodes", "2" if args.quick else "10",
            "--out-json", str(ROOT / "output" / "repro_visuomotor_v5_ood.json"),
        ]
        steps.append(_run_step("visuomotor_v5_ood", ood_cmd))
    else:
        skipped_steps.append("visuomotor_v5_ood")

    # 6. C++20 robotd golden-vector parity check (if binary exists)
    if not args.skip_cpp:
        found_cpp = False
        for cand in (
            ROOT / "output" / "robotd_verify.exe",
            ROOT / "build" / "robotd",
            ROOT / "build" / "Release" / "robotd.exe",
        ):
            if cand.is_file():
                found_cpp = True
                steps.append(_run_step(
                    "cpp20_golden_vectors",
                    [str(cand), "--verify-golden", str(ROOT / "tests" / "golden_vectors" / "microduck_golden_vectors.json"), "--require-onnx"],
                ))
                break
        if not found_cpp:
            skipped_steps.append("cpp20_golden_vectors")
    else:
        skipped_steps.append("cpp20_golden_vectors")

    git_sha = ""
    try:
        git_sha = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=str(ROOT), text=True).strip()
    except Exception:
        pass

    all_passed = all(s["passed"] for s in steps) and (args.allow_skip or not skipped_steps)
    manifest = {
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "git_sha": git_sha,
        "platform": platform.platform(),
        "python_version": platform.python_version(),
        "quick_mode": bool(args.quick),
        "allow_skip": bool(args.allow_skip),
        "skipped_steps": skipped_steps,
        "all_passed": all_passed,
        "artifact_sha256": {
            "motion_audit_py": _sha256_file(ROOT / "microduck_brain" / "benchmark" / "motion_audit.py"),
            "v7_student_onnx": _sha256_file(ROOT / "models" / "universal_duckmotion" / "v7_pi_fast" / "universal_duckmotion_v7_pi_fast.onnx"),
            "v7_r39_slew_safe_onnx": _sha256_file(ROOT / "models" / "universal_duckmotion" / "v7_pi_fast" / "universal_duckmotion_v7_r39_slew_safe.onnx"),
            "v7_held_out_bank": _sha256_file(ROOT / "models" / "universal_duckmotion" / "v7_pi_fast" / "universal_mocap_5k_held_out_v7_filtered.npz"),
            "soccer_v5_onnx": _sha256_file(v5_onnx),
            "detector_v2_int8_onnx": _sha256_file(ROOT / "models" / "rk3566_detector_v2" / "head_camera_detector_v2_320_int8.onnx"),
        },
        "steps": steps,
    }
    out_p = Path(args.out)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"\nWrote reproduction manifest -> {out_p} (all_passed={manifest['all_passed']})", flush=True)
    return 0 if manifest["all_passed"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
