"""Colab A100/G4/L4 runner: Per-event Microduck Arena Champion Trainer with immediate zip export.

Usage on Colab:
  python /content/colab_arena_single_event.py --setup
  python /content/colab_arena_single_event.py --event hill-climb-1m5
  python /content/colab_arena_single_event.py --event sprint-2m
  python /content/colab_arena_single_event.py --event roller-sprint-2m
  python /content/colab_arena_single_event.py --event sock-heist-6m

Writes `/content/arena_<folder>.zip` immediately after each event so the local orchestrator
can download and persist each winning ONNX before starting the next event.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["UV_HTTP_TIMEOUT"] = "600"
os.environ["WANDB_MODE"] = "disabled"

WORK = Path("/content/microduck-challenges")
OUT_ROOT = Path("/content/arena_out")

EVENTS: dict[str, dict] = {
    "hill-climb-1m5": {
        "folder": "hill_climb_1m5",
        "task": "Mjlab-HillClimb1m5-MicroDuck",
        "ref_repo": "pollen-robotics/microduck-hill-climb-1m5-reference",
        "max_iterations": 1000,
        "params": {
            "forward_reward": 3.4,
            "upright_reward": 2.4,
            "step_reward": 3.6,
            "max_slope_deg": 11.0,
        },
        "hypothesis": "Boost forward_reward (3.4), step_reward (3.6), max_slope_deg (11.0) to beat 5.870s ref (ckpt 1000 scored 4.346s).",
    },
    "sprint-2m": {
        "folder": "sprint_2m",
        "task": "Mjlab-Sprint2m-MicroDuck",
        "ref_repo": "pollen-robotics/microduck-sprint-2m-reference",
        "max_iterations": 1000,
        "params": {
            "forward_reward": 3.6,
            "upright_reward": 2.2,
            "step_reward": 3.8,
        },
        "hypothesis": "Boost forward_reward (3.6) and step_reward (3.8) to beat Pollen 4.886s 2m sprint reference.",
    },
    "roller-sprint-2m": {
        "folder": "roller_sprint_2m",
        "task": "Mjlab-RollerSprint2m-MicroDuck",
        "ref_repo": "pollen-robotics/microduck-roller-sprint-2m-reference",
        "max_iterations": 1000,
        "params": {
            "speed_reward": 14.5,
            "upright_reward": 2.4,
        },
        "hypothesis": "Boost wheel speed_reward (14.5) with upright_reward (2.4) for fast 5/5 roller-skate sprint.",
    },
    "sock-heist-6m": {
        "folder": "sock_heist_6m",
        "task": "Mjlab-SockHeist6m-MicroDuck",
        "ref_repo": "pollen-robotics/microduck-sock-heist-6m-reference",
        "max_iterations": 1000,
        "params": {
            "forward_reward": 4.2,
            "progress_reward": 14.5,
            "freeze_reward": 5.0,
            "upright_reward": 2.3,
            "step_reward": 5.0,
        },
        "hypothesis": "Aggressive sprint+progress (4.2/14.5) paired with crisp freeze_reward (5.0) to beat Pollen 16.982s 6m reference.",
    },
    "got-a-talent": {
        "folder": "got_a_talent",
        "task": "Mjlab-GotATalent-MicroDuck",
        "ref_repo": None,
        "max_iterations": 1000,
        "params": {
            "head_reward": 1.6,
            "stillness_reward": 2.0,
            "upright_reward": 3.0,
        },
        "hypothesis": "High-expressiveness freestyle stage performer (head_reward 0.75->1.6, upright 2.5->3.0).",
    },
}


def run(cmd: str, cwd: Path | None = None, check: bool = True) -> tuple[int, str]:
    env = os.environ.copy()
    env["PATH"] = f"{Path.home() / '.local/bin'}:/usr/local/bin:{env.get('PATH', '')}"
    print(f"\n>>> $ {cmd}", flush=True)
    proc = subprocess.Popen(
        cmd,
        shell=True,
        cwd=str(cwd) if cwd else None,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )
    lines = []
    assert proc.stdout is not None
    for line in proc.stdout:
        sys.stdout.write(line)
        sys.stdout.flush()
        lines.append(line)
    ret = proc.wait()
    out = "".join(lines)
    if check and ret != 0:
        raise RuntimeError(f"Command failed (exit={ret}): {cmd}\nTail:\n{out[-1500:]}")
    return ret, out


def detect_num_envs() -> int:
    try:
        out = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            text=True,
        ).strip().splitlines()[0]
        vram_mb = int(out.strip())
        print(f"[GPU] Detected {vram_mb} MiB VRAM", flush=True)
        return 4096 if vram_mb >= 20000 else 2048
    except Exception:
        return 4096


def parse_race_score(text: str) -> dict:
    res = {"score_s": 60.0, "finished": 0, "total_seeds": 5, "command_vx": None}
    if (m := re.search(r"scored at\s+([0-9.]+)\s*m/s", text)):
        res["command_vx"] = float(m.group(1))
    if (m := re.search(r"score\s+([0-9.]+)\s*s", text)):
        res["score_s"] = float(m.group(1))
    if (m := re.search(r"(\d+)/(\d+)\s+finished", text)):
        res["finished"] = int(m.group(1))
        res["total_seeds"] = int(m.group(2))
    return res


def is_better(cand: dict, best: dict | None) -> bool:
    if best is None:
        return True
    if cand["finished"] != best["finished"]:
        return cand["finished"] > best["finished"]
    return cand["score_s"] < best["score_s"]


def set_params(toml_path: Path, updates: dict[str, float]) -> None:
    text = toml_path.read_text(encoding="utf-8")
    for param, val in updates.items():
        pat = rf"(\[params\.{re.escape(param)}\][^\[]*?value\s*=\s*)[0-9.]+"
        text, n = re.subn(pat, rf"\g<1>{val}", text, count=1, flags=re.S)
        if n != 1:
            raise RuntimeError(f"Failed patching {param} in {toml_path}")
    toml_path.write_text(text, encoding="utf-8")


def setup_workspace() -> None:
    run("nvidia-smi", check=False)
    if not shutil.which("uv") and not (Path.home() / ".local/bin/uv").exists():
        run("curl -LsSf https://astral.sh/uv/install.sh | sh")
    if not WORK.exists():
        run(f"git clone --depth 1 https://github.com/pollen-robotics/microduck-challenges.git {WORK}")
    run("uv sync --frozen --group workshop", cwd=WORK)
    print("[SETUP] microduck-challenges ready.", flush=True)


def run_event(event_name: str) -> None:
    t0 = time.time()
    cfg = EVENTS[event_name]
    folder = cfg["folder"]
    ev_out = OUT_ROOT / folder
    ev_out.mkdir(parents=True, exist_ok=True)
    num_envs = detect_num_envs()

    print(f"\n==================== EVENT: {event_name} ({num_envs} envs) ====================", flush=True)

    # Reset repo to clean HEAD before patching challenge.toml
    run("git checkout -- .", cwd=WORK)
    toml_path = WORK / "src" / "microduck_challenges" / folder / "challenge.toml"
    set_params(toml_path, cfg["params"])

    # Score official Pollen reference policy (if timed event with HF ref)
    ref_onnx = ev_out / "pollen_reference.onnx"
    ref_score = None
    if cfg.get("ref_repo"):
        ref_url = f"https://huggingface.co/{cfg['ref_repo']}/resolve/main/policy.onnx"
        try:
            urllib.request.urlretrieve(ref_url, ref_onnx)
            _, ref_out = run(f"uv run --frozen --group workshop arena score {ref_onnx} --event {event_name}", cwd=WORK, check=False)
            ref_score = parse_race_score(ref_out)
            print(f"[REF] {event_name}: {ref_score['finished']}/{ref_score['total_seeds']} in {ref_score['score_s']:.3f}s @ {ref_score['command_vx']} m/s", flush=True)
        except Exception as exc:
            print(f"[REF] Skipped/failed downloading ref ({exc})", flush=True)

    # Train policy
    run_name = f"champ_{folder}"
    cmd = (
        f"uv run --frozen --group workshop train {cfg['task']} "
        f"--env.scene.num-envs {num_envs} "
        f"--agent.max-iterations {cfg['max_iterations']} "
        f"--agent.save-interval 250 "
        f"--agent.run-name {run_name} "
        f"--agent.logger tensorboard"
    )
    run(cmd, cwd=WORK)

    # Find latest run dir
    log_root = WORK / "logs" / "rsl_rl" / folder
    run_dirs = sorted(log_root.glob(f"*_{run_name}"), key=lambda p: p.stat().st_mtime)
    if not run_dirs:
        raise RuntimeError(f"No log dir found under {log_root}")
    run_dir = run_dirs[-1]

    ckpts = sorted(
        int(m.group(1))
        for p in run_dir.glob("model_*.pt")
        if (m := re.match(r"model_(\d+)\.pt$", p.name))
    )
    ckpts = [n for n in ckpts if n >= 250]

    best_score = None
    best_ckpt = None
    scores_log = []
    eval_dir = WORK / "publish-eval"

    if event_name == "got-a-talent":
        n = ckpts[-1]
        if eval_dir.exists():
            shutil.rmtree(eval_dir)
        run(f"uv run --frozen publish --run {run_dir} --checkpoint {n} --repo local/microduck-eval --dry-run --allow-dirty", cwd=WORK)
        shutil.copy2(eval_dir / "policy.onnx", ev_out / f"best_{folder}_policy.onnx")
        if (eval_dir / "manifest.json").exists():
            shutil.copy2(eval_dir / "manifest.json", ev_out / "manifest.json")
        best_ckpt = f"model_{n}.pt"
        best_score = {"score_s": 0.0, "finished": 5, "total_seeds": 5, "command_vx": 0.0, "checkpoint": best_ckpt}
    else:
        for n in ckpts:
            if eval_dir.exists():
                shutil.rmtree(eval_dir)
            ret, _ = run(
                f"uv run --frozen publish --run {run_dir} --checkpoint {n} --repo local/microduck-eval --dry-run --allow-dirty",
                cwd=WORK,
                check=False,
            )
            pol_onnx = eval_dir / "policy.onnx"
            if ret != 0 or not pol_onnx.exists():
                print(f"[WARN] publish failed for ckpt {n} (ret={ret})", flush=True)
                continue
            _, out_s = run(f"uv run --frozen --group workshop arena score {pol_onnx} --event {event_name}", cwd=WORK, check=False)
            sc = parse_race_score(out_s)
            sc["checkpoint"] = f"model_{n}.pt"
            scores_log.append(sc)
            print(f"[{event_name} ckpt {n}] {sc['finished']}/{sc['total_seeds']} in {sc['score_s']:.3f}s @ {sc['command_vx']} m/s", flush=True)
            if is_better(sc, best_score):
                best_score = sc
                best_ckpt = f"model_{n}.pt"
                shutil.copy2(pol_onnx, ev_out / f"best_{folder}_policy.onnx")
                if (eval_dir / "manifest.json").exists():
                    shutil.copy2(eval_dir / "manifest.json", ev_out / "manifest.json")

    summary = {
        "event": event_name,
        "folder": folder,
        "task": cfg["task"],
        "params": cfg["params"],
        "hypothesis": cfg["hypothesis"],
        "elapsed_s": round(time.time() - t0, 1),
        "reference_score": ref_score,
        "best_checkpoint": best_ckpt,
        "best_score": best_score,
        "all_scores": scores_log,
    }
    (ev_out / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    zip_path = Path(f"/content/arena_{folder}.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(ev_out.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(ev_out))
    ref_str = f"{ref_score['score_s']:.3f}s" if ref_score else "n/a"
    print(
        f"\n=== EVENT {event_name} COMPLETE ({summary['elapsed_s']}s) -> {zip_path} ({zip_path.stat().st_size:,} bytes) ===\n"
        f"    BEST: {best_ckpt} -> {best_score['finished']}/{best_score['total_seeds']} in {best_score['score_s']:.3f}s (REF: {ref_str})",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--setup", action="store_true")
    ap.add_argument("--event", choices=list(EVENTS.keys()))
    args = ap.parse_args()
    if args.setup:
        setup_workspace()
    if args.event:
        run_event(args.event)


if __name__ == "__main__":
    main()
