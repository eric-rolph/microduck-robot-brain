"""Colab Slot 1 runner: Full Microduck Arena Sweep (hill-climb-1m5 -> sprint-2m -> roller-sprint-2m).

Trains 3 official Microduck Arena challenges sequentially on Colab GPU using
`pollen-robotics/microduck-challenges` + official `arena score` evaluator:
  1. hill-climb-1m5   (8 deg steep ramp; official ref = 5.866s @ ckpt 1000)
  2. sprint-2m        (2 m flat sprint; official ref = 4.883s @ ckpt 1000)
  3. roller-sprint-2m (2 m roller-skate sprint)

For each challenge:
  - Downloads and scores Pollen's official HF reference policy on `arena score`.
  - Runs 1,500 iterations (4,096 envs, checkpoints every 250 iters) with competitive knobs.
  - Exports & scores EVERY checkpoint (250..1500) on official `arena score` (5 perturbed seeds).
  - Keeps the #1 best ONNX per event (5/5 finishes first, then fastest mean time).
  - Updates `/content/arena_sweep_results.zip` after each completed challenge.
"""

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
OUT = Path("/content/arena_sweep_out")
OUT.mkdir(parents=True, exist_ok=True)
ZIP_OUT = Path("/content/arena_sweep_results.zip")

CHALLENGES = [
    {
        "event": "hill-climb-1m5",
        "folder": "hill_climb_1m5",
        "task": "Mjlab-HillClimb1m5-MicroDuck",
        "ref_repo": "pollen-robotics/microduck-hill-climb-1m5-reference",
        "max_iterations": 1500,
        "params": {
            "forward_reward": 3.2,
            "upright_reward": 2.4,
            "step_reward": 3.5,
            "max_slope_deg": 11.0,
        },
        "hypothesis": "Boost forward_reward (2.0->3.2), step_reward (3.0->3.5), max_slope_deg (10->11) to beat Pollen 5.866s 8-deg ramp reference.",
    },
    {
        "event": "sprint-2m",
        "folder": "sprint_2m",
        "task": "Mjlab-Sprint2m-MicroDuck",
        "ref_repo": "pollen-robotics/microduck-sprint-2m-reference",
        "max_iterations": 1500,
        "params": {
            "forward_reward": 3.5,
            "upright_reward": 2.2,
            "step_reward": 3.6,
        },
        "hypothesis": "Boost forward_reward (2.0->3.5) and step_reward (3.0->3.6) to beat Pollen 4.883s 2m sprint reference.",
    },
    {
        "event": "roller-sprint-2m",
        "folder": "roller_sprint_2m",
        "task": "Mjlab-RollerSprint2m-MicroDuck",
        "ref_repo": "pollen-robotics/microduck-roller-sprint-2m-reference",
        "max_iterations": 1500,
        "params": {
            "speed_reward": 14.0,
            "upright_reward": 2.4,
        },
        "hypothesis": "Boost wheel speed_reward (10->14) with upright_reward (2.0->2.4) for fast 5/5 roller-skate sprint.",
    },
]


def run(cmd, cwd=None, check=True):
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


def parse_race_score(text: str) -> dict:
    res = {"score_s": 60.0, "finished": 0, "total_seeds": 5, "command_vx": None, "raw": text[-1000:]}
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


def set_params(toml_path: Path, updates: dict[str, float]):
    text = toml_path.read_text(encoding="utf-8")
    for param, val in updates.items():
        pat = rf"(\[params\.{re.escape(param)}\][^\[]*?value\s*=\s*)[0-9.]+"
        text, n = re.subn(pat, rf"\g<1>{val}", text, count=1, flags=re.S)
        if n != 1:
            raise RuntimeError(f"Failed patching {param} in {toml_path}")
    toml_path.write_text(text, encoding="utf-8")


def write_zip():
    with zipfile.ZipFile(ZIP_OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(OUT))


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
        return 2048


def main():
    t0 = time.time()
    run("nvidia-smi", check=False)
    num_envs = detect_num_envs()
    print(f"[CONFIG] Using num_envs={num_envs}", flush=True)

    if shutil.which("uv") is None:
        run("python3 -m pip install -q uv")
    if not WORK.exists():
        run(f"git clone --depth 1 https://github.com/pollen-robotics/microduck-challenges.git {WORK}")

    run("uv sync --frozen --group workshop", cwd=WORK)

    report = {
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "events": {},
    }

    for ch in CHALLENGES:
        ev = ch["event"]
        folder = ch["folder"]
        ev_out = OUT / folder
        ev_out.mkdir(parents=True, exist_ok=True)
        print(f"\n==================== EVENT: {ev} ====================", flush=True)

        ref_onnx = ev_out / "pollen_reference.onnx"
        ref_metrics = None
        try:
            urllib.request.urlretrieve(
                f"https://huggingface.co/{ch['ref_repo']}/resolve/main/policy.onnx",
                str(ref_onnx),
            )
            _, out = run(f"uv run --frozen --group workshop arena score {ref_onnx} --event {ev}", cwd=WORK, check=False)
            ref_metrics = parse_race_score(out)
            print(f"[REF] {ev}: {ref_metrics['finished']}/5 in {ref_metrics['score_s']:.3f}s @ {ref_metrics['command_vx']} m/s", flush=True)
        except Exception as e:
            print(f"[WARN] Ref download/score failed for {ev}: {e}", flush=True)

        toml_path = WORK / f"src/microduck_challenges/{folder}/challenge.toml"
        set_params(toml_path, ch["params"])

        run_name = f"ev_{folder}"
        run(
            f"uv run --frozen train {ch['task']} "
            f"--env.scene.num-envs {num_envs} --agent.max-iterations {ch['max_iterations']} "
            f"--agent.seed 1 --agent.logger tensorboard --agent.run-name {run_name}",
            cwd=WORK,
        )

        run_dir = sorted((WORK / f"logs/rsl_rl/{folder}").glob(f"*_{run_name}"))[-1]
        ckpts = sorted(
            int(m.group(1)) for p in run_dir.glob("model_*.pt") if (m := re.match(r"model_(\d+)\.pt$", p.name))
        )
        ckpt_results = []
        best_res = None
        for n in ckpts:
            if n == 0:
                continue
            pub = WORK / "publish-eval"
            if pub.exists():
                shutil.rmtree(pub)
            ret, _ = run(
                f"uv run --frozen publish --run {run_dir} --checkpoint {n} --repo local/microduck-eval --dry-run --allow-dirty",
                cwd=WORK,
                check=False,
            )
            onnx_f = pub / "policy.onnx"
            if ret != 0 or not onnx_f.exists():
                continue
            _, sc_out = run(f"uv run --frozen --group workshop arena score {onnx_f} --event {ev}", cwd=WORK, check=False)
            metrics = parse_race_score(sc_out)
            metrics["checkpoint"] = n
            ckpt_results.append(metrics)
            print(f"[{ev} ckpt {n}] {metrics['finished']}/5 in {metrics['score_s']:.3f}s @ {metrics['command_vx']} m/s", flush=True)
            if is_better(metrics, best_res):
                best_res = metrics
                shutil.copy2(onnx_f, ev_out / f"best_{folder}.onnx")

        report["events"][ev] = {
            "hypothesis": ch["hypothesis"],
            "params": ch["params"],
            "reference": ref_metrics,
            "checkpoints": ckpt_results,
            "best": best_res,
            "beat_reference": (
                best_res is not None
                and ref_metrics is not None
                and is_better(best_res, ref_metrics)
            ),
        }
        report["elapsed_s"] = round(time.time() - t0, 1)
        (OUT / "arena_sweep_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
        write_zip()

    print("\n================ FINAL ARENA SWEEP SUMMARY ================", flush=True)
    for ev, info in report["events"].items():
        r = info.get("reference") or {}
        b = info.get("best") or {}
        print(
            f"  {ev:18s} | ref={r.get('score_s')}s ({r.get('finished')}/5) "
            f"| ours={b.get('score_s')}s ({b.get('finished')}/5 @ ckpt {b.get('checkpoint')}) "
            f"| beat_ref={info.get('beat_reference')}",
            flush=True,
        )


if __name__ == "__main__":
    main()
