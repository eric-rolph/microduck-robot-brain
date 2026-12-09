"""Colab runner: Self-Improving Microduck Arena Tug of War Duelist.

Runs official `pollen-robotics/microduck-challenges` + `microduck-arena` on Colab GPU:
  1. Installs uv + microduck-challenges (with workshop/arena evaluator).
  2. Evaluates official `reference.onnx` baseline on `arena score --event tug-of-war`.
  3. Round 1 (Upright Duelist, stay_upright=1.0, pull_reward=4.0):
     Trains `Mjlab-TugOfWar-MicroDuck` (1000 iters, 4096 envs) & scores every checkpoint
     (250, 500, 750, 1000) on official `arena score --event tug-of-war`.
  4. Self-Improvement Round 2 (Full-Contact Power Duelist, stay_upright=0.0, pull_reward=4.5):
     Trains an unconstrained Arena-legal duelist (1000 iters, 4096 envs, seed 2) & scores
     every checkpoint; keeps BOTH the best upright duelist AND overall highest-rated duelist!
  5. Packages winning ONNX models, reference ONNX, and full JSON evolution report into
     `/content/arena_tug_of_war_results.zip`.
"""

import json
import os
import re
import shutil
import subprocess
import sys
import time
import zipfile
from pathlib import Path

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["UV_HTTP_TIMEOUT"] = "600"
os.environ["WANDB_MODE"] = "disabled"

WORK = Path("/content/microduck-challenges")
OUT = Path("/content/arena_tug_of_war_out")
OUT.mkdir(parents=True, exist_ok=True)
ZIP_OUT = Path("/content/arena_tug_of_war_results.zip")


def run(cmd, cwd=None, check=True, env=None):
    merged_env = os.environ.copy()
    local_bin = str(Path.home() / ".local" / "bin")
    merged_env["PATH"] = f"{local_bin}:{merged_env.get('PATH', '')}"
    if env:
        merged_env.update(env)
    print(f"\n>>> $ {cmd}", flush=True)
    proc = subprocess.Popen(
        cmd,
        shell=True,
        cwd=str(cwd) if cwd else None,
        env=merged_env,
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
    output = "".join(lines)
    if check and ret != 0:
        raise RuntimeError(f"Command failed (exit={ret}): {cmd}\nTail:\n{output[-1500:]}")
    return ret, output


def parse_tug_score(text: str) -> dict:
    res = {
        "rating_cm": -999.0,
        "pit_wins": 0,
        "bouts": 5,
        "raw": text[-1200:],
    }
    m = re.search(r"score\s+([+-]?[0-9.]+)\s*cm", text)
    if m:
        res["rating_cm"] = float(m.group(1))
    else:
        m2 = re.search(r"rating\s+([+-]?[0-9.]+)\s*cm", text)
        if m2:
            res["rating_cm"] = float(m2.group(1))
    res["pit_wins"] = len(re.findall(r"pit\b", text.lower()))
    return res


def eval_policy(onnx_path: Path, tag: str) -> dict:
    print(f"\n=== ARENA TUG-OF-WAR EVAL: {tag} ({onnx_path}) ===", flush=True)
    _, score_out = run(
        f"uv run --frozen --group workshop arena score {onnx_path} --event tug-of-war",
        cwd=WORK,
        check=False,
    )
    _, check_out = run(
        f"uv run --frozen --group workshop python -m microduck_challenges.tug_of_war.check {onnx_path} --bouts 5",
        cwd=WORK,
        check=False,
    )
    parsed = parse_tug_score(score_out + "\n" + check_out)
    parsed["tag"] = tag
    parsed["onnx"] = str(onnx_path)
    print(
        f"[ARENA TUG SUMMARY] {tag}: rating={parsed['rating_cm']:+.1f} cm",
        flush=True,
    )
    return parsed


def set_challenge_params(toml_path: Path, updates: dict[str, float]):
    text = toml_path.read_text(encoding="utf-8")
    for param, val in updates.items():
        pattern = rf"(\[params\.{re.escape(param)}\][^\[]*?value\s*=\s*)[0-9.]+"
        new_text, count = re.subn(pattern, rf"\g<1>{val}", text, count=1, flags=re.S)
        if count != 1:
            raise RuntimeError(f"Failed to patch param {param} in {toml_path}")
        text = new_text
    toml_path.write_text(text, encoding="utf-8")
    print(f"Patched {toml_path} with {updates}", flush=True)


def evaluate_run_checkpoints(run_dir: Path, round_tag: str):
    ckpts = sorted(
        [int(m.group(1)) for p in run_dir.glob("model_*.pt") if (m := re.match(r"model_(\d+)\.pt$", p.name))],
    )
    print(f"\nFound checkpoints in {run_dir}: {ckpts}", flush=True)
    results = []
    best_res = None
    best_onnx_copy = None

    for n in ckpts:
        if n == 0:
            continue
        pub_dir = WORK / "publish-eval"
        if pub_dir.exists():
            shutil.rmtree(pub_dir)
        ret, _ = run(
            f"uv run --frozen publish --run {run_dir} --checkpoint {n} --repo local/microduck-eval --dry-run --allow-dirty",
            cwd=WORK,
            check=False,
        )
        onnx_file = pub_dir / "policy.onnx"
        if ret != 0 or not onnx_file.exists():
            print(f"[WARN] Export failed for {round_tag} ckpt {n}", flush=True)
            continue

        metrics = eval_policy(onnx_file, f"{round_tag}_ckpt{n}")
        metrics["checkpoint"] = n
        results.append(metrics)

        if best_res is None or metrics["rating_cm"] > best_res["rating_cm"]:
            best_res = metrics
            best_onnx_copy = OUT / f"{round_tag}_best.onnx"
            shutil.copy2(onnx_file, best_onnx_copy)
            print(f"  >>> NEW {round_tag} BEST: ckpt {n} -> {metrics['rating_cm']:+.1f} cm", flush=True)

    return results, best_res, best_onnx_copy


def main():
    t0 = time.time()
    run("nvidia-smi", check=False)

    if not (Path.home() / ".local" / "bin" / "uv").exists():
        run("curl -LsSf https://astral.sh/uv/install.sh | sh")
    if not WORK.exists():
        run(f"git clone --depth 1 https://github.com/pollen-robotics/microduck-challenges.git {WORK}")

    run("uv sync --frozen --group workshop", cwd=WORK)

    ref_onnx = WORK / "src/microduck_challenges/tug_of_war/reference.onnx"
    shutil.copy2(ref_onnx, OUT / "baseline_reference.onnx")

    report = {
        "event": "tug-of-war",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "baselines": {"reference": eval_policy(ref_onnx, "baseline_reference")},
        "rounds": [],
    }

    toml_path = WORK / "src/microduck_challenges/tug_of_war/challenge.toml"
    global_best = None
    global_best_onnx = None

    # Round 1: Upright walking duelist (Pollen's clean bipedal gait style: stay_upright=1.0, pull=4.0)
    r1_params = {"pull_reward": 4.0, "back_reward": 3.5, "upright_reward": 1.5, "stay_upright": 1.0}
    set_challenge_params(toml_path, r1_params)
    run(
        "uv run --frozen train Mjlab-TugOfWar-MicroDuck "
        "--env.scene.num-envs 4096 --agent.max-iterations 1000 "
        "--agent.seed 1 --agent.logger tensorboard --agent.run-name r1_upright",
        cwd=WORK,
    )
    r1_dir = sorted((WORK / "logs/rsl_rl/tug_of_war").glob("*_r1_upright"))[-1]
    r1_ckpts, r1_best, r1_onnx = evaluate_run_checkpoints(r1_dir, "r1_upright")
    report["rounds"].append({
        "round": 1,
        "name": "r1_upright",
        "params": r1_params,
        "checkpoints": r1_ckpts,
        "best": r1_best,
    })
    if r1_best is not None:
        global_best, global_best_onnx = r1_best, r1_onnx

    # Round 2: Unconstrained Arena Power Duelist (stay_upright=0.0, pull=4.5)
    r2_params = {"pull_reward": 4.5, "back_reward": 3.5, "upright_reward": 0.5, "stay_upright": 0.0}
    set_challenge_params(toml_path, r2_params)
    run(
        "uv run --frozen train Mjlab-TugOfWar-MicroDuck "
        "--env.scene.num-envs 4096 --agent.max-iterations 1000 "
        "--agent.seed 2 --agent.logger tensorboard --agent.run-name r2_power",
        cwd=WORK,
    )
    r2_dir = sorted((WORK / "logs/rsl_rl/tug_of_war").glob("*_r2_power"))[-1]
    r2_ckpts, r2_best, r2_onnx = evaluate_run_checkpoints(r2_dir, "r2_power")
    report["rounds"].append({
        "round": 2,
        "name": "r2_power",
        "params": r2_params,
        "checkpoints": r2_ckpts,
        "best": r2_best,
    })
    if r2_best is not None and (global_best is None or r2_best["rating_cm"] > global_best["rating_cm"]):
        global_best, global_best_onnx = r2_best, r2_onnx

    if global_best_onnx and global_best_onnx.exists():
        shutil.copy2(global_best_onnx, OUT / "best_tug_of_war_policy.onnx")
    report["global_best"] = global_best
    report["elapsed_s"] = round(time.time() - t0, 1)

    (OUT / "arena_tug_of_war_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    with zipfile.ZipFile(ZIP_OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(OUT))

    print("\n================ FINAL ARENA TUG-OF-WAR SUMMARY ================", flush=True)
    print(json.dumps({
        "reference_rating_cm": report["baselines"]["reference"]["rating_cm"],
        "r1_upright_best": {k: r1_best.get(k) for k in ("tag", "rating_cm")} if r1_best else None,
        "r2_power_best": {k: r2_best.get(k) for k in ("tag", "rating_cm")} if r2_best else None,
        "global_best": {k: global_best.get(k) for k in ("tag", "rating_cm")} if global_best else None,
        "elapsed_s": report["elapsed_s"],
        "zip_bytes": ZIP_OUT.stat().st_size,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
