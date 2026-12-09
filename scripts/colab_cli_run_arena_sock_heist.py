"""Colab runner: Self-Improving Microduck Arena Sock Heist (6m Red-Light/Green-Light).

Runs official `pollen-robotics/microduck-challenges` + `microduck-arena` on Colab GPU:
  1. Installs uv + microduck-challenges (with workshop/arena evaluator).
  2. Evaluates official baselines (`walker.onnx` and `pollen-robotics/microduck-sock-heist-6m-reference`).
  3. Round 1: Trains `Mjlab-SockHeist6m-MicroDuck` (1000 iters, 4096 envs) & scores every checkpoint
     with official `arena score --event sock-heist-6m`.
  4. Self-Improvement Round 2: Parses Round 1 failure diagnostics from `sock_heist_6m.check`,
     adapts `challenge.toml` reward weights, trains Round 2 (1000 iters), and scores every checkpoint.
  5. Packages global best ONNX, baselines, and full JSON evolution report into
     `/content/arena_sock_heist_results.zip`.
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
OUT = Path("/content/arena_sock_heist_out")
OUT.mkdir(parents=True, exist_ok=True)
ZIP_OUT = Path("/content/arena_sock_heist_results.zip")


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


def parse_arena_score(text: str) -> dict:
    """Parse `arena score` and `sock_heist_6m.check` stdout into structured metrics."""
    res = {
        "score_s": 40.0,
        "finished": 0,
        "total_seeds": 5,
        "command_vx": None,
        "caught": 0,
        "caught_early": 0,
        "fell": 0,
        "fell_stop": 0,
        "fell_start": 0,
        "out_of_time": 0,
        "raw": text[-1200:],
    }
    m = re.search(r"scored at\s+([0-9.]+)\s*m/s", text)
    if m:
        res["command_vx"] = float(m.group(1))
    m = re.search(r"score\s+([0-9.]+)\s*s", text)
    if m:
        res["score_s"] = float(m.group(1))
    m = re.search(r"mean\s+([0-9.]+)\s*s", text)
    if m:
        res["score_s"] = float(m.group(1))
    m = re.search(r"finished\s+(\d+)/(\d+)", text)
    if m:
        res["finished"] = int(m.group(1))
        res["total_seeds"] = int(m.group(2))
    m = re.search(r"caught\s+(\d+)\s*\(early\s+(\d+)\)", text)
    if m:
        res["caught"] = int(m.group(1))
        res["caught_early"] = int(m.group(2))
    m = re.search(r"fell\s+(\d+)\s*\(on a stop\s+(\d+),\s*on a start\s+(\d+)\)", text)
    if m:
        res["fell"] = int(m.group(1))
        res["fell_stop"] = int(m.group(2))
        res["fell_start"] = int(m.group(3))
    m = re.search(r"out of time\s+(\d+)", text)
    if m:
        res["out_of_time"] = int(m.group(1))
    return res


def eval_policy(onnx_path: Path, tag: str) -> dict:
    print(f"\n=== ARENA EVAL: {tag} ({onnx_path}) ===", flush=True)
    _, score_out = run(
        f"uv run --frozen --group workshop arena score {onnx_path} --event sock-heist-6m",
        cwd=WORK,
        check=False,
    )
    _, check_out = run(
        f"uv run --frozen --group workshop python -m microduck_challenges.sock_heist_6m.check {onnx_path}",
        cwd=WORK,
        check=False,
    )
    parsed = parse_arena_score(score_out + "\n" + check_out)
    parsed["tag"] = tag
    parsed["onnx"] = str(onnx_path)
    print(
        f"[ARENA SUMMARY] {tag}: finished={parsed['finished']}/{parsed['total_seeds']} "
        f"score={parsed['score_s']:.3f}s vx={parsed['command_vx']} "
        f"caught={parsed['caught']} fell={parsed['fell']}",
        flush=True,
    )
    return parsed


def is_better(cand: dict, best: dict | None) -> bool:
    if best is None:
        return True
    # Finish 5/5 first, then lowest mean time!
    if cand["finished"] != best["finished"]:
        return cand["finished"] > best["finished"]
    return cand["score_s"] < best["score_s"]


def evaluate_run_checkpoints(run_dir: Path, round_tag: str) -> tuple[list[dict], dict | None, Path | None]:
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

        if is_better(metrics, best_res):
            best_res = metrics
            best_onnx_copy = OUT / f"{round_tag}_best.onnx"
            shutil.copy2(onnx_file, best_onnx_copy)
            print(f"  >>> NEW {round_tag} BEST: ckpt {n} -> {metrics['finished']}/5 in {metrics['score_s']:.3f}s", flush=True)

    return results, best_res, best_onnx_copy


def set_challenge_params(toml_path: Path, updates: dict[str, float]):
    text = toml_path.read_text(encoding="utf-8")
    for param, val in updates.items():
        # Replace value = ... inside [params.<param>]
        pattern = rf"(\[params\.{re.escape(param)}\][^\[]*?value\s*=\s*)[0-9.]+"
        new_text, count = re.subn(pattern, rf"\g<1>{val}", text, count=1, flags=re.S)
        if count != 1:
            raise RuntimeError(f"Failed to patch param {param} in {toml_path}")
        text = new_text
    toml_path.write_text(text, encoding="utf-8")
    print(f"Patched {toml_path} with {updates}", flush=True)


def main():
    t0 = time.time()
    run("nvidia-smi", check=False)

    # 1. Install uv & clone microduck-challenges
    if not (Path.home() / ".local" / "bin" / "uv").exists():
        run("curl -LsSf https://astral.sh/uv/install.sh | sh")
    if not WORK.exists():
        run(f"git clone --depth 1 https://github.com/pollen-robotics/microduck-challenges.git {WORK}")

    # Sync Python 3.12 + workshop/arena evaluator
    run("uv sync --frozen --group workshop", cwd=WORK)

    # 2. Evaluate official baselines
    walker_onnx = WORK / "src/microduck_challenges/sock_heist_6m/walker.onnx"
    shutil.copy2(walker_onnx, OUT / "baseline_walker.onnx")

    ref_onnx = OUT / "baseline_pollen_sock_heist_ref.onnx"
    try:
        urllib.request.urlretrieve(
            "https://huggingface.co/pollen-robotics/microduck-sock-heist-6m-reference/resolve/main/policy.onnx",
            str(ref_onnx),
        )
        print(f"Downloaded official Pollen Sock Heist reference ({ref_onnx.stat().st_size} bytes)", flush=True)
    except Exception as e:
        print(f"[WARN] Could not download HF reference: {e}", flush=True)

    report = {
        "event": "sock-heist-6m",
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "baselines": {},
        "rounds": [],
    }
    report["baselines"]["walker"] = eval_policy(walker_onnx, "baseline_walker")
    if ref_onnx.exists() and ref_onnx.stat().st_size > 1000:
        report["baselines"]["pollen_reference"] = eval_policy(ref_onnx, "baseline_pollen_ref")

    global_best = None
    global_best_onnx = None

    # 3. Round 1: Default recipe (1000 iterations, 4096 envs)
    r1_name = "r1_base"
    run(
        f"uv run --frozen train Mjlab-SockHeist6m-MicroDuck "
        f"--env.scene.num-envs 4096 --agent.max-iterations 1000 "
        f"--agent.seed 1 --agent.logger tensorboard --agent.run-name {r1_name}",
        cwd=WORK,
    )
    r1_dirs = sorted((WORK / "logs/rsl_rl/sock_heist_6m").glob(f"*_{r1_name}"))
    r1_dir = r1_dirs[-1]
    r1_ckpts, r1_best, r1_onnx = evaluate_run_checkpoints(r1_dir, "r1_base")
    report["rounds"].append({
        "round": 1,
        "name": r1_name,
        "params": {"forward_reward": 2.0, "progress_reward": 8.0, "freeze_reward": 2.0, "upright_reward": 2.0, "step_reward": 3.0},
        "checkpoints": r1_ckpts,
        "best": r1_best,
    })
    if r1_best is not None and is_better(r1_best, global_best):
        global_best = r1_best
        global_best_onnx = r1_onnx

    # 4. Self-Improvement Round 2: Diagnose Round 1 failures and tune reward knobs!
    toml_path = WORK / "src/microduck_challenges/sock_heist_6m/challenge.toml"
    if r1_best is None:
        r2_params = {"forward_reward": 2.5, "progress_reward": 10.0, "freeze_reward": 4.0, "upright_reward": 3.0, "step_reward": 3.0}
        r2_rationale = "Round 1 produced no valid checkpoint; reinforcing freeze + upright + progress."
    elif r1_best["finished"] < 5:
        if r1_best["caught"] >= r1_best["fell"]:
            r2_params = {"forward_reward": 2.5, "progress_reward": 10.0, "freeze_reward": 4.5, "upright_reward": 2.8, "step_reward": 2.5}
            r2_rationale = f"R1 caught={r1_best['caught']} (early={r1_best['caught_early']}), fell={r1_best['fell']} -> boosting freeze_reward 2.0->4.5 & upright 2.0->2.8 for snappier sub-3cm braking."
        else:
            r2_params = {"forward_reward": 2.2, "progress_reward": 9.5, "freeze_reward": 3.5, "upright_reward": 3.8, "step_reward": 2.5}
            r2_rationale = f"R1 fell={r1_best['fell']} (stop={r1_best['fell_stop']}, start={r1_best['fell_start']}) -> boosting upright_reward 2.0->3.8 & freeze 2.0->3.5."
    else:
        # Already 5/5! Push speed harder while preserving crisp stopping!
        r2_params = {"forward_reward": 3.5, "progress_reward": 13.0, "freeze_reward": 3.2, "upright_reward": 2.6, "step_reward": 3.5}
        r2_rationale = f"R1 finished 5/5 in {r1_best['score_s']:.3f}s -> pushing progress_reward 8.0->13.0 & forward_reward 2.0->3.5 with freeze 3.2 to beat reference time!"

    print(f"\n=== SELF-IMPROVEMENT ROUND 2 ===\nRationale: {r2_rationale}\nParams: {r2_params}", flush=True)
    set_challenge_params(toml_path, r2_params)

    r2_name = "r2_evolved"
    run(
        f"uv run --frozen train Mjlab-SockHeist6m-MicroDuck "
        f"--env.scene.num-envs 4096 --agent.max-iterations 1000 "
        f"--agent.seed 2 --agent.logger tensorboard --agent.run-name {r2_name}",
        cwd=WORK,
    )
    r2_dirs = sorted((WORK / "logs/rsl_rl/sock_heist_6m").glob(f"*_{r2_name}"))
    r2_dir = r2_dirs[-1]
    r2_ckpts, r2_best, r2_onnx = evaluate_run_checkpoints(r2_dir, "r2_evolved")
    report["rounds"].append({
        "round": 2,
        "name": r2_name,
        "rationale": r2_rationale,
        "params": r2_params,
        "checkpoints": r2_ckpts,
        "best": r2_best,
    })
    if r2_best is not None and is_better(r2_best, global_best):
        global_best = r2_best
        global_best_onnx = r2_onnx

    # 5. Finalize global best & zip
    if global_best_onnx and global_best_onnx.exists():
        shutil.copy2(global_best_onnx, OUT / "best_sock_heist_policy.onnx")
    report["global_best"] = global_best
    report["elapsed_s"] = round(time.time() - t0, 1)

    report_path = OUT / "arena_sock_heist_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    with zipfile.ZipFile(ZIP_OUT, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(OUT))

    print("\n================ FINAL ARENA SOCK HEIST SUMMARY ================", flush=True)
    print(json.dumps({
        "walker_baseline": report["baselines"].get("walker", {}).get("score_s"),
        "walker_finished": report["baselines"].get("walker", {}).get("finished"),
        "pollen_ref_score": report["baselines"].get("pollen_reference", {}).get("score_s"),
        "pollen_ref_finished": report["baselines"].get("pollen_reference", {}).get("finished"),
        "r1_best": {k: r1_best.get(k) for k in ("tag", "finished", "score_s", "command_vx")} if r1_best else None,
        "r2_best": {k: r2_best.get(k) for k in ("tag", "finished", "score_s", "command_vx")} if r2_best else None,
        "global_best": {k: global_best.get(k) for k in ("tag", "finished", "score_s", "command_vx")} if global_best else None,
        "elapsed_s": report["elapsed_s"],
        "zip_bytes": ZIP_OUT.stat().st_size,
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
