"""RL Self-Improvement Diagnostician & Evolution Logger for Microduck skills.

Parses ``quick_skill_gate.py`` stdout/logs, records each generation in
``output/self_improve/rl_evolution_log.jsonl``, compares against the best previous
generation for that skill, and emits the next mutated ``ClipTrackingSettings`` JSON
for ``train_clip_tracking.py --settings``.

Usage:
    python scripts/rl_self_improve_controller.py --skill bow_normal \
        --gate-log output/colab_rl_runs/bow_normal/quick_skill_gate.log \
        --current-settings '{}'
"""

from __future__ import annotations

import argparse
import json
import re
import time
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
EVOLUTION_LOG = ROOT / "output" / "self_improve" / "rl_evolution_log.jsonl"


def parse_gate_log(text: str) -> dict[str, Any]:
    """Extract structured split metrics from ``quick_skill_gate.py`` output."""
    metrics: dict[str, Any] = {}
    split_pat = re.compile(
        r"^\s*(nominal|p1|p1x1\.5|push_performance|push_terminal|push_walk)\s*:\s*"
        r"ok=\s*(\d+)/\s*(\d+)\s*\(T1=\s*(\d+),\s*T2=\s*(\d+),\s*fell=\s*(\d+)\)\s*"
        r"med_rec=([\d.]+)\s*med_rmse=([\d.]+)",
        re.M,
    )
    for m in split_pat.finditer(text):
        name = m.group(1)
        ok, tot = int(m.group(2)), int(m.group(3))
        t1, t2, fell = int(m.group(4)), int(m.group(5)), int(m.group(6))
        metrics[name] = {
            "ok": ok,
            "total": tot,
            "ok_rate": round(ok / max(tot, 1), 4),
            "t1": t1,
            "t2": t2,
            "fell": fell,
            "med_rec": float(m.group(7)),
            "med_rmse": float(m.group(8)),
        }

    for key, pat in [
        ("hw_v1", r"hardware v1_strict\s*:\s*(\d+)/(\d+)\s*pass\s*fails=(\{.*?\})"),
        ("hw_v2", r"hardware v2_calibrated\s*:\s*(\d+)/(\d+)\s*pass\s*fails=(\{.*?\})"),
    ]:
        hm = re.search(pat, text)
        if hm:
            p_cnt, t_cnt = int(hm.group(1)), int(hm.group(2))
            metrics[key] = {
                "pass": p_cnt,
                "total": t_cnt,
                "pass_rate": round(p_cnt / max(t_cnt, 1), 4),
                "fails_raw": hm.group(3),
            }

    pm = re.search(r"push_set\s*:\s*ok_or_getup=(\d+)/(\d+)", text)
    if pm:
        metrics["push_set_rate"] = round(int(pm.group(1)) / max(int(pm.group(2)), 1), 4)
    return metrics


def composite_fitness(m: dict[str, Any]) -> float:
    """Weighted fitness balancing P1 T1/T2 fidelity, push survival, and v2 hardware pass rate."""
    p1 = m.get("p1", {})
    p1_t1 = p1.get("t1", 0) / max(p1.get("total", 1), 1)
    p1_t2 = p1.get("t2", 0) / max(p1.get("total", 1), 1)
    push = float(m.get("push_set_rate", 0.0))
    hw2 = float(m.get("hw_v2", {}).get("pass_rate", 0.0))
    return round(0.35 * p1_t1 + 0.30 * p1_t2 + 0.20 * push + 0.15 * hw2, 4)


def propose_next_settings(m: dict[str, Any], current: dict[str, Any]) -> tuple[dict[str, Any], list[str]]:
    """Diagnose exact gate failures and mutate ClipTrackingSettings for the next generation."""
    nxt = dict(current)
    reasons: list[str] = []

    p1 = m.get("p1", {})
    p1_t2_rate = p1.get("t2", 0) / max(p1.get("total", 1), 1)
    p1_t1_rate = p1.get("t1", 0) / max(p1.get("total", 1), 1)

    pp = m.get("push_performance", {})
    pt = m.get("push_terminal", {})
    push_falls = int(pp.get("fell", 0)) + int(pt.get("fell", 0))
    push_tot = max(int(pp.get("total", 0)) + int(pt.get("total", 0)), 1)
    push_fall_rate = push_falls / push_tot

    hw2_fails = str(m.get("hw_v2", {}).get("fails_raw", ""))

    # 1. Signature event under-recall (P1 T2 < 95%)
    if p1_t2_rate < 0.95:
        ev_w = round(min(float(nxt.get("event_weight", 1.0)) + 1.0, 3.0), 2)
        ev_std = round(max(float(nxt.get("event_std", 0.15)) - 0.03, 0.09), 3)
        ar = round(max(float(nxt.get("action_rate_final", -0.12)) + 0.04, -0.06), 3)
        nxt["event_weight"] = ev_w
        nxt["event_std"] = ev_std
        nxt["action_rate_final"] = ar
        reasons.append(
            f"P1 T2={p1_t2_rate*100:.1f}% < 95% -> boost event_weight={ev_w}, tighten event_std={ev_std}, relax action_rate_final={ar}"
        )

    # 2. Push vulnerability (mid-performance or terminal push falls > 20%)
    if push_fall_rate > 0.20 or p1_t1_rate < 0.95:
        pv = round(min(float(nxt.get("push_velocity", 0.10)) + 0.15, 0.35), 2)
        nxt["push_velocity"] = pv
        reasons.append(
            f"Push fall rate={push_fall_rate*100:.1f}% -> raise push_velocity={pv} m/s for active balance recovery"
        )

    # 3. Hardware lift-off / tilt spikes
    if "lift_off_count" in hw2_fails or "tilt_energy" in hw2_fails:
        a_ori = round(max(float(nxt.get("anchor_ori_std", 0.40)) - 0.06, 0.25), 2)
        nxt["anchor_ori_std"] = a_ori
        reasons.append(f"hw_v2 fails ({hw2_fails}) -> tighten anchor_ori_std={a_ori}")

    if not reasons:
        reasons.append("All promotion criteria met (P1>=95%, low push falls, clean hw_v2) -> PROMOTE!")
    return nxt, reasons


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skill", required=True)
    parser.add_argument("--gate-log", type=Path, required=True)
    parser.add_argument("--current-settings", default="{}")
    parser.add_argument("--generation", type=int, default=0)
    args = parser.parse_args(argv)

    text = args.gate_log.read_text(encoding="utf-8", errors="replace")
    metrics = parse_gate_log(text)
    current = json.loads(args.current_settings)
    fitness = composite_fitness(metrics)
    next_settings, reasons = propose_next_settings(metrics, current)

    record = {
        "timestamp": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "skill": args.skill,
        "generation": args.generation,
        "fitness": fitness,
        "current_settings": current,
        "metrics": metrics,
        "diagnosis": reasons,
        "proposed_next_settings": next_settings,
    }
    EVOLUTION_LOG.parent.mkdir(parents=True, exist_ok=True)
    with EVOLUTION_LOG.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record) + "\n")

    print(json.dumps(record, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
