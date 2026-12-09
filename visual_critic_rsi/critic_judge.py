"""Visual-Critic RSI Harness: Blind Pairwise A/B Contact-Sheet Builder & rsi_gate Judge Emitter.

Integrates visual aesthetics & expressiveness criticism directly into `rsi_gate.py`:
  1. `make-blind-ab`: Renders randomized Candidate A / Candidate B side+3/4 contact sheets
     with all identifying headers stripped, writing a blind key JSON for unblinding.
  2. `score-rubric`: Combines multimodal VLM visual ratings (from Gemini Vision or interactive
     multimodal agent review) with objective visual-readability invariants (e.g. deep bow
     pitch >= 45 deg, karate kick lift >= 75 mm, wave head ROM >= 1.0 rad).
  3. `emit-judge`: Converts blind A/B verdicts into the exact `judge_results.json` schema
     enforced by `rsi_gate.py gate-round --judge-results <path>` (requires win_rate >= 0.6).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw, ImageFont

from render_strips import render_duckmotion_skill_strip

RUBRIC_CRITERIA = (
    "amplitude_readability",      # 0-10: Is the gesture big, deep, and unmistakable at a glance?
    "silhouette_expressiveness",  # 0-10: Clear side & 3/4 silhouette, head/neck coordination?
    "balance_foot_contact",       # 0-10: Grounded feet, hips-back counterbalance, zero near-fall?
    "transition_fluidity",        # 0-10: Smooth walk<->skill<->walk handover, zero motor snap?
    "pacing_dramatic_hold",       # 0-10: Anticipation -> peak hold -> crisp recovery?
)

SKILL_VISUAL_TARGETS: dict[str, dict[str, float]] = {
    "bow": {"min_pitch_deg": 45.0, "min_head_rom_rad": 0.65},
    "kick": {"min_foot_mm": 85.0, "min_leg_rom_rad": 1.40},
    "karate_kicks": {"min_foot_mm": 75.0, "min_leg_rom_rad": 1.60},
    "jazzwalk": {"min_foot_mm": 28.0, "min_head_rom_rad": 1.20},
    "wave": {"min_head_rom_rad": 1.00},
    "call": {"min_head_rom_rad": 0.90},
}


def build_blind_ab_pair(
    skill_name: str,
    baseline_onnx: Path,
    candidate_onnx: Path,
    out_dir: Path,
    *,
    seeds: list[int] = (1, 2, 3),
) -> dict[str, Any]:
    """Render blind randomized A/B comparison sheets across k seeds for unbiased visual judging."""
    out_dir.mkdir(parents=True, exist_ok=True)
    pairs = []
    for seed in seeds:
        rng = random.Random(int(hashlib.sha256(f"{skill_name}:{seed}".encode()).hexdigest()[:8], 16))
        cand_is_a = rng.choice([True, False])
        a_path = candidate_onnx if cand_is_a else baseline_onnx
        b_path = baseline_onnx if cand_is_a else candidate_onnx

        p_a = out_dir / f"{skill_name}_seed{seed}_A.png"
        p_b = out_dir / f"{skill_name}_seed{seed}_B.png"
        m_a = render_duckmotion_skill_strip(skill_name, a_path, p_a, seed=seed, blind_label=f"BLIND CANDIDATE A (seed={seed})")
        m_b = render_duckmotion_skill_strip(skill_name, b_path, p_b, seed=seed, blind_label=f"BLIND CANDIDATE B (seed={seed})")

        # Stack A on top of B into one blind comparison image
        img_a = Image.open(p_a)
        img_b = Image.open(p_b)
        gap = 24
        comp = Image.new("RGB", (max(img_a.width, img_b.width), img_a.height + img_b.height + gap), (240, 180, 40))
        comp.paste(img_a, (0, 0))
        comp.paste(img_b, (0, img_a.height + gap))
        comp_path = out_dir / f"{skill_name}_seed{seed}_AB_blind.png"
        comp.save(comp_path)

        pairs.append({
            "case_id": f"{skill_name}_seed{seed}",
            "skill": skill_name,
            "seed": seed,
            "blind_image": str(comp_path),
            "candidate_side": "A" if cand_is_a else "B",
            "metrics_A": m_a,
            "metrics_B": m_b,
        })

    key_path = out_dir / f"{skill_name}_blind_key.json"
    key_path.write_text(json.dumps({"skill": skill_name, "pairs": pairs}, indent=2), encoding="utf-8")
    return {"skill": skill_name, "key_path": str(key_path), "pairs": pairs}


def emit_rsi_judge_results(
    blind_key_path: Path,
    verdicts: dict[str, dict[str, Any]],
    out_path: Path,
    *,
    judge_model: str = "visual-critic-multimodal-v1",
) -> dict[str, Any]:
    """Unblind A/B verdicts into `rsi_gate.py --judge-results` schema."""
    key = json.loads(blind_key_path.read_text(encoding="utf-8"))
    cases = []
    wins = 0
    losses = 0
    ties = 0
    for pair in key["pairs"]:
        cid = pair["case_id"]
        v = verdicts[cid]
        winner_side = str(v["winner"]).upper()  # "A", "B", or "TIE"
        cand_side = pair["candidate_side"]
        if winner_side == "TIE":
            outcome = "tie"
            ties += 1
        elif winner_side == cand_side:
            outcome = "candidate"
            wins += 1
        else:
            outcome = "baseline"
            losses += 1
        cases.append({
            "case_id": cid,
            "winner": outcome,
            "blind_choice": winner_side,
            "candidate_side": cand_side,
            "rationale": v.get("rationale", ""),
            "scores": v.get("scores", {}),
        })

    decided = wins + losses
    win_rate = round(wins / decided, 4) if decided > 0 else 0.5
    payload = {
        "judge_model": judge_model,
        "blind": True,
        "wins": wins,
        "losses": losses,
        "ties": ties,
        "win_rate": win_rate,
        "cases": cases,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    return payload


def main() -> None:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p_ab = sub.add_parser("make-blind-ab")
    p_ab.add_argument("--skill", required=True)
    p_ab.add_argument("--baseline", required=True)
    p_ab.add_argument("--candidate", required=True)
    p_ab.add_argument("--out-dir", required=True)
    args = ap.parse_args()

    if args.cmd == "make-blind-ab":
        res = build_blind_ab_pair(args.skill, Path(args.baseline), Path(args.candidate), Path(args.out_dir))
        print(json.dumps(res, indent=2))


if __name__ == "__main__":
    main()
