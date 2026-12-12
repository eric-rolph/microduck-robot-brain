"""Immutable Quantitative Gate for Microduck Autonomous Cognitive Brain RSI Loop.

DO NOT MODIFY, WEAKEN, OR SKIP CHECKS IN THIS FILE (declared immutable in rsi_manifest.json).
Enforces all physical, spatial-reasoning, audio/UX, and storytelling quality invariants.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any


BANNED_DEBUG_SUBSTRINGS = (
    "duckmotion mood",
    "proud_bow",
    "proud_strut",
    "beak_boop",
    "safe_sleep",
    "scan_room",
    "approach_ball",
    "rest_crouch",
    "...",
)


def evaluate_report(report_path: Path) -> dict[str, Any]:
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    checks: dict[str, dict[str, Any]] = {}

    # 1. Zero falls across the entire autonomous rollout
    checks["zero_falls"] = {
        "pass": rep.get("fell") is False,
        "fell": rep.get("fell"),
    }

    # 2. Stayed 100% inside the sunlit blue felt mat
    checks["stayed_on_mat"] = {
        "pass": rep.get("stayed_on_mat") is True,
        "stayed_on_mat": rep.get("stayed_on_mat"),
    }

    # 3. Never stuck staring awkwardly at a wall/arch/post (> 2.5s stalled within 0.35m of obstacle)
    max_stall_s = float(rep.get("max_obstacle_stall_s", 99.0))
    checks["no_arch_or_wall_staring"] = {
        "pass": max_stall_s <= 2.5,
        "max_obstacle_stall_s": round(max_stall_s, 2),
    }

    # 4. Pure-physics horizontal beak boop rolls the red ball >= 20 cm
    boop_cm = float(rep.get("boop_ball_travel_cm", 0.0))
    checks["real_beak_boop_ge_20cm"] = {
        "pass": boop_cm >= 20.0,
        "boop_ball_travel_cm": round(boop_cm, 1),
    }

    # 5. Spatial reasoning: verified open-space clearance check & repositioning before somersault
    repositioned = bool(rep.get("spatial_repositioned_before_somersault", False))
    som_clear = float(rep.get("somersault_launch_clearance_m", 0.0))
    checks["spatial_reposition_before_somersault"] = {
        "pass": repositioned and som_clear >= 0.65,
        "repositioned": repositioned,
        "somersault_launch_clearance_m": round(som_clear, 2),
    }

    # 6. Clean 360-deg somersault inversion & upright landing
    inversions = int(rep.get("inversions", 0))
    checks["clean_somersault_inversion"] = {
        "pass": inversions >= 1,
        "inversions": inversions,
    }

    # 7. Real Universal DuckMotion proud bow executed with tight tracking (<= 8.0 deg RMSE)
    bow_rmse = rep.get("proud_bow_rmse_deg")
    checks["duckmotion_proud_bow_rmse_le_8deg"] = {
        "pass": bow_rmse is not None and float(bow_rmse) <= 8.0,
        "proud_bow_rmse_deg": bow_rmse,
    }

    # 8. Autonomous working-memory follow-through: kicks red ball & smashes >= 3/6 wooden blocks!
    toppled = int(rep.get("toppled_blocks", 0))
    checks["autonomous_tower_smash_ge_3_blocks"] = {
        "pass": toppled >= 3,
        "toppled_blocks": toppled,
    }

    # 9. Zero robotic debug TTS, zero raw enum strings in thoughts/captions, minimal HUD (<= 12% area)
    has_debug_tts = bool(rep.get("used_robot_tts", True))
    hud_area_frac = float(rep.get("hud_area_frac", 1.0))
    shown_texts = [str(s) for s in rep.get("displayed_texts", [])]
    bad_texts = [
        s for s in shown_texts if any(tok in s.lower() for tok in BANNED_DEBUG_SUBSTRINGS)
    ]
    checks["clean_character_ux_and_minimal_hud"] = {
        "pass": (not has_debug_tts) and (hud_area_frac <= 0.12) and (len(bad_texts) == 0),
        "used_robot_tts": has_debug_tts,
        "hud_area_frac": round(hud_area_frac, 4),
        "bad_texts": bad_texts,
    }

    # 10. Live Whisper ASR transcribed & understood all spoken human utterances + valid MP4 exists
    asr_ok = int(rep.get("whisper_parsed_count", 0)) >= 2
    vid_p = Path(rep.get("video_path", ""))
    vid_ok = vid_p.is_file() and vid_p.stat().st_size > 2_000_000
    checks["whisper_asr_and_valid_video"] = {
        "pass": asr_ok and vid_ok,
        "whisper_parsed_count": rep.get("whisper_parsed_count", 0),
        "video_bytes": vid_p.stat().st_size if vid_p.is_file() else 0,
    }

    passed = sum(1 for c in checks.values() if c["pass"])
    total = len(checks)
    return {
        "gate_verdict": "PASS" if passed == total else "FAIL",
        "passed_count": passed,
        "total_checks": total,
        "checks": checks,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--report", type=Path, required=True)
    args = ap.parse_args()
    res = evaluate_report(args.report)
    print(json.dumps(res, indent=2))
    sys.exit(0 if res["gate_verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
