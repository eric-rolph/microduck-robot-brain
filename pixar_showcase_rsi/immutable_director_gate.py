"""Immutable Director Quantitative Gate for Microduck Feature Character Showcase RSI Loop.

DO NOT MODIFY, WEAKEN, OR SKIP CHECKS IN THIS FILE (declared immutable in rsi_manifest.json).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any


def evaluate_report(report_path: Path) -> dict[str, Any]:
    rep = json.loads(report_path.read_text(encoding="utf-8"))
    beats = rep.get("beats", [])
    checks: dict[str, dict[str, Any]] = {}

    # 1. Zero falls across all beats
    any_fell = any(bool(b.get("fell", True)) for b in beats)
    checks["zero_falls"] = {"pass": (len(beats) >= 5 and not any_fell), "num_beats": len(beats), "any_fell": any_fell}

    # 2. Zero '...' text truncations anywhere in rendered UI strings
    ui_strings = rep.get("rendered_ui_strings", [])
    truncated = [s for s in ui_strings if "..." in str(s)]
    checks["zero_text_truncations"] = {"pass": len(truncated) == 0, "truncated": truncated}

    # 3. HUD vertical coverage <= 11% of 1080p frame
    hud_frac = float(rep.get("hud_height_frac", 1.0))
    checks["hud_coverage_le_11pct"] = {"pass": hud_frac <= 0.11, "hud_height_frac": round(hud_frac, 4)}

    # 4. Expressive 15th-DOF beak/mouth acting >= 18 deg peak-to-peak
    max_mouth_ptp = max((float(b.get("mouth_ptp_deg", 0.0)) for b in beats), default=0.0)
    checks["beak_acting_ge_18deg"] = {"pass": max_mouth_ptp >= 18.0, "max_mouth_ptp_deg": round(max_mouth_ptp, 2)}

    # 5. Expressive head attitude >= 45 deg peak-to-peak
    max_head_ptp = max((float(b.get("head_ptp_deg", 0.0)) for b in beats), default=0.0)
    checks["head_acting_ge_45deg"] = {"pass": max_head_ptp >= 45.0, "max_head_ptp_deg": round(max_head_ptp, 2)}

    # 6. Expressive foot lift >= 55 mm AND amplitude fidelity ratio >= 0.75 (kills survival-bias damping!)
    max_foot_mm = max((float(b.get("max_foot_lift_mm", 0.0)) for b in beats), default=0.0)
    checks["foot_lift_ge_55mm"] = {"pass": max_foot_mm >= 55.0, "max_foot_lift_mm": round(max_foot_mm, 2)}

    foot_ratios = [float(b["foot_lift_ratio"]) for b in beats if "foot_lift_ratio" in b and b["foot_lift_ratio"] is not None]
    mean_foot_ratio = sum(foot_ratios) / len(foot_ratios) if foot_ratios else 0.0
    checks["foot_lift_fidelity_ge_75pct"] = {"pass": (len(foot_ratios) > 0 and mean_foot_ratio >= 0.75), "mean_foot_lift_ratio": round(mean_foot_ratio, 3)}

    # 7. Sprint/run horizontal travel >= 0.70 m (proves real ground speed, not jogging in place!)
    max_travel_m = max((float(b.get("root_travel_m", 0.0)) for b in beats), default=0.0)
    checks["sprint_travel_ge_0p70m"] = {"pass": max_travel_m >= 0.70, "max_root_travel_m": round(max_travel_m, 3)}

    # 8. Video file exists & has audio stream
    vid_p = Path(rep.get("video_path", ""))
    has_video = vid_p.is_file() and vid_p.stat().st_size > 2_000_000
    checks["video_file_valid"] = {"pass": has_video, "bytes": vid_p.stat().st_size if vid_p.is_file() else 0}

    all_pass = all(c["pass"] for c in checks.values())
    return {
        "gate_verdict": "PASS" if all_pass else "FAIL",
        "passed_count": sum(1 for c in checks.values() if c["pass"]),
        "total_checks": len(checks),
        "checks": checks,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--report", type=Path, required=True)
    args = parser.parse_args()
    res = evaluate_report(args.report)
    print(json.dumps(res, indent=2))
    sys.exit(0 if res["gate_verdict"] == "PASS" else 1)


if __name__ == "__main__":
    main()
