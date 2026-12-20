#!/usr/bin/env python3
"""Publication-honest side-by-side evaluator comparing Universal DuckMotion v7 checkpoints.

Runs two completely unedited canonical harnesses on every candidate ONNX:
  1. Immutable `microduck_brain.benchmark.motion_audit.run_motion_audit` (24 clips x 3 seeds `101,202,303`)
  2. 6-mode hardware-slew stress suite (`--max-slew 0.24`, 24 clips x 3 seeds `101,202,303`):
     `nominal` (unclamped), `slew_024`, `slope_pm5deg`, `slope_8p_6r`, `stress_1a_2deg_40ms`, `stress_lag_60ms`
     reporting overall AND locomotion-only survival, signed net displacement ratio (`sndr`),
     and separate locomotion vs expressive joint RMSE.
"""

from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from microduck_brain.benchmark.motion_audit import _stratified_select_indices, run_honest_motion_audit
from microduck_brain.universal_duckmotion_player import (
    DEFAULT_HELD_OUT_V7_FILTERED_BANK,
    MotionBankIndex,
)
from scripts.run_v7_panel_benchmark import _evaluate_policy_suite

STRESS_MODES_6: tuple[tuple[str, float | None], ...] = (
    ("nominal_unclamped", None),
    ("nominal_slew_024", 0.24),
    ("slope_pm5deg", 0.24),
    ("slope_8p_6r", 0.24),
    ("stress_1a_2deg_40ms", 0.24),
    ("stress_lag_60ms", 0.24),
)


def _sha256_16(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()[:16]


def evaluate_candidate(
    label: str,
    onnx_path: Path,
    *,
    bank_path: Path = DEFAULT_HELD_OUT_V7_FILTERED_BANK,
    seeds: list[int] = [101, 202, 303],
    max_clips: int = 24,
) -> dict[str, Any]:
    if not onnx_path.is_file():
        raise FileNotFoundError(f"Candidate {label} ONNX missing: {onnx_path}")
    sha16 = _sha256_16(onnx_path)
    print(f"\n=== Evaluating {label} ({onnx_path.name}, sha16={sha16}) ===", flush=True)

    # 1. Exact immutable motion_audit.py (strictly unmodified!)
    audit = run_honest_motion_audit(
        onnx_path=onnx_path,
        bank_path=bank_path,
        max_clips=max_clips,
        seeds=list(seeds),
    )

    # 2. Exact 6-mode hardware-slew stress suite (`--max-slew 0.24`)
    filt_bank = MotionBankIndex(bank_path)
    raw_npz = np.load(bank_path, allow_pickle=False)
    cls_map = (
        {str(cid): str(mc) for cid, mc in zip(raw_npz["clip_ids"].tolist(), raw_npz["motion_classes"].tolist())}
        if "motion_classes" in raw_npz
        else {}
    )
    strat_ids = [filt_bank.clip_ids[i] for i in _stratified_select_indices(filt_bank, max_clips=max_clips, max_frames=200)]

    stress_results: dict[str, Any] = {}
    for key, slew in STRESS_MODES_6:
        dr_mode = "nominal" if key in ("nominal_unclamped", "nominal_slew_024") else key
        res = _evaluate_policy_suite(
            onnx_path,
            bank_path,
            clip_ids=strat_ids,
            seeds=seeds,
            dr_mode=dr_mode,
            max_action_slew=slew,
            canonical_cls_map=cls_map,
        )
        stress_results[key] = res
        ov = res["overall"]
        lo = res["locomotion"]
        ex = res["expressive"]
        sndr = (lo.get("signed_net_disp_ratio_clustered") or {}).get("mean", 0.0)
        print(
            f"  [{label}][{key:20s}] surv={ov['survival_rate']:.3f} "
            f"loco_surv={lo['survival_rate']:.3f} sndr={sndr:.3f} "
            f"loco_rmse={lo['mean_all_rmse_deg']:.2f}deg expr_rmse={ex['mean_all_rmse_deg']:.2f}deg",
            flush=True,
        )

    return {
        "label": label,
        "onnx_path": str(onnx_path),
        "sha256_16": sha16,
        "size_kib": round(onnx_path.stat().st_size / 1024.0, 1),
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "immutable_motion_audit": audit,
        "stress_suite_slew024": stress_results,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Evaluate one or more v7 candidate ONNX checkpoints side-by-side.")
    ap.add_argument("--candidate", action="append", required=True, help="Format: label=path/to/model.onnx")
    ap.add_argument("--out-json", type=Path, required=True)
    ap.add_argument("--seeds", default="101,202,303")
    ap.add_argument("--max-clips", type=int, default=24)
    args = ap.parse_args(argv)

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    out_data: dict[str, Any] = {}
    if args.out_json.is_file():
        try:
            out_data = json.loads(args.out_json.read_text(encoding="utf-8"))
        except Exception:
            out_data = {}
    out_data.setdefault("schema", "microduck-v7-side-by-side-v1")
    out_data.setdefault("candidates", {})

    for spec in args.candidate:
        label, path_str = spec.split("=", 1)
        out_data["candidates"][label.strip()] = evaluate_candidate(
            label.strip(),
            Path(path_str.strip()),
            seeds=seeds,
            max_clips=args.max_clips,
        )
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(out_data, indent=2) + "\n", encoding="utf-8")

    print(f"\nSaved side-by-side benchmark -> {args.out_json}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
