"""One-command HuggingFace Hub publisher for Microduck Universal DuckMotion models, benchmarks & showcase media.

Usage:
    python hf_release/publish_to_hf.py --repo-id eric-rolph/microduck-universal-duckmotion
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", type=str, default="eric-rolph/microduck-universal-duckmotion")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    files = [
        (ROOT / "hf_release/README.md", "README.md"),
        (ROOT / "NOTICE", "NOTICE"),
        (ROOT / "CITATION.cff", "CITATION.cff"),
        (ROOT / "docs/assets/microduck_hero.gif", "media/microduck_hero.gif"),
        (ROOT / "docs/assets/living_cognitive_strip.png", "media/living_cognitive_strip.png"),
        (ROOT / "docs/assets/duckmotion_story_pip_strip.png", "media/duckmotion_story_pip_strip.png"),
        (ROOT / "docs/assets/red_ball_physics_strip.png", "media/red_ball_physics_strip.png"),
        (ROOT / "docs/assets/v4_vs_v7_breakthrough_strip.png", "media/v4_vs_v7_breakthrough_strip.png"),
        (ROOT / "docs/assets/interactive_studio_lab.png", "media/interactive_studio_lab.png"),
        (ROOT / "models/universal_duckmotion/v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx", "v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx"),
        (ROOT / "models/universal_duckmotion/v7_pi_fast/universal_duckmotion_v7_r39_slew_safe.onnx", "v7_pi_fast/universal_duckmotion_v7_r39_slew_safe.onnx"),
        (ROOT / "models/universal_duckmotion/v7_pi_fast/universal_duckmotion_v7_teacher.onnx", "v7_pi_fast/universal_duckmotion_v7_teacher.onnx"),
        (ROOT / "models/universal_duckmotion/v7_pi_fast/v7_honest_motion_audit.json", "v7_pi_fast/v7_honest_motion_audit.json"),
        (ROOT / "models/universal_duckmotion/v7_pi_fast/v7_panel_benchmark.json", "v7_pi_fast/v7_panel_benchmark.json"),
        (ROOT / "models/universal_duckmotion/v7_pi_fast/v7_side_by_side_comparison.json", "v7_pi_fast/v7_side_by_side_comparison.json"),
        (ROOT / "models/universal_duckmotion/v7_pi_fast/v7_ablation_stateless_h1.onnx", "v7_pi_fast/v7_ablation_stateless_h1.onnx"),
        (ROOT / "models/universal_duckmotion/v7_pi_fast/v7_ablation_stateless_h1_126.onnx", "v7_pi_fast/v7_ablation_stateless_h1_126.onnx"),
        (ROOT / "models/universal_duckmotion/v7_pi_fast/v7_ablation_h1_vs_h5_clean.json", "v7_pi_fast/v7_ablation_h1_vs_h5_clean.json"),
        (ROOT / "models/universal_duckmotion/v7_pi_fast/v7_ablation_stateless_h1_audit.json", "v7_pi_fast/v7_ablation_stateless_h1_audit.json"),
        (ROOT / "models/universal_duckmotion/v7_pi_fast/universal_mocap_5k_held_out_v7_filtered.npz", "v7_pi_fast/universal_mocap_5k_held_out_v7_filtered.npz"),
        (ROOT / "models/colab_distilled/dagger_act_soccer_v5/headcam_act_soccer_policy_v5.onnx", "visuomotor_v5/headcam_act_soccer_policy_v5.onnx"),
        (ROOT / "models/colab_distilled/dagger_act_soccer_v5/visuomotor_ood_eval_v5.json", "visuomotor_v5/visuomotor_ood_eval_v5.json"),
        (ROOT / "models/colab_distilled/dagger_act_soccer_v5/dagger_act_soccer_v5_summary.json", "visuomotor_v5/dagger_act_soccer_v5_summary.json"),
        (ROOT / "models/rk3566_detector_v2/head_camera_detector_v2_320.onnx", "rk3566_detector_v2/head_camera_detector_v2_320.onnx"),
        (ROOT / "models/rk3566_detector_v2/head_camera_detector_v2_320_int8.onnx", "rk3566_detector_v2/head_camera_detector_v2_320_int8.onnx"),
        (ROOT / "models/rk3566_detector_v2/head_camera_detector_v2_rk3566_int8.rknn", "rk3566_detector_v2/head_camera_detector_v2_rk3566_int8.rknn"),
        (ROOT / "models/rk3566_detector_v2/rk3566_detector_manifest.json", "rk3566_detector_v2/rk3566_detector_manifest.json"),
        (ROOT / "models/universal_duckmotion/v3_5k/universal_duckmotion_v3_5k.onnx", "v3_5k/universal_duckmotion_v3_5k.onnx"),
        (ROOT / "models/universal_duckmotion/v3_5k/v3_5k_summary.json", "v3_5k/v3_5k_summary.json"),
        (ROOT / "models/universal_duckmotion/v3_5k/bank_5k_manifest.json", "v3_5k/bank_5k_manifest.json"),
        (ROOT / "models/universal_duckmotion/v3_5k/universal_mocap_5k_held_out.npz", "v3_5k/universal_mocap_5k_held_out.npz"),
        (ROOT / "models/universal_duckmotion/v4_mouth_v1/universal_duckmotion_v4_mouth_v1.onnx", "v4_mouth_v1/universal_duckmotion_v4_mouth_v1.onnx"),
        (ROOT / "models/universal_duckmotion/v4_mouth_v1/universal_duckmotion_v4_pi_fast.onnx", "v4_mouth_v1/universal_duckmotion_v4_pi_fast.onnx"),
        (ROOT / "models/universal_duckmotion/v4_mouth_v1/v4_mouth_v1_summary.json", "v4_mouth_v1/v4_mouth_v1_summary.json"),
        (ROOT / "models/universal_duckmotion/v5_expressive/universal_duckmotion_v5_expressive.onnx", "v5_expressive/universal_duckmotion_v5_expressive.onnx"),
        (ROOT / "models/universal_duckmotion/v5_expressive/v5_expressive_summary.json", "v5_expressive/v5_expressive_summary.json"),
        (ROOT / "models/universal_duckmotion/v5_expressive/expressive_bank_manifest.json", "v5_expressive/expressive_bank_manifest.json"),
        (ROOT / "models/universal_duckmotion/v5_expressive/expressive_bank_held_out.npz", "v5_expressive/expressive_bank_held_out.npz"),
    ]
    present = [(src, dst) for src, dst in files if src.is_file()]
    print(f"Prepared {len(present)} files for {args.repo_id}:")
    for src, dst in present:
        print(f"  {src.relative_to(ROOT)} ({src.stat().st_size:,} B) -> {dst}")
    if args.dry_run:
        return

    from huggingface_hub import CommitOperationAdd, HfApi

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)
    ops = [
        CommitOperationAdd(path_in_repo=dst, path_or_fileobj=str(src))
        for src, dst in present
    ]
    info = api.create_commit(
        repo_id=args.repo_id,
        repo_type="model",
        operations=ops,
        commit_message="Publish Universal DuckMotion v7 sim2real, Visuomotor Soccer v5, RK3566 NPU detector, and clean ND-compliant banks",
    )
    print(f"Committed {len(ops)} files -> {info.commit_url}")
    print(f"Done! https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
