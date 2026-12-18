"""One-command HuggingFace Hub publisher for Microduck Universal DuckMotion models, benchmarks & showcase media.

Usage:
    python hf_release/publish_to_hf.py --repo-id SilentMrE/microduck-universal-duckmotion
"""

from __future__ import annotations

import argparse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo-id", type=str, default="SilentMrE/microduck-universal-duckmotion")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()

    files = [
        (ROOT / "hf_release/README.md", "README.md"),
        (ROOT / "docs/assets/microduck_hero.gif", "media/microduck_hero.gif"),
        (ROOT / "docs/assets/living_cognitive_strip.png", "media/living_cognitive_strip.png"),
        (ROOT / "docs/assets/duckmotion_story_pip_strip.png", "media/duckmotion_story_pip_strip.png"),
        (ROOT / "docs/assets/red_ball_physics_strip.png", "media/red_ball_physics_strip.png"),
        (ROOT / "docs/assets/v4_vs_v7_breakthrough_strip.png", "media/v4_vs_v7_breakthrough_strip.png"),
        (ROOT / "docs/assets/interactive_studio_lab.png", "media/interactive_studio_lab.png"),
        (ROOT / "models/universal_duckmotion/v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx", "v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx"),
        (ROOT / "models/universal_duckmotion/v7_pi_fast/v7_honest_motion_audit.json", "v7_pi_fast/v7_honest_motion_audit.json"),
        (ROOT / "models/universal_duckmotion/v7_pi_fast/v7_panel_benchmark.json", "v7_pi_fast/v7_panel_benchmark.json"),
        (ROOT / "models/universal_duckmotion/v7_pi_fast/v7_ablation_stateless_h1.onnx", "v7_pi_fast/v7_ablation_stateless_h1.onnx"),
        (ROOT / "models/universal_duckmotion/v7_pi_fast/v7_ablation_stateless_h1_audit.json", "v7_pi_fast/v7_ablation_stateless_h1_audit.json"),
        (ROOT / "models/universal_duckmotion/v7_pi_fast/universal_mocap_5k_held_out_v7_filtered.npz", "v7_pi_fast/universal_mocap_5k_held_out_v7_filtered.npz"),
        (ROOT / "models/colab_visuomotor/headcam_act_soccer_policy_v4.onnx", "visuomotor_v4/headcam_act_soccer_policy_v4.onnx"),
        (ROOT / "models/colab_visuomotor/dagger_act_soccer_v4_summary.json", "visuomotor_v4/dagger_act_soccer_v4_summary.json"),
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
        commit_message="Promote Universal DuckMotion v7_r16_unified (Honest Gate PASS) & matched H-1 ablation",
    )
    print(f"Committed {len(ops)} files -> {info.commit_url}")
    print(f"Done! https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
