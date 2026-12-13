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

    from huggingface_hub import HfApi

    api = HfApi()
    api.create_repo(repo_id=args.repo_id, repo_type="model", exist_ok=True)
    for src, dst in present:
        api.upload_file(path_or_fileobj=str(src), path_in_repo=dst, repo_id=args.repo_id, repo_type="model")
        print(f"Uploaded -> {args.repo_id}/{dst}")
    print(f"Done! https://huggingface.co/{args.repo_id}")


if __name__ == "__main__":
    main()
