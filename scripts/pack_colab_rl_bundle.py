"""Pack a lightweight Google Drive bundle for Colab Microduck RL overflow runs.

Bundles only the source code, scripts, and the 5 queued skill job directories from
``docs/research-wiki/EXPERIMENT_QUEUE.md`` (skipping ``.venv``, old videos, and
multi-GB cached runs) so uploading to Google Drive takes seconds.

Usage:
    python scripts/pack_colab_rl_bundle.py
    python scripts/pack_colab_rl_bundle.py --jobs bow_normal byebye_happy
    python scripts/pack_colab_rl_bundle.py --out output/colab_bundles/microduck_rl_bundle.zip
"""

from __future__ import annotations

import argparse
import json
import os
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DUCKMOTION_REPO = Path(
    os.environ.get(
        "MICRODUCK_DUCKMOTION_REPO",
        r"D:\Codex_Archive\2026-09-04\files-pasted-by-the-user-use",
    )
)

# Exact job directories referenced in docs/research-wiki/EXPERIMENT_QUEUE.md
QUEUE_JOBS: dict[str, dict[str, str]] = {
    "bow_normal": {
        "rel_path": "work/gpu-lane-residual/bow_normal/job",
        "mode": "single_stage",
        "recipe": "standing_v2",
        "skill_name": "bow",
    },
    "byebye_happy": {
        "rel_path": "work/gpu-lane/byebye_happy/job",
        "mode": "single_stage",
        "recipe": "standing_v2",
        "skill_name": "wave",
    },
    "call_normal": {
        "rel_path": "work/gpu-lane/call_normal/job",
        "mode": "single_stage",
        "recipe": "standing_v2",
        "skill_name": "call",
    },
    "g1_jazzwalk": {
        "rel_path": "work/variety-002/g1_jazzwalk",
        "mode": "two_stage",
        "recipe": "stepping_2stage",
        "skill_name": "jazzwalk",
    },
    "g1_karate_kicks13": {
        "rel_path": "work/gpu-lane/g1_karate_kicks13/job",
        "mode": "two_stage",
        "recipe": "stepping_2stage",
        "skill_name": "karate_kicks",
    },
}

SKIP_DIR_NAMES = {
    "__pycache__",
    ".git",
    ".venv",
    ".mypy_cache",
    ".pytest_cache",
    ".ruff_cache",
    "node_modules",
}
SKIP_SUFFIXES = {".pyc", ".pyo", ".mp4", ".mov", ".avi"}


def _add_tree(
    zf: zipfile.ZipFile,
    src_dir: Path,
    arc_prefix: str,
    *,
    skip_videos: bool = True,
) -> tuple[int, int]:
    """Recursively add ``src_dir`` into ``zf`` under ``arc_prefix``."""
    count = 0
    total_bytes = 0
    if not src_dir.exists():
        return count, total_bytes
    for path in sorted(src_dir.rglob("*")):
        if not path.is_file():
            continue
        rel = path.relative_to(src_dir)
        if any(part in SKIP_DIR_NAMES for part in rel.parts):
            continue
        if path.suffix.lower() in SKIP_SUFFIXES and (skip_videos or path.suffix.lower() in {".pyc", ".pyo"}):
            continue
        arcname = f"{arc_prefix}/{rel.as_posix()}"
        zf.write(path, arcname)
        count += 1
        total_bytes += path.stat().st_size
    return count, total_bytes


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--duckmotion-repo",
        type=Path,
        default=DEFAULT_DUCKMOTION_REPO,
        help="Path to local microduck-duckmotion checkout",
    )
    parser.add_argument(
        "--jobs",
        nargs="+",
        choices=sorted(QUEUE_JOBS.keys()),
        default=list(QUEUE_JOBS.keys()),
        help="Which queued jobs from EXPERIMENT_QUEUE.md to bundle",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=ROOT / "output" / "colab_bundles" / "microduck_rl_bundle.zip",
        help="Destination zip path",
    )
    parser.add_argument(
        "--include-assets",
        action="store_true",
        default=True,
        help="Include duckmotion assets/ and provenance/ folders (default: True)",
    )
    args = parser.parse_args(argv)

    duckmotion_repo = args.duckmotion_repo.resolve()
    if not duckmotion_repo.is_dir():
        raise FileNotFoundError(f"microduck-duckmotion repo not found at {duckmotion_repo}")

    out_path = args.out.resolve()
    out_path.parent.mkdir(parents=True, exist_ok=True)

    manifest: dict[str, object] = {
        "duckmotion_source": str(duckmotion_repo),
        "brain_source": str(ROOT),
        "jobs": {},
        "files_added": 0,
        "uncompressed_bytes": 0,
    }

    total_files = 0
    total_bytes = 0

    with zipfile.ZipFile(out_path, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        # 1. Core microduck-duckmotion code + scripts + metadata
        for top_file in ("pyproject.toml", "README.md", "LICENSE", "uv.lock"):
            fp = duckmotion_repo / top_file
            if fp.is_file():
                zf.write(fp, f"microduck-duckmotion/{top_file}")
                total_files += 1
                total_bytes += fp.stat().st_size

        for sub in ("src", "scripts", "assets", "provenance"):
            if sub in ("assets", "provenance") and not args.include_assets:
                continue
            c, b = _add_tree(zf, duckmotion_repo / sub, f"microduck-duckmotion/{sub}")
            total_files += c
            total_bytes += b

        # Include official walker/stand policies needed by quick_skill_gate.py
        official_pol_rel = "work/recovery-official-source-001/app/public/policies"
        if (duckmotion_repo / official_pol_rel).is_dir():
            c, b = _add_tree(zf, duckmotion_repo / official_pol_rel, f"microduck-duckmotion/{official_pol_rel}")
            total_files += c
            total_bytes += b

        # 2. Queued job directories
        jobs_manifest: dict[str, dict[str, object]] = {}
        for job_key in args.jobs:
            meta = QUEUE_JOBS[job_key]
            job_src = duckmotion_repo / meta["rel_path"]
            if not job_src.exists():
                print(f"[warn] Missing job dir for {job_key}: {job_src}")
                continue
            c, b = _add_tree(zf, job_src, f"microduck-duckmotion/{meta['rel_path']}")
            total_files += c
            total_bytes += b
            jobs_manifest[job_key] = {
                **meta,
                "files": c,
                "bytes": b,
            }
            print(f"[pack] {job_key:18s} -> {c:4d} files ({b / 1024 / 1024:6.2f} MiB)")

        # 3. Microduck-brain compiler helper (so Colab can compile self-contained 61->14 ONNX)
        compiler_py = ROOT / "microduck_brain" / "duckmotion_onnx_compiler.py"
        if compiler_py.is_file():
            zf.write(compiler_py, "microduck-brain/microduck_brain/duckmotion_onnx_compiler.py")
            total_files += 1
            total_bytes += compiler_py.stat().st_size

        manifest["jobs"] = jobs_manifest
        manifest["files_added"] = total_files
        manifest["uncompressed_bytes"] = total_bytes
        zf.writestr("bundle_manifest.json", json.dumps(manifest, indent=2) + "\n")

    zip_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"\nCreated Colab RL bundle: {out_path}")
    print(f"  Files: {total_files} | Uncompressed: {total_bytes / 1024 / 1024:.2f} MiB | Zip: {zip_mb:.2f} MiB")
    print("  Next: Upload this zip to Google Drive at: MyDrive/microduck_colab/microduck_rl_bundle.zip")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
