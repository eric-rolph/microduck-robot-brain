"""Fetch and locally retarget Ubisoft LAFAN1 BVH clips for personal research (CC BY-NC-ND 4.0 compliant).

Ubisoft's LAFAN1 motion capture dataset is licensed under CC BY-NC-ND 4.0 (NoDerivatives), which
forbids public redistribution of retargeted `.npz` derivative files. Therefore, all public `.npz`
bundles in this repository and on Hugging Face omit LAFAN1 clips (`51` Bandai-Namco + G1 clips).

Researchers who accept Ubisoft's license terms may run this script locally to download the
original upstream LAFAN1 BVH archive and retarget it into Microduck's 14-DOF format:

    python scripts/fetch_and_retarget_lafan1.py --accept-lafan1-cc-by-nc-nd --bvh-dir /path/to/lafan1_bvh --out output/lafan1_local_retargeted.npz
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import subprocess
import sys
from typing import Any

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

LAFAN1_REPO_URL = "https://github.com/ubisoft/ubisoft-laforge-animation-dataset.git"


def strip_lafan1_from_bank(src_npz: Path, dst_npz: Path | None = None) -> dict[str, Any]:
    """Remove all `lafan*` clips from a motion bank `.npz` while preserving exact schema and offsets."""
    dst = dst_npz or src_npz
    with np.load(src_npz, allow_pickle=False) as raw:
        keys = list(raw.files)
        clip_ids = [str(x) for x in raw["clip_ids"].tolist()]
        offsets = raw["clip_offsets"].astype(np.int64)
        keep_idx = [i for i, cid in enumerate(clip_ids) if not cid.lower().startswith("lafan")]
        removed = len(clip_ids) - len(keep_idx)

        frame_keys = [k for k in keys if raw[k].ndim >= 1 and raw[k].shape[0] == int(offsets[-1])]
        clip_keys = [k for k in keys if k != "clip_offsets" and k not in frame_keys and raw[k].ndim >= 1 and raw[k].shape[0] == len(clip_ids)]
        other_keys = [k for k in keys if k not in frame_keys and k not in clip_keys and k != "clip_offsets"]

        new_arrays: dict[str, Any] = {}
        new_offsets = [0]
        chunks_by_key: dict[str, list[np.ndarray]] = {k: [] for k in frame_keys}
        for i in keep_idx:
            s, e = int(offsets[i]), int(offsets[i + 1])
            for fk in frame_keys:
                chunks_by_key[fk].append(raw[fk][s:e])
            new_offsets.append(new_offsets[-1] + (e - s))
        for fk in frame_keys:
            new_arrays[fk] = np.concatenate(chunks_by_key[fk], axis=0) if chunks_by_key[fk] else raw[fk][:0]
        new_arrays["clip_offsets"] = np.asarray(new_offsets, dtype=np.int64)
        for ck in clip_keys:
            new_arrays[ck] = raw[ck][keep_idx]
        for ok in other_keys:
            new_arrays[ok] = raw[ok]

    dst.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, **new_arrays)
    return {
        "bank": str(dst),
        "input_clips": len(clip_ids),
        "retained_clips": len(keep_idx),
        "removed_lafan1_clips": removed,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Local-only LAFAN1 fetch & Microduck retargeter (CC BY-NC-ND 4.0)")
    parser.add_argument(
        "--accept-lafan1-cc-by-nc-nd",
        action="store_true",
        help="Confirm you accept Ubisoft LAFAN1's CC BY-NC-ND 4.0 license for non-commercial local research.",
    )
    parser.add_argument("--clone-dir", type=Path, default=ROOT / "output" / "lafan1_upstream")
    parser.add_argument("--bvh-dir", type=Path, default=None, help="Existing local folder containing LAFAN1 .bvh files")
    parser.add_argument("--out", type=Path, default=ROOT / "output" / "lafan1_local_retargeted.npz")
    parser.add_argument("--max-clips", type=int, default=40)
    args = parser.parse_args(argv)

    if not args.accept_lafan1_cc_by_nc_nd:
        print(
            "Refusing to fetch/retarget LAFAN1 without explicit license acknowledgement.\n"
            "Review https://github.com/ubisoft/ubisoft-laforge-animation-dataset (CC BY-NC-ND 4.0) "
            "and re-run with --accept-lafan1-cc-by-nc-nd."
        )
        return 2

    bvh_root = args.bvh_dir
    if bvh_root is None:
        if not args.clone_dir.exists():
            subprocess.run(["git", "clone", "--depth", "1", LAFAN1_REPO_URL, str(args.clone_dir)], check=True)
        bvh_root = args.clone_dir

    bvhs = sorted(bvh_root.rglob("*.bvh"))[: args.max_clips]
    if not bvhs:
        print(f"No .bvh files found under {bvh_root}. Extract lafan1.zip inside {bvh_root} first.")
        return 1

    from microduck_brain.universal_duckmotion_player import UniversalDuckMotionPlayer

    qpos_l, qvel_l, grav_l, fz_l, fc_l, rvel_l = [], [], [], [], [], []
    clip_ids, cats = [], []
    offsets = [0]
    for p in bvhs:
        traj = UniversalDuckMotionPlayer.retarget_bvh_zero_shot(p, max_dur_s=10.0)
        n = traj.qpos.shape[0]
        qpos_l.append(traj.qpos.astype(np.float32))
        qvel_l.append(traj.qvel_j.astype(np.float32))
        grav_l.append(traj.grav_ref.astype(np.float32))
        fz_l.append(traj.foot_z_ref.astype(np.float32))
        fc_l.append(
            traj.foot_contact_ref.astype(np.float32)
            if traj.foot_contact_ref is not None
            else (traj.foot_z_ref < 0.018).astype(np.float32)
        )
        rvel_l.append(traj.root_vel_local.astype(np.float32))
        clip_ids.append(f"lafan_{p.stem}")
        cats.append("lafan_local")
        offsets.append(offsets[-1] + n)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.out,
        qpos=np.concatenate(qpos_l, axis=0),
        qvel_j=np.concatenate(qvel_l, axis=0),
        grav_ref=np.concatenate(grav_l, axis=0),
        foot_z_ref=np.concatenate(fz_l, axis=0),
        foot_contact_ref=np.concatenate(fc_l, axis=0),
        root_vel_local=np.concatenate(rvel_l, axis=0),
        clip_offsets=np.asarray(offsets, dtype=np.int64),
        clip_ids=np.asarray(clip_ids),
        categories=np.asarray(cats),
    )
    print(json.dumps({"retargeted_clips": len(clip_ids), "output": str(args.out)}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
