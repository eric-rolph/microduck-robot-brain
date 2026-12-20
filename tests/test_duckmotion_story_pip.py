"""Integration tests for Video 04 — Universal DuckMotion Zero-Shot Human-to-Robot Showcase with Synced PiP."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
import pytest

from microduck_brain.universal_duckmotion_player import DEFAULT_UNIVERSAL_V7_PI_ONNX, MotionBankIndex
from scripts.render_duckmotion_story_pip_1080p import (
    BANK_HELD_OUT,
    ROOT,
    ZERO_SHOT_CHAPTERS,
    _find_bvh_for_clip,
    _rollout_zero_shot_clip,
)


def test_video_scripts_import_cleanly_without_imageio_ffmpeg() -> None:
    """Importing showcase scripts and video_studio_utils must succeed even when imageio_ffmpeg is absent."""
    code = (
        "import sys; sys.modules['imageio_ffmpeg'] = None; "
        "import scripts.video_studio_utils; "
        "import scripts.render_duckmotion_story_pip_1080p; "
        "assert 'imageio_ffmpeg' not in sys.modules or sys.modules['imageio_ffmpeg'] is None"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=False,
        timeout=30,
    )
    assert proc.returncode == 0, f"Import failed without imageio_ffmpeg:\n{proc.stderr}"


def test_all_zero_shot_chapters_exist_in_held_out_bank_and_have_bvh() -> None:
    """Every Video 04 chapter must be strictly held-out and map 1:1 to a real Bandai-Namco BVH for the synced PiP."""
    assert len(ZERO_SHOT_CHAPTERS) == 4
    assert BANK_HELD_OUT.is_file(), f"Missing held-out bank NPZ: {BANK_HELD_OUT}"
    bank = MotionBankIndex(BANK_HELD_OUT)
    held_ids = set(bank.clip_ids)
    for ch in ZERO_SHOT_CHAPTERS:
        cid = ch["clip_id"]
        assert cid in held_ids, f"Clip {cid} is not in strictly held-out bank!"

    bvh_root = Path(ROOT) / "data" / "raw_mocap" / "bandai_namco"
    if not bvh_root.is_dir():
        pytest.skip(f"Raw Bandai-Namco mocap BVH directory absent (gitignored in CI): {bvh_root}")

    for ch in ZERO_SHOT_CHAPTERS:
        cid = ch["clip_id"]
        bvh_path = _find_bvh_for_clip(cid)
        assert bvh_path.is_file(), f"Missing matching BVH for {cid}: {bvh_path}"


def test_duckmotion_zero_shot_v7_pure_physics_chapters() -> None:
    """End-to-end 50 Hz pure-physics v7 rollouts verify 100% survival and real travel across unseen locomotion clips."""
    bank = MotionBankIndex(BANK_HELD_OUT)
    for idx, ch in enumerate(ZERO_SHOT_CHAPTERS):
        clip = bank.get_clip(ch["clip_id"])
        ro = _rollout_zero_shot_clip(DEFAULT_UNIVERSAL_V7_PI_ONNX, clip, max_frames=int(ch["max_frames"]))
        assert ro["survived"] is True, f"Chapter {idx + 1} ({ch['clip_id']}) fell!"
        if idx < 3:
            assert ro["net_disp_m"] >= 0.30, f"Locomotion chapter {ch['clip_id']} stalled: {ro['net_disp_m']}m"
        else:
            assert ro["rmse_deg"] < 15.0, f"Expressive bow chapter RMSE too high: {ro['rmse_deg']} deg"
