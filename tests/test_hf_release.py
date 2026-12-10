"""Tests for the HuggingFace release kit (model card, publisher dry-run, Space app)."""

from __future__ import annotations

import py_compile
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
HF_DIR = ROOT / "hf_release"


def test_hf_release_files_present_and_compile() -> None:
    for rel in ("README.md", "requirements.txt", "app.py", "publish_to_hf.py"):
        path = HF_DIR / rel
        assert path.is_file(), f"Missing hf_release/{rel}"

    py_compile.compile(str(HF_DIR / "app.py"), doraise=True)
    py_compile.compile(str(HF_DIR / "publish_to_hf.py"), doraise=True)


def test_hf_publish_dry_run_prepares_v3_5k_artifacts() -> None:
    proc = subprocess.run(
        [sys.executable, str(HF_DIR / "publish_to_hf.py"), "--dry-run"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    out = proc.stdout
    assert "Prepared" in out
    assert "universal_duckmotion_v3_5k.onnx" in out
    assert "universal_mocap_5k_held_out.npz" in out
    assert "README.md" in out
