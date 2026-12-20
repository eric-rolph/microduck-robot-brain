"""Tests for the turnkey `microduck-video2duck` CLI and HTML/JSON telemetry reporting."""

from __future__ import annotations

import json
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from microduck_brain import video2duck_cli

ROOT = Path(__file__).resolve().parents[1]
DANCE_NPZ = ROOT / "data" / "video2duck" / "musepose_dance_microduck_clip.npz"
DANCE_BVH = ROOT / "data" / "video2duck" / "musepose_dance.bvh"


def test_pyproject_registers_microduck_video2duck_script() -> None:
    data = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    scripts = data["project"]["scripts"]
    assert scripts["microduck-video2duck"] == "microduck_brain.video2duck_cli:main"


def test_cli_preset_dance_dry_run_json() -> None:
    proc = subprocess.run(
        [sys.executable, "-m", "microduck_brain.video2duck_cli", "--preset", "dance", "--dry-run", "--json"],
        cwd=str(ROOT),
        capture_output=True,
        text=True,
        check=True,
        timeout=30,
    )
    payload = json.loads(proc.stdout)
    assert payload["schema"] == "microduck-video2duck-report-v1"
    assert payload["dry_run"] is True
    assert payload["rollout"] is None
    assert payload["source"]["preset"] == "dance"
    assert payload["source"]["input_type"] == "npz"
    assert payload["clip"]["num_frames"] >= 200
    assert payload["clip"]["qpos_shape"][1] == 21
    assert payload["clip"]["finite"] is True
    assert payload["onnx_contract"]["name"] == "universal_duckmotion_v7_pi_fast.onnx"
    assert payload["onnx_contract"]["obs_dim"] == 330
    assert payload["onnx_contract"]["action_dim"] == 15
    assert payload["onnx_contract"]["contract_verified"] is True


def test_cli_preset_tennis_real_mujoco_rollout_and_reports(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out_dir = tmp_path / "tennis_report"
    rc = video2duck_cli.main([
        "--preset",
        "tennis",
        "--max-frames",
        "40",
        "--output-dir",
        str(out_dir),
        "--json",
    ])
    assert rc == 0

    captured = capsys.readouterr()
    payload = json.loads(captured.out)
    assert payload["dry_run"] is False
    assert payload["source"]["preset"] == "tennis"

    rollout = payload["rollout"]
    assert rollout is not None
    assert rollout["frames_target"] == 40
    assert rollout["frames_evaluated"] == 40
    assert rollout["fell"] is False
    assert rollout["completed"] is True
    assert rollout["completion_pct"] == 100.0
    assert 0.0 < rollout["mean_joint_rmse_deg"] < 25.0
    assert rollout["peak_joint_rmse_deg"] >= rollout["mean_joint_rmse_deg"]
    assert len(rollout["per_frame_rmse_deg"]) == 40

    report_json = out_dir / "report.json"
    report_html = out_dir / "report.html"
    assert report_json.is_file()
    assert report_html.is_file()

    disk_json = json.loads(report_json.read_text(encoding="utf-8"))
    assert disk_json["rollout"]["frames_evaluated"] == 40
    assert disk_json["rollout"]["mean_joint_rmse_deg"] == rollout["mean_joint_rmse_deg"]

    html_text = report_html.read_text(encoding="utf-8")
    assert "<!DOCTYPE html>" in html_text
    assert "<svg" in html_text
    assert "Per-Frame Joint Tracking RMSE" in html_text
    assert "PASS" in html_text
    assert "0 Falls (Upright)" in html_text
    assert "UniversalDuckMotionPlayer" in html_text
    assert "Copy Snippet" in html_text
    assert 'href="http' not in html_text
    assert 'src="http' not in html_text


def test_cli_positional_npz_real_rollout(capsys: pytest.CaptureFixture[str]) -> None:
    assert DANCE_NPZ.is_file()
    rc = video2duck_cli.main([str(DANCE_NPZ), "--max-frames", "20", "--json"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["source"]["mode"] == "file"
    assert payload["source"]["input_type"] == "npz"
    assert payload["rollout"]["frames_evaluated"] == 20
    assert payload["rollout"]["fell"] is False
    assert payload["rollout"]["completed"] is True


def test_cli_missing_file_error_handling(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    missing = tmp_path / "missing_clip.npz"
    rc = video2duck_cli.main([str(missing)])
    assert rc == 2
    err = capsys.readouterr().err
    assert "Input file not found" in err
    assert "--preset" in err


def test_cli_invalid_invocation_and_unsupported_extension(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    rc_none = video2duck_cli.main([])
    assert rc_none == 2
    assert "No input provided" in capsys.readouterr().err

    rc_both = video2duck_cli.main(["--preset", "dance", str(DANCE_NPZ)])
    assert rc_both == 2
    assert "not both" in capsys.readouterr().err

    bad_file = tmp_path / "notes.txt"
    bad_file.write_text("hello", encoding="utf-8")
    rc_ext = video2duck_cli.main([str(bad_file)])
    assert rc_ext == 2
    assert "Unsupported input format" in capsys.readouterr().err


def test_cli_mp4_missing_optional_deps_helpful_error(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    fake_mp4 = tmp_path / "clip.mp4"
    fake_mp4.write_bytes(b"\x00\x00\x00\x18ftypmp42")
    monkeypatch.setattr(
        video2duck_cli,
        "_check_video_optional_deps",
        lambda: ["opencv-python (cv2)", "mediapipe"],
    )
    rc = video2duck_cli.main([str(fake_mp4)])
    assert rc == 2
    err = capsys.readouterr().err
    assert "opencv-python" in err
    assert "mediapipe" in err
    assert "pip install opencv-python mediapipe" in err


def test_cli_bvh_dry_run_and_missing_retargeter_message(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    assert DANCE_BVH.is_file()
    rc_dry = video2duck_cli.main([str(DANCE_BVH), "--dry-run", "--json"])
    assert rc_dry == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["dry_run"] is True
    assert payload["source"]["input_type"] == "bvh"
    assert payload["onnx_contract"]["obs_dim"] == 330

    def _raise_missing(*_args: object, **_kwargs: object) -> object:
        raise ModuleNotFoundError("No module named 'microduck_duckmotion'")

    monkeypatch.setattr(video2duck_cli.UniversalDuckMotionPlayer, "retarget_bvh_zero_shot", staticmethod(_raise_missing))
    rc_bvh = video2duck_cli.main([str(DANCE_BVH)])
    assert rc_bvh == 2
    err = capsys.readouterr().err
    assert "BVH zero-shot retargeting" in err
    assert "--preset" in err
