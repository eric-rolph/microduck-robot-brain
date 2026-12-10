"""Contract and inference regression tests across all 5 Microduck Workstreams."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest

from microduck_brain.production_suite import (
    ARENA_CHAMPION_PATHS,
    DEFAULT_EXECUTIVE_V3_GGUF,
    DEFAULT_VISUOMOTOR_V3_ONNX,
    MOUTH_V1_SUITE_PATHS,
    VisuomotorHeadcamController,
    audit_mouth_v1_onnx,
    parse_executive_v3_json,
    verify_gguf_header,
)

ROOT = Path(__file__).resolve().parents[1]


def test_workstream_1_arena_champions_load_and_infer():
    required = ("tug_of_war", "sprint_2m", "roller_sprint_2m", "hill_climb_1m5", "sock_heist_6m", "got_a_talent")
    for key in required:
        path = ARENA_CHAMPION_PATHS[key]
        assert path.exists(), f"Missing Arena champion: {path}"
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        inp = sess.get_inputs()[0]
        obs_dim = int(inp.shape[-1])
        out = sess.run(None, {inp.name: np.zeros((1, obs_dim), dtype=np.float32)})[0]
        assert out.shape[-1] in (14, 15, 16)
        assert np.all(np.isfinite(out))


def test_workstream_2_and_3_dec2026_mouth_v1_suite_contracts():
    assert len(MOUTH_V1_SUITE_PATHS) == 6
    for name, path in MOUTH_V1_SUITE_PATHS.items():
        assert path.exists(), f"Missing mouth-v1 model {name}: {path}"
        info = audit_mouth_v1_onnx(path)
        assert info["valid"] is True, f"Contract failure on {name}: {info}"
        sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        out = sess.run(None, {in_name: np.zeros((1, 65), dtype=np.float32)})[0]
        assert out.shape == (1, 15)
        assert np.all(np.isfinite(out))


def test_workstream_4_visuomotor_headcam_v3_inference():
    assert DEFAULT_VISUOMOTOR_V3_ONNX.exists()
    ctrl = VisuomotorHeadcamController(DEFAULT_VISUOMOTOR_V3_ONNX)
    dummy_rgb = np.zeros((64, 64, 3), dtype=np.uint8)
    dummy_rgb[40:50, 28:38] = [250, 110, 20]  # orange ball patch
    pred = ctrl.predict(dummy_rgb, gyro=[0.0, 0.0, 0.0], grav=[0.0, 0.0, -1.0])
    assert -0.25 <= pred.vx <= 0.50
    assert -0.22 <= pred.vy <= 0.22
    assert -0.80 <= pred.vyaw <= 0.80
    assert np.isfinite(pred.ball_ego_x) and np.isfinite(pred.ball_ego_y)


def test_workstream_5_executive_v3_gguf_binary():
    if not DEFAULT_EXECUTIVE_V3_GGUF.is_file():
        pytest.skip(f"Local ~940 MiB GGUF weights not present in checkout: {DEFAULT_EXECUTIVE_V3_GGUF}")
    gguf_info = verify_gguf_header(DEFAULT_EXECUTIVE_V3_GGUF)
    assert gguf_info["exists"] is True
    assert gguf_info["valid_magic"] is True
    assert gguf_info["bytes"] > 500_000_000  # ~940 MiB Q4_K_M GGUF


def test_workstream_5_executive_v3_gguf_and_json_parser():
    eval_path = ROOT / "models" / "colab_distilled" / "executive_v3" / "executive_slm_eval.json"
    ev = json.loads(eval_path.read_text(encoding="utf-8"))
    assert ev["finetuned_eval"]["exact_match"] == 1.0
    assert ev["finetuned_eval"]["valid_json_rate"] == 1.0

    plan = parse_executive_v3_json(
        '{"steps": [{"kind": "APPROACH_BALL", "target": "ball"}, {"kind": "SKILL", "target": "ball_kick_left"}, {"kind": "SKILL", "target": "bow"}]}'
    )
    assert plan == [
        {"kind": "APPROACH_BALL", "target": "ball"},
        {"kind": "SKILL", "target": "ball_kick_left"},
        {"kind": "SKILL", "target": "bow"},
    ]

    stop_plan = parse_executive_v3_json(
        '{"steps": [{"kind": "WALK", "target": null}, {"kind": "STOP", "target": null}]}'
    )
    assert stop_plan == [{"kind": "STOP", "target": None}]
