"""Unit and real-physics integration tests for the RSI-evolved DuckMotion + Brain Executive."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from microduck_brain.duckmotion_brain_executive import ExecutiveConfig, DuckMotionBrainExecutive

ROOT = Path(__file__).resolve().parents[1]
RSI_CONFIG_PATH = ROOT / "duckmotion_brain_rsi" / "executive_config.json"

try:
    from duckmotion_brain_rsi.verifier import BamPhysicsPlant, eval_nl_intent_routing
    _ARENA_IMPORT_ERROR: Exception | None = None
except ModuleNotFoundError as exc:  # external/pollen/microduck-arena is gitignored in CI
    BamPhysicsPlant = None  # type: ignore[assignment]
    eval_nl_intent_routing = None  # type: ignore[assignment]
    _ARENA_IMPORT_ERROR = exc

requires_pollen_arena = pytest.mark.skipif(
    _ARENA_IMPORT_ERROR is not None,
    reason=f"Requires local external/pollen/microduck-arena checkout ({_ARENA_IMPORT_ERROR})",
)


def _load_evolved_config() -> ExecutiveConfig:
    data = json.loads(RSI_CONFIG_PATH.read_text(encoding="utf-8"))
    return ExecutiveConfig(**{k: v for k, v in data.items() if k in ExecutiveConfig.__dataclass_fields__})


def test_evolved_nl_and_chained_mission_routing():
    cfg = _load_evolved_config()
    executive = DuckMotionBrainExecutive(cfg)
    if eval_nl_intent_routing is not None:
        passed, acc = eval_nl_intent_routing(executive)
        assert passed is True
        assert acc == 1.0

    steps = executive.parse_mission_steps("Walk to the ball, kick the ball, do a somersault, then bow and wave")
    assert [(s.kind, s.target) for s in steps] == [
        ("APPROACH_BALL", "ball"),
        ("SKILL", "ball_kick_left"),
        ("SKILL", "roulade"),
        ("SKILL", "bow"),
        ("SKILL", "wave"),
    ]


@requires_pollen_arena
def test_evolved_walk_wave_walk_and_slew_limit():
    cfg = _load_evolved_config()
    executive = DuckMotionBrainExecutive(cfg)
    sim = BamPhysicsPlant(seed=77)
    res = executive.execute_walk_skill_walk(sim, "wave")
    assert res["fell"] is False
    assert res["completed"] is True
    assert res["aborts"] == 0
    assert res["max_head_ptp_rad"] >= 0.50
    assert res["post_walk_m"] >= 0.25
    assert sim.peak_action_delta <= cfg.max_action_slew + 1e-4


@requires_pollen_arena
def test_evolved_push_abort_and_recovery():
    cfg = _load_evolved_config()
    executive = DuckMotionBrainExecutive(cfg)
    sim = BamPhysicsPlant(seed=88)
    res = executive.execute_walk_skill_walk(sim, "bow", push_at_skill_tick=45, push_vel=(0.38, 0.18, 1.4))
    assert res["fell"] is False
    assert res["completed"] is True
    assert res["aborts"] >= 1
    assert res["post_walk_m"] >= 0.20
