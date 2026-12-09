"""Conformance & real-physics end-to-end tests for Robocurve Inspect Robots Microduck adapters."""

from __future__ import annotations

import json
from pathlib import Path
import pytest

inspect_robots = pytest.importorskip("inspect_robots")

from inspect_robots import eval as ir_eval
from inspect_robots.conformance import assert_embodiment_conformant, check_embodiment

from microduck_brain.inspect_robots_adapter import (
    MicroduckRobotdEmbodiment,
    MicroduckSimEmbodiment,
    MicroduckSoccerPolicy,
    make_microduck_soccer_task,
)


def test_microduck_sim_embodiment_passes_robocurve_conformance():
    emb = MicroduckSimEmbodiment(render_cameras=False)
    report = check_embodiment(emb.info)
    assert report.ok, report.summary()
    assert_embodiment_conformant(emb.info)


def test_microduck_robotd_embodiment_passes_robocurve_conformance():
    emb = MicroduckRobotdEmbodiment(endpoint="/tmp/nonexistent_robotd.sock")
    report = check_embodiment(emb.info)
    assert report.ok, report.summary()
    assert_embodiment_conformant(emb.info)


def test_microduck_soccer_end_to_end_inspect_robots_eval(tmp_path: Path):
    emb = MicroduckSimEmbodiment(render_cameras=False, goal_x=1.40)
    if not emb.health().ok:
        pytest.skip(f"Missing Pollen sim assets/policies: {emb.health().summary()}")

    task = make_microduck_soccer_task(max_steps=85)
    policy = MicroduckSoccerPolicy()
    logs = ir_eval(
        task,
        policy=policy,
        embodiment=emb,
        seed=42,
        log_dir=str(tmp_path),
    )
    emb.close()

    assert len(logs) == 1
    log = logs[0]
    assert log.status == "success", f"Eval failed: {log.error}"
    assert log.results.errored_trials == 0
    assert log.results.metrics["success_at_end"] >= 1.0, (
        f"Expected Microduck to score soccer goal in real BAM physics; got metrics={log.results.metrics}"
    )

    # Verify auditable Inspect Robots JSON log was written cleanly
    log_files = list(tmp_path.rglob("*.json"))
    assert len(log_files) >= 1
    payloads = [json.loads(p.read_text(encoding="utf-8")) for p in log_files]
    assert any(
        p.get("configuration", {}).get("task") == "microduck-soccer-goal"
        or p.get("spec", {}).get("task") == "microduck-soccer-goal"
        for p in payloads
    )
