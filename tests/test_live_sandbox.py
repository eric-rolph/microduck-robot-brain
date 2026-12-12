"""Integration tests for the Live Interactive Microduck Sandbox (MuJoCo + Real ONNX Vision + Web Cockpit)."""

from __future__ import annotations

import json
import urllib.request

from microduck_brain.live_sandbox import LiveMicroduckSandbox, LiveSandboxServer


def test_live_sandbox_physics_vision_and_http_cockpit() -> None:
    sandbox = LiveMicroduckSandbox(
        enable_render=True,
        enable_vision_onnx=True,
        enable_gguf=False,
        arena_size=(320, 180),
        eyecam_size=(160, 120),
    )
    server = LiveSandboxServer(sandbox, host="127.0.0.1", port=0)
    try:
        snap = sandbox.step_once(force_render=True)
        assert snap["step_count"] == 1
        assert snap["tower_intact"] == 6
        assert len(snap["tof_matrix"]) == 8
        assert len(snap["tof_matrix"][0]) == 8
        assert "onnx" in snap["vision_backend"] or "rgb" in snap["vision_backend"]

        # Verify interactive commands & arena controls
        msg = sandbox.handle_command("take a bow")
        assert "Queued" in msg
        sandbox.handle_arena_action({"action": "move_ball", "x": 0.42, "y": 0.15})
        sandbox.handle_arena_action({"action": "nudge_duck", "vx": 0.0, "vy": 0.10})
        for _ in range(12):
            snap = sandbox.step_once()
        assert snap["step_count"] == 13
        assert snap["tilt_deg"] < 35.0

        # Verify live HTTP cockpit endpoints (HTML, JSON state, dual JPEG frames, POST command)
        base_url = server.start()
        with urllib.request.urlopen(f"{base_url}/", timeout=5) as r:
            assert r.status == 200
            assert "Microduck Live Interactive Sandbox" in r.read().decode("utf-8")

        with urllib.request.urlopen(f"{base_url}/api/state", timeout=5) as r:
            assert r.status == 200
            data = json.loads(r.read().decode("utf-8"))
            assert data["step_count"] == 13

        for cam_ep in ("/api/frame/arena.jpg", "/api/frame/eyecam.jpg"):
            with urllib.request.urlopen(f"{base_url}{cam_ep}", timeout=5) as r:
                assert r.status == 200
                jpg = r.read()
                assert jpg[:2] == b"\xff\xd8" and len(jpg) > 1000

        req = urllib.request.Request(
            f"{base_url}/api/command",
            data=json.dumps({"command": "what are you doing?"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as r:
            assert r.status == 200
            assert json.loads(r.read().decode("utf-8"))["ok"] is True
    finally:
        server.stop()
        sandbox.close()
