"""Integration tests for the Microduck Interactive Studio (Duck Brain v2 + Prompt-to-Duck + Upload + MP4 Recording)."""

from __future__ import annotations

import json
from pathlib import Path
import urllib.request

from microduck_brain.live_sandbox import LiveMicroduckSandbox, LiveSandboxServer

ROOT = Path(__file__).resolve().parents[1]


def _post_json(url: str, payload: dict) -> dict:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=15) as r:
        assert r.status == 200
        return json.loads(r.read().decode("utf-8"))


def test_live_sandbox_physics_vision_and_http_cockpit(tmp_path: Path) -> None:
    sandbox = LiveMicroduckSandbox(
        enable_render=True,
        enable_vision_onnx=True,
        enable_gguf=False,
        arena_size=(320, 180),
        eyecam_size=(160, 120),
        recordings_dir=tmp_path / "recs",
    )
    server = LiveSandboxServer(sandbox, host="127.0.0.1", port=0)
    try:
        snap = sandbox.step_once(force_render=True)
        assert snap["step_count"] == 1
        assert snap["tower_intact"] == 6
        assert len(snap["tof_matrix"]) == 8
        assert len(snap["tof_matrix"][0]) == 8
        assert "onnx" in snap["vision_backend"] or "rgb" in snap["vision_backend"]

        base_url = server.start()
        with urllib.request.urlopen(f"{base_url}/", timeout=5) as r:
            assert r.status == 200
            assert "Microduck Interactive Studio" in r.read().decode("utf-8")

        # 1. Verify Duck Brain mission, arena nudge, and camera preset
        assert _post_json(f"{base_url}/api/command", {"command": "take a bow"})["ok"] is True
        assert _post_json(f"{base_url}/api/arena", {"action": "move_ball", "x": 0.42, "y": 0.15})["ok"] is True
        assert _post_json(f"{base_url}/api/arena", {"action": "cam_preset", "preset": "wide"})["ok"] is True

        # 2. Verify 1-click MP4 recording + Prompt-to-Duck live choreography
        rec_start = _post_json(f"{base_url}/api/record", {"action": "start"})
        assert rec_start["recording"] is True

        choreo = _post_json(
            f"{base_url}/api/choreography",
            {"prompt": "bow politely, then wave hello", "policy": "v4_pi_fast", "seconds_per_move": 1.5},
        )
        assert choreo["ok"] is True
        assert len(choreo["segments"]) >= 2

        for _ in range(14):
            snap = sandbox.step_once()
        assert snap["motion"] is not None
        assert snap["motion"]["active"] is True
        assert snap["motion"]["frame"] >= 10
        assert snap["recording"] is True
        assert snap["recording_frames"] >= 5

        rec_stop = _post_json(f"{base_url}/api/record", {"action": "stop"})
        assert rec_stop["ok"] is True
        assert rec_stop["saved"] is not None
        mp4_url = rec_stop["saved"]["url"]
        with urllib.request.urlopen(f"{base_url}{mp4_url}", timeout=10) as r:
            assert r.status == 200
            mp4_bytes = r.read()
            assert b"ftyp" in mp4_bytes[:32] and len(mp4_bytes) > 2000

        # 3. Verify drag-and-drop binary upload (.npz)
        sample_npz = ROOT / "data" / "video2duck" / "musepose_dance_microduck_clip.npz"
        assert sample_npz.is_file()
        up_req = urllib.request.Request(
            f"{base_url}/api/upload_motion",
            data=sample_npz.read_bytes(),
            headers={"X-Filename": sample_npz.name, "X-Policy": "v4_pi_fast"},
            method="POST",
        )
        with urllib.request.urlopen(up_req, timeout=15) as r:
            assert r.status == 200
            up_res = json.loads(r.read().decode("utf-8"))
            assert up_res["ok"] is True
            assert up_res["frames"] > 20

        for _ in range(6):
            snap = sandbox.step_once()
        assert snap["motion"] is not None
        assert snap["tilt_deg"] < 40.0

        # 4. Stop choreography & verify live dual JPEGs
        assert _post_json(f"{base_url}/api/choreography", {"action": "stop"})["ok"] is True
        for cam_ep in ("/api/frame/arena.jpg", "/api/frame/eyecam.jpg"):
            with urllib.request.urlopen(f"{base_url}{cam_ep}", timeout=5) as r:
                assert r.status == 200
                jpg = r.read()
                assert jpg[:2] == b"\xff\xd8" and len(jpg) > 1000
    finally:
        server.stop()
        sandbox.close()


def test_live_studio_smooth_mid_move_blending_and_autonomous_somersault() -> None:
    """Verify continuous mid-move blending (< 10 deg/tick seam jump) and real somersault -> bow execution."""
    import numpy as np

    sb = LiveMicroduckSandbox(enable_render=False, enable_vision_onnx=False, enable_gguf=False)
    try:
        # 1. Mid-move transitions: Brain -> Salsa -> Karate -> Bow -> Brain with zero servo snaps
        prev_ctrl = sb._last_applied_ctrl.copy()
        seam_jumps: list[float] = []
        for k in range(260):
            is_seam = k in (15, 85, 155, 225)
            if k == 15:
                sb.play_preset_motion("salsa", policy_key="v4_pi_fast")
            elif k == 85:
                sb.play_preset_motion("karate", policy_key="v4_pi_fast")
            elif k == 155:
                sb.play_preset_motion("bow", policy_key="v4_pi_fast")
            elif k == 225:
                sb.stop_motion_playback()
            snap = sb.step_once()
            dq_deg = float(np.degrees(np.max(np.abs(sb._last_applied_ctrl - prev_ctrl))))
            prev_ctrl = sb._last_applied_ctrl.copy()
            if is_seam:
                seam_jumps.append(dq_deg)
            assert snap["tilt_deg"] < 45.0, f"Lost balance during mid-move blend at tick {k}: {snap['tilt_deg']} deg"
        assert max(seam_jumps) < 10.0, f"Transition seam snap too large: {seam_jumps}"

        # 2. Duck Brain somersault -> upright landing -> autonomous bow (no false cliff preemption!)
        sb.reset_arena()
        sb.handle_command("do a somersault")
        saw_inversion = False
        saw_auto_bow = False
        for _ in range(300):
            snap = sb.step_once()
            if snap["tilt_deg"] > 120.0:
                saw_inversion = True
            if saw_inversion and "Bow" in snap["active_policy"]:
                saw_auto_bow = True
                break
        assert saw_inversion, "Microduck failed to execute the 360-deg somersault (check ToF cliff geometry)."
        assert saw_auto_bow, "Microduck failed to transition into autonomous bow after somersault."
    finally:
        sb.close()
