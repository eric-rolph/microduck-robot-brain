"""Comprehensive adversarial test suite for all 7 Microduck ecosystem upgrades."""

from __future__ import annotations

import json
from pathlib import Path
import subprocess
import urllib.error
import urllib.request

import mujoco
import numpy as np
import onnxruntime
import pytest
import torch

from duckmotion_factory.bank_physics_filter import (
    JOINT_LOWER_14,
    JOINT_UPPER_14,
    MAX_DUCK_LIN_VEL_MPS,
    filter_and_process_clip,
    filter_motion_bank,
)
from duckmotion_factory.universal_duckmotion_v7_task import (
    ACT_DIM_V7,
    HISTORY_LEN_V7,
    OBS_DIM_V7,
    ProprioHistoryBuffer,
    build_v7_observation_numpy,
    compute_root_drift_m,
)
from microduck_brain.benchmark.motion_audit import (
    _stratified_select_indices,
    compute_contact_and_swing_f1,
    evaluate_honest_gate,
    format_motion_audit_latex,
    format_motion_audit_markdown,
    run_honest_motion_audit,
)
from microduck_brain.benchmark.suite import main as bench_main
from microduck_brain.dagger_soccer import (
    ACT_DIM_SOCCER,
    CHUNK_SIZE_SOCCER,
    IMG_H,
    IMG_W,
    PROPRIO_DIM_SOCCER,
    ActSoccerController,
    ActVisuomotorSoccerPolicy,
    TemporalActionEnsembler,
    augment_rgb_photometric,
    collect_dagger_rollout_episode,
    export_act_soccer_onnx,
    make_action_chunks,
)
from microduck_brain.emotions import (
    ABS_HEAD_LIMITS_RAD,
    IDX_HEAD_PITCH,
    IDX_MOUTH,
    IDX_NECK_PITCH,
    MAX_MOUTH_RAD,
    ClosedLoopEmotionOverlay,
    EmotionLibrary,
    load_emotion_json,
)
from microduck_brain.golden_vectors import generate_golden_vectors, verify_golden_vectors_python
from microduck_brain.live_sandbox import (
    SANDBOX_HTML,
    STUDIO_ENVIRONMENTS,
    LiveMicroduckSandbox,
    LiveSandboxServer,
    build_sandbox_mujoco_model,
)
from microduck_brain.rk3566_support import (
    PollenJsonRpcClient,
    PollenRobotdContract,
    RK3566HardwareProfile,
    generate_rknn_conversion_script,
)
from microduck_brain.universal_duckmotion_player import (
    DEFAULT_HELD_OUT_5K_BANK,
    MotionBankIndex,
    UniversalDuckMotionPlayer,
)
from microduck_brain.world_loader import (
    discover_custom_worlds,
    load_custom_world,
    parse_obj_group_aabbs,
    resolve_safe_world_dir,
)

ROOT = Path(__file__).resolve().parents[1]


# --- 1. Universal DuckMotion v7 ---
def test_v7_physics_filter_and_history_idempotence() -> None:
    # Verify ProprioHistoryBuffer is strictly read-only on flattened() (zero actor/critic double-push!)
    hb = ProprioHistoryBuffer(num_envs=2)
    t0 = torch.ones((2, 51), dtype=torch.float32) * 1.0
    t1 = torch.ones((2, 51), dtype=torch.float32) * 2.0
    hb.reset_envs(torch.tensor([0, 1]), t0)
    hb.push_tick(t1)
    read_a = hb.flattened().clone()
    read_b = hb.flattened().clone()
    assert torch.equal(read_a, read_b)
    # Oldest 4 slots = 1.0, newest slot = 2.0
    assert float(read_a[0, 0]) == pytest.approx(1.0)
    assert float(read_a[0, -1]) == pytest.approx(2.0)

    # Froude velocity scaling + NaN rejection
    n = 60
    qpos = np.zeros((n, 21), dtype=np.float32)
    qpos[:, 0] = np.linspace(0.0, 3.0, n)
    qvel = np.zeros((n, 14), dtype=np.float32)
    grav = np.tile(np.array([0.0, 0.0, -1.0], dtype=np.float32), (n, 1))
    fz = np.zeros((n, 2), dtype=np.float32)
    fz[::4, 0] = 0.03
    rvel = np.tile(np.array([2.5, 0.0, 0.0], dtype=np.float32), (n, 1))
    proc, rep = filter_and_process_clip(
        clip_id="sprint_fast", source_set="test", category="run",
        qpos=qpos, qvel_j=qvel, grav_ref=grav, foot_z_ref=fz, root_vel_local=rvel,
    )
    assert proc is not None and rep.retained and rep.motion_class == "locomotion"
    assert float(np.max(np.abs(proc["root_vel_local"][:, 0]))) <= MAX_DUCK_LIN_VEL_MPS * 1.16

    qpos_bad = qpos.copy()
    qpos_bad[5, 0] = np.nan
    proc_bad, rep_bad = filter_and_process_clip(
        clip_id="nan_clip", source_set="test", category="bad",
        qpos=qpos_bad, qvel_j=qvel, grav_ref=grav, foot_z_ref=fz, root_vel_local=rvel,
    )
    assert proc_bad is None and not rep_bad.retained and rep_bad.reject_reason == "non_finite_values"
    # Strict RFC 8259 JSON (no Infinity/NaN tokens!)
    json.dumps(rep_bad.__dict__, allow_nan=False)

    # Diagonal velocity spike MUST satisfy Euclidean norm <= MAX_DUCK_LIN_VEL_MPS * 1.15
    rvel_diag = np.tile(np.array([2.5, 2.5, 0.0], dtype=np.float32), (n, 1))
    proc_d, rep_d = filter_and_process_clip(
        clip_id="diag_sprint", source_set="test", category="run",
        qpos=qpos, qvel_j=qvel, grav_ref=grav, foot_z_ref=fz, root_vel_local=rvel_diag,
    )
    assert proc_d is not None and rep_d.retained
    assert float(np.max(np.linalg.norm(proc_d["root_vel_local"][:, :2], axis=1))) <= MAX_DUCK_LIN_VEL_MPS * 1.15 + 1e-4

    # qpos XY teleport with small rvel MUST still be Froude-scaled!
    qpos_xy_fast = qpos.copy()
    qpos_xy_fast[:, 0] = np.linspace(0.0, 12.0, n)
    rvel_small = np.tile(np.array([0.1, 0.0, 0.0], dtype=np.float32), (n, 1))
    proc_xy, rep_xy = filter_and_process_clip(
        clip_id="xy_fast", source_set="test", category="run",
        qpos=qpos_xy_fast, qvel_j=qvel, grav_ref=grav, foot_z_ref=fz, root_vel_local=rvel_small,
    )
    assert proc_xy is not None and rep_xy.velocity_scale_applied < 0.10 and rep_xy.scaled_travel_m < 1.0

    # Isolated 1-frame retarget glitch (> 45 rad/s) MUST be despiked cleanly and retained,
    # whereas a genuine step teleport (stays at 1.8 rad) MUST still be rejected!
    qpos_glitch = qpos.copy()
    qpos_glitch[10, 7] = 1.2  # 60 rad/s isolated 1-frame glitch (neighbors are 0.0)
    proc_g, rep_g = filter_and_process_clip(
        clip_id="isolated_glitch", source_set="test", category="walk",
        qpos=qpos_glitch, qvel_j=qvel, grav_ref=grav, foot_z_ref=fz, root_vel_local=rvel_small,
    )
    assert proc_g is not None and rep_g.retained and abs(float(proc_g["qpos"][10, 7])) < 1e-5

    qpos_tele = qpos.copy()
    qpos_tele[10:, 7] = 1.8
    proc_t, rep_t = filter_and_process_clip(
        clip_id="joint_teleport", source_set="test", category="bad",
        qpos=qpos_tele, qvel_j=qvel, grav_ref=grav, foot_z_ref=fz, root_vel_local=rvel_small,
    )
    assert proc_t is None and not rep_t.retained and "extreme_qvel" in rep_t.reject_reason
    assert compute_root_drift_m(np.array([0.02, 0.0]), np.array([0.0, 0.0]), np.array([0.40, 0.0]), np.array([0.0, 0.0])) == pytest.approx(0.38, abs=1e-6)


def test_v7_player_side_effect_free_build_obs_and_contact_loading(tmp_path: Path) -> None:
    from scripts.colab_universal_duckmotion_v7_pi_fast import build_v7_pi_fast_student, export_v7_student_onnx

    # Exact MJCF URDF joint hard-stop invariant: filter bounds and emotion limits MUST NOT exceed robot_allcollisions.xml!
    from microduck_brain.sim.plant import MicroduckPlant
    plant_chk = MicroduckPlant(robot_variant="mouth_v1")
    try:
        m = plant_chk.model
        jids15 = plant_chk.jnt_ids
        jids14 = [jids15[i] for i in list(range(9)) + list(range(10, 15))]
        assert np.all(JOINT_LOWER_14 >= m.jnt_range[jids14, 0] - 1e-6)
        assert np.all(JOINT_UPPER_14 <= m.jnt_range[jids14, 1] + 1e-6)
        for j_idx, (lo, hi) in ABS_HEAD_LIMITS_RAD.items():
            assert lo >= float(m.jnt_range[jids15[j_idx], 0]) - 1e-6
            assert hi <= float(m.jnt_range[jids15[j_idx], 1]) + 1e-6
    finally:
        plant_chk.close()

    filtered = tmp_path / "ho_v7.npz"
    summary = filter_motion_bank(DEFAULT_HELD_OUT_5K_BANK, filtered)
    assert summary["retained_clips"] >= 70 and summary["locomotion_clips"] >= 45

    student = build_v7_pi_fast_student()
    onnx_p = tmp_path / "v7_test.onnx"
    n_bytes = export_v7_student_onnx(student, onnx_p)
    assert n_bytes < 900_000

    player = UniversalDuckMotionPlayer(onnx_p)
    assert player.obs_dim == OBS_DIM_V7 and player.action_dim == ACT_DIM_V7 and player.history_len == HISTORY_LEN_V7
    bank = MotionBankIndex(filtered)
    clip = bank.get_clip(0)
    assert clip.foot_contact_ref is not None
    player.start(clip)

    # Pure side-effect-free build_obs: calling twice must return bit-identical arrays!
    g = np.array([0.1, -0.2, 0.05], dtype=np.float32)
    gr = np.array([0.0, 0.0, -1.0], dtype=np.float32)
    q = player.default_pose[:15].copy()
    dq = np.zeros(15, dtype=np.float32)
    o1 = player.build_obs(g, gr, q, dq)
    o2 = player.build_obs(g, gr, q, dq)
    assert np.array_equal(o1, o2)
    assert np.array_equal(o1, build_v7_observation_numpy(o1[:255].reshape(5, 51), o1[255:]))

    for _ in range(6):
        _, tgt, _ = player.step(g, gr, q, dq)
        assert tgt.shape == (15,) and np.all(np.isfinite(tgt))


# --- 2. Rockchip RK3566 Target ---
def test_rk3566_profile_jsonrpc_client_and_bundle(tmp_path: Path) -> None:
    prof = RK3566HardwareProfile()
    assert prof.rt_core_id == 3 and sum(prof.ram_budget_mb_1gb.values()) == 1024

    seen: list[tuple[str, dict]] = []
    def _mock_transport(req: dict) -> dict:
        seen.append((req["method"], req.get("params", {})))
        if req["method"] == "robot.health":
            return {"jsonrpc": "2.0", "id": req["id"], "result": {"battery": {"volts": 7.55}, "safety": {"fallen": False, "limp": False}, "joint_positions": [0.0] * 15}}
        return {"jsonrpc": "2.0", "id": req["id"], "result": {"ok": True}}

    client = PollenJsonRpcClient("/run/robotd.sock", transport=_mock_transport)
    st = client.status()
    assert st["battery"]["volts"] == pytest.approx(7.55)
    client.set_velocity(0.15, 0.0, 0.2)
    client.do("bow")
    client.play_sound("quack")
    client.stop()
    assert [m for m, _ in seen] == ["robot.health", "robot.move", "robot.do", "robot.sound", "robot.stop"]
    assert seen[1][1] == {"vx": 0.15, "vy": 0.0, "vyaw": 0.2}
    assert seen[3][1] == {"sound": "quack"}

    ok_bad, errs_bad = PollenRobotdContract.validate_status_payload({"battery_volts": float("nan"), "safety": {}, "joint_positions": [0.0] * 7})
    assert not ok_bad and len(errs_bad) >= 3
    # Reject Python bool spoofing int/float in status payload!
    ok_bool, errs_bool = PollenRobotdContract.validate_status_payload({"battery_volts": True, "safety": {"fallen": False, "limp": False}, "joint_positions": [True] * 15})
    assert not ok_bool and len(errs_bool) >= 2
    # Handle JSON-RPC 2.0 `result: null` cleanly without TypeError
    null_client = PollenJsonRpcClient("/run/robotd.sock", transport=lambda req: {"jsonrpc": "2.0", "id": req["id"], "result": None})
    assert null_client.stop() == {"value": None}
    # Handle tcp:// endpoint parsing AND clean TCP EOF with explicit ConnectionError (not IndexError)
    import socket as _sock, threading as _thr
    srv_s = _sock.socket(_sock.AF_INET, _sock.SOCK_STREAM)
    srv_s.bind(("127.0.0.1", 0))
    srv_s.listen(1)
    port_eof = srv_s.getsockname()[1]
    def _close_eof():
        conn, _ = srv_s.accept()
        conn.recv(1024)
        conn.shutdown(_sock.SHUT_WR)
        conn.close()
        srv_s.close()
    t_eof = _thr.Thread(target=_close_eof, daemon=True)
    t_eof.start()
    with pytest.raises(ConnectionError):
        PollenJsonRpcClient(f"tcp://127.0.0.1:{port_eof}", timeout_s=2.0).stop()
    t_eof.join(timeout=2.0)
    assert "do_quantization=True" in generate_rknn_conversion_script("det.onnx", "det.rknn")

    from scripts.build_cm4_bundle import collect_cm4_files
    # Clean-clone fail-fast check when INT8 export directory has not been generated yet
    missing_dir = tmp_path / "missing_rk3566_export"
    with pytest.raises(FileNotFoundError):
        collect_cm4_files(target="rk3566", rk3566_export_dir=missing_dir)

    # Clean-clone safe bundle check using staged synthetic INT8 artifacts in tmp_path
    staged_dir = tmp_path / "rk3566_export"
    (staged_dir / "calib").mkdir(parents=True)
    (staged_dir / "head_camera_detector_sim2real_s_int8.onnx").write_bytes(b"INT8")
    (staged_dir / "convert_to_rknn_rk3566.py").write_text("# rknn\n", encoding="utf-8")
    (staged_dir / "rk3566_detector_manifest.json").write_text("{}\n", encoding="utf-8")
    (staged_dir / "calib_images.txt").write_text("calib/f0.jpg\n", encoding="utf-8")
    (staged_dir / "calib" / "f0.jpg").write_bytes(b"JPG")
    rk_paths = [rel for _, rel in collect_cm4_files(target="rk3566", rk3566_export_dir=staged_dir)]
    assert "tests/golden_vectors/microduck_golden_vectors.json" in rk_paths
    assert "docs/rk3566_pollen_deployment.md" in rk_paths
    assert "output/rk3566_export/head_camera_detector_sim2real_s_int8.onnx" in rk_paths
    assert "output/rk3566_export/calib_images.txt" in rk_paths
    assert "models/colab_distilled/sim2real_vision_act/head_camera_detector_sim2real_s.onnx" not in rk_paths


# --- 3. Pollen Audio-Synced Closed-Loop Emotions ---
def test_emotions_all_schemas_urdf_clamp_and_audio_endpoint(tmp_path: Path) -> None:
    # Columnar JSON schema
    col_p = tmp_path / "col_emo.json"
    col_p.write_text(json.dumps({"fps": 30, "neck_pitch": [0.0, 0.2, 0.0], "mouth": [0.0, 0.3, 0.0]}), encoding="utf-8")
    c_col = load_emotion_json(col_p)
    assert len(c_col.frames) == 3 and c_col.frames[1].neck_pitch == pytest.approx(0.2)

    # Pollen joints+positions matrix schema
    mat_p = tmp_path / "mat_emo.json"
    mat_p.write_text(json.dumps({"fps": 30, "joints": ["neck_pitch", "head_yaw", "mouth"], "positions": [[0.0, 0.1, 0.05], [0.15, -0.2, 0.25]]}), encoding="utf-8")
    c_mat = load_emotion_json(mat_p)
    assert len(c_mat.frames) == 2 and c_mat.frames[1].head_yaw == pytest.approx(-0.2)

    # Reject non-finite values in external emotion JSON (zero NaN leakage into 50 Hz controls!)
    nan_p = tmp_path / "nan_emo.json"
    nan_p.write_text('{"fps": 30, "frames": [{"t": 0.0, "neck_pitch": NaN}]}', encoding="utf-8")
    with pytest.raises(ValueError):
        load_emotion_json(nan_p)

    # External emotion directory MUST NOT be polluted with procedural built-in files
    ext_dir = tmp_path / "external_pollen_pack"
    ext_dir.mkdir()
    (ext_dir / "custom dance.json").write_text(
        json.dumps({"name": "custom dance", "fps": 30, "frames": [{"t": 0.0, "mouth": 0.1}, {"t": 0.2, "mouth": 0.3}]}),
        encoding="utf-8",
    )
    ext_lib = EmotionLibrary(ext_dir)
    assert list(ext_dir.iterdir()) == [ext_dir / "custom dance.json"]
    assert ext_lib.list_emotions() == ["custom dance"]

    elib = EmotionLibrary(tmp_path / "emotions", create_builtins=True)
    overlay = ClosedLoopEmotionOverlay(elib)
    with pytest.raises(ValueError):
        overlay.trigger("angry", gain=float("nan"))
    overlay.trigger("angry")
    # Extreme base pose near URDF hard stop -> final joint angle MUST remain clamped inside ABS_HEAD_LIMITS_RAD
    extreme_base = np.zeros(15, dtype=np.float64)
    extreme_base[IDX_NECK_PITCH] = 0.90
    extreme_base[IDX_HEAD_PITCH] = 0.90
    _ = overlay.apply(extreme_base, dt_s=0.25, tilt_deg=1.0, balance_arrest=False)
    clamped = overlay.apply(extreme_base, dt_s=0.25, tilt_deg=1.0, balance_arrest=False)
    assert clamped[IDX_NECK_PITCH] <= ABS_HEAD_LIMITS_RAD[IDX_NECK_PITCH][1] + 1e-9
    assert clamped[IDX_HEAD_PITCH] <= ABS_HEAD_LIMITS_RAD[IDX_HEAD_PITCH][1] + 1e-9
    assert 0.0 <= clamped[IDX_MOUTH] <= MAX_MOUTH_RAD

    # Balance arrest AND non-finite tilt_deg strictly zero offsets (fail-closed!)
    assert np.allclose(overlay.apply(extreme_base, dt_s=0.02, tilt_deg=26.0, balance_arrest=True), extreme_base)
    assert np.allclose(overlay.apply(extreme_base, dt_s=0.02, tilt_deg=float("nan"), balance_arrest=False), extreme_base)

    # Live HTTP endpoint streams WAV and blocks path traversal, plus live DuckMotion tilt-arrest guard
    sb = LiveMicroduckSandbox(enable_render=False, enable_vision_onnx=False, enable_gguf=False)
    srv = LiveSandboxServer(sb, host="127.0.0.1", port=0)
    url = srv.start()
    try:
        with urllib.request.urlopen(f"{url}/api/emotion/audio/curious", timeout=5) as resp:
            wav = resp.read()
            assert resp.status == 200 and resp.headers.get("Content-Type") == "audio/wav"
            assert wav[:4] == b"RIFF"
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(f"{url}/api/emotion/audio/../../pyproject.toml", timeout=5)
        assert exc.value.code == 404
    finally:
        srv.stop()
        sb.close()

    # Live DuckMotion + emotion + 26 deg uncalibrated IMU tilt MUST strictly zero emotion injection;
    # once HardwareCalibration cancels that 26 deg mount bias, emotion MUST execute normally!
    from microduck_brain.hardware_calibration import HardwareCalibration
    sb_ref = LiveMicroduckSandbox(enable_render=False, enable_vision_onnx=False, enable_gguf=False)
    sb_emo = LiveMicroduckSandbox(enable_render=False, enable_vision_onnx=False, enable_gguf=False)
    try:
        for s in (sb_ref, sb_emo):
            s.sim2real_cfg["imu_bias_deg"] = 26.0
            res_m = s.play_preset_motion("bow")
            assert int(res_m.get("frames", 0)) > 0 and s._active_motion is not None
        sb_emo.trigger_emotion("angry", gain=1.0)
        for _ in range(12):
            sb_ref.step_once()
            sb_emo.step_once()
            assert np.allclose(sb_ref.last_cmd_ctrl_15, sb_emo.last_cmd_ctrl_15, atol=1e-9)

        # Now apply matching IMU roll calibration -> calibrated tilt returns near 0 deg so emotion engages!
        cal26 = HardwareCalibration(imu_roll_bias_rad=float(np.radians(26.0)))
        sb_ref.runtime.calibration = cal26
        sb_emo.runtime.calibration = cal26
        sb_emo.trigger_emotion("angry", gain=1.0)
        diff_seen = False
        for _ in range(12):
            sb_ref.step_once()
            sb_emo.step_once()
            if not np.allclose(sb_ref.last_cmd_ctrl_15, sb_emo.last_cmd_ctrl_15, atol=1e-6):
                diff_seen = True
                break
        assert diff_seen, "Calibrated tilt should allow emotion overlay once 26 deg mount bias is cancelled"
    finally:
        sb_ref.close()
        sb_emo.close()


# --- 4. Cross-Runtime Golden Vectors (Python + MuJoCo E2E + Native C++20 ONNX) ---
def test_golden_vectors_python_mujoco_and_cpp_onnx_parity(tmp_path: Path) -> None:
    gpath = ROOT / "tests" / "golden_vectors" / "microduck_golden_vectors.json"
    if not gpath.is_file():
        generate_golden_vectors(gpath)
    res = verify_golden_vectors_python(gpath)
    assert res["all_passed"] is True
    assert res["mujoco_e2e_cases_checked"] >= 3
    assert res["max_mujoco_e2e_err"] < 1e-4
    assert res["v7_history_e2e_cases_checked"] == 6
    assert res["max_v7_history_e2e_err"] < 1e-4
    assert res["policies_checked"] == 7

    # Negative adversarial tests: NaN expected_action, corrupted E2E action, and missing "policies" MUST FAIL in BOTH Python and C++!
    raw_g = json.loads(gpath.read_text(encoding="utf-8"))
    nan_g = json.loads(json.dumps(raw_g))
    nan_g["policies"][0]["vectors"][0]["expected_action"] = [float("nan")] * nan_g["policies"][0]["act_dim"]
    nan_p = tmp_path / "golden_nan.json"
    nan_p.write_text(json.dumps(nan_g), encoding="utf-8")
    assert verify_golden_vectors_python(nan_p)["all_passed"] is False

    corrupt_e2e = json.loads(json.dumps(raw_g))
    corrupt_e2e["mujoco_e2e_cases"][0]["expected_raw_action_15"] = [999.0] * 15
    corrupt_p = tmp_path / "golden_e2e_bad.json"
    corrupt_p.write_text(json.dumps(corrupt_e2e), encoding="utf-8")
    assert verify_golden_vectors_python(corrupt_p)["all_passed"] is False

    nopol = json.loads(json.dumps(raw_g))
    del nopol["policies"]
    nopol_p = tmp_path / "golden_nopol.json"
    nopol_p.write_text(json.dumps(nopol), encoding="utf-8")
    assert verify_golden_vectors_python(nopol_p)["all_passed"] is False

    noe2e = json.loads(json.dumps(raw_g))
    del noe2e["mujoco_e2e_cases"]
    noe2e_p = tmp_path / "golden_noe2e.json"
    noe2e_p.write_text(json.dumps(noe2e), encoding="utf-8")
    assert verify_golden_vectors_python(noe2e_p)["all_passed"] is False

    empty_vecs = json.loads(json.dumps(raw_g))
    empty_vecs["policies"][0]["vectors"] = []
    empty_vecs_p = tmp_path / "golden_empty_vecs.json"
    empty_vecs_p.write_text(json.dumps(empty_vecs), encoding="utf-8")
    assert verify_golden_vectors_python(empty_vecs_p)["all_passed"] is False

    bad_sha = json.loads(json.dumps(raw_g))
    bad_sha["policies"][0]["sha256_16"] = "0000000000000000"
    bad_sha_p = tmp_path / "golden_bad_sha16.json"
    bad_sha_p.write_text(json.dumps(bad_sha), encoding="utf-8")
    assert verify_golden_vectors_python(bad_sha_p)["all_passed"] is False

    nov7 = json.loads(json.dumps(raw_g))
    del nov7["v7_history_e2e_cases"]
    nov7_p = tmp_path / "golden_nov7.json"
    nov7_p.write_text(json.dumps(nov7), encoding="utf-8")
    assert verify_golden_vectors_python(nov7_p)["all_passed"] is False

    nocount = json.loads(json.dumps(raw_g))
    del nocount["expected_policy_count"]
    nocount_p = tmp_path / "golden_nocount.json"
    nocount_p.write_text(json.dumps(nocount), encoding="utf-8")
    assert verify_golden_vectors_python(nocount_p)["all_passed"] is False

    exe = ROOT / "output" / "robotd_verify.exe"
    if exe.is_file():
        ort_dll = Path(onnxruntime.__file__).parent / "capi" / "onnxruntime.dll"
        proc = subprocess.run(
            [str(exe), "--verify-golden", str(gpath), "--require-onnx", "--ort-lib", str(ort_dll)],
            capture_output=True, text=True, check=False,
        )
        assert proc.returncode == 0, f"C++ robotd golden parity failed:\n{proc.stdout}\n{proc.stderr}"
        assert "PASS golden calibration parity" in proc.stdout
        assert "PASS golden MuJoCo E2E parity" in proc.stdout
        assert "PASS golden 330-D v7 ProprioHistory5 E2E parity" in proc.stdout
        assert "ort_chained=1" in proc.stdout
        assert "PASS golden ONNX parity (7 policies, 21 vectors" in proc.stdout

        for bad_path in (nan_p, corrupt_p, nopol_p, noe2e_p, empty_vecs_p, bad_sha_p, nov7_p, nocount_p):
            bad_proc = subprocess.run(
                [str(exe), "--verify-golden", str(bad_path), "--require-onnx", "--ort-lib", str(ort_dll)],
                capture_output=True, text=True, check=False,
            )
            assert bad_proc.returncode != 0, f"C++ robotd falsely passed corrupted golden file {bad_path.name}!"


# --- 5. DAgger + ACT Visuomotor Soccer v4 ---
def test_dagger_act_causal_student_control_and_ensembler(tmp_path: Path) -> None:
    # Verify non-constant decaying chunk weights in TemporalActionEnsembler
    ens = TemporalActionEnsembler(chunk_size=4, act_dim=2, k_decay=0.5)
    c0 = np.array([[0.0, 0.0], [1.0, 1.0], [2.0, 2.0], [3.0, 3.0]], dtype=np.float32)
    c1 = np.array([[10.0, 10.0], [11.0, 11.0], [12.0, 12.0], [13.0, 13.0]], dtype=np.float32)
    a0 = ens.push_and_query(c0, sim_tick=0)
    a1 = ens.push_and_query(c1, sim_tick=1)
    assert np.allclose(a0, [0.0, 0.0])
    # At tick 1: c0[1]=1.0 with weight exp(-0.5), c1[0]=10.0 with weight exp(0)=1.0
    expected_a1 = (1.0 * np.exp(-0.5) + 10.0 * 1.0) / (np.exp(-0.5) + 1.0)
    assert np.allclose(a1, [expected_a1, expected_a1], atol=1e-5)

    # Photometric augmentation preserves [0, 1] bounds & empty make_action_chunks returns clean (0, K, 15)
    aug = augment_rgb_photometric(torch.rand((2, 3, IMG_H, IMG_W)))
    assert float(aug.min()) >= 0.0 and float(aug.max()) <= 1.0
    assert make_action_chunks(np.zeros((0, ACT_DIM_SOCCER), dtype=np.float32)).shape == (0, CHUNK_SIZE_SOCCER, ACT_DIM_SOCCER)
    assert make_action_chunks([]).shape == (0, CHUNK_SIZE_SOCCER, ACT_DIM_SOCCER)

    # Zero emotion contamination of DAgger teacher label (`last_expert_ctrl_15`)!
    sb_clean = LiveMicroduckSandbox(enable_render=False, enable_vision_onnx=False, enable_gguf=False)
    try:
        sb_clean.trigger_emotion("angry", gain=1.0)
        for _ in range(5):
            sb_clean.step_once()
        # last_cmd_ctrl_15 includes emotion offset, while last_expert_ctrl_15 stays clean pre-emotion!
        assert not np.allclose(sb_clean.last_expert_ctrl_15, sb_clean.last_cmd_ctrl_15, atol=1e-6)
    finally:
        sb_clean.close()

    # EMPIRICAL PROOF: student actions at beta_expert=0.0 genuinely drive MuJoCo physics (not dead code!)
    pol = ActVisuomotorSoccerPolicy()
    ep_exp = collect_dagger_rollout_episode(student_policy=None, beta_expert=1.0, max_steps=10, seed=42)
    ep_stu = collect_dagger_rollout_episode(student_policy=pol, beta_expert=0.0, max_steps=10, seed=42)
    assert ep_stu["student_ticks"] == ep_stu["steps"] and ep_stu["steps"] >= 5
    min_len = min(len(ep_exp["qpos_trace"]), len(ep_stu["qpos_trace"]))
    qpos_diff = float(np.max(np.abs(ep_exp["qpos_trace"][:min_len] - ep_stu["qpos_trace"][:min_len])))
    assert qpos_diff > 1e-2, f"Student override had no physical effect on MuJoCo (diff={qpos_diff})"

    exp = export_act_soccer_onnx(pol, tmp_path / "headcam_act_soccer_policy_v4.onnx")
    assert exp["parity_ok"] is True and exp["output_shape"] == [1, CHUNK_SIZE_SOCCER, ACT_DIM_SOCCER]

    # Verify pluggable ONNX ActSoccerController adapter runs temporal ensembling cleanly
    ctrl = ActSoccerController(tmp_path / "headcam_act_soccer_policy_v4.onnx")
    act0 = ctrl.step(np.zeros((3, IMG_H, IMG_W), dtype=np.float32), np.zeros(PROPRIO_DIM_SOCCER, dtype=np.float32), sim_tick=0)
    act1 = ctrl.step(np.zeros((3, IMG_H, IMG_W), dtype=np.float32), np.zeros(PROPRIO_DIM_SOCCER, dtype=np.float32), sim_tick=1)
    assert act0.shape == (ACT_DIM_SOCCER,) and act1.shape == (ACT_DIM_SOCCER,) and np.all(np.isfinite(act1))


# --- 6. Honest Multi-Seed Gear-Play Motion Audit ---
def test_honest_motion_audit_swing_f1_and_fail_fast(tmp_path: Path) -> None:
    # Verify non-lifting 100%-stance policy gets swing_f1 == 0.0 (kills stance-majority masking!)
    pred_all_stance = np.ones((50, 2), dtype=np.float32)
    ref_walking = np.ones((50, 2), dtype=np.float32)
    ref_walking[10:25, 0] = 0.0
    ref_walking[30:45, 1] = 0.0
    stance_f1, swing_f1, macro_f1 = compute_contact_and_swing_f1(pred_all_stance, ref_walking)
    assert stance_f1 > 0.75
    assert swing_f1 == pytest.approx(0.0)
    assert macro_f1 < 0.50

    # Regression guard for 0.0 falsiness bug: perfect 0.0 drift / RMSE / slip MUST pass honest gate!
    perf_loco = {
        "count": 5, "survival_rate": 1.0, "mean_net_disp_ratio": 1.0,
        "mean_root_drift_m": 0.0, "mean_foot_lift_ratio": 1.0, "mean_swing_phase_f1": 1.0,
    }
    perf_expr = {"count": 5, "survival_rate": 1.0}
    perf_all = {"mean_joint_rmse_deg": 0.0, "mean_stance_slip_mps": 0.0}
    rip, ok = evaluate_honest_gate(perf_loco, perf_expr, perf_all)
    assert rip is False and ok is True
    # Missing (None) metrics and empty banks MUST fail closed; single-split valid banks MUST gate cleanly
    rip_none, ok_none = evaluate_honest_gate({"count": 0, "survival_rate": 0.0}, perf_expr, {"mean_joint_rmse_deg": None, "mean_stance_slip_mps": None})
    assert ok_none is False
    _, ok_empty = evaluate_honest_gate({"count": 0}, {"count": 0}, perf_all)
    assert ok_empty is False
    _, ok_expr_only = evaluate_honest_gate({"count": 0}, perf_expr, perf_all)
    assert ok_expr_only is True
    md = format_motion_audit_markdown({
        "onnx_path": "dummy.onnx",
        "locomotion": {"count": 0, "survival_rate": 0.0},
        "expressive": {"count": 0, "survival_rate": 0.0},
        "running_in_place_detected": rip_none,
        "honest_gate_passed": ok_none,
    })
    assert "None" not in md and "—" in md
    ltx = format_motion_audit_latex({
        "onnx_path": "dummy.onnx",
        "locomotion": {"count": 0, "survival_rate": 0.0},
        "expressive": {"count": 0, "survival_rate": 0.0},
    })
    assert "--" in ltx and "0.000" not in ltx

    # max_clips == 1 MUST return exactly 1 clip (not 2!)
    ho_bank = MotionBankIndex(DEFAULT_HELD_OUT_5K_BANK)
    assert len(_stratified_select_indices(ho_bank, max_clips=1, max_frames=60)) == 1

    # Early locomotion fall MUST remain classified as "locomotion" (NEVER hidden in "expressive"!)
    n_f = 100
    q_loco = np.zeros((n_f, 21), dtype=np.float32)
    q_loco[:, 0] = np.linspace(0.0, 1.0, n_f)
    q_loco[:, 2] = 0.05  # immediate fall height!
    q_loco[:, 3] = 0.0
    q_loco[:, 4] = 1.0  # upside down -> triggers immediate fall!
    early_bank = tmp_path / "early_fall_loco.npz"
    np.savez(
        early_bank,
        qpos=q_loco,
        qvel_j=np.zeros((n_f, 14), dtype=np.float32),
        grav_ref=np.tile(np.array([0.0, 0.0, -1.0], dtype=np.float32), (n_f, 1)),
        foot_z_ref=np.zeros((n_f, 2), dtype=np.float32),
        root_vel_local=np.tile(np.array([0.5, 0.0, 0.0], dtype=np.float32), (n_f, 1)),
        clip_offsets=np.array([0, n_f], dtype=np.int64),
        clip_ids=np.array(["early_fall_sprint"]),
        source_sets=np.array(["test"]),
        categories=np.array(["run"]),
    )
    ef_audit = run_honest_motion_audit(
        bank_path=early_bank, seeds=[0], max_clips=1, max_frames_per_clip=n_f, push_mps=6.0
    )
    assert ef_audit["locomotion"]["count"] == 1 and ef_audit["expressive"]["count"] == 0
    assert ef_audit["locomotion"]["survival_rate"] == 0.0

    audit = run_honest_motion_audit(
        seeds=[0], max_clips=2, max_frames_per_clip=80, backlash_deg=1.0, push_mps=0.10, proof_takes_dir=tmp_path / "proofs"
    )
    assert audit["locomotion"]["count"] >= 1 and audit["expressive"]["count"] >= 1
    assert "mean_swing_phase_f1" in audit["locomotion"]
    assert "mean_root_drift_m" in audit["locomotion"]
    assert (tmp_path / "proofs" / "proof_take_seed_0.json").is_file()

    # Nonexistent --onnx MUST fail fast (no silent fallback!)
    with pytest.raises(FileNotFoundError):
        bench_main(["--motion-audit", "--onnx", str(tmp_path / "does_not_exist.onnx")])


# --- 7. Custom `.obj` World Loader & Browser 3D Twin ---
def test_custom_worlds_no_soccer_regression_and_astar_routing(tmp_path: Path) -> None:
    # Regression guard: soccer_pitch MUST have goal_post_l; candy_factory MUST NOT!
    m_soccer = build_sandbox_mujoco_model("soccer_pitch")
    assert mujoco.mj_name2id(m_soccer, mujoco.mjtObj.mjOBJ_GEOM, "goal_post_l") >= 0
    assert mujoco.mj_name2id(m_soccer, mujoco.mjtObj.mjOBJ_GEOM, "goal_crossbar") >= 0

    m_candy = build_sandbox_mujoco_model("candy_factory")
    assert mujoco.mj_name2id(m_candy, mujoco.mjtObj.mjOBJ_GEOM, "goal_post_l") < 0
    assert mujoco.mj_name2id(m_candy, mujoco.mjtObj.mjOBJ_GEOM, "custom_chocolate_vat") >= 0

    # Multi-object o/g parsing + duplicate Blender `o Cube` deduplication + AABB spawn-bubble + world.json validation
    wdir = tmp_path / "multi_world"
    (wdir / "meshes").mkdir(parents=True)
    (wdir / "meshes" / "a.obj").write_text(
        "o blocker_at_origin\nv -0.1 -0.1 0.0\nv 0.1 0.1 0.2\n"
        "o overlap_box\nv 0.00 -0.20 0.0\nv 0.70 0.20 0.25\n"
        "o Cube\nv 0.55 -0.10 0.0\nv 0.75 0.10 0.30\n",
        encoding="utf-8",
    )
    (wdir / "meshes" / "b.obj").write_text(
        "o Cube\nv -0.75 0.55 0.0\nv -0.55 0.75 0.25\n",
        encoding="utf-8",
    )
    (wdir / "world.json").write_text(json.dumps({
        "key": "multi_world",
        "label": "Multi World",
        "obstacles": [
            {"name": "zero_bad", "pos": [0.8, 0.8, 0.1], "size": [0.0, 0.1, 0.1]},
            {"name": "origin_bad", "pos": [0.2, 0.0, 0.1], "size": [0.1, 0.1, 0.1]},
            {"name": "floor", "pos": [-0.8, -0.8, 0.1], "size": [0.1, 0.1, 0.1]},
        ],
    }), encoding="utf-8")
    assert len(parse_obj_group_aabbs(wdir / "meshes" / "a.obj")) == 3
    loaded = load_custom_world(wdir)
    names = [o["name"] for o in loaded["obstacles"]]
    assert len(names) == len(set(names)) == 3  # custom_Cube, custom_Cube_1, custom_floor (no MuJoCo collision with built-in "floor"!)
    assert "custom_blocker_at_origin" not in names and "custom_overlap_box" not in names
    assert "custom_zero_bad" not in names and "custom_origin_bad" not in names and "custom_floor" in names
    assert len(loaded["obstacle_footprints_2d"]) == 3
    # Load via real LiveMicroduckSandbox.load_custom_world_dir -> compiles cleanly in MuJoCo with deduplicated Cube names!
    sb_multi = LiveMicroduckSandbox(enable_render=False, enable_vision_onnx=False, enable_gguf=False)
    try:
        res_multi = sb_multi.load_custom_world_dir(wdir, enforce_safe_root=False)
        assert res_multi["environment"] == "multi_world"
        assert mujoco.mj_name2id(sb_multi.model, mujoco.mjtObj.mjOBJ_GEOM, names[0]) >= 0
        assert mujoco.mj_name2id(sb_multi.model, mujoco.mjtObj.mjOBJ_GEOM, names[1]) >= 0
    finally:
        sb_multi.close()
        STUDIO_ENVIRONMENTS.pop("multi_world", None)

    # Path traversal protection, root-self "." rejection, AND custom allowed_roots resolution for relative names
    assert resolve_safe_world_dir("multi_world", allowed_roots=(tmp_path,)) == wdir.resolve()
    with pytest.raises(PermissionError):
        resolve_safe_world_dir(".", allowed_roots=(tmp_path,))
    with pytest.raises(PermissionError):
        resolve_safe_world_dir("../../etc")

    # End-to-end A* obstacle-avoiding navigation + live HTTP POST /api/worlds/load contract
    sb = LiveMicroduckSandbox(enable_render=False, enable_vision_onnx=False, enable_gguf=False, environment_key="candy_factory")
    srv = LiveSandboxServer(sb, host="127.0.0.1", port=0)
    url = srv.start()
    try:
        # chocolate_vat is at (0.72, 0.56); verify cell is marked OBSTACLE (3) in spatial_map
        cx, cy = sb.runtime.world.spatial_map.world_to_cell(0.72, 0.56)
        assert int(sb.runtime.world.spatial_map.grid[cy, cx]) == 3
        nav = sb.navigate_to_world_xy(0.95, 0.85)
        assert nav["ok"] is True and int(nav["waypoints"]) >= 2
        assert len(sb.runtime.world.spatial_map.planned_path) >= 2

        # Live POST /api/worlds/load contract check (matches #load-world-btn JS reading data.environment & data.label)
        req = urllib.request.Request(
            f"{url}/api/worlds/load",
            data=json.dumps({"world_dir": "zen_courtyard"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req, timeout=5) as resp:
            wresp = json.loads(resp.read().decode("utf-8"))
            assert wresp["ok"] is True
            assert wresp["environment"] == "zen_courtyard"
            assert isinstance(wresp["label"], str) and len(wresp["label"]) > 0
        assert "data.environment || data.environment_key" in SANDBOX_HTML
        assert "data.label || data.environment_label" in SANDBOX_HTML

        # Path traversal over HTTP MUST return 403 Forbidden
        bad_req = urllib.request.Request(
            f"{url}/api/worlds/load",
            data=json.dumps({"world_dir": "../../etc"}).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with pytest.raises(urllib.error.HTTPError) as exc:
            urllib.request.urlopen(bad_req, timeout=5)
        assert exc.value.code == 403
    finally:
        srv.stop()
        sb.close()

    # Browser 3D twin CAD + WASM ONNX data payload & truthful HUD check
    twin_js = (ROOT / "hf_space_showcase" / "twin.js").read_text(encoding="utf-8")
    assert "Kinematic Replay" in twin_js
    assert "Live WASM ONNX" in twin_js and "onnxruntime-web" in twin_js
    assert "hip_yaw" in twin_js and "duckYaw" in twin_js
    payload = json.loads((ROOT / "hf_space_showcase" / "data" / "twin_demo_clips.json").read_text(encoding="utf-8"))
    assert len(payload["clips"]) >= 4 and len(payload["emotions"]) >= 8 and len(payload["worlds"]) >= 3
    assert payload["onnx_meta"]["obs_dim"] == 330 and payload["onnx_meta"]["action_dim"] == 15
    assert (ROOT / "hf_space_showcase" / "data" / "universal_duckmotion_v7_pi_fast.onnx").is_file()
    cad = json.loads((ROOT / "hf_space_showcase" / "data" / "microduck_cad_15dof.json").read_text(encoding="utf-8"))
    cad_bin = (ROOT / "hf_space_showcase" / "data" / "microduck_cad_15dof.bin").read_bytes()
    assert len(cad["bodies"]) == 16 and len(cad["joint_names"]) == 15 and len(cad_bin) < 600_000
    for b in cad["bodies"]:
        for part in b["parts"]:
            assert part["v_off"] + part["v_cnt"] * 6 <= len(cad_bin)
            assert part["i_off"] + part["i_cnt"] * 2 <= len(cad_bin)


def test_dagger_soccer_fresh_reset_repeatability_and_goal_landmark() -> None:
    """Verify repeated DAgger episodes on a shared sandbox are bit-identical and preserve the 'goal' landmark."""
    from microduck_brain.dagger_soccer import (
        RENDER_H,
        RENDER_W,
        SOCCER_ENV_KEY,
        collect_dagger_rollout_episode,
    )
    from microduck_brain.live_sandbox import LiveMicroduckSandbox

    sb = LiveMicroduckSandbox(
        enable_render=True,
        enable_vision_onnx=False,
        enable_gguf=False,
        arena_size=(RENDER_W, RENDER_H),
        eyecam_size=(RENDER_W, RENDER_H),
        environment_key=SOCCER_ENV_KEY,
    )
    try:
        ep1 = collect_dagger_rollout_episode(beta_expert=1.0, max_steps=20, seed=123, sandbox=sb)
        assert "goal" in sb.runtime.world.spatial_map.landmarks
        ep2 = collect_dagger_rollout_episode(beta_expert=1.0, max_steps=20, seed=123, sandbox=sb)
        assert "goal" in sb.runtime.world.spatial_map.landmarks
        assert ep1["steps"] == ep2["steps"] == 20
        assert np.allclose(ep1["executed_actions"], ep2["executed_actions"], atol=1e-6)
        assert np.allclose(ep1["qpos_trace"], ep2["qpos_trace"], atol=1e-6)
    finally:
        sb.close()
