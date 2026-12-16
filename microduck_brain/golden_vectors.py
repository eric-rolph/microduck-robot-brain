"""Cross-runtime golden-vector generator & verifier (Python ONNX == C++20 robotd == MuJoCo).

Verifies bit-level parity across all three runtime layers:
  1. IMU calibration math (`apply_to_gravity`, `apply_to_gyro`, `tilt_deg`)
  2. Real MuJoCo `MicroduckPlant` end-to-end step parity (`quat_wxyz -> grav -> calib ->
     assemble_velocity_obs_65 -> ONNX velocity_mouth_v1 -> calibrated target_qpos_15`)
  3. All 6 shipped ONNX policies (SHA256-fingerprinted `obs -> action` golden vectors)
     independently executed by Python ONNX Runtime AND native C++20 `robotd --verify-golden --require-onnx`.
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import onnxruntime as ort

from microduck_brain.hardware_calibration import HardwareCalibration
from microduck_brain.sim.plant import DEFAULT_Q_MOUTH_V1, MicroduckPlant

ROOT = Path(__file__).resolve().parents[1]

DEFAULT_GOLDEN_POLICIES: tuple[tuple[str, str], ...] = (
    ("universal_duckmotion_v4_pi_fast", "models/universal_duckmotion/v4_mouth_v1/universal_duckmotion_v4_pi_fast.onnx"),
    ("velocity_mouth_v1", "models/official_pollen_v2026_12/velocity_mouth_v1.onnx"),
    ("roulade_mouth_v1", "models/official_pollen_v2026_12/roulade_mouth_v1.onnx"),
    ("ball_kick_left_mouth_v1", "models/official_pollen_v2026_12/ball_kick_left_mouth_v1.onnx"),
    ("deep_bow_v2_mouth_v1", "models/official_pollen_v2026_12/deep_bow_v2_mouth_v1.onnx"),
    ("spin_mouth_v1", "models/official_pollen_v2026_12/spin_mouth_v1.onnx"),
)


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def project_gravity_from_quat_wxyz(quat_wxyz: np.ndarray) -> np.ndarray:
    """Matches C++20 `microduck::project_gravity_from_quat_wxyz` and MuJoCo `mju_quat2Mat`."""
    rmat = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rmat, np.asarray(quat_wxyz, dtype=np.float64).reshape(4))
    return (rmat.reshape(3, 3).T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)).astype(np.float64)


def assemble_velocity_obs_65_py(
    gyro: np.ndarray,
    grav_cal: np.ndarray,
    qpos_raw: np.ndarray,
    qvel: np.ndarray,
    last_action: np.ndarray,
    cmd_vel: np.ndarray,
    calib: HardwareCalibration,
) -> np.ndarray:
    """Matches C++20 `microduck::assemble_velocity_obs_65` bit-for-bit."""
    obs = np.zeros(65, dtype=np.float32)
    obs[0:3] = np.asarray(gyro, dtype=np.float32)
    obs[3:6] = np.asarray(grav_cal, dtype=np.float32)
    q_corr = calib.apply_to_qpos(np.asarray(qpos_raw, dtype=np.float64))
    obs[6:21] = (q_corr - DEFAULT_Q_MOUTH_V1).astype(np.float32)
    obs[21:36] = np.asarray(qvel, dtype=np.float32)
    obs[36:51] = np.asarray(last_action, dtype=np.float32)
    obs[51:54] = np.asarray(cmd_vel, dtype=np.float32)
    return obs


def _build_calibration_golden_cases() -> list[dict[str, Any]]:
    cases = [
        {"roll_bias_rad": 0.05, "pitch_bias_rad": -0.08, "gyro_bias": [0.012, -0.025, 0.008], "grav_in": [0.10, -0.06, -0.993], "gyro_in": [0.35, -0.20, 0.15]},
        {"roll_bias_rad": -0.12, "pitch_bias_rad": 0.09, "gyro_bias": [-0.03, 0.015, -0.01], "grav_in": [-0.15, 0.12, -0.981], "gyro_in": [-0.50, 0.42, -0.25]},
        {"roll_bias_rad": 0.0, "pitch_bias_rad": 0.0, "gyro_bias": [0.0, 0.0, 0.0], "grav_in": [0.0, 0.0, -1.0], "gyro_in": [0.0, 0.0, 0.0]},
    ]
    out: list[dict[str, Any]] = []
    for c in cases:
        cal = HardwareCalibration(
            imu_roll_bias_rad=c["roll_bias_rad"],
            imu_pitch_bias_rad=c["pitch_bias_rad"],
            imu_gyro_bias_rad_s=list(c["gyro_bias"]),
        )
        g_out = cal.apply_to_gravity(np.asarray(c["grav_in"], dtype=np.float64))
        w_out = cal.apply_to_gyro(np.asarray(c["gyro_in"], dtype=np.float64))
        gz = max(-1.0, min(1.0, float(-g_out[2])))
        tilt_deg = math.degrees(math.acos(gz))
        out.append({
            **c,
            "grav_expected": [round(float(v), 7) for v in g_out],
            "gyro_expected": [round(float(v), 7) for v in w_out],
            "tilt_deg_expected": round(float(tilt_deg), 5),
        })
    return out


def _build_mujoco_e2e_golden_cases() -> list[dict[str, Any]]:
    """Extract real MuJoCo `MicroduckPlant` states -> obs_65 -> ONNX -> calibrated target_qpos_15."""
    vel_p = ROOT / "models/official_pollen_v2026_12/velocity_mouth_v1.onnx"
    if not vel_p.is_file():
        return []
    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    sess = ort.InferenceSession(str(vel_p), opts, providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name

    plant = MicroduckPlant(robot_variant="mouth_v1")
    cases: list[dict[str, Any]] = []
    try:
        cal = HardwareCalibration(
            imu_roll_bias_rad=0.035,
            imu_pitch_bias_rad=-0.045,
            imu_gyro_bias_rad_s=[0.014, -0.019, 0.007],
            joint_zero_offsets_rad=[0.01 * ((i % 3) - 1) for i in range(15)],
        )
        sensor = plant.reset(seed=2026)
        last_act = np.zeros(15, dtype=np.float32)
        cmds = [(0.0, 0.0, 0.0), (0.18, 0.0, 0.0), (0.12, -0.05, 0.30)]
        for step_i, cmd in enumerate(cmds):
            gt = plant.get_ground_truth_base_state()
            q_wxyz = np.asarray(gt["quat_wxyz"], dtype=np.float64)
            grav = project_gravity_from_quat_wxyz(q_wxyz)
            grav_cal = cal.apply_to_gravity(grav)
            gyro_cal = cal.apply_to_gyro(sensor.gyro)
            cmd_arr = np.asarray(cmd, dtype=np.float32)
            obs65 = assemble_velocity_obs_65_py(
                gyro_cal, grav_cal, sensor.qpos, sensor.qvel, last_act, cmd_arr, cal
            )
            raw_act = np.asarray(sess.run(None, {in_name: obs65[None, :]})[0][0][:15], dtype=np.float32)
            tgt15 = cal.apply_to_targets(DEFAULT_Q_MOUTH_V1 + raw_act.astype(np.float64))
            cases.append({
                "case_id": step_i,
                "roll_bias_rad": cal.imu_roll_bias_rad,
                "pitch_bias_rad": cal.imu_pitch_bias_rad,
                "gyro_bias": [round(float(v), 6) for v in cal.imu_gyro_bias_rad_s],
                "joint_zero_offsets_rad": [round(float(v), 6) for v in cal.joint_zero_offsets_rad],
                "quat_wxyz": [round(float(v), 7) for v in q_wxyz],
                "gyro": [round(float(v), 6) for v in sensor.gyro],
                "qpos_15": [round(float(v), 6) for v in sensor.qpos],
                "qvel_15": [round(float(v), 6) for v in sensor.qvel],
                "last_action_15": [round(float(v), 6) for v in last_act],
                "cmd_vel": [round(float(v), 6) for v in cmd_arr],
                "expected_grav": [round(float(v), 7) for v in grav],
                "expected_obs_65": [round(float(v), 6) for v in obs65],
                "expected_raw_action_15": [round(float(v), 6) for v in raw_act],
                "expected_target_qpos_15": [round(float(v), 6) for v in tgt15],
            })
            sensor = plant.step(tgt15, raw_action=raw_act)
            last_act = raw_act.copy()
    finally:
        plant.close()
    return cases


def generate_golden_vectors(
    output_json: Path | str,
    *,
    policies: tuple[tuple[str, str], ...] = DEFAULT_GOLDEN_POLICIES,
    cases_per_policy: int = 3,
    seed: int = 202612,
) -> dict[str, Any]:
    """Generate deterministic calibration, MuJoCo E2E, and 6-policy ONNX golden vectors."""
    rng = np.random.default_rng(seed)
    policy_entries: list[dict[str, Any]] = []

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1

    for name, rel_path in policies:
        p = ROOT / rel_path
        if not p.is_file():
            continue
        sess = ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"])
        in_meta = sess.get_inputs()[0]
        out_meta = sess.get_outputs()[0]
        obs_dim = int(in_meta.shape[-1])
        act_dim = int(out_meta.shape[-1])

        vectors: list[dict[str, Any]] = []
        for idx in range(cases_per_policy):
            obs = np.zeros(obs_dim, dtype=np.float32) if idx == 0 else rng.uniform(-0.35, 0.35, size=(obs_dim,)).astype(np.float32)
            act = np.asarray(sess.run(None, {in_meta.name: obs[None, :]})[0][0][:act_dim], dtype=np.float32)
            vectors.append({
                "case_id": idx,
                "obs": [round(float(v), 6) for v in obs],
                "expected_action": [round(float(v), 6) for v in act],
            })

        policy_entries.append({
            "name": name,
            "path": rel_path,
            "sha256": _sha256_file(p),
            "obs_dim": obs_dim,
            "act_dim": act_dim,
            "vectors": vectors,
        })

    payload = {
        "schema": "microduck-golden-vectors-v2",
        "seed": seed,
        "tolerance": 1e-4,
        "calibration_cases": _build_calibration_golden_cases(),
        "mujoco_e2e_cases": _build_mujoco_e2e_golden_cases(),
        "policies": policy_entries,
    }
    out_p = Path(output_json)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return payload


def _strict_finite_max_diff(got: np.ndarray, exp: np.ndarray) -> tuple[bool, float]:
    """Return `(all_finite_and_shape_match, max_abs_diff)` — never masks NaN/Inf via `max(0.0, nan)`!"""
    a = np.asarray(got, dtype=np.float64)
    b = np.asarray(exp, dtype=np.float64)
    if a.shape != b.shape or not (np.all(np.isfinite(a)) and np.all(np.isfinite(b))):
        return False, float("inf")
    diff = np.abs(a - b)
    if not np.all(np.isfinite(diff)):
        return False, float("inf")
    return True, float(np.max(diff)) if diff.size > 0 else 0.0


def verify_golden_vectors_python(golden_json: Path | str, *, tol: float = 1e-4) -> dict[str, Any]:
    """Independently re-run calibration, MuJoCo E2E (with live ONNX chaining), and ONNX golden vectors in Python."""
    data = json.loads(Path(golden_json).read_text(encoding="utf-8"))
    all_ok = True
    max_calib_err = 0.0
    cal_cases = data.get("calibration_cases", [])
    if not cal_cases:
        all_ok = False
    for c in cal_cases:
        cal = HardwareCalibration(
            imu_roll_bias_rad=c["roll_bias_rad"],
            imu_pitch_bias_rad=c["pitch_bias_rad"],
            imu_gyro_bias_rad_s=list(c["gyro_bias"]),
        )
        g = cal.apply_to_gravity(np.asarray(c["grav_in"], dtype=np.float64))
        w = cal.apply_to_gyro(np.asarray(c["gyro_in"], dtype=np.float64))
        ok_g, dg = _strict_finite_max_diff(g, np.asarray(c["grav_expected"], dtype=np.float64))
        ok_w, dw = _strict_finite_max_diff(w, np.asarray(c["gyro_expected"], dtype=np.float64))
        if not (ok_g and ok_w):
            all_ok = False
            max_calib_err = float("inf")
        else:
            max_calib_err = max(max_calib_err, dg, dw)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1

    max_e2e_err = 0.0
    e2e_cases = data.get("mujoco_e2e_cases", [])
    vel_p = ROOT / "models" / "official_pollen_v2026_12" / "velocity_mouth_v1.onnx"
    vel_sess = ort.InferenceSession(str(vel_p), opts, providers=["CPUExecutionProvider"]) if vel_p.is_file() else None
    if not e2e_cases or vel_sess is None:
        all_ok = False
    else:
        vel_in = vel_sess.get_inputs()[0].name
        for e in e2e_cases:
            cal = HardwareCalibration(
                imu_roll_bias_rad=e["roll_bias_rad"],
                imu_pitch_bias_rad=e["pitch_bias_rad"],
                imu_gyro_bias_rad_s=list(e.get("gyro_bias", [0.0, 0.0, 0.0])),
                joint_zero_offsets_rad=list(e["joint_zero_offsets_rad"]),
            )
            g = project_gravity_from_quat_wxyz(np.asarray(e["quat_wxyz"], dtype=np.float64))
            g_cal = cal.apply_to_gravity(g)
            w_cal = cal.apply_to_gyro(np.asarray(e["gyro"], dtype=np.float64))
            obs65 = assemble_velocity_obs_65_py(
                w_cal, g_cal, np.asarray(e["qpos_15"]), np.asarray(e["qvel_15"]),
                np.asarray(e["last_action_15"]), np.asarray(e["cmd_vel"]), cal,
            )
            # Chain REAL velocity_mouth_v1.onnx inference on obs65 (never trust expected_raw_action_15 blindly!)
            raw_act = np.asarray(vel_sess.run(None, {vel_in: obs65[None, :].astype(np.float32)})[0][0][:15], dtype=np.float64)
            tgt15 = cal.apply_to_targets(DEFAULT_Q_MOUTH_V1 + raw_act)
            checks = [
                _strict_finite_max_diff(g, np.asarray(e["expected_grav"], dtype=np.float64)),
                _strict_finite_max_diff(obs65, np.asarray(e["expected_obs_65"], dtype=np.float64)),
                _strict_finite_max_diff(raw_act, np.asarray(e["expected_raw_action_15"], dtype=np.float64)),
                _strict_finite_max_diff(tgt15, np.asarray(e["expected_target_qpos_15"], dtype=np.float64)),
            ]
            for ok_c, dc in checks:
                if not ok_c:
                    all_ok = False
                    max_e2e_err = float("inf")
                else:
                    max_e2e_err = max(max_e2e_err, dc)

    policy_results: list[dict[str, Any]] = []
    policies_list = data.get("policies", [])
    if not policies_list:
        all_ok = False
    all_ok = all_ok and (max_calib_err <= tol) and (max_e2e_err <= tol)
    for pe in policies_list:
        p = ROOT / pe["path"]
        if not p.is_file():
            policy_results.append({"name": pe["name"], "passed": False, "error": "missing_file"})
            all_ok = False
            continue
        sha_ok = _sha256_file(p) == pe["sha256"]
        sess = ort.InferenceSession(str(p), opts, providers=["CPUExecutionProvider"])
        in_name = sess.get_inputs()[0].name
        max_err = 0.0
        finite_ok = True
        vecs = pe.get("vectors", [])
        if not vecs:
            finite_ok = False
        for v in vecs:
            obs = np.asarray(v["obs"], dtype=np.float32)
            exp = np.asarray(v["expected_action"], dtype=np.float32)
            if obs.shape != (int(pe["obs_dim"]),) or exp.shape != (int(pe["act_dim"]),) or not (np.all(np.isfinite(obs)) and np.all(np.isfinite(exp))):
                finite_ok = False
                max_err = float("inf")
                continue
            got = np.asarray(sess.run(None, {in_name: obs[None, :]})[0][0][: pe["act_dim"]], dtype=np.float32)
            ok_v, dv = _strict_finite_max_diff(got, exp)
            if not ok_v:
                finite_ok = False
                max_err = float("inf")
            else:
                max_err = max(max_err, dv)
        passed = sha_ok and finite_ok and (max_err <= tol)
        if not passed:
            all_ok = False
        policy_results.append({
            "name": pe["name"],
            "sha_match": sha_ok,
            "max_abs_diff": round(max_err, 8) if math.isfinite(max_err) else None,
            "passed": passed,
        })

    return {
        "all_passed": all_ok,
        "max_calibration_err": round(max_calib_err, 8) if math.isfinite(max_calib_err) else None,
        "mujoco_e2e_cases_checked": len(e2e_cases),
        "max_mujoco_e2e_err": round(max_e2e_err, 8) if math.isfinite(max_e2e_err) else None,
        "policies_checked": len(policy_results),
        "policies": policy_results,
    }
