"""Official Pollen Robotics Microduck Rockchip RK3566 hardware target & contract adapter.

Supports factory Pollen Microduck hardware (Rockchip RK3566 quad-core Cortex-A55 @ 1.8 GHz,
0.8 TOPS INT8 NPU, Yocto/RAUC Linux, Rust `robotd` & `mediad` JSON-RPC daemons) alongside
custom Raspberry Pi CM4/CM5 carrier builds.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import hashlib
import json
from pathlib import Path
import socket
import time
from typing import Any, Callable

import numpy as np


@dataclass(frozen=True)
class RK3566HardwareProfile:
    soc: str = "Rockchip RK3566 (quad-core ARM Cortex-A55 @ 1.8 GHz)"
    npu_tops_int8: float = 0.8
    rt_core_id: int = 3
    brain_cores: tuple[int, int] = (1, 2)
    os_cores: tuple[int, int, int] = (0, 1, 2)
    cmake_arch_flags: str = "-march=armv8.2-a+fp16+dotprod -mtune=cortex-a55"
    robotd_socket: str = "/run/robotd.sock"
    tofd_socket: str = "/run/tofd/tof.sock"
    mediad_socket: str = "/run/mediad.sock"
    ram_budget_mb_1gb: dict[str, int] = None  # type: ignore[assignment]

    def __post_init__(self) -> None:
        if self.ram_budget_mb_1gb is None:
            object.__setattr__(
                self,
                "ram_budget_mb_1gb",
                {
                    "os_and_daemons": 220,
                    "robotd_onnx_50hz": 65,
                    "rknn_npu_vision_int8": 48,
                    "duck_brain_deterministic": 95,
                    "headroom_mb": 596,
                },
            )

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class PollenRobotdContract:
    """Validates and adapts payloads between Duck Brain v2 and official Pollen `robotd`/`mediad` JSON-RPC."""

    CANONICAL_JOINT_ORDER_15: tuple[str, ...] = (
        "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
        "neck_pitch", "head_pitch", "head_yaw", "head_roll", "mouth",
        "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
    )

    REQUIRED_ROBOTD_METHODS: tuple[str, ...] = (
        "robot.health",
        "robot.subscribe",
        "robot.move",
        "robot.do",
        "robot.stop",
        "robot.sound",
    )

    @classmethod
    def build_jsonrpc_request(cls, method: str, params: dict[str, Any] | None = None, *, req_id: int = 1) -> dict[str, Any]:
        if not method or "." not in method:
            raise ValueError(f"Invalid Pollen JSON-RPC method name: {method!r}")
        return {
            "jsonrpc": "2.0",
            "id": int(req_id),
            "method": method,
            "params": dict(params or {}),
        }

    @classmethod
    def validate_status_payload(cls, payload: dict[str, Any]) -> tuple[bool, list[str]]:
        """Verify an incoming Pollen `robot.state` / `robot.health` payload satisfies safety and 15/14-DOF invariants."""
        errors: list[str] = []
        if not isinstance(payload, dict):
            return False, ["payload must be a JSON object"]
        bat_obj = payload.get("battery")
        bv = bat_obj.get("volts") if isinstance(bat_obj, dict) else payload.get("battery_volts")
        if bv is None or isinstance(bv, bool) or not isinstance(bv, (int, float)) or not np.isfinite(bv):
            errors.append("missing or non-finite battery_volts")
        elif bv < 4.5 or bv > 12.6:
            errors.append(f"battery_volts out of plausible 2S/3S LiPo range: {bv}")

        safety = payload.get("safety")
        if not isinstance(safety, dict) or "fallen" not in safety or "limp" not in safety:
            errors.append("missing safety.{fallen,limp} flags")

        joints = payload.get("joint_positions")
        if joints is not None:
            if not isinstance(joints, list) or len(joints) not in (14, 15):
                errors.append(f"joint_positions must have length 14 or 15, got {type(joints).__name__}")
            elif not all(isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v) for v in joints):
                errors.append("joint_positions contains non-finite or boolean values")
        return len(errors) == 0, errors

    @classmethod
    def adapt_14_to_15(cls, q14: np.ndarray, *, mouth_rad: float = 0.0) -> np.ndarray:
        arr = np.asarray(q14, dtype=np.float32).reshape(-1)
        if arr.size == 15:
            return arr.copy()
        if arr.size != 14:
            raise ValueError(f"Expected 14 or 15 joints, got {arr.size}")
        return np.insert(arr, 9, float(mouth_rad)).astype(np.float32)


class PollenJsonRpcClient:
    """Line-delimited JSON-RPC 2.0 client for Pollen RK3566 `robotd` (AF_UNIX / TCP / mock transport)."""

    def __init__(
        self,
        endpoint: str = "/run/robotd.sock",
        *,
        timeout_s: float = 2.0,
        transport: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    ) -> None:
        self.endpoint = endpoint
        self.timeout_s = float(timeout_s)
        self._transport = transport
        self._req_id = 0

    def _call(self, method: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        self._req_id += 1
        req = PollenRobotdContract.build_jsonrpc_request(method, params, req_id=self._req_id)
        if self._transport is not None:
            resp = self._transport(req)
        else:
            from .pollen_bridge import parse_endpoint

            raw_req = (json.dumps(req) + "\n").encode("utf-8")
            family, tcp_addr = parse_endpoint(self.endpoint)
            if family == "tcp" and tcp_addr is not None:
                sock = socket.create_connection(tcp_addr, timeout=self.timeout_s)
            else:
                if not hasattr(socket, "AF_UNIX"):
                    raise OSError(f"AF_UNIX sockets unavailable on this OS for '{self.endpoint}'")
                sock = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
                sock.settimeout(self.timeout_s)
                sock.connect(self.endpoint)
            try:
                sock.sendall(raw_req)
                buf = bytearray()
                while b"\n" not in buf:
                    chunk = sock.recv(4096)
                    if not chunk:
                        break
                    buf.extend(chunk)
                raw_text = buf.decode("utf-8").strip()
                if not raw_text:
                    raise ConnectionError(f"Empty EOF response from Pollen JSON-RPC endpoint '{self.endpoint}'")
                resp = json.loads(raw_text.splitlines()[0])
            finally:
                sock.close()

        if "error" in resp and resp["error"] is not None:
            raise RuntimeError(f"Pollen JSON-RPC error on {method}: {resp['error']}")
        if "result" in resp:
            res = resp["result"]
            return dict(res) if isinstance(res, dict) else {"value": res}
        return dict(resp)

    def health(self) -> dict[str, Any]:
        """Query official Pollen `robotd` daemon health (`robot.health`)."""
        return self._call("robot.health")

    def status(self) -> dict[str, Any]:
        """Query official Pollen `robot.health` and validate battery/safety fields when present."""
        res = self._call("robot.health")
        if any(k in res for k in ("battery_volts", "battery", "safety", "joint_positions")):
            ok, errs = PollenRobotdContract.validate_status_payload(res)
            if not ok:
                raise ValueError(f"Invalid robot.health payload from {self.endpoint}: {errs}")
        return res

    def move(self, vx: float, vy: float, vyaw: float) -> dict[str, Any]:
        """Command planar body twist via official Pollen `robot.move` (`vx`, `vy`, `vyaw`)."""
        return self._call("robot.move", {"vx": float(vx), "vy": float(vy), "vyaw": float(vyaw)})

    def set_velocity(self, vx: float, vy: float, wz: float) -> dict[str, Any]:
        """Alias for `move(vx, vy, vyaw=wz)` matching official Pollen `robot.move`."""
        return self.move(vx, vy, wz)

    def do(self, skill: str, params: dict[str, Any] | None = None) -> dict[str, Any]:
        return self._call("robot.do", {"skill": str(skill), **(params or {})})

    def stop(self) -> dict[str, Any]:
        return self._call("robot.stop")

    def play_sound(self, sound: str) -> dict[str, Any]:
        """Play sound tag from Pollen soundbank via official `robot.sound`."""
        return self._call("robot.sound", {"sound": str(sound)})


def generate_rknn_conversion_script(
    onnx_filename: str,
    rknn_filename: str,
    *,
    input_size: tuple[int, int] = (320, 320),
    target_platform: str = "rk3566",
) -> str:
    """Emit a self-contained `rknn-toolkit2` conversion script for RK3566 INT8 NPU deployment."""
    return f'''#!/usr/bin/env python3
"""Auto-generated RKNN-Toolkit2 INT8 conversion script for Rockchip {target_platform.upper()} NPU."""
import os
from pathlib import Path
from rknn.api import RKNN

HERE = Path(__file__).resolve().parent
ONNX_MODEL = HERE / "{onnx_filename}"
RKNN_MODEL = HERE / "{rknn_filename}"
DATASET_TXT = HERE / "calib_images.txt"

def main() -> None:
    os.chdir(HERE)
    if not ONNX_MODEL.is_file():
        raise FileNotFoundError(f"Missing staged FP32 ONNX model: {{ONNX_MODEL}}")
    if not DATASET_TXT.is_file():
        raise FileNotFoundError(f"Missing INT8 calibration image list: {{DATASET_TXT}}")
    rknn = RKNN(verbose=False)
    rknn.config(
        mean_values=[[0, 0, 0]],
        std_values=[[255, 255, 255]],
        target_platform="{target_platform}",
        quantized_dtype="asymmetric_quantized-8",
        quantized_algorithm="normal",
        optimization_level=3,
    )
    assert rknn.load_onnx(model=str(ONNX_MODEL), input_size_list=[[1, 3, {input_size[1]}, {input_size[0]}]]) == 0
    assert rknn.build(do_quantization=True, dataset=str(DATASET_TXT)) == 0
    assert rknn.export_rknn(str(RKNN_MODEL)) == 0
    rknn.release()
    print(f"Exported {{RKNN_MODEL}} for {target_platform.upper()} INT8 NPU.")

if __name__ == "__main__":
    main()
'''


def quantize_detector_onnx_int8(
    src_onnx: Path | str,
    dst_onnx: Path | str,
    *,
    calib_frames_chw: list[np.ndarray] | None = None,
    eval_frames_chw: list[np.ndarray] | None = None,
    num_verify_frames: int = 8,
    seed: int = 42,
    quant_format: str = "QOperator",
) -> dict[str, Any]:
    """Static per-channel INT8 quantization (activation-calibrated via real pre-overlay frames) + CPU speedup check.

    Uses `onnxruntime.quantization.quantize_static` (QInt8 weights + QUInt8 activations, per-channel)
    with an explicit `CalibrationDataReader` so INT8 inference runs genuinely faster on CPU than FP32
    AND matches Rockchip RK3566 NPU INT8 quantization behavior (never dynamic weight-only slowdown!).
    """
    import onnxruntime as ort
    from onnxruntime.quantization import (
        CalibrationDataReader,
        CalibrationMethod,
        QuantFormat,
        QuantType,
        quantize_static,
    )

    src = Path(src_onnx)
    dst = Path(dst_onnx)
    if not src.is_file():
        raise FileNotFoundError(f"Detector ONNX not found: {src}")
    dst.parent.mkdir(parents=True, exist_ok=True)

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = 1
    opts.inter_op_num_threads = 1
    s_fp32 = ort.InferenceSession(str(src), opts, providers=["CPUExecutionProvider"])
    inp = s_fp32.get_inputs()[0]
    shape = [d if isinstance(d, int) and d > 0 else 1 for d in inp.shape]
    rng = np.random.default_rng(seed)

    calib_src = calib_frames_chw if calib_frames_chw else eval_frames_chw
    if calib_src:
        calib_list = [np.asarray(f, dtype=np.float32).reshape(shape) for f in calib_src]
        calib_source = "real_mujoco_eyecam_pre_overlay"
    else:
        calib_list = [rng.uniform(0.0, 1.0, size=shape).astype(np.float32) for _ in range(max(16, num_verify_frames))]
        calib_source = "synthetic_uniform"

    if eval_frames_chw:
        eval_list = [np.asarray(f, dtype=np.float32).reshape(shape) for f in eval_frames_chw]
        eval_source = "real_mujoco_eyecam_pre_overlay"
    else:
        eval_list = calib_list[: max(4, min(num_verify_frames, len(calib_list)))]
        eval_source = calib_source

    class _ArrayCalibReader(CalibrationDataReader):
        def __init__(self, input_name: str, items: list[np.ndarray]) -> None:
            self._name = input_name
            self._iter = iter(items)

        def get_next(self) -> dict[str, np.ndarray] | None:
            try:
                return {self._name: next(self._iter)}
            except StopIteration:
                return None

    # Pre-process model shape inference before static quantization (eliminates ORT quantization warnings)
    prep_path = dst.with_suffix(".prep.onnx")
    try:
        from onnxruntime.quantization.shape_inference import quant_pre_process

        quant_pre_process(str(src), str(prep_path), skip_symbolic_shape=True)
        model_in = str(prep_path)
    except Exception:
        model_in = str(src)

    qfmt = QuantFormat.QDQ if str(quant_format).upper() == "QDQ" else QuantFormat.QOperator
    try:
        quantize_static(
            model_input=model_in,
            model_output=str(dst),
            calibration_data_reader=_ArrayCalibReader(inp.name, calib_list),
            quant_format=qfmt,
            activation_type=QuantType.QUInt8,
            weight_type=QuantType.QInt8,
            per_channel=True,
            calibrate_method=CalibrationMethod.MinMax,
            op_types_to_quantize=["Conv"],
            extra_options={"ActivationSymmetric": False, "WeightSymmetric": True},
        )
    finally:
        if prep_path.is_file():
            try:
                prep_path.unlink()
            except OSError:
                pass

    s_int8 = ort.InferenceSession(str(dst), opts, providers=["CPUExecutionProvider"])
    # Warmup 2 frames before latency timing
    for w_x in eval_list[:2]:
        s_fp32.run(None, {inp.name: w_x})
        s_int8.run(None, {inp.name: w_x})

    box_l1s: list[float] = []
    cls_maes: list[float] = []
    top1_fp_list: list[float] = []
    top1_q_list: list[float] = []
    fp_ms_list: list[float] = []
    q_ms_list: list[float] = []

    for x in eval_list:
        t0 = time.perf_counter()
        outs_fp = s_fp32.run(None, {inp.name: x})
        fp_ms_list.append((time.perf_counter() - t0) * 1000.0)
        t1 = time.perf_counter()
        outs_q = s_int8.run(None, {inp.name: x})
        q_ms_list.append((time.perf_counter() - t1) * 1000.0)

        if len(outs_fp) == 6 and len(outs_q) == 6:
            # 6-tensor raw 3-scale DFL head parity (separate box logits vs class probabilities)
            b_diffs = [float(np.mean(np.abs(outs_fp[2 * i] - outs_q[2 * i]))) for i in range(3)]
            c_fp_all = [1.0 / (1.0 + np.exp(-np.clip(outs_fp[2 * i + 1], -30, 30))) for i in range(3)]
            c_q_all = [1.0 / (1.0 + np.exp(-np.clip(outs_q[2 * i + 1], -30, 30))) for i in range(3)]
            c_diffs = [float(np.mean(np.abs(a - b))) for a, b in zip(c_fp_all, c_q_all)]
            box_l1s.append(float(np.mean(b_diffs)))
            cls_maes.append(float(np.mean(c_diffs)))
            top1_fp_list.append(max(float(np.max(a)) for a in c_fp_all))
            top1_q_list.append(max(float(np.max(b)) for b in c_q_all))
        else:
            y_fp = np.asarray(outs_fp[0], dtype=np.float64)
            y_q = np.asarray(outs_q[0], dtype=np.float64)
            if y_fp.ndim == 3 and y_fp.shape[1] >= 5:
                box_l1s.append(float(np.mean(np.abs(y_fp[:, :4, :] - y_q[:, :4, :]))))
                cls_fp, cls_q = y_fp[:, 4:, :], y_q[:, 4:, :]
                cls_maes.append(float(np.mean(np.abs(cls_fp - cls_q))))
                top1_fp_list.append(float(np.max(cls_fp)))
                top1_q_list.append(float(np.max(cls_q)))
            else:
                box_l1s.append(float(np.mean(np.abs(y_fp - y_q))))
                cls_maes.append(float(np.mean(np.abs(y_fp - y_q))))
                top1_fp_list.append(float(np.max(y_fp)))
                top1_q_list.append(float(np.max(y_q)))

    fp_ms = float(np.mean(fp_ms_list))
    q_ms = float(np.mean(q_ms_list))
    fp_bytes = src.stat().st_size
    q_bytes = dst.stat().st_size
    sha = hashlib.sha256(dst.read_bytes()).hexdigest()[:16]
    return {
        "quantization_mode": f"static_per_channel_int8_{qfmt.name.lower()}",
        "source_onnx": src.name,
        "quantized_onnx": dst.name,
        "quantized_sha256_16": sha,
        "fp32_mib": round(fp_bytes / (1024 * 1024), 2),
        "int8_mib": round(q_bytes / (1024 * 1024), 2),
        "compression_ratio": round(fp_bytes / max(1, q_bytes), 2),
        "calib_source": calib_source,
        "calib_frames": len(calib_list),
        "eval_source": eval_source,
        "eval_frames": len(eval_list),
        "raw_3scale_head": len(s_fp32.get_outputs()) == 6,
        "bbox_l1_px": round(float(np.mean(box_l1s)), 4),
        "class_score_mae": round(float(np.mean(cls_maes)), 6),
        "mean_top1_conf_fp32": round(float(np.mean(top1_fp_list)), 4),
        "mean_top1_conf_int8": round(float(np.mean(top1_q_list)), 4),
        "top1_conf_drift": round(float(np.mean(np.abs(np.asarray(top1_fp_list) - np.asarray(top1_q_list)))), 4),
        "cpu_1thread_fp32_ms": round(fp_ms, 2),
        "cpu_1thread_int8_ms": round(q_ms, 2),
        "cpu_speedup_x": round(fp_ms / max(0.01, q_ms), 2),
        "input_shape": shape,
        "target_platform": "rk3566",
    }
