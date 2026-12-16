# Official Pollen Microduck (Rockchip RK3566) Deployment Guide

Factory Pollen Robotics Microduck units run on a custom **Rockchip RK3566** mainboard (quad-core ARM Cortex-A55 @ 1.8 GHz, 0.8 TOPS INT8 NPU, Yocto Linux with RAUC A/B updates, and Pollen's Rust `robotd` / `mediad` daemons).

This repository supports **both** factory RK3566 Microduck hardware and custom Raspberry Pi CM4/CM5 carrier builds.

## Memory budget on 1 GB RK3566 boards

| Component | Footprint (MB) | Notes |
| :--- | :---: | :--- |
| Yocto Linux + `robotd` / `tofd` / `mediad` | ~220 MB | Stock OS services |
| 50 Hz `robotd` + `v4_pi_fast.onnx` (`521 KiB`) | ~65 MB | Core 3 `SCHED_FIFO` |
| INT8 vision detector (`RKNN` NPU or INT8 ONNX) | ~48 MB | Offloaded to 0.8 TOPS NPU |
| Duck Brain v2 (deterministic intent + 2D Bayesian map) | ~95 MB | Zero-swap operation |
| **Free headroom** | **~596 MB** | Keep Faster-Whisper / GGUF offboard on 1 GB units |

## 1. Export INT8 detector & RKNN conversion package

```bash
python scripts/export_rknn_detector.py --out-dir output/rk3566_export
```

This generates:
- `head_camera_detector_sim2real_s_int8.onnx` (quantized INT8 ONNX calibrated on rendered MuJoCo head-camera frames with `bbox_l1_px`, `class_score_mae`, and `top1_conf_drift` parity verification)
- `convert_to_rknn_rk3566.py` (turnkey `rknn-toolkit2` script targeting `rk3566` asymmetric INT8 NPU)
- `rk3566_detector_manifest.json`

## 2. Build and deploy the RK3566 bundle

```bash
# Build SHA256-verified RK3566 archive locally
python scripts/build_cm4_bundle.py --target rk3566 --output output/microduck_rk3566_bundle.tar.gz

# Deploy over SSH, build Cortex-A55 C++20 robotd, and verify golden vectors
./scripts/deploy_to_rk3566.sh duck@microduck.local
```

## 3. Connect to Pollen `robotd` JSON-RPC

`microduck_brain.rk3566_support.PollenRobotdContract` validates `robot.status` payloads (`battery_volts`, `safety.{fallen,limp}`, `14/15`-DOF `joint_positions`) and maps canonical `15-DOF mouth-v1` commands cleanly onto `/run/robotd.sock`.
