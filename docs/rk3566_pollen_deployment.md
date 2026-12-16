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
- `head_camera_detector_sim2real_s_int8.onnx` (weight-only QUInt8 ONNX via `quantize_dynamic` for compact storage, verified on rendered MuJoCo head-camera frames for `bbox_l1_px`, `class_score_mae`, and `top1_conf_drift`)
- `convert_to_rknn_rk3566.py` + `calib_images.txt` + `calib/*.jpg` (turnkey x86_64 host `rknn-toolkit2` conversion package targeting full activation-calibrated asymmetric INT8 execution on the RK3566 0.8 TOPS NPU)
- `rk3566_detector_manifest.json`

## 2. Build and deploy the RK3566 bundle

```bash
# Build SHA256-verified RK3566 archive locally
python scripts/build_cm4_bundle.py --target rk3566 --output output/microduck_rk3566_bundle.tar.gz

# Deploy over SSH, build Cortex-A55 C++20 robotd, and verify golden vectors
./scripts/deploy_to_rk3566.sh duck@microduck.local
# Windows PowerShell:
# .\scripts\deploy_to_rk3566.ps1 -TargetHost duck@microduck.local
```

## 3. Connect to Pollen `robotd` JSON-RPC & Pre-Arrival HIL Rehearsal

`microduck_brain.rk3566_support.PollenRobotdContract` and `PollenJsonRpcClient` speak Pollen's native `robotd` JSON-RPC 2.0 protocol (`robot.health`, `robot.subscribe`, `robot.move` with `vx/vy/vyaw`, `robot.do`, `robot.stop`, `robot.sound`), validate `battery` / `safety.{fallen,limp}` / `14/15`-DOF `joint_positions` payloads, and support `/run/robotd.sock`, `host:port`, and `tcp://host:port` endpoints.

Before hardware arrives, rehearse the full Day-1 pre-flight and live calibration flow against MuJoCo physics using `scripts/mock_pollen_robotd.py` and follow [docs/day1_bringup_checklist.md](day1_bringup_checklist.md).
