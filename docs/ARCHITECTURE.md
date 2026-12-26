# Microduck Robot Brain — Architecture & Execution Map

This document defines the canonical runtime architecture, hardware communication paths, motion-retargeting front end, and module ownership across `microduck-robot-brain`.

> **Scope:** All benchmarked neural policies and perception models are currently verified in 50 Hz BAM M6 MuJoCo simulation. Physical Rockchip RK3566 latency and hardware-in-the-loop rollout numbers remain pending unit arrival.

---

## 1. Canonical Four-Tier Autonomy Stack (Duck Brain v2)

LLM/speech parsing is isolated at the input boundary and never executes inside the 50 Hz bipedal control loop.

```text
Live Mic / WAV / Dashboard Text
  └─ Tier 1: VerbalMissionProcessor + LiveAudioInteractionBus (off-thread Whisper ASR + Kokoro echo mute gate)
       └─ Tier 2: WorldState + SpatialObjectMemory (10–20 Hz; IMU tilt/thermal/battery hysteresis, 8x8 ToF 3-sector clearance, visual debounce)
            └─ Tier 3: AutonomousDuckMind (10–20 Hz; drive/priority arbitration, clearance guard < 1.15 m, bounded kick retry, post-roll bow)
                 └─ Tier 4: 50 Hz Motor Executor (AutonomousMicroduckRuntime / C++20 robotd)
                      ├─ Pollen mouth-v1 skills (65-D -> 15-D): velocity, roulade, ball_kick_left, deep_bow_v2, ground_pick, spin
                      ├─ Universal DuckMotion v7 (330-D -> 15-D, 5-tick proprio history): tracked mocap/BVH/video clips
                      └─ Hierarchical Visuomotor Soccer v5 (RGB 64x64 + 36-D proprio -> 4-D [vx, vy, vyaw, kick_prob])
```

### Module Ownership (Canonical vs. Legacy / Research)

| Module / Class | Path | Status | Purpose |
| :--- | :--- | :--- | :--- |
| `AutonomousMicroduckRuntime` | `microduck_brain/autonomous_runtime.py` | **Canonical (Production)** | Unified 50 Hz Tier 1–4 runtime supporting MuJoCo sim and `PollenRobotdClient` |
| `AutonomousDuckMind` | `microduck_brain/autonomous_mind.py` | **Canonical (Production)** | Intrinsic drives, mood, priority arbitration, and meta-cognitive state |
| `UniversalDuckMotionPlayer` | `microduck_brain/universal_duckmotion_player.py` | **Canonical (Production)** | 50 Hz ONNX motion-tracking executor with 5-tick history buffer & auto-filtering |
| `PollenRobotdClient` / `PollenTofClient` | `microduck_brain/pollen_bridge.py` | **Canonical (Path A)** | Line-delimited JSON-RPC 2.0 client matching Pollen `duck-ipc-proto` (`API_VERSION = 73`) |
| `DynamixelTransport` + `ImuToDxlSflpDecoder` | `include/hardware_transport.hpp` | **Canonical (Path B)** | Standalone C++20 Protocol 2.0 UART bus (`0x8A` Fast Sync Read, ID `200` IMU, EEPROM checks) |
| `ExecutiveV3Bridge` | `microduck_brain/live_sandbox.py` | **Studio / Optional** | Local GGUF intent-router adapter inside the interactive MuJoCo Studio |
| `MicroduckCognitiveBrain` | `microduck_brain/cognitive_brain.py` | **Research / Optional** | Optional Gemini VLM + `SpatialCognitiveReasoner` high-level reasoning prototype |
| `DuckMotionBrainExecutive` | `microduck_brain/duckmotion_brain_executive.py` | **Legacy (14-DOF)** | Pre-`mouth-v1` 61-D `velstand.onnx` handover state machine (retained for backwards tests) |

---

## 2. Dual Hardware Execution Paths (Path A vs. Path B)

### Path A — Factory Pollen Microduck (Rockchip RK3566, Rust `robotd`)
- **Transport:** Unix domain sockets `/run/robotd.sock` and `/run/tofd/tof.sock` (or TCP for local HIL simulation via `scripts/mock_pollen_robotd.py`).
- **Contract (`API_VERSION = 73`):** Strictly subset-checked against `external/pollen/microduck/duck-ipc-proto/src/lib.rs` in `tests/test_pollen_ipc_contract.py`.
  - Handshake: `hello` includes `api_version = 73`.
  - State stream: `robot.subscribe` delivers flat 15-element `joints`, `velocities`, `currents_ma`, and `safety` / `imu` structs.
  - Health check: `robot.health` returns split `HealthResult` (`healthy`, `degraded`, optional `battery`, `motors.max_c`, `bus`).
  - Commands: `robot.move` (`vx, vy, vyaw`), `robot.sound` (`{"tag": ...}` using official `SoundTag` enum), `robot.look` (`x, y, z, neck_pitch`), `robot.head`, `robot.pose`, `robot.mouth`, `robot.do` (`{"skill": ...}`).
  - ToF stream: `tof.stream` emits 8×8 `distance_mm` matrices with `seq` and `t_ns`.
- **Note:** Factory Rust `robotd` owns `/run/robotd.sock` and rejects raw joint-angle streaming; C++20 `PollenSocketBridgeTransport` intentionally fails closed under Path A.

### Path B — Standalone C++20 Real-Time Daemon (`include/` & `src/`)
- **Scheduling:** Core-3 `SCHED_FIFO`, pre-faulted stack, deferred `mlockall`, lock-free `SeqLock` shared memory, and zero heap allocations verified across 10,000 ticks in `tests/cpp/test_robotd_unit.cpp`.
- **Servo ID Map:** Canonical `DEFAULT_SERVO_IDS = {20..24, 30..34, 10..14}` (left leg, neck/head/mouth, right leg; factory ID `1` and IMU ID `200` reserved).
- **Protocol 2.0 Fast Sync Read (`0x8A`):** Single broadcast read across 16 devices `[IMU 200, 15 XL330s]` at register `124` (`12` bytes: PWM, current, velocity, position) plus lower-rate `SYNC_READ` at register `144` (`3` bytes: input voltage, temperature).
- **`imu_to_dxl` v2 Decoder (`ImuToDxlSflpDecoder`):** Exact C++20 port of Pollen's `duck-control/src/imu.rs` (`DEFAULT_MOUNT` `+90° Y` and `BETA_MOUNT` identity, IEEE-754 binary16 SFLP quaternion decoding, zero-block hold, 3-sample median spike filter, 25-sample `ready()` gate) paired with `StaleImuTracker` (`STALE_RUN_WARN = 25`).
- **Startup EEPROM Audit (`verify_and_fix_eeprom`):** Verifies and repairs `return_delay_time = 0` (`addr 9`) and `shutdown = 52` (`addr 63`) across all 15 servos with torque disabled before arming.
- **Safety Supervisor:** 3-tier `SOFT_ARREST -> DAMPED_STAND -> LIMP_TORQUE_OFF` enforcing hard XL330 joint limits (`MOUTH_V1_Q_MIN`/`MAX`), per-tick slew clamping (`--max-slew 0.24 rad/tick`), brownout, thermal, stall, HW error bit, sensor loss, and ONNX NaN watchdogs.

---

## 3. Global Spacetime Cubic B-Spline Retargeting Front End

Located in `duckmotion_factory/spacetime_retarget_optimizer.py` and wired into `duckmotion_factory/dance_retarget.py` and `duckmotion_factory/bank_physics_filter.py` (`--spacetime-bspline`, spawn-safe `ProcessPoolExecutor`):

1. **Despiking:** Removes isolated 1-frame retarget outliers before spline optimization.
2. **2-Level Coarse-to-Fine Cubic B-Spline Displacement (`d(t)`):** Inspired by Gleicher (1998), Lee & Shin (1999), Kovar et al. (2002), and Tak & Ko (2005). Optimizes low-frequency displacement knots (stride `8 -> 4` ticks at 50 Hz) via damped Levenberg-Marquardt over analytical MuJoCo Jacobians (`mj_jacSite`, `mj_jacSubtreeCom`), stance-foot XY pinning, sole flatness, LIPM ZMP support margin, and XL330 joint-limit / slew penalties.
3. **Zero-Phase Hard Slew Projection:** Enforces `<= 0.22 rad/tick` per-joint slew bounds and hard XL330 URDF limits prior to PPO/DAgger training.

---

## 4. Day-1 Transfer & Bring-Up Safety Ladder

- `scripts/day1_hardware_sysid.py` measures real XL330 step response, backlash deadband, bus RTT/jitter, battery sag, and static IMU bias -> `config/hardware_calibration.json`.
- `scripts/day1_bringup_cli.py` enforces 5 sequential stages (`0: bench_hang`, `1: static_stand`, `2: low_speed_vel`, `3: v7_expressive`, `4: v7_tether_walk` requiring `--confirm-tether-and-mat`).
- `scripts/day1_real_camera_finetune.py` captures real RK3566 frames for detector fine-tuning and real-frame INT8 `.rknn` recalibration.
- `scripts/deploy_to_rk3566.sh` stages SHA-256-verified bundles and builds C++20 `robotd` with `--parallel 1` for 1 GB RAM safety.

---

## 5. Verification & Reproduction Entry Points

- Python suite: `python -m pytest -p no:xonsh tests/ -q`
- Pollen wire-protocol parity: `pytest -p no:xonsh tests/test_pollen_ipc_contract.py`
- Release claims & licensing parity: `pytest -p no:xonsh tests/test_release_claims_parity.py`
- C++20 RT safety & Protocol 2.0 loopback: `ctest --test-dir build -C Release --output-on-failure`
- Consolidated benchmark runner: `python scripts/reproduce_all_benchmarks.py`
