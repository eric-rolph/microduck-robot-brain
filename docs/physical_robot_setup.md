# Physical Microduck Robot Setup

Guide for calibrating, building, and deploying Duck Brain v2 and Universal DuckMotion on the physical Pollen Robotics Microduck biped (factory Rockchip RK3566 or custom Raspberry Pi CM4/CM5 carrier). For RK3566 NPU conversion and 1 GB RAM budgets, also see [docs/rk3566_pollen_deployment.md](rk3566_pollen_deployment.md).

## Hardware overview

- **Dimensions**: 25 cm height, ~800 g weight
- **Actuation**:
  - **Dec 2026 `mouth-v1` (15-DOF)**: 15 Dynamixel XL330 servos (5 per leg, 4 in neck/head, 1 actuated beak/mouth joint)
  - **Legacy (14-DOF)**: 14 Dynamixel XL330 servos (no beak actuator)
- **Sensors**: 6-axis IMU on trunk base, 8x8 matrix Time-of-Flight (ToF) range sensor, wide-angle head camera, stereo microphones
- **Compute**: Raspberry Pi Compute Module 4 (CM4, 4 cores `0-3`) running Linux with `PREEMPT_RT` or `SCHED_FIFO` real-time scheduling
- **Daemons**: C++20 `robotd` (50 Hz real-time ONNX inference, calibration compensation, balance arrest, XL330 slew clamping) and Pollen `robotd`/`tofd` JSON-RPC daemons

## Architecture on physical hardware

```text
User Voice / Text / Web Cockpit
       │
       ▼
┌──────────────────────────────────────────────────────────┐
│ Duck Brain v2 (Python 3.11+, CM4 Cores 1-2, Nice=-5)     │
│  ├─ Tier 1: Stateless intent parser + Faster-Whisper ASR │
│  ├─ Tier 2: WorldState + 2D Bayesian spatial map + ToF   │
│  ├─ Tier 3: AutonomousMind mission arbiter & retry loop  │
│  └─ Tier 4: Hardware bridge (JSON-RPC or POSIX SeqLock)  │
└───────────────────────────┬──────────────────────────────┘
                            │ JSON-RPC 2.0 / POSIX Shared Memory
          ┌─────────────────┴─────────────────┐
          ▼                                   ▼
┌────────────────────────────────┐   ┌─────────────────┐
│ C++20 robotd (Core 3, FIFO 80) │   │ tofd            │
│  ├─ OnnxPolicyRunner (15-DOF)  │   │ /run/tofd/      │
│  ├─ IMU bias + joint trim cal  │   │ tof.sock        │
│  ├─ 25° balance arrest + slew  │   └─────────────────┘
│  └─ 250 ms IPC watchdog        │
└────────────────┬───────────────┘
                 │ Dynamixel Bus (TTL 1 Mbps)
                 ▼
       15x XL330 Servos (mouth-v1)
```

## One-command CM4 deployment

Build a SHA256-manifested deployment archive locally (`output/microduck_cm4_bundle.tar.gz`), copy it to the Pi, install the lightweight Python runtime (`microduck-run`, `microduck-calibrate`, `microduck-sandbox`), apply Core 3 RT systemd units, compile and benchmark C++20 `robotd`, and run hardware pre-flight checks:

```bash
./scripts/deploy_to_cm4.sh duck@microduck.local
```

If ONNX Runtime C++ headers/libraries are installed at a custom prefix on the CM4 (default auto-search checks `/opt/onnxruntime` and `/usr/local/onnxruntime`):

```bash
ONNXRUNTIME_ROOT=/opt/onnxruntime ./scripts/deploy_to_cm4.sh duck@microduck.local
```

## Building and benchmarking C++20 `robotd`

`src/robotd_main.cpp` and `include/onnx_policy_runner.hpp` execute 15-DOF `mouth-v1` policies with zero heap allocations in the 50 Hz control loop, applying hardware calibration trims, 250 ms IPC watchdog protection, 25° near-fall balance arrest, and XL330 per-tick slew clamping.

```bash
# Build portable C++20 daemon (works without ONNX Runtime for IPC & safety verification)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel

# Build with native ONNX Runtime C++ API linked for embedded 50 Hz inference
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DONNXRUNTIME_ROOT=/opt/onnxruntime
cmake --build build --parallel

# Benchmark 1,000 control steps (latency p50 / p95 / p99 in microseconds)
./build/robotd --benchmark 1000 \
  --onnx models/universal_duckmotion/v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx \
  --calib config/hardware_calibration.json
```

Runtime flags supported by `./build/robotd`:
- `--onnx <path>`: Load a `15-DOF` ONNX policy (`65-D` velocity or `330-D` Universal DuckMotion v7) into `OnnxPolicyRunner`
- `--calib <path>`: Load IMU roll/pitch/gyro biases, joint zero trims, and brownout cutoff from `hardware_calibration.json`
- `--max-slew <rad>`: Override max per-tick XL330 joint slew (default `0.24 rad/tick` at 50 Hz)
- `--benchmark <N>`: Run `N` zero-allocation control ticks and print mean/p50/p95/p99 latency without binding hardware
- `--verify-golden <json>` (`--require-onnx`, `--ort-lib <lib>`): Verify bit-level calibration, 65-D & 330-D MuJoCo E2E, SHA-256 integrity, and 7-policy ONNX parity against Python reference vectors

## Physical hardware calibration (`microduck-calibrate`)

Before running untethered policies on a physical robot, measure the IMU roll/pitch/gyro resting bias, per-joint zero-pose offsets, and battery cutoff thresholds into `config/hardware_calibration.json`. Both Python `AutonomousRuntime` and C++20 `robotd` load and bounds-check the same JSON schema.

```bash
# 1. Measure live IMU bias and joint trims while Microduck stands still on a flat surface
microduck-calibrate --live --output config/hardware_calibration.json

# 2. Or generate a synthetic calibration file in MuJoCo simulation for offline testing
microduck-calibrate --sim --output config/hardware_calibration.json

# 3. Validate bounds, finite values, and 15-DOF joint ordering on an existing profile
microduck-calibrate --verify config/hardware_calibration.json
```

`microduck-calibrate --verify` checks that:
- All 15 `mouth-v1` joints match canonical ordering (`left_hip_yaw` through `mouth`).
- Static IMU pitch/roll offsets stay within safe physical tolerances (`<= 8.0°`) and gyro drift is bounded.
- Joint zero trims stay within `±15.0°` (warning above `±8.0°`) and mechanical backlash is `<= 3.0°`.
- Battery open-circuit voltage is `>= 6.8 V` with internal resistance `<= 0.45 Ω`.

## Manual deployment modes

### Mode 1: Onboard CM4 execution

1. Clone the repository to `/home/duck/microduck-robot-brain`:
   ```bash
   git clone https://github.com/eric-rolph/microduck-robot-brain.git /home/duck/microduck-robot-brain
   cd /home/duck/microduck-robot-brain
   ```

2. Create a virtual environment and install the lightweight runtime (no PyTorch or MuJoCo required on CM4):
   ```bash
   python3 -m venv .venv
   source .venv/bin/activate
   pip install -e .
   ```

3. Run calibration and pre-flight hardware diagnostics:
   ```bash
   microduck-calibrate --live --output config/hardware_calibration.json
   python3 scripts/check_physical_duck.py
   ```

4. Install systemd units for automatic launch and Core 3 isolation:
   ```bash
   sudo cp sysctl/99-realtime.conf /etc/sysctl.d/
   sudo sysctl --system
   sudo mkdir -p /etc/systemd/system.conf.d
   sudo cp systemd/10-cpu-affinity.conf /etc/systemd/system.conf.d/
   sudo cp systemd/realtime.slice /etc/systemd/system/
   sudo cp systemd/robotd.service /etc/systemd/system/
   sudo cp systemd/microduck-brain.service /etc/systemd/system/
   sudo systemctl daemon-reload
   sudo systemctl enable --now microduck-brain.service
   ```

5. Inspect service logs:
   ```bash
   journalctl -u microduck-brain.service -f
   ```

### Mode 2: Remote workstation control over Wi-Fi

Run Duck Brain v2 on a laptop or workstation while Microduck runs `robotd` and `tofd` onboard:

1. Forward sockets over SSH:
   ```bash
   ssh -N -L 8088:/run/robotd.sock -L 8089:/run/tofd/tof.sock duck@microduck.local
   ```

2. Run pre-flight checks against forwarded ports:
   ```bash
   python scripts/check_physical_duck.py --endpoint localhost:8088 --tof-endpoint localhost:8089
   ```

3. Launch the interactive console and telemetry cockpit:
   ```bash
   python scripts/run_physical_microduck.py --endpoint localhost:8088 --tof-endpoint localhost:8089 --interactive --dashboard
   ```

## Pre-flight hardware checks

Run `scripts/check_physical_duck.py` before untethered operation. It checks 5 gates:

1. **Daemon reachability**: Confirms JSON-RPC communication with `robotd`.
2. **Battery voltage**:
   - Above `7.0 V`: Optimal (2S LiPo).
   - `6.5 V` to `7.0 V`: Warning, recharge recommended.
   - Below `6.5 V`: Lockout — locomotion is blocked to prevent brownouts and Dynamixel controller resets.
3. **Safety flags**: Verifies `fallen == false` and `limp == false`.
4. **ToF depth sensor**: Verifies 8x8 matrix distance streaming from `tofd`.
5. **Actuator smoke test**: Executes non-locomotive motion (beak open/close, head tilt, quack sound).

Offline / CI dry run:
```bash
python scripts/check_physical_duck.py --dry-run
```

## Interactive voice and text commands

In interactive mode (`--interactive`), you can issue commands directly at the console prompt:

| Command | Action |
|---|---|
| `come` / `follow` | Enters reactive approach loop with balance-gated head scan |
| `kick the red ball` | Approaches ball, aligns striker foot, kicks, and verifies displacement with bounded retries |
| `somersault` | Verifies `>= 1.15 m` ToF clearance (repositions if blocked), runs `roulade_mouth_v1`, then queues an autonomous bow |
| `bow` / `kick` | Stops locomotion and dispatches verified episodic ONNX skill |
| `sit` | Triggers `sit_toggle` episodic skill |
| `quack` | Plays duck sound through speaker |
| `stop` / `halt` | Deterministic hard emergency stop (zeros all velocities immediately) |
| `wait` | Returns to idle balance-gated ambient head scan |
| `status` | Prints live battery voltage, stability trigger, roughness, and forward clearance |
| `exit` | Stops robot and terminates cleanly |

## Safety guardrails

- **Brownout protection**: Monitored through a debounced dual-threshold Schmitt trigger (`4` consecutive ticks / `80 ms` below `6.5 V` to trip — preventing nuisance mid-stride trips on 20–40 ms current spikes — immediate 1-tick trip on hard collapse `< 5.8 V`, releasing at `>= 6.8 V`).
- **Near-fall balance arrest & fall latch**: At 50 Hz, body tilt exceeding `25°` engages balance arrest and damps velocities (with hard neutral hold above `42°` in 330-D mode); sustained tilt above `58°` (or `safety.fallen`) latches fallen state and aborts active plans.
- **XL330 slew rate clamp & 250 ms IPC watchdog**: `robotd` clamps per-tick joint deltas (`0.24 rad/tick` default for 65-D velocity; `0.50 rad/tick` recommended for agile 330-D PD-offset stepping). If the Duck Brain heartbeat stalls for `> 250 ms`, `robotd` holds zero-velocity active balance in 65-D mode or smoothly slews to the calibrated neutral stance in 330-D mode. *(Note: `DynamixelTransport` provides the CM4 TTL/UART HAL interface boundary pending final DynamixelSDK bus wiring when physical hardware arrives.)*
- **CPU core isolation**: On the 4-core Raspberry Pi CM4 (`cores 0-3`), `systemd/robotd.service` pins the 50 Hz motor daemon to Core 3 (`CPUAffinity=3`, `CPUSchedulingPolicy=fifo`, `CPUSchedulingPriority=80`), OS housekeeping uses Cores `0-2` (`10-cpu-affinity.conf`), and Duck Brain runs on Cores `1-2` (`CPUAffinity=1,2`, `Nice=-5`).
