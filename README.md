# Microduck Robot Brain & Universal DuckMotion

[![CI](https://github.com/eric-rolph/microduck-robot-brain/actions/workflows/ci.yml/badge.svg)](https://github.com/eric-rolph/microduck-robot-brain/actions/workflows/ci.yml)
[![Interactive Showcase](https://img.shields.io/badge/🤗%20Showcase-Live%20Website-E89B22)](https://huggingface.co/spaces/SilentMrE/microduck-universal-duckmotion-showcase)
[![HF Models](https://img.shields.io/badge/🤗%20Models-Universal%20DuckMotion-2563EB)](https://huggingface.co/SilentMrE/microduck-universal-duckmotion)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![C++20 RT](https://img.shields.io/badge/C%2B%2B20-SCHED__FIFO%20%2B%20SeqLock-00599C?logo=cplusplus&logoColor=white)](CMakeLists.txt)
[![MuJoCo 3+](https://img.shields.io/badge/MuJoCo-50Hz%20Sim--to--Real-fbbf24)](microduck_brain/sim/env.py)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-34d399)](LICENSE)

An open-source control stack and universal ONNX motion controller for the **Pollen Robotics Microduck biped** (Dec 2026 `15-DOF mouth-v1` with actuated beak and `14-DOF` legacy).

- **Duck Brain v2** handles voice input, object tracking, Bayesian 2D occupancy mapping, 8×8 Time-of-Flight obstacle clearance, Pollen-compatible audio-synced emotions (`ClosedLoopEmotionOverlay`), and multi-policy switching without running a language model inside the 50 Hz walking loop.
- **Universal DuckMotion** tracks `5,102+` human mocap clips, arbitrary unseen `.bvh` files, and human `.mp4` videos zero-shot at 50 Hz using a single `521 KiB`–`5.03 MiB` ONNX model (with a `330-D` 5-tick history + root-anchor v7 training pipeline and physics-aware Froude bank filter).
- **Microduck Interactive Studio & 3D Browser Twin** provides both a local 50 Hz MuJoCo workbench (4 built-in + custom `.obj` arenas, AI Human Scene Partner, drag-and-drop `.bvh`/`.npz`/`.mp4` testing, A* navigation, live Sim2Real perturbations, oscilloscope, 15-DOF XL330 bars) and a zero-install client-side 3D Browser Twin (`twin.html`).
- **Dual-Hardware C++20 Real-Time Deployment** supports both factory **Rockchip RK3566** Microduck boards (INT8 detector export + RKNN toolkit package + native Pollen `robotd` JSON-RPC) and custom **Raspberry Pi CM4/CM5** builds, backed by bit-level Python/MuJoCo/C++20 ONNX golden-vector parity.

<p align="center">
  <img src="docs/assets/microduck_hero.gif" alt="Microduck 50 Hz MuJoCo voice missions, human mocap retargeting, and unscripted ball physics" width="760" />
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/SilentMrE/microduck-universal-duckmotion-showcase"><strong>Interactive Showcase &amp; Benchmarks</strong></a> &middot;
  <a href="https://silentmre-microduck-universal-duckmotion-showcase.static.hf.space/twin.html"><strong>3D Browser Twin</strong></a> &middot;
  <a href="https://huggingface.co/SilentMrE/microduck-universal-duckmotion"><strong>Download ONNX Weights</strong></a> &middot;
  <a href="#quick-start"><strong>Quick Start</strong></a>
</p>

---

## Capabilities in 50 Hz MuJoCo Physics

### 1. Autonomous Voice, Spatial Memory & Policy Switching (Duck Brain v2)
Processes spoken commands with Faster-Whisper off the audio callback thread (using an echo-suppression mute gate while Kokoro-82M speaks), maintains 3-sector 8×8 ToF clearance cones (`REPOSITION_OPEN_SPACE` before acrobatics if forward clearance is under `1.15 m`), queues a bow automatically after completing a somersault, verifies ball-kick outcomes with bounded retries, enforces a 50 Hz near-fall balance arrest above `25°` tilt, and switches live between `velocity_mouth_v1`, `roulade_mouth_v1`, `ball_kick_left_mouth_v1`, and `UniversalDuckMotionPlayer`.

<p align="center">
  <img src="docs/assets/living_cognitive_strip.png" alt="Duck Brain v2 simulation showing Eye Cam view, active policy switching, autonomous bow, and ball strike" width="760" />
</p>

### 2. Zero-Shot Human Mocap Retargeting (Universal DuckMotion)
Synchronized reference human motion-capture footage (Picture-in-Picture) tracked zero-shot by Microduck on 50 Hz BAM M6 physics without per-clip RL training.

<p align="center">
  <img src="docs/assets/duckmotion_story_pip_strip.png" alt="Side-by-side human mocap reference and 50 Hz Microduck tracking" width="760" />
</p>

### 3. Continuous Skill Chaining & Unscripted Ball Physics
End-to-end 4-tier Duck Brain rollout combining approach walking, deep bow, forward somersaults back to standing, and an unscripted red-ball kick into a 6-block wooden tower using cosine action cross-fading across policy transitions.

<p align="center">
  <img src="docs/assets/red_ball_physics_strip.png" alt="Continuous skill chaining with bow, somersaults, and unscripted ball-to-tower impact" width="760" />
</p>

---

## Measured Benchmarks (50 Hz BAM M6 MuJoCo)

### Universal DuckMotion (`5,102` Clips -> 1 ONNX)
Trained across **Bandai-Namco Motion Dataset 1 & 2**, **Ubisoft LAFAN1**, and **`exptech/g1-moves`** (`4,859` train clips across 41 categories; `85` strictly unseen zero-shot test clips with `0%` source-file overlap):

| Model | Size | Obs -> Act | Hardware Profile | Unseen Zero-Shot | Push Stress (`0.25 m/s` + `±1°` Backlash) | 1-Thread CPU (`p50`) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **`universal_duckmotion_v4_pi_fast.onnx`** | **`521 KiB`** | `124-D -> 15-D` | Distilled `256-256-128` student for Raspberry Pi CM4 (`mouth-v1`) | `85/85` (`100.0%`), `5.74°` RMSE (`2.84°` beak) | `85/85` (`100.0%`), `5.87°` RMSE | `0.023 ms` (`41,099 Hz`) |
| `universal_duckmotion_v4_mouth_v1.onnx` | `5.03 MiB` | `124-D -> 15-D` | `mouth-v1` + `±1°` backlash + metal-gear + voltage sag + push DR | `85/85` (`100.0%`), `5.70°` RMSE (`2.82°` beak) | `84/85` (`98.8%`), `5.90°` RMSE | `0.238 ms` (`4,223 Hz`) |
| `universal_duckmotion_v5_expressive.onnx` | `5.03 MiB` | `126-D -> 15-D` | `mouth-v1` + explicit 2-D foot-contact phase targets | `27/27` (`100.0%`) dynamic unseen (`3.12°` beak) | `76–118 mm` peak unseen foot lifts | `0.24 ms` (`~4,100 Hz`) |
| `universal_duckmotion_v3_5k.onnx` | `5.01 MiB` | `120-D -> 14-D` | Legacy 14-DOF BAM M6 (`4,859` train clips) | `84/85` (`98.8%`, `4.57°`) | — | — |
| `universal_duckmotion_v1.onnx` | `2.31 MiB` | `98-D -> 14-D` | Legacy 14-DOF BAM M6 (`438` clips) | `40/40` (`100.0%`, `5.01°` v1 bench) | — | — |

- **Per-Dataset Zero-Shot (`v4_pi_fast`, `0.25 m/s` push + `±1°` backlash):** Bandai-Namco `36/36` (`100%`, `4.87°`) · G1-Moves `17/17` (`100%`, `5.57°`) · Ubisoft LAFAN1 `32/32` (`100%`, `7.16°`).
- **Video-to-Duck (`duckmotion_factory/video_to_duck.py`):** Converts raw `.mp4` human videos -> 3D skeleton + `.bvh` -> 50 Hz BAM M6 rollout zero-shot (`musepose_dance.mp4`: `100%`, `0` falls, `8.27°` RMSE; `karate_kata_solo.mp4`: `100%`, `0` falls).
- **Prompt-to-Duck (`microduck_brain/prompt_to_duck.py`):** Stitches unseen clips from plain text (`"bow politely, dance salsa, perform spin karate, then sprint forward"`) for `11.88 s` with `0` resets, `0` falls, and `4.07°` RMSE.

### Pollen Robotics Microduck Arena & Supporting Policies
- **Official `pollen-robotics/microduck-arena` (5/5 events):** `tug-of-war` (`+144.0 cm` vs `+2.3 cm`), `sock-heist-6m` (`10.105 s` vs `16.982 s`, `-40.5%`), `hill-climb-1m5` (`4.690 s` vs `5.870 s`, `-20.1%`), `sprint-2m` (`4.188 s` vs `4.886 s`, `-14.3%`), `roller-sprint-2m` (`3.037 s` vs `3.132 s`, `-3.0%`).
- **Actuated-Beak `mouth-v1` Skills:** 6 policies (`65->15`) including `deep_bow_v2_mouth_v1.onnx` (`10.1 mm` beak floor clearance), `roulade_mouth_v1.onnx` (`360°` forward somersault), `ball_kick_left_mouth_v1.onnx`, `spin_mouth_v1.onnx`, and `velocity_mouth_v1.onnx`.
- **Head-Camera Pixel-Only Soccer (`headcam_soccer_policy_v3.onnx`):** `0/20` falls, `70%` ball contacts, `45%` goals from raw 64×64 RGB pixels + IMU.
- **Executive v3 SLM (`microduck_executive_v3_q4_k_m.gguf`):** `250/250` (`100.0%`) held-out intent routing accuracy.

---

## How Duck Brain v2 Works

Running a small language model inside a 50 Hz bipedal control loop causes timing jitter, open-loop drift when objects move, and precondition errors. Duck Brain v2 restricts speech parsing to the input boundary and isolates perception, mission arbitration, and motor safety across four tiers:

```mermaid
flowchart TD
    U["Live Mic / Speech Input<br/>Async Whisper ASR + Speaker Echo Mute Gate"] --> T1
    T1["Tier 1: Intent & Mission Parser<br/>Stateless goal extraction + homophone cleanup (no persistent KV cache)"] -->|"Parsed Mission / Interrupt"| T2
    T2["Tier 2: WorldState & SpatialObjectMemory (10–20 Hz)<br/>Schmitt hysteresis · 3-sector 8x8 ToF clearance · Visual debouncing"] -->|"Grounded World State"| T3
    T3["Tier 3: Autonomous Mind & Policy Arbiter (10–20 Hz)<br/>Clearance guard (< 1.15 m) · Autonomous bow · Kick retry · Active Policy telemetry"] -->|"Active Policy + Target"| T4
    T4["Tier 4: robotd Real-Time Execution (50–100 Hz)<br/>Core 3 SCHED_FIFO · POSIX SeqLock · Balance arrest (> 25 deg) · Thermal slew clamp<br/>15-DOF mouth-v1 & Universal DuckMotion ONNX -> XL330 Servos"]
    T2 -.->|"10 Hz SSE telemetry"| DASH["Live Web Cockpit & Interactive Sandbox<br/>Arena + Eye Cam · 8x8 ToF heatmap · 1-click missions · E-STOP"]
    DASH -.->|"POST /api/command"| T1
```

---

## Quick Start

### 1. Load Universal DuckMotion from Hugging Face

```python
import numpy as np
from huggingface_hub import hf_hub_download
from microduck_brain.universal_duckmotion_player import MotionBankIndex, UniversalDuckMotionPlayer

repo = "SilentMrE/microduck-universal-duckmotion"
player = UniversalDuckMotionPlayer(
    hf_hub_download(repo, "v4_mouth_v1/universal_duckmotion_v4_pi_fast.onnx")
)
bank = MotionBankIndex(
    hf_hub_download(repo, "v3_5k/universal_mocap_5k_held_out.npz")
)

player.start(bank.get_clip(0))
done, target_q15, raw_action = player.step(
    gyro=np.zeros(3, dtype=np.float32),
    grav=np.array([0.0, 0.0, -1.0], dtype=np.float32),
    qpos=player.default_pose[:15],
    prev_qvel=np.zeros(15, dtype=np.float32),
)
```

### 2. Install & Run Tests Locally

Lightweight runtime for Raspberry Pi CM4 (no PyTorch or MuJoCo required):
```bash
pip install -e .
```

Full simulation, vision, and test environment:
```bash
pip install -e ".[dev]"
python -m pytest -p no:xonsh tests/ -q
```

### 3. Run the Microduck Interactive Studio (50 Hz MuJoCo Workbench)

Starts a 50 Hz MuJoCo workbench wired to `head_camera_detector_sim2real_s.onnx`, `microduck_executive_v3_q4_k_m.gguf` (with deterministic fallback), 8×8 raycast ToF, Bayesian 2D occupancy mapping + 8-connected A* click-to-navigate, and Duck Brain v2 across 4 hot-swappable arenas (`Workshop`, `Slalom`, `Living Room`, `Soccer Pitch`):

```bash
microduck-sandbox --port 8767
# or: python scripts/run_live_sandbox.py --port 8767
# Open http://127.0.0.1:8767
```

The Studio organizes controls into five tabs:
1. **Duck Brain**: Voice/text mission queue, one-click skills (`bow`, `somersault`, `kick`, `patrol`), episodic memory, and active policy readout.
2. **AI Human**: Toggle an embodied scene partner (`Coach`, `Comedy`, `Drama`, or `Random Mix`) powered by Gemini, local Ollama, or offline improv to converse with Microduck and issue dynamic goals.
3. **Prompt-to-Duck**: Stitch unseen mocap clips from plain text descriptions with cosine cross-fading.
4. **Custom Upload & Record**: Drop `.bvh`, `.npz`, or `.mp4` files to evaluate zero-shot in live physics and record MP4 clips.
5. **Research Lab**: Live Sim2Real perturbation sliders (`backlash`, `latency`, `floor friction`, `IMU bias` + calibration compensation), `gt` vs contact-gated onboard `odom` switching, a 3-channel 50 Hz oscilloscope (roll/pitch/foot GRFs), 15-DOF XL330 error/torque bars, and 50 Hz CSV / JSON telemetry export.

<p align="center">
  <img src="docs/assets/interactive_studio_showcase_strip.png" alt="Four-arena 50 Hz Interactive Studio rollout: Living Room A* SLAM, Slalom Sim-to-Real calibration, Workshop striker kick, and Soccer Pitch AI Human partner" width="760" />
</p>

<p align="center">
  <img src="docs/assets/interactive_studio_lab.png" alt="Microduck Interactive Studio Research Lab showing 50 Hz oscilloscope, 15-DOF XL330 bars, Bayesian 2D spatial map, and Eye Cam detections" width="760" />
</p>

<p align="center">
  <img src="docs/assets/interactive_studio_human_soccer.png" alt="Microduck Interactive Studio Soccer Pitch arena with embodied AI Human Scene Partner, two-way dialogue, and live Eye Cam" width="760" />
</p>

For the lightweight stdlib-only telemetry cockpit (works on Raspberry Pi CM4 without MuJoCo):
```bash
microduck-run --dry-run --interactive --dashboard
```

### 4. Research Platform API, Gymnasium Envs & `microduck-bench`

For reproducible legged locomotion experiments, state estimation, imitation learning, and system identification (see [docs/research_lab_guide.md](docs/research_lab_guide.md)):

```bash
pip install -e ".[research]"

# Multi-seed controller benchmark (Markdown / LaTeX / JSON, true 8-direction push envelope + DR sweep)
microduck-bench --seeds 5 --steps 120 --format markdown

# Split Locomotion vs Expressive motion-tracking audit under ±1° backlash and 0.15 m/s push
microduck-bench --motion-audit --seeds 3 --format markdown

# End-to-end Imitation Learning: collect demos -> export HDF5 & LeRobot v2 Parquet -> train BC -> 50 Hz eval
python examples/train_bc_from_demos.py --demos 12 --steps 120 --epochs 60

# Causal online DAgger + ACT (64x64 pixel-only) visuomotor soccer contract smoke test
python scripts/colab_dagger_act_soccer_v4.py --smoke-test
```

Includes four verified `gymnasium.Env` tasks (`MicroduckVelocity-v0`, `MicroduckPushRecovery-v0`, `MicroduckMotionTrack-v0`, `MicroduckSoccer-v0`) on the canonical 15-DOF/14-DOF implicit BAM M6 `MicroduckPlant`, typed `LowLevelController` / `StateEstimator` protocols (`OnnxPolicyController`, `ActSoccerController`, analytical `CapturePointBalanceController`, causal `ContactGatedKinematicEKF`), whole-body CoM/ZMP/ICP/Angular-Momentum/CoT telemetry (`LocomotionMetricsComputer`), custom Wavefront `.obj` world loading (`microduck_brain/world_loader.py`), and live 50 Hz excitation-trajectory `SystemIdentifier`.

### 5. Evaluate Custom Clips with `microduck-video2duck`

Run any retargeted `.npz`, unseen `.bvh`, or raw human `.mp4` video zero-shot on Universal DuckMotion and generate a self-contained HTML + JSON report:

```bash
# Bundled human dance preset
microduck-video2duck --preset dance --output-dir runs/dance_report

# Fast contract check without MuJoCo physics
microduck-video2duck --preset dance --dry-run --json

# Your own .npz, .bvh, or .mp4 file
microduck-video2duck path/to/clip.npz --output-dir runs/custom
microduck-video2duck path/to/motion.bvh --output-dir runs/bvh_eval
microduck-video2duck path/to/dance.mp4 --output-dir runs/video_eval  # requires opencv-python + mediapipe
```

### 6. Build & Benchmark the C++20 Real-Time Daemon

`src/robotd_main.cpp` and `include/onnx_policy_runner.hpp` execute 15-DOF `mouth-v1` ONNX policies with zero heap allocations inside the 50 Hz loop, applying hardware calibration trims, a 250 ms IPC watchdog, `25°` balance arrest, and XL330 slew clamping:

```bash
# Portable build (or pass -DONNXRUNTIME_ROOT=/opt/onnxruntime to link native ONNX Runtime)
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel

# Verify bit-level Python == MuJoCo == C++20 ONNX parity across calibration + 6 shipped policies
./build/robotd --verify-golden tests/golden_vectors/microduck_golden_vectors.json --require-onnx

# Benchmark 1,000 zero-allocation control steps (prints mean / p50 / p95 / p99 latency in microseconds)
./build/robotd --benchmark 1000 \
  --onnx models/universal_duckmotion/v4_mouth_v1/universal_duckmotion_v4_pi_fast.onnx \
  --calib config/hardware_calibration.json
```

```bash
./build/robotd            # Terminal 1: 50 Hz real-time motor daemon
./build/bt_bridge_node    # Terminal 2: Behavior tree IPC client
```

---

## Deploying to Physical Microduck (Rockchip RK3566 & Raspberry Pi CM4/CM5)

`systemd/robotd.service` and `systemd/realtime.slice` isolate **Core 3** (highest core on both 4-core Rockchip RK3566 and Raspberry Pi CM4/CM5 boards, cores `0–3`) for `SCHED_FIFO` priority 99 motor control.

Package the lightweight runtime, C++20 `robotd` sources, `521 KiB` `v4_pi_fast.onnx`, Dec 2026 `mouth-v1` skill suite, vision detector, and Core 3 real-time systemd configs into a SHA256-verified archive and deploy over SSH:

```bash
# Factory Pollen Microduck (Rockchip RK3566 + INT8 detector + RKNN converter package)
python scripts/export_rknn_detector.py --calib-frames 8
./scripts/deploy_to_rk3566.sh duck@microduck.local      # Linux / macOS / WSL
# Windows PowerShell: .\scripts\deploy_to_rk3566.ps1 -TargetHost duck@microduck.local

# Custom Raspberry Pi CM4/CM5 carrier build
python scripts/build_cm4_bundle.py --output output/microduck_cm4_bundle.tar.gz
./scripts/deploy_to_cm4.sh duck@microduck.local
```

Rehearse the exact Day-1 hardware bring-up commands locally against 50 Hz MuJoCo BAM M6 physics before hardware arrives:

```bash
# Terminal 1: Start MuJoCo-backed mock Pollen RK3566 robotd + tofd TCP daemons
python scripts/mock_pollen_robotd.py --imu-roll-bias-deg 2.2 --imu-pitch-bias-deg -1.5 --backlash-deg 1.0

# Terminal 2: Run the real pre-flight checks, live calibration, and interactive brain
python scripts/check_physical_duck.py --target rk3566 --endpoint 127.0.0.1:8088 --tof-endpoint 127.0.0.1:8089
microduck-calibrate --live --endpoint 127.0.0.1:8088 --output output/day1_rehearsal_calib.json
```

On physical hardware, calibrate IMU resting bias and 15-DOF joint zero trims on level ground, verify hardware gates, and start the interactive brain:

```bash
microduck-calibrate --live --output config/hardware_calibration.json
microduck-calibrate --verify config/hardware_calibration.json
python scripts/check_physical_duck.py --target rk3566   # or default --target cm4
python scripts/run_physical_microduck.py --target rk3566 --interactive --dashboard
```

For the step-by-step unboxing and safe first-power procedure, see [docs/day1_bringup_checklist.md](docs/day1_bringup_checklist.md). For factory RK3566 memory budgets and NPU conversion, see [docs/rk3566_pollen_deployment.md](docs/rk3566_pollen_deployment.md). For manual kernel tuning (`isolcpus=3 nohz_full=3 rcu_nocbs=3`), `cyclictest` verification, and brownout thresholds, see [docs/physical_robot_setup.md](docs/physical_robot_setup.md).

---

## Repository Layout

```text
microduck-robot-brain/
├── CMakeLists.txt                   # C++20 build config for robotd and bt_bridge
├── include/                         # 15-DOF SeqLock SHM, HardwareTransport HAL & OnnxPolicyRunner
├── src/                             # 50 Hz C++20 robotd daemon (--onnx, --calib, --transport, --benchmark)
├── microduck_brain/                 # Core Python package
│   ├── interfaces.py                # Typed LowLevelController, StateEstimator & HighLevelPlanner Protocols
│   ├── envs/                        # Verified Gymnasium tasks (Velocity, PushRecovery, MotionTrack, Soccer)
│   ├── controllers/                 # Drop-in OnnxPolicyController, TorchPolicyController & CapturePointBalanceController
│   ├── estimators/                  # Causal ContactGatedKinematicEKF (mj_jacSite + SO(3) attitude observer)
│   ├── metrics/                     # Whole-body CoM, ZMP/CoP, ICP, Angular Momentum, CoT & foot slip
│   ├── benchmark/                   # microduck-bench multi-seed suite, binary-search push envelope & LaTeX export
│   ├── datasets/                    # EpisodeRecorder with robomimic HDF5 & LeRobot v2 Parquet exporters
│   ├── sysid/                       # Live 50 Hz excitation-trajectory SystemIdentifier (IMU, battery, latency, Kp, backlash)
│   ├── autonomous_mind.py           # Duck Brain v2 priority arbiter, clearance guard & retry
│   ├── autonomous_runtime.py        # 50 Hz runtime, balance arrest, slew clamp & calibration
│   ├── cognitive_memory.py          # Bayesian 2D occupancy map, A* planner & episodic memory
│   ├── ai_human_partner.py          # Embodied AI Human Scene Partner (Gemini/Ollama/Offline)
│   ├── hardware_calibration.py      # microduck-calibrate CLI (--sim / --live / --verify)
│   ├── live_sandbox.py              # Interactive Studio: 4 arenas, Research Lab, 50 Hz exports
│   ├── world_state.py               # SpatialObjectMemory, Schmitt hysteresis & 3-sector ToF
│   ├── audio/live_audio_io.py       # Async Whisper ASR, echo mute gate & Kokoro-82M TTS
│   ├── universal_duckmotion_player.py # Unified 98-D/120-D/124-D/126-D ONNX runtime player
│   ├── prompt_to_duck.py            # Text-to-choreography clip stitcher
│   ├── video2duck_cli.py            # Turnkey CLI for .mp4 / .bvh / .npz zero-shot eval
│   ├── vision/head_camera.py        # Pure-RGB YOLO11s ONNX detector & MuJoCo camera
│   ├── dashboard.py                 # Zero-dependency SSE telemetry cockpit
│   └── sim/                         # Canonical 15-DOF/14-DOF implicit BAM M6 plant (`plant.py`) + MJCF assets
├── examples/                        # End-to-end HDF5/LeRobot v2 Behavior Cloning example
├── duckmotion_factory/              # Retargeting, BVH bank builder, Video-to-Duck & RL tasks
├── hf_release/                      # Hugging Face model card, publisher & Gradio app
├── hf_space_showcase/               # Live static Hugging Face Showcase Website
├── systemd/ & sysctl/               # Real-time Core 3 systemd units & kernel tuning
├── scripts/                         # Sandbox, CM4 bundler/deployer, Colab runners & evaluation
└── tests/                           # 184+ pytest unit, physics, Gymnasium & SysID tests
```

## License

Apache-2.0
