# Microduck Robot Brain & Universal DuckMotion

[![CI](https://github.com/eric-rolph/microduck-robot-brain/actions/workflows/ci.yml/badge.svg)](https://github.com/eric-rolph/microduck-robot-brain/actions/workflows/ci.yml)
[![Interactive Showcase](https://img.shields.io/badge/🤗%20Showcase-Live%20Website-E89B22)](https://huggingface.co/spaces/SilentMrE/microduck-universal-duckmotion-showcase)
[![HF Models](https://img.shields.io/badge/🤗%20Models-Universal%20DuckMotion-2563EB)](https://huggingface.co/SilentMrE/microduck-universal-duckmotion)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![C++20 RT](https://img.shields.io/badge/C%2B%2B20-SCHED__FIFO%20%2B%20SeqLock-00599C?logo=cplusplus&logoColor=white)](CMakeLists.txt)
[![MuJoCo 3+](https://img.shields.io/badge/MuJoCo-50Hz%20Sim--to--Real-fbbf24)](microduck_brain/sim/env.py)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-34d399)](LICENSE)

**Microduck Robot Brain (Duck Brain v2)** and **Universal DuckMotion** form a complete autonomous robotics stack for the **Pollen Robotics Microduck biped** (Dec 2026 `15-DOF mouth-v1` actuated beak + `14-DOF` legacy). A four-tier cognitive executive handles real-time perception, spatial memory, echo-suppressed speech I/O, and reactive mission arbitration, while a compact `521 KiB`–`5.03 MiB` universal ONNX motor foundation executes **5,102+ human mocap clips, unseen `.bvh` files, and raw human videos zero-shot** on real 50 Hz BAM M6 physics.

<p align="center">
  <img src="docs/assets/microduck_hero.gif" alt="Microduck autonomous Duck Brain v2 somersault, autonomous bow, story-driven DuckMotion PiP, and red ball physics showcase" width="760" />
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/SilentMrE/microduck-universal-duckmotion-showcase"><strong>Interactive Showcase Website</strong></a> &middot;
  <a href="https://huggingface.co/SilentMrE/microduck-universal-duckmotion"><strong>Download ONNX Weights</strong></a> &middot;
  <a href="https://huggingface.co/spaces/SilentMrE/microduck-duckmotion-live"><strong>Gradio Template (Duplicate to Run)</strong></a> &middot;
  <a href="#quick-start"><strong>Quick Start</strong></a>
</p>

---

## Visual Showcases (Real 50 Hz BAM M6 MuJoCo Physics)

### 1. Living Cognitive Microduck — Duck Brain v2 (`8.8 / 10` Video Critic PASS, `10 / 10` Immutable Gate)
Autonomous closed-loop perception, spatial memory (`SpatialObjectMemory`), 3-sector 8×8 ToF clearance guard (`REPOSITION_OPEN_SPACE` when clearance `< 1.15 m`), async echo-free Whisper ASR + Kokoro-82M male voice (`am_liam`), brain-autonomous post-somersault bow, closed-loop kick outcome verification with bounded retry, 50 Hz near-fall balance arrest (`tilt > 25°`), and a live color-coded Active Policy HUD (`Locomotion RL`, `Somersault RL`, `DuckMotion Bow`, `Ball Kick RL`).

<p align="center">
  <img src="docs/assets/living_cognitive_strip.png" alt="Living Cognitive Microduck 2x2 showcase strip showing live Eye Cam, active policy transitions, autonomous bow, and physics-verified ball strike" width="760" />
</p>

### 2. Story-Driven DuckMotion PiP (`Bandai-Namco` + `LAFAN1` + `G1-Moves`)
Real human motion-capture reference footage synchronized side-by-side in Picture-in-Picture with Microduck executing expressive sequences (`SHY HESITATION`, `DISAPPOINTED`, `EXCITED CHARGE`, and continuous choreography) zero-shot on real 50 Hz physics with zero per-clip RL retraining.

<p align="center">
  <img src="docs/assets/duckmotion_story_pip_strip.png" alt="Story-Driven DuckMotion PiP 2x2 strip pairing human mocap PiP with zero-shot Microduck execution" width="760" />
</p>

### 3. Pixar Expressive v5 RSI (`8.7 / 10` Director Critic, `9 / 9` Immutable Gate PASS)
11-round disciplined Recursive Self-Improvement loop (`pixar_showcase_rsi/`) with an immutable 9-check physics & cinematography gate climbing from **`3.5 / 10` (R0) → `8.7 / 10` (R11, `0` falls, `0` body impacts)** using `universal_duckmotion_v5_expressive.onnx` (`0.68–0.88×` showcase foot-lift fidelity, `76–118 mm` dynamic unseen lifts, `0.79 m` sprint travel).

<p align="center">
  <img src="docs/assets/pixar_showcase_split.png" alt="Human Motion, Duck Physics split-screen comparison from Pixar Expressive v5 RSI showcase" width="760" />
</p>

---

## Verified Benchmarks

### Universal Multi-Motion DuckMotion (`5,102` Clips → 1 ONNX)
Trained across **Bandai-Namco Motion Dataset 1 & 2**, **Ubisoft LAFAN1**, and **`exptech/g1-moves`** (`4,859` train clips / `500.2` min across 41 categories; `85` strictly unseen zero-shot clips with `0%` source-file overlap):

| Model | Size | Obs → Act | Hardware Profile | Unseen Zero-Shot | Push Stress (`0.25 m/s` + `±1°` Backlash) | 1-Thread CPU (`p50`) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **`universal_duckmotion_v4_pi_fast.onnx`** | **`521 KiB`** | **`124-D → 15-D`** | **Distilled `256→256→128` Pi-Fast Student (`mouth-v1`)** | **`85/85` (`100.0%`)**, `5.74°` RMSE (`2.84°` beak) | **`85/85` (`100.0%`)**, **`5.87°` RMSE** | **`0.023 ms` (`41,099 Hz`)** |
| **`universal_duckmotion_v4_mouth_v1.onnx`** | `5.03 MiB` | **`124-D → 15-D`** | **Dec 2026 `mouth-v1` + `±1°` backlash + metal-gear + voltage sag + push DR** | **`85/85` (`100.0%`)**, `5.70°` RMSE (`2.82°` beak) | **`84/85` (`98.8%`)**, `5.90°` RMSE | `0.238 ms` (`4,223 Hz`) |
| **`universal_duckmotion_v5_expressive.onnx`** | `5.03 MiB` | **`126-D → 15-D`** | **Anti-Damping `mouth-v1` + Explicit 2-D Foot-Contact Targets (`95 mm` cap)** | **`27/27` (`100.0%`)** high-energy unseen bank (`3.12°` beak) | `0.68–0.88×` R11 lift fidelity · `76–118 mm` dynamic lifts · `8.7/10` RSI | `0.24 ms` (`~4,100 Hz`) |
| **`universal_duckmotion_v3_5k.onnx`** | `5.01 MiB` | `120-D → 14-D` | 14-DOF BAM M6 (`4,859` train clips) | `84/85` (`98.8%`, `4.57°`) · `40/40` (`3.96°` v1 bench) | — | — |
| `universal_duckmotion_v1.onnx` | `2.31 MiB` | `98-D → 14-D` | 14-DOF BAM M6 (`438` clips) | `40/40` (`100.0%`, `5.01°` v1 bench) | — | — |

- **Per-Dataset Strictly Unseen Zero-Shot (`0%` source-file overlap):**
  - `v4_pi_fast` (`521 KiB`, `±1°` backlash + `0.25 m/s` push): Bandai-Namco **`36/36` (`100%`, `4.87°`)** · G1-Moves **`17/17` (`100%`, `5.57°`)** · Ubisoft LAFAN1 **`32/32` (`100%`, `7.16°`)**.
  - `v3_5k` (`5.01 MiB`, 14-DOF): Bandai-Namco **`36/36` (`100%`, `3.49°`)** · G1-Moves **`17/17` (`100%`, `4.45°`)** · Ubisoft LAFAN1 **`31/32` (`96.9%`, `5.84°`)**.
- **Video-to-Duck (`duckmotion_factory/video_to_duck.py`):** Translates raw online `.mp4` human videos → 3D skeleton + `.bvh` → real BAM M6 execution zero-shot (`musepose_dance.mp4`: `100%`, `0` falls, `8.27°` RMSE; `karate_kata_solo.mp4`: `100%`, `0` falls).
- **Prompt-to-Duck (`microduck_brain/prompt_to_duck.py`):** Natural-language choreography planner (`"bow politely, dance salsa, perform spin karate, then sprint forward"`) stitches unseen 3-dataset clips continuously for `11.88 s` with `0` resets, `0` falls, and `4.07°` RMSE.

### Official Pollen Robotics Arena 5/5 Grand Slam + Autonomy Stack
- **5/5 Official Arena Sweep (`pollen-robotics/microduck-arena`):** `tug-of-war` (`+144.0 cm` 5/5 vs `+2.3 cm`), `sock-heist-6m` (`10.105 s` vs `16.982 s`, `-40.5%`), `hill-climb-1m5` (`4.690 s` vs `5.870 s`, `-20.1%`), `sprint-2m` (`4.188 s` vs `4.886 s`, `-14.3%`), `roller-sprint-2m` (`3.037 s` vs `3.132 s`, `-3.0%`).
- **Dec 2026 `mouth-v1` Visual-Critic RSI Suite:** 6 actuated-beak policies (`65→15`) including `deep_bow_v2_mouth_v1.onnx` (`9.6/10` visual critic, `10.1 mm` beak clearance) and `roulade_mouth_v1.onnx` (`360°` forward somersault).
- **Zero-Privilege Headcam Visuomotor v3:** Pure pixel-only RGB soccer (`0/20` falls, `70%` ball contacts, `45%` goals).
- **Executive v3 SLM (`microduck_executive_v3_q4_k_m.gguf`):** `250/250` (`100.0%`) held-out intent routing accuracy.

---

## Duck Brain v2 Architecture

Placing a small (<100 MB) autoregressive transformer inside a 50 Hz bipedal control loop causes open-loop token drift, precondition hallucination, IMU-induced attention resets, and CPU contention. Duck Brain v2 restricts language parsing to one-shot boundaries and isolates deterministic autonomy, memory, and safety from the real-time motor daemon:

```mermaid
flowchart TD
    U["Live Mic / Speech Input<br/>Async Whisper ASR + Speaker Echo Mute Gate"] --> T1
    T1["Tier 1: Natural Intent & Mission Parser<br/>Stateless goal + homophone normalizer (zero KV cache drift)"] -->|"Parsed Mission / Interrupt"| T2
    T2["Tier 2: WorldState v2 & SpatialObjectMemory (10–20 Hz)<br/>Schmitt hysteresis · 3-sector 8x8 ToF clearance · Resumable visual track"] -->|"Grounded World Tokens"| T3
    T3["Tier 3: Autonomous Mind & Multi-Policy Arbiter (10–20 Hz)<br/>Clearance guard (< 1.15 m) · Autonomous bow · Closed-loop retry · Live Policy HUD"] -->|"Active Policy + Kinematic Target"| T4
    T4["Tier 4: robotd Real-Time Execution (50–100 Hz)<br/>Core 3 SCHED_FIFO · POSIX SeqLock · Balance arrest (> 25 deg) · Thermal slew clamp<br/>15-DOF mouth-v1 & Universal DuckMotion ONNX -> XL330 Servos"]
    T2 -.->|"10 Hz SSE telemetry"| DASH["Live Web Telemetry & Command Cockpit<br/>8x8 ToF heatmap · BAM M6 sag · 1-click skills · E-STOP"]
    DASH -.->|"POST /api/command"| T1
```

### Key Duck Brain v2 Subsystems
- **Tier 1 (`microduck_brain/audio/live_audio_io.py`, `intent_parser.py`):** Runs Faster-Whisper off the PortAudio callback in a dedicated worker thread with a speaker echo-suppression mute gate (preventing self-triggering during TTS), Kokoro-82M voice synthesis, and Whisper homophone normalization (e.g., `"summer salt"` → `somersault`, `"bough"` → `bow`).
- **Tier 2 (`microduck_brain/world_state.py`):** Converts raw sensors into debounced physical facts: Schmitt trigger IMU stability hysteresis (`LOW > 0.65 rad/s²`, `HIGH < 0.35 rad/s²`), 7/10-frame visual debouncing, `SpatialObjectMemory` (retaining last-seen coordinates during brief occlusions or interruptions), and 3-sector (`left` / `center` / `right`) 8×8 ToF clearance cones.
- **Tier 3 (`microduck_brain/autonomous_mind.py`, `behavior_tree.py`):** Priority-based reactive mission arbiter with spatial precondition guards (`REPOSITION_OPEN_SPACE` before acrobatics when clearance `< 1.15 m`), brain-autonomous post-somersault `bow`, closed-loop kick verification with bounded retry, resumable background goals after voice interrupts, and real-time `active_policy_for_step()` telemetry.
- **Tier 4 (`microduck_brain/autonomous_runtime.py`, `src/robotd_main.cpp`):** Lock-free POSIX shared memory (`SeqLockChannel`), Core 3 `SCHED_FIFO` priority 99 isolation on Raspberry Pi CM4, hardware-safe upright boop (replacing ground-pick for red-ball interaction), 50 Hz near-fall balance arrest (`tilt > 25°`), XL330 thermal servo slew clamp, and unified `UniversalDuckMotionPlayer` (`98-D` / `120-D` / `124-D` / `126-D`).

---

## Quick Start

### 1. Run Universal DuckMotion from Hugging Face (4 Lines)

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

### 2. Install & Verify Locally

Install lightweight core runtime (ideal for Raspberry Pi CM4 onboard deployment without PyTorch/MuJoCo):
```bash
pip install -e .
```

Or install the full simulation, vision, and test stack:
```bash
pip install -e ".[dev]"
python -m pytest -p no:xonsh tests/ -v
```

CLI entrypoints installed with the package:
```bash
microduck-sim --steps 250 --onnx models/microduck_walk.onnx --headless
microduck-eval
microduck-check --dry-run
microduck-run --interactive --dashboard
microduck-video2duck --preset dance --output-dir runs/dance_report
```

### 3. Live Interactive Microduck Sandbox & Web Cockpit

Launch the playable real-time 50 Hz MuJoCo sandbox wiring `head_camera_detector_sim2real_s.onnx`, `microduck_executive_v3_q4_k_m.gguf`, and Duck Brain v2 into a dual-camera web cockpit (Arena Cam + Eye Cam, 8×8 ToF heatmap, Active Policy HUD, voice/text missions, click-to-relocate red ball, and push-disturbance button):

```bash
# Live Interactive 50 Hz MuJoCo Sandbox at http://127.0.0.1:8767
python scripts/run_live_sandbox.py --port 8767

# Physical robot (or --dry-run offline test) with stdlib cockpit at http://127.0.0.1:8765
microduck-run --dry-run --interactive --dashboard
```

<p align="center">
  <img src="docs/assets/dashboard_cockpit.png" alt="Microduck DuckBrain live web telemetry cockpit" width="760" />
</p>

### 4. Video-to-Duck Turnkey CLI (`microduck-video2duck`)

Translate and evaluate retargeted `.npz` clips, unseen `.bvh` files, or raw human `.mp4` videos zero-shot on Universal DuckMotion with self-contained HTML + JSON telemetry:

```bash
# Run out-of-the-box on bundled human dance preset
microduck-video2duck --preset dance --output-dir runs/dance_report

# Fast contract & clip validation without MuJoCo physics
microduck-video2duck --preset dance --dry-run --json

# Evaluate your own retargeted .npz clip, unseen .bvh mocap, or raw human .mp4 video
microduck-video2duck path/to/clip.npz --output-dir runs/custom
microduck-video2duck path/to/motion.bvh --output-dir runs/bvh_eval
microduck-video2duck path/to/dance.mp4 --output-dir runs/video_eval  # requires opencv-python + mediapipe
```

### 5. Build C++20 Real-Time Daemon

```bash
mkdir build && cd build
cmake ..
cmake --build . --config Release
```

```bash
# Terminal 1: Real-time motor daemon (run with RT priority on Linux)
./robotd

# Terminal 2: Behavior tree bridge node
./bt_bridge_node
```

---

## Repository Layout

```text
microduck-robot-brain/
├── CMakeLists.txt                   # C++20 build config for robotd and bt_bridge
├── include/
│   ├── duck_shm.hpp                 # Cache-aligned shared memory structs and SeqLock
│   └── shm_client.hpp               # POSIX shm manager with Windows fallback
├── src/
│   ├── robotd_main.cpp              # 50 Hz real-time motor daemon
│   └── bt_bridge_node.cpp           # 20 Hz Behavior Tree IPC client
├── microduck_brain/                 # Python core package
│   ├── autonomous_mind.py           # Duck Brain v2 priority arbiter, clearance guard & retry
│   ├── autonomous_runtime.py        # 50 Hz runtime, balance arrest, slew clamp & policy telemetry
│   ├── world_state.py               # SpatialObjectMemory, Schmitt hysteresis & 3-sector ToF
│   ├── audio/live_audio_io.py       # Async Whisper ASR, echo mute gate & Kokoro-82M TTS
│   ├── universal_duckmotion_player.py # Unified 98-D/120-D/124-D/126-D ONNX runtime player
│   ├── prompt_to_duck.py            # Natural-language multi-clip choreography planner
│   ├── video2duck_cli.py            # Turnkey CLI for .mp4 / .bvh / .npz zero-shot eval
│   ├── intent_parser.py             # Stateless one-shot goal extractor
│   ├── behavior_tree.py             # Reactive BT nodes and balance-gated expressions
│   ├── locomotion_engine.py         # Attitude filter and ONNX runner
│   ├── dashboard.py                 # Zero-dependency SSE live telemetry cockpit
│   ├── pollen_bridge.py             # IPC client for Pollen robotd & tofd sockets
│   └── sim/                         # Sim-to-real MuJoCo physics stack (v2026_12 mouth-v1 + BAM M6)
├── duckmotion_factory/              # Retargeting, BVH bank builder, Video-to-Duck & training
├── hf_release/                      # Hugging Face model card, publisher & Gradio Space app
├── hf_space_showcase/               # Live static Hugging Face Showcase Website
├── systemd/                         # Real-time systemd units (Core 3 on Raspberry Pi CM4)
├── sysctl/99-realtime.conf          # Kernel latency tuning
├── scripts/                         # Evaluation suites, renders, latency & deployment tools
└── tests/                           # 148+ pytest unit & integration tests
```

---

## Real-Time Linux Kernel Setup (Raspberry Pi CM4 — Core 3 Isolation)

`systemd/robotd.service` and `systemd/realtime.slice` isolate **Core 3** (the highest core on the 4-core Raspberry Pi CM4, cores `0–3`) exclusively for the 50–100 Hz motor daemon:

1. Copy kernel sysctl configuration:
```bash
sudo cp sysctl/99-realtime.conf /etc/sysctl.d/
sudo sysctl --system
```

2. Configure systemd CPU shielding and real-time slice:
```bash
sudo cp systemd/10-cpu-affinity.conf /etc/systemd/system.conf.d/
sudo cp systemd/realtime.slice /etc/systemd/system/
sudo cp systemd/robotd.service /etc/systemd/system/
sudo systemctl daemon-reload
```

3. Mask hardware IRQs away from Core 3:
```bash
sudo chmod +x scripts/shield_rt_cores.sh
sudo ./scripts/shield_rt_cores.sh
```

4. Boot kernel flags in `/boot/firmware/cmdline.txt` (Raspberry Pi CM4) or `/etc/default/grub`:
```text
isolcpus=3 nohz_full=3 rcu_nocbs=3
```

5. Enable `robotd` and verify scheduling latency under stress with `cyclictest`:
```bash
sudo systemctl enable --now robotd.service

# Terminal 1: Background load on housekeeping cores (0-2)
sudo stress-ng --taskset 0-2 --cpu 3 --vm 2 --vm-bytes 512M --io 4 --timeout 10m

# Terminal 2: Measurement thread on Core 3
sudo cyclictest --mlockall --priority=99 --affinity=3 --mainaffinity=0 \
  --threads=1 --interval=200 --duration=10m --histogram=100 --histfile=latency_hist.txt

python scripts/plot_latency.py latency_hist.txt
```

---

## Sim-to-Real MuJoCo Pipeline & Evaluation

Pollen Robotics trains Microduck policies in MuJoCo and deploys identical weights to physical bipeds. Our physics twin models:
- **BAM M6 Actuator Dynamics (`microduck_brain/sim/bam_actuator.py`):** Dynamixel XL330 battery voltage sag (`8.2 V → 6.5 V`), back-EMF velocity torque roll-off, Coulomb/stiction gearbox friction, and 1–6 step firmware/IMU transport delay.
- **Mechanical Backlash Twin (`microduck_brain/sim/backlash.py`):** Series passive `±1°` backlash hinges on every joint so policies stabilize across real 3D-printed horn play.
- **Observation Contracts:** `61-D → 14-D` core locomotion, `120-D → 14-D` Universal DuckMotion v3, `124-D → 15-D` Dec 2026 `mouth-v1` (`v4_mouth_v1` & `v4_pi_fast`), and `126-D → 15-D` explicit 2-D foot-contact targets (`v5_expressive`).

Run the multi-tier DuckBrain evaluation suite:
```bash
python scripts/run_brain_eval_suite.py
```

### Physical Microduck Deployment (One-Command Raspberry Pi CM4 Bundle)

Package and deploy `v4_pi_fast` (`521 KiB`), the Dec 2026 `mouth-v1` ONNX suite, `head_camera_detector_sim2real_s.onnx`, and Core 3 real-time systemd units to a physical Microduck CM4 in one command:

```bash
# Build & verify SHA256-manifested CM4 bundle locally
python scripts/build_cm4_bundle.py --dry-run

# One-command SSH deploy + Core 3 RT install + pre-flight hardware check
./scripts/deploy_to_cm4.sh duck@microduck.local

# Pre-flight hardware verification (or --dry-run offline)
python scripts/check_physical_duck.py

# Launch interactive 20 Hz executive brain on CM4
python scripts/run_physical_microduck.py --interactive
```

See [docs/physical_robot_setup.md](docs/physical_robot_setup.md) for full systemd setup, brownout thresholds, and hardware notes.

## License

Apache-2.0
