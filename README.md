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
- **Universal DuckMotion v7** tracks `5,102+` human mocap clips, arbitrary unseen `.bvh` files, and human `.mp4` videos zero-shot at 50 Hz using a single `819 KiB` 5-tick history-conditioned ONNX policy (`330-D -> 15-D`, `86.5 kHz` in C++20 `robotd` / `66.1 kHz` in 1-thread Python) trained with a 345-D Markov critic and full sim-to-real domain randomization (all-body `±15%` mass, CoM, friction, voltage sag, encoder bias, and sloped-floor forces). Physics-aware smooth-stride filtering is applied automatically on load for raw `.npz`/`.bvh` clips. Validated in 50 Hz BAM M6 MuJoCo simulation; physical hardware validation pending unit delivery.
- **Microduck Interactive Studio & 3D Browser Twin** provides both a local 50 Hz MuJoCo workbench (4 built-in + custom `.obj` arenas, AI Human Scene Partner, drag-and-drop `.bvh`/`.npz`/`.mp4` testing, A* navigation, live Sim2Real perturbations, oscilloscope, 15-DOF XL330 bars) and a zero-install client-side 3D Browser Twin (`twin.html`) running live `v7_pi_fast` (`330-D`) WASM inference in the browser.
- **Dual-Hardware C++20 Real-Time Deployment** supports both factory **Rockchip RK3566** Microduck boards (INT8 detector export + RKNN toolkit package + native Pollen `robotd` JSON-RPC) and custom **Raspberry Pi CM4/CM5** builds, backed by bit-level Python/MuJoCo/C++20 ONNX golden-vector parity across all 7 shipped policies (`max_err = 8.34e-6`) and closed-loop C++20 `330-D` `ProprioHistory5` MuJoCo HIL verification.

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

### 2. Zero-Shot Human Mocap Retargeting & Real Stepping Locomotion (Universal DuckMotion v7)
Side-by-side 50 Hz BAM M6 MuJoCo evaluation under identical `1.0°` total (`±0.5°` half-deadband) stateful serial XL330 gear backlash and `0.15 m/s` mid-clip lateral pushes: stateless `v4_pi_fast` (left) stays pinned near the origin while 5-tick history-conditioned `v7_pi_fast` (`819 KiB`, `330-D -> 15-D`, right) lifts its feet cleanly in-phase and strides across the floor while preserving expressive bow tracking.

<p align="center">
  <img src="docs/assets/v4_vs_v7_breakthrough_strip.png" alt="Side-by-side 50 Hz MuJoCo comparison of Universal DuckMotion v4 stateless vs v7 330-D History-5 across walk-left, aiming walk, walk-back, and bow" width="760" />
</p>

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

#### Comprehensive 78-Clip Held-Out, Full-DR Stress & Controlled Ablation Benchmark (`models/universal_duckmotion/v7_pi_fast/v7_panel_benchmark.json`)
Evaluated in 50 Hz BAM M6 MuJoCo simulation with stateful serial XL330 gear backlash (90% reflected-rotor armature and 100% Stribeck friction decoupled inside the free-play band), exact `LocomotionMetricsComputer` convex-hull ICP / dynamic back-EMF torque / net-displacement CoT, and clip-level clustered 95% bootstrap CIs (`0%` source-file overlap with training; physical hardware validation pending unit delivery):

| Suite / Policy (3 Seeds `[101, 202, 303]`) | Rollouts | Surv (All / Loco) | Loco Net Disp (`CI95`) | Signed Proj (`CI95`) | Lift Ratio | H-18mm / GRF-18mm F1 (`CI95`) | Overall RMSE (Loco / Expr) | XL330 Env Viol `All (Loco)` | Convex-Hull ICP (Loco / Expr) | Mech / Elec CoT |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v7_pi_fast` (`819 KiB`, Full 78 Held-Out)** | **`234`** | **`100.0%` / `100.0%`** | **`0.903` `[0.84, 0.98]`** | **`0.682` `[0.58, 0.78]`** | **`1.223×`** | **`0.578` `[0.54, 0.62]` / `0.535`** | **`12.84°` (`17.36°` / `5.99°`)** | **`2.2%` (`3.6%`)** | `47.7%` / **`97.3%`** | `6.33` / `76.4` |
| **`v7_pi_fast` (Untouched 54 Held-Out)** | **`162`** | **`100.0%` / `100.0%`** | **`0.971` `[0.87, 1.08]`** | **`0.731` `[0.62, 0.83]`** | **`1.198×`** | **`0.584` `[0.53, 0.63]` / `0.514`** | **`12.03°` (`17.14°` / `5.65°`)** | **`1.5%` (`2.7%`)** | `48.7%` / **`98.4%`** | `5.76` / `68.4` |
| **`v7_pi_fast` (`2.0°` Total / `±1.0°` Backlash)** | `72` | **`100.0%` / `100.0%`** | **`0.814` `[0.74, 0.87]`** | **`0.665` `[0.51, 0.80]`** | `1.244×` | **`0.557` / `0.564` `[0.52, 0.61]`** | `14.74°` (`17.85°` / `7.18°`) | `3.3%` (`4.7%`) | `45.1%` / `94.3%` | `7.10` / `85.1` |
| **`v7_pi_fast` (Full Sim2Real DR, Flat)** | `72` | **`98.6%` / `98.0%`** | **`0.840` `[0.73, 0.96]`** | **`0.631` `[0.51, 0.73]`** | `1.211×` | **`0.543` / `0.557` `[0.52, 0.59]`** | `15.70°` (`18.93°` / `7.84°`) | `5.4%` (`7.5%`) | `47.8%` / `91.6%` | `7.95` / `97.2` |
| **`v7_pi_fast` (Full DR + `±4°/±3°` Slopes)** | `72` | **`91.7%` / `90.2%`** | **`0.844` `[0.70, 1.04]`** | **`0.612` `[0.43, 0.85]`** | `1.306×` | **`0.521` / `0.521` `[0.48, 0.56]`** | `16.41°` (`19.62°` / `8.61°`) | `6.7%` (`9.0%`) | `46.0%` / `86.7%` | `6.83` / `73.7` |
| **`v7_pi_fast` (Raw Bank via Auto-Filter)** | `72` | **`100.0%` / `100.0%`** | **`0.797` `[0.74, 0.84]`** | **`0.667` `[0.52, 0.78]`** | **`1.424×`** | **`0.615` `[0.56, 0.67]` / `0.589`** | `14.72°` (`20.52°` / `8.92°`) | `3.1%` (`6.1%`) | `32.1%` / `88.4%` | `7.00` / `76.3` |
| `v7_teacher` (`5.97 MiB`, 1024-768-512) | `72` | `100.0%` / `100.0%` | `0.812` `[0.75, 0.86]` | `0.697` `[0.55, 0.80]` | `1.250×` | `0.574` / `0.573` `[0.53, 0.62]` | `14.58°` (`17.64°` / `7.16°`) | `3.3%` (`4.6%`) | `46.4%` / `94.0%` | `6.97` / `85.1` |
| `v7_stateless_h1` (Matched 500-Iter H-1 Ablation: Nom / Flat DR / Sloped DR) | `72` | `100.0%` / `86.1%` / `83.3%` (`100.0%`/`80.4%`/`78.4%` loco) | `0.780` / `0.840` / `0.781` | `0.678` / `0.717` / `0.584` | `1.20–1.25×` | `0.622` / `0.605` (nom) | `13.94°` / `14.92°` / `15.78°` | `2.0%` (`2.8%`) nom / `5.8%` (`7.8%`) slope | `49.6%` / `95.2%` | `6.77` / `85.2` |
| `v4_pi_fast` (`521 KiB`, Filtered / Raw) | `72` | `100.0%` / `100.0%` | `0.112` / `0.112` | `0.072` / `0.069` | `0.21×` | `0.000` / `0.147` | `6.83°` (`8.19°` / `3.53°`) | `2.0%` (`2.8%`) | `90.9%` / `99.5%` | `13.4` / `145` |
| `v5_expressive` (`5.03 MiB`, Filtered / Raw) | `72` | `100.0%` / `100.0%` | `0.063` / `0.067` | `0.021` / `0.023` | `0.23×` | `0.000` / `0.142` | `7.73°` (`9.30°` / `3.91°`) | `0.3%` (`0.4%`) | `92.5%` / `99.4%` | `13.3` / `179` |

#### Standard 72-Rollout `microduck-bench --motion-audit` (`models/universal_duckmotion/v7_pi_fast/v7_honest_motion_audit.json`)
`3 Seeds × 24 Held-Out Clips`, `1.0°` Total (`±0.5°`) Backlash + `0.15 m/s` Push, 1-Thread CPU Latency:

| Policy | Size / Arch | Survival (`72` rollouts) | Loco Net Disp (`CI95`) | Loco Foot Lift | Swing F1 (Loco / All) | Root Drift / Slip | Overall RMSE (Loco / Expr) | Running-in-Place | Honest Gate | 1-Thread CPU (`C++20` / `Python`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`universal_duckmotion_v7_pi_fast.onnx`** | **`819 KiB` (`330-D -> 15-D`, History-5)** | **`100.0%` (`72/72`)** | **`0.802` `[0.764, 0.836]`** | **`1.413×`** | **`0.622` (`0.657` all)** | **`0.082 m` / `0.023 m/s`** | **`14.52°` (`20.13°` / `8.92°`)** | **`False`** | **`PASS`** | **`11.56 µs` (`86.5 kHz`) / `15.1 µs` (`66.1 kHz`)** |
| `v7_ablation_stateless_h1.onnx` | `820 KiB` (`330-D`, Matched 500-Iter H-1) | `100.0%` (`72/72`) | `0.789` | `1.415×` | `0.627` (`0.673` all) | `0.095 m` / `0.022 m/s` | `13.90°` (`18.91°` / `8.90°`) | `False` | `PASS` (nom) | — |
| `universal_duckmotion_v4_pi_fast.onnx` | `521 KiB` (`124-D -> 15-D`, Stateless) | `100.0%` (`72/72`) | `0.111` `[0.082, 0.142]` | `0.228×` | `0.000` (`0.208`) | `0.178 m` / `0.021 m/s` | `6.72°` (`9.47°` / `3.98°`) | `True` | `FAIL` | `23 µs` (`41.1 kHz` Python) |
| `universal_duckmotion_v5_expressive.onnx` | `5.03 MiB` (`126-D -> 15-D`, Stateless) | `100.0%` (`72/72`) | `0.069` `[0.053, 0.085]` | `0.226×` | `0.000` (`0.208`) | `0.181 m` / `0.020 m/s` | `7.66°` (`10.88°` / `4.44°`) | `True` | `FAIL` | `240 µs` (`4.1 kHz` Python) |

- **What Changed in `v7_pi_fast` (`v7_r16_unified`) & Training Lineage:** Trained across a 4-stage warm-start curriculum (`v7_r5 -> v7_r6 -> v7_r9 -> v7_r16_unified`, `~2,782` cumulative PPO iterations, final `500`-iter stage + `2,500`-step on-policy DAgger distillation warm-started from `v7_r9_full_dr` verbatim from `duckmotion_factory/universal_duckmotion_v7_task.py`). (1) Fixed stance-switch root teleports in `duckmotion_factory/bank_physics_filter.py` via endpoint-pinned zero-phase Gaussian root-trajectory smoothing (applied automatically on load by `UniversalDuckMotionPlayer.start()` for raw `.npz`/`.bvh` clips — bank filtering alone leaves `v4`/`v5` at `0.06–0.11` net disp); (2) paired a 345-D Markov privileged critic (`root_drift_xy`, `feet_dxy`, `ref_dxy`, `foot_air_time`, `feet_in_contact`, `yaw_err_sc`) with explicit 2-D contact targets, 2-tick anticipatory swing clearance, URDF hard-stop + dynamic back-EMF torque guard (`2.2%` overall / `3.6%` loco XL330 env violations, `0.0%` beak stall), and full sim-to-real DR (all-body `±15%` mass, `±11 mm` CoM, `0.45–1.45` foot friction, `0.70–1.30` BAM friction, voltage sag, encoder bias, and `±4°/±3°` sloped-floor forces); (3) **unconfounded History-5 vs. History-1 ablation** (`v7_ablation_stateless_h1.onnx` trained with the identical `500`-iter + `2,500`-step DAgger budget from `v7_r9_full_dr` and exact `0.000000` sensitivity to ticks `t-4..t-1`) cleanly separates the two causal gains: the v7 task/critic/filter/reward design eliminates nominal running-in-place (`H-1` also reaches `100%` nominal survival and `0.627` audit swing F1), while 5-tick proprioception history drives partial-observability robustness under full sim-to-real DR — raising flat-DR locomotion survival **`+17.6%`** (`80.4% -> 98.0%`, `10×` fewer falls) and sloped-DR locomotion survival **`+11.8%`** (`78.4% -> 90.2%`, `>2×` fewer falls); (4) **known kinematic trade-offs:** anticipatory `+6 mm` swing clearance (`1.22×–1.41×` foot lift) trades some locomotion joint tracking fidelity (`17.36°` on 78 clips / `20.13°` on the 24-clip audit, overall `14.52°`), and IMU-only heading without a magnetometer incurs `29.9°` mean (`179.4°` max) yaw drift on rapid spin/turn clips; (5) distilled `819 KiB` `320-224-128` student closely matches the `5.97 MiB` teacher (`100%` survival, `0.568` vs `0.574` H-18mm F1, `0.573` vs `0.573` GRF-18mm F1, `14.72°` vs `14.58°` RMSE).
- **Historical 85-Clip Tracking Archive (`v3_5k` / `v4_mouth_v1` / `v4_pi_fast`):** `v4_pi_fast` (`521 KiB`) completed `85/85` (`100%`, `5.87°` RMSE) under `0.25 m/s` push; `v3_5k` (`14-DOF` legacy) completed `84/85` (`98.8%`, `4.57°`).
- **Video-to-Duck (`duckmotion_factory/video_to_duck.py`):** Converts raw `.mp4` human videos -> 3D skeleton + `.bvh` -> 50 Hz BAM M6 rollout zero-shot (`musepose_dance.mp4`: `100%`, `0` falls, `8.27°` RMSE; `karate_kata_solo.mp4`: `100%`, `0` falls).
- **Prompt-to-Duck (`microduck_brain/prompt_to_duck.py`):** Stitches unseen clips from plain text (`"bow politely, dance salsa, perform spin karate, then sprint forward"`) for `11.88 s` with `0` resets, `0` falls, and `4.07°` RMSE.

### Pollen Robotics Microduck Arena & Supporting Policies
- **Official `pollen-robotics/microduck-arena` (5/5 events):** `tug-of-war` (`+144.0 cm` vs `+2.3 cm`), `sock-heist-6m` (`10.105 s` vs `16.982 s`, `-40.5%`), `hill-climb-1m5` (`4.690 s` vs `5.870 s`, `-20.1%`), `sprint-2m` (`4.188 s` vs `4.886 s`, `-14.3%`), `roller-sprint-2m` (`3.037 s` vs `3.132 s`, `-3.0%`).
- **Actuated-Beak `mouth-v1` Skills:** 6 policies (`65->15`) including `deep_bow_v2_mouth_v1.onnx` (`10.1 mm` beak floor clearance), `roulade_mouth_v1.onnx` (`360°` forward somersault), `ball_kick_left_mouth_v1.onnx`, `spin_mouth_v1.onnx`, and `velocity_mouth_v1.onnx`.
- **Head-Camera Pixel-Only DAgger + ACT Soccer (`headcam_act_soccer_policy_v4.onnx`, `3.44 MiB`, `0.406 ms` / `2,461 Hz`):** Trained across 6 online causal DAgger rounds (`36,686` transitions on `soccer_pitch` at `16:9` `160×90` -> `64×64` RGB + 36-D proprio, strictly disjoint validation seeds `8000+`, `pt_vs_ort_max_diff = 1.1e-6`, fresh `reset_arena()` per episode). On 20 strictly held-out test seeds (`9000..9019`, zero privileged ball pose), achieved **`100%` survival (`20/20`), `100%` ball contact (`20/20`), `0.862 m` mean forward ball travel, `95%` target-zone strikes (`19/20`), `55%` goal line (`11/20`), and `75%` goals (`15/20`)** — beating both pure BC (`0%` survival / `0%` goals at Round 0) and the same-seed privileged expert (`85%` survival, `0.768 m` forward, `50%` goals). Five causal vision ablations prove genuine pixel-driven steering: `blind_zero_rgb` collapses to `0%` survival / `0%` contact / `0%` goals (`+100%` contact / `+75%` goal vision gain), `blind_gray_rgb` collapses to `0%` survival / `0%` goals, `no_ball_in_fov` holds `100%` survival / `0%` contact, and `y = ±0.20 m` lateral ball sweeps produce **`0.320 m` closed-loop lateral steering separation** (`+0.123 m` vs. `-0.197 m`).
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
    hf_hub_download(repo, "v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx")
)
bank = MotionBankIndex(
    hf_hub_download(repo, "v7_pi_fast/universal_mocap_5k_held_out_v7_filtered.npz")
)

player.start(bank.get_clip(0))  # Raw .npz/.bvh clips are also auto-filtered on load!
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

# Split Locomotion vs Expressive motion-tracking audit under 1.0 deg total (+/-0.5 deg) backlash and 0.15 m/s push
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

# Verify bit-level Python == MuJoCo == C++20 ONNX parity across calibration + all 7 shipped policies (incl. v7 330-D)
./build/robotd --verify-golden tests/golden_vectors/microduck_golden_vectors.json --require-onnx

# Benchmark 1,000 zero-allocation control steps (v7_pi_fast 330-D: mean=11.56 us, p99=12.6 us, 86.5 kHz)
./build/robotd --benchmark 1000 \
  --onnx models/universal_duckmotion/v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx \
  --calib config/hardware_calibration.json
```

```bash
./build/robotd            # Terminal 1: 50 Hz real-time motor daemon
./build/bt_bridge_node    # Terminal 2: Behavior tree IPC client
```

---

## Deploying to Physical Microduck (Rockchip RK3566 & Raspberry Pi CM4/CM5)

`systemd/robotd.service` and `systemd/realtime.slice` isolate **Core 3** (highest core on both 4-core Rockchip RK3566 and Raspberry Pi CM4/CM5 boards, cores `0–3`) for `SCHED_FIFO` priority 80 motor control.

Package the lightweight runtime, C++20 `robotd` sources, `819 KiB` `v7_pi_fast.onnx` (with `v4_pi_fast.onnx` fallback), Dec 2026 `mouth-v1` skill suite, vision detector, and Core 3 real-time systemd configs into a SHA256-verified archive and deploy over SSH:

```bash
# Factory Pollen Microduck (Rockchip RK3566 + INT8 detector + RKNN converter package)
python scripts/export_rknn_detector.py --calib-frames 8
./scripts/deploy_to_rk3566.sh duck@microduck.local      # Linux / macOS / WSL
# Windows PowerShell: .\scripts\deploy_to_rk3566.ps1 -Target duck@microduck.local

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
│   ├── universal_duckmotion_player.py # Unified 98-D/120-D/124-D/126-D/330-D ONNX runtime player
│   ├── prompt_to_duck.py            # Text-to-choreography clip stitcher
│   ├── video2duck_cli.py            # CLI for .mp4 / .bvh / .npz zero-shot eval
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
