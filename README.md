# Microduck Robot Brain & Universal DuckMotion

[![CI](https://github.com/eric-rolph/microduck-robot-brain/actions/workflows/ci.yml/badge.svg)](https://github.com/eric-rolph/microduck-robot-brain/actions/workflows/ci.yml)
[![Interactive Showcase](https://img.shields.io/badge/🤗%20Showcase-Live%20Website-E89B22)](https://huggingface.co/spaces/eric-rolph/microduck-universal-duckmotion-showcase)
[![HF Models](https://img.shields.io/badge/🤗%20Models-Universal%20DuckMotion-2563EB)](https://huggingface.co/eric-rolph/microduck-universal-duckmotion)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![C++20 RT](https://img.shields.io/badge/C%2B%2B20-SCHED__FIFO%20%2B%20SeqLock-00599C?logo=cplusplus&logoColor=white)](CMakeLists.txt)
[![MuJoCo 3+](https://img.shields.io/badge/MuJoCo-50Hz%20Sim--to--Real-fbbf24)](microduck_brain/sim/env.py)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-34d399)](LICENSE)

Open-source autonomy stack, ONNX motion-tracking policies, local MuJoCo workbench, C++20 real-time daemon, and Day-1 hardware transfer tools for the **Pollen Robotics Microduck biped** (Dec 2026 `15-DOF mouth-v1` with actuated beak and `14-DOF` legacy).

> **Simulation-Only Scope:** All policies, perception models, and timing numbers below were trained and evaluated in 50 Hz BAM M6 MuJoCo simulation on x86_64/CUDA hosts. Physical Rockchip RK3566 hardware validation and ARM Cortex-A55 / 0.8 TOPS NPU latency measurements are pending unit delivery.

- **Duck Brain v2** handles speech parsing at the input boundary, 8×8 Time-of-Flight obstacle clearance, Bayesian 2D occupancy mapping + A* pathing, audio-synced emotions, and multi-policy switching without running a language model inside the 50 Hz motor loop.
- **Universal DuckMotion v7** tracks human mocap clips, unseen `.bvh` files, and human `.mp4` videos at 50 Hz using a single `~820 KiB` 5-tick history-conditioned ONNX policy (`330-D -> 15-D`). Because no single v7 checkpoint currently clears both the immutable locomotion gate and strict `0.24 rad/tick` hardware-slew stress at once, we freeze and ship both Pareto checkpoints (`v7_r16_unified` and `v7_r39_slew_safe`) with full side-by-side numbers below.
- **Microduck Interactive Studio & Browser Twin** provide a local 50 Hz MuJoCo workbench (6 arenas + custom `.obj` loading, AI Human partner, `.bvh`/`.npz`/`.mp4` drop-in, live Sim2Real perturbation sliders, 50 Hz oscilloscope, CSV/JSON export) and a client-side 3D Browser Twin (`twin.html`, Kinematic Joint Surrogate — not rigid-body MuJoCo).
- **C++20 Real-Time Daemon & Day-1 Physical Transfer Kit** target factory **Rockchip RK3566** boards and custom **Raspberry Pi CM4/CM5** builds, with verified golden-vector parity across 10 ONNX policies (`29` vectors, `max_err = 3.58e-6`) plus bench System ID, real-camera YOLO11n/RKNN fine-tuning, and a 5-stage physical bring-up CLI.

<p align="center">
  <img src="docs/assets/microduck_hero.gif" alt="Microduck 50 Hz MuJoCo voice missions, human mocap retargeting, and ball physics" width="760" />
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/eric-rolph/microduck-universal-duckmotion-showcase"><strong>Interactive Showcase &amp; Benchmarks</strong></a> &middot;
  <a href="https://eric-rolph-microduck-universal-duckmotion-showcase.static.hf.space/twin.html"><strong>3D Browser Twin</strong></a> &middot;
  <a href="https://huggingface.co/eric-rolph/microduck-universal-duckmotion"><strong>Download ONNX Weights</strong></a> &middot;
  <a href="docs/DAY1_HARDWARE_BRINGUP.md"><strong>Day-1 Hardware Kit</strong></a> &middot;
  <a href="#quick-start"><strong>Quick Start</strong></a>
</p>

---

## Capabilities in 50 Hz MuJoCo Simulation

### 1. Autonomous Voice, Spatial Memory & Policy Switching (Duck Brain v2)
Processes spoken commands with Faster-Whisper off the audio callback thread (using a speaker mute gate while Kokoro-82M speaks), checks 3-sector 8×8 ToF clearance cones (`REPOSITION_OPEN_SPACE` before acrobatics when forward clearance is under `1.15 m`), queues a bow after a somersault, retries missed ball kicks with bounded attempts, triggers a 50 Hz balance arrest above `25°` tilt, and switches live between `velocity_mouth_v1`, `roulade_mouth_v1`, `ball_kick_left_mouth_v1`, and `UniversalDuckMotionPlayer`.

<p align="center">
  <img src="docs/assets/living_cognitive_strip.png" alt="Duck Brain v2 simulation showing Eye Cam view, active policy switching, autonomous bow, and ball strike" width="760" />
</p>

### 2. Zero-Shot Human Mocap Retargeting (Universal DuckMotion v7)
Side-by-side 50 Hz BAM M6 MuJoCo evaluation under `1.0°` total (`±0.5°` half-deadband) stateful serial XL330 gear backlash and `0.15 m/s` mid-clip lateral pushes: stateless `v4` (left) stays pinned near the start line while 5-tick history `v7_r16_unified` (`819.1 KiB`, `330-D -> 15-D`, right) steps across the floor while tracking locomotion and expressive bow clips.

<p align="center">
  <img src="docs/assets/v4_vs_v7_breakthrough_strip.png" alt="Side-by-side 50 Hz MuJoCo comparison of Universal DuckMotion v4 stateless vs v7 330-D History-5 across walk-left, aiming walk, walk-back, and bow" width="760" />
</p>

<p align="center">
  <img src="docs/assets/duckmotion_story_pip_strip.png" alt="Side-by-side human mocap reference and 50 Hz Microduck tracking" width="760" />
</p>

### 3. Skill Chaining & Unscripted Ball Physics
Four-tier Duck Brain rollout combining approach walking, deep bow, forward somersaults back to standing, and an unscripted red-ball kick into a 6-block wooden tower using cosine action cross-fading across policy transitions.

<p align="center">
  <img src="docs/assets/red_ball_physics_strip.png" alt="Skill chaining with bow, somersaults, and unscripted ball-to-tower impact" width="760" />
</p>

---

## Verified Simulation Benchmarks (50 Hz BAM M6 MuJoCo)

### 1. Universal DuckMotion v7: Frozen Pareto Frontier (`v7_r16_unified` vs. `v7_r39_slew_safe`)

Evaluated on the shipped LAFAN1-free held-out bank (`models/universal_duckmotion/v7_pi_fast/universal_mocap_5k_held_out_v7_filtered.npz`, `SHA-256 d8788e524c3cf1ca`, `51` clips: `24` locomotion, `27` expressive; `0%` source-file overlap with training). Ground-truth JSONs: [v7_side_by_side_comparison.json](models/universal_duckmotion/v7_pi_fast/v7_side_by_side_comparison.json), [v7_honest_motion_audit.json](models/universal_duckmotion/v7_pi_fast/v7_honest_motion_audit.json), [v7_panel_benchmark.json](models/universal_duckmotion/v7_pi_fast/v7_panel_benchmark.json).

No single v7 checkpoint clears both the immutable `motion_audit.py` locomotion gate and strict `0.24 rad/tick` hardware-slew stress at the same time. A follow-up run (`v7_r40_polish`, `8593ec12e9752b0f`) failed `motion_audit.py` (`rip=True`, `61.1%` loco survival) and regressed below `v7_r39` across stress suites, so it was rejected. We freeze the two Pareto checkpoints below and report locomotion and stationary expressive clips separately:

| Metric (`24` stratified clips × `3` seeds `101,202,303` = `72` rollouts) | `v7_r16_unified` (Primary, `8c468dc0f65e4a6e`) | `v7_r39_slew_safe` (Companion, `705309450aa55637`) |
| :--- | :---: | :---: |
| **ONNX file & size** | `universal_duckmotion_v7_pi_fast.onnx` (`819.1 KiB`) | `universal_duckmotion_v7_r39_slew_safe.onnx` (`820.9 KiB`) |
| **Immutable `motion_audit.py` (`honest_gate_passed`)** | **`True`** | **`False`** |
| **Immutable `running_in_place_detected`** | **`False`** | **`True`** |
| Immutable survival (overall / loco / expr) | `98.6%` / `97.2%` / `100.0%` | `100.0%` / `100.0%` / `100.0%` |
| Immutable `loco_net_disp` / Panel `signed_net_disp` (`sndr`) | `1.098` / `0.815` | `0.606` / `0.564` |
| `loco_swing_f1` (audit height / panel height / panel GRF) | `0.647` / `0.615` / `0.567` | `0.240` / `0.216` / `0.592` |
| `foot_lift_ratio` (audit / panel loco) | `1.628×` / `1.464×` | `0.715×` / `0.663×` |
| **Locomotion RMSE** (audit / panel `all`, `leg`, `head`) | `21.41°` / `19.42°` (`21.27°` leg, `13.40°` head) | `17.07°` / `16.05°` (`16.94°` leg, `13.34°` head) |
| **Expressive RMSE** (separate; audit / panel `all`, `leg`, `head`) | `8.21°` / `7.18°` (`7.61°` leg, `5.18°` head) | `9.90°` / `9.30°` (`8.73°` leg, `10.08°` head) |
| Locomotion `mean / max_yaw_err_deg` (IMU-only, no mag) | `34.25°` / `179.85°` | `26.10°` / `179.94°` |
| `torque_env_viol_rate` (nominal) | `1.82%` | `0.00%` |
| Locomotion `mech_cot` (audit / panel) & `elec_cot` | `5.72` / `6.04` (`eCoT 22.43`) | `3.28` / `3.22` (`eCoT 17.30`) |
| Mean ICP stability margin (nominal) | `+4.02 mm` | `+9.41 mm` |
| Action smoothness (`da_L2` / `p95 max\|da\|` / `chatter`) | `0.664` / `1.850 rad` / `16.4%` | `0.274` / `0.220 rad` / `7.3%` |
| **Stress: `nominal` (`--max-slew 0.24`)** — ov / loco / `sndr` | `61.1%` / `37.8%` / `0.634` | `98.6%` / `97.8%` / `0.564` |
| **Stress: `slope_pm5deg` (`--max-slew 0.24`)** — ov / loco / `sndr` | `20.8%` / `11.1%` / `0.066` | `84.7%` / `80.0%` / `0.436` |
| **Stress: `slope_8p_6r` (`--max-slew 0.24`)** — ov / loco / `sndr` | `16.7%` / `11.1%` / `-0.268` | `52.8%` / `53.3%` / `0.564` |
| **Stress: `stress_1a_2deg_40ms` (`--max-slew 0.24`)** — ov / loco / `sndr` | `38.9%` / `11.1%` / `0.767` | `90.3%` / `86.7%` / `0.561` |
| **Stress: `stress_lag_60ms` (`--max-slew 0.24`)** — ov / loco / `sndr` | `37.5%` / `8.9%` / `0.869` | `83.3%` / `73.3%` / `0.483` |

- **Full 51-Clip Bank (`v7_r16_unified`, unclamped, `153` rollouts in `v7_panel_benchmark.json`):** `98.0%` overall (`95.8%` loco / `100.0%` expr) survival, `1.055 [0.932, 1.170]` loco NDR, `0.756 [0.544, 0.946]` signed NDR, `1.460×` foot lift, `0.618` height / `0.544` GRF swing F1, `18.26°` loco RMSE (`20.17°` leg / `11.94°` head) vs. `6.42°` expressive RMSE, `31.06°` mean (`179.81°` max) loco yaw error, `1.19%` torque violations, `5.83` mech CoT. On the `27` untouched clips (`81` rollouts): `97.5%` overall (`92.6%` loco), `0.926` signed NDR, `16.90°` loco / `5.89°` expr RMSE.
- **Desktop CPU Timing (NOT RK3566):** On desktop AMD Zen 5 x86_64 1-thread CPU, `v7_pi_fast` runs at `11.56 µs` mean (`86.5 kHz`) in C++20 `robotd` and `20.1 µs` p50 (`46.8 kHz`, ORT `1.30.0`) in Python. ARM Cortex-A55 timing on RK3566 is unmeasured until physical hardware arrives.
- **Training Lineage & Reproducibility Caveat:** `v7_r16_unified` and `v7_r39_slew_safe` come from a multi-stage warm-start PPO + DAgger curriculum (`... -> v7_r9_full_dr -> v7_r16_unified [500 iters + 2,500 DAgger] -> v7_r39_direct_anneal [1,000 iters, stage_iters=200, seed 101 + 3,000 DAgger]`). There is no single-command from-scratch training run that reproduces these checkpoints in one shot; benchmark reproduction starts from the SHA-256-pinned ONNX artifacts via `python scripts/reproduce_all_benchmarks.py`, and stage fine-tuning warm-starts from checkpoints archived in `eric-rolph/microduck-v4-checkpoints`.
- **Stateless `v4`/`v5` Comparison (24×3 on shipped 51-clip bank):** `v4_pi_fast` and `v5_expressive` fail the locomotion gate (`sndr = 0.075 / 0.062`, height swing F1 `= 0.001 / 0.000`, `foot_lift = 0.27×`, `running_in_place = True`), showing why low joint RMSE (`8.4°–9.6°` loco) masked shuffling in place.

### 2. Hierarchical Visual-DR Visuomotor Soccer v5 (`headcam_act_soccer_policy_v5.onnx`, `SHA-256 aa22491647ac4d66`, `1.64 MiB`)
- **Architecture:** `HierarchicalActSoccerV5` is a **4-D high-level visual command policy (`[vx, vy, vyaw, kick_prob]`)** running over frozen 50 Hz low-level balance/kick policies (`velocity_mouth_v1.onnx` + `ball_kick_left_mouth_v1.onnx`), not end-to-end 15-DOF balance control. That hierarchical split is why upright survival remains `100%` even under blind vision ablations.
- **Conservative Local Reproducible Numbers (Windows 11, MuJoCo `3.13.0`, OpenGL, ORT `1.30.0`, [visuomotor_ood_eval_v5.json](models/colab_distilled/dagger_act_soccer_v5/visuomotor_ood_eval_v5.json)):**
  - **Nominal wide-spawn (`30` seeds `9000..9029`, open goalposts `x >= 1.24 m, |y| <= 0.34 m`):** **`83.3%` (`25/30`) true goal-line rate** vs. **`73.3%` (`22/30`)** for the same-seed privileged striker teacher on local MuJoCo `3.13.0`, `100%` survival, `100%` ball contact.
  - **9-mode visual OOD suite (`10` seeds/mode):** **`70.0%` mean goal-line rate**, `100%` survival (`nominal 80%`, `wood 80%`, `slate 80%`, `orange_ball 80%`, `red_cones 80%`, `blur_jpeg 80%`, `cam_tilt 70%`, `dark_0.45x 40%`, `bright_1.55x 40%`).
  - **Causal vision ablations:** `blind_zero` `0.0%` goals (`100%` survival), `blind_gray` `0.0%` goals (`100%` survival), lateral `y = ±0.20 m` sweep `100%` right / `87.5%` left with `0.407 m` closed-loop lateral duck-y separation.
  - **Desktop CPU latency:** `0.294 ms` p50 / `0.313 ms` p95 (AMD Zen 5, 1-thread ORT `1.30.0`; RK3566 unmeasured).
- **Cross-Platform MuJoCo / Renderer Note:** The exact same ONNX (`aa22491647ac4d66`) scored `93.3%` nominal (vs. `86.7%` privileged teacher) and `78.9%` OOD (`60%` dark/bright) on Colab Linux (`MuJoCo 4.2.0`, NVIDIA `MUJOCO_GL=egl`, ORT `1.32.0`). Because even the zero-vision privileged teacher shifts `-13.3 pp` between MuJoCo `4.2.0` and `3.13.0`, we cite the conservative local Windows numbers above as our headline reproducible baseline.

### 3. RK3566 Multi-Class Head-Camera Detector (`models/rk3566_detector_v2`)
- **Artifacts:** Raw 3-scale FP32 ONNX (`head_camera_detector_v2_320.onnx`), static per-channel INT8 ONNX (`head_camera_detector_v2_320_int8.onnx`, `2.70 MiB`, `SHA-256 7ba4fea51d218349`), and compiled RK3566 INT8 NPU binary (`head_camera_detector_v2_rk3566_int8.rknn`, `3.72 MiB`, `SHA-256 1ec5e5c129707eaf`).
- **Measured Synthetic Accuracy (400 held-out synthetic MuJoCo frames, all 6 classes `ball`, `person`, `goalpost`, `block_tower`, `cone`, `obstacle`):** FP32 `mAP50 = 0.938` / `mAP50-95 = 0.784`; Static INT8 ONNX `mAP50 = 0.935` / `mAP50-95 = 0.771` (`-0.013` drop, `0.0%` empty-frame FP).
- **Explicit Hardware & Synthetic Caveats:**
  1. Trained and INT8-calibrated **100% on synthetic MuJoCo renders** (zero physical camera frames yet; run `scripts/day1_real_camera_finetune.py` on hardware arrival).
  2. The desktop `5.45 ms` INT8 / `6.32 ms` FP32 latency is measured on an **AMD Zen 5 x86_64 1-thread CPU**; RK3566 ARM Cortex-A55 CPU and 0.8 TOPS NPU timing is unmeasured until physical hardware arrives.
  3. The compiled `.rknn` `simulator_val` (`mAP50 = 0.986`, `mAP50-95 = 0.834`) covered **only 3 of 6 classes** (`ball`, `person`, `block_tower`) because the initial 64-frame slice was unstratified; `scripts/compile_and_eval_rknn_rk3566.py` has been updated to sample stratified across all 6 classes for Day-1 re-export.

### 4. Supporting Policies, Studio SLAM & Arena Results
- **Pollen Robotics Microduck Arena (5/5 sim events):** `tug-of-war` (`+143.9 cm`, `5/5` pit knockouts), `sock-heist-6m` (`10.11 s` vs `16.98 s` ref), `hill-climb-1m5` (`4.69 s` vs `5.87 s` ref), `sprint-2m` (`4.19 s` vs `4.89 s` ref), `roller-sprint-2m` (`3.04 s` vs `3.13 s` ref).
- **Studio Onboard SLAM (`scripts/eval_studio_research_grade.py`, `pose_source="odom"`):** 60 s Living Room A* navigation (`0.0769 m` ATE, `0.93°` yaw error, `99.1%` coverage, `0` furniture collisions, `0` falls).
- **Actuated-Beak `mouth-v1` Skills (`65 -> 15`):** `velocity_mouth_v1`, `deep_bow_v2_mouth_v1`, `roulade_mouth_v1`, `ball_kick_left_mouth_v1`, `ground_pick_mouth_v1`, `spin_mouth_v1`.
- **Executive v3 SLM (`microduck_executive_v3_q4_k_m.gguf`):** `250/250` (`100.0%`) held-out intent routing accuracy.

---

## How Duck Brain v2 Works

Running a language model inside a 50 Hz bipedal control loop introduces timing jitter and open-loop drift when objects move. Duck Brain v2 confines speech parsing to the input boundary and splits perception, arbitration, and motor execution across four layers:

```mermaid
flowchart TD
    U["Live Mic / Speech Input<br/>Async Whisper ASR + Speaker Echo Mute Gate"] --> T1
    T1["Tier 1: Intent & Mission Parser<br/>Stateless goal extraction + homophone cleanup"] -->|"Parsed Mission / Interrupt"| T2
    T2["Tier 2: WorldState & SpatialObjectMemory (10-20 Hz)<br/>Schmitt hysteresis · 3-sector 8x8 ToF clearance · Visual debouncing"] -->|"Grounded World State"| T3
    T3["Tier 3: Autonomous Mind & Policy Arbiter (10-20 Hz)<br/>Clearance guard (< 1.15 m) · Autonomous bow · Kick retry"] -->|"Active Policy + Target"| T4
    T4["Tier 4: robotd Real-Time Execution (50 Hz)<br/>Core 3 SCHED_FIFO · POSIX SeqLock · Balance arrest (> 25 deg) · Slew clamp<br/>15-DOF mouth-v1 & Universal DuckMotion ONNX -> XL330 Servos"]
    T2 -.->|"10 Hz SSE telemetry"| DASH["Live Web Cockpit & Interactive Studio<br/>Arena + Eye Cam · 8x8 ToF heatmap · Missions · E-STOP"]
    DASH -.->|"POST /api/command"| T1
```

---

## Quick Start

### 1. Load Universal DuckMotion v7 from Hugging Face

```python
import numpy as np
from huggingface_hub import hf_hub_download
from microduck_brain.universal_duckmotion_player import MotionBankIndex, UniversalDuckMotionPlayer

repo = "eric-rolph/microduck-universal-duckmotion"
# Primary (motion_audit PASS, SHA 8c468dc0f65e4a6e) or hardware-slew companion (universal_duckmotion_v7_r39_slew_safe.onnx)
player = UniversalDuckMotionPlayer(
    hf_hub_download(repo, "v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx")
)
bank = MotionBankIndex(
    hf_hub_download(repo, "v7_pi_fast/universal_mocap_5k_held_out_v7_filtered.npz")
)

player.start(bank.get_clip(0))  # Raw .npz/.bvh clips are auto-filtered on load
done, target_q15, raw_action = player.step(
    gyro=np.zeros(3, dtype=np.float32),
    grav=np.array([0.0, 0.0, -1.0], dtype=np.float32),
    qpos=player.default_pose[:15],
    prev_qvel=np.zeros(15, dtype=np.float32),
)
```

### 2. Install & Run Tests

```bash
# Lightweight runtime (no PyTorch or MuJoCo required)
pip install -e .

# Full simulation, vision, and test suite
pip install -e ".[dev]"
python -m pytest -p no:xonsh tests/ -q
```

### 3. Run the Local Interactive Studio (50 Hz MuJoCo)

```bash
microduck-sandbox --port 8767
# Open http://127.0.0.1:8767
```

<p align="center">
  <img src="docs/assets/interactive_studio_lab.png" alt="Microduck Interactive Studio Research Lab showing 50 Hz oscilloscope, 15-DOF XL330 bars, Bayesian 2D spatial map, and Eye Cam detections" width="760" />
</p>

<p align="center">
  <img src="docs/assets/interactive_studio_human_soccer.png" alt="Microduck Interactive Studio Soccer Pitch arena with embodied AI Human Scene Partner, two-way dialogue, and live Eye Cam" width="760" />
</p>

### 4. Reproduce Benchmarks & Custom Clips

```bash
# Consolidated benchmark reproduction manifest (pytest + motion_audit + panel + SLAM + Soccer v5 + C++20 golden parity)
python scripts/reproduce_all_benchmarks.py

# Immutable motion audit and side-by-side v7 Pareto comparison
microduck-bench --motion-audit --seeds 3 --format markdown
python scripts/compare_v7_candidates.py \
  --candidate v7_r16=models/universal_duckmotion/v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx \
  --candidate v7_r39=models/universal_duckmotion/v7_pi_fast/universal_duckmotion_v7_r39_slew_safe.onnx \
  --out-json output/v7_side_by_side_comparison.json

# Local Soccer v5 OOD & causal ablation evaluation
python scripts/eval_visuomotor_ood.py --onnx models/colab_distilled/dagger_act_soccer_v5/headcam_act_soccer_policy_v5.onnx

# Zero-shot evaluation on custom .npz, .bvh, or human .mp4 files
microduck-video2duck path/to/motion.bvh --output-dir runs/bvh_eval
microduck-video2duck path/to/dance.mp4 --output-dir runs/video_eval
```

### 5. Build & Verify C++20 `robotd`

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure

# Verify bit-level Python == MuJoCo == C++20 ONNX parity across all 10 golden policies (29 vectors, max_err = 3.58e-6)
./build/robotd --verify-golden tests/golden_vectors/microduck_golden_vectors.json --require-onnx
```

---

## Day-1 Physical Microduck Transfer Kit (Rockchip RK3566 & CM4/CM5)

Before running locomotion on physical hardware, rehearse locally against `MockPollenHardwareServer` and then follow the staged bring-up procedure in [docs/DAY1_HARDWARE_BRINGUP.md](docs/DAY1_HARDWARE_BRINGUP.md):

```bash
# 1. Deploy SHA256-verified bundle & build C++20 robotd on target
./scripts/deploy_to_rk3566.sh duck@microduck.local

# 2. Measure real XL330 step response, hysteresis/backlash, bus RTT/jitter, 2S LiPo sag, and static IMU bias
#    (use --sim-hil locally before hardware arrives; suspend in bench harness for --live)
python scripts/day1_hardware_sysid.py --live --endpoint /run/robotd.sock \
  --joint head_pitch --out output/day1_sysid_real.json \
  --write-calibration config/hardware_calibration.json

# 3. Run the 5-stage physical bring-up ladder one stage at a time (use --sim-hil locally to rehearse)
python scripts/day1_bringup_cli.py --endpoint /run/robotd.sock --tof-endpoint /run/tofd/tof.sock --stage 0  # Bench hang
python scripts/day1_bringup_cli.py --endpoint /run/robotd.sock --stage 1                                  # Static stand
python scripts/day1_bringup_cli.py --endpoint /run/robotd.sock --stage 2 --vx 0.08 --duration-s 2.5       # Low-speed velocity_mouth_v1
python scripts/day1_bringup_cli.py --endpoint /run/robotd.sock --stage 3 --clip raise-up-both-hands       # Stationary v7 expressive
python scripts/day1_bringup_cli.py --endpoint /run/robotd.sock --stage 4 --confirm-tether-and-mat         # Tethered slow v7 on soft mat

# 4. Capture 200-500 real RK3566 camera frames, verify review_sheet.html, fine-tune YOLO11n, and re-export INT8 .rknn
python scripts/day1_real_camera_finetune.py --camera-index 0 --target-frames 300 --out-dir output/day1_real_cam --stop-after-review
python scripts/day1_real_camera_finetune.py --source-dir output/day1_real_cam/raw_frames --out-dir output/day1_real_cam --epochs 25
```

See [docs/DAY1_HARDWARE_BRINGUP.md](docs/DAY1_HARDWARE_BRINGUP.md), [docs/rk3566_pollen_deployment.md](docs/rk3566_pollen_deployment.md), and [docs/physical_robot_setup.md](docs/physical_robot_setup.md) for Core-3 `SCHED_FIFO` tuning, memory budgets, and safety limits.

---

## Repository Layout

```text
microduck-robot-brain/
├── CMakeLists.txt                   # C++20 build config for robotd and bt_bridge
├── include/ & src/                  # 15-DOF SeqLock SHM, HardwareTransport HAL, SafetyController & C++20 robotd
├── microduck_brain/                 # Core Python runtime, BAM M6 plant, Gymnasium envs, EKF, metrics & Studio
├── duckmotion_factory/              # Retargeting, BVH bank filter, Video-to-Duck & RL task definitions
├── models/                          # Shipped ONNX & RKNN artifacts, golden vectors & benchmark JSONs
├── scripts/                         # Day-1 transfer kit (sysid, real-cam finetune, bringup CLI), repro & deploy
├── docs/                            # Day-1 bring-up checklist, RK3566 deployment & research lab guide
├── hf_release/                      # Hugging Face model card and publisher
├── hf_space_showcase/               # Static Hugging Face Showcase website & 3D Browser Twin
└── tests/                           # 220+ pytest unit, physics, Day-1 HIL & release-parity tests
```

## Attribution & License

Source code is licensed under **Apache-2.0**. Pretrained Universal DuckMotion weights trained on Bandai-Namco mocap are released under **CC BY-NC 4.0** (non-commercial research). Ubisoft LAFAN1 (CC BY-NC-ND 4.0) is omitted from public `.npz` bundles and reproducible locally via `scripts/fetch_and_retarget_lafan1.py`. See [NOTICE](NOTICE) and [CITATION.cff](CITATION.cff).
