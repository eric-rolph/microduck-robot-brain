---
license: other
license_name: apache-2.0-code-cc-by-nc-4.0-weights
license_link: https://github.com/eric-rolph/microduck-robot-brain/blob/main/NOTICE
tags:
  - robotics
  - reinforcement-learning
  - mujoco
  - onnx
  - microduck
  - pollen-robotics
  - motion-tracking
  - biped
library_name: onnxruntime
---

# Microduck Universal DuckMotion & Perception Weights

Pretrained ONNX policies, held-out evaluation banks, and synthetic-trained RK3566 perception artifacts for the **Pollen Robotics Microduck biped** (Dec 2026 `15-DOF mouth-v1` with actuated beak and `14-DOF` legacy).

> **Simulation-Only Scope:** All models, metrics, and desktop CPU timings below were measured in 50 Hz BAM M6 MuJoCo simulation on x86_64/CUDA hosts. Physical RK3566 hardware transfer and on-device ARM Cortex-A55 / 0.8 TOPS NPU timings are unmeasured until unit delivery.

- **Interactive Showcase & Benchmarks:** https://huggingface.co/spaces/eric-rolph/microduck-universal-duckmotion-showcase
- **3D Browser Twin (Kinematic Joint Surrogate):** https://eric-rolph-microduck-universal-duckmotion-showcase.static.hf.space/twin.html
- **Source Code, Duck Brain v2 & Day-1 Hardware Kit:** https://github.com/eric-rolph/microduck-robot-brain

<p align="center">
  <img src="media/microduck_hero.gif" alt="Microduck 50 Hz MuJoCo voice missions, mocap retargeting, and ball physics" width="760" />
</p>

## Included Frozen Models (SHA-256 Verified)

### 1. Universal DuckMotion v7 Pareto Pair (`330-D -> 15-D`, 5-Tick History)

Evaluated on the shipped 51-clip LAFAN1-free held-out bank (`v7_pi_fast/universal_mocap_5k_held_out_v7_filtered.npz`, `SHA-256 d8788e524c3cf1ca`, `24` locomotion + `27` expressive clips). Because no single checkpoint simultaneously passes the immutable `motion_audit.py` locomotion gate and strict `0.24 rad/tick` hardware-slew stress, both Pareto checkpoints are included with locomotion and expressive RMSE reported separately:

| Checkpoint & SHA-256 (`24×3 = 72` rollouts) | Size | Immutable `motion_audit.py` | Loco / Expr RMSE | Loco NDR / `sndr` | Swing F1 (H / GRF) | `p95 \|da\|` / Torque Viol | Slew `0.24` Surv (All / Loco) | `±5°` Slope / `1A+2°+40ms` / `60ms` Lag (All) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx`** (`v7_r16_unified`, `8c468dc0f65e4a6e`) | `819.1 KiB` | **`PASS`** (`rip=False`) | `21.41°` / `8.21°` (panel `19.42°` / `7.18°`) | `1.098` / `0.815` | `0.647` / `0.567` | `1.850` / `1.82%` | `61.1%` / `37.8%` | `20.8%` / `38.9%` / `37.5%` |
| **`v7_pi_fast/universal_duckmotion_v7_r39_slew_safe.onnx`** (`v7_r39_direct_anneal`, `705309450aa55637`) | `820.9 KiB` | **`FAIL`** (`rip=True`) | `17.07°` / `9.90°` (panel `16.05°` / `9.30°`) | `0.606` / `0.564` | `0.240` / `0.592` | `0.220` / `0.00%` | `98.6%` / `97.8%` | `84.7%` / `90.3%` / `83.3%` |

- **Full 51-Clip Held-Out (`v7_r16_unified`, unclamped, `153` rollouts in `v7_pi_fast/v7_panel_benchmark.json`):** `98.0%` overall (`95.8%` loco / `100.0%` expr) survival, `1.055 [0.932, 1.170]` loco NDR, `0.756 [0.544, 0.946]` signed NDR, `1.460×` foot lift, `18.26°` loco RMSE (`20.17°` leg / `11.94°` head) vs. `6.42°` expressive RMSE, `31.06°` mean (`179.81°` max) IMU-only yaw drift, `5.83` mech CoT.
- **Desktop CPU Timing (NOT RK3566):** `11.56 µs` (`86.5 kHz`) in C++20 `robotd` and `20.1 µs` p50 (`46.8 kHz`, ORT `1.30.0`) in Python on desktop AMD Zen 5 x86_64 1-thread CPU. RK3566 ARM Cortex-A55 latency is unmeasured until hardware arrives.
- **Warm-Start Lineage:** Both checkpoints come from a multi-stage warm-start PPO + DAgger sequence (`... -> v7_r9_full_dr -> v7_r16_unified -> v7_r39_direct_anneal`), not a single-command from-scratch run. Legacy `v3_5k` (`14-DOF`), `v4_mouth_v1`, and `v5_expressive` checkpoints remain archived in subdirectories for ablation parity (stateless `v4`/`v5` fail `motion_audit.py` with `rip=True`, `sndr = 0.06–0.08`).

### 2. Hierarchical Visual-DR Visuomotor Soccer v5 (`visuomotor_v5/headcam_act_soccer_policy_v5.onnx`, `SHA-256 aa22491647ac4d66`, `1.64 MiB`)

- **Architecture:** A **4-D high-level visual command policy (`[vx, vy, vyaw, kick_prob]`)** running over frozen 50 Hz `velocity_mouth_v1.onnx` + `ball_kick_left_mouth_v1.onnx`, not end-to-end 15-DOF balance control (explaining why balance survival stays `100%` even when blind).
- **Reproducible Local Baseline (Windows 11, MuJoCo `3.13.0`, OpenGL, ORT `1.30.0`, `visuomotor_v5/visuomotor_ood_eval_v5.json`):** `83.3%` (`25/30`) nominal goal-line rate vs. `73.3%` (`22/30`) local privileged teacher, `70.0%` 9-mode OOD mean (`40%` dark/bright), `100%` survival, `0%/0%` blind goals, `0.407 m` lateral steering separation, `0.294 ms` p50 desktop Zen 5 1-thread CPU. (Colab Linux `MuJoCo 4.2.0 / EGL` scored `93.3%` nominal vs. `86.7%` teacher / `78.9%` OOD on the same ONNX due to MuJoCo `4.2` vs `3.13` physics and EGL vs OpenGL lighting differences.)

### 3. RK3566 Head-Camera Detector (`rk3566_detector_v2/`)

- **Artifacts:** `head_camera_detector_v2_320.onnx` (FP32), `head_camera_detector_v2_320_int8.onnx` (`2.70 MiB`, `SHA-256 7ba4fea51d218349`), `head_camera_detector_v2_rk3566_int8.rknn` (`3.72 MiB`, `SHA-256 1ec5e5c129707eaf`).
- **Synthetic-Only Scope:** Trained and INT8-calibrated 100% on synthetic MuJoCo renders across 6 classes (`ball`, `person`, `goalpost`, `block_tower`, `cone`, `obstacle`): 400-frame ONNX INT8 `mAP50 = 0.935` / `mAP50-95 = 0.771` (`5.45 ms` desktop Zen 5 1-thread CPU; RK3566 NPU timing unmeasured). The initial 64-frame RKNN x86_64 simulator check (`mAP50 = 0.986`) covered 3/6 classes (`ball`, `person`, `block_tower`); fine-tune on real camera frames using `scripts/day1_real_camera_finetune.py` on hardware arrival.

<p align="center">
  <img src="media/v4_vs_v7_breakthrough_strip.png" alt="Side-by-side 50 Hz MuJoCo comparison of v4 stateless vs v7 330-D History-5 across locomotion and bow clips" width="760" />
</p>

## Quick Start (Python)

```python
import numpy as np
from huggingface_hub import hf_hub_download
from microduck_brain.universal_duckmotion_player import MotionBankIndex, UniversalDuckMotionPlayer

repo = "eric-rolph/microduck-universal-duckmotion"
onnx_path = hf_hub_download(repo, "v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx")
bank_path = hf_hub_download(repo, "v7_pi_fast/universal_mocap_5k_held_out_v7_filtered.npz")

player = UniversalDuckMotionPlayer(onnx_path)
bank = MotionBankIndex(bank_path)
player.start(bank.get_clip(0))

done, target_q15, action_15 = player.step(
    gyro=np.zeros(3, dtype=np.float32),
    grav=np.array([0.0, 0.0, -1.0], dtype=np.float32),
    qpos=player.default_pose[:15],
    prev_qvel=np.zeros(15, dtype=np.float32),
)
```

<p align="center">
  <img src="media/interactive_studio_lab.png" alt="Microduck Interactive Studio Research Lab with 50 Hz oscilloscope, 15-DOF XL330 bars, Bayesian 2D spatial map, and Eye Cam detections" width="760" />
</p>

## Observation & Action Contracts

| Policy | Obs -> Act | Layout |
| :--- | :---: | :--- |
| `v7_pi_fast` / `v7_r39_slew_safe` | `330-D -> 15-D` | 5-tick proprioception history (`5 × 51-D`) + `75-D` dual-horizon mocap & contact lookahead |
| `headcam_act_soccer_policy_v5` | `(3,64,64) + 36-D -> (8,4)` | 8-step 4-D command chunks `[vx, vy, vyaw, kick_prob]` over frozen `velocity_mouth_v1` + `ball_kick_left_mouth_v1` |
| `v3_5k` (Legacy 14-DOF) | `120-D -> 14-D` | `[gyro(3), grav(3), qpos_rel(14), qvel(14), last_act(14), lookahead_q(56), grav_ref(6), root_vel_ref(6), foot_z_ref(4)]` |

## Attribution & Licenses

See [`NOTICE`](https://github.com/eric-rolph/microduck-robot-brain/blob/main/NOTICE) for complete third-party terms.

| Asset | Source | License / Notes |
| :--- | :--- | :--- |
| Duck Brain v2, C++20 `robotd`, Studio, Day-1 Kit & Benchmarks | [Eric Rolph](https://github.com/eric-rolph/microduck-robot-brain) | Apache-2.0 |
| Microduck / Open Duck Mini `mouth-v1` CAD & `robotd` | [Pollen Robotics](https://github.com/pollen-robotics/Open_Duck_Mini) | Apache-2.0 |
| Universal DuckMotion ONNX policy weights (trained on Bandai-Namco) | Bandai Namco Research + Eric Rolph | CC BY-NC 4.0 (Non-Commercial research) |
| Bandai-Namco Motion Dataset 1 & 2 | Bandai Namco Research | CC BY-NC 4.0 |
| `exptech/g1-moves` | ExpTech / Hugging Face | MIT |
| Ubisoft LAFAN1 | Ubisoft La Forge | CC BY-NC-ND 4.0 — omitted from public `.npz` bundles; reproduce locally via `scripts/fetch_and_retarget_lafan1.py` |
| YOLO11n head-camera detector weights & training scripts | Ultralytics | AGPL-3.0 |
