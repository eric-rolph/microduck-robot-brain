---
license: apache-2.0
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

# Microduck Universal DuckMotion (`5,102` Clips -> 1 ONNX)

Pretrained ONNX motion-tracking policies and held-out evaluation banks for the **Pollen Robotics Microduck biped** (Dec 2026 `15-DOF mouth-v1` with actuated beak and `14-DOF` legacy). A single `819 KiB` 5-tick history-conditioned policy (`v7_pi_fast`, `330-D -> 15-D`) tracks unseen `.bvh` files, human `.mp4` videos, and multi-clip sequences at 50 Hz on BAM M6 actuator physics with genuine bipedal stepping and zero per-clip RL retraining. Validated in 50 Hz BAM M6 MuJoCo simulation; physical hardware validation pending unit delivery.

- **Interactive Showcase & Benchmark Explorer:** https://huggingface.co/spaces/SilentMrE/microduck-universal-duckmotion-showcase
- **Interactive 3D Browser Twin:** https://silentmre-microduck-universal-duckmotion-showcase.static.hf.space/twin.html
- **Source Code, Duck Brain v2 & Local Sandbox:** https://github.com/eric-rolph/microduck-robot-brain
- **Gradio Space Template (Duplicate to Run):** https://huggingface.co/spaces/SilentMrE/microduck-duckmotion-live

<p align="center">
  <img src="media/microduck_hero.gif" alt="Microduck 50 Hz MuJoCo voice missions, mocap retargeting, and unscripted ball physics" width="760" />
</p>

## Included ONNX Models

### Full 78-Clip Held-Out, Full-DR Stress & Controlled Ablation Benchmarks (`v7_pi_fast/v7_panel_benchmark.json`)

| Model File / Suite | Size | Obs -> Act | Survival (All / Loco) | Loco Net Disp (`CI95`) | Signed Proj (`CI95`) | H-18mm / GRF-18mm F1 (`CI95`) | Overall RMSE (Loco / Expr) | XL330 Env Viol `All (Loco)` | 1-Thread CPU (`C++20` / `Python`) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **`v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx` (78 Held-Out, 234 runs)** | **`819 KiB`** | `330-D -> 15-D` | **`100.0%` / `100.0%`** | **`0.903` `[0.84, 0.98]`** | **`0.682` `[0.58, 0.78]`** | **`0.578` `[0.54, 0.62]` / `0.535`** | **`12.84°` (`17.36°` / `5.99°`)** | **`2.2%` (`3.6%`)** | **`11.56 µs` (`86.5 kHz`) / `15.1 µs` (`66.1 kHz`)** |
| **`v7_pi_fast` (Untouched 54 Held-Out, 162 runs)** | `819 KiB` | `330-D -> 15-D` | **`100.0%` / `100.0%`** | **`0.971` `[0.87, 1.08]`** | **`0.731` `[0.62, 0.83]`** | **`0.584` `[0.53, 0.63]` / `0.514`** | **`12.03°` (`17.14°` / `5.65°`)** | **`1.5%` (`2.7%`)** | `11.56 µs` / `15.1 µs` |
| **`v7_pi_fast` (Full Sim2Real DR Flat / Sloped `±4°/±3°`)** | `819 KiB` | `330-D -> 15-D` | **`98.6%` / `91.7%`** (`98.0%`/`90.2%` loco) | `0.840` / `0.844` | `0.631` / `0.612 [0.43, 0.85]` | **`0.543` / `0.521`** | `15.70°` / `16.41°` | `5.4%` (`7.5%`) / `6.7%` (`9.0%`) | `11.56 µs` / `15.1 µs` |
| **`v7_pi_fast` (Raw Unfiltered Bank via Auto-Filter)** | `819 KiB` | `330-D -> 15-D` | **`100.0%` (`72/72`)** | **`0.797` `[0.74, 0.84]`** | **`0.667` `[0.52, 0.78]`** | **`0.615` `[0.56, 0.67]` / `0.589`** | `14.72°` (`20.52°` / `8.92°`) | `3.1%` (`6.1%`) | `11.56 µs` / `15.1 µs` |
| `v7_pi_fast/v7_ablation_stateless_h1.onnx` (Matched 500-Iter H-1: Nom / Flat / Slope) | `820 KiB` | `330-D` masked | `100.0%` / `86.1%` / `83.3%` (`100%`/`80.4%`/`78.4%` loco) | `0.780` / `0.840` / `0.781` | `0.678` / `0.717` / `0.584` | `0.622` / `0.605` (nom) | `13.94°` / `14.92°` / `15.78°` | `2.0%` (`2.8%`) nom / `5.8%` (`7.8%`) slope | — |
| `v4_mouth_v1/universal_duckmotion_v4_pi_fast.onnx` (Filtered / Raw) | `521 KiB` | `124-D -> 15-D` | `100.0%` (`72/72`) | `0.112` / `0.112` (RIP) | `0.072` / `0.069` | `0.000` / `0.147` | `6.83°` (`8.19°` / `3.53°`) | `2.0%` (`2.8%`) | `23 µs` (`41.1 kHz` Python) |
| `v5_expressive/universal_duckmotion_v5_expressive.onnx` (Filtered / Raw) | `5.03 MiB` | `126-D -> 15-D` | `100.0%` (`72/72`) | `0.063` / `0.067` (RIP) | `0.021` / `0.023` | `0.000` / `0.142` | `7.73°` (`9.30°` / `3.91°`) | `0.3%` (`0.4%`) | `240 µs` (`4.1 kHz` Python) |
| `v3_5k/universal_duckmotion_v3_5k.onnx` | `5.01 MiB` | `120-D -> 14-D` | `84/85` legacy 14-DOF | — | — | — | `4.57°` legacy | — | — |

- **Standard 72-Rollout `microduck-bench --motion-audit` (`v7_pi_fast/v7_honest_motion_audit.json`):** **`Honest Gate = PASS` (`true`)**, `100.0%` (`72/72`) survival, `0.802 [0.764, 0.836]` loco net disp, `1.413×` foot lift, `0.622` loco swing F1 (`0.657` overall), `0.082 m` drift, `0.023 m/s` loco stance slip (`0.015 m/s` overall), `14.52°` overall RMSE (`20.13°` loco / `8.92°` expr), `Running-in-Place = False`. Trained across a 4-stage warm-start curriculum (`v7_r5 -> v7_r6 -> v7_r9 -> v7_r16_unified`, `~2,782` cumulative PPO iters; final `500`-iter stage + `2,500`-step DAgger distillation). Known kinematic trade-offs: anticipatory clearance yields `17.4°–20.1°` locomotion RMSE and `29.9°` mean (`179.4°` max) IMU-only yaw error on rapid spin clips. Under the compute- and init-matched History-1 ablation (`v7_ablation_stateless_h1.onnx`), History-5 raises Full-DR locomotion survival **`+17.6%`** flat (`80.4% -> 98.0%`) and **`+11.8%`** sloped (`78.4% -> 90.2%`).
- **Visuomotor Soccer v4 (`visuomotor_v4/headcam_act_soccer_policy_v4.onnx`, `3.44 MiB`):** Pixel-only `64×64` RGB + 36-D proprioception DAgger + ACT policy achieving `100%` survival (`20/20`), `100%` ball contact, `0.862 m` forward travel, and `75%` goals on 20 held-out test seeds (`0%` goals when blinded; `32.0 cm` lateral steering separation).

<p align="center">
  <img src="media/v4_vs_v7_breakthrough_strip.png" alt="Side-by-side 50 Hz MuJoCo comparison of v4 stateless vs v7 330-D History-5 across locomotion and bow clips" width="760" />
</p>

### Which Model Should You Use?
- **Recommended default for RK3566, Raspberry Pi CM4/CM5, and MuJoCo (`mouth-v1`, 15-DOF):** Use `v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx` (`819 KiB`, `330-D` 5-tick history + 2-D contact targets, `11.56 µs` C++20 / `15.1 µs` Python, **`Honest Gate = PASS`** with `0.622` loco swing F1, `100%` survival across all 78 held-out clips, `98.6%` flat DR / `91.7%` sloped DR survival, `0.903` net locomotion displacement, and `2.2%` XL330 torque envelope violations).
- **Stationary expressive-only / minimal memory footprint (`521 KiB`):** `v4_mouth_v1/universal_duckmotion_v4_pi_fast.onnx`.
- **Older 14-DOF Microduck without an actuated beak:** `v3_5k/universal_duckmotion_v3_5k.onnx`.

---

## Quick Start (Python)

Install the runtime from the [GitHub repository](https://github.com/eric-rolph/microduck-robot-brain):

```bash
git clone https://github.com/eric-rolph/microduck-robot-brain.git
cd microduck-robot-brain
pip install -e .
```

Load the `819 KiB` `v7_pi_fast` policy and held-out motion bank directly from Hugging Face and step at 50 Hz:

```python
import numpy as np
from huggingface_hub import hf_hub_download

from microduck_brain.universal_duckmotion_player import MotionBankIndex, UniversalDuckMotionPlayer
from microduck_brain.prompt_to_duck import plan_choreography_from_prompt

repo = "SilentMrE/microduck-universal-duckmotion"
onnx_path = hf_hub_download(repo, "v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx")
bank_path = hf_hub_download(repo, "v7_pi_fast/universal_mocap_5k_held_out_v7_filtered.npz")

player = UniversalDuckMotionPlayer(onnx_path)
bank = MotionBankIndex(bank_path)

# Chain multiple unseen clips from a text prompt (or pick any clip via bank.get_clip(0))
plan = plan_choreography_from_prompt(
    "bow politely, dance salsa, perform spin karate, then sprint forward",
    bank=bank,
)
player.start(plan.trajectory)

done, target_q15, action_15 = player.step(
    gyro=np.zeros(3, dtype=np.float32),
    grav=np.array([0.0, 0.0, -1.0], dtype=np.float32),
    qpos=player.default_pose[:15],
    prev_qvel=np.zeros(15, dtype=np.float32),
)
print(f"50 Hz target ready (done={done}, dof={len(target_q15)}, frames={plan.trajectory.num_frames})")
```

## Simulation & Interactive Studio Views

Run the local **Microduck Interactive Studio** (`microduck-sandbox --port 8767`) to test policies across built-in and custom `.obj` MuJoCo arenas with a live Sim2Real perturbation twin, Pollen-compatible audio-synced emotions, 3-channel 50 Hz oscilloscope, 15-DOF XL330 diagnostics, Bayesian 2D occupancy map with click-to-navigate A*, an optional AI Human Scene Partner, and 50 Hz CSV/JSON export. For physical hardware deployment on factory Rockchip RK3566 or custom Raspberry Pi CM4/CM5 boards, calibrate IMU bias and joint trims with `microduck-calibrate --live`, verify C++20/ONNX golden vectors with `./build/robotd --verify-golden`, and deploy via `./scripts/deploy_to_rk3566.sh` or `./scripts/deploy_to_cm4.sh`.

<p align="center">
  <img src="media/interactive_studio_lab.png" alt="Microduck Interactive Studio Research Lab with 50 Hz oscilloscope, 15-DOF XL330 bars, Bayesian 2D spatial map, and Eye Cam detections" width="760" />
</p>

<p align="center">
  <img src="media/living_cognitive_strip.png" alt="Voice missions, Eye Cam view, active policy switching, and ball interaction" width="760" />
</p>

<p align="center">
  <img src="media/duckmotion_story_pip_strip.png" alt="Side-by-side human mocap reference and 50 Hz Microduck tracking" width="760" />
</p>

<p align="center">
  <img src="media/red_ball_physics_strip.png" alt="Continuous skill chaining with bow, somersaults, and unscripted ball physics" width="760" />
</p>

## Observation & Action Contracts

| Version | Obs Dim | Act Dim | Layout |
| :--- | :---: | :---: | :--- |
| `v3_5k` | `120-D` | `14-D` | `[gyro(3), grav(3), qpos_rel(14), qvel(14), last_act(14), lookahead_q(56), grav_ref(6), root_vel_ref(6), foot_z_ref(4)]` |
| `v4_mouth_v1` / `v4_pi_fast` | `124-D` | `15-D` | Adds actuated beak (`mouth`) joint position, velocity, last action, and mouth command target for Dec 2026 `mouth-v1` CAD |
| `v5_expressive` | `126-D` | `15-D` | Appends 2-D binary `foot_contact_ref` targets for swing-foot clearance |
| `v7_pi_fast` (Shipped) | `330-D` | `15-D` | 5-tick proprioception history (`5 × 51-D`) + `75-D` dual-horizon mocap & contact lookahead |

## Attribution & Licenses

| Asset | Source | License / Notes |
| :--- | :--- | :--- |
| Microduck / Open Duck Mini `mouth-v1` CAD & `robotd` | [Pollen Robotics](https://github.com/pollen-robotics/Open_Duck_Mini) | Apache-2.0 |
| Bandai-Namco Motion Dataset 1 & 2 | Bandai Namco Research | Research / Non-Commercial attribution |
| Ubisoft LAFAN1 | Ubisoft La Forge | Creative Commons Attribution |
| `exptech/g1-moves` | ExpTech / Hugging Face | Open mocap benchmark dataset |
| Duck Brain v2 & Universal DuckMotion code/weights | [Eric Rolph](https://github.com/eric-rolph/microduck-robot-brain) | Apache-2.0 |
