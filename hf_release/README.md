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

Pretrained ONNX motion-tracking policies and held-out evaluation banks for the **Pollen Robotics Microduck biped** (Dec 2026 `15-DOF mouth-v1` with actuated beak and `14-DOF` legacy). A single `521 KiB`–`5.03 MiB` policy tracks unseen `.bvh` files, human `.mp4` videos, and multi-clip sequences at 50 Hz on BAM M6 actuator physics without per-clip RL retraining.

- **Interactive Showcase & Benchmark Explorer:** https://huggingface.co/spaces/SilentMrE/microduck-universal-duckmotion-showcase
- **Interactive 3D Browser Twin:** https://silentmre-microduck-universal-duckmotion-showcase.static.hf.space/twin.html
- **Source Code, Duck Brain v2 & Local Sandbox:** https://github.com/eric-rolph/microduck-robot-brain
- **Gradio Space Template (Duplicate to Run):** https://huggingface.co/spaces/SilentMrE/microduck-duckmotion-live

<p align="center">
  <img src="media/microduck_hero.gif" alt="Microduck 50 Hz MuJoCo voice missions, mocap retargeting, and unscripted ball physics" width="760" />
</p>

## Included ONNX Models

All policies were trained across **Bandai-Namco Motion Dataset 1 & 2**, **Ubisoft LAFAN1**, and **`exptech/g1-moves`** (`4,859` training clips across 41 categories) and evaluated on `85` strictly unseen clips (`0%` source-file overlap) under 50 Hz BAM M6 dynamics:

| Model File | Size | Obs -> Act | Target Hardware | Unseen Zero-Shot | Push Stress (`0.25 m/s` + `±1°` Backlash) | 1-Thread CPU (`p50`) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| **`v4_mouth_v1/universal_duckmotion_v4_pi_fast.onnx`** | **`521 KiB`** | `124-D -> 15-D` | Raspberry Pi CM4 (`mouth-v1` + backlash + push DR) | `85/85` (`100.0%`), `5.74°` RMSE (`2.84°` beak) | `85/85` (`100.0%`), `5.87°` RMSE | `0.023 ms` (`41,099 Hz`) |
| `v4_mouth_v1/universal_duckmotion_v4_mouth_v1.onnx` | `5.03 MiB` | `124-D -> 15-D` | `mouth-v1` teacher (`1024-768-512`) | `85/85` (`100.0%`), `5.70°` RMSE (`2.82°` beak) | `84/85` (`98.8%`), `5.90°` RMSE | `0.238 ms` (`4,223 Hz`) |
| `v5_expressive/universal_duckmotion_v5_expressive.onnx` | `5.03 MiB` | `126-D -> 15-D` | `mouth-v1` + explicit 2-D foot-contact targets | `27/27` (`100.0%`) dynamic unseen (`3.12°` beak) | `76–118 mm` peak unseen foot lifts | `0.24 ms` (`~4,100 Hz`) |
| `v3_5k/universal_duckmotion_v3_5k.onnx` | `5.01 MiB` | `120-D -> 14-D` | Legacy 14-DOF Microduck (no beak actuator) | `84/85` (`98.8%`), `4.57°` RMSE | — | — |

### Per-Dataset Breakdown (`v4_pi_fast`, `0.25 m/s` push + `±1°` backlash)
- **Bandai-Namco Motion Dataset 1 & 2:** `36 / 36` (`100.0%`), `4.87°` RMSE
- **`exptech/g1-moves`:** `17 / 17` (`100.0%`), `5.57°` RMSE
- **Ubisoft LAFAN1:** `32 / 32` (`100.0%`), `7.16°` RMSE

### Which Model Should You Use?
- **Deploying on Raspberry Pi CM4 (`mouth-v1`, 15-DOF):** Start with `v4_mouth_v1/universal_duckmotion_v4_pi_fast.onnx` (`521 KiB`, `0.023 ms` p50 single-thread latency, `100%` completion under `±1°` backlash and `0.25 m/s` push disturbances).
- **Higher swing-foot clearance on dynamic kicks/hops (`mouth-v1`, 15-DOF):** Use `v5_expressive/universal_duckmotion_v5_expressive.onnx` (`126-D` input with binary foot-contact targets).
- **Older 14-DOF Microduck without an actuated beak:** Use `v3_5k/universal_duckmotion_v3_5k.onnx`.

---

## Quick Start (Python)

Install the runtime from the [GitHub repository](https://github.com/eric-rolph/microduck-robot-brain):

```bash
git clone https://github.com/eric-rolph/microduck-robot-brain.git
cd microduck-robot-brain
pip install -e .
```

Load the `521 KiB` policy and held-out motion bank directly from Hugging Face and step at 50 Hz:

```python
import numpy as np
from huggingface_hub import hf_hub_download

from microduck_brain.universal_duckmotion_player import MotionBankIndex, UniversalDuckMotionPlayer
from microduck_brain.prompt_to_duck import plan_choreography_from_prompt

repo = "SilentMrE/microduck-universal-duckmotion"
onnx_path = hf_hub_download(repo, "v4_mouth_v1/universal_duckmotion_v4_pi_fast.onnx")
bank_path = hf_hub_download(repo, "v3_5k/universal_mocap_5k_held_out.npz")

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
| `v7_pi_fast` (Colab pipeline) | `330-D` | `15-D` | 5-tick proprioception history (`5 × 51-D`) + `75-D` dual-horizon mocap & contact lookahead |

## Attribution & Licenses

| Asset | Source | License / Notes |
| :--- | :--- | :--- |
| Microduck / Open Duck Mini `mouth-v1` CAD & `robotd` | [Pollen Robotics](https://github.com/pollen-robotics/Open_Duck_Mini) | Apache-2.0 |
| Bandai-Namco Motion Dataset 1 & 2 | Bandai Namco Research | Research / Non-Commercial attribution |
| Ubisoft LAFAN1 | Ubisoft La Forge | Creative Commons Attribution |
| `exptech/g1-moves` | ExpTech / Hugging Face | Open mocap benchmark dataset |
| Duck Brain v2 & Universal DuckMotion code/weights | [Eric Rolph](https://github.com/eric-rolph/microduck-robot-brain) | Apache-2.0 |
