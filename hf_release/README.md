---
license: apache-2.0
tags:
  - robotics
  - reinforcement-learning
  - mujoco
  - microduck
  - open-duck-mini
  - pollen-robotics
  - motion-tracking
  - zero-shot
  - onnx
  - autonomous-agents
library_name: onnxruntime
---

# Microduck — Duck Brain v2 & Universal DuckMotion (`v3_5k`, `v4_mouth_v1`, `v4_pi_fast`, `v5_expressive`)

<p align="center">
  <img src="media/microduck_hero.gif" alt="Microduck Living Cognitive Brain v2 and Universal DuckMotion showcase" width="760" />
</p>

**[Interactive Showcase & Benchmark Explorer (HF Space)](https://huggingface.co/spaces/SilentMrE/microduck-universal-duckmotion-showcase)** · **[Full Codebase & Duck Brain v2 (GitHub)](https://github.com/eric-rolph/microduck-robot-brain)**

Compact **50 Hz ONNX neural policies (`521 KiB` – `5.03 MiB`)** and a closed-loop **Autonomous Cognitive Brain (`Duck Brain v2`)** for Pollen Robotics' **Dec 2026 15-DOF `mouth-v1` Microduck / Open Duck Mini** biped. Every benchmark and showcase video runs under real 50 Hz BAM M6 MuJoCo torque physics (`±1°` serial servo backlash, metal-gear limits, battery voltage sag, and push perturbations) with zero scripted physics cheats.

---

## Flagship Highlights

### 1. Living Cognitive Microduck & Duck Brain v2 (`8.8 / 10` Director Critic PASS · `10 / 10` Immutable Gate)
<p align="center">
  <img src="media/living_cognitive_strip.png" alt="Living Cognitive Microduck with live Eye Cam, Policy HUD, somersault, and tower smash" width="760" />
</p>

- **Real-Time Multi-Policy Switching (`50 Hz`):** Seamlessly blends between `Locomotion RL` (`velocity_mouth_v1`), `Somersault RL` (`roulade_mouth_v1`), `DuckMotion Bow` (`universal_duckmotion_v4_mouth_v1`), and `Ball Kick RL` (`ball_kick_left_mouth_v1`), surfaced in a live color-coded Policy HUD.
- **Spatial Precondition Guard & `SpatialObjectMemory`:** Checks 2D obstacle ray-clearance (`1.15 m` threshold) and 3-sector `8×8` ToF depth clearance before acrobatics—automatically inserting `REPOSITION_OPEN_SPACE` into clear floor—while maintaining egocentric short-term object memory rotated via IMU gyro yaw odometry.
- **Live Voice, Autonomous Showmanship & Closed-Loop Retry:** Async non-blocking `faster-whisper` ASR with speaker echo-suppression, warm Kokoro-82M human interaction + procedural BD-1/WALL-E vocalizations, self-initiated bow after sticking a somersault, and closed-loop strike verification that retries on a miss instead of faking celebration.

### 2. Story-Driven DuckMotion Performance & Pixar Expressive Showcase (`v4` & `v5_expressive`)
<p align="center">
  <img src="media/pixar_showcase_split.png" alt="Universal DuckMotion Human-to-Duck split screen" width="760" />
</p>

- **Story-Driven DuckMotion PiP:** Chains 5 emotionally coherent Bandai-Namco mocap moods (`Shy Hesitation 2.87°`, `Disappointed 4.22°`, `Excited Charge 12.76°`, `Proud Strut 9.42°`, `Bow 3.56°`) mirrored frame-for-frame in a frosted-glass human mocap PiP with 15 cosine-blended transitions and `5/6` wooden blocks smashed (`0` falls).
- **11-Round Pixar Character Showcase RSI Loop (`v5_expressive`):** Climbed monotonically from `3.5 / 10` → **`8.7 / 10`** (`9 / 9` immutable quantitative checks PASS, `0` falls, `0.68–0.88×` R11 dynamic foot-lift fidelity, `0.79 m` forward sprint).

---

## Universal DuckMotion Benchmarks (Real 50 Hz BAM M6 MuJoCo Physics)

| Model | Size | Obs → Act | Hardware Profile | Strictly Unseen Zero-Shot | Push Stress / Dynamic Lift | 1-Thread CPU (`p50` / `p99`) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| `v3_5k/universal_duckmotion_v3_5k.onnx` | `5.01 MiB` | `120-D → 14-D` | 14-DOF BAM M6 (`4,859` train clips) | `84/85` (`98.8%`, `4.57°`) | — | — |
| **`v4_mouth_v1/universal_duckmotion_v4_mouth_v1.onnx`** | `5.03 MiB` | **`124-D → 15-D`** | **Dec 2026 `mouth-v1` + `±1°` backlash + sag + push DR** | **`85/85` (`100.0%`)**, `5.70°` RMSE (`2.82°` beak) | **`84/85` (`98.8%`)**, `5.90°` RMSE | `0.238 ms` / `0.274 ms` (`4,223 Hz`) |
| **`v4_mouth_v1/universal_duckmotion_v4_pi_fast.onnx`** | **`521 KiB`** | **`124-D → 15-D`** | **Distilled `256→256→128` Raspberry Pi Student (10× smaller!)** | **`85/85` (`100.0%`)**, `5.74°` RMSE (`2.84°` beak) | **`85/85` (`100.0%`)**, **`5.87°` RMSE** | **`0.023 ms` / `0.040 ms` (`41,099 Hz`)** |
| **`v5_expressive/universal_duckmotion_v5_expressive.onnx`** | `5.03 MiB` | **`126-D → 15-D`** | **Anti-Damping `mouth-v1` + 2-D `foot_contact_ref` (`95 mm` cap)** | **`27/27` (`100.0%`)** high-energy unseen bank (`3.12°` beak) | **`0.68–0.88×` R11 lift** (`76–118 mm` top clips, `0.79 m` sprint) | `0.24 ms` (`~4,100 Hz`) |

### Per-Dataset Unseen Zero-Shot (`0%` Source-File Overlap — `v4_pi_fast` under `±1°` Backlash + `0.25 m/s` Shove)
- **Bandai-Namco Motion Dataset 1 & 2:** `36 / 36` (`100.0%`), `4.87°` RMSE
- **`exptech/g1-moves`:** `17 / 17` (`100.0%`), `5.57°` RMSE
- **Ubisoft LAFAN1:** `32 / 32` (`100.0%`), `7.16°` RMSE
- **Video-to-Duck Zero-Shot:** Solo Dance (`musepose_dance.mp4`: `100%`, `0` falls, `8.27°` RMSE) & Solo Karate Kata (`karate_kata_solo.mp4`: `99.53%` pose tracking across `451` frames).

---

## Verified Quick Start (Copy-Paste Ready)

```python
from huggingface_hub import hf_hub_download
import numpy as np

from microduck_brain.universal_duckmotion_player import MotionBankIndex, UniversalDuckMotionPlayer
from microduck_brain.prompt_to_duck import plan_choreography_from_prompt

# 1. Download the 521 KiB Raspberry-Pi-Fast 15-DOF policy + unseen motion bank from HF Hub
onnx_path = hf_hub_download(
    "SilentMrE/microduck-universal-duckmotion",
    "v4_mouth_v1/universal_duckmotion_v4_pi_fast.onnx",
)
bank_path = hf_hub_download(
    "SilentMrE/microduck-universal-duckmotion",
    "v3_5k/universal_mocap_5k_held_out.npz",
)

# 2. Plan a continuous multi-skill trajectory and step at 50 Hz
player = UniversalDuckMotionPlayer(onnx_path)
bank = MotionBankIndex(bank_path)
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

## Observation & Action Contracts

| Version | Obs Dim | Act Dim | Layout |
| :--- | :---: | :---: | :--- |
| `v3_5k` | `120-D` | `14-D` | `[gyro(3), grav(3), qpos_rel(14), qvel(14), last_act(14), ref_q(14), ref_qd(14), ref_grav(3), ref_foot_z(2), ref_root_vel(3), future_ref(36)]` |
| `v4_mouth_v1` / `v4_pi_fast` | `124-D` | `15-D` | Adds actuated jaw (`mouth`) joint position, velocity, last action, and mouth command target for Dec 2026 `mouth-v1` CAD |
| `v5_expressive` | `126-D` | `15-D` | Appends explicit 2-D binary `foot_contact_ref` targets for crisp dynamic foot lift and anti-damping expressive motion |

## Datasets, Hardware & License Attribution

| Asset | Source | License / Notes |
| :--- | :--- | :--- |
| Microduck / Open Duck Mini `mouth-v1` CAD & `robotd` | [Pollen Robotics](https://github.com/pollen-robotics/Open_Duck_Mini) | Apache-2.0 |
| Bandai-Namco Motion Dataset 1 & 2 | Bandai Namco Research | Research / Non-Commercial attribution |
| Ubisoft LAFAN1 | Ubisoft La Forge | Creative Commons Attribution |
| `exptech/g1-moves` | ExpTech / Hugging Face | Open mocap benchmark dataset |
| DuckBrain v2 & Universal DuckMotion code/weights | [Eric Rolph](https://github.com/eric-rolph/microduck-robot-brain) | Apache-2.0 |
