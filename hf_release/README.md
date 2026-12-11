---
license: apache-2.0
tags:
  - robotics
  - reinforcement-learning
  - mujoco
  - microduck
  - pollen-robotics
  - motion-tracking
  - zero-shot
  - onnx
library_name: onnxruntime
---

# Microduck Universal DuckMotion (`v3_5k`, `v4_mouth_v1`, `v4_pi_fast`, & `v5_expressive`)

**Single compact ONNX policies (`521 KiB` – `5.03 MiB`) that execute 5,102 human mocap motions — AND arbitrary unseen `.bvh` files or raw online human videos zero-shot — on Pollen Robotics' Microduck under real 50 Hz BAM M6 MuJoCo torque physics (including Dec 2026 `15-DOF mouth-v1`, anti-damping foot-contact phase targets, `±1°` serial servo backlash, metal-gear current limits, battery voltage sag, and external push perturbations).**

## Key Benchmarks (Real 50 Hz BAM M6 MuJoCo Physics)

| Model | Size | Obs → Act | Hardware Profile | Unseen Zero-Shot Completion | Push Stress / Amplitude Fidelity | 1-Thread CPU (`p50` / `p99`) |
| :--- | :---: | :---: | :--- | :---: | :---: | :---: |
| `v3_5k/universal_duckmotion_v3_5k.onnx` | `5.01 MiB` | `120-D → 14-D` | 14-DOF BAM M6 (`4,859` clips) | `84/85` (`98.8%`, `4.57°`) · `40/40` (`3.96°` v1 bench) | — | — |
| **`v4_mouth_v1/universal_duckmotion_v4_mouth_v1.onnx`** | `5.03 MiB` | **`124-D → 15-D`** | **Dec 2026 `mouth-v1` + `±1°` backlash + metal-gear + voltage sag + push DR** | **`85/85` (`100.0%`)**, `5.70°` RMSE (`2.82°` beak) | **`84/85` (`98.8%`)**, `5.90°` RMSE | `0.238 ms` / `0.274 ms` (`4,223 Hz`) |
| **`v4_mouth_v1/universal_duckmotion_v4_pi_fast.onnx`** | **`521 KiB`** | **`124-D → 15-D`** | **Distilled `256→256→128` Raspberry Pi Student (10× smaller & faster!)** | **`85/85` (`100.0%`)**, `5.74°` RMSE (`2.84°` beak) | **`85/85` (`100.0%`)**, **`5.87°` RMSE** | **`0.023 ms` / `0.040 ms` (`41,099 Hz`)** |
| **`v5_expressive/universal_duckmotion_v5_expressive.onnx`** | `5.03 MiB` | **`126-D → 15-D`** | **Anti-Damping Dec 2026 `mouth-v1` + Explicit 2-D Foot-Contact Phase Targets (`95 mm` clearance cap, `9.5 Hz` cutoff)** | **`27/27` (`100.0%`)** high-energy unseen bank (`3.12°` beak RMSE) | **`78–118 mm` dynamic lift** (`0.78–0.94×` showcase fidelity, **`0.79 m`** forward sprint, **`8.7 / 10`** Pixar RSI Showcase) | `0.24 ms` (`~4,100 Hz`) |

### Per-Dataset Strictly Unseen Zero-Shot (`0%` Source-File Overlap)
- **`v5_expressive.onnx` (`5.03 MiB`, Anti-Damping Expressive Character Control):**
  - Warm-started from `v4_mouth_v1` (`124-D -> 126-D`) with explicit binary `foot_contact_ref` targets, unlocked `95 mm` foot-lift retargeting, and `9.5 Hz` accent fidelity.
  - **`27 / 27` (`100.0%`)** strictly unseen high-energy held-out clips (`3.12°` beak RMSE), powering our **11-round Pixar Character Showcase RSI Loop (`3.5 / 10 -> 8.7 / 10`, `9 / 9` immutable quantitative checks PASS, `0` falls)**.
- **`v4_pi_fast.onnx` (`521 KiB`, `±1°` Backlash + `0.25 m/s` Mid-Motion Shove):**
  - Bandai-Namco: **`36 / 36` (`100.0%`)**, `4.87°` RMSE
  - `exptech/g1-moves`: **`17 / 17` (`100.0%`)**, `5.57°` RMSE
  - Ubisoft LAFAN1: **`32 / 32` (`100.0%`)**, `7.16°` RMSE
- **Video-to-Duck (Raw Online Human Videos → 3D Pose → Microduck Zero-Shot):**
  - Solo Dance (`musepose_dance.mp4`): **`100.0%` completion, `0` falls** (`8.27°` RMSE)
  - Roger Federer Tennis (`gvhmr_tennis.mp4`): **`100.0%` completion, `0` falls** (`6.52°` RMSE)

## Quick Start

```python
from microduck_brain.universal_duckmotion_player import UniversalDuckMotionPlayer
from microduck_brain.prompt_to_duck import plan_choreography_from_prompt

# Auto-detects 14-DOF (v3), 15-DOF mouth-v1 (v4 / v4_pi_fast), or 126-D contact-targeted v5_expressive!
player = UniversalDuckMotionPlayer("v5_expressive/universal_duckmotion_v5_expressive.onnx")
plan = plan_choreography_from_prompt("bow politely, dance salsa, perform spin karate, then sprint forward")
player.start(plan.trajectory)
```

Full codebase, Arena 5/5 Grand Slam policies, Video-to-Duck, Prompt-to-Duck, and C++20 real-time daemon:
https://github.com/eric-rolph/microduck-robot-brain
