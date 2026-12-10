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

# Microduck Universal DuckMotion (`v3_5k` & `v4_mouth_v1`)

**One single `5.01 MiB` ONNX policy that executes 5,102 human mocap motions — AND arbitrary unseen `.bvh` files or raw human videos zero-shot — on Pollen Robotics' Microduck under real 50 Hz BAM M6 MuJoCo torque physics.**

## Key Benchmarks (Real 50 Hz BAM M6 MuJoCo Physics)

| Model | Obs → Act | Capacity | Training Bank | Original 40-Clip Held-Out | 85-Clip 3-Dataset Unseen Zero-Shot |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `universal_duckmotion_v1.onnx` (`2.31 MiB`) | `98-D → 14-D` | `512→512→256` | `438` clips | `40/40` (`100.0%`), `5.01°` RMSE | — |
| `universal_duckmotion_r2_polish.onnx` (`2.31 MiB`) | `98-D → 14-D` | `512→512→256` | `438` clips | `39/40` (`97.5%`), `4.57°` RMSE | — |
| **`universal_duckmotion_v3_5k.onnx`** (`5.01 MiB`) | **`120-D → 14-D`** | **`1024→768→512`** | **`4,859` clips (`500.2 min`)** | **`40/40` (`100.0%`), `3.96°` RMSE** | **`84/85` (`98.82%`), `4.57°` RMSE** |

### Per-Dataset Unseen Zero-Shot Breakdown (`v3_5k`, 0% Source-File Overlap)
- **Bandai-Namco Motion Dataset 1 & 2:** **`36 / 36` (`100.0%`)**, **`3.49°` RMSE**
- **`exptech/g1-moves` (Dance & Spin Karate):** **`17 / 17` (`100.0%`)**, **`4.45°` RMSE**
- **Ubisoft LAFAN1 (AAA Studio Mocap):** **`31 / 32` (`96.88%`)**, **`5.84°` RMSE**
- **Video-to-Duck (Raw Online Human Videos → 3D Pose → Microduck Zero-Shot):**
  - Solo Dance (`musepose_dance.mp4`): **`100.0%` completion, `0` falls** (`8.27°` RMSE)
  - Roger Federer Tennis (`gvhmr_tennis.mp4`): **`100.0%` completion, `0` falls** (`6.52°` RMSE)

## Quick Start

```python
from microduck_brain.universal_duckmotion_player import UniversalDuckMotionPlayer, MotionBankIndex
from microduck_brain.prompt_to_duck import plan_choreography_from_prompt

player = UniversalDuckMotionPlayer("universal_duckmotion_v3_5k.onnx")
plan = plan_choreography_from_prompt("bow politely, dance salsa, perform spin karate, then sprint forward")
player.start(plan.trajectory)
```

Full codebase, Arena Grand Slam policies, Video-to-Duck pipeline, and C++20 real-time daemon:
https://github.com/eric-rolph/microduck-robot-brain
