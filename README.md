# Microduck Robot Brain & Universal DuckMotion

An open-source brain for the Pollen Robotics Microduck, a small two-legged robot. It follows spoken commands, maps a room, copies human movement and kicks a ball.

[![CI](https://github.com/eric-rolph/microduck-robot-brain/actions/workflows/ci.yml/badge.svg)](https://github.com/eric-rolph/microduck-robot-brain/actions/workflows/ci.yml)
[![HF Models](https://img.shields.io/badge/🤗%20Models-Universal%20DuckMotion-2563EB)](https://huggingface.co/eric-rolph/microduck-universal-duckmotion)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![C++20](https://img.shields.io/badge/C%2B%2B-20-00599C?logo=cplusplus&logoColor=white)](CMakeLists.txt)
[![License: Apache-2.0](https://img.shields.io/badge/license-Apache--2.0-34d399)](LICENSE)

> [!IMPORTANT]
> **Simulation only so far.** Every policy, camera model and timing result here comes from the MuJoCo physics simulator on desktop computers. Nothing has been tested on a physical Microduck yet, and speed on the robot's own processor is unmeasured. That work waits for the robot to be delivered. If you already have one, start with [these precautions](#before-you-use-a-real-microduck).

<p align="center">
  <img src="docs/assets/microduck_hero.gif" alt="Simulated Microduck walking in a workshop, bowing, and kicking a red ball into a tower of blocks" width="760" />
</p>

<p align="center">
  <a href="https://huggingface.co/spaces/eric-rolph/microduck-universal-duckmotion-showcase"><strong>Watch the showcase</strong></a> &middot;
  <a href="https://eric-rolph-microduck-universal-duckmotion-showcase.static.hf.space/twin.html"><strong>Try the duck in your browser</strong></a> &middot;
  <a href="#quick-start"><strong>Run the simulator</strong></a> &middot;
  <a href="https://huggingface.co/eric-rolph/microduck-universal-duckmotion"><strong>Download the models</strong></a>
</p>

The browser version shows joint movement without full physics. The local simulator has the physics.

## What's inside

| Part | What it does |
| :--- | :--- |
| **Duck Brain v2** | Turns speech into missions, avoids obstacles, maps the room, plans a path, shows emotions and picks which movement policy to run |
| **Universal DuckMotion v7** | Copies human movement from motion-capture clips, new `.bvh` files or `.mp4` videos, using one small neural network (about 820 KiB) |
| **Interactive Studio** | A local simulator with 6 arenas, your own `.obj` worlds, a virtual human partner, adjustable hardware faults, live graphs and CSV or JSON export |
| **Ball and camera models** | A soccer policy that steers from the head camera, and a detector for six kinds of object |
| **`robotd` in C++20** | Runs the movement policies 50 times a second for robot boards. Its direct servo connection for Raspberry Pi is [still waiting for real hardware](docs/physical_robot_setup.md#safety-guardrails) |
| **Day-1 hardware kit** | Rehearses and stages the first tests on a real robot |

It targets the December 2026 Microduck with 15 joints and a moving beak (`mouth-v1`), and the older 14-joint version. Supported boards are the factory Rockchip RK3566 and custom Raspberry Pi CM4 or CM5 builds.

## Quick start

You need Python 3.11 or later.

**1. Install.** This includes the simulator, PyTorch and the test tools.

```bash
git clone https://github.com/eric-rolph/microduck-robot-brain.git
cd microduck-robot-brain
pip install -e ".[dev]"
```

The smaller `pip install -e .` is meant for the robot and leaves out PyTorch. For now it also needs `pip install "mujoco>=3.0.0,<4.0.0" onnx`, because the package loads both when it starts.

**2. Open the Interactive Studio.** Start it, then go to `http://127.0.0.1:8767`.

```bash
microduck-sandbox --port 8767
```

<p align="center">
  <img src="docs/assets/interactive_studio_human_soccer.png" alt="Interactive Studio showing the duck, a virtual human and a ball on a soccer pitch, with the head camera view, room map and event log" width="760" />
</p>

**3. Try your own movement.** This writes a report on how well the simulated duck copied the clip.

```bash
microduck-video2duck path/to/motion.bvh --output-dir runs/bvh_eval
microduck-video2duck path/to/dance.mp4 --output-dir runs/video_eval
```

### Use a motion policy in Python

The model and test clips download from Hugging Face.

```python
import numpy as np
from huggingface_hub import hf_hub_download
from microduck_brain.universal_duckmotion_player import MotionBankIndex, UniversalDuckMotionPlayer

repo = "eric-rolph/microduck-universal-duckmotion"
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

### Build and check `robotd`

You need CMake 3.20 or later and a C++20 compiler. The last command checks that the C++ program gives the same answers as Python for 10 policies.

```bash
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --parallel
ctest --test-dir build --output-on-failure
./build/robotd --verify-golden tests/golden_vectors/microduck_golden_vectors.json --require-onnx
```

## Results in simulation

| Test | Result |
| :--- | :--- |
| Stay upright while copying 51 held-out motion clips | **98.0%** of 153 runs (`v7_r16_unified`, no servo speed limit) |
| Kick the ball over the goal line using the head camera | **83.3%** (25 of 30). The teacher policy, which is told where the ball is, scored 73.3% |
| Same kick with changed floors, lighting, camera angle and ball color | **70.0%** on average, but only 40% in dark or very bright light |
| Find six kinds of object in simulated camera images | **0.935** mAP50, a 0–1 detection score. No real camera images yet |
| Pollen's five simulated Arena events | Beat the reference policy in all five |

[Benchmarks](docs/BENCHMARKS.md) has the full tables, test conditions, failures and commands to repeat them.

### Which motion policy to use

There are two, because no single v7 version passes both the walking test and the strict servo speed test.

- **r16**, the main one, is `v7_r16_unified`. Its file is `universal_duckmotion_v7_pi_fast.onnx`.
- **r39**, the servo-friendly one, is `v7_r39_slew_safe`. Its file is `universal_duckmotion_v7_r39_slew_safe.onnx`.

Both are in the `v7_pi_fast/` folder on Hugging Face.

| | r16 | r39 |
| :--- | :---: | :---: |
| Walks instead of shuffling on the spot | **Yes** | No |
| Upright with no servo speed limit | 98.6% | 100.0% |
| Upright at the 0.24 rad/tick servo limit, all clips | 61.1% | **98.6%** |
| Upright at that limit, walking clips only | 37.8% | **97.8%** |
| Upright at that limit on ±5° slopes | 20.8% | **84.7%** |
| Average joint error when walking | 21.41° | 17.07° |

Each figure covers 72 runs of 24 clips, or the walking runs among them.

## See it move

**Missions.** The duck explores, answers a voice, somersaults when there is room, and goes back to knock over the tower.

<p align="center">
  <img src="docs/assets/living_cognitive_strip.png" alt="Four simulated scenes: the duck beside a ball and block tower, standing near the ball, mid-somersault, and next to the fallen tower" width="760" />
</p>

**Copying people.** The small window shows the human movement that the duck is following.

<p align="center">
  <img src="docs/assets/duckmotion_story_pip_strip.png" alt="Simulated duck copying a shy bow, a disappointed bow and an excited walk from a small motion-capture figure in the corner" width="760" />
</p>

## How Duck Brain works

A language model inside the 50 Hz balance loop would add delays the robot can't afford. Duck Brain handles speech once, at the start, and keeps balance and movement in a separate fast loop.

```mermaid
flowchart TD
    U["Microphone or typed command"] --> T1
    T1["1. Understand the request<br/>speech to a mission"] --> T2
    T2["2. Track the world<br/>10–20 Hz<br/>camera, distance, map"] --> T3
    T3["3. Choose what to do<br/>10–20 Hz<br/>check space, pick a policy"] --> T4
    T4["4. Move and balance<br/>50 Hz<br/>limit servo speed and tilt"]
    T2 -.-> DASH["Web cockpit<br/>live view and E-STOP"]
    DASH -.-> T1
```

It needs 1.15 m of clear space before a somersault, and it stops to recover its balance if it tilts more than 25°. It ignores the microphone while the robot is speaking, so it doesn't answer itself. The [benchmarks page](docs/BENCHMARKS.md#how-the-policies-fit-together) names the policies behind each step.

## Before you use a real Microduck

> [!CAUTION]
> The robot can fall or damage its servos. Never start with free walking. Rehearse in simulation, then follow the [Day-1 checklist](docs/DAY1_HARDWARE_BRINGUP.md) in order, with a harness first and a tether and soft mat for the first motion-copying walk.

Run the rehearsal now. It needs no robot.

```bash
python scripts/day1_bringup_cli.py --sim-hil --all-stages --confirm-tether-and-mat
```

On the robot, the checklist goes through these steps, one at a time:

1. **Install and check** the software on the robot's board.
2. **Measure** servo response, gear play, battery sag and sensor bias while the robot hangs in a harness.
3. **Climb five stages:** bench hang, standing, slow walk, standing gestures, then a tethered walk on a soft mat.
4. **Retrain the detector** on 200–500 real camera pictures before the robot chases anything it sees.

> [!WARNING]
> **Choose the policy before the tethered walk (stage 4).** The bring-up tool loads r16 by default and limits servos to 0.22 rad/tick. In simulation at 0.24, a slightly looser limit, r16 stayed upright in only 37.8% of walking runs, against 97.8% for r39.

To use r39, add this to the stage 3 and stage 4 commands:

```bash
--v7-onnx models/universal_duckmotion/v7_pi_fast/universal_duckmotion_v7_r39_slew_safe.onnx
```

r39 shuffles more than it walks. [The table above](#which-motion-policy-to-use) compares the two.

## Find the right guide

| I want to | Read |
| :--- | :--- |
| See every result and repeat it | [Benchmarks](docs/BENCHMARKS.md) |
| Bring up a real robot for the first time | [Day-1 hardware checklist](docs/DAY1_HARDWARE_BRINGUP.md) and [unboxing checklist](docs/day1_bringup_checklist.md) |
| Set up the factory RK3566 board | [RK3566 deployment](docs/rk3566_pollen_deployment.md) |
| Set up a Raspberry Pi, or look up safety limits and voice commands | [Physical robot setup](docs/physical_robot_setup.md) |
| Use it for research or teaching | [Research lab guide](docs/research_lab_guide.md) |

<details>
<summary>Repository layout</summary>

| Folder | What it holds |
| :--- | :--- |
| `microduck_brain/` | Python runtime, simulated robot, training environments, metrics and Studio |
| `duckmotion_factory/` | Motion clip conversion, video-to-duck and training tasks |
| `include/`, `src/`, `CMakeLists.txt` | C++20 `robotd` and its safety controller |
| `models/` | Trained policies, detectors and benchmark results |
| `scripts/` | Hardware kit, benchmarks and deployment |
| `docs/` | Guides and pictures |
| `hf_release/`, `hf_space_showcase/` | Hugging Face model page, showcase and browser duck |
| `tests/` | 220+ tests |

</details>

To run the tests: `python -m pytest -p no:xonsh tests/ -q`

## Attribution & License

| What | License |
| :--- | :--- |
| Source code | **Apache-2.0** |
| Universal DuckMotion weights, trained on Bandai-Namco motion capture | **CC BY-NC 4.0**, for non-commercial research |
| Head-camera detector, trained with Ultralytics YOLO11n | **AGPL-3.0** terms apply. See [NOTICE](NOTICE) before commercial use |
| Ubisoft LAFAN1 motion capture (CC BY-NC-ND 4.0) | Not included in the public `.npz` files. `scripts/fetch_and_retarget_lafan1.py` rebuilds it on your computer |

[NOTICE](NOTICE) lists every third-party source. To cite this project, use [CITATION.cff](CITATION.cff).
