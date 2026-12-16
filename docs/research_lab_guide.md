# Microduck Research Lab & Coursework Guide

A concise engineering reference for using `microduck-brain` in legged locomotion research, sim-to-real experiments, imitation learning, and graduate robotics coursework (dynamics, control, state estimation, RL, and VLA/BC pipelines).

## 1. Canonical 50 Hz BAM M6 Plant & Verified Gymnasium Suite

All four canonical tasks run on `MicroduckPlant` (`microduck_brain/sim/plant.py`) with exact Dynamixel XL330 M6 Stribeck + quadratic load-dependent friction at 200 Hz physics (`50 Hz` control), coupled 2S LiPo electrical bus voltage sag ($V_{\text{bus}} = V_{\text{oc}} - I_{\text{bus}} R_{\text{int}}$), bidirectional gear backlash hysteresis, configurable transport latency (`0..3` ticks), deterministic `np.random.Generator` seeding, and zero silent fall teleportation.

```python
import gymnasium as gym
import microduck_brain.envs as menvs
from microduck_brain.controllers import OnnxPolicyController, CapturePointBalanceController
from microduck_brain.production_suite import MOUTH_V1_SUITE_PATHS

# Available registered Gymnasium IDs:
# - MicroduckVelocity-v0        (65-D -> 15-D velocity tracking)
# - MicroduckPushRecovery-v0    (65-D -> 15-D impulsive push rejection)
# - MicroduckMotionTrack-v0     (124-D -> 15-D mocap clip tracking)
# - MicroduckSoccer-v0          (71-D -> 15-D red-ball soccer)
env = menvs.LocomotionMetricsWrapper(
    gym.make("MicroduckVelocity-v0", cmd_vel=(0.20, 0.0, 0.0), max_episode_steps=150)
)
ctrl = OnnxPolicyController(MOUTH_V1_SUITE_PATHS["velocity"])

obs, info = env.reset(seed=7)
ctrl.reset(env.unwrapped.plant.default_qpos)
scale = float(env.unwrapped.action_scale)

for _ in range(150):
    u = ctrl.compute_control(env.unwrapped.last_sensor, env.unwrapped.cmd_vel, env.last_state_estimate)
    obs, reward, terminated, truncated, info = env.step(u.raw_action / scale)
    if terminated or truncated:
        break

print(info["locomotion_summary"])  # CoM/ICP margin, Mech/Elec CoT, slip, impact impulse
print("Causal Kinematic EKF ATE (m):", info["ekf_mean_ate_m"])
env.close()
```

## 2. Pluggable Protocols (`LowLevelController`, `StateEstimator`, `HighLevelPlanner`)

Implement any custom MPC, QP, LIPM/Capture-Point controller, PyTorch policy, or state estimator against the typed protocols in `microduck_brain/interfaces.py`:

- **Controllers (`microduck_brain/controllers/baselines.py`):**
  - `OnnxPolicyController`: drop-in wrapper for any `65->15` (`mouth-v1`) or `61->14` ONNX policy.
  - `CapturePointBalanceController`: analytical zero-weight ankle-strategy ICP-PD baseline.
  - `TorchPolicyController`: drop-in wrapper for any PyTorch `nn.Module`.
- **Causal State Estimator (`microduck_brain/estimators/kinematic_ekf.py`):**
  - `ContactGatedKinematicEKF`: uses a private kinematics-only `MjData` and `mj_jacSite` zero-slip stance velocity constraints fused with IMU specific force in a 6-state Joseph-form Kalman filter (never reads ground-truth simulation base velocity).

## 3. Whole-Body Legged Locomotion Mechanics (`microduck_brain/metrics/locomotion.py`)

`LocomotionMetricsComputer` computes at 50 Hz directly from MuJoCo `MjModel`/`MjData`:
- Whole-body CoM position & velocity (`subtree_com`, `mj_subtreeVel`)
- Centroidal angular momentum (`subtree_angmom`)
- Exact Center of Pressure / ZMP from `mj_contactForce` + `contact.pos`
- 2D convex-hull Support Polygon & signed stability margin for both CoM projection and Instantaneous Capture Point ($\xi = p_{\text{CoM}, xy} + \dot{p}_{\text{CoM}, xy} / \omega_0$)
- Stance foot slip velocity (m/s), touchdown impact impulse (N·s), Mechanical & Electrical Cost of Transport (CoT), and XL330 torque-speed envelope violations.

## 4. Standardized Multi-Seed Benchmarks (`microduck-bench`)

Compare any controllers side-by-side with git SHA, policy SHA256, bootstrapped 95% CIs, true 8-direction binary-search push envelopes, and an 8-condition domain-randomization matrix:

```bash
microduck-bench --seeds 5 --steps 120 --format markdown
microduck-bench --seeds 10 --steps 150 --format latex --output-json output/bench.json
microduck-bench --onnx path/to/student_policy.onnx --format markdown
microduck-bench --motion-audit --seeds 3 --format markdown
```

`--motion-audit` runs a multi-seed gear-play (`±1°` backlash + `0.15 m/s` push) evaluation that splits clips into **Locomotion** (`>= 0.18 m` travel) vs **Expressive** and reports survival, net displacement ratio, root drift, p95-p5 foot-lift ratio, swing-phase F1, stance slip, joint RMSE, and mechanical CoT so survival-only or stance-majority metrics cannot hide running-in-place behavior.

Measured baseline comparison on 50 Hz BAM M6 (`--seeds 3 --steps 100`):

| Controller | Survival | Vel RMSE (m/s) | Mech CoT | ICP Margin (mm) | Slip (cm/s) | EKF ATE (cm) | Push Max Δv (m/s) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `velocity_mouth_v1 (RL)` | 100.0% | 0.106 ± 0.063 | 1.060 | +22.6 | 0.26 | 0.17 | 0.683 (0.560 N·s) |
| `analytical_icp_pd (Stand)` | 100.0% | 0.014 ± 0.000 | N/A | +26.8 | 0.12 | 0.04 | 0.176 (0.144 N·s) |

## 5. Imitation Learning Dataset Export (HDF5 & LeRobot v2) & BC Example

Record synchronized 50 Hz episodes with `EpisodeRecorder` (`microduck_brain/datasets/recorder.py`) and export losslessly to robomimic-compatible HDF5 and LeRobot v2 Parquet:

```bash
python examples/train_bc_from_demos.py --demos 12 --steps 120 --epochs 60
```

This collects 1,440 50 Hz samples, writes `microduck_demos.hdf5` + `lerobot_v2/`, trains a PyTorch BC MLP strictly from disk (`MSE ~ 6e-5`), and evaluates it closed-loop in 50 Hz BAM M6 physics (`120/120` survival, `0.383` mechanical CoT).

## 6. Excitation-Trajectory System Identification (`microduck_brain/sysid/`)

`SystemIdentifier` runs causal excitation trajectories (level-stand IMU sampling, step-response transport-latency onset detection, quasi-static bidirectional backlash dwell sweeps, and loaded battery $V = V_{\text{oc}} - I R_{\text{int}}$ regression) and validates against held-out multi-sine trajectories (`R^2 > 0.97`, joint RMSE `< 1.2°`).

```bash
microduck-calibrate --sim --output config/hardware_calibration.json
microduck-calibrate --verify config/hardware_calibration.json
```

## 7. C++20 Real-Time `robotd` HAL & Cross-Runtime Golden Parity (`include/hardware_transport.hpp`, `include/onnx_policy_runner.hpp`)

`src/robotd_main.cpp` decouples its 50 Hz `SCHED_FIFO` loop behind `microduck::HardwareTransport` and caches ONNX Runtime memory/tensor handles in `load()` for zero-allocation-per-step inference:
- `--transport shm` (`ShmSimTransport`): real closed-loop HIL over POSIX `DuckSharedMemory::sensor_channel`.
- `--transport dynamixel` (`DynamixelTransport`): explicit CM4 TTL/UART adapter (fails loudly if no bus is connected instead of fabricating zero sensors).
- `--benchmark <N>` (`SyntheticBenchmarkTransport`): explicitly labeled synthetic-only latency profiling printing mean/p50/p95/p99 µs/step.
- `--verify-golden tests/golden_vectors/microduck_golden_vectors.json --require-onnx`: bit-level parity verification (`max_err < 1e-4`) across IMU/gyro calibration math, MuJoCo end-to-end step chaining, and all 6 shipped ONNX policies.
