# Benchmarks

Every number on this page comes from simulation: 50 Hz control in the BAM M6 MuJoCo model of the Microduck, on x86_64 and CUDA computers. Nothing has been measured on a physical robot. Speeds on the RK3566 board (ARM Cortex-A55 processor and 0.8 TOPS NPU) are unmeasured until a robot arrives.

| Section | What it answers |
| :--- | :--- |
| [Motion copying](#universal-duckmotion-v7) | How well the two v7 policies follow human movement |
| [Soccer](#visuomotor-soccer-v5) | Whether the duck can steer a ball using its camera |
| [Object detector](#rk3566-head-camera-detector) | How well the head-camera model finds objects |
| [Arena, mapping and speech](#arena-mapping-and-speech) | Results for the supporting parts |
| [Repeat the tests](#repeat-the-tests) | Commands |

## Universal DuckMotion v7

**Test set:** 51 held-out clips, 24 walking (locomotion) and 27 standing gestures (expressive), with `0%` source-file overlap with training. The file is `models/universal_duckmotion/v7_pi_fast/universal_mocap_5k_held_out_v7_filtered.npz` (`SHA-256 d8788e524c3cf1ca`). It contains no LAFAN1 clips.

**Conditions:** `1.0°` total gear play (`±0.5°` half-deadband) with memory, on each XL330 servo, and a `0.15 m/s` sideways push in the middle of each clip.

**Raw results:** [v7_side_by_side_comparison.json](../models/universal_duckmotion/v7_pi_fast/v7_side_by_side_comparison.json), [v7_honest_motion_audit.json](../models/universal_duckmotion/v7_pi_fast/v7_honest_motion_audit.json) and [v7_panel_benchmark.json](../models/universal_duckmotion/v7_pi_fast/v7_panel_benchmark.json).

### Why there are two versions

No single v7 checkpoint passes both the fixed `motion_audit.py` walking test and the strict `0.24 rad/tick` servo speed test. Both are published. A later attempt, `v7_r40_polish` (`8593ec12e9752b0f`), was rejected: it failed `motion_audit.py` (`rip=True`, `61.1%` walking survival) and did worse than `v7_r39` across the stress tests.

| | `v7_r16_unified` (main) | `v7_r39_slew_safe` (companion) |
| :--- | :---: | :---: |
| File | `universal_duckmotion_v7_pi_fast.onnx` | `universal_duckmotion_v7_r39_slew_safe.onnx` |
| Size | `819.1 KiB` | `820.9 KiB` |
| SHA-256 (first 16) | `8c468dc0f65e4a6e` | `705309450aa55637` |

Both take 330 numbers in, covering the last 5 control ticks, and give 15 joint targets out (`330-D -> 15-D`).

### Side by side

`24` clips × `3` seeds (`101,202,303`) = `72` runs each. "Audit" is `motion_audit.py`. "Panel" is `run_v7_panel_benchmark.py`. The two use different walking and gesture splits, so their numbers differ.

**Does it walk, and does it stay up?**

| Metric | `v7_r16_unified` | `v7_r39_slew_safe` |
| :--- | :---: | :---: |
| **Audit passed** (`honest_gate_passed`) | **`True`** | **`False`** |
| **Running on the spot** (`running_in_place_detected`) | **`False`** | **`True`** |
| Audit survival (overall / walking / gestures) | `98.6%` / `97.2%` / `100.0%` | `100.0%` / `100.0%` / `100.0%` |
| Distance covered, 1.0 is ideal (audit `loco_net_disp` / panel `signed_net_disp`, `sndr`) | `1.098` / `0.815` | `0.606` / `0.564` |
| Swing timing F1 (audit height / panel height / panel GRF) | `0.647` / `0.615` / `0.567` | `0.240` / `0.216` / `0.592` |
| Foot lift against the reference (audit / panel walking) | `1.628×` / `1.464×` | `0.715×` / `0.663×` |

**How closely does it follow the clip?**

| Metric | `v7_r16_unified` | `v7_r39_slew_safe` |
| :--- | :---: | :---: |
| **Walking joint error, RMSE** (audit / panel `all`, `leg`, `head`) | `21.41°` / `19.42°` (`21.27°` leg, `13.40°` head) | `17.07°` / `16.05°` (`16.94°` leg, `13.34°` head) |
| **Gesture joint error, RMSE** (audit / panel `all`, `leg`, `head`) | `8.21°` / `7.18°` (`7.61°` leg, `5.18°` head) | `9.90°` / `9.30°` (`8.73°` leg, `10.08°` head) |
| Walking heading error, mean / max (IMU only, no compass) | `34.25°` / `179.85°` | `26.10°` / `179.94°` |

**How hard does it work the servos?**

| Metric | `v7_r16_unified` | `v7_r39_slew_safe` |
| :--- | :---: | :---: |
| Time outside the servo torque limits (`torque_env_viol_rate`, nominal) | `1.82%` | `0.00%` |
| Walking cost of transport (mechanical audit / panel, then electrical) | `5.72` / `6.04` (`eCoT 22.43`) | `3.28` / `3.22` (`eCoT 17.30`) |
| Mean balance margin (ICP, nominal) | `+4.02 mm` | `+9.41 mm` |
| Smoothness (`da_L2` / `p95 max\|da\|` / `chatter`) | `0.664` / `1.850 rad` / `16.4%` | `0.274` / `0.220 rad` / `7.3%` |

**Stress tests with servos limited to `0.24 rad/tick` (`--max-slew 0.24`).** Each cell is overall survival / walking survival / signed distance ratio (`sndr`).

| Condition | `v7_r16_unified` | `v7_r39_slew_safe` |
| :--- | :---: | :---: |
| Nominal (`nominal`) | `61.1%` / `37.8%` / `0.634` | `98.6%` / `97.8%` / `0.564` |
| 5° slope, along or across (`slope_pm5deg`) | `20.8%` / `11.1%` / `0.066` | `84.7%` / `80.0%` / `0.436` |
| 8° slope along or 6° across (`slope_8p_6r`) | `16.7%` / `11.1%` / `-0.268` | `52.8%` / `53.3%` / `0.564` |
| 1 A servo current, 2° gear play, 40 ms lag (`stress_1a_2deg_40ms`) | `38.9%` / `11.1%` / `0.767` | `90.3%` / `86.7%` / `0.561` |
| 60 ms lag (`stress_lag_60ms`) | `37.5%` / `8.9%` / `0.869` | `83.3%` / `73.3%` / `0.483` |

### All 51 clips

`v7_r16_unified` with no servo speed limit, from `v7_panel_benchmark.json`. The 27 untouched clips are the ones not used in the 24-clip tests above.

| Metric | All 51 clips, `153` runs | `27` untouched clips, `81` runs |
| :--- | :---: | :---: |
| Survival, overall | `98.0%` | `97.5%` |
| Survival, walking / gestures | `95.8%` / `100.0%` | `92.6%` walking |
| Distance ratio, walking | `1.055 [0.932, 1.170]` | |
| Signed distance ratio | `0.756 [0.544, 0.946]` | `0.926` |
| Foot lift | `1.460×` | |
| Swing F1, height / GRF | `0.618` / `0.544` | |
| Walking RMSE | `18.26°` (`20.17°` leg / `11.94°` head) | `16.90°` |
| Gesture RMSE | `6.42°` | `5.89°` |
| Walking heading error, mean / max | `31.06°` / `179.81°` | |
| Torque violations | `1.19%` | |
| Mechanical cost of transport | `5.83` | |

The JSON file calls the 51-clip set `full_78_clip_bank`, a name kept from an older, larger set.

### Compared with v4 and v5

`v4_pi_fast` and `v5_expressive` look only at the current moment. On the same 24 × 3 test they fail the walking test: `sndr = 0.075 / 0.062`, height swing F1 `= 0.001 / 0.000`, `foot_lift = 0.27×` and `running_in_place = True`. Their joint error is low (`8.4°–9.6°` when walking) because they shuffle on the spot. Judging by joint error alone would hide that.

The strip below compares v4 (left) with `v7_r16_unified` (right). Its last caption says "78 unseen clips", which is the older, larger set, and "real physical travel", which means distance covered in the simulator.

<p align="center">
  <img src="assets/v4_vs_v7_breakthrough_strip.png" alt="Four simulated side-by-side tests: a forward stride, a run, a left turn and a stride under a push. Version 4 stays near the start line while version 7 moves across the floor" width="520" />
</p>

### Speed on a desktop computer

These are **not** RK3566 timings. On one thread of a desktop AMD Zen 5 processor, `v7_pi_fast` takes `11.56 µs` on average (`86.5 kHz`) in C++20 `robotd`, and `20.1 µs` p50 (`46.8 kHz`, ORT `1.30.0`) in Python.

### How the checkpoints were trained

Both come from a chain of training stages (PPO and DAgger), each starting from the one before:

`... -> v7_r9_full_dr -> v7_r16_unified [500 iters + 2,500 DAgger] -> v7_r39_direct_anneal [1,000 iters, stage_iters=200, seed 101 + 3,000 DAgger]`

No single command rebuilds them from scratch. To repeat the benchmarks, start from the published ONNX files, which are identified by SHA-256. The stage fine-tuning scripts start from checkpoints in `eric-rolph/microduck-v4-checkpoints` on Hugging Face, which isn't public.

## Visuomotor Soccer v5

`headcam_act_soccer_policy_v5.onnx`, `1.64 MiB`, `SHA-256 aa22491647ac4d66`.

`HierarchicalActSoccerV5` looks through the head camera and gives four commands: `[vx, vy, vyaw, kick_prob]`. Fixed 50 Hz policies (`velocity_mouth_v1.onnx` and `ball_kick_left_mouth_v1.onnx`) do the walking, balancing and kicking. It does not control all 15 joints itself, which is why the duck stays upright `100%` of the time even with the camera blanked.

| Test | Runs | Goal-line rate |
| :--- | :---: | :---: |
| **Nominal, wide starting positions** (seeds `9000..9029`) | `30` | **`83.3%` (`25/30`)** |
| Teacher policy with privileged information, same seeds | `30` | **`73.3%` (`22/30`)** |
| **Average over 9 visual conditions** | `10` each | **`70.0%`** |
| Green pitch, wood floor, slate floor, orange ball, red cones, blur and JPEG | `10` each | `80%` each |
| Camera tilt | `10` | `70%` |
| Dark (`0.45x`) and bright (`1.55x`) light | `10` each | `40%` each |
| Camera blanked to black or gray (`blind_zero`, `blind_gray`) | | `0.0%` |
| Ball `0.20 m` to the right / left | | `100%` / `87.5%` |

- A goal means the ball crosses the line between the open posts: `x >= 1.24 m, |y| <= 0.34 m`.
- The duck stayed upright and touched the ball in every nominal run. Across the visual conditions survival was `100%`.
- Moving the ball sideways by `±0.20 m` moved the duck's path by `0.407 m`, which shows that it steers by sight.
- Decision time on one thread of a desktop AMD Zen 5: `0.294 ms` p50 / `0.313 ms` p95. RK3566 is unmeasured.
- Setup: Windows 11, MuJoCo `3.13.0`, OpenGL, ORT `1.30.0`. Raw results: [visuomotor_ood_eval_v5.json](../models/colab_distilled/dagger_act_soccer_v5/visuomotor_ood_eval_v5.json).

**Results change with the simulator version.** The same file scored `93.3%` nominal, against `86.7%` for the teacher, and `78.9%` across visual conditions (`60%` dark and bright) on Colab Linux with MuJoCo `4.2.0`, NVIDIA `MUJOCO_GL=egl` and ORT `1.32.0`. The teacher uses no vision, yet it also dropped `13.3` points between MuJoCo `4.2.0` and `3.13.0`. The lower Windows numbers are the headline results.

## RK3566 head-camera detector

Files are in `models/rk3566_detector_v2`. It looks for six classes: `ball`, `person`, `goalpost`, `block_tower`, `cone` and `obstacle`.

| File | Format | mAP50 | mAP50-95 | Tested on |
| :--- | :--- | :---: | :---: | :--- |
| `head_camera_detector_v2_320.onnx` | FP32 ONNX, raw 3-scale | `0.938` | `0.784` | 400 synthetic frames, 6 classes |
| `head_camera_detector_v2_320_int8.onnx` (`2.70 MiB`, `7ba4fea51d218349`) | Static per-channel INT8 ONNX | `0.935` | `0.771` | 400 synthetic frames, 6 classes |
| `head_camera_detector_v2_rk3566_int8.rknn` (`3.72 MiB`, `1ec5e5c129707eaf`) | INT8 for the RK3566 NPU | `0.986` | `0.834` | 64 frames in the vendor's PC simulator, **3 of 6 classes** |

Converting to INT8 cost `0.013` mAP50-95 and gave `0.0%` false detections on empty frames.

1. **No real pictures yet.** It was trained and calibrated entirely on synthetic MuJoCo images. Run `scripts/day1_real_camera_finetune.py` when the robot arrives.
2. **No on-robot timing yet.** `5.45 ms` (INT8) and `6.32 ms` (FP32) are from one thread of a desktop AMD Zen 5.
3. **The `.rknn` score is not comparable.** Its 64 test frames contained only `ball`, `person` and `block_tower`. `scripts/compile_and_eval_rknn_rk3566.py` now samples all six classes for the next export.

## Arena, mapping and speech

**Pollen Robotics Microduck Arena.** Five simulated events, each finished in `5/5` runs.

| Event | This project | Pollen reference |
| :--- | :---: | :---: |
| `tug-of-war` | `+143.9 cm`, `5/5` pit knockouts | `+3.5 cm`, `0/5` |
| `sock-heist-6m` | `10.11 s` | `16.98 s` |
| `hill-climb-1m5` | `4.69 s` | `5.87 s` |
| `sprint-2m` | `4.19 s` | `4.89 s` |
| `roller-sprint-2m` | `3.04 s` | `3.13 s` |

**Studio mapping** (`scripts/eval_studio_research_grade.py`, `pose_source="odom"`). In 60 seconds of A* navigation in the Living Room: `0.0769 m` position error (ATE), `0.93°` heading error, `99.1%` coverage, `0` furniture collisions and `0` falls.

**Speech requests.** The fine-tuned Executive v3 language model (`microduck_executive_v3_q4_k_m.gguf`, not in this repository) chose the right action for `250/250` (`100.0%`) held-out requests.

## How the policies fit together

| Behavior | Detail |
| :--- | :--- |
| Speech | Faster-Whisper runs outside the audio callback. The microphone is muted while Kokoro-82M speaks |
| Space check | An 8×8 distance sensor, read as 3 sectors. If there is less than `1.15 m` ahead before a somersault, the duck moves first (`REPOSITION_OPEN_SPACE`) |
| After a somersault | It queues a bow |
| Missed kick | It tries again, a limited number of times |
| Tilt above `25°` | A 50 Hz balance arrest takes over |
| Policies it switches between | `velocity_mouth_v1`, `roulade_mouth_v1`, `ball_kick_left_mouth_v1` and `UniversalDuckMotionPlayer`, with cosine cross-fading |
| Other beak-version skills (`65 -> 15`) | `deep_bow_v2_mouth_v1`, `ground_pick_mouth_v1`, `spin_mouth_v1` |

<p align="center">
  <img src="assets/red_ball_physics_strip.png" alt="Four simulated scenes: a deep bow at a red ball, a lean toward the ball, the duck facing the ball and tower, and a somersault" width="760" />
</p>

## Repeat the tests

```bash
# Everything: tests, walking audit, panel, mapping, Soccer v5 and C++20 parity
python scripts/reproduce_all_benchmarks.py

# Walking audit, then the two v7 policies side by side
microduck-bench --motion-audit --seeds 3 --format markdown
python scripts/compare_v7_candidates.py \
  --candidate v7_r16=models/universal_duckmotion/v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx \
  --candidate v7_r39=models/universal_duckmotion/v7_pi_fast/universal_duckmotion_v7_r39_slew_safe.onnx \
  --out-json output/v7_side_by_side_comparison.json

# Soccer v5 under changed visuals and with the camera blanked
python scripts/eval_visuomotor_ood.py --onnx models/colab_distilled/dagger_act_soccer_v5/headcam_act_soccer_policy_v5.onnx

# C++20 against Python on 10 policies (29 vectors, max_err = 3.58e-6)
./build/robotd --verify-golden tests/golden_vectors/microduck_golden_vectors.json --require-onnx
```
