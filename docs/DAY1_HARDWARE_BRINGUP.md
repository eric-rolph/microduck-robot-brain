# Day-1 Physical Microduck Transfer & Bring-Up Checklist

> **Scope:** All policies, detectors, and timing benchmarks in this repository were trained and validated in simulation (50 Hz BAM M6 MuJoCo on x86_64/CUDA) before physical hardware arrival. Follow this checklist in strict order on Day 1 — never jump straight to untethered walking or uncalibrated vision on real Dynamixel XL330 servos.

---

## Pre-Arrival Rehearsal (Run Now on Workstation)

Verify the entire Day-1 toolchain against the MuJoCo-backed `MockPollenHardwareServer` before the robot arrives:

```bash
# 1. System ID self-test against canonical BAM M6 physics
python scripts/day1_hardware_sysid.py --sim-hil --out output/day1_sysid_sim_hil.json

# 2. Real-camera capture/autolabel/dataset dry-run
python scripts/day1_real_camera_finetune.py --mock-frames 24 --out-dir output/day1_cam_dryrun --dry-run

# 3. Full 5-stage bring-up CLI rehearsal over TCP JSON-RPC
python scripts/day1_bringup_cli.py --sim-hil --all-stages --confirm-tether-and-mat

# 4. Run automated transfer-kit tests
pytest -p no:xonsh tests/test_day1_transfer_kit.py -q
```

---

## Day-1 Physical Bring-Up Sequence (RK3566 Hardware)

### Step A — Deploy & Verify On-Device C++20 `robotd` Parity
```bash
./scripts/deploy_to_rk3566.sh duck@microduck.local
```
Confirm:
- All extracted files match `rk3566_manifest.json` SHA-256 digests.
- `./build/robotd --verify-golden tests/golden_vectors/microduck_golden_vectors.json --require-onnx` passes all policies.
- Record actual ARM Cortex-A55 1-thread latency from `./build/robotd --benchmark 1000` (all prior `86.5 kHz` / `5.45 ms` figures are desktop x86_64 Zen 5 measurements, not RK3566).

### Step B — Measure Real Hardware Dynamics (`day1_hardware_sysid.py`)
Suspend Microduck in an overhead bench harness with feet clear of the table and a charged 2S LiPo (`>= 7.4 V`):

```bash
python scripts/day1_hardware_sysid.py \
  --live --endpoint /run/robotd.sock --joint head_pitch \
  --out output/day1_sysid_real.json \
  --write-calibration config/hardware_calibration.json
```
Inspect `output/day1_sysid_real.json`:
- **IMU bias:** verify static roll/pitch bias `< 6°` and post-calibration gravity error `< 0.005`.
- **Bus latency & jitter:** confirm `estimated_rate_hz >= 48 Hz` and `estimated_latency_ticks <= 2` (`<= 40 ms`).
- **Backlash:** if `backlash_deg_median > 2.5°`, tighten the servo horn or inspect the XL330 gear train before walking.
- **2S LiPo sag:** verify `v_min_observed >= 6.8 V`.
- **BAM M6 calibration diff:** plug `bam_m6_diff.recommended_dr_calibration` back into `DomainRandomizationConfig` before any post-arrival sim fine-tuning.

### Step C — Five-Stage Physical Bring-Up Ladder (`day1_bringup_cli.py`)

Run one stage at a time; abort immediately if any interlock trips (`battery < 6.8 V`, `temp >= 55°C`, `hw_error != 0`, `tilt` exceeds stage cap, or telemetry stalls `> 0.35 s`):

| Stage | Physical Setup | Command | Pass Criteria |
|---|---|---|---|
| **0 — Bench Hang** | Suspended in harness (feet off floor) | `python scripts/day1_bringup_cli.py --endpoint /run/robotd.sock --tof-endpoint /run/tofd/tof.sock --stage 0` | `robot.health` OK, `V >= 7.0 V`, `T < 50°C`, `hw_error == 0`, beak/head/audio smoke OK |
| **1 — Static Stand** | Flat high-friction floor, slack harness | `python scripts/day1_bringup_cli.py --endpoint /run/robotd.sock --stage 1 --duration-s 2.0` | Stable stand hold, `max_tilt < 12°`, `V >= 6.8 V`, `T < 55°C` |
| **2 — Low-Speed `velocity_mouth_v1`** | Flat floor, clear 1 m radius, slack harness | `python scripts/day1_bringup_cli.py --endpoint /run/robotd.sock --stage 2 --vx 0.08 --duration-s 2.5` | Clean walk & stop, `max_tilt < 24°`, zero servo faults |
| **3 — Stationary `v7` Expressive** | Flat floor, slack harness | `python scripts/day1_bringup_cli.py --endpoint /run/robotd.sock --stage 3 --clip raise-up-both-hands --duration-s 2.0` | ONNX SHA-256 verified, slew cap `<= 0.22 rad/tick`, `max_tilt < 22°` |
| **4 — Tethered Slow `v7` Walk** | Soft foam mat + overhead tether + spotter | `python scripts/day1_bringup_cli.py --endpoint /run/robotd.sock --stage 4 --confirm-tether-and-mat --duration-s 2.0` | Explicit tether flag, slew cap `<= 0.22 rad/tick`, `max_tilt < 22°`, clean E-STOP |

### Step D — Day-1 Real-Camera YOLO11n Fine-Tuning & `.rknn` Re-Export

Because `models/rk3566_detector_v2` was trained and INT8-calibrated 100% on synthetic MuJoCo renders, adapt it to the physical RK3566 head camera before autonomous visual servoing:

```bash
# 1. Capture 250-400 real pre-overlay head-camera frames across rooms/lighting & auto-label
python scripts/day1_real_camera_finetune.py \
  --camera-index 0 --target-frames 300 \
  --out-dir output/day1_real_cam --stop-after-review

# 2. Open output/day1_real_cam/review_sheet.html in a browser and fix any mislabeled boxes in autolabels/*.txt

# 3. Fine-tune YOLO11n (with optional synthetic replay mix) & export raw 3-scale FP32 + Static INT8 ONNX
python scripts/day1_real_camera_finetune.py \
  --source-dir output/day1_real_cam/raw_frames \
  --out-dir output/day1_real_cam --epochs 25

# 4. On Linux x86_64 (or Colab) with rknn-toolkit2, compile INT8 .rknn & run 6-class stratified simulator check
python scripts/compile_and_eval_rknn_rk3566.py --out-dir output/day1_real_cam
```

Benchmark the compiled `head_camera_detector_day1_rk3566_int8.rknn` directly on the RK3566 0.8 TOPS NPU via `rknnlite` and record real on-device latency and mAP before enabling live visual chasing.
