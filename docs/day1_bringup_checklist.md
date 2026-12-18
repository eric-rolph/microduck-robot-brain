# Physical Microduck Day-1 Unboxing & Bring-Up Checklist

Safe, ordered 30-minute bring-up sequence for a newly delivered Pollen Robotics Microduck (Rockchip RK3566 or custom Raspberry Pi CM4/CM5 carrier).

---

## Pre-Arrival Rehearsal (Zero Hardware Needed)

You can rehearse the exact Day-1 commands on your workstation right now using the MuJoCo-backed mock Pollen `robotd`/`tofd` server:

```powershell
# Terminal 1: Launch 50 Hz BAM M6 MuJoCo emulator with realistic IMU bias & backlash
python scripts/mock_pollen_robotd.py --imu-roll-bias-deg 2.2 --imu-pitch-bias-deg -1.5 --backlash-deg 1.0

# Terminal 2: Run the exact Day-1 hardware pre-flight, live calibration, and verification commands
python scripts/check_physical_duck.py --target rk3566 --endpoint 127.0.0.1:8088 --tof-endpoint 127.0.0.1:8089
microduck-calibrate --live --endpoint 127.0.0.1:8088 --output output/day1_rehearsal_calib.json
microduck-calibrate --verify output/day1_rehearsal_calib.json
python scripts/run_physical_microduck.py --target rk3566 --endpoint 127.0.0.1:8088 --tof-endpoint 127.0.0.1:8089 --interactive
```

To verify brownout and fall lockouts work before touching hardware:
```powershell
python scripts/mock_pollen_robotd.py --battery-volts 6.2   # check_physical_duck.py MUST FAIL on < 6.5V brownout
python scripts/mock_pollen_robotd.py --force-fallen        # check_physical_duck.py MUST FAIL on fallen safety flag
```

---

## Phase 0: Mechanical & Power Bench Check (Before First Power-On)

- [ ] Inspect all 15 Dynamixel XL330 servo horns, leg linkages, and beak (`mouth`) clearance by hand with power **OFF**.
- [ ] Confirm 2S LiPo battery voltage is `>= 7.4 V` (charged to ~`8.2–8.4 V`; do **not** run walking policies below `6.8 V`).
- [ ] Place Microduck on a clear, flat, non-slip mat with a gantry/hand tether ready during the first walk test.

## Phase 1: SSH & One-Command Deployment

On Windows PowerShell (native OpenSSH, no WSL needed):
```powershell
.\scripts\deploy_to_rk3566.ps1 -Target duck@microduck.local -NoActuate
```
*(For Linux/macOS hosts, use `./scripts/deploy_to_rk3566.sh duck@microduck.local` or `./scripts/deploy_to_cm4.sh` for CM4 carriers.)*

Verify the deployment output shows:
- [ ] `PASS golden calibration parity` (`max_err < 1e-4`)
- [ ] `PASS golden MuJoCo E2E parity (ort_chained=1)`
- [ ] `PASS golden ONNX parity (7 policies, 21 vectors)`
- [ ] `check_physical_duck.py --target rk3566 --no-actuate` passes battery, safety, and ToF checks.

## Phase 2: Level-Ground IMU & Zero-Pose Calibration

Place Microduck completely still on a level surface (do not bump the table during sampling; `microduck-calibrate --live` automatically sends `robot.enable(False)` to disable active RL tilt compensation before sampling static IMU bias):

```bash
ssh duck@microduck.local "cd /home/duck/microduck-robot-brain && microduck-calibrate --live --output config/hardware_calibration.json && microduck-calibrate --verify config/hardware_calibration.json"
```

Confirm:
- [ ] `IMU bias` within `±8°` (`PASS`).
- [ ] `max_offset` within `±15°` (`PASS`; if higher on any joint, inspect servo horn spline alignment).
- [ ] `battery_v_oc >= 6.8 V` and `brownout_cutoff_v = 6.5 V`.

## Phase 3: Non-Locomotive Actuation Smoke Test

Run full actuation check (gently exercises beak, head pitch, and speaker quack—**no walking**):

```bash
ssh duck@microduck.local "cd /home/duck/microduck-robot-brain && python3 scripts/check_physical_duck.py --target rk3566"
```

- [ ] Beak opens/closes smoothly without binding.
- [ ] Head nods cleanly and returns to neutral.
- [ ] Speaker plays `quack` cleanly.

## Phase 4: Tethered Stand & Slow Walk Verification

Keep a loose safety tether above the trunk for the first 2 minutes:

```bash
ssh duck@microduck.local "cd /home/duck/microduck-robot-brain && python3 scripts/run_physical_microduck.py --target rk3566 --interactive --dashboard --dashboard-host 0.0.0.0"
```

1. Open the telemetry cockpit in your browser (`http://microduck.local:8765`).
2. Type `status` in the console -> confirm battery `> 7.0 V`, `Fallen: False`, `Forward clearance > 1.0 m`.
3. Test `quack` and `bow` first while standing on flat ground.
4. Test `stop` -> verify immediate zero-velocity freeze.
5. Test short `come` / `patrol` with clear `1.5 m` runway before attempting `somersault` (requires `>= 1.15 m` ToF clearance).
