"""Run Microduck's Autonomous Cognitive Life Loop & On-the-Fly Verbal Audio Interaction Demo.

Modes:
  1. `--sim` (default): Runs a real 50 Hz MuJoCo autonomous life scenario demonstrating:
       - Intrinsic autonomous curiosity (exploring & patrolling on its own)
       - Reactive perceptual mind-change when a red ball enters view
       - Live spoken Q&A ("What are you doing right now and what will you do next?")
       - Mid-flight verbal mission injection & cancellation ("Change of plans! Do a somersault, then take a proud bow!")
       - Thermal warning adaptation & low-battery graceful safe-sleep endurance guard
       - Optional real offline Whisper WAV speech-to-text round-trip (`--real-asr`)
  2. `--physical`: Connects directly to Pollen's `robotd` & `tofd` sockets + live microphone VAD.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
from typing import Any

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from microduck_brain.audio.live_audio_io import VerbalMissionProcessor
from microduck_brain.audio.voice_interface import synthesize_human_command
from microduck_brain.autonomous_runtime import AutonomousMicroduckRuntime, DT_CTRL, RobotObservation, WORLD_DOWN
from scripts.render_microduck_red_ball_story_1080p import _build_sunlit_craftsman_studio_spec


def run_autonomous_sim_demo(*, use_real_asr: bool = False, verbose: bool = True) -> dict[str, Any]:
    """Run a 26-second continuous 50 Hz MuJoCo autonomous life & verbal interaction proof."""
    spec = _build_sunlit_craftsman_studio_spec()
    model = spec.compile()
    data = mujoco.MjData(model)

    verbal = VerbalMissionProcessor(enable_asr=use_real_asr)
    transcripts_log: list[dict[str, Any]] = []

    def _on_reply(res: Any) -> None:
        if verbose:
            print(f"  [AUDIO INTERACTION] heard='{res.raw_text}' -> kind={res.kind} | reply='{res.reply_text}'", flush=True)

    runtime = AutonomousMicroduckRuntime(verbal=verbal, on_verbal_reply=_on_reply)

    jn = runtime.joint_names
    dq = runtime.default_q
    qadr = np.array([int(model.joint(n).qposadr[0]) for n in jn])
    dadr = np.array([int(model.joint(n).dofadr[0]) for n in jn])
    aadr = np.array([int(model.actuator(n).id) for n in jn])
    tid = int(model.body("trunk_base").id)
    bid = int(model.body("red_ball").id)
    bqadr = int(model.joint("red_ball_free").qposadr[0])
    bdadr = int(model.joint("red_ball_free").dofadr[0])
    gadr = int(model.sensor("imu_ang_vel").adr[0])
    dec = max(1, int(round(DT_CTRL / model.opt.timestep)))

    data.qpos[0:3] = [-0.65, 0.0, 0.12]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[qadr] = dq
    # Start ball far out of view until t=4.0s
    data.qpos[bqadr : bqadr + 3] = [1.45, 0.65, 0.046]
    data.qpos[bqadr + 3 : bqadr + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    def _inject_spoken_wav_or_text(utterance: str, tag: str, t_s: float) -> None:
        if use_real_asr:
            wav_p = ROOT / "output" / f"_auto_cmd_{tag}.wav"
            synthesize_human_command(utterance, wav_p)
            heard = runtime.inject_verbal_wav(wav_p)
            transcripts_log.append({"t_s": t_s, "spoken": utterance, "whisper_heard": heard})
        else:
            runtime.inject_verbal_text(utterance)
            transcripts_log.append({"t_s": t_s, "spoken": utterance, "whisper_heard": utterance})

    total_ticks = 1300  # 26.0 seconds of continuous 50 Hz autonomous physics
    fell = False
    inversions = 0
    was_inv = False
    ball_injected = False
    status_asked = False
    mission_injected = False
    thermal_injected = False
    low_batt_injected = False

    for k in range(total_ticks):
        t_s = k * DT_CTRL
        R = data.xmat[tid].reshape(3, 3)
        grav = R.T @ WORLD_DOWN
        gyro = data.sensordata[gadr : gadr + 3].copy()
        pos = data.xpos[tid][:2].copy()
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))

        if grav[2] > 0.60 and not was_inv:
            inversions += 1
            was_inv = True
        elif grav[2] < -0.70 and was_inv:
            was_inv = False

        # Dynamic world events testing reactive autonomy:
        # 1. t=3.8s: Red ball rolls naturally into Microduck's forward field of view!
        if not ball_injected and t_s >= 3.8:
            ball_injected = True
            fwd = np.array([math.cos(yaw), math.sin(yaw)])
            right = np.array([math.sin(yaw), -math.cos(yaw)])
            b_start = pos + 0.52 * fwd + 0.14 * right
            data.qpos[bqadr : bqadr + 3] = [float(b_start[0]), float(b_start[1]), 0.08]
            data.qvel[bdadr : bdadr + 3] = [float(-0.12 * right[0]), float(-0.12 * right[1]), 0.0]
            if verbose:
                print(f"[t={t_s:5.2f}s] WORLD EVENT: Red ball rolled into view!", flush=True)

        # Feed realistic camera FOV ball sighting into WorldState
        bxy = data.xpos[bid][:2]
        d_world = bxy - pos
        dist = float(math.hypot(d_world[0], d_world[1]))
        ang = math.atan2(float(d_world[1]), float(d_world[0])) - yaw
        ang = (ang + math.pi) % (2.0 * math.pi) - math.pi
        in_fov = ball_injected and dist < 1.35 and abs(ang) < math.radians(58.0)
        runtime.world.update_visual_tracking(in_fov, bearing_rad=ang, range_m=dist, track_id=1 if in_fov else None)

        # 2. t=7.0s: Ask Microduck what it's doing & what's next via audio while it plays with the ball!
        if not status_asked and t_s >= 7.0:
            status_asked = True
            _inject_spoken_wav_or_text(
                "Hey Microduck, what are you doing right now and what will you do next?",
                "status",
                t_s,
            )

        # 3. t=10.5s: Inject a mid-flight verbal mission overriding autonomy!
        if not mission_injected and t_s >= 10.5:
            mission_injected = True
            _inject_spoken_wav_or_text(
                "Change of plans! Do a somersault, then take a proud bow!",
                "mission",
                t_s,
            )

        # 4. t=18.0s: Simulate warm servos (60C) + ask status
        if not thermal_injected and t_s >= 18.0:
            thermal_injected = True
            runtime.world.update_servo_temperature(60.5)
            runtime.world.update_battery_voltage(6.95, percent=34.0)
            if verbose:
                print(f"[t={t_s:5.2f}s] WORLD EVENT: Servo temp rose to 60.5C (thermal throttle active)", flush=True)

        # 5. t=21.5s: Simulate end-of-battery voltage sag (6.42V / 8%) -> Mind chooses tired mood -> safe sleep!
        if not low_batt_injected and t_s >= 21.5:
            low_batt_injected = True
            runtime.world.update_battery_voltage(6.42, percent=8.0)
            _inject_spoken_wav_or_text("How is your battery and what are you doing?", "battery", t_s)

        obs = RobotObservation(
            qpos_15=data.qpos[qadr].copy(),
            qvel_15=data.qvel[dadr].copy(),
            gyro_3=gyro,
            grav_3=grav,
            now_s=t_s,
        )
        res = runtime.step_tick(obs)
        if res.decision.switched_mind and verbose:
            print(f"[t={t_s:5.2f}s] MIND SWITCH ({res.decision.mood}): {res.decision.switch_reason}", flush=True)

        data.ctrl[aadr] = res.ctrl_target_15
        for _ in range(dec):
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)

        st_kind = res.decision.active_step.kind
        if st_kind not in ("SOMERSAULT", "BEAK_BOOP", "FALL_RECOVER") and grav[2] > -0.25 and k > 30:
            fell = True
            if verbose:
                print(f"[t={t_s:5.2f}s] FELL during {st_kind} (gz={grav[2]:.2f})", flush=True)
            break

    summary = {
        "duration_s": round((k + 1) * DT_CTRL, 2),
        "fell": fell,
        "inversions": inversions,
        "final_mental_state": runtime.mind.describe_mental_state(runtime.world),
        "reply_history": runtime.reply_history,
        "transcripts_log": transcripts_log,
        "mind_change_count": len(runtime.mind.mind_change_log),
        "mind_changes": list(runtime.mind.mind_change_log),
    }
    return summary


def main() -> None:
    ap = argparse.ArgumentParser(description="Microduck Autonomous Cognitive Life Loop & Audio Mission Runtime.")
    ap.add_argument("--physical", action="store_true", help="Connect to real Pollen robotd/tofd + live mic.")
    ap.add_argument("--robotd", default="/run/robotd.sock")
    ap.add_argument("--tofd", default="/run/tofd/tof.sock")
    ap.add_argument("--no-mic", action="store_true")
    ap.add_argument("--real-asr", action="store_true", help="Run real Whisper WAV speech-to-text in sim demo.")
    ap.add_argument("--out-json", type=Path, default=ROOT / "output" / "autonomous_life_demo_trace.json")
    args = ap.parse_args()

    if args.physical:
        verbal = VerbalMissionProcessor(enable_asr=not args.no_mic)
        rt = AutonomousMicroduckRuntime(
            verbal=verbal,
            on_verbal_reply=lambda r: print(f"[VOICE] '{r.raw_text}' -> {r.reply_text}", flush=True),
        )
        print(f"Starting physical 50 Hz autonomous loop on {args.robotd} (mic={not args.no_mic})...", flush=True)
        rt.run_physical_loop(robotd_endpoint=args.robotd, tofd_endpoint=args.tofd, enable_mic=not args.no_mic)
        return

    print("=== Running 50 Hz MuJoCo Autonomous Cognitive Life & Verbal Interaction Demo ===", flush=True)
    summary = run_autonomous_sim_demo(use_real_asr=args.real_asr, verbose=True)
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"\nSaved trace -> {args.out_json}", flush=True)
    print(
        f"Summary: dur={summary['duration_s']}s fell={summary['fell']} inversions={summary['inversions']} "
        f"mind_changes={summary['mind_change_count']} replies={len(summary['reply_history'])}",
        flush=True,
    )
    if summary["fell"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
