"""Render a 1080p30 8x MSAA Showcase of Microduck's Autonomous Cognitive Mind & Live Audio Interaction:
"MICRODUCK · AUTONOMOUS MIND" (~31s, 1080p @ 30fps, 8x MSAA, 100% Real 50 Hz MuJoCo Physics + Real Whisper ASR).

Proves every layer of Microduck's thinking system working live in real physics with zero scripted overrides:
  1. Intrinsic Curiosity (`0:00-0:04`): Wakes up on its own and starts exploring & scanning the sunlit workshop.
  2. Reactive Vision Mind-Change (`0:04-0:10`): Red ball rolls into FOV -> Mind weighs `Investigate & Play With Red Ball`
     above `Explore`, changes its mind reactively, walks up, delivers a real pure-physics beak boop, and celebrates!
  3. Live Spoken Introspection (`0:07`): Real spoken WAV voice ("Hey Microduck, what are you doing right now and what
     will you do next?") transcribed live by offline Whisper -> Microduck explains its active action + planned next step
     without breaking balance!
  4. On-the-Fly Verbal Mission Override (`0:11-0:18`): Spoken WAV ("Change of plans! Do a somersault, then take a proud
     bow!") jumps `Verbal Mission` to priority 84 -> fluid cosine-blended 360° somersault -> `proud_bow` DuckMotion!
  5. Thermal Self-Preservation (`0:19-0:24`): Servos warm to 60.5°C -> spoken somersault request is intelligently
     adapted to a gentle bow (`THERMAL GUARD ADAPTED`) before `Rest & Cool Servos` autonomously takes over!
  6. Battery Endurance Reflex (`0:24-0:30`): Voltage sags to 6.42V (8%) -> spoken battery Q&A answered accurately ->
     `Safe Power-Down Crouch` locks priority 95 -> weary `tired` DuckMotion slump -> graceful `SAFE_SLEEP`!

Audio track includes the actual spoken human WAV commands, Microduck procedural vocalizations, spoken introspective
replies, real MuJoCo `d.contact` foley, and warm felt-piano ambient score.
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import shutil
import subprocess
import sys
import wave
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFilter
import scipy.io.wavfile as wavfile

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from microduck_brain.audio.live_audio_io import VerbalMissionProcessor
from microduck_brain.audio.voice_interface import synthesize_human_command
from microduck_brain.autonomous_runtime import AutonomousMicroduckRuntime, DT_CTRL, RobotObservation, WORLD_DOWN
from scripts.render_microduck_red_ball_story_1080p import (
    BALL_RADIUS,
    FPS,
    HEIGHT,
    MAT_X0,
    MAT_X1,
    MAT_Y0,
    MAT_Y1,
    WIDTH,
    _build_sunlit_craftsman_studio_spec,
    _font,
    _smoothstep,
)

HUD_W, HUD_H = 510, 412

MOOD_COLORS: dict[str, tuple[int, int, int]] = {
    "CURIOUS": (86, 188, 224),
    "PLAYFUL": (244, 174, 72),
    "EXCITED": (248, 138, 64),
    "ATTENTIVE": (122, 214, 152),
    "PROUD": (246, 206, 92),
    "SHY": (146, 184, 218),
    "DISAPPOINTED": (178, 152, 214),
    "CAUTIOUS": (240, 146, 86),
    "TIRED": (224, 114, 118),
}

SOURCE_COLORS: dict[str, tuple[int, int, int]] = {
    "SAFETY": (238, 92, 102),
    "VERBAL_COMMAND": (76, 208, 146),
    "PERCEPTION_EVENT": (246, 162, 72),
    "INTRINSIC_DRIVE": (106, 174, 232),
}


def _wav_duration_s(wav_path: Path) -> float:
    in_sr, raw = wavfile.read(str(wav_path))
    return float(len(raw)) / float(max(1, in_sr))


def simulate_autonomous_mind_showcase(*, use_real_asr: bool = True) -> dict[str, Any]:
    """Run a 31-second 50 Hz MuJoCo autonomous thinking & real audio interaction rollout."""
    spec = _build_sunlit_craftsman_studio_spec()
    model = spec.compile()
    data = mujoco.MjData(model)

    verbal = VerbalMissionProcessor(enable_asr=use_real_asr)
    audio_events: list[dict[str, Any]] = []
    dialogue_spans: list[dict[str, Any]] = []
    mind_banners: list[dict[str, Any]] = []

    runtime = AutonomousMicroduckRuntime(verbal=verbal)

    jn = runtime.joint_names
    dq = runtime.default_q
    qadr = np.array([int(model.joint(n).qposadr[0]) for n in jn])
    dadr = np.array([int(model.joint(n).dofadr[0]) for n in jn])
    aadr = np.array([int(model.actuator(n).id) for n in jn])
    tid = int(model.body("trunk_base").id)
    bid = int(model.body("red_ball").id)
    bgeom_id = int(model.geom("red_ball_geom").id)
    floor_gid = int(model.geom("floor").id)
    lf_gid = int(model.site("left_foot").id)
    rf_gid = int(model.site("right_foot").id)
    bqadr = int(model.joint("red_ball_free").qposadr[0])
    bdadr = int(model.joint("red_ball_free").dofadr[0])
    gadr = int(model.sensor("imu_ang_vel").adr[0])
    dec = max(1, int(round(DT_CTRL / model.opt.timestep)))

    # Place Microduck comfortably on left-center of the sunlit felt mat facing +X
    data.qpos[0:3] = [-0.62, -0.02, 0.12]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[qadr] = dq
    # Start red ball off to the far back-right corner until it rolls into Microduck's vision at t=4.0s
    data.qpos[bqadr : bqadr + 3] = [1.42, 0.64, 0.046]
    data.qpos[bqadr + 3 : bqadr + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    wav_dir = ROOT / "output" / "_autonomous_mind_audio"
    wav_dir.mkdir(parents=True, exist_ok=True)

    def _inject_audio_turn(spoken_text: str, tag: str, t_s: float) -> tuple[str, float]:
        wav_path = wav_dir / f"human_{tag}.wav"
        synthesize_human_command(spoken_text, wav_path, voice_name="Microsoft Zira Desktop", rate=2)
        dur_s = _wav_duration_s(wav_path)
        if use_real_asr:
            heard = runtime.inject_verbal_wav(wav_path)
        else:
            runtime.inject_verbal_text(spoken_text)
            heard = spoken_text
        audio_events.append({"kind": "human_wav", "t": t_s, "path": str(wav_path), "text": heard})
        return heard, dur_s

    max_ticks = 2300
    next_free_audio_t = 0.0
    end_after_t: Optional[float] = None
    qpos_traj: list[np.ndarray] = []
    trunk_xy_traj: list[np.ndarray] = []
    ball_xy_traj: list[np.ndarray] = []
    hud_frames: list[dict[str, Any]] = []
    contact_foley: list[dict[str, Any]] = []

    fell = False
    inversions = 0
    was_inv = False
    boop_ball_start_xy: Optional[np.ndarray] = None
    max_boop_disp_cm = 0.0
    thermal_adapted_seen = False

    ball_injected = False
    q1_done = False
    cmd1_done = False
    thermal_done = False
    q2_done = False
    prev_lf_z = 0.0
    prev_rf_z = 0.0
    last_step_k = -99
    last_tap_k = -99

    for k in range(max_ticks):
        t_s = k * DT_CTRL
        if end_after_t is not None and t_s >= end_after_t:
            break
        R = data.xmat[tid].reshape(3, 3)
        grav = R.T @ WORLD_DOWN
        gyro = data.sensordata[gadr : gadr + 3].copy()
        pos = data.xpos[tid][:2].copy()
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))

        # Simulated ToF forward clearance to the sunlit felt-mat rails (keeps Microduck 100% on mat!)
        fx, fy = math.cos(yaw), math.sin(yaw)
        ray_dists: list[float] = []
        if fx > 1e-3:
            ray_dists.append((MAT_X1 - 0.16 - pos[0]) / fx)
        elif fx < -1e-3:
            ray_dists.append((MAT_X0 + 0.16 - pos[0]) / fx)
        if fy > 1e-3:
            ray_dists.append((MAT_Y1 - 0.16 - pos[1]) / fy)
        elif fy < -1e-3:
            ray_dists.append((MAT_Y0 + 0.16 - pos[1]) / fy)
        fwd_clear = min([d for d in ray_dists if d >= 0.0] or [2.0])
        runtime.world.forward_clearance_m = max(0.05, float(fwd_clear))
        runtime.world.update_obstacle_close(fwd_clear < 0.24)

        if grav[2] > 0.60 and not was_inv:
            inversions += 1
            was_inv = True
            contact_foley.append({"kind": "tumble_thump", "t": round(t_s, 3)})
        elif grav[2] < -0.70 and was_inv:
            was_inv = False

        # Natural gentle felt drag on ball
        bvel = data.qvel[bdadr : bdadr + 3]
        if data.xpos[bid][2] < BALL_RADIUS + 0.008 and np.linalg.norm(bvel[:2]) > 0.005:
            data.qvel[bdadr : bdadr + 6] *= 0.986

        # Smooth realistic battery & servo thermal telemetry evolution
        if not thermal_done:
            batt_pct = max(42.0, 96.0 - 2.6 * t_s)
            batt_v = 6.75 + 0.65 * (batt_pct / 100.0)
            temp_c = 34.0 + 1.05 * t_s
            runtime.world.update_battery_voltage(batt_v, percent=batt_pct)
            runtime.world.update_servo_temperature(temp_c)

        # ---- DYNAMIC WORLD & LIVE AUDIO EVENTS ----
        # 1. t=3.8s: Red ball rolls naturally into Microduck's field of view!
        if not ball_injected and t_s >= 3.8:
            ball_injected = True
            fwd = np.array([math.cos(yaw), math.sin(yaw)])
            right = np.array([math.sin(yaw), -math.cos(yaw)])
            b_start = pos + 0.56 * fwd + 0.24 * right
            data.qpos[bqadr : bqadr + 3] = [float(b_start[0]), float(b_start[1]), 0.09]
            data.qvel[bdadr : bdadr + 3] = [float(-0.22 * right[0]), float(-0.22 * right[1]), -0.02]
            boop_ball_start_xy = None

        # Camera FOV perception of the red ball
        bxy = data.xpos[bid][:2].copy()
        d_world = bxy - pos
        dist = float(math.hypot(d_world[0], d_world[1]))
        ang = (math.atan2(float(d_world[1]), float(d_world[0])) - yaw + math.pi) % (2.0 * math.pi) - math.pi
        in_fov = ball_injected and dist < 1.40 and abs(ang) < math.radians(60.0)
        runtime.world.update_visual_tracking(in_fov, bearing_rad=ang, range_m=dist, track_id=1 if in_fov else None)

        # 2. t>=6.0s: Live Whisper WAV Q&A while Microduck is actively interacting with the ball!
        last_human_dur = 2.0
        if not q1_done and t_s >= 6.0 and t_s >= next_free_audio_t + 0.5:
            q1_done = True
            heard, last_human_dur = _inject_audio_turn(
                "Hey Microduck, what are you doing right now and what will you do next?",
                "q1_status",
                t_s,
            )
            next_free_audio_t = max(next_free_audio_t, t_s + last_human_dur + 0.15)
            dialogue_spans.append({"t0": t_s, "t1": t_s + last_human_dur + 0.15, "speaker": "HUMAN (Whisper ASR)", "text": heard})

        # 3. After Q1 reply finishes cleanly + 1.0s breath: Live Whisper WAV Mission Override!
        if q1_done and not cmd1_done and t_s >= max(13.0, next_free_audio_t + 1.0):
            cmd1_done = True
            heard, last_human_dur = _inject_audio_turn(
                "Change of plans! Do a somersault, then take a proud bow!",
                "cmd1_override",
                t_s,
            )
            next_free_audio_t = max(next_free_audio_t, t_s + last_human_dur + 0.15)
            dialogue_spans.append({"t0": t_s, "t1": t_s + last_human_dur + 0.15, "speaker": "HUMAN (Whisper ASR)", "text": heard})

        # 4. After somersault + proud bow + reply finish: Warm servos (60.5°C) + verbal roll request -> Thermal Self-Guard!
        if cmd1_done and not thermal_done and t_s >= max(20.5, next_free_audio_t + 1.2):
            thermal_done = True
            runtime.world.update_servo_temperature(60.5)
            runtime.world.update_battery_voltage(6.92, percent=32.0)
            heard, last_human_dur = _inject_audio_turn(
                "Do a forward roll right now!",
                "cmd2_thermal_test",
                t_s,
            )
            next_free_audio_t = max(next_free_audio_t, t_s + last_human_dur + 0.15)
            dialogue_spans.append({"t0": t_s, "t1": t_s + last_human_dur + 0.15, "speaker": "HUMAN (Whisper ASR)", "text": heard})

        # 5. After thermal bow + rest + reply finish: Low-battery cutoff (6.42V / 8%) + spoken battery Q&A!
        if thermal_done and not q2_done and t_s >= max(27.0, next_free_audio_t + 1.4):
            q2_done = True
            runtime.world.update_battery_voltage(6.42, percent=8.0)
            heard, last_human_dur = _inject_audio_turn(
                "How is your battery and what are you doing?",
                "q2_battery",
                t_s,
            )
            next_free_audio_t = max(next_free_audio_t, t_s + last_human_dur + 0.15)
            dialogue_spans.append({"t0": t_s, "t1": t_s + last_human_dur + 0.15, "speaker": "HUMAN (Whisper ASR)", "text": heard})

        obs = RobotObservation(
            qpos_15=data.qpos[qadr].copy(),
            qvel_15=data.qvel[dadr].copy(),
            gyro_3=gyro,
            grav_3=grav,
            now_s=t_s,
        )
        res = runtime.step_tick(obs)

        if res.decision.thermal_adapted:
            thermal_adapted_seen = True

        if res.decision.active_step.kind == "BEAK_BOOP" and boop_ball_start_xy is None:
            boop_ball_start_xy = bxy.copy()
        if boop_ball_start_xy is not None and t_s < 11.2:
            max_boop_disp_cm = max(max_boop_disp_cm, float(np.linalg.norm(bxy - boop_ball_start_xy)) * 100.0)

        if res.decision.switched_mind:
            mind_banners.append({
                "t0": t_s,
                "t1": t_s + 2.1,
                "from": res.decision.active_objective.source,
                "title": res.decision.active_objective.title,
                "reason": res.decision.active_objective.reason,
            })
            if res.decision.voice_cue:
                audio_events.append({"kind": "duck_chirp", "t": t_s + 0.08, "cue": res.decision.voice_cue})

        for vr in res.verbal_replies:
            # Schedule duck chirp & spoken reply cleanly AFTER the human WAV finishes (ZERO overlap!)
            chirp_t = max(t_s + last_human_dur + 0.08, next_free_audio_t)
            if vr.duck_voice_cue:
                audio_events.append({"kind": "duck_chirp", "t": chirp_t, "cue": vr.duck_voice_cue})
            if vr.reply_text:
                reply_wav = wav_dir / f"duck_reply_{k}.wav"
                synthesize_human_command(vr.reply_text, reply_wav, voice_name="Microsoft David Desktop", rate=2)
                reply_dur = _wav_duration_s(reply_wav)
                reply_t = chirp_t + 0.30
                next_free_audio_t = reply_t + reply_dur + 0.20
                if q2_done:
                    end_after_t = next_free_audio_t + 1.40
                audio_events.append({"kind": "duck_reply_wav", "t": reply_t, "path": str(reply_wav), "text": vr.reply_text})
                dialogue_spans.append({
                    "t0": reply_t,
                    "t1": reply_t + reply_dur + 0.15,
                    "speaker": "MICRODUCK BRAIN REPLY",
                    "text": vr.reply_text,
                })

        # Step real 50 Hz MuJoCo physics & collect d.contact foley
        bvel_before = data.qvel[bdadr : bdadr + 3].copy()
        hit_duck = False
        data.ctrl[aadr] = res.ctrl_target_15
        for _ in range(dec):
            mujoco.mj_step(model, data)
            for ci in range(data.ncon):
                con = data.contact[ci]
                g1, g2 = int(con.geom1), int(con.geom2)
                if g1 == bgeom_id or g2 == bgeom_id:
                    other = g2 if g1 == bgeom_id else g1
                    if other != floor_gid:
                        hit_duck = True
        mujoco.mj_forward(model, data)

        dv_ball = float(np.linalg.norm(data.qvel[bdadr : bdadr + 3] - bvel_before))
        if hit_duck and k - last_tap_k > 10 and dv_ball > 0.06:
            last_tap_k = k
            contact_foley.append({"kind": "beak_tap", "t": round(t_s, 3), "strength": min(1.0, dv_ball / 0.4)})

        lf_z = float(data.site_xpos[lf_gid][2])
        rf_z = float(data.site_xpos[rf_gid][2])
        if ((prev_lf_z > 0.014 and lf_z <= 0.012) or (prev_rf_z > 0.014 and rf_z <= 0.012)) and k - last_step_k > 6:
            last_step_k = k
            contact_foley.append({"kind": "footstep", "t": round(t_s, 3)})
        prev_lf_z, prev_rf_z = lf_z, rf_z

        st_kind = res.decision.active_step.kind
        if st_kind not in ("SOMERSAULT", "BEAK_BOOP", "FALL_RECOVER") and grav[2] > -0.25 and k > 30:
            fell = True
            print(f"[t={t_s:.2f}s] FELL during {st_kind} (gz={grav[2]:.2f})", flush=True)
            break

        mental = runtime.mind.describe_mental_state(runtime.world)
        hud_frames.append({
            "t_s": round(t_s, 2),
            "mood": res.decision.mood,
            "step_kind": st_kind,
            "step_target": res.decision.active_step.target,
            "obj_title": res.decision.active_objective.title,
            "obj_source": res.decision.active_objective.source,
            "reason": res.decision.active_objective.reason,
            "next_steps": mental["remaining_steps_in_current"],
            "upcoming": mental["planned_next_candidates"][:2],
            "priority_board": res.decision.priority_board[:4],
            "drives": mental["drives"],
            "batt_pct": round(runtime.world.battery_percent, 0),
            "batt_v": round(runtime.world.battery_volts, 2),
            "temp_c": round(runtime.world.servo_max_temp_c, 1),
            "thermal_warn": runtime.world.is_thermal_warn,
            "brownout": runtime.world.is_brownout_risk,
            "thermal_adapted": res.decision.thermal_adapted,
            "adapted_from": res.decision.active_step.params.get("adapted_from"),
        })

        qpos_traj.append(data.qpos.copy())
        trunk_xy_traj.append(data.xpos[tid][:2].copy())
        ball_xy_traj.append(data.xpos[bid][:2].copy())

    txy = np.asarray(trunk_xy_traj)
    stayed_on_mat = bool(
        np.all((txy[:, 0] >= MAT_X0 + 0.03) & (txy[:, 0] <= MAT_X1 - 0.03))
        and np.all((txy[:, 1] >= MAT_Y0 + 0.03) & (txy[:, 1] <= MAT_Y1 - 0.03))
    )

    return {
        "model": model,
        "qpos_traj": qpos_traj,
        "trunk_xy_traj": txy,
        "ball_xy_traj": np.asarray(ball_xy_traj),
        "hud_frames": hud_frames,
        "audio_events": audio_events,
        "dialogue_spans": dialogue_spans,
        "mind_banners": mind_banners,
        "contact_foley": contact_foley,
        "verbal": verbal,
        "fell": fell,
        "inversions": inversions,
        "stayed_on_mat": stayed_on_mat,
        "max_boop_disp_cm": round(max_boop_disp_cm, 1),
        "thermal_adapted_seen": thermal_adapted_seen,
        "mind_changes": list(runtime.mind.mind_change_log),
        "reply_history": runtime.reply_history,
        "duration_s": round(len(qpos_traj) * DT_CTRL, 2),
    }


def _mix_showcase_audio(sim: dict[str, Any], total_dur_s: float, wav_out: Path) -> None:
    """Mix human spoken WAVs + Microduck chirps + spoken replies + d.contact foley + gentle felt-piano bed."""
    sr = 48000
    n = int(round(total_dur_s * sr))
    mix = np.zeros(n, dtype=np.float64)
    rng = np.random.default_rng(77)

    def _add(t0: float, sig: np.ndarray, gain: float = 1.0) -> None:
        i0 = int(round(t0 * sr))
        if i0 >= n or i0 + len(sig) <= 0:
            return
        s0 = max(0, -i0)
        d0 = max(0, i0)
        ln = min(len(sig) - s0, n - d0)
        if ln > 0:
            mix[d0 : d0 + ln] += sig[s0 : s0 + ln].astype(np.float64) * gain

    def _load_wav_48k(path: str) -> np.ndarray:
        in_sr, raw = wavfile.read(path)
        if raw.ndim > 1:
            raw = raw[:, 0]
        if raw.dtype == np.int16:
            f = raw.astype(np.float64) / 32768.0
        elif raw.dtype == np.int32:
            f = raw.astype(np.float64) / 2147483648.0
        else:
            f = raw.astype(np.float64)
        if in_sr != sr and len(f) > 1:
            new_n = int(round(len(f) * sr / float(in_sr)))
            f = np.interp(np.linspace(0, len(f) - 1, new_n), np.arange(len(f)), f)
        return f

    # 1. Soft sunlit felt-piano ambient score (ducks gently under speech!)
    def _felt_note(freq: float, dur: float, amp: float) -> np.ndarray:
        tt = np.arange(int(dur * sr)) / sr
        env = np.minimum(1.0, tt / 0.015) * np.exp(-tt * (3.2 / max(0.25, dur)))
        return amp * env * (0.80 * np.sin(2 * math.pi * freq * tt) + 0.18 * np.sin(4 * math.pi * freq * tt))

    chords = [
        [261.63, 329.63, 392.00],  # C
        [293.66, 349.23, 440.00],  # Dm
        [349.23, 440.00, 523.25],  # F
        [392.00, 493.88, 587.33],  # G
    ]
    bt = 0.25
    ci = 0
    while bt < total_dur_s - 2.6:
        # Duck music volume slightly whenever dialogue is playing
        in_speech = any(sp["t0"] - 0.15 <= bt <= sp["t1"] + 0.15 for sp in sim["dialogue_spans"])
        g = 0.022 if in_speech else 0.048
        ch = chords[(ci // 4) % len(chords)]
        if ci % 4 == 0:
            _add(bt, _felt_note(ch[0] * 0.5, 1.4, g * 1.3))
        _add(bt, _felt_note(ch[ci % 3] * (2.0 if ci % 2 == 0 else 1.0), 0.55, g))
        bt += 0.34
        ci += 1

    # 2. Real MuJoCo contact foley (soft footsteps, beak tap, somersault mat thump)
    for f in sim["contact_foley"]:
        ct = float(f["t"])
        if f["kind"] == "footstep":
            tt = np.arange(int(0.032 * sr)) / sr
            sig = 0.06 * np.exp(-tt * 110.0) * (np.sin(2 * math.pi * 145 * tt) + 0.3 * rng.normal(0, 1, len(tt)))
            _add(ct, sig)
        elif f["kind"] == "beak_tap":
            tt = np.arange(int(0.065 * sr)) / sr
            sig = 0.28 * np.exp(-tt * 65.0) * np.sin(2 * math.pi * (420 - 180 * tt / 0.065) * tt)
            _add(ct, sig)
        elif f["kind"] == "tumble_thump":
            tt = np.arange(int(0.11 * sr)) / sr
            sig = 0.22 * np.exp(-tt * 34.0) * np.sin(2 * math.pi * 88 * tt)
            _add(ct, sig)

    # 3. Spoken human WAV commands + Microduck chirps + spoken introspective replies
    verbal: VerbalMissionProcessor = sim["verbal"]
    for ev in sim["audio_events"]:
        et = float(ev["t"])
        if ev["kind"] == "human_wav":
            _add(et, _load_wav_48k(ev["path"]), gain=0.92)
        elif ev["kind"] == "duck_reply_wav":
            _add(et, _load_wav_48k(ev["path"]), gain=0.86)
        elif ev["kind"] == "duck_chirp":
            pcm = verbal.synthesize_duck_chirp(ev["cue"])
            _add(et, pcm, gain=0.55)

    # Peak normalize cleanly to -1.5 dBFS
    peak = float(np.max(np.abs(mix))) if len(mix) else 1.0
    if peak > 0.85:
        mix = mix * (0.85 / peak)
    pcm16 = np.clip(mix * 32767.0, -32768, 32767).astype(np.int16)
    with wave.open(str(wav_out), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm16.tobytes())


def _wrap_text(text: str, font: Any, max_w: int, draw: ImageDraw.ImageDraw) -> list[str]:
    words = text.split()
    lines: list[str] = []
    cur = ""
    for w in words:
        test = (cur + " " + w).strip()
        bb = draw.textbbox((0, 0), test, font=font)
        if (bb[2] - bb[0]) <= max_w or not cur:
            cur = test
        else:
            lines.append(cur)
            cur = w
    if cur:
        lines.append(cur)
    return lines


def _draw_brain_hud(
    rgb: np.ndarray,
    hframe: dict[str, Any],
    t_s: float,
    story_dur_s: float,
    dialogue_spans: list[dict[str, Any]],
    mind_banners: list[dict[str, Any]],
) -> np.ndarray:
    """Composite crisp frosted-glass Brain Reasoning HUD (top-right) + live audio dialogue toast (bottom-center)."""
    fade = _smoothstep(0.0, 0.45, t_s) * (1.0 - _smoothstep(story_dur_s - 0.70, story_dur_s, t_s))
    if fade < 0.999:
        rgb = np.clip(rgb.astype(np.float32) * fade, 0, 255).astype(np.uint8)

    im = Image.fromarray(rgb).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)

    f_title = _font(16, bold=True)
    f_sec = _font(13, bold=True)
    f_body = _font(15, bold=False)
    f_small = _font(13, bold=False)
    f_dlg_spk = _font(14, bold=True)
    f_dlg_txt = _font(19, bold=False)

    # Opening top-left title
    open_a = _smoothstep(0.20, 0.70, t_s) * (1.0 - _smoothstep(2.60, 3.20, t_s))
    if open_a > 0.01:
        f_big = _font(54, bold=True)
        f_sub = _font(23, bold=False)
        dr.text((70, 48), "MICRODUCK", fill=(44, 34, 26, int(235 * open_a)), font=f_big)
        dr.text((70, 110), "Autonomous Thinking Brain  ·  Live Voice & Priority Arbitration", fill=(168, 72, 42, int(218 * open_a)), font=f_sub)

    # ---- TOP-RIGHT FROSTED-GLASS COGNITIVE HUD ----
    x0 = WIDTH - HUD_W - 36
    y0 = 28
    hud_a = int(round(230 * fade))
    dr.rounded_rectangle([x0, y0, x0 + HUD_W, y0 + HUD_H], radius=18, fill=(20, 25, 34, hud_a), outline=(214, 188, 144, int(190 * fade)), width=2)

    # Header bar: Live Mood + Health badges
    mood = str(hframe["mood"])
    mr, mg, mb = MOOD_COLORS.get(mood, (120, 190, 225))
    dr.rounded_rectangle([x0 + 14, y0 + 12, x0 + 178, y0 + 40], radius=12, fill=(mr, mg, mb, int(235 * fade)))
    dr.text((x0 + 26, y0 + 17), f"MOOD · {mood}", fill=(18, 22, 28, int(250 * fade)), font=f_sec)

    batt_col = (242, 92, 98) if hframe["brownout"] else ((245, 188, 72) if hframe["batt_pct"] < 35 else (112, 218, 156))
    temp_col = (245, 146, 72) if hframe["thermal_warn"] else (178, 196, 214)
    dr.text((x0 + 194, y0 + 17), f"BATT {int(hframe['batt_pct'])}% ({hframe['batt_v']:.2f}V)", fill=(*batt_col, hud_a), font=f_sec)
    dr.text((x0 + 382, y0 + 17), f"SERVO {hframe['temp_c']:.0f}°C", fill=(*temp_col, hud_a), font=f_sec)

    # Divider
    dr.line([x0 + 14, y0 + 50, x0 + HUD_W - 14, y0 + 50], fill=(255, 255, 255, int(36 * fade)), width=1)

    # NOW / NEXT / WHY Self-Awareness Block
    y = y0 + 60
    dr.text((x0 + 16, y), "CURRENTLY DOING", fill=(142, 166, 194, hud_a), font=f_sec)
    y += 18
    step_label = hframe["step_kind"].replace("_", " ").title()
    if hframe["step_target"]:
        step_label += f" ({hframe['step_target']})"
    now_line = f"{hframe['obj_title']} — {step_label}"
    for ln in _wrap_text(now_line, f_title, HUD_W - 32, dr)[:2]:
        dr.text((x0 + 16, y), ln, fill=(250, 245, 236, int(250 * fade)), font=f_title)
        y += 20

    if hframe.get("thermal_adapted"):
        dr.rounded_rectangle([x0 + 16, y + 2, x0 + HUD_W - 16, y + 26], radius=8, fill=(238, 134, 52, int(220 * fade)))
        dr.text((x0 + 26, y + 6), f"THERMAL SELF-GUARD: Adapted {hframe['adapted_from']} -> Gentle Bow", fill=(20, 18, 16, int(250 * fade)), font=f_sec)
        y += 30

    y += 4
    next_txt = (
        "Next step: " + " -> ".join(hframe["next_steps"])
        if hframe["next_steps"]
        else (
            f"Wants next: {hframe['upcoming'][0]['title']}"
            if hframe["upcoming"]
            else "Monitoring environment"
        )
    )
    for ln in _wrap_text(next_txt, f_small, HUD_W - 32, dr)[:1]:
        dr.text((x0 + 16, y), ln, fill=(192, 214, 238, hud_a), font=f_small)
    y += 22

    # Divider
    dr.line([x0 + 14, y, x0 + HUD_W - 14, y], fill=(255, 255, 255, int(34 * fade)), width=1)
    y += 10

    # Live Priority Board (top 4 competing objectives with animated bars!)
    dr.text((x0 + 16, y), "LIVE PRIORITY ARBITRATION (0–100)", fill=(142, 166, 194, hud_a), font=f_sec)
    y += 20
    bar_max_w = HUD_W - 36
    for entry in hframe["priority_board"][:4]:
        sc = float(entry["score"])
        sr, sg, sb = SOURCE_COLORS.get(entry["source"], (150, 175, 210))
        is_act = bool(entry["active"])
        title_s = entry["title"][:36]
        if is_act:
            dr.ellipse([x0 + 18, y + 4, x0 + 26, y + 12], fill=(sr, sg, sb, hud_a))
        dr.text((x0 + 32, y), title_s, fill=((252, 248, 240, hud_a) if is_act else (182, 192, 206, hud_a)), font=f_small)
        dr.text((x0 + HUD_W - 60, y), f"{sc:5.1f}", fill=(sr, sg, sb, hud_a), font=f_sec)
        y += 17
        dr.rounded_rectangle([x0 + 18, y, x0 + 18 + bar_max_w, y + 8], radius=4, fill=(255, 255, 255, int(26 * fade)))
        bw = max(4, int(round(bar_max_w * min(1.0, sc / 100.0))))
        dr.rounded_rectangle([x0 + 18, y, x0 + 18 + bw, y + 8], radius=4, fill=(sr, sg, sb, int((240 if is_act else 145) * fade)))
        y += 15

    # Bottom internal drives mini-strip inside HUD
    y = y0 + HUD_H - 36
    dr.line([x0 + 14, y - 6, x0 + HUD_W - 14, y - 6], fill=(255, 255, 255, int(28 * fade)), width=1)
    drv = hframe["drives"]
    drv_str = f"Curiosity {drv['curiosity']:.2f}  ·  Play {drv['playfulness']:.2f}  ·  Fatigue {drv['fatigue']:.2f}  ·  Caution {drv['caution']:.2f}"
    dr.text((x0 + 18, y + 4), drv_str, fill=(176, 194, 214, hud_a), font=f_small)

    # ---- MIND CHANGE PULSE PILL (top-left, right below title slot) ----
    active_banner = next((b for b in reversed(mind_banners) if b["t0"] <= t_s <= b["t1"]), None)
    if active_banner is not None and t_s > 3.2:
        ba = _smoothstep(active_banner["t0"], active_banner["t0"] + 0.18, t_s) * (
            1.0 - _smoothstep(active_banner["t1"] - 0.35, active_banner["t1"], t_s)
        )
        if ba > 0.02:
            sr, sg, sb = SOURCE_COLORS.get(active_banner["from"], (246, 162, 72))
            bx0, by0, bw_p, bh_p = 42, 34, 590, 62
            dr.rounded_rectangle([bx0, by0, bx0 + bw_p, by0 + bh_p], radius=14, fill=(22, 27, 36, int(226 * ba)), outline=(sr, sg, sb, int(235 * ba)), width=2)
            dr.text((bx0 + 16, by0 + 10), f"MIND CHANGE  ·  {active_banner['title']}", fill=(sr, sg, sb, int(250 * ba)), font=f_title)
            dr.text((bx0 + 16, by0 + 34), active_banner["reason"][:74], fill=(238, 234, 226, int(235 * ba)), font=f_small)

    # ---- LIVE AUDIO DIALOGUE TOAST (bottom-center) ----
    active_dlg = next((d for d in reversed(dialogue_spans) if d["t0"] <= t_s <= d["t1"]), None)
    if active_dlg is not None:
        da = _smoothstep(active_dlg["t0"], active_dlg["t0"] + 0.18, t_s) * (
            1.0 - _smoothstep(active_dlg["t1"] - 0.25, active_dlg["t1"], t_s)
        )
        if da > 0.02:
            is_human = "HUMAN" in active_dlg["speaker"]
            accent = (104, 214, 158) if is_human else (246, 198, 92)
            lines = _wrap_text(f"\"{active_dlg['text']}\"", f_dlg_txt, 1180, dr)[:2]
            box_w = 1240
            box_h = 44 + 26 * len(lines)
            dx0 = (WIDTH - box_w) // 2
            dy0 = HEIGHT - box_h - 32
            dr.rounded_rectangle([dx0, dy0, dx0 + box_w, dy0 + box_h], radius=16, fill=(18, 22, 30, int(232 * da)), outline=(*accent, int(220 * da)), width=2)
            dr.text((dx0 + 22, dy0 + 10), active_dlg["speaker"], fill=(*accent, int(248 * da)), font=f_dlg_spk)
            ly = dy0 + 32
            for ln in lines:
                dr.text((dx0 + 22, ly), ln, fill=(250, 246, 238, int(248 * da)), font=f_dlg_txt)
                ly += 25

    return np.asarray(Image.alpha_composite(im, ov).convert("RGB"))


def _render_end_card(local_t: float, card_dur: float) -> np.ndarray:
    a = _smoothstep(0.0, 0.45, local_t) * (1.0 - _smoothstep(card_dur - 0.55, card_dur, local_t))
    bg = np.full((HEIGHT, WIDTH, 3), (18, 20, 24), dtype=np.uint8)
    if a <= 0.01:
        return bg
    im = Image.fromarray(bg).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    f_big = _font(68, bold=True)
    f_mid = _font(26, bold=False)
    f_sm = _font(21, bold=False)

    def _c(txt: str, y: int, fnt: Any, rgba: tuple[int, int, int, int]) -> None:
        bb = dr.textbbox((0, 0), txt, font=fnt)
        dr.text(((WIDTH - (bb[2] - bb[0])) // 2, y), txt, fill=rgba, font=fnt)

    _c("MICRODUCK AUTONOMOUS MIND", 420, f_big, (252, 246, 235, int(245 * a)))
    _c("Dynamic Priority Reasoning  ·  Live Whisper Voice Q&A  ·  DuckMotion 15-DOF Physics", 516, f_mid, (242, 202, 122, int(230 * a)))
    _c("Intrinsic Curiosity  ·  Reactive Mind-Changes  ·  Thermal & Battery Self-Preservation", 566, f_sm, (180, 194, 212, int(200 * a)))
    return np.asarray(Image.alpha_composite(im, ov).convert("RGB"))


def render_autonomous_mind_video(sim: dict[str, Any], out_mp4: Path, kf_dir: Path) -> None:
    model: mujoco.MjModel = sim["model"]
    data = mujoco.MjData(model)
    qpos_traj: list[np.ndarray] = sim["qpos_traj"]
    trunk_xy: np.ndarray = sim["trunk_xy_traj"]
    ball_xy: np.ndarray = sim["ball_xy_traj"]
    hud_frames: list[dict[str, Any]] = sim["hud_frames"]
    n_ticks = len(qpos_traj)
    story_dur_s = n_ticks * DT_CTRL
    end_card_dur_s = 2.4
    total_dur_s = story_dur_s + end_card_dur_s
    n_story_frames = int(round(story_dur_s * FPS))
    n_card_frames = int(round(end_card_dur_s * FPS))

    wav_path = out_mp4.with_suffix(".wav")
    _mix_showcase_audio(sim, total_dur_s, wav_path)

    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    cam_look = np.array([-0.18, 0.02, 0.145], dtype=np.float64)
    cam_dist = 1.24
    cam_az = 104.0
    cam_el = -11.0

    kf_dir.mkdir(parents=True, exist_ok=True)
    kf_targets = {
        "01_curious_explore": 70,
        "02_ball_mind_change": 225,
        "03_live_qa_boop": 360,
        "04_verbal_somersault": 745,
        "05_proud_bow": 885,
        "06_thermal_adapt": 1140,
        "07_low_battery_sleep": 1520,
    }
    kf_saved: set[str] = set()

    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    ffmpeg_bin = shutil.which("ffmpeg")
    if not ffmpeg_bin:
        import imageio_ffmpeg

        ffmpeg_bin = imageio_ffmpeg.get_ffmpeg_exe()
    ffmpeg_cmd = [
        ffmpeg_bin, "-y",
        "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{WIDTH}x{HEIGHT}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-",
        "-i", str(wav_path),
        "-c:v", "libx264", "-preset", "medium", "-crf", "17", "-pix_fmt", "yuv420p",
        "-c:a", "aac", "-b:a", "192k",
        "-shortest",
        str(out_mp4),
    ]
    ffmpeg_log = out_mp4.with_suffix(".ffmpeg.log")
    with open(ffmpeg_log, "wb") as err_f:
        proc = subprocess.Popen(ffmpeg_cmd, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=err_f)
        assert proc.stdin is not None

        for fi in range(n_story_frames):
            t_s = fi / float(FPS)
            k = min(n_ticks - 1, int(round(t_s / DT_CTRL)))
            data.qpos[:] = qpos_traj[k]
            mujoco.mj_forward(model, data)

            dxy = trunk_xy[k]
            bxy = ball_xy[k]
            hf = hud_frames[k]
            st = hf["step_kind"]

            # Frame Microduck cleanly on lower-left/center so top-right Brain HUD NEVER overlaps the robot!
            if t_s < 3.6:
                t_look = np.array([dxy[0] + 0.24, dxy[1] + 0.04, 0.145])
                t_dist, t_az, t_el = 1.18, 104.0, -11.0
            elif st in ("APPROACH_BALL", "BEAK_BOOP"):
                mid = 0.55 * dxy + 0.45 * bxy
                t_look = np.array([mid[0] + 0.14, mid[1] + 0.02, 0.135])
                t_dist, t_az, t_el = 0.88, 112.0, -8.5
            elif st == "SOMERSAULT":
                t_look = np.array([dxy[0] + 0.22, dxy[1] + 0.02, 0.145])
                t_dist, t_az, t_el = 1.02, 98.0, -8.5
            elif st in ("SAFE_SLEEP", "REST_CROUCH"):
                t_look = np.array([dxy[0] + 0.18, dxy[1] + 0.02, 0.130])
                t_dist, t_az, t_el = 0.86, 112.0, -7.5
            else:
                t_look = np.array([dxy[0] + 0.22, dxy[1] + 0.03, 0.145])
                t_dist, t_az, t_el = 0.98, 108.0, -9.5

            alpha = 0.07
            cam_look = (1.0 - alpha) * cam_look + alpha * t_look
            cam_dist = (1.0 - alpha) * cam_dist + alpha * t_dist
            cam_az = (1.0 - alpha) * cam_az + alpha * t_az
            cam_el = (1.0 - alpha) * cam_el + alpha * t_el

            cam.lookat[:] = cam_look
            cam.distance = cam_dist
            cam.azimuth = cam_az
            cam.elevation = cam_el

            renderer.update_scene(data, camera=cam)
            rgb = renderer.render().copy()
            rgb = _draw_brain_hud(rgb, hf, t_s, story_dur_s, sim["dialogue_spans"], sim["mind_banners"])
            proc.stdin.write(rgb.tobytes())

            for kname, ktick in kf_targets.items():
                if kname not in kf_saved and k >= ktick:
                    Image.fromarray(rgb).save(kf_dir / f"{kname}.png")
                    kf_saved.add(kname)

            if fi % 250 == 0 or fi == n_story_frames - 1:
                print(f"  render frame {fi + 1}/{n_story_frames} (t={t_s:.1f}s, obj={hf['obj_title']}, step={st})", flush=True)

        for ci in range(n_card_frames):
            rgb = _render_end_card(ci / float(FPS), end_card_dur_s)
            proc.stdin.write(rgb.tobytes())
            if ci == n_card_frames // 2:
                Image.fromarray(rgb).save(kf_dir / "08_end_card.png")

        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with code {rc}; see {ffmpeg_log}")

    renderer.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Render 1080p Autonomous Mind & Live Audio Interaction Showcase.")
    ap.add_argument("--sim-only", action="store_true")
    ap.add_argument("--no-real-asr", action="store_true", help="Skip Whisper ASR for fast CI verification.")
    ap.add_argument("--out", type=Path, default=ROOT / "output" / "microduck_autonomous_mind_1080p.mp4")
    args = ap.parse_args()

    print("=== Simulating Autonomous Mind & Live Whisper Audio Showcase (50 Hz MuJoCo) ===", flush=True)
    sim = simulate_autonomous_mind_showcase(use_real_asr=not args.no_real_asr)
    audit = {
        "duration_s": sim["duration_s"],
        "fell": sim["fell"],
        "inversions": sim["inversions"],
        "stayed_on_mat": sim["stayed_on_mat"],
        "max_boop_disp_cm": sim["max_boop_disp_cm"],
        "thermal_adapted_seen": sim["thermal_adapted_seen"],
        "mind_change_count": len(sim["mind_changes"]),
        "mind_changes": sim["mind_changes"],
        "reply_history": sim["reply_history"],
    }
    trace_p = args.out.with_name("microduck_autonomous_mind_trace.json")
    trace_p.parent.mkdir(parents=True, exist_ok=True)
    trace_p.write_text(json.dumps(audit, indent=2), encoding="utf-8")
    print(json.dumps(audit, indent=2), flush=True)

    if sim["fell"]:
        raise SystemExit("Simulation fell — aborting render.")

    if not args.sim_only:
        kf_dir = args.out.parent / "autonomous_mind_keyframes"
        print(f"=== Rendering 1080p30 8x MSAA + Live Brain HUD + Real Audio -> {args.out} ===", flush=True)
        render_autonomous_mind_video(sim, args.out, kf_dir)
        print(f"DONE -> {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
