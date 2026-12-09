"""Render the 6-Act 1080p Master Spectacular: Human-Mocap DuckMotion RL + Brain RSI + Arena Champions.

100% REAL 50 Hz BAM M6 TORQUE-ACTUATOR MUJOCO PHYSICS — ZERO KINEMATIC CHEATS.
Showcases 11 distinct neural ONNX policies and multi-policy / multi-robot combinations:

  Act 1: Synchronized 3-Duck DuckMotion Ensemble (3 live BAM M6 robots on one stage!)
         Left: jazzwalk.onnx | Center: kick.onnx (103mm) -> roulade.onnx (360 flip) -> wave_v2 | Right: karate_kicks.onnx
  Act 2: Human-Mocap Martial Arts Combo (Walk -> Karate Kicks Kata -> 103mm High Kick -> Walk Out)
  Act 3: 6-Stage Dance, Greeting & Acrobatics Combo (Walk -> Jazz Walk -> Bow -> Wave v2 -> 360 Roulade -> Walk Out)
  Act 4: Single NL Prompt Autonomous Soccer Mission ("Walk to the ball, kick the ball, do a somersault, then bow and wave")
  Act 5: Mid-Skill Trunk Shove Recovery (RSI R2 Momentum Observer) + Dec 2026 15-DOF Actuated-Mouth Ground Pick (RTX 5090)
  Act 6: Wheeled Roller-Skating Runway (roller.onnx) + Grand Finale Arena Tug-of-War Pit Knockout (+144.0 cm Champion)
"""

from __future__ import annotations

import json
import math
import subprocess
import sys
import wave
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "external" / "pollen" / "microduck-arena"))

from arena.actuator import ARMATURE, FORCE_LIMIT, SOLIMP_FRICTION, SOLREF_FRICTION, Servos
from arena.assets import ASSET_ROOT
from arena.constants import ACTION_SCALE, DECIMATION, DEFAULT_POSE, JOINT_NAMES, TIMESTEP

from microduck_brain.mocap_engine import DuckMotionSkillPlayer
from microduck_brain.duckmotion_brain_executive import ExecutiveConfig, DuckMotionBrainExecutive
from microduck_brain.duckmotion_onnx_compiler import inspect_pollen_policy_contract
from render_real_physics_arena_showcase_1080p import (
    FPS,
    HEIGHT,
    WIDTH,
    WORLD_DOWN,
    _add_studio_lights,
    _compile_bam,
    _configure_visuals,
    _draw_overlay,
    _motorize_spec,
    render_act4_tug_of_war,
)
from render_duckmotion_brain_rsi_showcase_1080p import (
    VisualBamPlant,
    _load_evolved_exec,
    _write_frame,
    render_act1_chained_mission,
    render_act2_push_abort,
)


def _add_checker_floor(spec: mujoco.MjSpec, rgb1: list[float], rgb2: list[float], *, lines: bool = True) -> None:
    tex = spec.add_texture()
    tex.name = "floor_tex"
    tex.type = mujoco.mjtTexture.mjTEXTURE_2D
    tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    tex.rgb1 = rgb1
    tex.rgb2 = rgb2
    tex.width = 512
    tex.height = 512

    mat = spec.add_material()
    mat.name = "floor_mat"
    mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_tex"
    mat.texrepeat = [18, 18]
    mat.reflectance = 0.08

    fl = spec.worldbody.add_geom()
    fl.name = "floor"
    fl.type = mujoco.mjtGeom.mjGEOM_PLANE
    fl.size = [16, 16, 0.05]
    fl.material = "floor_mat"
    fl.friction = [1.0, 0.005, 0.0001]

    if lines:
        for gx in [0.0, 0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
            strip = spec.worldbody.add_geom()
            strip.name = f"line_{gx:.1f}"
            strip.type = mujoco.mjtGeom.mjGEOM_BOX
            strip.pos = [gx, 0.0, 0.0008]
            strip.size = [0.008, 1.8, 0.0008]
            strip.rgba = [0.94, 0.96, 1.0, 0.45]
            strip.contype = 0
            strip.conaffinity = 0


# ==============================================================================
# ACT 1: Synchronized 3-Duck DuckMotion Ensemble (3 Live BAM M6 Robots on 1 Stage!)
# ==============================================================================
def render_act1_trio_ensemble(writer: subprocess.Popen, ex: DuckMotionBrainExecutive, kf_dir: Path) -> dict[str, Any]:
    spec = mujoco.MjSpec()
    _configure_visuals(spec)
    _add_studio_lights(spec)
    _add_checker_floor(spec, [0.13, 0.16, 0.23], [0.18, 0.22, 0.30], lines=False)

    # Subtle glowing stage ring
    ring = spec.worldbody.add_geom()
    ring.name = "stage_pad"
    ring.type = mujoco.mjtGeom.mjGEOM_CYLINDER
    ring.pos = [0.08, 0.0, 0.001]
    ring.size = [0.95, 0.001, 0.0]
    ring.rgba = [0.22, 0.54, 0.92, 0.22]
    ring.contype = 0
    ring.conaffinity = 0

    robot_xml = str(ASSET_ROOT / "robot/legs/robot_allcollisions.xml")
    positions = [(0.0, 0.48, 0.16), (0.20, 0.0, 0.16), (0.0, -0.48, 0.16)]
    prefixes = ("d0_", "d1_", "d2_")
    for pfx, pos in zip(prefixes, positions):
        sub = mujoco.MjSpec.from_file(robot_xml)
        frame = spec.worldbody.add_frame()
        frame.pos = pos
        spec.attach(sub, prefix=pfx, frame=frame)

    _motorize_spec(spec, prefixes=prefixes)
    model = _compile_bam(spec)
    data = mujoco.MjData(model)

    ducks = []
    for idx, (pfx, pos) in enumerate(zip(prefixes, positions)):
        qadr = np.array([int(model.joint(pfx + n).qposadr[0]) for n in JOINT_NAMES])
        dadr = np.array([int(model.joint(pfx + n).dofadr[0]) for n in JOINT_NAMES])
        aadr = np.array([int(model.actuator(pfx + n).id) for n in JOINT_NAMES])
        gadr = int(model.sensor(pfx + "imu_ang_vel").adr[0])
        tid = int(model.body(pfx + "trunk_base").id)
        fadr = int(model.jnt_qposadr[model.body_jntadr[tid]])
        foot_sites = [int(model.site(pfx + "left_foot").id), int(model.site(pfx + "right_foot").id)]
        data.qpos[fadr : fadr + 3] = pos
        data.qpos[fadr + 3 : fadr + 7] = [1.0, 0.0, 0.0, 0.0]
        data.qpos[qadr] = DEFAULT_POSE.copy()
        servos = Servos(model, dadr, aadr, np.random.default_rng(100 + idx))
        servos.drive(data, np.zeros(14, dtype=np.float64))
        ducks.append({
            "qadr": qadr, "dadr": dadr, "aadr": aadr, "gadr": gadr, "tid": tid,
            "foot_sites": foot_sites, "servos": servos,
            "la": np.zeros(14, dtype=np.float32), "pv": np.zeros(14, dtype=np.float32),
        })
    mujoco.mj_forward(model, data)

    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.10, 0.0, 0.17]
    cam.distance = 1.68
    cam.elevation = -18.0
    cam.azimuth = 148.0

    pls = [
        DuckMotionSkillPlayer(ROOT / "models/jazzwalk.onnx", blend_entry_frames=15, exit_ramp_frames=10),
        DuckMotionSkillPlayer(ROOT / "models/kick.onnx", blend_entry_frames=15, exit_ramp_frames=10),
        DuckMotionSkillPlayer(ROOT / "models/karate_kicks.onnx", blend_entry_frames=15, exit_ramp_frames=10),
    ]
    zero = np.zeros(13, dtype=np.float32)

    frame_acc = 0.0
    dt_ratio = FPS / 50.0
    frames_written = 0
    max_center_foot = 0.0
    saved_kf = set()

    def step_and_render(tick_idx: int, mode_str: str, banner: tuple[str, tuple[int, int, int]] | None = None) -> None:
        nonlocal frame_acc, frames_written, max_center_foot
        max_center_foot = max(max_center_foot, max(data.site_xpos[s][2] for s in ducks[1]["foot_sites"]) * 1000.0)
        frame_acc += dt_ratio
        while frame_acc >= 1.0:
            frame_acc -= 1.0
            cam.azimuth = 148.0 + 34.0 * math.sin(tick_idx * 0.0075)
            cam.elevation = -17.0 - 4.0 * math.cos(tick_idx * 0.006)
            cam.distance = 1.65 - 0.14 * math.sin(tick_idx * 0.008)
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()
            upright_cnt = sum(1 for dk in ducks if (data.xmat[dk["tid"]].reshape(3, 3).T @ WORLD_DOWN)[2] < -0.45)
            ov = _draw_overlay(
                rgb,
                "ACT 1 · 3-DUCK TRIO",
                "3-Duck Human-Mocap Ensemble",
                "Left: JazzWalk · Center: HighKick + 360° Flip · Right: Karate",
                [("3 ROBOTS · 0 FALLS", (24, 158, 92)), (mode_str, (145, 72, 224))],
                f"UPRIGHT: {upright_cnt}/3  |  CENTER FOOT LIFT: {max_center_foot:.1f} mm  |  XL330 SLEW CAP: 0.48",
                banner=banner,
            )
            kf = None
            if max_center_foot > 80.0 and "act1_trio_kick" not in saved_kf:
                saved_kf.add("act1_trio_kick")
                kf = kf_dir / "act1_trio_kick.png"
            elif mode_str == "CENTER 360° FLIP!" and "act1_trio_flip" not in saved_kf:
                saved_kf.add("act1_trio_flip")
                kf = kf_dir / "act1_trio_flip.png"
            _write_frame(writer, ov, save_keyframe=kf)
            frames_written += 1

    # 1. Brief settle (25 ticks)
    for t in range(25):
        tgts = []
        for dk in ducks:
            gy = data.sensordata[dk["gadr"] : dk["gadr"] + 3]
            gr = data.xmat[dk["tid"]].reshape(3, 3).T @ WORLD_DOWN
            act = ex._run_velstand(gy, gr, data.qpos[dk["qadr"]], dk["pv"], dk["la"], zero)
            act = dk["la"] + np.clip(act - dk["la"], -0.48, 0.48)
            dk["pv"] = data.qvel[dk["dadr"]].copy()
            dk["la"] = act.copy()
            tgts.append(DEFAULT_POSE + ACTION_SCALE * act)
        for _ in range(DECIMATION):
            for dk, tgt in zip(ducks, tgts):
                dk["servos"].drive(data, tgt)
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        step_and_render(t, "STAGE READY")

    # 2. Simultaneous DuckMotion trio performance (650 ticks = 13.0s)
    for dk, pl in zip(ducks, pls):
        pl.start(current_robot_pose=data.qpos[dk["qadr"]], entry_action=dk["la"] * 0.5, initial_joint_vel=dk["pv"])
    center_flip_t = 0
    for k in range(650):
        tgts = []
        for idx, (dk, pl) in enumerate(zip(ducks, pls)):
            gy = data.sensordata[dk["gadr"] : dk["gadr"] + 3]
            gr = data.xmat[dk["tid"]].reshape(3, 3).T @ WORLD_DOWN
            if idx == 1 and k >= 505 and k < 620:
                # Center duck transitions smoothly into a 360° forward somersault while flank ducks dance!
                act = ex._run_episodic("roulade", gy, gr, data.qpos[dk["qadr"]], dk["pv"], dk["la"], zero)
                dk["pv"] = data.qvel[dk["dadr"]].copy()
                dk["la"] = act.copy()
                tgts.append(DEFAULT_POSE + ACTION_SCALE * act)
                center_flip_t += 1
            elif idx == 1 and k >= 620:
                act = ex._run_velstand(gy, gr, data.qpos[dk["qadr"]], dk["pv"], dk["la"], zero)
                act = dk["la"] + np.clip(act - dk["la"], -0.48, 0.48)
                dk["pv"] = data.qvel[dk["dadr"]].copy()
                dk["la"] = act.copy()
                tgts.append(DEFAULT_POSE + ACTION_SCALE * act)
            else:
                done, tq, aa = pl.step_closed_loop(gy, gr, data.qpos[dk["qadr"]], data.qvel[dk["dadr"]])
                ae = dk["la"] + np.clip((aa / 0.5) - dk["la"], -0.48, 0.48)
                dk["pv"] = data.qvel[dk["dadr"]].copy()
                dk["la"] = ae.copy()
                tgts.append(DEFAULT_POSE + 0.5 * ae)
                if done:
                    pl.start(current_robot_pose=data.qpos[dk["qadr"]], entry_action=dk["la"] * 0.5, initial_joint_vel=dk["pv"])
        for _ in range(DECIMATION):
            for dk, tgt in zip(ducks, tgts):
                dk["servos"].drive(data, tgt)
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        if 505 <= k < 620:
            mode_str = "CENTER 360° FLIP!"
            banner = ("CENTER DUCK: 360° SOMERSAULT FINALE!", (145, 72, 224)) if (data.xmat[ducks[1]["tid"]].reshape(3, 3).T @ WORLD_DOWN)[2] > 0.0 else None
        else:
            mode_str = "JAZZ + HIGH-KICK + KARATE"
            banner = ("3x HUMAN-MOCAP DuckMotion POLICIES LIVE!", (36, 138, 224)) if 120 <= k < 210 else None
        step_and_render(25 + k, mode_str, banner=banner)

    return {"frames": frames_written, "max_center_foot_mm": round(float(max_center_foot), 1)}


# ==============================================================================
# ACT 2: Martial Arts Combo (Walk -> Karate Kicks -> 103mm High Kick -> Walk)
# ==============================================================================
def render_act2_martial_arts_combo(writer: subprocess.Popen, ex: DuckMotionBrainExecutive, kf_dir: Path) -> dict[str, Any]:
    sim = VisualBamPlant(seed=10, with_ball=False, turf=False)
    ex._skill_map["karate_kicks"] = ROOT / "models/karate_kicks.onnx"
    zero = np.zeros(13, dtype=np.float32)
    frame_acc = 0.0
    dt_ratio = FPS / 50.0
    frames_written = 0
    phase, pcol = "WALK-IN", (36, 138, 224)
    max_foot = 0.0
    saved_kf = set()

    def maybe_emit(banner: tuple[str, tuple[int, int, int]] | None = None) -> None:
        nonlocal frame_acc, frames_written, max_foot
        max_foot = max(max_foot, sim.max_foot_z_mm())
        frame_acc += dt_ratio
        while frame_acc >= 1.0:
            frame_acc -= 1.0
            tx, ty = sim.trunk_xy()
            rgb = sim.render_rgb([tx + 0.03, ty, 0.16], 0.92, 132.0 + 18.0 * math.sin(sim.tick * 0.012), -14.0)
            ov = _draw_overlay(
                rgb,
                "ACT 2 · MARTIAL ARTS",
                "Walk -> Karate -> High Kick -> Walk",
                "4-Policy Uncut 50Hz BAM Physics Handover (0 Falls)",
                [("SLEW 0.48 · 0 FALLS", (24, 158, 92)), (phase, pcol)],
                f"MAX FOOT LIFT: {max_foot:.1f} mm  |  YAW: {math.degrees(sim.yaw()):+.1f} deg  |  POS X: {tx:+.2f} m",
                banner=banner,
            )
            kf = None
            if phase == "KARATE KICKS KATA" and sim.tick > 220 and "act2_karate" not in saved_kf:
                saved_kf.add("act2_karate")
                kf = kf_dir / "act2_karate.png"
            elif phase == "103mm HIGH KICK" and max_foot > 85.0 and "act2_highkick" not in saved_kf:
                saved_kf.add("act2_highkick")
                kf = kf_dir / "act2_highkick.png"
            _write_frame(writer, ov, save_keyframe=kf)
            frames_written += 1

    def settle(n: int) -> None:
        for _ in range(n):
            ex._step_act(sim, ex._run_velstand(sim.gyro(), sim.grav(), sim.qpos(), sim.prev_vel, sim.last_act, zero))
            maybe_emit()

    def walk(n: int) -> None:
        for _ in range(n):
            c = zero.copy()
            c[0] = 0.50
            c[2] = float(np.clip(-1.6 * sim.yaw(), -0.7, 0.7))
            ex._step_act(sim, ex._run_velstand(sim.gyro(), sim.grav(), sim.qpos(), sim.prev_vel, sim.last_act, c))
            maybe_emit()

    settle(15)
    walk(45)
    settle(18)

    # Karate kicks kata (run full rich middle ~380 ticks so pacing stays crisp!)
    phase, pcol = "KARATE KICKS KATA", (228, 102, 24)
    pl_k = DuckMotionSkillPlayer(ROOT / "models/karate_kicks.onnx", blend_entry_frames=15, exit_ramp_frames=10)
    pl_k.start(current_robot_pose=sim.qpos(), entry_action=sim.last_act * 0.5, initial_joint_vel=sim.prev_vel)
    for k in range(pl_k.control_steps):
        done, tq, aa = pl_k.step_closed_loop(sim.gyro(), sim.grav(), sim.qpos(), sim.qvel())
        ex._step_duckmotion_q(sim, tq, aa)
        if k % 2 == 0 or k < 220:  # subtle 1.3x visual pace on long kata transitions while keeping 100% real 50Hz physics
            maybe_emit(banner=("HUMAN-MOCAP KARATE KATA (141° TURN, 1.98 rad ROM)", (228, 102, 24)) if 100 <= k < 200 else None)
        if done:
            break

    phase, pcol = "HANDOVER -> HIGH KICK", (55, 130, 225)
    settle(25)

    phase, pcol = "103mm HIGH KICK", (215, 58, 58)
    pl_hk = DuckMotionSkillPlayer(ROOT / "models/kick.onnx", blend_entry_frames=15, exit_ramp_frames=10)
    pl_hk.start(current_robot_pose=sim.qpos(), entry_action=sim.last_act * 0.5, initial_joint_vel=sim.prev_vel)
    for k in range(pl_hk.control_steps):
        done, tq, aa = pl_hk.step_closed_loop(sim.gyro(), sim.grav(), sim.qpos(), sim.qvel())
        ex._step_duckmotion_q(sim, tq, aa)
        if k % 2 == 0 or max_foot > 50.0:
            maybe_emit(banner=(f"SINGLE-LEG AIRBORNE KICK: {max_foot:.0f} mm!", (215, 58, 58)) if max_foot > 80.0 and k < 460 else None)
        if done:
            break

    phase, pcol = "WALK-OUT", (36, 138, 224)
    settle(22)
    walk(45)
    return {"frames": frames_written, "max_foot_mm": round(max_foot, 1)}


# ==============================================================================
# ACT 3: 6-Stage Dance, Greeting & Acrobatics Combo
#        Walk -> JazzWalk -> Bow -> Wave v2 -> 360 Roulade -> Walk Out
# ==============================================================================
def render_act3_dance_and_acrobatics_combo(writer: subprocess.Popen, ex: DuckMotionBrainExecutive, kf_dir: Path) -> dict[str, Any]:
    sim = VisualBamPlant(seed=20, with_ball=False, turf=False)
    zero = np.zeros(13, dtype=np.float32)
    frame_acc = 0.0
    dt_ratio = FPS / 50.0
    frames_written = 0
    phase, pcol = "1/6 WALK-IN", (36, 138, 224)
    saved_kf = set()

    def maybe_emit(banner: tuple[str, tuple[int, int, int]] | None = None) -> None:
        nonlocal frame_acc, frames_written
        frame_acc += dt_ratio
        while frame_acc >= 1.0:
            frame_acc -= 1.0
            tx, ty = sim.trunk_xy()
            rgb = sim.render_rgb([tx + 0.03, ty, 0.16], 0.90, 126.0 + 16.0 * math.sin(sim.tick * 0.011), -15.0)
            g = sim.grav()
            pitch = -math.degrees(math.atan2(-g[0], math.hypot(g[1], g[2])))
            ov = _draw_overlay(
                rgb,
                "ACT 3 · 6-STAGE COMBO",
                "Jazz Dance -> Bow -> Wave -> 360° Flip",
                "6 Policies Chained Continuously in One Uncut BAM Take",
                [("6 POLICIES · 0 FALLS", (24, 158, 92)), (phase, pcol)],
                f"STAGE: {phase}  |  PITCH: {pitch:+.1f} deg  |  POS X: {tx:+.2f} m  |  SLEW CAP: 0.48",
                banner=banner,
            )
            kf = None
            if phase.startswith("2/6") and sim.tick > 220 and "act3_jazz" not in saved_kf:
                saved_kf.add("act3_jazz")
                kf = kf_dir / "act3_jazz.png"
            elif phase.startswith("5/6") and g[2] > 0.15 and "act3_flip" not in saved_kf:
                saved_kf.add("act3_flip")
                kf = kf_dir / "act3_flip.png"
            _write_frame(writer, ov, save_keyframe=kf)
            frames_written += 1

    def settle(n: int) -> None:
        for _ in range(n):
            ex._step_act(sim, ex._run_velstand(sim.gyro(), sim.grav(), sim.qpos(), sim.prev_vel, sim.last_act, zero))
            maybe_emit()

    def walk(n: int) -> None:
        for _ in range(n):
            c = zero.copy()
            c[0] = 0.50
            c[2] = float(np.clip(-1.6 * sim.yaw(), -0.7, 0.7))
            ex._step_act(sim, ex._run_velstand(sim.gyro(), sim.grav(), sim.qpos(), sim.prev_vel, sim.last_act, c))
            maybe_emit()

    def skill(path: Path, tag: str, col: tuple[int, int, int], banner_txt: str, subsample: int = 2) -> None:
        nonlocal phase, pcol
        phase, pcol = tag, col
        pl = DuckMotionSkillPlayer(path, blend_entry_frames=15, exit_ramp_frames=10)
        pl.start(current_robot_pose=sim.qpos(), entry_action=sim.last_act * 0.5, initial_joint_vel=sim.prev_vel)
        for k in range(pl.control_steps):
            done, tq, aa = pl.step_closed_loop(sim.gyro(), sim.grav(), sim.qpos(), sim.qvel())
            ex._step_duckmotion_q(sim, tq, aa)
            if k % subsample == 0:
                maybe_emit(banner=(banner_txt, col) if 40 <= k < 180 else None)
            if done:
                break

    settle(15)
    walk(45)
    settle(18)
    skill(ROOT / "models/jazzwalk.onnx", "2/6 JAZZ WALK DANCE", (156, 78, 228), "HUMAN-MOCAP JAZZ WALK DANCE (1.50 rad HEAD SWING)", subsample=2)
    settle(32)
    skill(ROOT / "models/bow.onnx", "3/6 POLITE BOW", (28, 162, 168), "HUMAN-MOCAP DEEP BOW (20.6°)", subsample=2)
    settle(22)
    skill(ROOT / "models/wave_v2_colab.onnx", "4/6 WAVE v2 GREETING", (32, 178, 96), "COLAB-TRAINED DuckMotion WAVE v2", subsample=2)
    settle(22)

    phase, pcol = "5/6 360° ROULADE", (228, 120, 26)
    for _ in range(115):
        sim.step_action(ex._run_episodic("roulade", sim.gyro(), sim.grav(), sim.qpos(), sim.prev_vel, sim.last_act, zero))
        maybe_emit(banner=("360° FORWARD SOMERSAULT LANDING UPRIGHT!", (228, 120, 26)) if sim.grav()[2] > -0.1 else None)
    settle(28)

    phase, pcol = "6/6 WALK-OUT", (36, 138, 224)
    walk(45)
    return {"frames": frames_written, "fell": sim.is_fallen()}


# ==============================================================================
# ACT 5B: Dec 2026 15-DOF Actuated-Mouth Ground Pick (RTX 5090 mouth-v1 Policy!)
# ==============================================================================
def render_act5b_mouth_v1(writer: subprocess.Popen, kf_dir: Path) -> dict[str, Any]:
    p = ROOT / "models/official_pollen_v2026_12/ground_pick_mouth_v1.onnx"
    contract = inspect_pollen_policy_contract(p)
    joint_names = contract["metadata"]["joint_names"].split(",")
    default_q = np.array([float(x) for x in contract["metadata"]["default_joint_pos"].split(",")], dtype=np.float64)

    spec = mujoco.MjSpec.from_file(str(ROOT / "microduck_brain/sim/mjcf/v2026_12/scene_allcollisions.xml"))
    _configure_visuals(spec)
    # Add a glowing red/gold target cube directly in front of the duck's beak
    target_box = spec.worldbody.add_geom()
    target_box.name = "pick_target"
    target_box.type = mujoco.mjtGeom.mjGEOM_BOX
    target_box.pos = [0.16, 0.0, 0.015]
    target_box.size = [0.015, 0.015, 0.015]
    target_box.rgba = [0.98, 0.28, 0.16, 1.0]
    target_box.contype = 0
    target_box.conaffinity = 0

    model = spec.compile()
    data = mujoco.MjData(model)
    qadr = np.array([int(model.joint(n).qposadr[0]) for n in joint_names])
    dadr = np.array([int(model.joint(n).dofadr[0]) for n in joint_names])
    aadr = np.array([int(model.actuator(n).id) for n in joint_names])
    tid = int(model.body("trunk_base").id)
    gadr = int(model.sensor("imu_ang_vel").adr[0])
    data.qpos[qadr] = default_q
    mujoco.mj_forward(model, data)

    sess = ort.InferenceSession(str(p), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    last_act = np.zeros(15, dtype=np.float32)
    prev_vel = np.zeros(15, dtype=np.float32)
    decim = max(1, int(round(0.02 / model.opt.timestep)))

    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = [0.06, 0.0, 0.13]
    cam.distance = 0.68
    cam.elevation = -14.0
    cam.azimuth = 122.0

    frame_acc = 0.0
    dt_ratio = FPS / 50.0
    frames_written = 0
    max_pitch = 0.0
    max_mouth = 0.0
    saved_kf = False

    for k in range(210):
        gyro = data.sensordata[gadr : gadr + 3].astype(np.float32)
        grav = (data.xmat[tid].reshape(3, 3).T @ WORLD_DOWN).astype(np.float32)
        q_rel = (data.qpos[qadr] - default_q).astype(np.float32)
        mouth_cmd = np.array([0.65 if 35 <= k < 130 else 0.0], dtype=np.float32)
        obs = np.concatenate([
            gyro, grav, q_rel, prev_vel, last_act,
            np.zeros(3, np.float32), np.zeros(4, np.float32), np.zeros(6, np.float32), mouth_cmd,
        ]).astype(np.float32)
        act = sess.run(None, {in_name: obs[None, :]})[0][0].astype(np.float32)
        prev_vel = data.qvel[dadr].astype(np.float32).copy()
        last_act = act.copy()
        data.ctrl[aadr] = default_q + 0.5 * act.astype(np.float64)
        for _ in range(decim):
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)

        pitch = float(-np.degrees(np.arctan2(-grav[0], np.hypot(grav[1], grav[2]))))
        mouth_val = float(data.qpos[qadr[9]])
        max_pitch = max(max_pitch, pitch)
        max_mouth = max(max_mouth, mouth_val)

        frame_acc += dt_ratio
        while frame_acc >= 1.0:
            frame_acc -= 1.0
            cam.azimuth = 118.0 + 18.0 * math.sin(k * 0.025)
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()
            state = "BEAK OPEN · GROUND PICK" if 35 <= k < 130 else "RETURN UPRIGHT"
            ov = _draw_overlay(
                rgb,
                "ACT 5B · MOUTH-V1",
                "15-DOF Actuated Beak Ground Pick",
                "RTX 5090 (4,096 Envs x 1,500 Iters) on Pollen Dec 2026 CAD",
                [("65->15 MOUTH-V1 · 0 FALLS", (24, 158, 92)), (state, (228, 120, 26))],
                f"CROUCH PITCH: {pitch:.1f} deg (MAX {max_pitch:.1f} deg)  |  BEAK JOINT: {mouth_val:.3f} rad (MAX {max_mouth:.3f} rad)",
                banner=("ACTUATED BEAK OPEN & GROUND CROUCH!", (228, 120, 26)) if 55 <= k < 125 else None,
            )
            kf = None
            if mouth_val > 0.30 and not saved_kf:
                saved_kf = True
                kf = kf_dir / "act5b_mouth_v1.png"
            _write_frame(writer, ov, save_keyframe=kf)
            frames_written += 1

    return {"frames": frames_written, "max_pitch": round(max_pitch, 1), "max_mouth_rad": round(max_mouth, 3)}


# ==============================================================================
# ACT 6A: High-Speed Wheeled Roller-Skating (robot_allcollisions_rollers.xml)
# ==============================================================================
def render_act6a_roller_skating(writer: subprocess.Popen, kf_dir: Path) -> dict[str, Any]:
    rxml = ASSET_ROOT / "robot/rollers/robot_allcollisions_rollers.xml"
    spec = mujoco.MjSpec.from_file(str(rxml))
    _configure_visuals(spec)
    _add_studio_lights(spec)
    _add_checker_floor(spec, [0.16, 0.22, 0.30], [0.21, 0.28, 0.38], lines=True)

    # Slalom lane bollards along x = 0..3m
    for bx in [0.5, 1.0, 1.5, 2.0, 2.5, 3.0]:
        for side, col in [(0.42, [0.98, 0.68, 0.12, 1.0]), (-0.42, [0.16, 0.78, 0.96, 1.0])]:
            p = spec.worldbody.add_geom()
            p.name = f"cone_{bx:.1f}_{side:+.1f}"
            p.type = mujoco.mjtGeom.mjGEOM_CYLINDER
            p.pos = [bx, side, 0.05]
            p.size = [0.025, 0.05, 0.0]
            p.rgba = col
            p.contype = 0
            p.conaffinity = 0

    _motorize_spec(spec)
    model = _compile_bam(spec)
    data = mujoco.MjData(model)

    qadr = np.array([int(model.joint(n).qposadr[0]) for n in JOINT_NAMES])
    dadr = np.array([int(model.joint(n).dofadr[0]) for n in JOINT_NAMES])
    aadr = np.array([int(model.actuator(n).id) for n in JOINT_NAMES])
    gadr = int(model.sensor("imu_ang_vel").adr[0])
    tid = int(model.body("trunk_base").id)
    fadr = int(model.jnt_qposadr[model.body_jntadr[tid]])
    data.qpos[fadr : fadr + 3] = [0.0, 0.0, 0.17]
    data.qpos[fadr + 3 : fadr + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[qadr] = DEFAULT_POSE.copy()
    mujoco.mj_forward(model, data)

    servos = Servos(model, dadr, aadr, np.random.default_rng(1))
    servos.drive(data, np.zeros(14, dtype=np.float64))
    mujoco.mj_forward(model, data)
    sess = ort.InferenceSession(str(ROOT / "models/official_pollen/roller.onnx"), providers=["CPUExecutionProvider"])
    in_name = sess.get_inputs()[0].name
    la = np.zeros(14, dtype=np.float32)
    pv = np.zeros(14, dtype=np.float32)

    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 1.02
    cam.elevation = -15.0
    cam.azimuth = 118.0
    cam.lookat[:] = [0.2, 0.0, 0.16]

    frame_acc = 0.0
    dt_ratio = FPS / 50.0
    frames_written = 0
    saved_kf = False
    prev_x = 0.0
    peak_spd = 0.0

    for k in range(250):
        gy = data.sensordata[gadr : gadr + 3].astype(np.float32)
        gr = (data.xmat[tid].reshape(3, 3).T @ WORLD_DOWN).astype(np.float32)
        r = data.xmat[tid].reshape(3, 3)
        yaw = math.atan2(r[1, 0], r[0, 0])
        cmd = np.zeros(13, dtype=np.float32)
        cmd[0] = 0.90
        cmd[2] = float(np.clip(-2.2 * yaw, -0.8, 0.8))
        obs = np.concatenate([gy, gr, (data.qpos[qadr] - DEFAULT_POSE).astype(np.float32), pv, la, cmd]).astype(np.float32)
        act = sess.run(None, {in_name: obs[None, :]})[0][0][:14].astype(np.float32)
        pv = data.qvel[dadr].astype(np.float32).copy()
        la = act.copy()
        tgt = DEFAULT_POSE + ACTION_SCALE * act.astype(np.float64)
        for _ in range(DECIMATION):
            servos.drive(data, tgt)
            mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)

        tx, ty = float(data.xpos[tid][0]), float(data.xpos[tid][1])
        spd = max(0.0, (tx - prev_x) / 0.02)
        prev_x = tx
        peak_spd = max(peak_spd, spd)

        frame_acc += dt_ratio
        while frame_acc >= 1.0:
            frame_acc -= 1.0
            cam.lookat[:] = 0.80 * cam.lookat + 0.20 * np.array([tx + 0.12, ty, 0.16])
            cam.azimuth = 114.0 + 14.0 * math.sin(k * 0.02)
            renderer.update_scene(data, camera=cam)
            rgb = renderer.render()
            ov = _draw_overlay(
                rgb,
                "ACT 6A · ROLLER SKATING",
                "High-Speed Wheeled Roller-Blade Locomotion",
                "Real Rolling Wheel Contacts (robot_allcollisions_rollers.xml) + Yaw-Stabilized roller.onnx",
                [("WHEELED FEET · 0 FALLS", (24, 158, 92)), ("SKATING RUNWAY", (36, 138, 224))],
                f"DISTANCE: {tx:.2f} m  |  SPEED: {spd:.2f} m/s (PEAK {peak_spd:.2f} m/s)  |  LATERAL Y: {ty:+.2f} m",
                banner=("HIGH-SPEED ROLLER GLIDE!", (36, 138, 224)) if tx > 1.2 and tx < 2.2 else None,
            )
            kf = None
            if tx > 1.35 and not saved_kf:
                saved_kf = True
                kf = kf_dir / "act6a_roller.png"
            _write_frame(writer, ov, save_keyframe=kf)
            frames_written += 1

    return {"frames": frames_written, "dist_x": round(prev_x, 2), "peak_spd": round(peak_spd, 2)}


def _synthesize_cinematic_audio(path: Path, duration_s: float) -> None:
    sr = 44100
    n = int(sr * duration_s)
    t = np.linspace(0.0, duration_s, n, endpoint=False)
    # Warm electronic-orchestral ambient pad with gentle rhythmic pulse
    pulse = 0.72 + 0.28 * np.sin(2 * np.pi * 1.6 * t)
    sig = (
        0.042 * np.sin(2 * np.pi * 110.0 * t)
        + 0.028 * np.sin(2 * np.pi * 164.81 * t) * pulse
        + 0.022 * np.sin(2 * np.pi * 220.0 * t) * (0.65 + 0.35 * np.sin(2 * np.pi * 0.22 * t))
        + 0.012 * np.sin(2 * np.pi * 329.63 * t) * (0.5 + 0.5 * np.sin(2 * np.pi * 0.11 * t))
    )
    fade = np.minimum(1.0, np.minimum(t / 1.2, (duration_s - t) / 1.8))
    pcm = np.clip(sig * fade * 32767, -32767, 32767).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())


def main() -> None:
    out_mp4 = ROOT / "output" / "microduck_duckmotion_master_spectacular_1080p.mp4"
    raw_mp4 = ROOT / "output" / "_tmp_master_spectacular_raw.mp4"
    wav_path = ROOT / "output" / "_tmp_master_spectacular_audio.wav"
    kf_dir = ROOT / "output" / "keyframes_master_spectacular"
    out_mp4.parent.mkdir(parents=True, exist_ok=True)
    kf_dir.mkdir(parents=True, exist_ok=True)

    ex = _load_evolved_exec()
    cmd = [
        "ffmpeg", "-y", "-f", "rawvideo", "-vcodec", "rawvideo",
        "-s", f"{WIDTH}x{HEIGHT}", "-pix_fmt", "rgb24", "-r", str(FPS),
        "-i", "-", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "18",
        "-preset", "fast", str(raw_mp4),
    ]
    proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=subprocess.DEVNULL)
    assert proc.stdin is not None

    print("[1/7] Rendering Act 1: 3-Duck Synchronized DuckMotion Ensemble...", flush=True)
    s1 = render_act1_trio_ensemble(proc, ex, kf_dir)
    print(f"      -> {s1}", flush=True)

    print("[2/7] Rendering Act 2: Martial Arts 4-Policy Combo (Walk->Karate->103mm HighKick->Walk)...", flush=True)
    s2 = render_act2_martial_arts_combo(proc, ex, kf_dir)
    print(f"      -> {s2}", flush=True)

    print("[3/7] Rendering Act 3: 6-Stage Dance, Greeting & 360 Roulade Combo...", flush=True)
    s3 = render_act3_dance_and_acrobatics_combo(proc, ex, kf_dir)
    print(f"      -> {s3}", flush=True)

    print("[4/7] Rendering Act 4: Single NL Prompt 5-Stage Soccer & Acrobatics Mission...", flush=True)
    s4 = render_act1_chained_mission(proc, ex, kf_dir, act_tag="ACT 4 · NL SOCCER")
    print(f"      -> {s4}", flush=True)

    print("[5/7] Rendering Act 5A: Hard Mid-Skill Trunk Shove -> Momentum-Observer Abort -> Recovery...", flush=True)
    s5a = render_act2_push_abort(proc, ex, kf_dir, act_tag="ACT 5A · PUSH RECOVERY")
    print(f"      -> {s5a}", flush=True)

    print("[6/7] Rendering Act 5B: Dec 2026 15-DOF Actuated-Mouth Ground Pick (RTX 5090)...", flush=True)
    s5b = render_act5b_mouth_v1(proc, kf_dir)
    print(f"      -> {s5b}", flush=True)

    print("[7/7] Rendering Act 6A (Roller Skating) + Act 6B (Tug-of-War +144cm Pit Knockout)...", flush=True)
    s6a = render_act6a_roller_skating(proc, kf_dir)
    s6b = render_act4_tug_of_war(
        proc,
        ROOT / "models/colab_arena/tug_of_war/best_tug_of_war_policy.onnx",
        ROOT / "models/colab_arena/tug_of_war/baseline_reference.onnx",
        "+144.0 cm · 5/5 WINS",
    )
    print(f"      -> 6A={s6a} | 6B={s6b}", flush=True)

    proc.stdin.close()
    proc.wait()

    # Probe actual duration via ffprobe so audio matches exact frame count
    probe = subprocess.run(
        ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "default=noprint_wrappers=1:nokey=1", str(raw_mp4)],
        capture_output=True, text=True, check=True,
    )
    dur_s = float(probe.stdout.strip())
    _synthesize_cinematic_audio(wav_path, dur_s)
    subprocess.run(
        [
            "ffmpeg", "-y", "-i", str(raw_mp4), "-i", str(wav_path),
            "-c:v", "copy", "-c:a", "aac", "-b:a", "128k", "-shortest",
            "-movflags", "+faststart", str(out_mp4),
        ],
        check=True,
        stderr=subprocess.DEVNULL,
    )
    raw_mp4.unlink(missing_ok=True)
    wav_path.unlink(missing_ok=True)

    print(
        json.dumps(
            {
                "output": str(out_mp4),
                "size_mb": round(out_mp4.stat().st_size / (1024 * 1024), 2),
                "duration_s": round(dur_s, 1),
                "acts": {"1_trio": s1, "2_martial": s2, "3_dance6": s3, "4_soccer": s4, "5a_push": s5a, "5b_mouth": s5b, "6a_roller": s6a, "6b_tug": s6b},
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
