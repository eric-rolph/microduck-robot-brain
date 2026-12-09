"""Visual-Critic RSI Strip Renderer: 5-frame chronological side + 3/4 contact sheets in 100% real BAM physics.

Renders standardized diagnostic contact sheets for any DuckMotion (61->14) or Dec 2026 mouth-v1 (65->15)
skill so a multimodal Visual Critic + blind A/B pairwise judge can evaluate:
  1. Amplitude & Readability (bow depth, foot lift, head ROM)
  2. Silhouette & Expressiveness (side profile + 3/4 angle)
  3. Balance & Foot Contact Realism (sole grounding, hips-back counterbalance)
  4. Transition Fluidity (entry / peak / recovery)
  5. Pacing & Dramatic Hold
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
import onnxruntime as ort
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "external/pollen/microduck-arena"))

from arena.assets import ASSET_ROOT
from arena.constants import ACTION_SCALE, DECIMATION, DEFAULT_POSE, JOINT_NAMES
from microduck_brain.mocap_engine import DuckMotionSkillPlayer
from microduck_brain.duckmotion_brain_executive import ExecutiveConfig, DuckMotionBrainExecutive
from microduck_brain.duckmotion_onnx_compiler import inspect_pollen_policy_contract
from render_real_physics_arena_showcase_1080p import WORLD_DOWN, _add_studio_lights, _compile_bam, _motorize_spec

TILE_W, TILE_H = 384, 320


def _font(size: int, bold: bool = True):
    for p in (["C:/Windows/Fonts/segoeuib.ttf", "C:/Windows/Fonts/arialbd.ttf"] if bold else ["C:/Windows/Fonts/segoeui.ttf"]):
        if Path(p).exists():
            try:
                return ImageFont.truetype(p, size)
            except OSError:
                pass
    return ImageFont.load_default()


F_HEAD = _font(22, True)
F_SUB = _font(15, False)
F_TAG = _font(16, True)


def _render_pair(renderer: mujoco.Renderer, data: mujoco.MjData, lookat: list[float]) -> tuple[np.ndarray, np.ndarray]:
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.lookat[:] = lookat
    cam.distance = 0.78
    cam.elevation = -10.0
    # True side profile (azimuth=90 -> looking straight from +Y toward robot facing +X)
    cam.azimuth = 90.0
    renderer.update_scene(data, camera=cam)
    side_rgb = renderer.render().copy()
    # 3/4 view (azimuth=135)
    cam.azimuth = 135.0
    cam.elevation = -16.0
    cam.distance = 0.84
    renderer.update_scene(data, camera=cam)
    qtr_rgb = renderer.render().copy()
    return side_rgb, qtr_rgb


def _compose_sheet(
    title: str,
    subtitle: str,
    side_frames: list[tuple[str, np.ndarray]],
    qtr_frames: list[tuple[str, np.ndarray]],
    out_path: Path,
    *,
    blind_label: str | None = None,
) -> None:
    cols = len(side_frames)
    header_h = 64
    canvas = Image.new("RGB", (cols * TILE_W, header_h + 2 * TILE_H), (14, 18, 28))
    draw = ImageDraw.Draw(canvas)
    hdr_txt = blind_label if blind_label else title
    draw.text((16, 10), hdr_txt, font=F_HEAD, fill=(245, 248, 255))
    if not blind_label:
        draw.text((16, 38), subtitle, font=F_SUB, fill=(175, 200, 232))

    for row_idx, (row_tag, row_frames) in enumerate([("SIDE PROFILE", side_frames), ("3/4 VIEW", qtr_frames)]):
        y0 = header_h + row_idx * TILE_H
        for i, (ftag, rgb) in enumerate(row_frames):
            x0 = i * TILE_W
            canvas.paste(Image.fromarray(rgb), (x0, y0))
            draw.rectangle([x0, y0, x0 + TILE_W - 1, y0 + TILE_H - 1], outline=(55, 75, 110), width=1)
            lbl = f"{row_tag} · {ftag}" if i == 0 else ftag
            draw.rectangle([x0 + 6, y0 + 6, x0 + 210, y0 + 30], fill=(10, 14, 24))
            draw.text((x0 + 12, y0 + 9), lbl, font=F_TAG, fill=(235, 242, 255))

    out_path.parent.mkdir(parents=True, exist_ok=True)
    canvas.save(out_path)


def render_duckmotion_skill_strip(
    skill_name: str,
    onnx_path: Path,
    out_png: Path,
    *,
    seed: int = 42,
    blind_label: str | None = None,
) -> dict[str, Any]:
    from arena.actuator import Servos

    spec = mujoco.MjSpec.from_file(str(ASSET_ROOT / "robot/legs/robot_allcollisions.xml"))
    spec.visual.global_.offwidth = TILE_W
    spec.visual.global_.offheight = TILE_H
    spec.visual.global_.fovy = 42
    _add_studio_lights(spec)

    tex = spec.add_texture()
    tex.name = "ft"; tex.type = mujoco.mjtTexture.mjTEXTURE_2D; tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
    tex.rgb1 = [0.18, 0.21, 0.27]; tex.rgb2 = [0.24, 0.27, 0.34]; tex.width = 256; tex.height = 256
    mat = spec.add_material(); mat.name = "fm"; mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "ft"; mat.texrepeat = [14, 14]
    fl = spec.worldbody.add_geom(); fl.name = "floor"; fl.type = mujoco.mjtGeom.mjGEOM_PLANE; fl.size = [10, 10, 0.05]; fl.material = "fm"; fl.friction = [1.0, 0.005, 0.0001]

    _motorize_spec(spec)
    model = _compile_bam(spec)
    data = mujoco.MjData(model)

    qadr = np.array([int(model.joint(n).qposadr[0]) for n in JOINT_NAMES])
    dadr = np.array([int(model.joint(n).dofadr[0]) for n in JOINT_NAMES])
    aadr = np.array([int(model.actuator(n).id) for n in JOINT_NAMES])
    gadr = int(model.sensor("imu_ang_vel").adr[0])
    tid = int(model.body("trunk_base").id)
    fadr = int(model.jnt_qposadr[model.body_jntadr[tid]])
    foot_sites = [int(model.site("left_foot").id), int(model.site("right_foot").id)]

    data.qpos[fadr : fadr + 3] = [0.0, 0.0, 0.16]
    data.qpos[fadr + 3 : fadr + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[qadr] = DEFAULT_POSE.copy()
    mujoco.mj_forward(model, data)

    servos = Servos(model, dadr, aadr, np.random.default_rng(seed))
    servos.drive(data, np.zeros(14, dtype=np.float64))
    mujoco.mj_forward(model, data)

    cfg_d = json.loads((ROOT / "duckmotion_brain_rsi/executive_config.json").read_text(encoding="utf-8"))
    ex = DuckMotionBrainExecutive(ExecutiveConfig(**{k: v for k, v in cfg_d.items() if k in ExecutiveConfig.__dataclass_fields__}))
    zero = np.zeros(13, dtype=np.float32)
    la = np.zeros(14, dtype=np.float32)
    pv = np.zeros(14, dtype=np.float32)

    # Settle stand 25 ticks
    for _ in range(25):
        gy = data.sensordata[gadr : gadr + 3]
        gr = data.xmat[tid].reshape(3, 3).T @ WORLD_DOWN
        act = ex._run_velstand(gy, gr, data.qpos[qadr], pv, la, zero)
        act = la + np.clip(act - la, -0.48, 0.48)
        pv = data.qvel[dadr].copy(); la = act.copy()
        tgt = DEFAULT_POSE + ACTION_SCALE * act
        for _ in range(DECIMATION):
            servos.drive(data, tgt); mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)

    pl = DuckMotionSkillPlayer(onnx_path, blend_entry_frames=15, exit_ramp_frames=10)
    pl.start(current_robot_pose=data.qpos[qadr], entry_action=la * 0.5, initial_joint_vel=pv)
    T = pl.control_steps

    # First pass: record kinematics & locate exact peak frame (max pitch + foot lift + head excursion)
    traj_qpos = []
    pitches, foots, yaws = [], [], []
    qs = []
    fell = False
    for k in range(T):
        gy = data.sensordata[gadr : gadr + 3]
        gr = data.xmat[tid].reshape(3, 3).T @ WORLD_DOWN
        if gr[2] > -0.45:
            fell = True
        done, tq, aa = pl.step_closed_loop(gy, gr, data.qpos[qadr], data.qvel[dadr])
        ae = la + np.clip((aa / 0.5) - la, -0.48, 0.48)
        pv = data.qvel[dadr].copy(); la = ae.copy()
        tgt = DEFAULT_POSE + 0.5 * ae
        for _ in range(DECIMATION):
            servos.drive(data, tgt); mujoco.mj_step(model, data)
        mujoco.mj_forward(model, data)
        traj_qpos.append(data.qpos.copy())
        qs.append(data.qpos[qadr].copy())
        pitches.append(float(-np.degrees(np.arctan2(-gr[0], np.hypot(gr[1], gr[2])))))
        foots.append(float(max(data.site_xpos[s][2] for s in foot_sites) * 1000.0))
        r = data.xmat[tid].reshape(3, 3)
        yaws.append(float(math.atan2(r[1, 0], r[0, 0])))
        if done:
            break

    qs_arr = np.asarray(qs)
    max_pitch = max(pitches)
    max_foot = max(foots)
    head_ptp = float(np.max(np.ptp(qs_arr[:, 5:9], axis=0)))
    leg_ptp = float(np.max(np.ptp(qs_arr[:, [0, 1, 2, 3, 4, 9, 10, 11, 12, 13]], axis=0)))
    yaw_span = float(np.degrees(np.ptp(np.unwrap(yaws))))

    # Pick 5 visually informative frames: 0%, 25%, PEAK, 75%, 98%
    if max_foot > 25.0:
        peak_i = int(np.argmax(foots))
    elif max_pitch > 15.0:
        peak_i = int(np.argmax(pitches))
    else:
        peak_i = int(np.argmax(np.linalg.norm(qs_arr - qs_arr[0], axis=1)))

    n_t = len(traj_qpos)
    idxs = [0, max(1, n_t // 4), peak_i, min(n_t - 2, (3 * n_t) // 4), n_t - 1]
    labels = ["T=0%", "T=25%", f"PEAK (t={peak_i*0.02:.1f}s)", "T=75%", "T=100%"]

    renderer = mujoco.Renderer(model, height=TILE_H, width=TILE_W)
    side_frames, qtr_frames = [], []
    for idx, lbl in zip(idxs, labels):
        data.qpos[:] = traj_qpos[idx]
        mujoco.mj_forward(model, data)
        tx, ty = float(data.xpos[tid][0]), float(data.xpos[tid][1])
        s_rgb, q_rgb = _render_pair(renderer, data, [tx, ty, 0.14])
        side_frames.append((lbl, s_rgb))
        qtr_frames.append((lbl, q_rgb))

    sub = (
        f"fell={fell}  |  max_pitch={max_pitch:.1f} deg  |  max_foot={max_foot:.1f} mm  |  "
        f"leg_ROM={leg_ptp:.2f} rad  |  head_ROM={head_ptp:.2f} rad  |  yaw_span={yaw_span:.0f} deg"
    )
    _compose_sheet(f"SKILL VISUAL AUDIT: {skill_name} ({onnx_path.name})", sub, side_frames, qtr_frames, out_png, blind_label=blind_label)
    return {
        "skill": skill_name,
        "onnx": str(onnx_path),
        "strip": str(out_png),
        "fell": fell,
        "max_pitch_deg": round(max_pitch, 1),
        "max_foot_mm": round(max_foot, 1),
        "leg_rom_rad": round(leg_ptp, 2),
        "head_rom_rad": round(head_ptp, 2),
        "yaw_span_deg": round(yaw_span, 1),
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out-dir", default=str(ROOT / "visual_critic_rsi/strips/baseline"))
    args = ap.parse_args()
    out_dir = Path(args.out_dir)

    skills = [
        ("bow", ROOT / "models/bow.onnx"),
        ("kick", ROOT / "models/kick.onnx"),
        ("karate_kicks", ROOT / "models/karate_kicks.onnx"),
        ("jazzwalk", ROOT / "models/jazzwalk.onnx"),
        ("wave_v2", ROOT / "models/wave_v2_colab.onnx"),
        ("call_v2", ROOT / "models/call_v2_colab.onnx"),
    ]
    report = []
    for name, p in skills:
        res = render_duckmotion_skill_strip(name, p, out_dir / f"{name}_strip.png")
        report.append(res)
        print(f"[STRIP] {name:14s} -> pitch={res['max_pitch_deg']:4.1f}deg foot={res['max_foot_mm']:5.1f}mm leg={res['leg_rom_rad']:.2f} head={res['head_rom_rad']:.2f} yaw={res['yaw_span_deg']:5.1f}deg")

    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
