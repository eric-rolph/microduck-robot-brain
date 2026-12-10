"""Interactive HuggingFace Gradio Space for Microduck Universal DuckMotion (Prompt-to-Duck & Zero-Shot Bank).

Drop into a HuggingFace Space alongside `universal_duckmotion_v3_5k.onnx`,
`universal_mocap_5k_held_out.npz`, and `microduck_brain/` to let the community
type any natural-language choreography prompt or pick any unseen 3-dataset clip
and watch Microduck perform it on real 50 Hz BAM M6 MuJoCo physics!
"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path

import gradio as gr
import imageio.v2 as imageio
import mujoco
import numpy as np

from microduck_brain.prompt_to_duck import plan_choreography_from_prompt
from microduck_brain.universal_duckmotion_player import (
    DEFAULT_HELD_OUT_5K_BANK,
    DEFAULT_UNIVERSAL_V3_ONNX,
    MotionBankIndex,
    UniversalDuckMotionPlayer,
)

ROOT = Path(__file__).resolve().parents[1]
MJCF_XML = ROOT / "microduck_brain" / "sim" / "mjcf" / "microduck_walk.xml"
JOINT_NAMES_14 = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
)
WORLD_DOWN = np.array([0.0, 0.0, -1.0], dtype=np.float64)

_PLAYER = UniversalDuckMotionPlayer(DEFAULT_UNIVERSAL_V3_ONNX)
_BANK = MotionBankIndex(DEFAULT_HELD_OUT_5K_BANK)


def run_prompt_demo(prompt: str, max_seconds_per_move: float = 2.5) -> tuple[str, str]:
    max_frames = max(40, int(round(max_seconds_per_move * 50.0)))
    plan = plan_choreography_from_prompt(prompt, bank=_BANK, max_frames_per_clip=max_frames, bridge_frames=18)

    model = mujoco.MjModel.from_xml_path(str(MJCF_XML))
    data = mujoco.MjData(model)
    qadr = np.array([int(model.joint(n).qposadr[0]) for n in JOINT_NAMES_14])
    dadr = np.array([int(model.joint(n).dofadr[0]) for n in JOINT_NAMES_14])
    tid = int(model.body("trunk_base").id)
    fadr = int(model.jnt_qposadr[model.body_jntadr[tid]])

    clip = plan.trajectory
    data.qpos[fadr : fadr + 3] = [0.0, 0.0, float(np.clip(clip.qpos[0, 2], 0.115, 0.17))]
    data.qpos[fadr + 3 : fadr + 7] = clip.qpos[0, 3:7]
    data.qpos[qadr] = clip.qpos[0, 7:21]
    mujoco.mj_forward(model, data)

    _PLAYER.start(clip)
    prev_qvel = np.zeros(14, dtype=np.float32)
    ren = mujoco.Renderer(model, height=480, width=640)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 0.80
    cam.elevation = -15.0

    frames = []
    errs = []
    fell = False
    T = clip.num_frames - 1
    for k in range(T):
        gr = (data.xmat[tid].reshape(3, 3).T @ WORLD_DOWN).astype(np.float32)
        if gr[2] > -0.35:
            fell = True
            break
        gyro = data.qvel[3:6].astype(np.float32)
        _, tgt, _ = _PLAYER.step(gyro, gr, data.qpos[qadr].astype(np.float32), prev_qvel)
        prev_qvel = data.qvel[dadr].astype(np.float32).copy()
        data.ctrl[:14] = tgt
        for _ in range(4):
            mujoco.mj_step(model, data)
        errs.append(float(np.degrees(np.sqrt(np.mean((data.qpos[qadr] - clip.qpos[min(k + 1, T), 7:21]) ** 2)))))
        if k % 2 == 0:
            tx, ty = float(data.xpos[tid][0]), float(data.xpos[tid][1])
            cam.lookat[:] = [tx, ty, 0.13]
            cam.azimuth = 115.0 + 15.0 * math.sin(k * 0.02)
            ren.update_scene(data, camera=cam)
            frames.append(ren.render())

    tmp_mp4 = Path(tempfile.mkdtemp()) / "microduck_prompt2duck.mp4"
    imageio.mimsave(str(tmp_mp4), frames, fps=25)
    seg_lines = "\n".join(f"- `{s.clause}` -> `{s.clip_id}` ({s.category})" for s in plan.segments)
    summary = (
        f"**Completed:** {'YES (0 falls!)' if not fell else 'Fell'}\n"
        f"**Mean Joint RMSE:** `{np.mean(errs):.2f} deg` over `{len(errs)*0.02:.1f}s`\n\n"
        f"### Planned Unseen Clips\n{seg_lines}"
    )
    return str(tmp_mp4), summary


demo = gr.Interface(
    fn=run_prompt_demo,
    inputs=[
        gr.Textbox(
            value="bow politely, dance salsa, perform spin karate, then sprint forward",
            label="Natural-Language Choreography Prompt",
        ),
        gr.Slider(1.5, 4.0, value=2.5, step=0.5, label="Seconds per Move"),
    ],
    outputs=[gr.Video(label="Microduck Real MuJoCo Rollout"), gr.Markdown(label="Telemetry")],
    title="Microduck Universal DuckMotion v3 (5,102 Clips -> 1 ONNX)",
    description="Type any choreography prompt and watch Microduck chain strictly unseen human mocap clips continuously on ONE 5.01 MiB ONNX policy.",
)

if __name__ == "__main__":
    demo.launch()
