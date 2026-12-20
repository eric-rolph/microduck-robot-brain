"""Interactive HuggingFace Gradio Space for Microduck Universal DuckMotion (Prompt-to-Duck & Zero-Shot Bank).

Supports `v4_pi_fast` (521 KiB, 15-DOF mouth-v1, 41 kHz), `v5_expressive` (15-DOF, contact-aware),
`v4_mouth_v1` (15-DOF), and `v3_5k` (14-DOF) on real 50 Hz BAM M6 MuJoCo physics.
Automatically downloads weights from `eric-rolph/microduck-universal-duckmotion` if not present locally.
"""

from __future__ import annotations

import math
import os
import sys
import tempfile
import threading
from pathlib import Path

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "osmesa")

import gradio as gr
import imageio.v2 as imageio
import mujoco
import numpy as np

from microduck_brain.prompt_to_duck import plan_choreography_from_prompt
from microduck_brain.universal_duckmotion_player import (
    DEFAULT_HELD_OUT_5K_BANK,
    DEFAULT_HELD_OUT_V7_FILTERED_BANK,
    DEFAULT_UNIVERSAL_V3_ONNX,
    DEFAULT_UNIVERSAL_V4_ONNX,
    DEFAULT_UNIVERSAL_V4_PI_ONNX,
    DEFAULT_UNIVERSAL_V5_ONNX,
    DEFAULT_UNIVERSAL_V7_PI_ONNX,
    MotionBankIndex,
    UniversalDuckMotionPlayer,
)

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent if (HERE.parent / "microduck_brain").is_dir() else HERE
HF_MODEL_REPO = "eric-rolph/microduck-universal-duckmotion"
MJCF_14_XML = ROOT / "microduck_brain" / "sim" / "mjcf" / "microduck_walk.xml"
MJCF_15_XML = ROOT / "microduck_brain" / "sim" / "mjcf" / "v2026_12" / "scene_walk.xml"

JOINT_NAMES_14 = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
)
JOINT_NAMES_15 = (
    "left_hip_yaw", "left_hip_roll", "left_hip_pitch", "left_knee", "left_ankle",
    "neck_pitch", "head_pitch", "head_yaw", "head_roll", "mouth",
    "right_hip_yaw", "right_hip_roll", "right_hip_pitch", "right_knee", "right_ankle",
)
WORLD_DOWN = np.array([0.0, 0.0, -1.0], dtype=np.float64)


def _resolve_asset(local_name: str, fallback: Path, hf_rel: str) -> Path:
    for cand in (HERE / local_name, fallback):
        if cand.is_file():
            return cand
    from huggingface_hub import hf_hub_download

    return Path(hf_hub_download(HF_MODEL_REPO, hf_rel))


MODEL_SPECS: dict[str, tuple[str, Path, str]] = {
    "v7_pi_fast (0.80 MiB · 15-DOF · 330-D History · Default)": (
        "universal_duckmotion_v7_pi_fast.onnx",
        DEFAULT_UNIVERSAL_V7_PI_ONNX,
        "v7_pi_fast/universal_duckmotion_v7_pi_fast.onnx",
    ),
    "v4_pi_fast (0.51 MiB · 15-DOF · Legacy)": (
        "universal_duckmotion_v4_pi_fast.onnx",
        DEFAULT_UNIVERSAL_V4_PI_ONNX,
        "v4_mouth_v1/universal_duckmotion_v4_pi_fast.onnx",
    ),
    "v5_expressive (5.03 MiB · 15-DOF · Legacy)": (
        "universal_duckmotion_v5_expressive.onnx",
        DEFAULT_UNIVERSAL_V5_ONNX,
        "v5_expressive/universal_duckmotion_v5_expressive.onnx",
    ),
    "v4_mouth_v1 (5.03 MiB · 15-DOF · Legacy)": (
        "universal_duckmotion_v4_mouth_v1.onnx",
        DEFAULT_UNIVERSAL_V4_ONNX,
        "v4_mouth_v1/universal_duckmotion_v4_mouth_v1.onnx",
    ),
    "v3_5k (5.01 MiB · 14-DOF · Legacy)": (
        "universal_duckmotion_v3_5k.onnx",
        DEFAULT_UNIVERSAL_V3_ONNX,
        "v3_5k/universal_duckmotion_v3_5k.onnx",
    ),
}

_PLAYERS: dict[str, UniversalDuckMotionPlayer] = {}
_BANK: MotionBankIndex | None = None
_PLAYER_LOCK = threading.Lock()


def _get_player(model_label: str) -> UniversalDuckMotionPlayer:
    if model_label not in _PLAYERS:
        local_name, fallback, hf_rel = MODEL_SPECS[model_label]
        _PLAYERS[model_label] = UniversalDuckMotionPlayer(_resolve_asset(local_name, fallback, hf_rel))
    return _PLAYERS[model_label]


def _get_bank() -> MotionBankIndex:
    global _BANK
    if _BANK is None:
        bank_path = _resolve_asset(
            "universal_mocap_5k_held_out_v7_filtered.npz",
            DEFAULT_HELD_OUT_V7_FILTERED_BANK,
            "v7_pi_fast/universal_mocap_5k_held_out_v7_filtered.npz",
        )
        _BANK = MotionBankIndex(bank_path)
    return _BANK


def run_prompt_demo(
    prompt: str,
    model_label: str,
    max_seconds_per_move: float = 2.5,
) -> tuple[str, str]:
    max_frames = max(40, int(round(max_seconds_per_move * 50.0)))
    bank = _get_bank()
    player = _get_player(model_label)
    plan = plan_choreography_from_prompt(prompt, bank=bank, max_frames_per_clip=max_frames, bridge_frames=18)

    is_15 = player.has_mouth and MJCF_15_XML.is_file()
    mjcf_path = MJCF_15_XML if is_15 else MJCF_14_XML
    joint_names = JOINT_NAMES_15 if is_15 else JOINT_NAMES_14
    n_dof = len(joint_names)

    model = mujoco.MjModel.from_xml_path(str(mjcf_path))
    data = mujoco.MjData(model)
    qadr = np.array([int(model.joint(n).qposadr[0]) for n in joint_names])
    dadr = np.array([int(model.joint(n).dofadr[0]) for n in joint_names])
    tid = int(model.body("trunk_base").id)
    fadr = int(model.jnt_qposadr[model.body_jntadr[tid]])

    clip = plan.trajectory
    data.qpos[fadr : fadr + 3] = [0.0, 0.0, float(np.clip(clip.qpos[0, 2], 0.115, 0.17))]
    data.qpos[fadr + 3 : fadr + 7] = clip.qpos[0, 3:7]
    if is_15:
        q0_15 = np.insert(clip.qpos[0, 7:21], 9, 0.0)
        data.qpos[qadr] = q0_15
    else:
        data.qpos[qadr] = clip.qpos[0, 7:21]
    mujoco.mj_forward(model, data)

    prev_qvel = np.zeros(n_dof, dtype=np.float32)
    ren = mujoco.Renderer(model, height=480, width=640)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    cam.distance = 0.80
    cam.elevation = -15.0

    frames = []
    errs = []
    fell = False
    T = clip.num_frames - 1
    try:
        with _PLAYER_LOCK:
            player.start(clip)
            for k in range(T):
                gr_vec = (data.xmat[tid].reshape(3, 3).T @ WORLD_DOWN).astype(np.float32)
                if gr_vec[2] > -0.35:
                    fell = True
                    break
                gyro = data.qvel[3:6].astype(np.float32)
                _, tgt, _ = player.step(gyro, gr_vec, data.qpos[qadr].astype(np.float32), prev_qvel)
                prev_qvel = data.qvel[dadr].astype(np.float32).copy()
                data.ctrl[:n_dof] = tgt[:n_dof]
                for _ in range(4):
                    mujoco.mj_step(model, data)
                q_now_14 = np.delete(data.qpos[qadr], 9) if is_15 else data.qpos[qadr]
                errs.append(float(np.degrees(np.sqrt(np.mean((q_now_14 - clip.qpos[min(k + 1, T), 7:21]) ** 2)))))
                if k % 2 == 0:
                    tx, ty = float(data.xpos[tid][0]), float(data.xpos[tid][1])
                    cam.lookat[:] = [tx, ty, 0.13]
                    cam.azimuth = 115.0 + 15.0 * math.sin(k * 0.02)
                    ren.update_scene(data, camera=cam)
                    frames.append(ren.render())
    finally:
        ren.close()

    tmp_mp4 = Path(tempfile.mkdtemp()) / "microduck_prompt2duck.mp4"
    imageio.mimsave(str(tmp_mp4), frames, fps=25)
    seg_lines = "\n".join(f"- `{s.clause}` -> `{s.clip_id}` ({s.category})" for s in plan.segments)
    summary = (
        f"**Policy:** `{model_label}` (`{player.obs_dim}-D -> {player.action_dim}-D`)\n"
        f"**Completed:** {'YES (0 falls)' if not fell else 'Fell'}\n"
        f"**Mean Joint RMSE:** `{np.mean(errs):.2f} deg` over `{len(errs) * 0.02:.1f}s`\n\n"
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
        gr.Dropdown(
            choices=list(MODEL_SPECS.keys()),
            value=next(iter(MODEL_SPECS.keys())),
            label="Universal DuckMotion Policy",
        ),
        gr.Slider(1.5, 4.0, value=2.5, step=0.5, label="Seconds per Move"),
    ],
    outputs=[gr.Video(label="Microduck Real 50 Hz MuJoCo Rollout"), gr.Markdown(label="Telemetry")],
    examples=[
        ["bow politely, dance salsa, perform spin karate, then sprint forward", "v7_pi_fast (0.80 MiB · 15-DOF · 330-D History · Default)", 2.5],
        ["wave hello, walk forward, celebrate with disco dance, then bow", "v7_pi_fast (0.80 MiB · 15-DOF · 330-D History · Default)", 2.0],
        ["perform spin karate, recover balance, then bow politely", "v4_pi_fast (0.51 MiB · 15-DOF · Legacy)", 2.5],
    ],
    title="Microduck Universal DuckMotion Live (5,102 Clips -> 1 ONNX)",
    description="Type any choreography prompt and watch Microduck chain strictly unseen human mocap clips continuously on real 50 Hz BAM M6 MuJoCo physics.",
)

if __name__ == "__main__":
    demo.launch()
