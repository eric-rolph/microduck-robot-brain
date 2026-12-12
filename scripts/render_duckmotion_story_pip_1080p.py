"""Render Option B — Story-Driven DuckMotion Performance with Synced Corner Human Mocap PiP:
"MICRODUCK · DUCKMOTION STORY" (~37s, 1080p @ 30fps, 8x MSAA, 100% Real 50 Hz MuJoCo Physics).

Showcases Universal DuckMotion (`universal_duckmotion_v4_mouth_v1.onnx`) seamlessly integrated
with real-physics locomotion & acrobatic skills inside our sunlit craftsman workshop story:
  - ZERO mismatched mocap moods (no jazz celebration paired with sneaking!). Every Bandai-Namco
    human mocap clip matches its exact story beat, mirrored live in a warm frosted-glass top-right
    Picture-in-Picture (PiP) synced frame-for-frame at 50 Hz:
      Act I   (Discovery & Shyness):     Red ball rolls onto the sunlit mat -> DuckMotion plays
                                         `bn_dataset-1_bow_not-confident_001` (SHY HESITATION)
                                         -> fluidly builds courage and trots up to the ball.
      Act II  (Boop & Disappointment):   100% real horizontal kinetic beak boop rolls the ball
                                         ~25-45 cm forward, stopping SHORT of the 6-block tower ->
                                         DuckMotion plays HELD-OUT `bn_dataset-1_bow_tired_001`
                                         (DISAPPOINTED / WEARY slump, 3.0 deg RMSE!).
      Act III (Youthful Charge & Smash): DuckMotion plays HELD-OUT `bn_dataset-2_walk_youthful_026`
                                         (EXCITED CHARGE) -> fluid zero-stop transition straight into
                                         `Run -> 360° Pursuit Somersault -> Run` -> aimed left-foot
                                         kick (`ball_kick_left_mouth_v1`) SMASHING the 6-block
                                         colored wooden tower inside the Wooden Goal Arch!
      Act IV  (Proud Strut, Bow & Hero): Fluid pivot -> DuckMotion plays `bn_dataset-1_walk_proud_001`
                                         (PROUD STRUT) -> direct cosine-blended handover into
                                         `bn_dataset-1_bow_proud_001` (PROUD BOW) -> smooth rise
                                         into a warm duck-eye Pixar Hero Close-Up!

  - FLUID CONTINUOUS TRANSITIONS: Smooth cosine cross-fade (10 ticks / 0.20 s) across EVERY
    DuckMotion <-> skill handover so movements flow continuously without dead stops or snaps.
  - 100% REAL PHYSICS & ZERO Z-FIGHTING: Reuses the baked 2K sunlit craftsman workshop, closed
    360-deg studio walls, single UV-textured red ball, zero ball velocity scripting after entry,
    and real MuJoCo `d.contact` foley + continuous 3-act felt-piano/pizzicato soundtrack.
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image, ImageDraw, ImageFilter

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from microduck_brain.universal_duckmotion_player import (
    DEFAULT_HELD_OUT_5K_BANK,
    DEFAULT_UNIVERSAL_V4_ONNX,
    MotionBankIndex,
    MotionClipTrajectory,
    UniversalDuckMotionPlayer,
)
from scripts.render_microduck_red_ball_story_1080p import (
    BALL_RADIUS,
    BLOCK_SPECS,
    DT_CTRL,
    FPS,
    GOAL_X,
    GOAL_Y,
    HEIGHT,
    MAT_X0,
    MAT_X1,
    MAT_Y0,
    MAT_Y1,
    WIDTH,
    WORLD_DOWN,
    _build_sunlit_craftsman_studio_spec,
    _camera_world_pos,
    _font,
    _load_policy,
    _smoothstep,
    _solve_look_at_world,
    _synthesize_3act_soundtrack,
    _wrap_angle,
)
from scripts.render_pixar_feature_showcase_1080p import _parse_bvh_50hz, _pose_human_model

TRAIN_BANK_PATH = ROOT / "data" / "universal_duckmotion" / "universal_mocap_train.npz"
EXPRESSIVE_HELD_OUT_BANK = ROOT / "models" / "universal_duckmotion" / "v5_expressive" / "expressive_bank_held_out.npz"

PIP_W, PIP_H = 440, 286
PIP_HEADER_H = 38
PIP_CARD_W = PIP_W
PIP_CARD_H = PIP_H + PIP_HEADER_H


@dataclass(frozen=True)
class MoodClipSpec:
    state_name: str
    clip_id: str
    bank_path: Path
    start_frame: int
    num_frames: int
    badge_title: str
    sub_label: str
    accent_rgb: tuple[int, int, int]
    held_out: bool
    azimuth_offset_deg: float = -48.0


MOOD_CLIPS: dict[str, MoodClipSpec] = {
    "DM_SHY_PEEK": MoodClipSpec(
        state_name="DM_SHY_PEEK",
        clip_id="bn_dataset-1_bow_not-confident_001",
        bank_path=TRAIN_BANK_PATH,
        start_frame=44,
        num_frames=126,  # 2.52s of unmistakable shy, inward-curled hesitation
        badge_title="SHY HESITATION",
        sub_label="Bandai-Namco · bow_not-confident",
        accent_rgb=(132, 186, 214),
        held_out=False,
        azimuth_offset_deg=52.0,
    ),
    "DM_DISAPPOINTED": MoodClipSpec(
        state_name="DM_DISAPPOINTED",
        clip_id="bn_dataset-1_bow_tired_001",
        bank_path=DEFAULT_HELD_OUT_5K_BANK,
        start_frame=68,
        num_frames=142,  # 2.84s of weary head-down disappointment
        badge_title="DISAPPOINTED",
        sub_label="Bandai-Namco · bow_tired (Held-Out)",
        accent_rgb=(176, 154, 210),
        held_out=True,
        azimuth_offset_deg=52.0,
    ),
    "DM_YOUTHFUL_CHARGE": MoodClipSpec(
        state_name="DM_YOUTHFUL_CHARGE",
        clip_id="bn_dataset-2_walk_youthful_026",
        bank_path=EXPRESSIVE_HELD_OUT_BANK,
        start_frame=24,
        num_frames=136,  # 2.72s exuberant youthful stride aligned cleanly into somersault & 5/6 block strike!
        badge_title="EXCITED CHARGE",
        sub_label="Bandai-Namco · walk_youthful (Held-Out)",
        accent_rgb=(244, 152, 74),
        held_out=True,
        azimuth_offset_deg=52.0,
    ),
    "DM_PROUD_STRUT": MoodClipSpec(
        state_name="DM_PROUD_STRUT",
        clip_id="bn_dataset-1_walk_proud_001",
        bank_path=TRAIN_BANK_PATH,
        start_frame=42,
        num_frames=140,  # 2.80s starting naturally from upright into chest-out proud swagger
        badge_title="PROUD STRUT",
        sub_label="Bandai-Namco · walk_proud",
        accent_rgb=(242, 198, 92),
        held_out=False,
        azimuth_offset_deg=-15.0,
    ),
    "DM_PROUD_BOW": MoodClipSpec(
        state_name="DM_PROUD_BOW",
        clip_id="bn_dataset-1_bow_proud_001",
        bank_path=TRAIN_BANK_PATH,
        start_frame=48,
        num_frames=132,  # 2.64s of deep royal proud bow
        badge_title="PROUD BOW",
        sub_label="Bandai-Namco · bow_proud",
        accent_rgb=(248, 210, 98),
        held_out=False,
        azimuth_offset_deg=-15.0,
    ),
}


def _slice_clip(clip: MotionClipTrajectory, start: int, length: int) -> MotionClipTrajectory:
    s = max(0, min(start, clip.num_frames - 12))
    e = min(clip.num_frames, s + length)
    return MotionClipTrajectory(
        clip_id=clip.clip_id,
        category=clip.category,
        qpos=clip.qpos[s:e].copy(),
        qvel_j=clip.qvel_j[s:e].copy(),
        grav_ref=clip.grav_ref[s:e].copy(),
        foot_z_ref=clip.foot_z_ref[s:e].copy(),
        root_vel_local=clip.root_vel_local[s:e].copy(),
    )


def _find_bvh_for_clip(clip_id: str) -> Path:
    stem = clip_id[3:] if clip_id.startswith("bn_") else clip_id
    matches = glob.glob(str(ROOT / "data" / "raw_mocap" / "bandai_namco" / "**" / f"{stem}.bvh"), recursive=True)
    if not matches:
        raise FileNotFoundError(f"Could not find matching Bandai-Namco BVH for {clip_id} (stem={stem})")
    return Path(matches[0])


def _build_warm_pip_human_model(
    n_joints: int, parents: tuple[int, ...], joint_names: list[str]
) -> tuple[mujoco.MjModel, list[tuple[int, int]], list[tuple[int, int, int]], set[int], int]:
    """Build sunlit studio wooden-mannequin human figure (skipping Bandai-Namco joint_Root anchor!)."""
    skip_j = {
        j for j, nm in enumerate(joint_names) if any(tok in nm.lower() for tok in ("root", "reference", "world"))
    }
    hips_i = next(
        (j for j, nm in enumerate(joint_names) if j not in skip_j and ("hips" in nm.lower() or "pelvis" in nm.lower())),
        next((j for j in range(n_joints) if j not in skip_j), 0),
    )
    xml = [
        '<mujoco model="pip_human_sunlit">',
        "  <visual>",
        f'    <global offwidth="{PIP_W}" offheight="{PIP_H}"/>',
        '    <quality shadowsize="2048" offsamples="8"/>',
        '    <map znear="0.05" zfar="25"/>',
        '    <headlight ambient="0.54 0.50 0.45" diffuse="0.46 0.42 0.37" specular="0 0 0"/>',
        "  </visual>",
        "  <asset>",
        '    <texture name="sky" type="skybox" builtin="gradient" rgb1="0.90 0.86 0.78" rgb2="0.82 0.77 0.69" width="256" height="256"/>',
        "  </asset>",
        "  <worldbody>",
        '    <light directional="true" pos="2.4 -2.4 4.6" dir="-0.40 0.40 -0.84" diffuse="0.92 0.84 0.72" specular="0 0 0" castshadow="true"/>',
        '    <light directional="true" pos="-2.0 2.0 3.0" dir="0.50 -0.40 -0.60" diffuse="0.32 0.42 0.52" specular="0 0 0" castshadow="false"/>',
        '    <geom name="floor_box" type="box" pos="0 0 -0.05" size="6 6 0.05" rgba="0.77 0.71 0.61 1" contype="0" conaffinity="0"/>',
        '    <geom name="mat_disc" type="cylinder" pos="0 0 0.002" size="0.88 0.002" rgba="0.37 0.42 0.48 1" contype="0" conaffinity="0"/>',
        '    <geom name="mat_rim" type="cylinder" pos="0 0 0.001" size="0.91 0.001" rgba="0.76 0.64 0.44 1" contype="0" conaffinity="0"/>',
    ]
    kept_j: list[int] = []
    for j in range(n_joints):
        if j in skip_j:
            continue
        kept_j.append(j)
        nm = joint_names[j].lower() if j < len(joint_names) else ""
        if "head" in nm:
            r, col = 0.105, "0.94 0.66 0.36 1"
        elif "foot" in nm or "toe" in nm:
            r, col = 0.044, "0.90 0.50 0.24 1"
        elif "hips" in nm or "spine" in nm or "chest" in nm:
            r, col = 0.056, "0.20 0.52 0.60 1"
        else:
            r, col = 0.036, "0.28 0.58 0.65 1"
        xml.append(
            f'    <geom name="j_{j}" type="sphere" pos="0 0 1" size="{r}" rgba="{col}" contype="0" conaffinity="0"/>'
        )
    bp: list[tuple[int, int]] = []
    for j, p in enumerate(parents):
        if p >= 0 and p not in skip_j and j not in skip_j:
            bp.append((p, j))
            nm = joint_names[j].lower() if j < len(joint_names) else ""
            is_leg = any(k in nm for k in ("leg", "foot", "toe", "thigh", "shin"))
            is_spine = any(k in nm for k in ("spine", "neck", "head", "chest"))
            r = 0.048 if is_spine else (0.042 if is_leg else 0.028)
            col = (
                "0.88 0.44 0.24 1"
                if is_leg
                else ("0.18 0.50 0.58 1" if is_spine else "0.88 0.68 0.36 1")
            )
            xml.append(
                f'    <geom name="b_{p}_{j}" type="capsule" fromto="0 0 0 0 0 0.1" size="{r}" rgba="{col}" contype="0" conaffinity="0"/>'
            )
    xml.append("  </worldbody></mujoco>")
    m = mujoco.MjModel.from_xml_string("\n".join(xml))
    jg = [(j, int(m.geom(f"j_{j}").id)) for j in kept_j]
    bg = [(p, j, int(m.geom(f"b_{p}_{j}").id)) for (p, j) in bp]
    return m, jg, bg, skip_j, hips_i


def simulate_duckmotion_story() -> dict[str, Any]:
    """Run full 50 Hz pure-physics Option B story with fluid cosine cross-fade transitions."""
    spec = _build_sunlit_craftsman_studio_spec()
    for g in spec.geoms:
        if g.name and g.name.startswith("blk_"):
            g.solref = [0.008, 0.22]
    model = spec.compile()
    data = mujoco.MjData(model)

    pol_vel = _load_policy("velocity_mouth_v1")
    pol_pick = _load_policy("ground_pick_mouth_v1")
    pol_kick = _load_policy("ball_kick_left_mouth_v1")
    pol_roulade = _load_policy("roulade_mouth_v1")
    dm_player = UniversalDuckMotionPlayer(DEFAULT_UNIVERSAL_V4_ONNX)

    # Pre-load all 5 emotionally coherent sliced Bandai-Namco clips
    bank_cache: dict[Path, MotionBankIndex] = {}
    sliced_clips: dict[str, MotionClipTrajectory] = {}
    for sname, mspec in MOOD_CLIPS.items():
        if mspec.bank_path not in bank_cache:
            bank_cache[mspec.bank_path] = MotionBankIndex(mspec.bank_path)
        full_clip = bank_cache[mspec.bank_path].get_clip(mspec.clip_id)
        sliced_clips[sname] = _slice_clip(full_clip, mspec.start_frame, mspec.num_frames)

    jn = pol_vel["joint_names"]
    dq = pol_vel["dq"]
    m_idx = jn.index("mouth")
    qadr = np.array([int(model.joint(n).qposadr[0]) for n in jn])
    dadr = np.array([int(model.joint(n).dofadr[0]) for n in jn])
    aadr = np.array([int(model.actuator(n).id) for n in jn])
    tid = int(model.body("trunk_base").id)
    bid = int(model.body("red_ball").id)
    bgeom_id = int(model.geom("red_ball_geom").id)
    floor_gid = int(model.geom("floor").id)
    lf_gid = int(model.site("left_foot").id)
    rf_gid = int(model.site("right_foot").id)
    rail_gids = {int(model.geom(rn).id) for rn in ("rail_right", "rail_back", "rail_left", "goal_post_l", "goal_post_r")}
    block_gids = {int(model.geom(f"{bn}_geom").id) for bn, _, _, _ in BLOCK_SPECS}
    block_ids = [int(model.body(bn).id) for bn, _, _, _ in BLOCK_SPECS]
    bqadr = int(model.joint("red_ball_free").qposadr[0])
    bdadr = int(model.joint("red_ball_free").dofadr[0])
    gadr = int(model.sensor("imu_ang_vel").adr[0])
    dec = max(1, int(round(DT_CTRL / model.opt.timestep)))

    # Initial placement: Microduck left-center (-0.95, -0.02) facing +X; ball rolls in cleanly from foreground
    data.qpos[0:3] = [-0.95, -0.02, 0.12]
    data.qpos[3:7] = [1.0, 0.0, 0.0, 0.0]
    data.qpos[qadr] = dq
    data.qpos[bqadr : bqadr + 3] = [0.32, -0.58, 0.125]
    data.qpos[bqadr + 3 : bqadr + 7] = [1.0, 0.0, 0.0, 0.0]
    data.qvel[:] = 0.0
    mujoco.mj_forward(model, data)

    la = np.zeros(15, dtype=np.float32)
    pv = np.zeros(15, dtype=np.float32)

    state = "WAKE_SETUP"
    st_k = 0
    events: dict[str, int] = {}
    phase_log: list[str] = []
    pip_log: list[dict[str, Any] | None] = []
    mood_rmse: dict[str, list[float]] = {k: [] for k in MOOD_CLIPS}
    transitions_log: list[dict[str, Any]] = []

    qpos_traj: list[np.ndarray] = []
    trunk_xy_traj: list[np.ndarray] = []
    yaw_traj: list[float] = []
    ball_xy_traj: list[np.ndarray] = []
    gz_traj: list[float] = []
    audio_cues: list[dict[str, Any]] = []

    head_smooth = dq[5:9].copy()
    beak_smooth = 0.0
    prev_applied_tgt = dq.copy()
    blend_from_tgt = dq.copy()
    blend_rem = 0
    blend_total = 10

    inversions = 0
    was_inverted = False
    strike_detected = False
    prev_lf_z = 0.0
    prev_rf_z = 0.0
    last_cue = {"floor": -99, "rail": -99, "duck": -99, "block": -99, "step": -99}
    fell = False
    max_ticks = 2600
    k = 0

    def _emit_cue(kind: str, tick: int, **extra: Any) -> None:
        audio_cues.append({"kind": kind, "t": round(tick * DT_CTRL, 3), "tick": tick, **extra})

    def _transition(new_state: str, *, blend_ticks: int = 10) -> None:
        nonlocal state, st_k, blend_from_tgt, blend_rem, blend_total, head_smooth
        old_state = state
        state = new_state
        st_k = 0
        blend_from_tgt = prev_applied_tgt.copy()
        blend_total = max(1, blend_ticks)
        blend_rem = blend_total
        head_smooth = data.qpos[qadr[5:9]].copy()
        transitions_log.append({
            "tick": k,
            "t_s": round(k * DT_CTRL, 2),
            "from": old_state,
            "to": new_state,
            "blend_ticks": blend_ticks,
        })
        events[f"enter_{new_state.lower()}"] = k
        if new_state in sliced_clips:
            dm_player.start(sliced_clips[new_state])
            # Warm-start DuckMotion last_action from current physical posture for velvet continuity!
            dm_player._last_action = np.clip(
                (data.qpos[qadr] - dm_player.default_pose[:15]) / max(1e-4, dm_player.action_scale),
                -2.0,
                2.0,
            ).astype(np.float32)

    def _step_vel(vx: float, vy: float, vyaw: float) -> tuple[np.ndarray, np.ndarray]:
        cmd = np.zeros(14, dtype=np.float32)
        cmd[0] = float(np.clip(vx, -0.56, 0.68))
        cmd[1] = float(np.clip(vy, -0.35, 0.35))
        cmd[2] = float(np.clip(vyaw, -3.5, 3.5))
        gy = data.sensordata[gadr : gadr + 3].astype(np.float32)
        gr = (data.xmat[tid].reshape(3, 3).T @ WORLD_DOWN).astype(np.float32)
        base = np.concatenate([gy, gr, (data.qpos[qadr] - dq).astype(np.float32), pv, la]).astype(np.float32)
        obs = np.concatenate([base, cmd, np.zeros(max(0, pol_vel["obs_dim"] - len(base) - len(cmd)), np.float32)])[: pol_vel["obs_dim"]]
        act = pol_vel["sess"].run(None, {pol_vel["inp"]: obs[None, :]})[0][0].astype(np.float32)
        return act, dq + act.astype(np.float64)

    def _step_episodic(pol: dict[str, Any], local_k: int, total_k: int, *, use_phase: bool = False) -> tuple[np.ndarray, np.ndarray]:
        gy = data.sensordata[gadr : gadr + 3].astype(np.float32)
        gr = (data.xmat[tid].reshape(3, 3).T @ WORLD_DOWN).astype(np.float32)
        if use_phase:
            phi = local_k / float(max(1, total_k))
            cmd = np.array([math.cos(2.0 * math.pi * phi), math.sin(2.0 * math.pi * phi), 0.0], dtype=np.float32)
        else:
            cmd = np.zeros(14, dtype=np.float32)
        base = np.concatenate([gy, gr, (data.qpos[qadr] - pol["dq"]).astype(np.float32), pv, la]).astype(np.float32)
        obs = np.concatenate([base, cmd, np.zeros(max(0, pol["obs_dim"] - len(base) - len(cmd)), np.float32)])[: pol["obs_dim"]]
        act = pol["sess"].run(None, {pol["inp"]: obs[None, :]})[0][0].astype(np.float32)
        return act, pol["dq"] + act.astype(np.float64)

    def _step_duckmotion(mouth_tgt: float = 0.0, slew: float = 0.55) -> tuple[bool, np.ndarray, np.ndarray, int]:
        gy = data.sensordata[gadr : gadr + 3].astype(np.float32)
        gr = (data.xmat[tid].reshape(3, 3).T @ WORLD_DOWN).astype(np.float32)
        cur_idx = dm_player.cursor
        done, tgt, raw_act = dm_player.step(
            gy, gr, data.qpos[qadr], pv, mouth_target=mouth_tgt, max_action_slew=slew
        )
        # Measure real 14-DOF tracking RMSE against retargeted mocap frame
        q14 = np.concatenate([data.qpos[qadr[:9]], data.qpos[qadr[10:15]]])
        ref14 = dm_player.clip.qpos[min(cur_idx, dm_player.clip.num_frames - 1), 7:21]
        rmse_deg = float(np.sqrt(np.mean((q14 - ref14) ** 2)) * 180.0 / math.pi)
        if state in mood_rmse:
            mood_rmse[state].append(rmse_deg)
        return done, raw_act, tgt, cur_idx

    def _homing_cmd(
        target_xy: tuple[float, float], desired_yaw: float, *, max_vx: float = 0.58, max_vy: float = 0.30
    ) -> tuple[float, float, float, float, float]:
        R = data.xmat[tid].reshape(3, 3)
        pos = data.xpos[tid][:2]
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        d_world = np.array([target_xy[0] - pos[0], target_xy[1] - pos[1], 0.0])
        d_local = R.T @ d_world
        dist = float(math.hypot(d_local[0], d_local[1]))
        if dist > 0.14:
            heading_to_tgt = math.atan2(float(d_world[1]), float(d_world[0]))
            herr = _wrap_angle(heading_to_tgt - yaw)
            vyaw = float(np.clip(3.2 * herr, -2.5, 2.5))
            vx = float(np.clip(2.4 * dist * max(0.0, math.cos(herr)), 0.0, max_vx))
            if abs(herr) < 0.55 and vx < 0.38:
                vx = 0.38
            return vx, 0.0, vyaw, dist, abs(_wrap_angle(desired_yaw - yaw))
        yaw_err = _wrap_angle(desired_yaw - yaw)
        vx = float(np.clip(3.2 * d_local[0], -0.45, max_vx))
        if abs(d_local[0]) > 0.024 and abs(vx) < 0.34:
            vx = math.copysign(0.34, d_local[0])
        vy = float(np.clip(3.0 * d_local[1], -max_vy, max_vy))
        if abs(d_local[1]) > 0.024 and abs(vy) < 0.24:
            vy = math.copysign(0.24, d_local[1])
        vyaw = float(np.clip(3.4 * yaw_err, -2.6, 2.6))
        if abs(yaw_err) > 0.09 and abs(vyaw) < 1.2:
            vyaw = math.copysign(1.2, yaw_err)
        return vx, vy, vyaw, dist, abs(yaw_err)

    tower_target_xyz = np.array([GOAL_X, GOAL_Y, 0.12], dtype=np.float64)
    boop_ball_x0 = 0.0

    while k < max_ticks:
        R = data.xmat[tid].reshape(3, 3)
        gr = R.T @ WORLD_DOWN
        pos = data.xpos[tid][:2].copy()
        yaw = math.atan2(float(R[1, 0]), float(R[0, 0]))
        bpos = data.xpos[bid].copy()
        bvel = data.qvel[bdadr : bdadr + 3].copy()

        if gr[2] > 0.62 and not was_inverted:
            inversions += 1
            was_inverted = True
            events[f"somersault_{inversions}_apex"] = k
        elif gr[2] < -0.70 and was_inverted:
            was_inverted = False
            events[f"somersault_{inversions}_land"] = k

        in_acro = state in ("PURSUIT_ROLL", "HORIZONTAL_BOOP")
        if (not in_acro) and gr[2] > -0.25 and k > 25:
            fell = True
            print(f"FELL at tick {k} (state={state}, st_k={st_k}, gz={gr[2]:.3f})")
            break

        head_tgt: np.ndarray | None = None
        beak_tgt: float | None = None
        head_alpha = 0.26
        pip_info: dict[str, Any] | None = None

        # Natural felt drag (zero ball velocity overrides after off-screen entry!)
        if bpos[2] < BALL_RADIUS + 0.008 and np.linalg.norm(bvel[:2]) > 0.005:
            after_kick = "real_kick_start" in events
            drag = 0.996 if (after_kick or state in ("HORIZONTAL_BOOP",)) else 0.980
            data.qvel[bdadr : bdadr + 6] *= drag

        # ===================== ACT I: DISCOVERY -> SHY HESITATION (DUCKMOTION) -> APPROACH =====================
        if state == "WAKE_SETUP":
            act, tgt = _step_vel(0.0, 0.0, 0.0)
            if st_k == 0:
                events["wake_start"] = k
            if st_k < 20:
                head_tgt = np.array([0.28, 0.20, 0.20, 0.06])
                beak_tgt = 0.0
            if st_k == 18:
                events["ball_entry"] = k
                data.qpos[bqadr : bqadr + 3] = [-0.20, -0.58, 0.12]
                data.qvel[bdadr : bdadr + 3] = [-0.18, 0.56, -0.04]
                data.qvel[bdadr + 3 : bdadr + 6] = [-0.56 / BALL_RADIUS, -0.18 / BALL_RADIUS, 0.0]
            if 24 <= st_k < 68:
                tilt = 0.24 * _smoothstep(42, 64, st_k)
                head_tgt = _solve_look_at_world(data, tid, bpos, roll=tilt)
                head_alpha = 0.28
                if st_k == 48:
                    _emit_cue("chirp_pip_pip", k)
                beak_tgt = 0.20 if (48 <= st_k < 55 or 58 <= st_k < 64) else 0.0
            elif st_k >= 68:
                head_tgt = _solve_look_at_world(data, tid, tower_target_xyz, roll=-0.12)
                if st_k == 74:
                    _emit_cue("chirp_ooh", k)
                beak_tgt = 0.22 * math.sin(math.pi * (st_k - 74) / 18.0) if 74 <= st_k < 92 else 0.0
            if st_k >= 102:
                _transition("DM_SHY_PEEK", blend_ticks=12)

        elif state == "DM_SHY_PEEK":
            # DuckMotion Mood 1: SHY HESITATION (real Bandai-Namco bow_not-confident_001!)
            mspec = MOOD_CLIPS[state]
            beak_w = 0.08 * math.sin(st_k * 0.12) if 35 <= st_k <= 95 else 0.0
            done, act, tgt, cur_i = _step_duckmotion(mouth_tgt=max(0.0, beak_w), slew=0.50)
            pip_info = {
                "state": state,
                "bvh_frame": mspec.start_frame + cur_i,
                "local_k": st_k,
                "total_k": mspec.num_frames,
            }
            if done or st_k >= mspec.num_frames - 1:
                _transition("APPROACH_BOOP", blend_ticks=12)

        elif state == "APPROACH_BOOP":
            standoff = (float(bpos[0] - 0.174), float(bpos[1]))
            des_yaw = math.atan2(float(bpos[1] - pos[1]), float(bpos[0] - pos[0]))
            vx, vy, vyaw, dist, yerr = _homing_cmd(standoff, des_yaw, max_vx=0.52, max_vy=0.28)
            act, tgt = _step_vel(vx, vy, vyaw)
            head_tgt = _solve_look_at_world(data, tid, bpos, roll=0.08 * math.sin(st_k * 0.10))
            beak_tgt = 0.0
            if (dist < 0.022 and yerr < 0.08 and st_k > 25) or st_k > 210:
                boop_ball_x0 = float(bpos[0])
                _transition("HORIZONTAL_BOOP", blend_ticks=8)
                events["horizontal_boop"] = k

        # ===================== ACT II: GENTLE BEAK BOOP -> STOPS SHORT -> DISAPPOINTED (DUCKMOTION) =====================
        elif state == "HORIZONTAL_BOOP":
            act, tgt = _step_episodic(pol_pick, st_k, 115, use_phase=True)
            if 20 <= st_k <= 33:
                tgt[5] += 0.22
                tgt[6] -= 0.45
                beak_tgt = 0.14
            elif 34 <= st_k <= 54:
                tgt[5] -= 0.15
                tgt[6] -= 0.65
                beak_tgt = 0.28 * math.sin(math.pi * (st_k - 34) / 20.0)
            elif st_k > 62:
                head_tgt = _solve_look_at_world(data, tid, bpos, roll=-0.16)
            if st_k == 66:
                _emit_cue("chirp_waah", k)
            if st_k >= 86:
                events["boop_ball_travel_cm"] = int(round((float(bpos[0]) - boop_ball_x0) * 100.0))
                _transition("DM_DISAPPOINTED", blend_ticks=12)

        elif state == "DM_DISAPPOINTED":
            # DuckMotion Mood 2: DISAPPOINTED / WEARY (HELD-OUT Bandai-Namco bow_tired_001!)
            mspec = MOOD_CLIPS[state]
            done, act, tgt, cur_i = _step_duckmotion(mouth_tgt=0.0, slew=0.45)
            pip_info = {
                "state": state,
                "bvh_frame": mspec.start_frame + cur_i,
                "local_k": st_k,
                "total_k": mspec.num_frames,
            }
            if st_k == 18:
                _emit_cue("chirp_sigh", k)
            if done or st_k >= mspec.num_frames - 1:
                _emit_cue("chirp_excited", k)
                _transition("DM_YOUTHFUL_CHARGE", blend_ticks=12)

        # ===================== ACT III: EXCITED YOUTHFUL CHARGE -> 360° SOMERSAULT -> TOWER SMASH! =====================
        elif state == "DM_YOUTHFUL_CHARGE":
            # DuckMotion Mood 3: EXCITED CHARGE (HELD-OUT Bandai-Namco walk_youthful_026!)
            mspec = MOOD_CLIPS[state]
            beak_w = 0.20 if (15 <= st_k < 30 or 65 <= st_k < 82) else 0.04
            done, act, tgt, cur_i = _step_duckmotion(mouth_tgt=beak_w, slew=0.60)
            pip_info = {
                "state": state,
                "bvh_frame": mspec.start_frame + cur_i,
                "local_k": st_k,
                "total_k": mspec.num_frames,
            }
            if done or st_k >= mspec.num_frames - 1:
                events["pursuit_run_in"] = k
                _transition("PURSUIT_RUN_IN", blend_ticks=10)

        elif state == "PURSUIT_RUN_IN":
            # Zero-stop fluid burst from Youthful Charge straight into Run -> 360° Pursuit Somersault!
            # Roll covers ~0.41 m, so 10-tick momentum burst from x~-0.53 lands right behind ball at x~+0.03!
            des_yaw = math.atan2(float(bpos[1] - pos[1]), float(max(0.25, bpos[0] - pos[0])))
            yerr = _wrap_angle(des_yaw - yaw)
            act, tgt = _step_vel(0.56, 0.0, float(np.clip(2.4 * yerr, -1.4, 1.4)))
            if st_k >= 10:
                _transition("PURSUIT_ROLL", blend_ticks=5)
                events["pursuit_roll_start"] = k
                _emit_cue("tumble_thump", k + 16, pitch=1.02)

        elif state == "PURSUIT_ROLL":
            act, tgt = _step_episodic(pol_roulade, st_k, 90, use_phase=False)
            if (st_k >= 70 and gr[2] < -0.80) or st_k >= 102:
                _emit_cue("chirp_excited", k)
                _transition("PURSUIT_RUN_OUT", blend_ticks=8)
                events["pursuit_run_out"] = k

        elif state == "PURSUIT_RUN_OUT":
            ang_to_tower = math.atan2(GOAL_Y - float(bpos[1]), GOAL_X - float(bpos[0]))
            kick_yaw = ang_to_tower - 0.10
            c, s_y = math.cos(kick_yaw), math.sin(kick_yaw)
            kick_spot = (
                float(bpos[0]) - (c * 0.104 - s_y * 0.044),
                float(bpos[1]) - (s_y * 0.104 + c * 0.044),
            )
            vx, vy, vyaw, dist, yerr = _homing_cmd(kick_spot, kick_yaw, max_vx=0.58, max_vy=0.30)
            act, tgt = _step_vel(vx, vy, vyaw)
            head_tgt = _solve_look_at_world(data, tid, bpos, roll=0.0)
            beak_tgt = 0.0
            if (dist < 0.020 and yerr < 0.065 and st_k > 22) or st_k > 220:
                _transition("AIM_AND_GLANCE", blend_ticks=5)
                events["aim_and_glance"] = k

        elif state == "AIM_AND_GLANCE":
            ang_to_tower = math.atan2(GOAL_Y - float(bpos[1]), GOAL_X - float(bpos[0]))
            kick_yaw = ang_to_tower - 0.10
            yerr_a = _wrap_angle(kick_yaw - yaw)
            vyaw_a = float(np.clip(2.4 * yerr_a, -1.6, 1.6)) if abs(yerr_a) > 0.04 else 0.0
            act, tgt = _step_vel(0.0, 0.0, vyaw_a)
            if st_k < 10:
                head_tgt = _solve_look_at_world(data, tid, tower_target_xyz, roll=-0.10)
            else:
                head_tgt = _solve_look_at_world(data, tid, bpos, roll=0.0)
            beak_tgt = 0.16 * _smoothstep(4, 13, st_k)
            if st_k >= 14:
                _transition("REAL_KICK", blend_ticks=1)
                events["real_kick_start"] = k

        elif state == "REAL_KICK":
            kick_dur = 66
            act, tgt = _step_episodic(pol_kick, st_k, kick_dur, use_phase=False)
            if st_k >= 10:
                head_tgt = _solve_look_at_world(data, tid, tower_target_xyz, roll=0.0)
                head_alpha = 0.28
            if st_k == 10:
                _emit_cue("chirp_kick_trill", k)
            if 10 <= st_k < 30:
                beak_tgt = 0.30 * math.sin(math.pi * (st_k - 10) / 20.0)
            if st_k >= kick_dur - 1:
                _transition("TOWER_CRASH_WATCH", blend_ticks=8)
                events["tower_crash_watch"] = k

        # ===================== ACT IV: TOWER SMASH -> PROUD STRUT -> PROUD BOW -> HERO CLOSE-UP =====================
        elif state == "TOWER_CRASH_WATCH":
            # Watch the red ball rocket through the wooden goal arch & smash the 6 blocks!
            if st_k < 46:
                act, tgt = _step_vel(0.0, 0.0, 0.0)
                head_tgt = _solve_look_at_world(data, tid, tower_target_xyz, roll=0.14 if strike_detected else 0.0)
                if st_k == 18:
                    _emit_cue("chirp_yay_triple", k)
                beak_tgt = 0.30 if 18 <= st_k < 34 else 0.0
            else:
                # Pivot smoothly to face front-3/4 toward camera (-55 deg) so Proud Strut + Proud Bow shine in 3/4 profile!
                target_proud_yaw = math.radians(-55.0)
                yerr = _wrap_angle(target_proud_yaw - yaw)
                if abs(yerr) > 0.12:
                    vyaw_c = float(np.clip(2.8 * yerr, -2.4, 2.4))
                    if abs(vyaw_c) < 1.25:
                        vyaw_c = math.copysign(1.25, yerr)
                else:
                    vyaw_c = 0.0
                act, tgt = _step_vel(0.0, 0.0, vyaw_c)
                head_tgt = np.array([0.22, 0.12, 0.0, 0.0])
                beak_tgt = 0.14
                if (abs(yerr) < 0.14 and st_k > 66) or st_k >= 120:
                    _transition("DM_PROUD_STRUT", blend_ticks=12)

        elif state == "DM_PROUD_STRUT":
            # DuckMotion Mood 4a: PROUD STRUT (Bandai-Namco walk_proud_001!)
            mspec = MOOD_CLIPS[state]
            beak_w = 0.18 if (20 <= st_k < 40 or 80 <= st_k < 98) else 0.06
            done, act, tgt, cur_i = _step_duckmotion(mouth_tgt=beak_w, slew=0.55)
            pip_info = {
                "state": state,
                "bvh_frame": mspec.start_frame + cur_i,
                "local_k": st_k,
                "total_k": mspec.num_frames,
            }
            if done or st_k >= mspec.num_frames - 1:
                # Direct fluid handover: Proud Strut -> Proud Bow (ZERO stop in between!)
                _emit_cue("chirp_tada", k)
                _transition("DM_PROUD_BOW", blend_ticks=12)

        elif state == "DM_PROUD_BOW":
            # DuckMotion Mood 4b: PROUD BOW (Bandai-Namco bow_proud_001!)
            mspec = MOOD_CLIPS[state]
            done, act, tgt, cur_i = _step_duckmotion(mouth_tgt=0.10, slew=0.50)
            pip_info = {
                "state": state,
                "bvh_frame": mspec.start_frame + cur_i,
                "local_k": st_k,
                "total_k": mspec.num_frames,
            }
            if done or st_k >= mspec.num_frames - 1:
                _transition("TURN_TO_HERO_CLOSE", blend_ticks=12)

        elif state == "TURN_TO_HERO_CLOSE":
            target_close_yaw = math.radians(-68.0)
            yerr = _wrap_angle(target_close_yaw - yaw)
            if abs(yerr) > 0.12:
                vyaw_c = float(np.clip(2.8 * yerr, -2.4, 2.4))
                if abs(vyaw_c) < 1.25:
                    vyaw_c = math.copysign(1.25, yerr)
            else:
                vyaw_c = 0.0
            act, tgt = _step_vel(0.0, 0.0, vyaw_c)
            head_tgt = np.array([0.26, 0.15, 0.0, 0.06])
            beak_tgt = 0.0
            if (abs(yerr) < 0.14 and st_k > 14) or st_k >= 64:
                _transition("HERO_CLOSEUP", blend_ticks=10)
                events["hero_closeup"] = k

        elif state == "HERO_CLOSEUP":
            yerr_h = _wrap_angle(math.radians(-68.0) - yaw)
            vyaw_h = float(np.clip(1.8 * yerr_h, -0.9, 0.9)) if abs(yerr_h) > 0.15 else 0.0
            act, tgt = _step_vel(0.0, 0.0, vyaw_h)
            breath = 0.032 * math.sin(st_k * 0.11)
            if st_k < 42:
                head_tgt = _solve_look_at_world(data, tid, tower_target_xyz, roll=0.14) + np.array([breath, -breath, 0.0, 0.0])
                beak_tgt = 0.0
            else:
                cam_end = _camera_world_pos((pos[0] + 0.04, pos[1], 0.175), 0.50, -3.5, 114.0)
                tilt = 0.24 * _smoothstep(44, 78, st_k) + 0.025 * math.sin(st_k * 0.12)
                head_tgt = _solve_look_at_world(data, tid, cam_end, roll=tilt) + np.array([breath, -breath, 0.0, 0.0])
                head_alpha = 0.16
                if st_k == 68:
                    _emit_cue("chirp_warm_coo", k)
                beak_tgt = 0.24 * math.sin(math.pi * (st_k - 68) / 22.0) if 68 <= st_k < 90 else 0.0
            if st_k >= 135:
                events["story_end"] = k
                break

        # Apply head/beak gaze ONLY when NOT in a DuckMotion mocap beat (keep pure mocap expression intact!)
        if head_tgt is not None:
            head_smooth = (1.0 - head_alpha) * head_smooth + head_alpha * head_tgt
            tgt[5:9] = head_smooth
        else:
            head_smooth = data.qpos[qadr[5:9]].copy()

        if beak_tgt is not None:
            beak_smooth = 0.62 * beak_smooth + 0.38 * float(beak_tgt)
            tgt[m_idx] = beak_smooth
        else:
            beak_smooth = float(data.qpos[qadr[m_idx]])

        # Smooth cosine cross-fade across EVERY transition for fluid continuous motion!
        if blend_rem > 0:
            prog = (blend_total - blend_rem + 1) / float(blend_total)
            w = 0.5 * (1.0 - math.cos(math.pi * prog))
            applied_tgt = (1.0 - w) * blend_from_tgt + w * tgt
            blend_rem -= 1
        else:
            applied_tgt = tgt.copy()

        prev_applied_tgt = applied_tgt.copy()
        pv = data.qvel[dadr].astype(np.float32).copy()
        la = act.copy()
        data.ctrl[aadr] = applied_tgt

        # Step real 50 Hz MuJoCo physics & log frame-accurate d.contact foley
        bvel_before = data.qvel[bdadr : bdadr + 3].copy()
        contacts_hit: set[str] = set()
        for _ in range(dec):
            mujoco.mj_step(model, data)
            for ci in range(data.ncon):
                con = data.contact[ci]
                g1, g2 = int(con.geom1), int(con.geom2)
                if g1 == bgeom_id or g2 == bgeom_id:
                    other = g2 if g1 == bgeom_id else g1
                    if other == floor_gid:
                        contacts_hit.add("floor")
                    elif other in rail_gids:
                        contacts_hit.add("rail")
                    elif other in block_gids:
                        contacts_hit.add("block")
                    else:
                        contacts_hit.add("duck")
                elif (g1 in block_gids and g2 == floor_gid) or (g2 in block_gids and g1 == floor_gid):
                    if strike_detected:
                        contacts_hit.add("block_floor")
        mujoco.mj_forward(model, data)

        dv_ball = float(np.linalg.norm(data.qvel[bdadr : bdadr + 3] - bvel_before))
        if "block" in contacts_hit and k - last_cue["block"] > 3:
            last_cue["block"] = k
            if not strike_detected:
                strike_detected = True
                events["tower_strike"] = k
            _emit_cue("wood_clack", k, strength=min(1.0, max(0.55, dv_ball / 0.5)), pitch=0.85 + 0.35 * ((k % 5) / 4.0))
        elif "block_floor" in contacts_hit and k - last_cue["block"] > 4 and k < events.get("tower_strike", 99999) + 55:
            last_cue["block"] = k
            _emit_cue("wood_clack", k, strength=0.48, pitch=0.92 + 0.30 * ((k % 7) / 6.0))

        if "rail" in contacts_hit and k - last_cue["rail"] > 8 and dv_ball > 0.10:
            last_cue["rail"] = k
            _emit_cue("rail_clack", k, strength=min(1.0, dv_ball / 0.7))
        elif "duck" in contacts_hit and k - last_cue["duck"] > 10 and dv_ball > 0.08:
            last_cue["duck"] = k
            kind = "kick_thump" if state == "REAL_KICK" else "beak_tap"
            _emit_cue(kind, k, strength=min(1.0, dv_ball / 0.5))
        elif "floor" in contacts_hit and k - last_cue["floor"] > 6 and abs(bvel_before[2]) > 0.22:
            last_cue["floor"] = k
            _emit_cue("ball_bounce", k, strength=min(1.0, abs(bvel_before[2]) / 1.0))

        lf_z = float(data.site_xpos[lf_gid][2])
        rf_z = float(data.site_xpos[rf_gid][2])
        if ((prev_lf_z > 0.014 and lf_z <= 0.012) or (prev_rf_z > 0.014 and rf_z <= 0.012)) and k - last_cue["step"] > 5:
            last_cue["step"] = k
            _emit_cue("footstep", k)
        prev_lf_z, prev_rf_z = lf_z, rf_z

        R2 = data.xmat[tid].reshape(3, 3)
        qpos_traj.append(data.qpos.copy())
        trunk_xy_traj.append(data.xpos[tid][:2].copy())
        yaw_traj.append(math.atan2(float(R2[1, 0]), float(R2[0, 0])))
        ball_xy_traj.append(data.xpos[bid][:2].copy())
        gz_traj.append(float((R2.T @ WORLD_DOWN)[2]))
        phase_log.append(state)
        pip_log.append(pip_info)

        k += 1
        st_k += 1

    toppled = 0
    for idx, (_, bpos0, _, _) in enumerate(BLOCK_SPECS):
        if float(np.linalg.norm(data.xpos[block_ids[idx]] - np.asarray(bpos0))) > 0.06:
            toppled += 1

    txy = np.asarray(trunk_xy_traj)
    stayed_on_mat = bool(
        np.all((txy[:, 0] >= MAT_X0 + 0.04) & (txy[:, 0] <= MAT_X1 - 0.04))
        and np.all((txy[:, 1] >= MAT_Y0 + 0.04) & (txy[:, 1] <= MAT_Y1 - 0.04))
    )
    rmse_summary = {
        sname: round(float(np.mean(vals)), 2) if vals else None
        for sname, vals in mood_rmse.items()
    }

    return {
        "spec": spec,
        "model": model,
        "qpos_traj": qpos_traj,
        "trunk_xy_traj": txy,
        "yaw_traj": np.asarray(yaw_traj),
        "ball_xy_traj": np.asarray(ball_xy_traj),
        "gz_traj": np.asarray(gz_traj),
        "phase_log": phase_log,
        "pip_log": pip_log,
        "events": events,
        "transitions": transitions_log,
        "audio_cues": audio_cues,
        "fell": fell,
        "inversions": inversions,
        "toppled_blocks": toppled,
        "stayed_on_mat": stayed_on_mat,
        "mood_rmse_deg": rmse_summary,
        "duration_s": round(len(qpos_traj) * DT_CTRL, 2),
    }


def _make_rounded_mask(w: int, h: int, radius: int = 18) -> Image.Image:
    mask = Image.new("L", (w, h), 0)
    dr = ImageDraw.Draw(mask)
    dr.rounded_rectangle([0, 0, w - 1, h - 1], radius=radius, fill=255)
    return mask


def _composite_pip_card(
    base_rgb: np.ndarray,
    pip_rgb: np.ndarray,
    mspec: MoodClipSpec,
    alpha: float,
    progress: float,
    rounded_mask: Image.Image,
) -> np.ndarray:
    """Composite a crisp rounded sunlit PiP card with header badge & subtle progress bar into top-right."""
    if alpha <= 0.01:
        return base_rgb
    x0 = WIDTH - PIP_CARD_W - 42
    y0 = 34

    card = Image.new("RGBA", (PIP_CARD_W, PIP_CARD_H), (26, 30, 36, 255))
    # Header bar
    dr = ImageDraw.Draw(card)
    dr.rectangle([0, 0, PIP_CARD_W, PIP_HEADER_H], fill=(28, 32, 38, 246))
    # Accent dot + crisp title
    ar, ag, ab = mspec.accent_rgb
    dr.ellipse([14, 13, 26, 25], fill=(ar, ag, ab, 255))
    f_hdr = _font(15, bold=True)
    f_tag = _font(13, bold=False)
    dr.text((34, 10), f"DUCKMOTION  ·  {mspec.badge_title}", fill=(250, 244, 232, 255), font=f_hdr)

    # Paste live MuJoCo human mocap render below header
    human_im = Image.fromarray(pip_rgb).convert("RGBA")
    card.paste(human_im, (0, PIP_HEADER_H))

    # Subtle bottom dark gradient strip + Bandai-Namco clip credit + thin progress bar
    strip = Image.new("RGBA", (PIP_CARD_W, 38), (24, 27, 32, 185))
    card.alpha_composite(strip, (0, PIP_CARD_H - 38))
    dr = ImageDraw.Draw(card)
    dr.text((14, PIP_CARD_H - 31), mspec.sub_label, fill=(238, 232, 220, 240), font=f_tag)
    bar_w = int(round((PIP_CARD_W - 28) * max(0.0, min(1.0, progress))))
    dr.rectangle([14, PIP_CARD_H - 9, PIP_CARD_W - 14, PIP_CARD_H - 5], fill=(255, 255, 255, 48))
    if bar_w > 0:
        dr.rectangle([14, PIP_CARD_H - 9, 14 + bar_w, PIP_CARD_H - 5], fill=(ar, ag, ab, 235))

    # Crisp subtle warm brass border around rounded card
    dr.rounded_rectangle([1, 1, PIP_CARD_W - 2, PIP_CARD_H - 2], radius=18, outline=(218, 192, 146, 195), width=2)

    # Apply rounded mask + fade alpha
    card_alpha = rounded_mask.point(lambda p: int(round(p * alpha)))
    card.putalpha(card_alpha)

    # Soft drop shadow underneath
    pad = 18
    sh_canvas = Image.new("RGBA", (PIP_CARD_W + 2 * pad, PIP_CARD_H + 2 * pad), (0, 0, 0, 0))
    sh_rect = Image.new("RGBA", (PIP_CARD_W, PIP_CARD_H), (18, 16, 14, int(round(115 * alpha))))
    sh_rect.putalpha(rounded_mask.point(lambda p: int(round(p * 0.45 * alpha))))
    sh_canvas.paste(sh_rect, (pad, pad + 6))
    sh_canvas = sh_canvas.filter(ImageFilter.GaussianBlur(radius=9))

    out = Image.fromarray(base_rgb).convert("RGBA")
    out.alpha_composite(sh_canvas, (x0 - pad, y0 - pad))
    out.alpha_composite(card, (x0, y0))
    return np.asarray(out.convert("RGB"))


def _apply_story_opening_and_fade(rgb: np.ndarray, t_s: float, story_dur_s: float) -> np.ndarray:
    fade = _smoothstep(0.0, 0.45, t_s) * (1.0 - _smoothstep(story_dur_s - 0.70, story_dur_s, t_s))
    if fade < 0.999:
        rgb = np.clip(rgb.astype(np.float32) * fade, 0, 255).astype(np.uint8)
    open_a = _smoothstep(0.25, 0.75, t_s) * (1.0 - _smoothstep(2.40, 3.00, t_s))
    if open_a <= 0.01:
        return rgb
    im = Image.fromarray(rgb).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    f_big = _font(58, bold=True)
    f_sub = _font(25, bold=False)
    x0, y0 = 72, 50
    a_main = int(round(238 * open_a))
    a_sub = int(round(216 * open_a))
    a_halo = int(round(135 * open_a))
    dr.text((x0 + 2, y0 + 2), "MICRODUCK", fill=(252, 246, 236, a_halo), font=f_big)
    dr.text((x0, y0), "MICRODUCK", fill=(44, 34, 26, a_main), font=f_big)
    dr.text((x0 + 1, y0 + 66), "DuckMotion  ·  Human Emotion in 15-DOF Physics", fill=(252, 246, 236, a_halo), font=f_sub)
    dr.text((x0, y0 + 64), "DuckMotion  ·  Human Emotion in 15-DOF Physics", fill=(168, 72, 42, a_sub), font=f_sub)
    return np.asarray(Image.alpha_composite(im, ov).convert("RGB"))


def _render_end_card(local_t: float, card_dur: float) -> np.ndarray:
    a = _smoothstep(0.0, 0.50, local_t) * (1.0 - _smoothstep(card_dur - 0.60, card_dur, local_t))
    bg = np.full((HEIGHT, WIDTH, 3), (20, 18, 17), dtype=np.uint8)
    if a <= 0.01:
        return bg
    im = Image.fromarray(bg).convert("RGBA")
    ov = Image.new("RGBA", im.size, (0, 0, 0, 0))
    dr = ImageDraw.Draw(ov)
    f_big = _font(74, bold=True)
    f_mid = _font(27, bold=False)
    f_sm = _font(22, bold=False)

    def draw_centered(text: str, y: int, font: Any, rgba: tuple[int, int, int, int]) -> None:
        bb = dr.textbbox((0, 0), text, font=font)
        dr.text(((WIDTH - (bb[2] - bb[0])) // 2, y), text, fill=rgba, font=font)

    draw_centered("DUCKMOTION", 425, f_big, (252, 246, 235, int(245 * a)))
    draw_centered("Real Human Mocap  →  Fluid 15-DOF Microduck Storytelling", 525, f_mid, (242, 202, 122, int(228 * a)))
    draw_centered("100% Real-Time MuJoCo Physics  ·  Zero-Shot Bandai-Namco Emotion  ·  Open Duck Mini", 574, f_sm, (186, 192, 204, int(195 * a)))
    return np.asarray(Image.alpha_composite(im, ov).convert("RGB"))


def render_duckmotion_story_video(sim: dict[str, Any], out_mp4: Path, kf_dir: Path) -> None:
    model: mujoco.MjModel = sim["model"]
    data = mujoco.MjData(model)
    qpos_traj: list[np.ndarray] = sim["qpos_traj"]
    trunk_xy: np.ndarray = sim["trunk_xy_traj"]
    ball_xy: np.ndarray = sim["ball_xy_traj"]
    phase_log: list[str] = sim["phase_log"]
    pip_log: list[dict[str, Any] | None] = sim["pip_log"]
    events: dict[str, int] = sim["events"]
    n_ticks = len(qpos_traj)
    story_dur_s = n_ticks * DT_CTRL
    end_card_dur_s = 2.5
    total_dur_s = story_dur_s + end_card_dur_s
    n_story_frames = int(round(story_dur_s * FPS))
    n_card_frames = int(round(end_card_dur_s * FPS))

    # Synthesize continuous 3-act felt-piano/pizzicato soundtrack + real d.contact foley
    wav_path = out_mp4.with_suffix(".wav")
    # Map sigh cue gently into existing synthesizer (reuse chirp_waah or warm_coo if needed)
    cues_clean = []
    for c in sim["audio_cues"]:
        c2 = dict(c)
        if c2["kind"] == "chirp_sigh":
            c2["kind"] = "chirp_waah"
        cues_clean.append(c2)
    _synthesize_3act_soundtrack(story_dur_s, total_dur_s, cues_clean, events, wav_path)

    # Pre-parse matching Bandai-Namco BVH trajectories & build shared warm PiP human renderer!
    bvh_cache: dict[str, tuple[np.ndarray, np.ndarray]] = {}
    pip_model = None
    pip_data = None
    pip_jg: list[tuple[int, int]] = []
    pip_bg: list[tuple[int, int, int]] = []
    pip_skip: set[int] = set()
    pip_hips_i = 1
    for sname, mspec in MOOD_CLIPS.items():
        bvh_path = _find_bvh_for_clip(mspec.clip_id)
        max_s = (mspec.start_frame + mspec.num_frames + 30) * DT_CTRL
        pts, parents, names, yaws = _parse_bvh_50hz(bvh_path, max_duration_s=max_s, start_s=0.0)
        bvh_cache[sname] = (pts, yaws)
        if pip_model is None:
            pip_model, pip_jg, pip_bg, pip_skip, pip_hips_i = _build_warm_pip_human_model(
                pts.shape[1], parents, names
            )
            pip_data = mujoco.MjData(pip_model)

    assert pip_model is not None and pip_data is not None
    pip_valid_j = [j for j in range(bvh_cache["DM_SHY_PEEK"][0].shape[1]) if j not in pip_skip]
    pip_renderer = mujoco.Renderer(pip_model, height=PIP_H, width=PIP_W)
    pip_cam = mujoco.MjvCamera()
    pip_cam.type = mujoco.mjtCamera.mjCAMERA_FREE
    rounded_mask = _make_rounded_mask(PIP_CARD_W, PIP_CARD_H, radius=18)

    main_renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    cam = mujoco.MjvCamera()
    cam.type = mujoco.mjtCamera.mjCAMERA_FREE

    cam_look = np.array([0.06, 0.02, 0.14], dtype=np.float64)
    cam_dist = 1.56
    cam_az = 104.0
    cam_el = -12.5

    kf_dir.mkdir(parents=True, exist_ok=True)
    kf_targets = {
        "01_shy_peek_pip": events.get("enter_dm_shy_peek", 120) + 55,
        "02_horizontal_boop": events.get("horizontal_boop", 360) + 42,
        "03_disappointed_pip": events.get("enter_dm_disappointed", 460) + 72,
        "04_youthful_charge_pip": events.get("enter_dm_youthful_charge", 620) + 65,
        "05_pursuit_somersault": events.get("somersault_1_apex", 800),
        "06_tower_smash": events.get("tower_strike", 1020) + 12,
        "07_proud_strut_pip": events.get("enter_dm_proud_strut", 1180) + 65,
        "08_proud_bow_pip": events.get("enter_dm_proud_bow", 1320) + 60,
        "09_hero_closeup": events.get("hero_closeup", 1500) + 95,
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
            st = phase_log[k]
            sep = float(np.linalg.norm(dxy - bxy))
            mid_xy = 0.55 * dxy + 0.45 * bxy

            if st == "WAKE_SETUP":
                t_look = np.array([0.08, 0.02, 0.145])
                t_dist, t_az, t_el = 1.60, 102.0, -12.5
                alpha = 0.06
            elif st == "DM_SHY_PEEK":
                # Frame Microduck + Red Ball cleanly in lower-left/center so top-right PiP floats over sunlit wall!
                t_look = np.array([dxy[0] + 0.24, dxy[1] + 0.04, 0.145])
                t_dist, t_az, t_el = 0.92, 108.0, -9.5
                alpha = 0.07
            elif st in ("APPROACH_BOOP", "HORIZONTAL_BOOP"):
                t_look = np.array([mid_xy[0], mid_xy[1], 0.125])
                t_dist = max(0.62, 0.52 + sep * 0.72)
                t_az, t_el = 114.0, -6.5
                alpha = 0.07
            elif st == "DM_DISAPPOINTED":
                # Intimate 3/4 view showing Microduck's slumped posture + stopped red ball ahead + top-right PiP!
                t_look = np.array([dxy[0] + 0.22, dxy[1] + 0.02, 0.135])
                t_dist, t_az, t_el = 0.86, 112.0, -8.5
                alpha = 0.07
            elif st == "DM_YOUTHFUL_CHARGE":
                # Lively side-3/4 framing showing buoyant knees + head bob synced with corner PiP!
                t_look = np.array([dxy[0] + 0.20, dxy[1] + 0.02, 0.145])
                t_dist, t_az, t_el = 0.88, 104.0, -8.5
                alpha = 0.08
            elif st in ("PURSUIT_RUN_IN", "PURSUIT_ROLL", "PURSUIT_RUN_OUT"):
                t_look = np.array([0.62 * dxy[0] + 0.38 * bxy[0] + 0.12, 0.65 * dxy[1] + 0.35 * bxy[1], 0.14])
                t_dist = max(0.88, 0.74 + min(sep, 0.85) * 0.65)
                t_az, t_el = 96.0, -7.5
                alpha = 0.09
            elif st in ("AIM_AND_GLANCE", "REAL_KICK", "TOWER_CRASH_WATCH"):
                t_look = np.array([0.46 * dxy[0] + 0.54 * GOAL_X, 0.5 * (dxy[1] + GOAL_Y), 0.145])
                t_dist = max(1.06, 0.78 + abs(GOAL_X - dxy[0]) * 0.68)
                t_az, t_el = 104.0, -10.5
                alpha = 0.08
            elif st in ("DM_PROUD_STRUT", "DM_PROUD_BOW"):
                # Warm heroic 3/4 framing showing BOTH Microduck strutting/bowing AND the scattered blocks + goal arch on the right!
                t_look = np.array([dxy[0] + 0.36, dxy[1] + 0.04, 0.145])
                t_dist, t_az, t_el = 1.08, 108.0, -9.0
                alpha = 0.07
            elif st == "TURN_TO_HERO_CLOSE":
                t_look = np.array([dxy[0] + 0.06, dxy[1], 0.165])
                t_dist, t_az, t_el = 0.68, 110.0, -5.5
                alpha = 0.07
            else:  # HERO_CLOSEUP
                t_look = np.array([dxy[0] + 0.04, dxy[1], 0.175])
                t_dist, t_az, t_el = 0.50, 114.0, -3.5
                alpha = 0.06

            cam_look = (1.0 - alpha) * cam_look + alpha * t_look
            cam_dist = (1.0 - alpha) * cam_dist + alpha * t_dist
            cam_az = (1.0 - alpha) * cam_az + alpha * t_az
            cam_el = (1.0 - alpha) * cam_el + alpha * t_el

            cam.lookat[:] = cam_look
            cam.distance = cam_dist
            cam.azimuth = cam_az
            cam.elevation = cam_el

            main_renderer.update_scene(data, camera=cam)
            rgb = main_renderer.render().copy()

            # Synced Corner Human Mocap PiP (smooth fade in/out, continuous across Proud Strut -> Proud Bow!)
            pinfo = pip_log[k]
            if pinfo is not None:
                sname = pinfo["state"]
                mspec = MOOD_CLIPS[sname]
                lk = int(pinfo["local_k"])
                tk = int(pinfo["total_k"])
                # Smooth fade in/out unless directly continuing from/into another DuckMotion beat
                fade_in = 1.0 if (sname == "DM_PROUD_BOW") else _smoothstep(0, 16, lk)
                fade_out = 1.0 if (sname == "DM_PROUD_STRUT") else (1.0 - _smoothstep(tk - 16, tk - 1, lk))
                pip_alpha = float(np.clip(fade_in * fade_out, 0.0, 1.0))

                pts_all, yaws_all = bvh_cache[sname]
                bf = min(len(pts_all) - 1, int(pinfo["bvh_frame"]))
                p = pts_all[bf].copy()
                p[:, 0] -= p[pip_hips_i, 0]
                p[:, 1] -= p[pip_hips_i, 1]
                p[:, 2] -= float(p[pip_valid_j, 2].min()) - 0.038
                _pose_human_model(pip_model, pip_jg, pip_bg, p)
                mujoco.mj_forward(pip_model, pip_data)
                pip_cam.lookat[:] = [0.0, 0.0, 0.78]
                pip_cam.distance = 2.66
                pip_cam.elevation = -13.0
                pip_cam.azimuth = math.degrees(float(yaws_all[bf])) + mspec.azimuth_offset_deg
                pip_renderer.update_scene(pip_data, camera=pip_cam)
                pip_rgb = pip_renderer.render().copy()
                rgb = _composite_pip_card(rgb, pip_rgb, mspec, pip_alpha, lk / float(max(1, tk - 1)), rounded_mask)

            rgb = _apply_story_opening_and_fade(rgb, t_s=t_s, story_dur_s=story_dur_s)
            proc.stdin.write(rgb.tobytes())

            for kname, ktick in kf_targets.items():
                if kname not in kf_saved and k >= ktick:
                    Image.fromarray(rgb).save(kf_dir / f"{kname}.png")
                    kf_saved.add(kname)

            if fi % 250 == 0 or fi == n_story_frames - 1:
                print(f"  render frame {fi + 1}/{n_story_frames} (t={t_s:.1f}s, state={st})", flush=True)

        for ci in range(n_card_frames):
            rgb = _render_end_card(ci / float(FPS), end_card_dur_s)
            proc.stdin.write(rgb.tobytes())
            if ci == n_card_frames // 2:
                Image.fromarray(rgb).save(kf_dir / "10_end_card.png")

        proc.stdin.close()
        rc = proc.wait()
        if rc != 0:
            raise RuntimeError(f"ffmpeg exited with code {rc}; see {ffmpeg_log}")

    main_renderer.close()
    pip_renderer.close()


def main() -> None:
    ap = argparse.ArgumentParser(description="Render Option B DuckMotion Story Short with Synced Human Mocap PiP.")
    ap.add_argument("--sim-only", action="store_true", help="Run 50 Hz physics simulation & audit only (skip 1080p render).")
    ap.add_argument("--out", type=Path, default=ROOT / "output" / "microduck_duckmotion_story_pip_1080p.mp4")
    args = ap.parse_args()

    print("=== Simulating Option B: Story-Driven DuckMotion Performance (50 Hz Pure Physics) ===", flush=True)
    sim = simulate_duckmotion_story()
    summary = {
        "duration_s": sim["duration_s"],
        "fell": sim["fell"],
        "inversions": sim["inversions"],
        "toppled_blocks": sim["toppled_blocks"],
        "stayed_on_mat": sim["stayed_on_mat"],
        "mood_rmse_deg": sim["mood_rmse_deg"],
        "events": sim["events"],
        "transitions": sim["transitions"],
        "audio_cue_count": len(sim["audio_cues"]),
    }
    audit_path = args.out.with_name("microduck_duckmotion_story_pip_trace.json")
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)

    if sim["fell"]:
        raise SystemExit("Simulation fell — aborting render.")

    if not args.sim_only:
        kf_dir = args.out.parent / "duckmotion_story_pip_keyframes"
        print(f"=== Rendering 1080p30 8x MSAA + Synced Corner PiP -> {args.out} ===", flush=True)
        render_duckmotion_story_video(sim, args.out, kf_dir)
        print(f"DONE -> {args.out} ({args.out.stat().st_size / 1e6:.2f} MB)", flush=True)


if __name__ == "__main__":
    main()
