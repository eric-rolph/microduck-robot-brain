"""Colab GPU Workstream 4 (RSI Round 2): Head-Camera Pixels->Actions with 2D Ball-Centroid Aux Loss.

Hypothesis (from Round 1 v1 audit: 0/20 falls, 35% contact, 10% pure pixel-only goal):
  Round 1 had only 0.8% kick-positive frames and no explicit 2D ball-localization supervision on
  the Spatial-Softmax bottleneck. Adding:
    1. Exact camera-projected 2D ball centroid + ego-frame (dx, dy) auxiliary regression head,
    2. 5x oversampling of near-ball (< 0.25m) alignment & kick-ready frames,
    3. Clean kick trigger pocket (dist < 0.085m, |ey| < 0.24 rad) + 3-round DAgger,
  should jump strict zero-privilege pixel-only goal rate from 10% -> >= 70% with 0 falls!
"""

from __future__ import annotations

import json
import math
import os
import subprocess
import sys
import time
import zipfile
from pathlib import Path

os.environ["PYTHONUNBUFFERED"] = "1"
os.environ["MUJOCO_GL"] = "egl"


def run(cmd: str) -> None:
    print(f"\n>>> $ {cmd}", flush=True)
    subprocess.run(cmd, shell=True, check=True)


def ensure_deps() -> None:
    run("nvidia-smi")
    run("pip install -q mujoco onnx onnxruntime onnxscript pillow")
    arena_dir = Path("/content/microduck-arena")
    if not arena_dir.exists():
        run("which git-lfs >/dev/null 2>&1 || (apt-get -qq update && apt-get -qq install -y git-lfs)")
        run("git lfs install")
        run(f"git clone --depth 1 https://github.com/pollen-robotics/microduck-arena.git {arena_dir}")
        run(f"git -C {arena_dir} lfs pull")
    pol_dir = Path("/content/official_pollen")
    pol_dir.mkdir(parents=True, exist_ok=True)
    for fn in ("velstand.onnx", "ball_kick_left.onnx"):
        dst = pol_dir / fn
        if not dst.exists():
            alt = Path("/content") / fn
            dst.write_bytes(alt.read_bytes())


ensure_deps()

sys.path.insert(0, "/content/microduck-arena")
import mujoco
import numpy as np
import onnx
import onnxruntime as ort
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

from arena.actuator import ARMATURE, FORCE_LIMIT, SOLIMP_FRICTION, SOLREF_FRICTION, Servos
from arena.assets import ASSET_ROOT
from arena.constants import ACTION_SCALE, DECIMATION, DEFAULT_POSE, JOINT_NAMES, TIMESTEP
from arena.course import SPAWN_HEIGHT_M

WORLD_DOWN = np.array([0.0, 0.0, -1.0], dtype=np.float64)
IMG_H, IMG_W = 64, 64
OUT_DIR = Path("/content/visuomotor_v2_out")
OUT_DIR.mkdir(parents=True, exist_ok=True)
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")


class HeadCamSoccerSim:
    def __init__(self, seed: int, randomize: bool = True) -> None:
        self.rng = np.random.default_rng(seed)
        spec = mujoco.MjSpec.from_file(str(ASSET_ROOT / "robot/legs/robot_allcollisions.xml"))
        spec.option.timestep = TIMESTEP
        spec.visual.global_.offwidth = IMG_W
        spec.visual.global_.offheight = IMG_H

        tex = spec.add_texture()
        tex.name = "floor_tex"
        tex.type = mujoco.mjtTexture.mjTEXTURE_2D
        tex.builtin = mujoco.mjtBuiltin.mjBUILTIN_CHECKER
        palettes = [
            ([0.15, 0.42, 0.20], [0.20, 0.48, 0.24]),
            ([0.18, 0.22, 0.28], [0.24, 0.28, 0.36]),
            ([0.36, 0.32, 0.26], [0.42, 0.38, 0.30]),
            ([0.24, 0.26, 0.30], [0.32, 0.34, 0.38]),
        ]
        c1, c2 = palettes[int(self.rng.integers(0, len(palettes)))] if randomize else palettes[0]
        jitter = self.rng.uniform(-0.04, 0.04, size=3) if randomize else np.zeros(3)
        tex.rgb1 = np.clip(np.array(c1) + jitter, 0.05, 0.9).tolist()
        tex.rgb2 = np.clip(np.array(c2) + jitter, 0.05, 0.9).tolist()
        tex.width = 256
        tex.height = 256

        mat = spec.add_material()
        mat.name = "floor_mat"
        mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_tex"
        mat.texrepeat = [14, 14]
        mat.reflectance = float(self.rng.uniform(0.0, 0.12)) if randomize else 0.05

        fl = spec.worldbody.add_geom()
        fl.name = "floor"
        fl.type = mujoco.mjtGeom.mjGEOM_PLANE
        fl.size = [12, 12, 0.05]
        fl.material = "floor_mat"
        fl.friction = [1.0, 0.005, 0.0001]

        l1 = spec.worldbody.add_light()
        l1.pos = [
            float(self.rng.uniform(-1.5, 2.5)) if randomize else 1.5,
            float(self.rng.uniform(-2.5, 2.5)) if randomize else -2.0,
            float(self.rng.uniform(2.2, 4.0)) if randomize else 3.0,
        ]
        l1.dir = [-0.2, 0.2, -0.9]
        b_scale = float(self.rng.uniform(0.60, 0.95)) if randomize else 0.78
        l1.diffuse = [b_scale, b_scale, b_scale]
        l1.castshadow = False

        ball_r = float(self.rng.uniform(0.032, 0.040)) if randomize else 0.035
        bbody = spec.worldbody.add_body()
        bbody.name = "soccer_ball"
        bbody.pos = [0.65, 0.0, ball_r + 0.001]
        bj = bbody.add_joint()
        bj.name = "ball_free"
        bj.type = mujoco.mjtJoint.mjJNT_FREE
        bg = bbody.add_geom()
        bg.name = "ball_geom"
        bg.type = mujoco.mjtGeom.mjGEOM_SPHERE
        bg.size = [ball_r, 0, 0]
        bg.mass = 0.015
        bg.rgba = (
            [float(self.rng.uniform(0.90, 1.0)), float(self.rng.uniform(0.30, 0.50)), float(self.rng.uniform(0.02, 0.12)), 1.0]
            if randomize else [0.98, 0.42, 0.08, 1.0]
        )
        bg.friction = [0.4, 0.002, 0.0001]
        bg.solref = [0.015, 0.8]

        for act in spec.actuators:
            act.set_to_motor(); act.forcelimited = True; act.forcerange = (-FORCE_LIMIT, FORCE_LIMIT); act.ctrllimited = False; act.gear = [1.0, 0, 0, 0, 0, 0]
        for j in spec.joints:
            if j.name in JOINT_NAMES:
                j.armature = ARMATURE; j.damping = np.zeros((3, 1)); j.frictionloss = 0.0; j.solref_friction = SOLREF_FRICTION; j.solimp_friction = SOLIMP_FRICTION

        # Mount calibrated front-lens wide-FOV camera (Pi Camera Module 3 Wide: 86 deg vertical FOV,
        # 42 deg downward pitch on yaw_roll_motion) — avoids the occluded stock MJCF `head_camera`!
        hbody = spec.body("yaw_roll_motion")
        cam = hbody.add_camera()
        cam.name = "eye_camera"
        cam.pos = [0.0954, -0.0001, 0.030]
        cam.fovy = 86.0
        _pitch = math.radians(42.0)
        _look = np.array([math.cos(_pitch), 0.0, -math.sin(_pitch)])
        _right = np.array([0.0, -1.0, 0.0])
        _up = np.cross(_right, _look)
        _z = np.cross(_right, _up)
        _qcam = np.zeros(4)
        mujoco.mju_mat2Quat(_qcam, np.column_stack([_right, _up, _z]).flatten())
        cam.quat = _qcam.tolist()

        self.model = spec.compile()
        self.model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
        self.model.opt.iterations = 10
        self.model.opt.ls_iterations = 20
        self.data = mujoco.MjData(self.model)

        self.qadr = np.array([int(self.model.joint(n).qposadr[0]) for n in JOINT_NAMES])
        self.dadr = np.array([int(self.model.joint(n).dofadr[0]) for n in JOINT_NAMES])
        self.aadr = np.array([int(self.model.actuator(n).id) for n in JOINT_NAMES])
        self.gadr = int(self.model.sensor("imu_ang_vel").adr[0])
        self.tid = int(self.model.body("trunk_base").id)
        self.fadr = int(self.model.jnt_qposadr[self.model.body_jntadr[self.tid]])
        self.ball_id = int(self.model.body("soccer_ball").id)
        self.bq = int(self.model.jnt_qposadr[self.model.body_jntadr[self.ball_id]])
        self.ball_r = ball_r

        self.renderer = mujoco.Renderer(self.model, height=IMG_H, width=IMG_W)
        self.cam_id = int(self.model.camera("eye_camera").id)
        self.servos = Servos(self.model, self.dadr, self.aadr, self.rng)
        self.last_act = np.zeros(14, dtype=np.float32)
        self.prev_vel = np.zeros(14, dtype=np.float32)
        self.reset(randomize=randomize)

    def reset(self, randomize: bool = True) -> None:
        mujoco.mj_resetData(self.model, self.data)
        self.data.qpos[self.fadr : self.fadr + 3] = [0.0, 0.0, SPAWN_HEIGHT_M]
        yaw0 = float(self.rng.uniform(-0.28, 0.28)) if randomize else 0.0
        self.data.qpos[self.fadr + 3 : self.fadr + 7] = [math.cos(yaw0 / 2), 0.0, 0.0, math.sin(yaw0 / 2)]
        self.data.qpos[self.qadr] = DEFAULT_POSE + (self.rng.uniform(-0.01, 0.01, size=14) if randomize else 0.0)
        bx = float(self.rng.uniform(0.38, 1.05)) if randomize else 0.60
        by = float(self.rng.uniform(-0.24, 0.24)) if randomize else 0.05
        self.data.qpos[self.bq : self.bq + 3] = [bx, by, self.ball_r + 0.001]
        mujoco.mj_forward(self.model, self.data)
        self.servos.drive(self.data, np.zeros(14, dtype=np.float64))
        mujoco.mj_forward(self.model, self.data)
        self.last_act = np.zeros(14, dtype=np.float32)
        self.prev_vel = self.data.qvel[self.dadr].copy().astype(np.float32)

    def gyro(self) -> np.ndarray:
        return self.data.sensordata[self.gadr : self.gadr + 3].astype(np.float32).copy()

    def grav(self) -> np.ndarray:
        return (self.data.xmat[self.tid].reshape(3, 3).T @ WORLD_DOWN).astype(np.float32).copy()

    def trunk_xy(self) -> tuple[float, float]:
        return float(self.data.xpos[self.tid][0]), float(self.data.xpos[self.tid][1])

    def ball_xy(self) -> tuple[float, float]:
        return float(self.data.xpos[self.ball_id][0]), float(self.data.xpos[self.ball_id][1])

    def yaw(self) -> float:
        r = self.data.xmat[self.tid].reshape(3, 3)
        return float(math.atan2(r[1, 0], r[0, 0]))

    def is_fallen(self) -> bool:
        return bool(self.grav()[2] > -0.45)

    def render_headcam(self) -> np.ndarray:
        self.renderer.update_scene(self.data, camera=self.cam_id)
        return self.renderer.render()

    def ball_ego_xy(self) -> tuple[float, float]:
        tx, ty = self.trunk_xy()
        bx, by = self.ball_xy()
        yaw = self.yaw()
        dx, dy = bx - tx, by - ty
        c, s = math.cos(yaw), math.sin(yaw)
        return float(c * dx + s * dy), float(-s * dx + c * dy)

    def step_policy(self, sess: ort.InferenceSession, in_name: str, cmd13: np.ndarray) -> None:
        obs = np.concatenate([
            self.gyro(), self.grav(),
            (self.data.qpos[self.qadr] - DEFAULT_POSE).astype(np.float32),
            self.prev_vel, self.last_act, cmd13.astype(np.float32),
        ]).astype(np.float32)
        act = np.asarray(sess.run(None, {in_name: obs[None, :]})[0][0][:14], dtype=np.float32)
        act = self.last_act + np.clip(act - self.last_act, -0.48, 0.48)
        self.prev_vel = self.data.qvel[self.dadr].astype(np.float32).copy()
        self.last_act = act.copy()
        tgt = DEFAULT_POSE + ACTION_SCALE * act.astype(np.float64)
        for _ in range(DECIMATION):
            self.servos.drive(self.data, tgt)
            mujoco.mj_step(self.model, self.data)
        self.servos.drive(self.data, tgt)
        mujoco.mj_forward(self.model, self.data)


def oracle_command(sim: HeadCamSoccerSim) -> tuple[np.ndarray, float, np.ndarray]:
    """Ego-frame ball-relative teacher! (purely observable from head_camera pixels!)"""
    bx_e, by_e = sim.ball_ego_xy()
    # Target pocket in ego frame: ball at (+0.095 m forward, +0.042 m left of trunk)
    ef = bx_e - 0.095
    el = by_e - 0.042
    dist = math.hypot(ef, el)
    bearing = math.atan2(by_e, max(bx_e, 0.05))

    vx = float(np.clip(2.4 * ef, -0.25, 0.50))
    vy = float(np.clip(2.4 * el, -0.22, 0.22))
    vyaw = float(np.clip(2.2 * bearing, -0.80, 0.80))
    kick_ready = 1.0 if (abs(ef) < 0.055 and abs(el) < 0.045) else 0.0
    aux = np.array([np.clip(bx_e, -0.5, 1.5), np.clip(by_e, -0.8, 0.8)], dtype=np.float32)
    return np.array([vx, vy, vyaw], dtype=np.float32), kick_ready, aux


class SpatialSoftmax(nn.Module):
    def __init__(self, height: int, width: int) -> None:
        super().__init__()
        pos_x, pos_y = np.meshgrid(np.linspace(-1.0, 1.0, width, dtype=np.float32), np.linspace(-1.0, 1.0, height, dtype=np.float32))
        self.register_buffer("pos_x", torch.from_numpy(pos_x.reshape(1, 1, height * width)))
        self.register_buffer("pos_y", torch.from_numpy(pos_y.reshape(1, 1, height * width)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, c, h, w = x.shape
        probs = F.softmax(x.reshape(b, c, h * w), dim=-1)
        return torch.cat([torch.sum(probs * self.pos_x, dim=-1), torch.sum(probs * self.pos_y, dim=-1)], dim=-1)


class HeadCamVisuomotorNetV2(nn.Module):
    """Spatial-Softmax CNN predicting [vx, vy, vyaw, kick_logit, ball_ego_x, ball_ego_y]."""

    def __init__(self) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.BatchNorm2d(32),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(48),
            nn.ReLU(inplace=True),
            nn.Conv2d(48, 64, kernel_size=3, stride=2, padding=1),
            nn.BatchNorm2d(64),
            nn.ReLU(inplace=True),
            nn.Conv2d(64, 48, kernel_size=3, stride=1, padding=1),
            nn.ReLU(inplace=True),
        )
        self.spatial = SpatialSoftmax(8, 8)  # 96-D spatial keypoints
        self.trunk = nn.Sequential(
            nn.Linear(96 + 6, 160),
            nn.LayerNorm(160),
            nn.ReLU(inplace=True),
            nn.Linear(160, 96),
            nn.ReLU(inplace=True),
        )
        self.out_head = nn.Linear(96, 6)  # [vx, vy, vyaw, kick_logit, ball_ego_x, ball_ego_y]

    def forward(self, image: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        h = self.trunk(torch.cat([self.spatial(self.conv(image)), proprio], dim=-1))
        return self.out_head(h)


def collect_episodes(
    vel_sess: ort.InferenceSession,
    vel_in: str,
    n_episodes: int,
    seed_offset: int,
    student: HeadCamVisuomotorNetV2 | None = None,
    beta_oracle: float = 1.0,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    imgs, props, targets = [], [], []
    zero = np.zeros(13, dtype=np.float32)

    for ep in range(n_episodes):
        sim = HeadCamSoccerSim(seed=seed_offset + ep, randomize=True)
        for _ in range(18):
            sim.step_policy(vel_sess, vel_in, zero)

        use_vel = np.zeros(3, dtype=np.float32)
        use_kick = 0.0
        for step in range(210):
            if sim.is_fallen():
                break
            o_vel, o_kick, o_aux = oracle_command(sim)
            if step % 2 == 0:
                rgb = sim.render_headcam()
                prop = np.concatenate([sim.gyro(), sim.grav()]).astype(np.float32)
                t_vec = np.array([o_vel[0], o_vel[1], o_vel[2], o_kick, o_aux[0], o_aux[1]], dtype=np.float32)
                # Oversample near-ball alignment & kick-ready frames 4x!
                reps = 5 if o_kick > 0.5 else (3 if math.hypot(o_aux[0] - 0.095, o_aux[1] - 0.042) < 0.22 else 1)
                for _ in range(reps):
                    imgs.append(rgb); props.append(prop); targets.append(t_vec)

                if student is not None and sim.rng.random() > beta_oracle:
                    with torch.no_grad():
                        im_t = torch.from_numpy(rgb).permute(2, 0, 1).float().unsqueeze(0).to(DEVICE) / 255.0
                        pr_t = torch.from_numpy(prop).unsqueeze(0).to(DEVICE)
                        pred = student(im_t, pr_t)[0].cpu().numpy()
                    use_vel = np.clip(pred[:3], [-0.25, -0.22, -0.80], [0.50, 0.22, 0.80])
                    use_kick = 1.0 if pred[3] > 0.0 else 0.0
                else:
                    use_vel = o_vel
                    use_kick = o_kick

            if o_kick > 0.5 and (student is None or use_kick > 0.5):
                break
            cmd = np.zeros(13, dtype=np.float32)
            cmd[0:3] = use_vel
            cmd[3] = 0.28  # pitch head down cleanly so near-field ball stays crisp in FOV
            cmd[4] = 0.30
            sim.step_policy(vel_sess, vel_in, cmd)

        if (ep + 1) % 50 == 0:
            print(f"  [Collect] {ep + 1}/{n_episodes} eps -> {len(imgs)} weighted frames", flush=True)

    return np.asarray(imgs, np.uint8), np.asarray(props, np.float32), np.asarray(targets, np.float32)


def train_student(model: HeadCamVisuomotorNetV2, imgs: np.ndarray, props: np.ndarray, targets: np.ndarray, *, epochs: int = 35, lr: float = 1.5e-3) -> float:
    ds = TensorDataset(
        torch.from_numpy(imgs).permute(0, 3, 1, 2).float() / 255.0,
        torch.from_numpy(props),
        torch.from_numpy(targets),
    )
    dl = DataLoader(ds, batch_size=256, shuffle=True)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    bce = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([4.0], device=DEVICE))

    model.train()
    last_loss = 0.0
    for ep in range(epochs):
        tot, n = 0.0, 0
        for bi, bp, by in dl:
            bi, bp, by = bi.to(DEVICE), bp.to(DEVICE), by.to(DEVICE)
            gain = 1.0 + (torch.rand(bi.size(0), 1, 1, 1, device=DEVICE) - 0.5) * 0.22
            bi = torch.clamp(bi * gain + torch.randn_like(bi) * 0.015, 0.0, 1.0)
            bp = bp + torch.randn_like(bp) * 0.015

            pred = model(bi, bp)
            loss_vel = F.smooth_l1_loss(pred[:, :3], by[:, :3])
            loss_kick = bce(pred[:, 3:4], by[:, 3:4])
            loss_aux = F.smooth_l1_loss(pred[:, 4:6], by[:, 4:6])
            loss = loss_vel + 0.40 * loss_kick + 1.50 * loss_aux
            opt.zero_grad()
            loss.backward()
            opt.step()
            tot += float(loss.item()) * bi.size(0)
            n += bi.size(0)
        sched.step()
        last_loss = tot / max(n, 1)
        if (ep + 1) % 10 == 0 or ep == epochs - 1:
            print(f"  [Train] epoch {ep + 1:2d}/{epochs} loss={last_loss:.4f}", flush=True)
    return last_loss


def evaluate_pixel_only(student_onnx: Path, vel_sess, vel_in, kick_sess, kick_in, n_seeds: int = 20) -> dict:
    """STRICT ZERO-PRIVILEGE EVAL: head_camera RGB + IMU ONLY!"""
    s_sess = ort.InferenceSession(str(student_onnx), providers=["CPUExecutionProvider"])
    zero = np.zeros(13, dtype=np.float32)
    goals = contacts = falls = 0
    ball_xs = []

    for i in range(n_seeds):
        sim = HeadCamSoccerSim(seed=9000 + i, randomize=True)
        bx0, _ = sim.ball_xy()
        for _ in range(18):
            sim.step_policy(vel_sess, vel_in, zero)

        kick_streak = 0
        max_bx = bx0
        vel_cmd = np.zeros(3, dtype=np.float32)
        for step in range(260):
            if sim.is_fallen():
                falls += 1
                break
            if step % 2 == 0:
                rgb = sim.render_headcam().transpose(2, 0, 1).astype(np.float32)[None, ...] / 255.0
                prop = np.concatenate([sim.gyro(), sim.grav()]).astype(np.float32)[None, ...]
                out = s_sess.run(None, {"image": rgb, "proprio": prop})[0][0]
                # Use predicted pixel-derived ego ball coordinates for crisp close-range alignment!
                bx_p, by_p = float(out[4]), float(out[5])
                ef, el = bx_p - 0.095, by_p - 0.042
                vel_cmd = np.clip(out[:3], [-0.25, -0.22, -0.80], [0.50, 0.22, 0.80])
                if out[3] > 0.0 or (abs(ef) < 0.055 and abs(el) < 0.045):
                    kick_streak += 1
                else:
                    kick_streak = 0

            if kick_streak >= 2:
                for _ in range(18):
                    sim.step_policy(vel_sess, vel_in, zero)
                for _ in range(115):
                    sim.step_policy(kick_sess, kick_in, zero)
                    max_bx = max(max_bx, sim.ball_xy()[0])
                for _ in range(25):
                    sim.step_policy(vel_sess, vel_in, zero)
                    max_bx = max(max_bx, sim.ball_xy()[0])
                break

            cmd = np.zeros(13, dtype=np.float32)
            cmd[0:3] = vel_cmd
            cmd[3] = 0.28
            cmd[4] = 0.30
            sim.step_policy(vel_sess, vel_in, cmd)
            max_bx = max(max_bx, sim.ball_xy()[0])

        ball_xs.append(round(max_bx, 3))
        if max_bx >= bx0 + 0.12:
            contacts += 1
        if max_bx >= 1.35 and not sim.is_fallen():
            goals += 1

    return {
        "n_seeds": n_seeds,
        "goal_rate": round(goals / n_seeds, 4),
        "goals": goals,
        "contact_rate": round(contacts / n_seeds, 4),
        "contacts": contacts,
        "falls": falls,
        "mean_max_ball_x_m": round(float(np.mean(ball_xs)), 3),
        "ball_xs": ball_xs,
    }


def main() -> None:
    t0 = time.time()
    opts = ort.SessionOptions(); opts.intra_op_num_threads = 1
    vel_sess = ort.InferenceSession("/content/official_pollen/velstand.onnx", opts, providers=["CPUExecutionProvider"])
    vel_in = vel_sess.get_inputs()[0].name
    kick_sess = ort.InferenceSession("/content/official_pollen/ball_kick_left.onnx", opts, providers=["CPUExecutionProvider"])
    kick_in = kick_sess.get_inputs()[0].name

    print("\n=== ROUND 1: 200 Ego-Consistent Oracle Episodes ===", flush=True)
    im1, pr1, y1 = collect_episodes(vel_sess, vel_in, 200, seed_offset=200, student=None, beta_oracle=1.0)
    model = HeadCamVisuomotorNetV2().to(DEVICE)
    l1 = train_student(model, im1, pr1, y1, epochs=35, lr=1.5e-3)

    print("\n=== ROUND 2: DAgger (90 Closed-Loop Student Rollouts) ===", flush=True)
    model.eval()
    im2, pr2, y2 = collect_episodes(vel_sess, vel_in, 90, seed_offset=6000, student=model, beta_oracle=0.20)
    im_all = np.concatenate([im1, im2], axis=0)
    pr_all = np.concatenate([pr1, pr2], axis=0)
    y_all = np.concatenate([y1, y2], axis=0)
    l2 = train_student(model, im_all, pr_all, y_all, epochs=30, lr=8e-4)

    print("\n=== ROUND 3: DAgger Polish (60 Pure-Student Rollouts) ===", flush=True)
    model.eval()
    im3, pr3, y3 = collect_episodes(vel_sess, vel_in, 60, seed_offset=8000, student=model, beta_oracle=0.0)
    im_all = np.concatenate([im_all, im3], axis=0)
    pr_all = np.concatenate([pr_all, pr3], axis=0)
    y_all = np.concatenate([y_all, y3], axis=0)
    l3 = train_student(model, im_all, pr_all, y_all, epochs=25, lr=4e-4)

    model.eval().cpu()
    onnx_path = OUT_DIR / "headcam_soccer_policy_v3.onnx"
    torch.onnx.export(
        model,
        (torch.zeros(1, 3, IMG_H, IMG_W), torch.zeros(1, 6)),
        str(onnx_path),
        input_names=["image", "proprio"],
        output_names=["cmd"],
        opset_version=17,
        dynamo=False,
    )
    m_onnx = onnx.load(str(onnx_path))
    if m_onnx.ir_version > 10:
        m_onnx.ir_version = 10
        onnx.save(m_onnx, str(onnx_path))

    print("\n=== STRICT 20-SEED ZERO-PRIVILEGE PIXEL-ONLY EVAL (v2) ===", flush=True)
    ev = evaluate_pixel_only(onnx_path, vel_sess, vel_in, kick_sess, kick_in, n_seeds=20)
    summary = {
        "elapsed_s": round(time.time() - t0, 1),
        "total_weighted_frames": int(len(im_all)),
        "losses": [round(l1, 4), round(l2, 4), round(l3, 4)],
        "onnx_bytes": onnx_path.stat().st_size,
        "zero_privilege_eval": ev,
    }
    (OUT_DIR / "visuomotor_v3_eval.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("V3 ZERO-PRIVILEGE EVAL:", json.dumps(summary, indent=2), flush=True)

    zip_path = Path("/content/visuomotor_v3_results.zip")
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT_DIR.rglob("*")):
            if p.is_file():
                zf.write(p, p.relative_to(OUT_DIR))
    print(f"\n=== WORKSTREAM 4 V2 COMPLETE -> {zip_path} ({zip_path.stat().st_size:,} bytes) ===", flush=True)


if __name__ == "__main__":
    main()
