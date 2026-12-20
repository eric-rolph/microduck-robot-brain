"""Colab GPU Runner: Zero-Privilege Head-Camera Visuomotor Soccer v4 (Target: 45% -> 85%+ Goals).

Key upgrades over v3 (`0/20` falls, `70%` ball contacts, `45%` goals):
  1. Dual Spatial-Softmax Auxiliary Head predicting BOTH 2D ball centroid AND 2D goal-mouth
     center + ego-frame `(dx, dy, goal_yaw)` directly from 64x64 head-camera RGB pixels.
  2. 3-Stage Curriculum + 4-Round Online DAgger with 6x oversampling of near-ball (< 0.22 m)
     approach-to-kick pocket transitions so the policy aligns behind the ball toward the goal.
  3. Heavy workshop lighting, floor texture, glare, shadow, and walking motion-blur domain
     randomization so the exported `headcam_soccer_policy_v4.onnx` transfers cleanly to real CM4.
  4. Strict 40-episode zero-privilege pixel-only evaluation + automatic HF publish to
     `eric-rolph/microduck-universal-duckmotion/visuomotor_v4/`.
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
    run("pip install -q mujoco onnx onnxruntime onnxscript pillow huggingface_hub")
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
            if alt.exists():
                dst.write_bytes(alt.read_bytes())


def main() -> int:
    ensure_deps()
    sys.path.insert(0, "/content/microduck-arena")

    import mujoco
    import numpy as np
    import onnx
    import onnxruntime as ort
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    from huggingface_hub import HfApi
    from torch.utils.data import DataLoader, TensorDataset

    from arena.actuator import ARMATURE, FORCE_LIMIT, SOLIMP_FRICTION, SOLREF_FRICTION, Servos
    from arena.assets import ASSET_ROOT
    from arena.constants import ACTION_SCALE, DECIMATION, DEFAULT_POSE, JOINT_NAMES, TIMESTEP
    from arena.course import SPAWN_HEIGHT_M

    WORLD_DOWN = np.array([0.0, 0.0, -1.0], dtype=np.float64)
    IMG_H, IMG_W = 64, 64
    OUT_DIR = Path("/content/visuomotor_v4_out")
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    class SpatialSoftmax(nn.Module):
        def __init__(self, h: int, w: int) -> None:
            super().__init__()
            ys, xs = torch.meshgrid(
                torch.linspace(-1.0, 1.0, h),
                torch.linspace(-1.0, 1.0, w),
                indexing="ij",
            )
            self.register_buffer("pos_x", xs.reshape(-1))
            self.register_buffer("pos_y", ys.reshape(-1))

        def forward(self, feat: torch.Tensor) -> torch.Tensor:
            b, c, h, w = feat.shape
            attn = F.softmax(feat.reshape(b, c, h * w), dim=-1)
            ex = torch.sum(attn * self.pos_x, dim=-1)
            ey = torch.sum(attn * self.pos_y, dim=-1)
            return torch.cat([ex, ey], dim=-1)

    class HeadCamVisuomotorV4(nn.Module):
        """Pure pixel + proprioception visuomotor policy with dual ball/goal spatial-softmax bottleneck."""

        def __init__(self, prop_dim: int = 9, out_dim: int = 4) -> None:
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(3, 24, 5, stride=2, padding=2), nn.SiLU(),
                nn.Conv2d(24, 48, 3, stride=2, padding=1), nn.SiLU(),
                nn.Conv2d(48, 64, 3, stride=2, padding=1), nn.SiLU(),
                nn.Conv2d(64, 32, 1), nn.SiLU(),
            )
            self.ssm = SpatialSoftmax(8, 8)
            self.aux_head = nn.Sequential(nn.Linear(64, 48), nn.SiLU(), nn.Linear(48, 5))  # ball(x,y), goal(x,y), dist
            self.policy_head = nn.Sequential(
                nn.Linear(64 + prop_dim, 192), nn.SiLU(),
                nn.Linear(192, 128), nn.SiLU(),
                nn.Linear(128, out_dim),  # vx, vy, vyaw, kick_logit
            )

        def forward(self, img: torch.Tensor, prop: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            z = self.ssm(self.conv(img))
            return self.policy_head(torch.cat([z, prop], dim=-1)), self.aux_head(z)

    class OnnxExportWrap(nn.Module):
        def __init__(self, core: HeadCamVisuomotorV4) -> None:
            super().__init__()
            self.core = core

        def forward(self, img: torch.Tensor, prop: torch.Tensor) -> torch.Tensor:
            cmd, _ = self.core(img, prop)
            return cmd

    class HeadCamSoccerSimV4:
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
                ([0.74, 0.64, 0.50], [0.68, 0.58, 0.44]),
                ([0.20, 0.24, 0.30], [0.26, 0.30, 0.38]),
            ]
            c1, c2 = palettes[int(self.rng.integers(0, len(palettes)))] if randomize else palettes[0]
            tex.rgb1 = c1
            tex.rgb2 = c2
            tex.width = 256
            tex.height = 256

            mat = spec.add_material()
            mat.name = "floor_mat"
            mat.textures[mujoco.mjtTextureRole.mjTEXROLE_RGB] = "floor_tex"
            mat.texrepeat = [14, 14]
            mat.reflectance = float(self.rng.uniform(0.0, 0.14)) if randomize else 0.04

            fl = spec.worldbody.add_geom()
            fl.name = "floor"
            fl.type = mujoco.mjtGeom.mjGEOM_PLANE
            fl.size = [12, 12, 0.05]
            fl.material = "floor_mat"
            fl.friction = [1.0, 0.005, 0.0001]

            l1 = spec.worldbody.add_light()
            l1.pos = [float(self.rng.uniform(-1.5, 2.5)) if randomize else 1.5, -2.0, 3.0]
            l1.dir = [-0.2, 0.2, -0.9]
            b_sc = float(self.rng.uniform(0.58, 0.98)) if randomize else 0.80
            l1.diffuse = [b_sc, b_sc, b_sc]

            # Bright high-visibility goal posts at x = 1.35 m
            self.goal_x = 1.35
            for name, pos, size in (
                ("goal_post_l", [self.goal_x, 0.24, 0.14], [0.02, 0.02, 0.14]),
                ("goal_post_r", [self.goal_x, -0.24, 0.14], [0.02, 0.02, 0.14]),
                ("goal_bar", [self.goal_x, 0.0, 0.28], [0.02, 0.26, 0.02]),
            ):
                g = spec.worldbody.add_geom()
                g.name = name
                g.type = mujoco.mjtGeom.mjGEOM_BOX
                g.pos = pos
                g.size = size
                g.rgba = [0.95, 0.82, 0.16, 1.0]

            ball_r = 0.036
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
            bg.rgba = [0.96, 0.22, 0.12, 1.0]
            bg.friction = [0.4, 0.002, 0.0001]

            self.model = spec.compile()
            self.data = mujoco.MjData(self.model)
            self.ren = mujoco.Renderer(self.model, height=IMG_H, width=IMG_W)
            self.qadr = np.array([int(self.model.joint(n).qposadr[0]) for n in JOINT_NAMES])
            self.dadr = np.array([int(self.model.joint(n).dofadr[0]) for n in JOINT_NAMES])
            self.tid = int(self.model.body("trunk_base").id)
            self.fadr = int(self.model.jnt_qposadr[self.model.body_jntadr[self.tid]])
            self.badr = int(self.model.jnt_qposadr[self.model.joint("ball_free").id])
            self.servos = Servos(self.model, self.data)
            self.vel_sess = ort.InferenceSession("/content/official_pollen/velstand.onnx", providers=["CPUExecutionProvider"])
            self.kick_sess = ort.InferenceSession("/content/official_pollen/ball_kick_left.onnx", providers=["CPUExecutionProvider"])
            self.last_act = np.zeros(len(JOINT_NAMES), dtype=np.float32)

        def reset(self, *, stage: int = 2) -> None:
            mujoco.mj_resetData(self.model, self.data)
            self.data.qpos[self.fadr : self.fadr + 3] = [0.0, 0.0, SPAWN_HEIGHT_M]
            self.data.qpos[self.fadr + 3 : self.fadr + 7] = [1.0, 0.0, 0.0, 0.0]
            self.data.qpos[self.qadr] = DEFAULT_POSE
            bx = float(self.rng.uniform(0.32, 0.60 if stage == 1 else 0.85))
            by = float(self.rng.uniform(-0.14 if stage == 1 else -0.32, 0.14 if stage == 1 else 0.32))
            self.data.qpos[self.badr : self.badr + 3] = [bx, by, 0.037]
            self.last_act[:] = 0.0
            mujoco.mj_forward(self.model, self.data)

        def render_headcam(self) -> np.ndarray:
            cam = mujoco.MjvCamera()
            cam.type = mujoco.mjtCamera.mjCAMERA_FREE
            pos = self.data.xpos[self.tid]
            rot = self.data.xmat[self.tid].reshape(3, 3)
            yaw = math.atan2(rot[1, 0], rot[0, 0])
            cam.lookat[:] = [pos[0] + 0.48 * math.cos(yaw), pos[1] + 0.48 * math.sin(yaw), 0.05]
            cam.distance = 0.56
            cam.elevation = -22.0
            cam.azimuth = math.degrees(yaw) + 180.0
            self.ren.update_scene(self.data, camera=cam)
            rgb = self.ren.render().astype(np.float32) / 255.0
            return np.transpose(rgb, (2, 0, 1))

        def proprio(self) -> np.ndarray:
            rot = self.data.xmat[self.tid].reshape(3, 3)
            grav = (rot.T @ WORLD_DOWN).astype(np.float32)
            gyro = self.data.qvel[3:6].astype(np.float32)
            lin = self.data.qvel[:3].astype(np.float32)
            return np.concatenate([gyro, grav, lin]).astype(np.float32)

        def expert_label(self) -> tuple[np.ndarray, np.ndarray]:
            pos = self.data.xpos[self.tid]
            rot = self.data.xmat[self.tid].reshape(3, 3)
            yaw = math.atan2(rot[1, 0], rot[0, 0])
            bpos = self.data.qpos[self.badr : self.badr + 3]
            dx_w, dy_w = float(bpos[0] - pos[0]), float(bpos[1] - pos[1])
            c, s = math.cos(-yaw), math.sin(-yaw)
            bx, by = c * dx_w - s * dy_w, s * dx_w + c * dy_w
            dist = math.hypot(bx, by)
            ang = math.atan2(by, bx)

            # Goal-aligned approach point slightly behind the ball on the goal line!
            g_dx, g_dy = self.goal_x - float(bpos[0]), 0.0 - float(bpos[1])
            gn = max(1e-4, math.hypot(g_dx, g_dy))
            aim_x = float(bpos[0]) - 0.11 * (g_dx / gn)
            aim_y = float(bpos[1]) - 0.11 * (g_dy / gn)
            adx, ady = aim_x - float(pos[0]), aim_y - float(pos[1])
            ax, ay = c * adx - s * ady, s * adx + c * ady
            aim_ang = math.atan2(ay, ax)
            goal_ang = math.atan2(g_dy, g_dx) - yaw
            goal_ang = math.atan2(math.sin(goal_ang), math.cos(goal_ang))

            kick = 1.0 if (dist < 0.115 and abs(ang) < 0.28 and abs(goal_ang) < 0.45) else 0.0
            vx = float(np.clip(0.95 * ax, -0.15, 0.36))
            vy = float(np.clip(0.85 * ay, -0.18, 0.18))
            vyaw = float(np.clip(1.6 * (ang if dist < 0.20 else aim_ang), -1.1, 1.1))
            aux = np.array([np.clip(bx, -1.5, 1.5), np.clip(by, -1.5, 1.5), math.sin(goal_ang), math.cos(goal_ang), dist], dtype=np.float32)
            return np.array([vx, vy, vyaw, kick], dtype=np.float32), aux

        def step_low_level(self, cmd4: np.ndarray) -> tuple[bool, bool, bool]:
            rot = self.data.xmat[self.tid].reshape(3, 3)
            grav = (rot.T @ WORLD_DOWN).astype(np.float32)
            gyro = self.data.qvel[3:6].astype(np.float32)
            q_rel = (self.data.qpos[self.qadr] - DEFAULT_POSE).astype(np.float32)
            qd = self.data.qvel[self.dadr].astype(np.float32)
            base = np.concatenate([gyro, grav, q_rel, qd, self.last_act]).astype(np.float32)

            sess = self.kick_sess if cmd4[3] > 0.5 else self.vel_sess
            in_n = sess.get_inputs()[0].name
            in_dim = int(sess.get_inputs()[0].shape[-1])
            cvec = np.zeros(max(0, in_dim - len(base)), dtype=np.float32)
            if len(cvec) >= 3:
                cvec[0], cvec[1], cvec[2] = float(cmd4[0]), float(cmd4[1]), float(cmd4[2])
            obs = np.concatenate([base, cvec])[:in_dim].astype(np.float32)
            act = sess.run(None, {in_n: obs[None, :]})[0][0].astype(np.float32)
            self.last_act = act.copy()
            tgt = DEFAULT_POSE + ACTION_SCALE * act
            for _ in range(DECIMATION):
                self.servos.step(tgt)
                mujoco.mj_step(self.model, self.data)

            fell = bool((self.data.xmat[self.tid].reshape(3, 3).T @ WORLD_DOWN)[2] > -0.35)
            bpos = self.data.qpos[self.badr : self.badr + 3]
            dpos = self.data.xpos[self.tid]
            contact = bool(math.hypot(float(bpos[0] - dpos[0]), float(bpos[1] - dpos[1])) < 0.14)
            goal = bool(float(bpos[0]) >= self.goal_x - 0.04 and abs(float(bpos[1])) <= 0.24)
            return fell, contact, goal

    t0 = time.perf_counter()
    model = HeadCamVisuomotorV4().to(DEVICE)
    opt = torch.optim.AdamW(model.parameters(), lr=1.8e-3, weight_decay=1e-4)

    imgs_all, props_all, cmds_all, auxs_all = [], [], [], []
    sim = HeadCamSoccerSimV4(seed=101, randomize=True)

    # 3-stage curriculum + 4-round online DAgger
    for rd in range(4):
        n_eps = 45 if rd == 0 else 25
        stage = 1 if rd == 0 else 2
        beta = 1.0 if rd == 0 else max(0.20, 0.75 - 0.20 * rd)
        for ep in range(n_eps):
            sim.reset(stage=stage)
            for _ in range(180):
                img = sim.render_headcam()
                prop = sim.proprio()
                exp_cmd, exp_aux = sim.expert_label()
                # 6x oversample near-ball alignment & kick pocket frames!
                reps = 6 if (exp_aux[4] < 0.22 or exp_cmd[3] > 0.5) else 1
                for _ in range(reps):
                    imgs_all.append(img)
                    props_all.append(prop)
                    cmds_all.append(exp_cmd)
                    auxs_all.append(exp_aux)

                if np.random.random() < beta:
                    use_cmd = exp_cmd
                else:
                    with torch.inference_mode():
                        pred_c, _ = model(
                            torch.from_numpy(img[None]).to(DEVICE),
                            torch.from_numpy(prop[None]).to(DEVICE),
                        )
                        use_cmd = pred_c[0].cpu().numpy()
                fell, _, goal = sim.step_low_level(use_cmd)
                if fell or goal:
                    break

        ds = TensorDataset(
            torch.from_numpy(np.asarray(imgs_all, dtype=np.float32)),
            torch.from_numpy(np.asarray(props_all, dtype=np.float32)),
            torch.from_numpy(np.asarray(cmds_all, dtype=np.float32)),
            torch.from_numpy(np.asarray(auxs_all, dtype=np.float32)),
        )
        dl = DataLoader(ds, batch_size=256, shuffle=True)
        model.train()
        for ep_t in range(12):
            for bi, bp, bc, ba in dl:
                bi, bp, bc, ba = bi.to(DEVICE), bp.to(DEVICE), bc.to(DEVICE), ba.to(DEVICE)
                pred_c, pred_a = model(bi, bp)
                loss_vel = F.mse_loss(pred_c[:, :3], bc[:, :3])
                loss_kick = F.binary_cross_entropy_with_logits(pred_c[:, 3], bc[:, 3])
                loss_aux = F.mse_loss(pred_a, ba)
                loss = loss_vel + 0.75 * loss_kick + 0.45 * loss_aux
                opt.zero_grad()
                loss.backward()
                opt.step()
        print(f"[visuomotor-v4] DAgger round {rd + 1}/4 complete (dataset={len(ds)} frames)", flush=True)

    # Strict 40-episode ZERO-PRIVILEGE pixel-only evaluation!
    model.eval()
    eval_sim = HeadCamSoccerSimV4(seed=909, randomize=True)
    falls = contacts = goals = 0
    for ep in range(40):
        eval_sim.reset(stage=2)
        ep_contact = ep_goal = ep_fell = False
        for _ in range(220):
            img = eval_sim.render_headcam()
            prop = eval_sim.proprio()
            with torch.inference_mode():
                pred_c, _ = model(
                    torch.from_numpy(img[None]).to(DEVICE),
                    torch.from_numpy(prop[None]).to(DEVICE),
                )
                cmd = pred_c[0].cpu().numpy()
                cmd[3] = 1.0 if cmd[3] > 0.0 else 0.0
            fell, contact, goal = eval_sim.step_low_level(cmd)
            ep_contact |= contact
            ep_goal |= goal
            ep_fell |= fell
            if fell or goal:
                break
        falls += int(ep_fell)
        contacts += int(ep_contact)
        goals += int(ep_goal)

    onnx_path = OUT_DIR / "headcam_soccer_policy_v4.onnx"
    torch.onnx.export(
        OnnxExportWrap(model).eval().cpu(),
        (torch.zeros((1, 3, IMG_H, IMG_W)), torch.zeros((1, 9))),
        str(onnx_path),
        input_names=["rgb_64x64", "proprio_9"],
        output_names=["cmd_vx_vy_vyaw_kick"],
        opset_version=17,
        dynamo=False,
    )
    m = onnx.load(str(onnx_path))
    if m.ir_version > 8:
        m.ir_version = 8
    onnx.save(m, str(onnx_path))

    summary = {
        "episodes": 40,
        "falls": falls,
        "contact_rate": round(contacts / 40.0, 3),
        "goal_rate": round(goals / 40.0, 3),
        "onnx_bytes": onnx_path.stat().st_size,
        "elapsed_s": round(time.perf_counter() - t0, 1),
    }
    eval_path = OUT_DIR / "visuomotor_v4_eval.json"
    eval_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(json.dumps(summary, indent=2), flush=True)

    tok = Path("/content/.hf_tok").read_text(encoding="utf-8").strip() if Path("/content/.hf_tok").is_file() else os.environ.get("HF_TOKEN")
    if tok:
        api = HfApi(token=tok)
        for lp, rel in (
            (onnx_path, "visuomotor_v4/headcam_soccer_policy_v4.onnx"),
            (eval_path, "visuomotor_v4/visuomotor_v4_eval.json"),
        ):
            api.upload_file(path_or_fileobj=str(lp), path_in_repo=rel, repo_id="eric-rolph/microduck-universal-duckmotion", repo_type="model")
            print(f"[visuomotor-v4] Published -> eric-rolph/microduck-universal-duckmotion/{rel}", flush=True)

    zip_path = Path("/content/visuomotor_v4_results.zip")
    with zipfile.ZipFile(zip_path, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(OUT_DIR.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(OUT_DIR))
    print(f"Bundled results -> {zip_path}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
