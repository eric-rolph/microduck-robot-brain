"""Render standardized Visual-Critic Contact-Sheet Strips for Universal DuckMotion clips.

Produces 5-frame SIDE PROFILE + 3/4 VIEW contact sheets from live 50 Hz BAM M6 rollouts
of `universal_duckmotion.onnx` across diverse motion categories + unseen zero-shot BVH clips.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import mujoco
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "duckmotion_factory", ROOT / "visual_critic_rsi", ROOT / "external/pollen/microduck-arena"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from arena.actuator import Servos
from arena.constants import DECIMATION, JOINT_NAMES
from eval_universal_duckmotion import WORLD_DOWN, _build_bam_model
from microduck_brain.universal_duckmotion_player import MotionBankIndex, MotionClipTrajectory, UniversalDuckMotionPlayer
from render_strips import TILE_H, TILE_W, _compose_sheet, _render_pair


def render_clip_strip(
    player: UniversalDuckMotionPlayer,
    clip: MotionClipTrajectory,
    out_png: Path,
    *,
    tag_prefix: str = "UNIVERSAL DUCKMOTION",
    seed: int = 101,
) -> dict[str, object]:
    model = _build_bam_model()
    model.vis.global_.offwidth = TILE_W
    model.vis.global_.offheight = TILE_H
    data = mujoco.MjData(model)

    qadr = np.array([int(model.joint(n).qposadr[0]) for n in JOINT_NAMES])
    dadr = np.array([int(model.joint(n).dofadr[0]) for n in JOINT_NAMES])
    aadr = np.array([int(model.actuator(n).id) for n in JOINT_NAMES])
    gadr = int(model.sensor("imu_ang_vel").adr[0])
    tid = int(model.body("trunk_base").id)
    fadr = int(model.jnt_qposadr[model.body_jntadr[tid]])

    data.qpos[fadr : fadr + 3] = [0.0, 0.0, float(np.clip(clip.qpos[0, 2], 0.115, 0.17))]
    data.qpos[fadr + 3 : fadr + 7] = clip.qpos[0, 3:7]
    data.qpos[qadr] = clip.qpos[0, 7:21]
    mujoco.mj_forward(model, data)

    servos = Servos(model, dadr, aadr, np.random.default_rng(seed))
    servos.drive(data, clip.qpos[0, 7:21].astype(np.float64))
    mujoco.mj_forward(model, data)

    player.start(clip, start_frame=0)
    prev_qvel = np.zeros(14, dtype=np.float32)

    traj = [data.qpos.copy()]
    q_errs = []
    fell = False
    T = clip.num_frames - 1
    for k in range(T):
        gy = data.sensordata[gadr : gadr + 3].astype(np.float32)
        gr = (data.xmat[tid].reshape(3, 3).T @ WORLD_DOWN).astype(np.float32)
        if gr[2] > -0.35:
            fell = True
            break
        done, tgt, _ = player.step(gy, gr, data.qpos[qadr].astype(np.float32), prev_qvel)
        prev_qvel = data.qvel[dadr].astype(np.float32).copy()
        for _ in range(DECIMATION):
            servos.drive(data, tgt)
            mujoco.mj_step(model, data)
        servos.drive(data, tgt)
        mujoco.mj_forward(model, data)
        traj.append(data.qpos.copy())
        q_errs.append(float(np.degrees(np.sqrt(np.mean((data.qpos[qadr] - clip.qpos[min(k + 1, T), 7:21]) ** 2)))))
        if done:
            break

    idxs = np.linspace(0, len(traj) - 1, 5, dtype=int)
    ren = mujoco.Renderer(model, height=TILE_H, width=TILE_W)
    sides, qtrs = [], []
    for idx in idxs:
        data.qpos[:] = traj[int(idx)]
        mujoco.mj_forward(model, data)
        tx, ty = float(data.xpos[tid][0]), float(data.xpos[tid][1])
        s, q = _render_pair(ren, data, [tx, ty, 0.13])
        lbl = f"t={int(idx)*0.02:.2f}s"
        sides.append((lbl, s))
        qtrs.append((lbl, q))

    rmse = float(np.mean(q_errs)) if q_errs else 99.0
    comp = (len(traj) - 1) / max(1, T)
    out_png.parent.mkdir(parents=True, exist_ok=True)
    _compose_sheet(
        f"{tag_prefix}: {clip.clip_id} ({clip.category})",
        f"fell={fell}  |  completion={comp*100:.1f}%  |  joint_rmse={rmse:.2f} deg  |  50 Hz BAM M6",
        sides,
        qtrs,
        out_png,
    )
    return {"clip_id": clip.clip_id, "fell": fell, "completion": round(comp, 3), "rmse_deg": round(rmse, 2), "png": str(out_png)}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--onnx", type=Path, required=True)
    parser.add_argument("--bank", type=Path, required=True)
    parser.add_argument("--out-dir", type=Path, required=True)
    parser.add_argument("--clips", nargs="+", required=True)
    parser.add_argument("--tag", type=str, default="UNIVERSAL DUCKMOTION")
    args = parser.parse_args()

    bank = MotionBankIndex(args.bank)
    player = UniversalDuckMotionPlayer(args.onnx)
    for cid in args.clips:
        clip = bank.get_clip(cid)
        res = render_clip_strip(player, clip, args.out_dir / f"{cid}_strip.png", tag_prefix=args.tag)
        print(res, flush=True)


if __name__ == "__main__":
    main()
