"""Universal Multi-Motion DuckMotion Runtime Player (`98-D -> 14-D` v1/r2 AND `120-D -> 14-D` v3 5K).

Executes ANY of the 5,000+ retargeted human mocap clips (Bandai-Namco + Ubisoft LAFAN1 +
exptech/g1-moves) — OR any brand-new unseen `.bvh` file zero-shot — on Microduck 14-DOF
BAM M6 hardware / MuJoCo physics using ONE single ONNX policy!
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import onnx
import onnxruntime as ort

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_UNIVERSAL_V7_PI_ONNX: Path = ROOT / "models" / "universal_duckmotion" / "v7_pi_fast" / "universal_duckmotion_v7_pi_fast.onnx"
DEFAULT_UNIVERSAL_V5_ONNX: Path = ROOT / "models" / "universal_duckmotion" / "v5_expressive" / "universal_duckmotion_v5_expressive.onnx"
DEFAULT_UNIVERSAL_V4_ONNX: Path = ROOT / "models" / "universal_duckmotion" / "v4_mouth_v1" / "universal_duckmotion_v4_mouth_v1.onnx"
DEFAULT_UNIVERSAL_V4_PI_ONNX: Path = ROOT / "models" / "universal_duckmotion" / "v4_mouth_v1" / "universal_duckmotion_v4_pi_fast.onnx"
DEFAULT_UNIVERSAL_V3_ONNX: Path = ROOT / "models" / "universal_duckmotion" / "v3_5k" / "universal_duckmotion_v3_5k.onnx"
DEFAULT_UNIVERSAL_ONNX: Path = (
    DEFAULT_UNIVERSAL_V3_ONNX
    if DEFAULT_UNIVERSAL_V3_ONNX.is_file()
    else ROOT / "models" / "universal_duckmotion" / "v1" / "universal_duckmotion_v1.onnx"
)
DEFAULT_TRAIN_BANK: Path = ROOT / "data" / "universal_duckmotion" / "universal_mocap_train.npz"
DEFAULT_HELD_OUT_BANK: Path = ROOT / "data" / "universal_duckmotion" / "universal_mocap_held_out.npz"
DEFAULT_HELD_OUT_5K_BANK: Path = ROOT / "models" / "universal_duckmotion" / "v3_5k" / "universal_mocap_5k_held_out.npz"


@dataclass
class MotionClipTrajectory:
    """Single 50 Hz retargeted reference clip ready for UniversalDuckMotionPlayer."""

    clip_id: str
    category: str
    qpos: np.ndarray  # (N, 21)
    qvel_j: np.ndarray  # (N, 14)
    grav_ref: np.ndarray  # (N, 3)
    foot_z_ref: np.ndarray  # (N, 2)
    root_vel_local: np.ndarray  # (N, 3)
    foot_contact_ref: np.ndarray | None = None  # (N, 2) debounced binary contacts when available

    @property
    def num_frames(self) -> int:
        return int(len(self.qpos))

    @property
    def duration_s(self) -> float:
        return float(len(self.qpos)) * 0.02


class MotionBankIndex:
    """Fast memory-mapped index over `universal_mocap_*.npz` banks."""

    def __init__(self, npz_path: Path | str) -> None:
        self.npz_path = Path(npz_path)
        raw = np.load(self.npz_path, allow_pickle=False)
        self._qpos = raw["qpos"].astype(np.float32)
        self._qvel_j = raw["qvel_j"].astype(np.float32)
        self._grav = raw["grav_ref"].astype(np.float32)
        self._foot_z = raw["foot_z_ref"].astype(np.float32)
        self._foot_contact = raw["foot_contact_ref"].astype(np.float32) if "foot_contact_ref" in raw else None
        self._rvel = raw["root_vel_local"].astype(np.float32)
        self._offsets = raw["clip_offsets"].astype(np.int64)
        self.clip_ids: list[str] = [str(x) for x in raw["clip_ids"].tolist()]
        self.categories: list[str] = [str(x) for x in raw["categories"].tolist()]
        self.source_sets: list[str] = (
            [str(x) for x in raw["source_sets"].tolist()]
            if "source_sets" in raw
            else ["unknown"] * len(self.clip_ids)
        )
        self._id_to_idx = {cid: i for i, cid in enumerate(self.clip_ids)}

    def __len__(self) -> int:
        return len(self.clip_ids)

    def get_clip(self, clip_id_or_idx: str | int) -> MotionClipTrajectory:
        idx = clip_id_or_idx if isinstance(clip_id_or_idx, int) else self._id_to_idx[clip_id_or_idx]
        s, e = int(self._offsets[idx]), int(self._offsets[idx + 1])
        return MotionClipTrajectory(
            clip_id=self.clip_ids[idx],
            category=self.categories[idx],
            qpos=self._qpos[s:e],
            qvel_j=self._qvel_j[s:e],
            grav_ref=self._grav[s:e],
            foot_z_ref=self._foot_z[s:e],
            root_vel_local=self._rvel[s:e],
            foot_contact_ref=self._foot_contact[s:e] if self._foot_contact is not None else None,
        )

    def list_by_category(self, category: str) -> list[str]:
        return [cid for cid, cat in zip(self.clip_ids, self.categories) if cat == category]


class UniversalDuckMotionPlayer:
    """Closed-loop 50 Hz Universal Multi-Motion DuckMotion controller (`98-D` v1/r2 or `120-D` v3 -> `14-D`)."""

    def __init__(self, onnx_path: Path | str = DEFAULT_UNIVERSAL_ONNX) -> None:
        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"Universal DuckMotion ONNX not found: {self.onnx_path}")

        m = onnx.load(str(self.onnx_path))
        meta = {p.key: p.value for p in m.metadata_props}
        self.schema = str(meta.get("schema", "universal-duckmotion-v1"))
        self.action_scale = float(meta.get("action_scale", "1.0"))
        self.lookahead_steps = tuple(int(x) for x in meta.get("lookahead_steps", "1,5,12").split(","))
        self.far_horizon_step = int(meta["far_horizon_step"]) if "far_horizon_step" in meta else None
        self.default_pose = np.array(
            [float(x) for x in meta["default_joint_pos"].split(",")],
            dtype=np.float32,
        )

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(str(self.onnx_path), opts, providers=["CPUExecutionProvider"])
        self._in_name = self._sess.get_inputs()[0].name
        in_shape = self._sess.get_inputs()[0].shape
        out_shape = self._sess.get_outputs()[0].shape
        self.obs_dim = int(in_shape[-1]) if in_shape and isinstance(in_shape[-1], int) else int(meta.get("obs_dim", "98"))
        self.action_dim = int(out_shape[-1]) if out_shape and isinstance(out_shape[-1], int) else int(meta.get("action_dim", "14"))
        self.history_len = int(meta.get("history_len", "5" if self.obs_dim == 330 else "1"))
        self.has_mouth = (
            (self.action_dim == 15)
            or (self.obs_dim in (124, 126, 330))
            or ("mouth" in self.schema)
            or ("v5" in self.schema)
            or ("v6" in self.schema)
            or ("v7" in self.schema)
        )
        self.has_contact_target = (
            (meta.get("has_contact_target") == "1")
            or (self.obs_dim in (126, 330))
            or ("v5" in self.schema)
            or ("v6" in self.schema)
            or ("v7" in self.schema)
        )
        self.is_dual_horizon = (
            (self.far_horizon_step is not None)
            or (self.obs_dim in (120, 124, 126, 330))
            or ("v3" in self.schema)
            or ("v4" in self.schema)
            or ("v5" in self.schema)
            or ("v6" in self.schema)
            or ("v7" in self.schema)
        )
        if self.is_dual_horizon and self.far_horizon_step is None:
            self.far_horizon_step = 10
        self._clip: MotionClipTrajectory | None = None
        self._cursor: int = 0
        self._last_action = np.zeros(self.action_dim, dtype=np.float32)
        self._proprio_dim = 6 + 3 * self.action_dim  # gyro(3)+grav(3)+q_rel+qd+last_act
        self._proprio_hist = np.zeros((max(1, self.history_len), self._proprio_dim), dtype=np.float32)
        self._hist_primed = False

    def start(self, clip: MotionClipTrajectory, start_frame: int = 0, last_action: np.ndarray | None = None) -> None:
        self._clip = clip
        self._cursor = max(0, min(int(start_frame), clip.num_frames - 1))
        self._last_action = (
            np.asarray(last_action, dtype=np.float32).reshape(self.action_dim).copy()
            if last_action is not None
            else np.zeros(self.action_dim, dtype=np.float32)
        )
        self._proprio_hist.fill(0.0)
        self._hist_primed = False

    @property
    def clip(self) -> MotionClipTrajectory:
        assert self._clip is not None, "Call start(clip) before stepping."
        return self._clip

    @property
    def cursor(self) -> int:
        return self._cursor

    def build_obs(
        self,
        gyro: np.ndarray,
        grav: np.ndarray,
        qpos: np.ndarray,
        prev_qvel: np.ndarray,
        *,
        mouth_target: float = 0.0,
        commit_history: bool = False,
    ) -> np.ndarray:
        """Assemble exact 98-D/120-D/124-D/126-D/330-D obs (strictly side-effect-free unless commit_history=True)."""
        clip = self.clip
        q_raw = np.asarray(qpos, dtype=np.float32).reshape(-1)
        qd_raw = np.asarray(prev_qvel, dtype=np.float32).reshape(-1)
        if self.has_mouth:
            if q_raw.size == 14:
                q_full = np.insert(q_raw, 9, 0.0)
                qd_full = np.insert(qd_raw, 9, 0.0) if qd_raw.size == 14 else qd_raw[:15]
            else:
                q_full = q_raw[:15]
                qd_full = qd_raw[:15]
            q_curr14 = np.concatenate([q_full[:9], q_full[10:15]])
            q_mouth = float(q_full[9])
            q_rel = q_full - self.default_pose[:15]
        else:
            q_curr14 = q_raw[:14]
            q_mouth = 0.0
            q_rel = q_curr14 - self.default_pose[:14]
            qd_full = qd_raw[:14]

        N = clip.num_frames
        look = [clip.qpos[min(self._cursor + dh, N - 1), 7:21] - q_curr14 for dh in self.lookahead_steps]
        idx1 = min(self._cursor + 1, N - 1)
        mouth_part = [np.array([float(mouth_target) - q_mouth], dtype=np.float32)] if self.has_mouth else []
        if self.is_dual_horizon:
            idx_far = min(self._cursor + int(self.far_horizon_step or 10), N - 1)
            ref_tail = [
                clip.grav_ref[idx1],
                clip.grav_ref[idx_far],
                clip.root_vel_local[idx1],
                clip.root_vel_local[idx_far],
                clip.foot_z_ref[idx1],
                clip.foot_z_ref[idx_far],
            ]
        else:
            ref_tail = [
                clip.grav_ref[idx1],
                clip.root_vel_local[idx1],
                clip.foot_z_ref[idx1],
            ]
        if self.has_contact_target:
            if clip.foot_contact_ref is not None:
                c_vec = clip.foot_contact_ref[idx1].astype(np.float32)
            else:
                c_vec = (clip.foot_z_ref[idx1] < 0.018).astype(np.float32)
            contact_part = [c_vec]
        else:
            contact_part = []

        proprio_tick = np.concatenate([
            np.asarray(gyro, dtype=np.float32).reshape(3),
            np.asarray(grav, dtype=np.float32).reshape(3),
            q_rel,
            qd_full,
            self._last_action,
        ]).astype(np.float32)
        cmd_tail = np.concatenate([
            *look,
            *mouth_part,
            *ref_tail,
            *contact_part,
        ]).astype(np.float32)

        if self.history_len > 1:
            if not self._hist_primed:
                hist_view = np.broadcast_to(proprio_tick[None, :], (self.history_len, self._proprio_dim)).copy()
                if commit_history:
                    self._proprio_hist[:] = hist_view
                    self._hist_primed = True
            else:
                hist_view = np.empty_like(self._proprio_hist)
                hist_view[:-1] = self._proprio_hist[1:]
                hist_view[-1] = proprio_tick
                if commit_history:
                    self._proprio_hist[:] = hist_view
            return np.concatenate([hist_view.reshape(-1), cmd_tail], axis=0).astype(np.float32)

        return np.concatenate([proprio_tick, cmd_tail], axis=0).astype(np.float32)

    def step(
        self,
        gyro: np.ndarray,
        grav: np.ndarray,
        qpos: np.ndarray,
        prev_qvel: np.ndarray,
        *,
        mouth_target: float = 0.0,
        max_action_slew: float = 0.0,
    ) -> tuple[bool, np.ndarray, np.ndarray]:
        """Compute one 50 Hz closed-loop step -> (done, target_q, raw_action)."""
        obs = self.build_obs(gyro, grav, qpos, prev_qvel, mouth_target=mouth_target, commit_history=True)
        act = np.asarray(self._sess.run(None, {self._in_name: obs[None, :]})[0][0][: self.action_dim], dtype=np.float32)
        if max_action_slew > 0.0:
            act = self._last_action + np.clip(act - self._last_action, -max_action_slew, max_action_slew)
        self._last_action = act.copy()
        target_q = (self.default_pose[: self.action_dim] + self.action_scale * act).astype(np.float64)
        self._cursor += 1
        done = self._cursor >= self.clip.num_frames - 1
        return done, target_q, act

    @staticmethod
    def retarget_bvh_zero_shot(bvh_path: Path | str, *, max_dur_s: float = 8.0) -> MotionClipTrajectory:
        """Retarget ANY arbitrary unseen .bvh file on the fly for zero-shot Universal DuckMotion playback."""
        import sys

        rf = str(ROOT / "duckmotion_factory")
        if rf not in sys.path:
            sys.path.insert(0, rf)
        from bvh_batch_retarget import retarget_single_bvh_worker

        p = Path(bvh_path)
        r = retarget_single_bvh_worker({
            "clip_id": f"zeroshot_{p.stem}",
            "bvh_path": str(p),
            "start_s": 0.0,
            "max_dur_s": max_dur_s,
            "category": "zero_shot_bvh",
            "source_set": "user_bvh",
        })
        if not r["ok"]:
            raise RuntimeError(f"Failed to retarget {p}: {r.get('error')}")
        return MotionClipTrajectory(
            clip_id=r["clip_id"],
            category=r["category"],
            qpos=r["qpos"],
            qvel_j=r["qvel_j"],
            grav_ref=r["grav_ref"],
            foot_z_ref=r["foot_z_ref"],
            root_vel_local=r["root_vel_local"],
        )
