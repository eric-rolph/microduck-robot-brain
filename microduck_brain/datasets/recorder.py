"""Imitation Learning & Embodied AI Episode Recorder with HDF5 & LeRobot v2 Exporters.

Wraps any Microduck `gymnasium.Env` to record synchronized 50 Hz proprioception,
actions, whole-body locomotion diagnostics (CoM, ICP, CoP, GRFs), optional camera
frames, and task language prompts, then exports losslessly to:
  1. robomimic-compatible HDF5 (`data/demo_0/obs/...`, `data/demo_0/actions`, ...)
  2. LeRobot v2 dataset layout (`data/chunk-000/episode_XXXXXX.parquet` +
     `meta/info.json`, `meta/episodes.jsonl`, `meta/stats.json`)
"""

from __future__ import annotations

from dataclasses import dataclass, field
import json
from pathlib import Path
from typing import Any, Optional

import gymnasium as gym
import numpy as np

from microduck_brain.sim.exact_bam_plant import CONTROL_DT_S


@dataclass
class RecordedEpisode:
    """In-memory buffer for one synchronized 50 Hz episode."""

    episode_index: int
    task_prompt: str
    fps: int = 50
    timestamps: list[float] = field(default_factory=list)
    obs: list[np.ndarray] = field(default_factory=list)
    actions: list[np.ndarray] = field(default_factory=list)
    target_qpos: list[np.ndarray] = field(default_factory=list)
    qpos: list[np.ndarray] = field(default_factory=list)
    qvel: list[np.ndarray] = field(default_factory=list)
    torques: list[np.ndarray] = field(default_factory=list)
    gyro: list[np.ndarray] = field(default_factory=list)
    accel: list[np.ndarray] = field(default_factory=list)
    grav: list[np.ndarray] = field(default_factory=list)
    foot_grf: list[np.ndarray] = field(default_factory=list)
    rewards: list[float] = field(default_factory=list)
    dones: list[bool] = field(default_factory=list)
    rgb_frames: list[np.ndarray] = field(default_factory=list)

    @property
    def num_steps(self) -> int:
        return len(self.actions)


class EpisodeRecorder(gym.Wrapper):
    """Gymnasium wrapper recording full 50 Hz episodes for Behavior Cloning / ACT / VLA."""

    def __init__(
        self,
        env: gym.Env,
        *,
        task_prompt: str = "track commanded base velocity",
        record_rgb: bool = False,
        rgb_size: tuple[int, int] = (128, 128),
    ) -> None:
        super().__init__(env)
        self.task_prompt = str(task_prompt)
        self.record_rgb = bool(record_rgb)
        self.rgb_size = rgb_size
        self.episodes: list[RecordedEpisode] = []
        self._current: Optional[RecordedEpisode] = None
        self._last_obs: Optional[np.ndarray] = None

    def reset(self, **kwargs: Any) -> tuple[np.ndarray, dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        self._flush_current()
        self._current = RecordedEpisode(
            episode_index=len(self.episodes),
            task_prompt=self.task_prompt,
            fps=int(round(1.0 / CONTROL_DT_S)),
        )
        self._last_obs = np.asarray(obs, dtype=np.float32).copy()
        return obs, info

    def step(self, action: Any) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        act_arr = np.asarray(action, dtype=np.float32).copy()
        plant = self.unwrapped.plant
        pre_sensor = self.unwrapped.last_sensor
        pre_obs = self._last_obs if self._last_obs is not None else np.zeros(self.observation_space.shape, dtype=np.float32)

        obs, reward, terminated, truncated, info = self.env.step(action)
        self._last_obs = np.asarray(obs, dtype=np.float32).copy()

        if self._current is not None:
            ep = self._current
            ep.timestamps.append(float(pre_sensor.timestamp_s))
            ep.obs.append(pre_obs)
            ep.actions.append(act_arr)
            target_q = (plant.default_qpos + self.unwrapped.action_scale * act_arr).astype(np.float32)
            ep.target_qpos.append(target_q)
            ep.qpos.append(pre_sensor.qpos.astype(np.float32).copy())
            ep.qvel.append(pre_sensor.qvel.astype(np.float32).copy())
            tau = (
                pre_sensor.joint_torques_nm.astype(np.float32).copy()
                if pre_sensor.joint_torques_nm is not None
                else np.zeros_like(pre_sensor.qpos, dtype=np.float32)
            )
            ep.torques.append(tau)
            ep.gyro.append(pre_sensor.gyro.astype(np.float32).copy())
            ep.accel.append(pre_sensor.accel.astype(np.float32).copy())
            ep.grav.append(pre_sensor.grav.astype(np.float32).copy())
            ep.foot_grf.append(np.asarray(pre_sensor.foot_forces_n, dtype=np.float32))
            ep.rewards.append(float(reward))
            ep.dones.append(bool(terminated or truncated))
            if self.record_rgb:
                frame = plant.render_camera("head_camera", width=self.rgb_size[0], height=self.rgb_size[1])
                ep.rgb_frames.append(frame.astype(np.uint8))

            if terminated or truncated:
                self._flush_current()

        return obs, reward, terminated, truncated, info

    def _flush_current(self) -> None:
        if self._current is not None and self._current.num_steps > 0:
            self.episodes.append(self._current)
        self._current = None

    def export_hdf5(self, out_path: str | Path) -> Path:
        """Export recorded episodes to robomimic-compatible HDF5."""
        import h5py

        self._flush_current()
        out = Path(out_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(out, "w") as hf:
            data_grp = hf.create_group("data")
            data_grp.attrs["total_episodes"] = len(self.episodes)
            data_grp.attrs["total_samples"] = sum(e.num_steps for e in self.episodes)
            data_grp.attrs["fps"] = 50
            data_grp.attrs["robot_variant"] = getattr(self.unwrapped, "robot_variant", "mouth_v1")
            data_grp.attrs["task_prompt"] = self.task_prompt

            for idx, ep in enumerate(self.episodes):
                g = data_grp.create_group(f"demo_{idx}")
                g.attrs["num_samples"] = ep.num_steps
                g.attrs["task_prompt"] = ep.task_prompt
                g.create_dataset("actions", data=np.asarray(ep.actions, dtype=np.float32))
                g.create_dataset("rewards", data=np.asarray(ep.rewards, dtype=np.float32))
                g.create_dataset("dones", data=np.asarray(ep.dones, dtype=np.bool_))
                g.create_dataset("timestamps", data=np.asarray(ep.timestamps, dtype=np.float64))

                obs_g = g.create_group("obs")
                obs_g.create_dataset("policy_obs", data=np.asarray(ep.obs, dtype=np.float32))
                obs_g.create_dataset("qpos", data=np.asarray(ep.qpos, dtype=np.float32))
                obs_g.create_dataset("qvel", data=np.asarray(ep.qvel, dtype=np.float32))
                obs_g.create_dataset("target_qpos", data=np.asarray(ep.target_qpos, dtype=np.float32))
                obs_g.create_dataset("torques", data=np.asarray(ep.torques, dtype=np.float32))
                obs_g.create_dataset("gyro", data=np.asarray(ep.gyro, dtype=np.float32))
                obs_g.create_dataset("accel", data=np.asarray(ep.accel, dtype=np.float32))
                obs_g.create_dataset("grav", data=np.asarray(ep.grav, dtype=np.float32))
                obs_g.create_dataset("foot_grf", data=np.asarray(ep.foot_grf, dtype=np.float32))
                if ep.rgb_frames:
                    obs_g.create_dataset(
                        "eye_cam_rgb",
                        data=np.asarray(ep.rgb_frames, dtype=np.uint8),
                        compression="gzip",
                        compression_opts=4,
                    )
        return out

    def export_lerobot_v2(self, out_dir: str | Path) -> Path:
        """Export recorded episodes to LeRobot v2 Parquet + meta/info.json + episodes.jsonl + stats.json."""
        import subprocess
        import sys
        import tempfile

        self._flush_current()
        root = Path(out_dir)
        chunk_dir = root / "data" / "chunk-000"
        meta_dir = root / "meta"
        chunk_dir.mkdir(parents=True, exist_ok=True)
        meta_dir.mkdir(parents=True, exist_ok=True)

        total_frames = 0
        all_obs = []
        all_act = []
        episode_meta_lines = []
        ep_payloads: list[dict[str, Any]] = []

        for ep_idx, ep in enumerate(self.episodes):
            n = ep.num_steps
            frame_indices = list(range(n))
            global_indices = list(range(total_frames, total_frames + n))
            total_frames += n

            obs_arr = np.asarray(ep.obs, dtype=np.float32)
            act_arr = np.asarray(ep.actions, dtype=np.float32)
            qpos_arr = np.asarray(ep.qpos, dtype=np.float32)
            all_obs.append(obs_arr)
            all_act.append(act_arr)

            ep_payloads.append({
                "parquet_path": str(chunk_dir / f"episode_{ep_idx:06d}.parquet"),
                "observation.state": [row.tolist() for row in obs_arr],
                "observation.qpos": [row.tolist() for row in qpos_arr],
                "action": [row.tolist() for row in act_arr],
                "next.reward": [float(r) for r in ep.rewards],
                "next.done": [bool(d) for d in ep.dones],
                "timestamp": [float(t) for t in ep.timestamps],
                "frame_index": frame_indices,
                "episode_index": [ep_idx] * n,
                "index": global_indices,
                "task_index": [0] * n,
            })
            episode_meta_lines.append(
                json.dumps({"episode_index": ep_idx, "tasks": [ep.task_prompt], "length": n})
            )

        # Write Parquet files: on Windows, isolate pyarrow in a clean subprocess if not already loaded
        # to avoid Arrow C++ mimalloc/DLL load-order conflicts with Torch/MuJoCo/ONNXRuntime/OpenMP.
        if ep_payloads:
            if sys.platform == "win32" and "pyarrow" not in sys.modules:
                with tempfile.NamedTemporaryFile("w", suffix=".json", delete=False, encoding="utf-8") as tf:
                    json.dump(ep_payloads, tf)
                    tmp_json = Path(tf.name)
                try:
                    helper = (
                        "import json, sys, pyarrow as pa, pyarrow.parquet as pq; "
                        "eps = json.load(open(sys.argv[1], encoding='utf-8')); "
                        "[pq.write_table(pa.table({k: v for k, v in e.items() if k != 'parquet_path'}), e['parquet_path']) for e in eps]"
                    )
                    subprocess.run([sys.executable, "-c", helper, str(tmp_json)], check=True)
                finally:
                    tmp_json.unlink(missing_ok=True)
            else:
                import pyarrow as pa
                import pyarrow.parquet as pq

                for e in ep_payloads:
                    table = pa.table({k: v for k, v in e.items() if k != "parquet_path"})
                    pq.write_table(table, e["parquet_path"])

        obs_dim = int(all_obs[0].shape[1]) if all_obs else 0
        act_dim = int(all_act[0].shape[1]) if all_act else 0
        info = {
            "codebase_version": "v2.0",
            "robot_type": f"pollen_microduck_{getattr(self.unwrapped, 'robot_variant', 'mouth_v1')}",
            "total_episodes": len(self.episodes),
            "total_frames": total_frames,
            "total_tasks": 1,
            "fps": 50,
            "chunks_size": 1000,
            "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
            "features": {
                "observation.state": {"dtype": "float32", "shape": [obs_dim]},
                "observation.qpos": {"dtype": "float32", "shape": [act_dim]},
                "action": {"dtype": "float32", "shape": [act_dim]},
                "next.reward": {"dtype": "float32", "shape": [1]},
                "next.done": {"dtype": "bool", "shape": [1]},
            },
        }
        (meta_dir / "info.json").write_text(json.dumps(info, indent=2) + "\n", encoding="utf-8")
        (meta_dir / "episodes.jsonl").write_text("\n".join(episode_meta_lines) + "\n", encoding="utf-8")
        (meta_dir / "tasks.jsonl").write_text(
            json.dumps({"task_index": 0, "task": self.task_prompt}) + "\n", encoding="utf-8"
        )

        if all_obs and all_act:
            cat_obs = np.concatenate(all_obs, axis=0)
            cat_act = np.concatenate(all_act, axis=0)
            stats = {
                "observation.state": {
                    "mean": cat_obs.mean(axis=0).tolist(),
                    "std": np.maximum(cat_obs.std(axis=0), 1e-6).tolist(),
                    "min": cat_obs.min(axis=0).tolist(),
                    "max": cat_obs.max(axis=0).tolist(),
                },
                "action": {
                    "mean": cat_act.mean(axis=0).tolist(),
                    "std": np.maximum(cat_act.std(axis=0), 1e-6).tolist(),
                    "min": cat_act.min(axis=0).tolist(),
                    "max": cat_act.max(axis=0).tolist(),
                },
            }
            (meta_dir / "stats.json").write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")
        return root
