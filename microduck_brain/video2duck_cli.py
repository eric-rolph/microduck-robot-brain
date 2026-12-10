"""Turnkey CLI for translating & evaluating videos, BVH, or NPZ clips on Universal DuckMotion.

Usage examples::

    # Out-of-the-box presets (zero extra downloads)
    microduck-video2duck --preset dance --output-dir runs/dance_report
    microduck-video2duck --preset tennis --max-frames 100 --json

    # Fast contract & clip validation without running MuJoCo physics
    microduck-video2duck --preset dance --dry-run --json

    # Evaluate a custom retargeted clip, unseen BVH, or raw human video (.mp4)
    microduck-video2duck path/to/clip.npz --output-dir runs/custom
    microduck-video2duck path/to/motion.bvh --output-dir runs/bvh_eval
    microduck-video2duck path/to/dance.mp4 --output-dir runs/mp4_eval
"""

from __future__ import annotations

import argparse
import html
import importlib.util
import json
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from microduck_brain.universal_duckmotion_player import (
    DEFAULT_UNIVERSAL_V3_ONNX,
    MotionBankIndex,
    MotionClipTrajectory,
    UniversalDuckMotionPlayer,
)

ROOT = Path(__file__).resolve().parents[1]
VIDEO2DUCK_DATA_DIR = ROOT / "data" / "video2duck"
CONTROL_DT_S = 0.02
VIDEO_EXTENSIONS = frozenset({".mp4", ".mov", ".avi", ".mkv", ".webm", ".m4v"})

PRESETS: dict[str, dict[str, Any]] = {
    "dance": {
        "label": "MusePose Human Dance (Zero-Shot Video-to-Duck)",
        "clip_npz": VIDEO2DUCK_DATA_DIR / "musepose_dance_microduck_clip.npz",
        "meta_json": VIDEO2DUCK_DATA_DIR / "musepose_dance_meta.json",
        "bvh_path": VIDEO2DUCK_DATA_DIR / "musepose_dance.bvh",
    },
    "tennis": {
        "label": "GVHMR Tennis Footwork & Swing (Zero-Shot Video-to-Duck)",
        "clip_npz": VIDEO2DUCK_DATA_DIR / "gvhmr_tennis_microduck_clip.npz",
        "meta_json": VIDEO2DUCK_DATA_DIR / "gvhmr_tennis_meta.json",
        "bvh_path": VIDEO2DUCK_DATA_DIR / "gvhmr_tennis.bvh",
    },
}


class Video2DuckError(RuntimeError):
    """User-facing error with clear remediation guidance."""


def _load_clip_from_npz(npz_path: Path, clip_selector: str | int = 0) -> MotionClipTrajectory:
    """Load a MotionClipTrajectory from either a MotionBankIndex or standalone single-clip NPZ."""
    try:
        with np.load(npz_path, allow_pickle=False) as raw:
            keys = set(raw.files)
            required = {"qpos", "qvel_j", "grav_ref", "foot_z_ref", "root_vel_local"}
            missing = sorted(required - keys)
            if missing:
                raise Video2DuckError(
                    f"NPZ clip '{npz_path}' is missing required Universal DuckMotion arrays: {', '.join(missing)}."
                )
            has_bank_index = {"clip_offsets", "clip_ids", "categories"}.issubset(keys)
            if not has_bank_index:
                return MotionClipTrajectory(
                    clip_id=npz_path.stem,
                    category="custom_npz",
                    qpos=raw["qpos"].astype(np.float32),
                    qvel_j=raw["qvel_j"].astype(np.float32),
                    grav_ref=raw["grav_ref"].astype(np.float32),
                    foot_z_ref=raw["foot_z_ref"].astype(np.float32),
                    root_vel_local=raw["root_vel_local"].astype(np.float32),
                )
    except Video2DuckError:
        raise
    except Exception as exc:
        raise Video2DuckError(f"Failed to read NPZ clip '{npz_path}': {exc}") from exc

    bank = MotionBankIndex(npz_path)
    if len(bank) == 0:
        raise Video2DuckError(f"NPZ motion bank '{npz_path}' contains 0 clips.")

    if isinstance(clip_selector, str) and clip_selector.isdigit():
        idx = int(clip_selector)
        if not (0 <= idx < len(bank)):
            raise Video2DuckError(f"Clip index {idx} out of range for '{npz_path}' (contains {len(bank)} clips).")
        return bank.get_clip(idx)

    if isinstance(clip_selector, int):
        if not (0 <= clip_selector < len(bank)):
            raise Video2DuckError(
                f"Clip index {clip_selector} out of range for '{npz_path}' (contains {len(bank)} clips)."
            )
        return bank.get_clip(clip_selector)

    if clip_selector not in bank.clip_ids:
        preview = ", ".join(bank.clip_ids[:5])
        raise Video2DuckError(
            f"Clip ID '{clip_selector}' not found in '{npz_path}'. Available examples: {preview}"
        )
    return bank.get_clip(clip_selector)


def _check_video_optional_deps() -> list[str]:
    missing: list[str] = []
    if importlib.util.find_spec("cv2") is None:
        missing.append("opencv-python (cv2)")
    if importlib.util.find_spec("mediapipe") is None:
        missing.append("mediapipe")
    return missing


def load_input_clip(
    *,
    preset: str | None = None,
    input_path: Path | None = None,
    clip_selector: str | int = 0,
    max_duration_s: float = 9.0,
    start_s: float = 0.0,
    work_dir: Path | None = None,
    dry_run: bool = False,
) -> tuple[MotionClipTrajectory | None, dict[str, Any]]:
    """Resolve preset or positional `.npz`/`.bvh`/video input into a MotionClipTrajectory."""
    if preset and input_path is not None:
        raise Video2DuckError("Specify either --preset OR a positional input_path, not both.")
    if not preset and input_path is None:
        raise Video2DuckError(
            "No input provided. Pass a .npz/.bvh/.mp4 path or run immediately with --preset dance or --preset tennis."
        )

    if preset:
        if preset not in PRESETS:
            raise Video2DuckError(f"Unknown preset '{preset}'. Choose from: {', '.join(sorted(PRESETS))}.")
        info = PRESETS[preset]
        clip_npz: Path = info["clip_npz"]
        if not clip_npz.is_file():
            raise Video2DuckError(
                f"Bundled preset '{preset}' clip not found at '{clip_npz}'. "
                "Verify data/video2duck/ assets are present in the repository."
            )
        clip = _load_clip_from_npz(clip_npz, clip_selector=0)
        extra_meta: dict[str, Any] = {}
        meta_json: Path = info["meta_json"]
        if meta_json.is_file():
            try:
                extra_meta = json.loads(meta_json.read_text(encoding="utf-8"))
            except Exception:
                extra_meta = {}
        source_info = {
            "mode": "preset",
            "preset": preset,
            "label": info["label"],
            "input_type": "npz",
            "input_path": str(clip_npz),
            "clip_npz": str(clip_npz),
            "bvh_path": str(info["bvh_path"]) if info["bvh_path"].is_file() else None,
            "source_meta": extra_meta,
        }
        return clip, source_info

    assert input_path is not None
    path = Path(input_path).expanduser()
    if not path.is_file():
        raise Video2DuckError(
            f"Input file not found: '{path}'. "
            "Pass an existing .npz, .bvh, or video (.mp4) file, or use --preset dance|tennis."
        )

    suffix = path.suffix.lower()
    if suffix == ".npz":
        clip = _load_clip_from_npz(path, clip_selector=clip_selector)
        source_info = {
            "mode": "file",
            "preset": None,
            "label": f"NPZ Clip ({path.name})",
            "input_type": "npz",
            "input_path": str(path.resolve()),
            "clip_npz": str(path.resolve()),
            "bvh_path": None,
            "source_meta": {},
        }
        return clip, source_info

    if suffix == ".bvh":
        if dry_run:
            # Fast structural validation of BVH header without requiring heavy retargeting stack
            raw_head = path.read_text(encoding="utf-8", errors="ignore")[:8192]
            if "HIERARCHY" not in raw_head and "MOTION" not in raw_head:
                raise Video2DuckError(f"File '{path}' does not appear to be a valid BVH file (missing HIERARCHY/MOTION).")
            return None, {
                "mode": "file",
                "preset": None,
                "label": f"BVH Motion ({path.name})",
                "input_type": "bvh",
                "input_path": str(path.resolve()),
                "clip_npz": None,
                "bvh_path": str(path.resolve()),
                "source_meta": {"retarget_deferred_in_dry_run": True},
            }
        try:
            clip = UniversalDuckMotionPlayer.retarget_bvh_zero_shot(path, max_dur_s=max_duration_s)
        except (ImportError, ModuleNotFoundError) as exc:
            raise Video2DuckError(
                f"BVH zero-shot retargeting for '{path.name}' requires optional retargeting package "
                f"({exc}). Configure MICRODUCK_DUCKMOTION_REPO, pass a pre-retargeted .npz clip, or run "
                "with --preset dance|tennis."
            ) from exc
        except Exception as exc:
            raise Video2DuckError(f"Failed to retarget BVH '{path}': {exc}") from exc
        source_info = {
            "mode": "file",
            "preset": None,
            "label": f"Zero-Shot BVH ({path.name})",
            "input_type": "bvh",
            "input_path": str(path.resolve()),
            "clip_npz": None,
            "bvh_path": str(path.resolve()),
            "source_meta": {},
        }
        return clip, source_info

    if suffix in VIDEO_EXTENSIONS:
        missing = _check_video_optional_deps()
        if missing:
            raise Video2DuckError(
                f"Video translation for '{path.name}' requires optional packages not installed in this environment: "
                f"{', '.join(missing)}. Install them with:\n"
                "  pip install opencv-python mediapipe\n"
                "Or run immediately with zero extra installs using --preset dance, --preset tennis, or a .npz clip."
            )
        if dry_run:
            return None, {
                "mode": "file",
                "preset": None,
                "label": f"Video ({path.name})",
                "input_type": "video",
                "input_path": str(path.resolve()),
                "clip_npz": None,
                "bvh_path": None,
                "source_meta": {"video_extraction_deferred_in_dry_run": True},
            }
        extract_dir = (work_dir / "extracted") if work_dir is not None else Path(tempfile.mkdtemp(prefix="video2duck_"))
        try:
            rf = str(ROOT / "duckmotion_factory")
            if rf not in sys.path:
                sys.path.insert(0, rf)
            from duckmotion_factory.video_to_duck import extract_video_to_microduck
        except (ImportError, ModuleNotFoundError) as exc:
            raise Video2DuckError(
                f"Could not import Video-to-Duck extraction pipeline ({exc}). "
                "Ensure optional dependencies (opencv-python, mediapipe, dance_retarget) are installed, "
                "or run with --preset dance|tennis."
            ) from exc
        try:
            meta = extract_video_to_microduck(
                path,
                extract_dir,
                max_duration_s=max_duration_s,
                start_s=start_s,
            )
        except Exception as exc:
            raise Video2DuckError(f"Video-to-Duck extraction failed for '{path}': {exc}") from exc
        clip_npz = Path(meta["clip_npz"])
        clip = _load_clip_from_npz(clip_npz, clip_selector=0)
        source_info = {
            "mode": "file",
            "preset": None,
            "label": f"Video-to-Duck ({path.name})",
            "input_type": "video",
            "input_path": str(path.resolve()),
            "clip_npz": str(clip_npz),
            "bvh_path": meta.get("bvh_path"),
            "source_meta": meta,
        }
        return clip, source_info

    raise Video2DuckError(
        f"Unsupported input format '{suffix or '<no extension>'}' for '{path.name}'. "
        "Supported formats: .npz, .bvh, or video (.mp4, .mov, .avi, .mkv, .webm), or use --preset dance|tennis."
    )


def validate_clip_trajectory(clip: MotionClipTrajectory) -> dict[str, Any]:
    """Validate array shapes and finiteness of a retargeted Microduck clip."""
    n = clip.num_frames
    if n < 2:
        raise Video2DuckError(f"Clip '{clip.clip_id}' has only {n} frame(s); at least 2 frames are required.")

    checks = [
        ("qpos", clip.qpos, (n, 21)),
        ("qvel_j", clip.qvel_j, (n, 14)),
        ("grav_ref", clip.grav_ref, (n, 3)),
        ("foot_z_ref", clip.foot_z_ref, (n, 2)),
        ("root_vel_local", clip.root_vel_local, (n, 3)),
    ]
    for name, arr, expected in checks:
        if tuple(arr.shape) != expected:
            raise Video2DuckError(f"Clip '{clip.clip_id}' array '{name}' has shape {tuple(arr.shape)}, expected {expected}.")
        if not bool(np.all(np.isfinite(arr))):
            raise Video2DuckError(f"Clip '{clip.clip_id}' array '{name}' contains NaN or Inf values.")

    q_joints = clip.qpos[:, 7:21]
    head_ptp_deg = float(np.degrees(np.max(np.ptp(q_joints[:, 5:9], axis=0))))
    leg_joints = np.concatenate([q_joints[:, 0:5], q_joints[:, 9:14]], axis=1)
    leg_ptp_deg = float(np.degrees(np.max(np.ptp(leg_joints, axis=0))))

    return {
        "clip_id": clip.clip_id,
        "category": clip.category,
        "num_frames": n,
        "duration_s": round(clip.duration_s, 2),
        "control_hz": int(round(1.0 / CONTROL_DT_S)),
        "qpos_shape": list(clip.qpos.shape),
        "head_ptp_deg": round(head_ptp_deg, 1),
        "leg_ptp_deg": round(leg_ptp_deg, 1),
        "finite": True,
    }


def inspect_onnx_contract(onnx_path: Path, clip: MotionClipTrajectory | None = None) -> tuple[UniversalDuckMotionPlayer, dict[str, Any]]:
    """Load UniversalDuckMotionPlayer and validate ONNX tensor/metadata contract."""
    if not onnx_path.is_file():
        raise Video2DuckError(
            f"Universal DuckMotion ONNX model not found: '{onnx_path}'. "
            f"Default model expected at '{DEFAULT_UNIVERSAL_V3_ONNX}'."
        )
    try:
        player = UniversalDuckMotionPlayer(onnx_path)
    except Exception as exc:
        raise Video2DuckError(f"Failed to load ONNX policy '{onnx_path}': {exc}") from exc

    dry_step_ok = False
    if clip is not None:
        player.start(clip, start_frame=0)
        obs = player.build_obs(
            gyro=np.zeros(3, dtype=np.float32),
            grav=np.array([0.0, 0.0, -1.0], dtype=np.float32),
            qpos=clip.qpos[0, 7:21],
            prev_qvel=np.zeros(14, dtype=np.float32),
        )
        if obs.shape != (player.obs_dim,) or not bool(np.all(np.isfinite(obs))):
            raise Video2DuckError(f"ONNX observation contract mismatch: got shape {obs.shape}, expected ({player.obs_dim},).")
        _, tgt, act = player.step(
            gyro=np.zeros(3, dtype=np.float32),
            grav=np.array([0.0, 0.0, -1.0], dtype=np.float32),
            qpos=clip.qpos[0, 7:21],
            prev_qvel=np.zeros(14, dtype=np.float32),
        )
        if tgt.shape != (player.action_dim,) or not bool(np.all(np.isfinite(tgt)) and np.all(np.isfinite(act))):
            raise Video2DuckError("ONNX policy dry-step produced non-finite or malformed actions.")
        dry_step_ok = True

    contract = {
        "path": str(onnx_path.resolve()),
        "name": onnx_path.name,
        "size_mib": round(onnx_path.stat().st_size / (1024.0 * 1024.0), 2),
        "schema": player.schema,
        "obs_dim": int(player.obs_dim),
        "action_dim": int(player.action_dim),
        "action_scale": float(player.action_scale),
        "lookahead_steps": [int(x) for x in player.lookahead_steps],
        "far_horizon_step": int(player.far_horizon_step) if player.far_horizon_step is not None else None,
        "dual_horizon": bool(player.is_dual_horizon),
        "has_mouth": bool(player.has_mouth),
        "contract_verified": dry_step_ok,
    }
    return player, contract


def evaluate_clip_mujoco(
    player: UniversalDuckMotionPlayer,
    clip: MotionClipTrajectory,
    *,
    max_frames: int | None = None,
) -> dict[str, Any]:
    """Run closed-loop 50 Hz BAM M6 MuJoCo evaluation and return structured telemetry."""
    if max_frames is not None and max_frames < 1:
        raise Video2DuckError("--max-frames must be a positive integer (>= 1).")

    try:
        from microduck_brain.sim.exact_bam_plant import ExactBamPlant
    except (ImportError, ModuleNotFoundError) as exc:
        raise Video2DuckError(
            f"MuJoCo physics simulation is unavailable ({exc}). "
            "Install simulation dependencies with `pip install -e '.[sim]'` or pass `--dry-run`."
        ) from exc

    t0 = time.perf_counter()
    plant = ExactBamPlant()

    q0 = clip.qpos[0].astype(np.float64).copy()
    q0[0:2] = 0.0
    q0[2] = float(np.clip(q0[2], 0.115, 0.17))
    plant.reset_stand(qpos=q0)

    player.start(clip, start_frame=0)
    prev_qvel = np.zeros(14, dtype=np.float32)

    total_possible = clip.num_frames - 1
    frames_target = min(total_possible, int(max_frames)) if max_frames is not None else total_possible

    fell = False
    fall_frame: int | None = None
    per_frame_rmse_deg: list[float] = []
    head_rmse_deg: list[float] = []
    leg_rmse_deg: list[float] = []
    grav_errs: list[float] = []
    min_trunk_z = float(plant.data.qpos[2])
    max_foot_lift_mm = 0.0

    for k in range(frames_target):
        gyro = plant.data.sensordata[plant.gyro_adr : plant.gyro_adr + 3].astype(np.float32)
        grav = plant.projected_gravity().astype(np.float32)
        if grav[2] > -0.35:
            fell = True
            fall_frame = k
            break

        q_curr = plant.data.qpos[plant.qadr].astype(np.float32)
        done, tgt, _ = player.step(gyro, grav, q_curr, prev_qvel)
        prev_qvel = plant.data.qvel[plant.dadr].astype(np.float32).copy()

        if player.has_mouth and tgt.shape[0] == 15:
            tgt14 = np.concatenate([tgt[:9], tgt[10:15]])
        else:
            tgt14 = tgt[:14]

        plant.step_control(tgt14)

        ref_idx = min(k + 1, clip.num_frames - 1)
        q_now = plant.data.qpos[plant.qadr].astype(np.float32)
        q_ref = clip.qpos[ref_idx, 7:21]
        diff = q_now - q_ref

        joint_err = float(np.degrees(np.sqrt(np.mean(diff ** 2))))
        head_err = float(np.degrees(np.sqrt(np.mean(diff[5:9] ** 2))))
        leg_diff = np.concatenate([diff[0:5], diff[9:14]])
        leg_err = float(np.degrees(np.sqrt(np.mean(leg_diff ** 2))))

        grav_now = plant.projected_gravity().astype(np.float32)
        g_err = float(np.linalg.norm(grav_now - clip.grav_ref[ref_idx]))

        per_frame_rmse_deg.append(round(joint_err, 2))
        head_rmse_deg.append(head_err)
        leg_rmse_deg.append(leg_err)
        grav_errs.append(g_err)

        min_trunk_z = min(min_trunk_z, float(plant.data.qpos[2]))
        if len(plant.foot_sites) > 0:
            fz_mm = max(float(plant.data.site_xpos[sid][2]) for sid in plant.foot_sites) * 1000.0
            max_foot_lift_mm = max(max_foot_lift_mm, fz_mm)

        if done:
            break

    wall_s = time.perf_counter() - t0
    frames_evaluated = len(per_frame_rmse_deg)
    completion = frames_evaluated / max(1, frames_target)
    completed = (not fell) and completion >= 0.98
    duration_eval_s = frames_evaluated * CONTROL_DT_S

    if per_frame_rmse_deg:
        arr = np.asarray(per_frame_rmse_deg, dtype=np.float64)
        mean_rmse = float(np.mean(arr))
        peak_rmse = float(np.max(arr))
        p95_rmse = float(np.percentile(arr, 95))
        peak_frame = int(np.argmax(arr))
        mean_head = float(np.mean(head_rmse_deg))
        mean_leg = float(np.mean(leg_rmse_deg))
        mean_grav = float(np.mean(grav_errs))
    else:
        mean_rmse = peak_rmse = p95_rmse = mean_head = mean_leg = 0.0
        peak_frame = 0
        mean_grav = 0.0

    return {
        "physics_engine": "MuJoCo ExactBamPlant (50 Hz XL330 BAM M6)",
        "status": "PASS" if completed else ("FALL" if fell else "INCOMPLETE"),
        "completed": completed,
        "fell": fell,
        "fall_frame": fall_frame,
        "frames_evaluated": frames_evaluated,
        "frames_target": frames_target,
        "completion_pct": round(completion * 100.0, 2),
        "duration_evaluated_s": round(duration_eval_s, 2),
        "mean_joint_rmse_deg": round(mean_rmse, 2),
        "peak_joint_rmse_deg": round(peak_rmse, 2),
        "peak_rmse_frame": peak_frame,
        "p95_joint_rmse_deg": round(p95_rmse, 2),
        "mean_head_rmse_deg": round(mean_head, 2),
        "mean_leg_rmse_deg": round(mean_leg, 2),
        "mean_grav_err": round(mean_grav, 4),
        "min_trunk_z_m": round(min_trunk_z, 4),
        "max_foot_lift_mm": round(max_foot_lift_mm, 1),
        "wall_time_s": round(wall_s, 3),
        "realtime_factor": round(duration_eval_s / max(wall_s, 1e-6), 2),
        "per_frame_rmse_deg": per_frame_rmse_deg,
    }


def _build_replay_snippet(report: dict[str, Any]) -> str:
    source = report["source"]
    onnx_name = report["onnx_contract"]["path"]
    clip_ref = source.get("clip_npz") or source.get("input_path") or "data/video2duck/musepose_dance_microduck_clip.npz"

    # Prefer repo-relative path when inside ROOT for cleaner copy-paste portability
    def _rel(p: str) -> str:
        try:
            return str(Path(p).resolve().relative_to(ROOT).as_posix())
        except Exception:
            return p

    clip_str = _rel(clip_ref)
    onnx_str = _rel(onnx_name)
    if source.get("input_type") == "bvh" and not source.get("clip_npz"):
        load_line = f'clip = UniversalDuckMotionPlayer.retarget_bvh_zero_shot("{clip_str}")'
    else:
        load_line = f'clip = MotionBankIndex("{clip_str}").get_clip(0)'

    return (
        "import numpy as np\n"
        "from microduck_brain.sim.exact_bam_plant import ExactBamPlant\n"
        "from microduck_brain.universal_duckmotion_player import MotionBankIndex, UniversalDuckMotionPlayer\n\n"
        f'player = UniversalDuckMotionPlayer("{onnx_str}")\n'
        f"{load_line}\n"
        "plant = ExactBamPlant()\n"
        "q0 = clip.qpos[0].copy()\n"
        "q0[0:2] = 0.0\n"
        "q0[2] = float(np.clip(q0[2], 0.115, 0.17))\n"
        "plant.reset_stand(qpos=q0)\n"
        "player.start(clip)\n\n"
        "prev_qvel = np.zeros(14, dtype=np.float32)\n"
        "for k in range(clip.num_frames - 1):\n"
        "    gyro = plant.data.sensordata[plant.gyro_adr : plant.gyro_adr + 3].astype(np.float32)\n"
        "    grav = plant.projected_gravity().astype(np.float32)\n"
        "    q_curr = plant.data.qpos[plant.qadr].astype(np.float32)\n"
        "    done, target_q, _ = player.step(gyro, grav, q_curr, prev_qvel)\n"
        "    prev_qvel = plant.data.qvel[plant.dadr].astype(np.float32).copy()\n"
        "    plant.step_control(target_q[:14])\n"
        "    if done:\n"
        "        break\n"
    )


def _render_rmse_svg(series: Sequence[float], mean_rmse: float, peak_rmse: float, peak_frame: int) -> str:
    """Render a clean dark-themed inline SVG per-frame Joint Tracking RMSE chart."""
    w, h = 880, 270
    pad_l, pad_r, pad_t, pad_b = 58, 26, 26, 40
    plot_w = w - pad_l - pad_r
    plot_h = h - pad_t - pad_b

    if not series:
        return (
            f'<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" role="img" '
            'aria-label="Joint Tracking RMSE chart placeholder" xmlns="http://www.w3.org/2000/svg">'
            f'<rect x="0" y="0" width="{w}" height="{h}" rx="12" fill="#0f172a" stroke="#1e293b"/>'
            f'<text x="{w // 2}" y="{h // 2}" fill="#94a3b8" font-size="14" text-anchor="middle" '
            'font-family="ui-monospace, SFMono-Regular, Menlo, monospace">'
            "No physics rollout frames recorded (dry-run mode)"
            "</text></svg>"
        )

    n = len(series)
    y_max = max(10.0, float(np.ceil(max(peak_rmse, mean_rmse, 1.0) / 5.0) * 5.0))

    def _x(idx: int) -> float:
        if n == 1:
            return pad_l + plot_w * 0.5
        return pad_l + (idx / (n - 1)) * plot_w

    def _y(val: float) -> float:
        clamped = max(0.0, min(y_max, float(val)))
        return pad_t + plot_h * (1.0 - clamped / y_max)

    # Downsample SVG points gently if clip is very long (> 600 frames) while preserving peak
    step = max(1, n // 450)
    indices = list(range(0, n, step))
    if (n - 1) not in indices:
        indices.append(n - 1)
    if 0 <= peak_frame < n and peak_frame not in indices:
        indices.append(peak_frame)
        indices.sort()

    pts = [f"{_x(i):.1f},{_y(series[i]):.1f}" for i in indices]
    polyline_pts = " ".join(pts)
    area_pts = f"{_x(indices[0]):.1f},{pad_t + plot_h:.1f} {polyline_pts} {_x(indices[-1]):.1f},{pad_t + plot_h:.1f}"

    # Grid lines & labels
    y_ticks = [0.0, y_max * 0.25, y_max * 0.5, y_max * 0.75, y_max]
    grid_parts: list[str] = []
    for tick in y_ticks:
        yy = _y(tick)
        grid_parts.append(
            f'<line x1="{pad_l}" y1="{yy:.1f}" x2="{w - pad_r}" y2="{yy:.1f}" '
            'stroke="#1e293b" stroke-width="1"/>'
        )
        grid_parts.append(
            f'<text x="{pad_l - 10}" y="{yy + 4:.1f}" fill="#94a3b8" font-size="11" '
            f'text-anchor="end" font-family="ui-monospace, monospace">{tick:.0f}°</text>'
        )

    # X axis ticks (5 evenly spaced)
    x_tick_count = min(5, max(2, n))
    for i in range(x_tick_count):
        fi = int(round(i * (n - 1) / max(1, x_tick_count - 1)))
        xx = _x(fi)
        t_s = fi * CONTROL_DT_S
        grid_parts.append(
            f'<text x="{xx:.1f}" y="{h - 14}" fill="#94a3b8" font-size="11" '
            f'text-anchor="middle" font-family="ui-monospace, monospace">f{fi} ({t_s:.1f}s)</text>'
        )

    mean_y = _y(mean_rmse)
    pk_x = _x(peak_frame)
    pk_y = _y(peak_rmse)
    pk_anchor = "end" if pk_x > (w - pad_r - 130) else "start"
    pk_dx = -10 if pk_anchor == "end" else 10

    return f"""<svg viewBox="0 0 {w} {h}" width="100%" height="{h}" role="img" aria-label="Per-frame Joint Tracking RMSE (deg)" xmlns="http://www.w3.org/2000/svg">
  <defs>
    <linearGradient id="rmseGrad" x1="0" y1="0" x2="0" y2="1">
      <stop offset="0%" stop-color="#38bdf8" stop-opacity="0.38"/>
      <stop offset="100%" stop-color="#38bdf8" stop-opacity="0.02"/>
    </linearGradient>
  </defs>
  <rect x="0" y="0" width="{w}" height="{h}" rx="12" fill="#0f172a" stroke="#1e293b"/>
  {"".join(grid_parts)}
  <polygon points="{area_pts}" fill="url(#rmseGrad)"/>
  <line x1="{pad_l}" y1="{mean_y:.1f}" x2="{w - pad_r}" y2="{mean_y:.1f}" stroke="#34d399" stroke-width="1.5" stroke-dasharray="6,4"/>
  <text x="{w - pad_r - 4}" y="{max(pad_t + 12, mean_y - 6):.1f}" fill="#34d399" font-size="11" text-anchor="end" font-family="ui-monospace, monospace">mean {mean_rmse:.2f}°</text>
  <polyline points="{polyline_pts}" fill="none" stroke="#38bdf8" stroke-width="2.2" stroke-linejoin="round" stroke-linecap="round"/>
  <circle cx="{pk_x:.1f}" cy="{pk_y:.1f}" r="4.5" fill="#fb7185" stroke="#0f172a" stroke-width="1.5"/>
  <text x="{pk_x + pk_dx:.1f}" y="{max(pad_t + 14, pk_y - 8):.1f}" fill="#fda4af" font-size="11" text-anchor="{pk_anchor}" font-family="ui-monospace, monospace">peak {peak_rmse:.2f}° @ f{peak_frame}</text>
</svg>"""


def render_html_report(report: dict[str, Any]) -> str:
    """Build a self-contained dark-themed HTML telemetry report with inline SVG chart."""
    source = report["source"]
    contract = report["onnx_contract"]
    clip_meta = report.get("clip") or {}
    rollout = report.get("rollout")
    dry_run = bool(report.get("dry_run"))

    title = html.escape(str(source.get("label") or clip_meta.get("clip_id") or "Microduck Video-to-Duck"))
    clip_id = html.escape(str(clip_meta.get("clip_id", "n/a")))
    onnx_name = html.escape(str(contract.get("name", "unknown.onnx")))

    if dry_run or rollout is None:
        badge_cls = "badge-info"
        badge_text = "DRY-RUN VALIDATED"
        comp_str = "Dry-Run"
        comp_sub = f"{clip_meta.get('num_frames', 'n/a')} clip frames validated"
        fall_str = "Skipped"
        fall_sub = "Physics not executed (--dry-run)"
        mean_str = "—"
        peak_str = "—"
        head_leg_str = "—"
        rt_str = "—"
        svg_chart = _render_rmse_svg([], 0.0, 0.0, 0)
    else:
        fell = bool(rollout["fell"])
        completed = bool(rollout["completed"])
        badge_cls = "badge-pass" if completed else "badge-fail"
        badge_text = "PASS · 0 FALLS" if completed else (f"FALL @ FRAME {rollout['fall_frame']}" if fell else "INCOMPLETE")
        comp_str = f"{rollout['completion_pct']:.1f}%"
        comp_sub = f"{rollout['frames_evaluated']} / {rollout['frames_target']} ticks ({rollout['duration_evaluated_s']:.2f}s)"
        fall_str = "0 Falls (Upright)" if not fell else f"Fell @ f{rollout['fall_frame']}"
        fall_sub = f"Min trunk z: {rollout['min_trunk_z_m']:.3f} m"
        mean_str = f"{rollout['mean_joint_rmse_deg']:.2f}°"
        peak_str = f"{rollout['peak_joint_rmse_deg']:.2f}°"
        head_leg_str = f"{rollout['mean_head_rmse_deg']:.2f}° / {rollout['mean_leg_rmse_deg']:.2f}°"
        rt_str = f"{rollout['realtime_factor']:.1f}x RT"
        svg_chart = _render_rmse_svg(
            rollout["per_frame_rmse_deg"],
            float(rollout["mean_joint_rmse_deg"]),
            float(rollout["peak_joint_rmse_deg"]),
            int(rollout["peak_rmse_frame"]),
        )

    snippet = html.escape(_build_replay_snippet(report))

    def _kv_rows(items: list[tuple[str, Any]]) -> str:
        out: list[str] = []
        for k, v in items:
            out.append(
                f"<tr><th>{html.escape(k)}</th><td><code>{html.escape(str(v))}</code></td></tr>"
            )
        return "\n".join(out)

    clip_rows = _kv_rows([
        ("Clip ID", clip_meta.get("clip_id", "n/a")),
        ("Category", clip_meta.get("category", "n/a")),
        ("Input Type", source.get("input_type", "n/a")),
        ("Preset", source.get("preset") or "custom"),
        ("Total Frames (50 Hz)", clip_meta.get("num_frames", "n/a")),
        ("Clip Duration", f"{clip_meta.get('duration_s', 'n/a')} s"),
        ("Head Peak-to-Peak", f"{clip_meta.get('head_ptp_deg', 'n/a')}°"),
        ("Leg Peak-to-Peak", f"{clip_meta.get('leg_ptp_deg', 'n/a')}°"),
        ("Source Path", source.get("input_path", "n/a")),
    ])

    onnx_rows = _kv_rows([
        ("Model File", contract.get("name", "n/a")),
        ("Model Size", f"{contract.get('size_mib', 'n/a')} MiB"),
        ("Schema", contract.get("schema", "n/a")),
        ("Obs -> Action", f"{contract.get('obs_dim')}D -> {contract.get('action_dim')}D"),
        ("Lookahead Steps", contract.get("lookahead_steps")),
        ("Far Horizon Step", contract.get("far_horizon_step")),
        ("Dual Horizon", contract.get("dual_horizon")),
        ("Action Scale", contract.get("action_scale")),
        ("Contract Verified", contract.get("contract_verified")),
    ])

    return f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="utf-8"/>
  <meta name="viewport" content="width=device-width, initial-scale=1"/>
  <title>Microduck Video-to-Duck Telemetry · {title}</title>
  <style>
    :root {{
      --bg: #0b1120;
      --card: #111827;
      --border: #1e293b;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --cyan: #38bdf8;
      --emerald: #34d399;
      --rose: #fb7185;
      --amber: #fbbf24;
    }}
    * {{ box-sizing: border-box; }}
    body {{
      margin: 0;
      padding: 28px 20px 56px;
      background: radial-gradient(circle at top right, #172554 0%, var(--bg) 42%);
      color: var(--text);
      font-family: -apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, Inter, sans-serif;
      line-height: 1.5;
    }}
    .wrap {{ max-width: 980px; margin: 0 auto; }}
    .hero {{
      display: flex;
      flex-wrap: wrap;
      justify-content: space-between;
      align-items: center;
      gap: 14px;
      padding: 22px 24px;
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 16px;
      margin-bottom: 18px;
    }}
    .hero h1 {{ margin: 0 0 4px; font-size: 1.45rem; letter-spacing: -0.02em; }}
    .hero .sub {{ color: var(--muted); font-size: 0.9rem; }}
    .badge {{
      display: inline-flex;
      align-items: center;
      padding: 7px 14px;
      border-radius: 999px;
      font-weight: 700;
      font-size: 0.82rem;
      letter-spacing: 0.04em;
    }}
    .badge-pass {{ background: rgba(52, 211, 153, 0.14); color: var(--emerald); border: 1px solid rgba(52, 211, 153, 0.35); }}
    .badge-fail {{ background: rgba(251, 113, 133, 0.14); color: var(--rose); border: 1px solid rgba(251, 113, 133, 0.35); }}
    .badge-info {{ background: rgba(56, 189, 248, 0.14); color: var(--cyan); border: 1px solid rgba(56, 189, 248, 0.35); }}
    .kpi-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(150px, 1fr));
      gap: 12px;
      margin-bottom: 18px;
    }}
    .kpi {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 14px;
      padding: 14px 16px;
    }}
    .kpi .label {{ color: var(--muted); font-size: 0.78rem; text-transform: uppercase; letter-spacing: 0.05em; }}
    .kpi .val {{ font-size: 1.38rem; font-weight: 700; margin-top: 4px; color: #f8fafc; }}
    .kpi .hint {{ color: var(--muted); font-size: 0.78rem; margin-top: 2px; }}
    .card {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: 16px;
      padding: 18px 20px;
      margin-bottom: 18px;
    }}
    .card h2 {{
      margin: 0 0 12px;
      font-size: 1.02rem;
      color: #f8fafc;
      display: flex;
      justify-content: space-between;
      align-items: center;
    }}
    .two-col {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(320px, 1fr));
      gap: 18px;
      margin-bottom: 18px;
    }}
    table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; }}
    th, td {{ padding: 7px 6px; border-bottom: 1px solid var(--border); text-align: left; vertical-align: top; }}
    th {{ color: var(--muted); font-weight: 500; width: 42%; }}
    td code {{ color: #cbd5e1; word-break: break-all; font-family: ui-monospace, SFMono-Regular, Menlo, monospace; font-size: 0.82rem; }}
    pre {{
      margin: 0;
      padding: 16px;
      background: #020617;
      border: 1px solid var(--border);
      border-radius: 12px;
      overflow-x: auto;
      font-size: 0.82rem;
      color: #e2e8f0;
      font-family: ui-monospace, SFMono-Regular, Menlo, Consolas, monospace;
    }}
    .copy-btn {{
      background: #1e293b;
      color: var(--cyan);
      border: 1px solid #334155;
      border-radius: 8px;
      padding: 5px 12px;
      font-size: 0.78rem;
      font-weight: 600;
      cursor: pointer;
    }}
    .copy-btn:hover {{ background: #334155; }}
    .footer {{ color: var(--muted); font-size: 0.78rem; text-align: center; margin-top: 8px; }}
  </style>
</head>
<body>
  <div class="wrap">
    <section class="hero">
      <div>
        <h1>Microduck Video-to-Duck Telemetry</h1>
        <div class="sub">{title} · Clip <code>{clip_id}</code> · Policy <code>{onnx_name}</code></div>
      </div>
      <span class="badge {badge_cls}">{badge_text}</span>
    </section>

    <section class="kpi-grid">
      <div class="kpi">
        <div class="label">Completion</div>
        <div class="val">{comp_str}</div>
        <div class="hint">{html.escape(comp_sub)}</div>
      </div>
      <div class="kpi">
        <div class="label">Fall Status</div>
        <div class="val">{html.escape(fall_str)}</div>
        <div class="hint">{html.escape(fall_sub)}</div>
      </div>
      <div class="kpi">
        <div class="label">Mean Joint RMSE</div>
        <div class="val">{mean_str}</div>
        <div class="hint">14-DOF BAM M6 tracking</div>
      </div>
      <div class="kpi">
        <div class="label">Peak Joint RMSE</div>
        <div class="val">{peak_str}</div>
        <div class="hint">Max single-frame deviation</div>
      </div>
      <div class="kpi">
        <div class="label">Head / Leg RMSE</div>
        <div class="val">{head_leg_str}</div>
        <div class="hint">4-DOF head / 10-DOF legs</div>
      </div>
      <div class="kpi">
        <div class="label">Rollout Speed</div>
        <div class="val">{rt_str}</div>
        <div class="hint">50 Hz MuJoCo CPU</div>
      </div>
    </section>

    <section class="card">
      <h2>Per-Frame Joint Tracking RMSE (14-DOF, Degrees)</h2>
      {svg_chart}
    </section>

    <section class="two-col">
      <div class="card" style="margin-bottom:0">
        <h2>Clip &amp; Source Metadata</h2>
        <table>{clip_rows}</table>
      </div>
      <div class="card" style="margin-bottom:0">
        <h2>Universal DuckMotion ONNX Contract</h2>
        <table>{onnx_rows}</table>
      </div>
    </section>

    <section class="card">
      <h2>
        <span>Python Replay Snippet</span>
        <button class="copy-btn" type="button" onclick="copySnippet(this)">Copy Snippet</button>
      </h2>
      <pre><code id="replay-snippet">{snippet}</code></pre>
    </section>

    <div class="footer">Generated by <code>microduck-video2duck</code> · Universal DuckMotion 50 Hz BAM M6 MuJoCo Evaluator</div>
  </div>
  <script>
    function copySnippet(btn) {{
      const txt = document.getElementById("replay-snippet").innerText;
      if (navigator.clipboard && navigator.clipboard.writeText) {{
        navigator.clipboard.writeText(txt).then(function () {{
          btn.textContent = "Copied!";
          setTimeout(function () {{ btn.textContent = "Copy Snippet"; }}, 1800);
        }});
      }}
    }}
  </script>
</body>
</html>
"""


def run_video2duck(
    *,
    preset: str | None = None,
    input_path: Path | None = None,
    onnx_path: Path = DEFAULT_UNIVERSAL_V3_ONNX,
    clip_selector: str | int = 0,
    max_frames: int | None = None,
    max_duration_s: float = 9.0,
    start_s: float = 0.0,
    output_dir: Path | None = None,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Programmatic entrypoint for `microduck-video2duck`."""
    clip, source_info = load_input_clip(
        preset=preset,
        input_path=input_path,
        clip_selector=clip_selector,
        max_duration_s=max_duration_s,
        start_s=start_s,
        work_dir=output_dir,
        dry_run=dry_run,
    )

    clip_meta = validate_clip_trajectory(clip) if clip is not None else None
    player, onnx_contract = inspect_onnx_contract(Path(onnx_path), clip=clip)

    rollout: dict[str, Any] | None = None
    if not dry_run:
        assert clip is not None
        rollout = evaluate_clip_mujoco(player, clip, max_frames=max_frames)

    report: dict[str, Any] = {
        "schema": "microduck-video2duck-report-v1",
        "dry_run": bool(dry_run),
        "source": source_info,
        "clip": clip_meta,
        "onnx_contract": onnx_contract,
        "rollout": rollout,
        "artifacts": None,
    }

    if output_dir is not None:
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        json_path = out_dir / "report.json"
        html_path = out_dir / "report.html"
        report["artifacts"] = {
            "output_dir": str(out_dir.resolve()),
            "report_json": str(json_path.resolve()),
            "report_html": str(html_path.resolve()),
        }
        json_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        html_path.write_text(render_html_report(report), encoding="utf-8")

    return report


def _format_human_summary(report: dict[str, Any]) -> str:
    source = report["source"]
    contract = report["onnx_contract"]
    clip_meta = report.get("clip") or {}
    rollout = report.get("rollout")

    lines = [
        "=== Microduck Video-to-Duck ===",
        f"Source   : {source['label']} ({source['input_type']})",
        f"ONNX     : {contract['name']} ({contract['obs_dim']}D -> {contract['action_dim']}D, {contract['size_mib']} MiB, {contract['schema']})",
    ]
    if clip_meta:
        lines.append(
            f"Clip     : {clip_meta['clip_id']} | {clip_meta['num_frames']} frames ({clip_meta['duration_s']}s @ 50 Hz) | "
            f"head PTP {clip_meta['head_ptp_deg']} deg / leg PTP {clip_meta['leg_ptp_deg']} deg"
        )
    if report["dry_run"] or rollout is None:
        lines.append("Mode     : DRY-RUN (inputs, clip shapes, and ONNX contract validated; MuJoCo physics skipped)")
    else:
        lines.extend([
            f"Status   : {rollout['status']} | Completion: {rollout['completion_pct']:.1f}% ({rollout['frames_evaluated']}/{rollout['frames_target']} ticks) | Fell: {rollout['fell']}",
            f"RMSE     : mean {rollout['mean_joint_rmse_deg']:.2f} deg | peak {rollout['peak_joint_rmse_deg']:.2f} deg (f{rollout['peak_rmse_frame']}) | p95 {rollout['p95_joint_rmse_deg']:.2f} deg",
            f"Sub-RMSE : head {rollout['mean_head_rmse_deg']:.2f} deg | legs {rollout['mean_leg_rmse_deg']:.2f} deg | grav_err {rollout['mean_grav_err']:.4f}",
            f"Physics  : {rollout['physics_engine']} | {rollout['realtime_factor']:.1f}x RT ({rollout['wall_time_s']:.2f}s)",
        ])
    if report.get("artifacts"):
        art = report["artifacts"]
        lines.append(f"Reports  : {art['report_json']}")
        lines.append(f"HTML     : {art['report_html']}")
    return "\n".join(lines)


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="microduck-video2duck",
        description=(
            "Translate & evaluate human videos (.mp4), BVH mocap (.bvh), or retargeted Microduck clips (.npz) "
            "zero-shot on Universal DuckMotion v3 (50 Hz BAM M6 MuJoCo physics) with HTML + JSON telemetry."
        ),
    )
    parser.add_argument(
        "input_path",
        nargs="?",
        type=Path,
        default=None,
        help="Path to a retargeted .npz clip, .bvh mocap file, or human video (.mp4).",
    )
    parser.add_argument(
        "--preset",
        choices=sorted(PRESETS.keys()),
        default=None,
        help="Run immediately on a bundled Video-to-Duck preset clip (dance or tennis) with zero downloads.",
    )
    parser.add_argument(
        "--onnx",
        type=Path,
        default=DEFAULT_UNIVERSAL_V3_ONNX,
        help=f"Universal DuckMotion ONNX model path (default: {DEFAULT_UNIVERSAL_V3_ONNX.name}).",
    )
    parser.add_argument(
        "--clip",
        default="0",
        help="Clip index or clip_id when input_path is a multi-clip .npz bank (default: 0).",
    )
    parser.add_argument(
        "--max-frames",
        type=int,
        default=None,
        help="Maximum 50 Hz rollout frames to evaluate (default: full clip).",
    )
    parser.add_argument(
        "--max-duration-s",
        type=float,
        default=9.0,
        help="Maximum seconds to extract when translating .mp4 or .bvh inputs (default: 9.0).",
    )
    parser.add_argument(
        "--start-s",
        type=float,
        default=0.0,
        help="Start offset in seconds when extracting .mp4 inputs (default: 0.0).",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=None,
        help="Directory to write report.json and self-contained dark-themed report.html.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Validate inputs, ONNX contract, and clip shapes without running MuJoCo physics.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="emit_json",
        help="Print structured telemetry JSON to stdout.",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        report = run_video2duck(
            preset=args.preset,
            input_path=args.input_path,
            onnx_path=args.onnx,
            clip_selector=args.clip,
            max_frames=args.max_frames,
            max_duration_s=args.max_duration_s,
            start_s=args.start_s,
            output_dir=args.output_dir,
            dry_run=args.dry_run,
        )
    except Video2DuckError as exc:
        print(f"[microduck-video2duck] ERROR: {exc}", file=sys.stderr)
        return 2

    if args.emit_json:
        print(json.dumps(report, indent=2))
    else:
        print(_format_human_summary(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
