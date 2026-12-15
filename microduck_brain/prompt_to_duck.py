"""Prompt-to-Duck: Natural-Language Multi-Skill Choreography Planner & Seamless Clip Stitcher.

Translates plain English requests like:
    "bow politely, dance salsa, perform spin karate, then sprint forward"
into a single continuous, dynamically smooth 50 Hz `MotionClipTrajectory` stitched from
strictly unseen / indexed mocap clips and executed closed-loop on `UniversalDuckMotionPlayer`
(`universal_duckmotion_v3_5k.onnx` or `universal_duckmotion_v4_mouth_v1.onnx`) with ZERO resets!
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from microduck_brain.universal_duckmotion_player import (
    DEFAULT_HELD_OUT_5K_BANK,
    MotionBankIndex,
    MotionClipTrajectory,
)

# Canonical synonym expansion for robust natural-language clause -> clip matching
INTENT_SYNONYMS: dict[str, tuple[str, ...]] = {
    "bow": ("bow", "polite", "courtesy", "greet", "respect", "curtsy"),
    "salsa": ("salsa", "latin"),
    "disco": ("disco", "groovy", "funk", "retro"),
    "dance": ("dance", "groove", "boogie", "party", "celebrate", "lushlife", "broadway"),
    "karate": ("karate", "kick", "martial", "kung", "spin", "fight", "kata", "punch"),
    "run": ("run", "sprint", "dash", "jog", "fast", "charge"),
    "walk": ("walk", "stroll", "march", "patrol", "step"),
    "wave": ("wave", "bye", "hello", "hi", "farewell", "cheer", "raise"),
    "obstacles": ("obstacle", "hop", "dodge", "parkour", "jump", "hurdle"),
    "recovery": ("recover", "recovery", "stumble", "getup", "fallandgetup", "balance"),
    "aiming": ("aim", "scout", "look", "inspect", "point"),
    "tennis": ("tennis", "swing", "racket", "serve", "forehand"),
    "guide": ("guide", "direct", "beckon", "lead", "show"),
}


@dataclass(frozen=True)
class PlannedSegment:
    clause: str
    clip_id: str
    category: str
    score: float
    start_frame: int
    end_frame: int


@dataclass
class ChoreographyPlan:
    prompt: str
    segments: list[PlannedSegment]
    trajectory: MotionClipTrajectory


def split_prompt_clauses(prompt: str) -> list[str]:
    """Split a natural-language choreography request into ordered action clauses."""
    raw = re.split(r"\s*(?:,|;|->|\bthen\b|\band then\b|\bafter that\b|\bfollowed by\b|\band\b)\s*", prompt.strip(), flags=re.I)
    clauses = [c.strip(" .!?") for c in raw if c.strip(" .!?")]
    return clauses or [prompt.strip()]


def _tokenize(text: str) -> set[str]:
    return {t for t in re.split(r"[^a-z0-9]+", text.lower()) if len(t) >= 2}


def match_clause_to_clip(
    clause: str,
    bank: MotionBankIndex,
    *,
    used_ids: set[str] | None = None,
    prefer_dynamic_suffix: bool = True,
) -> tuple[str, str, float]:
    """Rank clips in `bank` against a natural-language clause and return (clip_id, category, score)."""
    tokens = _tokenize(clause)
    expanded = set(tokens)
    for canon, syns in INTENT_SYNONYMS.items():
        if tokens.intersection(syns) or canon in tokens:
            expanded.add(canon)
            expanded.update(syns)

    best_score = -1e9
    best_cid = bank.clip_ids[0]
    best_cat = bank.categories[0]
    used = used_ids or set()

    # Penalize gloomy/low-energy mood modifiers unless the user explicitly requested them!
    low_energy_mods = ("tired", "sad", "exhausted", "injured", "depressed", "elderly", "weak")
    for cid, cat in zip(bank.clip_ids, bank.categories):
        hay = _tokenize(f"{cid} {cat}")
        score = 0.0
        for t in tokens:
            if t in cid.lower():
                score += 6.0
            if t in cat.lower():
                score += 5.0
        overlap = expanded.intersection(hay)
        score += 2.5 * len(overlap)
        for mod in low_energy_mods:
            if mod in cid.lower() and mod not in tokens:
                score -= 3.5
        # Prefer mid-phrase dynamic clips over _p01 entry clips when available
        if prefer_dynamic_suffix and any(s in cid for s in ("_p2", "_p10", "_p14", "_p19", "_p28", "_p05")):
            score += 0.35
        if cid in used:
            score -= 4.0
        if score > best_score:
            best_score = score
            best_cid = cid
            best_cat = cat

    return best_cid, best_cat, float(best_score)


def _quat_yaw(q: np.ndarray) -> float:
    w, x, y, z = float(q[0]), float(q[1]), float(q[2]), float(q[3])
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _quat_mul(q1: np.ndarray, q2: np.ndarray) -> np.ndarray:
    w1, x1, y1, z1 = q1[..., 0], q1[..., 1], q1[..., 2], q1[..., 3]
    w2, x2, y2, z2 = q2[..., 0], q2[..., 1], q2[..., 2], q2[..., 3]
    return np.stack([
        w1 * w2 - x1 * x2 - y1 * y2 - z1 * z2,
        w1 * x2 + x1 * w2 + y1 * z2 - z1 * y2,
        w1 * y2 - x1 * z2 + y1 * w2 + z1 * x2,
        w1 * z2 + x1 * y2 - y1 * x2 + z1 * w2,
    ], axis=-1)


def _slerp_quats(q0: np.ndarray, q1: np.ndarray, alphas: np.ndarray) -> np.ndarray:
    q0 = q0 / (np.linalg.norm(q0) + 1e-12)
    q1 = q1 / (np.linalg.norm(q1) + 1e-12)
    dot = float(np.dot(q0, q1))
    if dot < 0.0:
        q1 = -q1
        dot = -dot
    dot = min(1.0, max(-1.0, dot))
    out = np.empty((len(alphas), 4), dtype=np.float32)
    if dot > 0.9995:
        for i, a in enumerate(alphas):
            q = (1.0 - a) * q0 + a * q1
            out[i] = (q / (np.linalg.norm(q) + 1e-12)).astype(np.float32)
        return out
    theta = math.acos(dot)
    sin_t = math.sin(theta)
    for i, a in enumerate(alphas):
        w0 = math.sin((1.0 - a) * theta) / sin_t
        w1 = math.sin(a * theta) / sin_t
        out[i] = (w0 * q0 + w1 * q1).astype(np.float32)
    return out


def stitch_clips_smoothly(
    clips: Sequence[MotionClipTrajectory],
    *,
    max_frames_per_clip: int = 160,
    bridge_frames: int = 18,
    adaptive_bridge: bool = False,
    clip_id: str = "prompt2duck_medley",
) -> tuple[MotionClipTrajectory, list[tuple[int, int]]]:
    """Chain multiple clips into ONE continuous trajectory with yaw/XY alignment & cosine bridging."""
    assert len(clips) >= 1, "Need at least one clip to stitch"
    dt = 0.02

    qpos_chunks: list[np.ndarray] = []
    grav_chunks: list[np.ndarray] = []
    foot_chunks: list[np.ndarray] = []
    rvel_chunks: list[np.ndarray] = []
    spans: list[tuple[int, int]] = []

    cursor = 0
    cur_xy = np.zeros(2, dtype=np.float64)
    cur_yaw = 0.0

    for idx, clip in enumerate(clips):
        # Slice around peak motion energy (foot lift + yaw rate + joint speed) rather than always [0:T]!
        if clip.num_frames > max_frames_per_clip:
            foot_e = np.max(clip.foot_z_ref, axis=-1) * 18.0
            yaw_e = np.abs(clip.root_vel_local[:, 2]) * 0.6
            vel_e = np.linalg.norm(clip.qvel_j, axis=-1) * 0.15
            energy = foot_e + yaw_e + vel_e
            win = max_frames_per_clip
            csum = np.cumsum(np.insert(energy, 0, 0.0))
            win_scores = csum[win:] - csum[:-win]
            best_s = int(np.argmax(win_scores))
            sl = slice(best_s, best_s + win)
        else:
            sl = slice(0, clip.num_frames)
        qp = clip.qpos[sl].copy().astype(np.float64)
        gr = clip.grav_ref[sl].copy().astype(np.float32)
        fz = clip.foot_z_ref[sl].copy().astype(np.float32)
        rv = clip.root_vel_local[sl].copy().astype(np.float32)
        T = len(qp)

        # Align segment start XY & yaw seamlessly to previous segment's end pose
        y0 = _quat_yaw(qp[0, 3:7])
        dyaw = cur_yaw - y0
        cy, sy = math.cos(dyaw), math.sin(dyaw)
        rel_xy = qp[:, :2] - qp[0:1, :2]
        qp[:, 0] = cur_xy[0] + cy * rel_xy[:, 0] - sy * rel_xy[:, 1]
        qp[:, 1] = cur_xy[1] + sy * rel_xy[:, 0] + cy * rel_xy[:, 1]
        q_rot = np.array([math.cos(0.5 * dyaw), 0.0, 0.0, math.sin(0.5 * dyaw)], dtype=np.float64)
        qp[:, 3:7] = _quat_mul(np.broadcast_to(q_rot, (T, 4)), qp[:, 3:7])

        if idx > 0 and bridge_frames > 0:
            prev_qp = qpos_chunks[-1][-1]
            prev_gr = grav_chunks[-1][-1]
            prev_fz = foot_chunks[-1][-1]
            prev_rv = rvel_chunks[-1][-1]
            # Adapt bridge duration to actual joint distance so large pose changes shift weight naturally
            pose_delta = float(np.max(np.abs(qp[0, 7:21] - prev_qp[7:21])))
            n_bridge = (
                max(bridge_frames, min(36, int(round(bridge_frames + 14.0 * max(0.0, pose_delta - 0.35)))))
                if adaptive_bridge
                else bridge_frames
            )
            t_lin = np.linspace(0.0, 1.0, n_bridge + 2, dtype=np.float64)[1:-1]
            # C2 quintic minimum-jerk blend (zero velocity & zero acceleration at both ends)
            a = t_lin * t_lin * t_lin * (10.0 + t_lin * (-15.0 + 6.0 * t_lin))
            b_qp = np.empty((n_bridge, 21), dtype=np.float64)
            b_qp[:, :3] = (1.0 - a[:, None]) * prev_qp[:3] + a[:, None] * qp[0, :3]
            b_qp[:, 3:7] = _slerp_quats(prev_qp[3:7], qp[0, 3:7], a)
            b_qp[:, 7:21] = (1.0 - a[:, None]) * prev_qp[7:21] + a[:, None] * qp[0, 7:21]
            b_gr = ((1.0 - a[:, None]) * prev_gr + a[:, None] * gr[0]).astype(np.float32)
            b_gr /= np.linalg.norm(b_gr, axis=-1, keepdims=True) + 1e-8
            # Smoothly shift weight through balanced double-support when bridging lifted-foot poses
            b_fz = ((1.0 - a[:, None]) * prev_fz + a[:, None] * fz[0]).astype(np.float32)
            if float(np.max(b_fz)) > 0.025:
                mid_dip = (1.0 - 0.55 * np.sin(math.pi * t_lin)).astype(np.float32)
                b_fz = b_fz * mid_dip[:, None]
            # Carry smooth root velocity across the bridge rather than slamming to zero
            b_rv = ((1.0 - a[:, None]) * prev_rv + a[:, None] * rv[0]).astype(np.float32) * 0.75

            qpos_chunks.append(b_qp)
            grav_chunks.append(b_gr)
            foot_chunks.append(b_fz)
            rvel_chunks.append(b_rv)
            cursor += n_bridge

        seg_start = cursor
        qpos_chunks.append(qp)
        grav_chunks.append(gr)
        foot_chunks.append(fz)
        rvel_chunks.append(rv)
        cursor += T
        spans.append((seg_start, cursor))

        cur_xy = qp[-1, :2].copy()
        cur_yaw = _quat_yaw(qp[-1, 3:7])

    all_qpos = np.concatenate(qpos_chunks, axis=0).astype(np.float32)
    all_qvel_j = np.clip(np.gradient(all_qpos[:, 7:21].astype(np.float64), dt, axis=0), -12.0, 12.0).astype(np.float32)
    all_grav = np.concatenate(grav_chunks, axis=0).astype(np.float32)
    all_foot = np.concatenate(foot_chunks, axis=0).astype(np.float32)
    all_rvel = np.concatenate(rvel_chunks, axis=0).astype(np.float32)

    traj = MotionClipTrajectory(
        clip_id=clip_id,
        category="prompt_choreography",
        qpos=all_qpos,
        qvel_j=all_qvel_j,
        grav_ref=all_grav,
        foot_z_ref=all_foot,
        root_vel_local=all_rvel,
    )
    return traj, spans


def plan_choreography_from_prompt(
    prompt: str,
    bank: MotionBankIndex | Path | str = DEFAULT_HELD_OUT_5K_BANK,
    *,
    max_frames_per_clip: int = 160,
    bridge_frames: int = 18,
) -> ChoreographyPlan:
    """Plan & stitch a full continuous Microduck choreography from plain English!"""
    idx_bank = bank if isinstance(bank, MotionBankIndex) else MotionBankIndex(bank)
    clauses = split_prompt_clauses(prompt)
    used: set[str] = set()
    chosen_clips: list[MotionClipTrajectory] = []
    meta: list[tuple[str, str, str, float]] = []

    for clause in clauses:
        cid, cat, score = match_clause_to_clip(clause, idx_bank, used_ids=used)
        used.add(cid)
        chosen_clips.append(idx_bank.get_clip(cid))
        meta.append((clause, cid, cat, score))

    traj, spans = stitch_clips_smoothly(
        chosen_clips,
        max_frames_per_clip=max_frames_per_clip,
        bridge_frames=bridge_frames,
        clip_id="prompt2duck_plan",
    )
    segments = [
        PlannedSegment(clause=cl, clip_id=cid, category=cat, score=round(sc, 2), start_frame=s, end_frame=e)
        for (cl, cid, cat, sc), (s, e) in zip(meta, spans)
    ]
    return ChoreographyPlan(prompt=prompt, segments=segments, trajectory=traj)
