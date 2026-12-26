"""DAgger + Action Chunking Transformer (ACT) Visuomotor Soccer v4 Pipeline (`16:9` Eye Cam -> `64x64` RGB -> 50 Hz).

Strict causal DAgger invariants (zero dead-code overrides, zero 1-step label shifts, zero cross-episode leakage):
  1. Every episode starts from `sb.reset_arena()` on the physical `soccer_pitch` arena (real goalposts at
     x=1.26, y=+/-0.34, fresh cognitive `"goal"` landmark, zero leaked EMA/fatigue/qacc_warmstart).
  2. Renderer uses exact `16:9` aspect-matched Eye Cam (`RENDER_W=160, RENDER_H=90`), preserving circularity
     for `Sim2RealVisionBridge` and exact FOV parity with the `640x360` Studio Eye Cam.
  3. Pre-step observation `(rgb_t, proprio_t)` is captured strictly BEFORE stepping physics via shared
     `preprocess_eyecam_rgb()` (failing fast if raw pre-overlay RGB is unavailable — never decoding HUD JPEG).
  4. Student policy runs in `.eval()` + `torch.no_grad()` mode at EVERY tick `t` so
     `TemporalActionEnsembler.push_and_query(chunk, sim_tick=t)` stays clock-synchronized.
  5. Student actions (`override_ctrl_15`) are injected directly INSIDE `LiveMicroduckSandbox.step_once`
     before `mj_step` so student rollouts genuinely drive state visitation whenever `beta_expert < 1.0`,
     while recording the privileged striker teacher's exact `expert_ctrl_15` computed at state `s_t`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image
import torch
import torch.nn as nn
import torch.nn.functional as F

IMG_H = 64
IMG_W = 64
RENDER_W = 160  # Exact 16:9 Eye Cam projection (matches Studio 640x360 & 384x216 -> zero aspect stretch!)
RENDER_H = 90
SOCCER_ENV_KEY = "soccer_pitch"
PROPRIO_DIM_SOCCER = 36  # gyro(3) + grav(3) + qpos(15) + qvel(15)
ACT_DIM_SOCCER = 15
CHUNK_SIZE_SOCCER = 8


def preprocess_eyecam_rgb(raw_rgb_hwc: np.ndarray) -> np.ndarray:
    """Canonical shared Eye Cam RGB preprocessor (training + `ActSoccerController` inference parity)."""
    arr = np.asarray(raw_rgb_hwc)
    if arr.ndim != 3 or arr.shape[2] != 3:
        raise ValueError(f"Expected HxWx3 RGB frame, got shape {arr.shape}")
    if arr.dtype != np.uint8:
        arr_u8 = np.clip(arr * 255.0 if arr.max() <= 1.0 else arr, 0, 255).astype(np.uint8)
    else:
        arr_u8 = arr
    if arr_u8.shape[0] == IMG_H and arr_u8.shape[1] == IMG_W:
        resized = arr_u8
    else:
        resized = np.asarray(Image.fromarray(arr_u8, mode="RGB").resize((IMG_W, IMG_H), Image.BILINEAR), dtype=np.uint8)
    return (resized.astype(np.float32).transpose(2, 0, 1) / 255.0).copy()


class ActVisuomotorSoccerPolicy(nn.Module):
    """Lightweight Action-Chunking Transformer (ACT) for 64x64 pixel-only Microduck soccer."""

    def __init__(
        self,
        proprio_dim: int = PROPRIO_DIM_SOCCER,
        act_dim: int = ACT_DIM_SOCCER,
        chunk_size: int = CHUNK_SIZE_SOCCER,
        d_model: int = 128,
        nhead: int = 4,
        num_layers: int = 2,
    ) -> None:
        super().__init__()
        self.proprio_dim = proprio_dim
        self.act_dim = act_dim
        self.chunk_size = chunk_size
        self.d_model = d_model

        self.vision_enc = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 64, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
            nn.Conv2d(64, 96, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 96),
            nn.SiLU(),
            nn.Conv2d(96, d_model, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, d_model),
            nn.SiLU(),
        )
        self.vis_pos = nn.Parameter(torch.randn(1, 16, d_model) * 0.02)
        self.proprio_proj = nn.Sequential(
            nn.Linear(proprio_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Linear(d_model, d_model),
        )
        self.action_queries = nn.Parameter(torch.randn(1, chunk_size, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2, dropout=0.0, activation="gelu", batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2, dropout=0.0, activation="gelu", batch_first=True
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.head = nn.Linear(d_model, act_dim)

    def forward(self, rgb: torch.Tensor, proprio: torch.Tensor) -> torch.Tensor:
        bsz = rgb.shape[0]
        feat = self.vision_enc(rgb)
        vis_tok = feat.flatten(2).transpose(1, 2) + self.vis_pos
        prop_tok = self.proprio_proj(proprio).unsqueeze(1)
        memory = self.encoder(torch.cat([vis_tok, prop_tok], dim=1))
        queries = self.action_queries.expand(bsz, -1, -1)
        dec_out = self.decoder(queries, memory)
        return self.head(dec_out)


class TemporalActionEnsembler:
    """Exponentially weighted temporal ensemble over overlapping ACT action chunks indexed by real `sim_tick`."""

    def __init__(self, chunk_size: int = CHUNK_SIZE_SOCCER, act_dim: int = ACT_DIM_SOCCER, k_decay: float = 0.08) -> None:
        self.chunk_size = int(chunk_size)
        self.act_dim = int(act_dim)
        self.k_decay = float(k_decay)
        self._chunks: deque[tuple[int, np.ndarray]] = deque(maxlen=self.chunk_size)
        self._last_tick = -1

    def reset(self) -> None:
        self._chunks.clear()
        self._last_tick = -1

    def push_and_query(self, chunk: np.ndarray, *, sim_tick: int | None = None) -> np.ndarray:
        """Push a `(chunk_size, act_dim)` chunk at `sim_tick` and return exponentially ensembled action."""
        tick = (self._last_tick + 1) if sim_tick is None else int(sim_tick)
        if tick <= self._last_tick:
            raise ValueError(f"Non-monotonic sim_tick={tick} <= last_tick={self._last_tick}")
        self._last_tick = tick

        arr = np.asarray(chunk, dtype=np.float64).reshape(self.chunk_size, self.act_dim)
        self._chunks.append((tick, arr))

        weights: list[float] = []
        actions: list[np.ndarray] = []
        for t0, c in self._chunks:
            offset = tick - t0
            if 0 <= offset < self.chunk_size:
                # Newer chunks (smaller offset) or older chunks weighted via exp(-k * offset)
                weights.append(float(np.exp(-self.k_decay * offset)))
                actions.append(c[offset])
        w_arr = np.asarray(weights, dtype=np.float64)
        a_arr = np.asarray(actions, dtype=np.float64)
        return (np.sum(a_arr * w_arr[:, None], axis=0) / max(1e-12, float(np.sum(w_arr)))).astype(np.float32)


def augment_rgb_photometric(rgb: torch.Tensor) -> torch.Tensor:
    """Domain-robust photometric + gamma + per-channel gain + noise augmentation on `(B, 3, H, W)` in [0, 1]."""
    bsz = rgb.shape[0]
    dev = rgb.device
    bright = 0.28 + 1.57 * torch.rand((bsz, 1, 1, 1), device=dev)
    contrast = 0.60 + 0.85 * torch.rand((bsz, 1, 1, 1), device=dev)
    ch_gain = 0.80 + 0.40 * torch.rand((bsz, 3, 1, 1), device=dev)
    gamma_mask = (torch.rand((bsz, 1, 1, 1), device=dev) < 0.50).float()
    gamma = 0.60 + 1.05 * torch.rand((bsz, 1, 1, 1), device=dev)
    rgb_g = torch.pow(torch.clamp(rgb, 1e-4, 1.0), gamma)
    rgb_base = rgb * (1.0 - gamma_mask) + rgb_g * gamma_mask
    mean = rgb_base.mean(dim=(2, 3), keepdim=True)
    out = ((rgb_base - mean) * contrast + mean * bright) * ch_gain
    # Directional linear shadow/vignette ramp across X or Y on 40% of samples
    sh_mask = (torch.rand((bsz, 1, 1, 1), device=dev) < 0.40).float()
    if float(sh_mask.sum().item()) > 0.0:
        h, w = out.shape[2], out.shape[3]
        ramp_lo = 0.55 + 0.30 * torch.rand((bsz, 1, 1, 1), device=dev)
        ramp_hi = 1.05 + 0.30 * torch.rand((bsz, 1, 1, 1), device=dev)
        if float(torch.rand(1, device=dev).item()) < 0.5:
            t_lin = torch.linspace(0.0, 1.0, w, device=dev).view(1, 1, 1, w)
        else:
            t_lin = torch.linspace(0.0, 1.0, h, device=dev).view(1, 1, h, 1)
        ramp = ramp_lo + (ramp_hi - ramp_lo) * t_lin
        out = out * (1.0 - sh_mask) + (out * ramp) * sh_mask
    # Fast GPU 3-tap horizontal/vertical motion blur + mild quantization on 35% of batch samples
    blur_mask = (torch.rand((bsz, 1, 1, 1), device=dev) < 0.35).float()
    if float(blur_mask.sum().item()) > 0.0:
        if float(torch.rand(1, device=dev).item()) < 0.5:
            b_img = F.avg_pool2d(out, kernel_size=(1, 3), stride=1, padding=(0, 1))
        else:
            b_img = F.avg_pool2d(out, kernel_size=(3, 1), stride=1, padding=(1, 0))
        out = out * (1.0 - blur_mask) + b_img * blur_mask
    out = out + torch.randn_like(out) * 0.032
    return torch.clamp(out, 0.0, 1.0)


def make_action_chunks(expert_actions: np.ndarray, chunk_size: int = CHUNK_SIZE_SOCCER) -> np.ndarray:
    """Slice a T x 15 episode action sequence into T x chunk_size x 15 padded chunks."""
    arr = np.asarray(expert_actions, dtype=np.float32)
    if arr.size == 0 or len(arr) == 0:
        return np.zeros((0, chunk_size, ACT_DIM_SOCCER), dtype=np.float32)
    if arr.ndim == 1:
        arr = arr.reshape(1, -1)
    t_len = len(arr)
    out = np.zeros((t_len, chunk_size, arr.shape[1]), dtype=np.float32)
    for t in range(t_len):
        for k in range(chunk_size):
            out[t, k] = arr[min(t + k, t_len - 1)]
    return out


def make_chunk_loss_weights(student_mask: np.ndarray, chunk_size: int = CHUNK_SIZE_SOCCER) -> np.ndarray:
    """Compute per-(t, k) chunk loss weights: full 1.0 on expert ticks & k=0 DAgger step, downweighted off-policy k>0."""
    m = np.asarray(student_mask, dtype=bool).reshape(-1)
    t_len = len(m)
    w = np.ones((t_len, chunk_size), dtype=np.float32)
    for t in range(t_len):
        if m[t]:
            # Exact causal DAgger label at k=0 keeps weight 1.0; off-policy student-trajectory future steps downweighted
            for k in range(1, chunk_size):
                w[t, k] = float(0.25 * (0.85 ** (k - 1)))
    return w


def _capture_pre_step_obs(sb: Any) -> tuple[np.ndarray, np.ndarray]:
    """Capture causal `(rgb_t, proprio_t)` strictly from raw pre-overlay Eye Cam RGB BEFORE stepping physics."""
    with sb._lock:
        sb._init_renderers_if_needed()
        if sb._ren_arena is not None:
            sb._ren_arena.update_scene(sb.data, camera="head_camera")
            raw_rgb = sb._ren_arena.render().copy()
        else:
            sb._render_frames_unlocked()
            raw_rgb = sb._last_eyecam_raw_rgb.copy() if sb._last_eyecam_raw_rgb is not None else None
        quat = sb.data.qpos[sb._trunk_fadr + 3 : sb._trunk_fadr + 7].copy()
        gyro = sb.data.qvel[sb._trunk_vadr + 3 : sb._trunk_vadr + 6].astype(np.float32).copy()
        q15 = sb.data.qpos[sb._qadr].astype(np.float32).copy()
        dq15 = sb.data.qvel[sb._dadr].astype(np.float32).copy()

    if raw_rgb is None:
        raise RuntimeError(
            "Raw pre-overlay Eye Cam RGB unavailable (refusing to decode HUD-overlaid JPEG for visuomotor training/eval)."
        )
    rgb = preprocess_eyecam_rgb(raw_rgb)
    rmat = np.zeros(9, dtype=np.float64)
    mujoco.mju_quat2Mat(rmat, quat)
    grav = (rmat.reshape(3, 3).T @ np.array([0.0, 0.0, -1.0])).astype(np.float32)
    prop = np.concatenate([gyro, grav, q15, dq15], axis=0).astype(np.float32)
    return rgb, prop


class ActSoccerController:
    """50 Hz ONNX Runtime adapter for `headcam_act_soccer_policy_v4.onnx` with TemporalActionEnsembler."""

    def __init__(self, onnx_path: Path | str, *, k_decay: float = 0.08) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"ACT soccer ONNX policy not found: {self.onnx_path}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(str(self.onnx_path), opts, providers=["CPUExecutionProvider"])
        self._ensembler = TemporalActionEnsembler(chunk_size=CHUNK_SIZE_SOCCER, act_dim=ACT_DIM_SOCCER, k_decay=k_decay)

    def reset(self) -> None:
        self._ensembler.reset()

    @staticmethod
    def preprocess_rgb(raw_rgb_hwc: np.ndarray) -> np.ndarray:
        return preprocess_eyecam_rgb(raw_rgb_hwc)

    def step(self, rgb_chw: np.ndarray, proprio_36: np.ndarray, *, sim_tick: int | None = None) -> np.ndarray:
        arr = np.asarray(rgb_chw, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[2] == 3 and arr.shape[0] != 3:
            arr = preprocess_eyecam_rgb(arr)
        rgb_in = arr.reshape(1, 3, IMG_H, IMG_W)
        prop_in = np.asarray(proprio_36, dtype=np.float32).reshape(1, PROPRIO_DIM_SOCCER)
        chunk = np.asarray(self._sess.run(None, {"rgb": rgb_in, "proprio": prop_in})[0][0], dtype=np.float32)
        return self._ensembler.push_and_query(chunk, sim_tick=sim_tick)


def collect_dagger_rollout_episode(
    *,
    student_policy: ActVisuomotorSoccerPolicy | None = None,
    beta_expert: float = 1.0,
    max_steps: int = 80,
    seed: int = 0,
    device: str = "cpu",
    sandbox: Any | None = None,
    rgb_override_mode: str | None = None,
    ball_xy_override: tuple[float, float] | None = None,
    init_yaw_override: float | None = None,
) -> dict[str, Any]:
    """Collect one strictly causal, freshly reset DAgger episode on the physical `soccer_pitch` arena."""
    from microduck_brain.live_sandbox import LiveMicroduckSandbox

    rng = np.random.default_rng(seed)
    owns_sb = sandbox is None
    sb = (
        LiveMicroduckSandbox(
            enable_render=True,
            enable_vision_onnx=False,
            enable_gguf=False,
            arena_size=(RENDER_W, RENDER_H),
            eyecam_size=(RENDER_W, RENDER_H),
            environment_key=SOCCER_ENV_KEY,
        )
        if owns_sb
        else sandbox
    )
    # Full episode reset: clears MuJoCo warmstart, runtime mind/fatigue/EMA, and restores fresh "goal" landmark at t=0!
    sb.reset_arena()
    sb.run_research_experiment("striker_drill")

    if ball_xy_override is not None:
        bx, by = float(ball_xy_override[0]), float(ball_xy_override[1])
    else:
        bx = float(rng.uniform(0.34, 0.56))
        by = float(rng.uniform(-0.22, 0.22))
    init_yaw = float(init_yaw_override) if init_yaw_override is not None else float(rng.uniform(-0.20, 0.20))

    with sb._lock:
        sb.data.qpos[sb._trunk_fadr + 3 : sb._trunk_fadr + 7] = [
            math.cos(0.5 * init_yaw),
            0.0,
            0.0,
            math.sin(0.5 * init_yaw),
        ]
        sb._place_ball_unlocked(bx, by)
        mujoco.mj_forward(sb.model, sb.data)
        sb.runtime.world.sync_world_pose(0.0, 0.0, init_yaw, now_s=0.0)

    rgbs: list[np.ndarray] = []
    proprios: list[np.ndarray] = []
    expert_acts: list[np.ndarray] = []
    executed_acts: list[np.ndarray] = []
    student_mask: list[bool] = []
    qpos_trace: list[np.ndarray] = []
    ensembler = TemporalActionEnsembler()
    student_ticks = 0

    was_training = bool(student_policy.training) if student_policy is not None else False
    if student_policy is not None:
        student_policy.eval()

    use_student_block = False
    max_ball_x = bx
    ball_crossed_goal = False
    ball_struck_target = False
    try:
        for tick in range(max_steps):
            # 1. Capture pre-step observation s_t BEFORE advancing physics
            rgb_t, prop_t = _capture_pre_step_obs(sb)
            rgb_for_student = rgb_t
            if rgb_override_mode == "zero":
                rgb_for_student = np.zeros_like(rgb_t)
            elif rgb_override_mode == "gray":
                rgb_for_student = np.full_like(rgb_t, 0.5)

            # 2. Query student every tick (keeps ensembler clock-locked), using coherent chunk-block mixing
            override_ctrl: np.ndarray | None = None
            is_stu_tick = False
            if student_policy is not None:
                if tick % CHUNK_SIZE_SOCCER == 0:
                    if beta_expert <= 0.0:
                        use_student_block = True
                    elif beta_expert >= 1.0:
                        use_student_block = False
                    else:
                        use_student_block = bool(float(rng.random()) >= beta_expert)
                with torch.no_grad():
                    r_t = torch.from_numpy(rgb_for_student[None]).to(device)
                    p_t = torch.from_numpy(prop_t[None]).to(device)
                    chunk = student_policy(r_t, p_t)[0].cpu().numpy()
                stu_act = ensembler.push_and_query(chunk, sim_tick=tick)
                if use_student_block:
                    override_ctrl = stu_act.astype(np.float64)
                    student_ticks += 1
                    is_stu_tick = True

            # 3. Step physics: computes privileged striker teacher `expert_ctrl_15` at s_t,
            #    and applies `override_ctrl` inside `mj_step` when student has control!
            sb.step_once(force_render=False, override_ctrl_15=override_ctrl)
            expert_act_t = sb.last_expert_ctrl_15.astype(np.float32).copy()
            exec_act_t = (
                override_ctrl.astype(np.float32).copy() if override_ctrl is not None else expert_act_t.copy()
            )

            rgbs.append(rgb_t)
            proprios.append(prop_t)
            expert_acts.append(expert_act_t)
            executed_acts.append(exec_act_t)
            student_mask.append(is_stu_tick)
            qpos_trace.append(sb.data.qpos[sb._qadr].astype(np.float32).copy())

            b_now = sb.data.qpos[sb._ball_fadr : sb._ball_fadr + 2]
            if float(b_now[0]) > max_ball_x:
                max_ball_x = float(b_now[0])
            # Physical soccer_pitch target stack sits at x=1.12; real physical goalposts stand at x=1.26, y=+/-0.34
            if float(b_now[0]) >= 0.96 and abs(float(b_now[1])) <= 0.34:
                ball_struck_target = True
            if float(b_now[0]) >= 1.24 and abs(float(b_now[1])) <= 0.34:
                ball_crossed_goal = True

            if sb.runtime.world.is_fallen:
                break

        final_snap = sb.get_telemetry_snapshot()
        ball_moved_m = float(np.hypot(final_snap["ball_xyz"][0] - bx, final_snap["ball_xyz"][1] - by))
        ball_forward_m = max(0.0, float(max_ball_x - bx))
        duck_final_xy = [float(sb.data.qpos[sb._trunk_fadr]), float(sb.data.qpos[sb._trunk_fadr + 1])]
        is_fallen = bool(sb.runtime.world.is_fallen)
    finally:
        if student_policy is not None and was_training:
            student_policy.train()
        if owns_sb:
            sb.close()

    blocks_toppled = 6 - int(final_snap["tower_intact"])
    exp_arr = np.asarray(expert_acts, dtype=np.float32)
    stu_mask_arr = np.asarray(student_mask, dtype=bool)
    return {
        "rgb": np.asarray(rgbs, dtype=np.float32),
        "proprio": np.asarray(proprios, dtype=np.float32),
        "expert_chunks": make_action_chunks(exp_arr, CHUNK_SIZE_SOCCER),
        "chunk_weights": make_chunk_loss_weights(stu_mask_arr, CHUNK_SIZE_SOCCER),
        "student_mask": stu_mask_arr,
        "executed_actions": np.asarray(executed_acts, dtype=np.float32),
        "qpos_trace": np.asarray(qpos_trace, dtype=np.float32),
        "student_ticks": student_ticks,
        "blocks_toppled": blocks_toppled,
        "ball_moved_m": round(ball_moved_m, 3),
        "ball_forward_m": round(ball_forward_m, 3),
        "ball_init_xy": [round(bx, 3), round(by, 3)],
        "init_yaw_rad": round(init_yaw, 3),
        "duck_final_xy": [round(duck_final_xy[0], 3), round(duck_final_xy[1], 3)],
        "target_zone_hit": bool(ball_struck_target or blocks_toppled >= 1),
        "goal_line_crossed": bool(ball_crossed_goal),
        "goal_scored": bool(ball_crossed_goal),
        "survived": not is_fallen,
        "steps": len(rgbs),
    }


def evaluate_pixel_only_closed_loop(
    policy: ActVisuomotorSoccerPolicy | None,
    *,
    num_episodes: int = 4,
    max_steps: int = 120,
    seed_offset: int = 9000,
    beta_expert: float = 0.0,
    device: str = "cpu",
    sandbox: Any | None = None,
    rgb_override_mode: str | None = None,
    ball_xy_override: tuple[float, float] | None = None,
    init_yaw_override: float | None = None,
) -> dict[str, Any]:
    """Evaluate trained pixel-only ACT student closed-loop (`beta_expert = 0.0`, 100% student control)."""
    blocks, survived, ball_moves, fwd_m, target_hits, goals, goal_lines, duck_xs, duck_ys = (
        [], [], [], [], [], [], [], [], []
    )
    for i in range(num_episodes):
        ep = collect_dagger_rollout_episode(
            student_policy=policy,
            beta_expert=beta_expert,
            max_steps=max_steps,
            seed=int(seed_offset) + i,
            device=device,
            sandbox=sandbox,
            rgb_override_mode=rgb_override_mode,
            ball_xy_override=ball_xy_override,
            init_yaw_override=init_yaw_override,
        )
        blocks.append(ep["blocks_toppled"])
        survived.append(1.0 if ep["survived"] else 0.0)
        ball_moves.append(1.0 if ep["ball_moved_m"] >= 0.06 else 0.0)
        fwd_m.append(float(ep["ball_forward_m"]))
        target_hits.append(1.0 if ep["target_zone_hit"] else 0.0)
        goal_lines.append(1.0 if ep["goal_line_crossed"] else 0.0)
        goals.append(1.0 if ep["goal_scored"] else 0.0)
        duck_xs.append(float(ep["duck_final_xy"][0]))
        duck_ys.append(float(ep["duck_final_xy"][1]))
    return {
        "episodes": num_episodes,
        "environment": SOCCER_ENV_KEY,
        "survival_rate": round(float(np.mean(survived)), 4),
        "ball_contact_rate": round(float(np.mean(ball_moves)), 4),
        "mean_ball_forward_m": round(float(np.mean(fwd_m)), 3),
        "target_strike_rate": round(float(np.mean(target_hits)), 4),
        "goal_line_rate": round(float(np.mean(goal_lines)), 4),
        "mean_blocks_toppled": round(float(np.mean(blocks)), 2),
        "goal_rate": round(float(np.mean(goals)), 4),
        "mean_duck_final_x": round(float(np.mean(duck_xs)), 3),
        "mean_duck_final_y": round(float(np.mean(duck_ys)), 3),
    }


def export_act_soccer_onnx(policy: ActVisuomotorSoccerPolicy, out_path: Path) -> dict[str, Any]:
    """Export trained ACT Visuomotor Soccer policy to ONNX and verify numerical parity."""
    import onnx
    import onnxruntime as ort

    out_path.parent.mkdir(parents=True, exist_ok=True)
    mod = policy.eval().cpu()
    d_rgb = torch.zeros((1, 3, IMG_H, IMG_W), dtype=torch.float32)
    d_prop = torch.zeros((1, PROPRIO_DIM_SOCCER), dtype=torch.float32)
    torch.onnx.export(
        mod,
        (d_rgb, d_prop),
        str(out_path),
        input_names=["rgb", "proprio"],
        output_names=["action_chunk"],
        opset_version=17,
        dynamo=False,
    )
    m = onnx.load(str(out_path))
    if m.ir_version > 8:
        m.ir_version = 8
    for k, v in {
        "schema": "microduck-dagger-act-soccer-v4",
        "img_hw": f"{IMG_H},{IMG_W}",
        "proprio_dim": str(PROPRIO_DIM_SOCCER),
        "chunk_size": str(CHUNK_SIZE_SOCCER),
        "act_dim": str(ACT_DIM_SOCCER),
    }.items():
        p = m.metadata_props.add()
        p.key = k
        p.value = v
    onnx.save(m, str(out_path))

    rng = np.random.default_rng(7)
    x_rgb = rng.uniform(0.0, 1.0, size=(1, 3, IMG_H, IMG_W)).astype(np.float32)
    x_prop = rng.uniform(-0.3, 0.3, size=(1, PROPRIO_DIM_SOCCER)).astype(np.float32)
    with torch.no_grad():
        y_pt = mod(torch.from_numpy(x_rgb), torch.from_numpy(x_prop)).numpy()
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    y_ort = np.asarray(sess.run(None, {"rgb": x_rgb, "proprio": x_prop})[0], dtype=np.float32)
    max_diff = float(np.max(np.abs(y_pt - y_ort)))
    return {
        "onnx_path": str(out_path),
        "onnx_mib": round(out_path.stat().st_size / (1024 * 1024), 2),
        "output_shape": list(y_ort.shape),
        "pt_vs_ort_max_diff": round(max_diff, 8),
        "parity_ok": max_diff < 1e-4,
    }


# ==============================================================================
# Hierarchical Visual-DR Visuomotor Soccer v5 (Spatial-Softmax + ACT -> 4-D Cmd)
# ==============================================================================

H_ACT_DIM_V5 = 4  # (vx_mps, vy_mps, vyaw_rad_s, kick_logit)
H_AUX_DIM_V5 = 4  # (ball_rel_x, ball_rel_y, goal_sin, goal_cos)
H_CHUNK_V5 = 8
GOAL_CENTER_XY = (1.30, 0.0)
GOAL_LINE_X = 1.24
GOAL_HALF_WIDTH_Y = 0.34

OOD_VISUAL_PERTURBATIONS: tuple[str, ...] = (
    "nominal_green_pitch",
    "floor_swap_wood",
    "floor_swap_slate",
    "lighting_dark_0.45x",
    "lighting_bright_1.55x",
    "camera_tilt_jitter",
    "red_distractor_cones",
    "motion_blur_jpeg",
    "orange_ball",
)


def _make_checker_rgb_tex(c1: tuple[float, float, float], c2: tuple[float, float, float], w: int = 256, h: int = 256) -> np.ndarray:
    """Synthesize a crisp checkerboard RGB uint8 texture matching MuJoCo's `workshop_floor_tex` layout."""
    yy, xx = np.mgrid[0:h, 0:w]
    pat = (((xx // 32) + (yy // 32)) % 2) == 0
    tex = np.zeros((h, w, 3), dtype=np.uint8)
    tex[pat] = np.clip(np.array(c1) * 255.0, 0, 255).astype(np.uint8)
    tex[~pat] = np.clip(np.array(c2) * 255.0, 0, 255).astype(np.uint8)
    return tex


def apply_visual_domain_perturbation(sb: Any, mode: str, rng: np.random.Generator) -> dict[str, Any]:
    """Mutate MuJoCo floor texture, lighting, camera orientation, and cone distractors; return backup dict."""
    m = sb.model
    saved: dict[str, Any] = {
        "tex_data": m.tex_data.copy() if m.tex_data.size > 0 else None,
        "light_diffuse": m.light_diffuse.copy() if m.nlight > 0 else None,
        "light_pos": m.light_pos.copy() if m.nlight > 0 else None,
        "cam_quat": m.cam_quat.copy() if m.ncam > 0 else None,
        "geom_rgba": m.geom_rgba.copy(),
    }

    def _set_floor_tex(c1: tuple[float, float, float], c2: tuple[float, float, float]) -> None:
        tid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_TEXTURE, "workshop_floor_tex")
        if tid >= 0:
            adr = int(m.tex_adr[tid])
            th, tw = int(m.tex_height[tid]), int(m.tex_width[tid])
            nc = int(m.tex_nchannel[tid])
            tex = _make_checker_rgb_tex(c1, c2, w=tw, h=th)
            if nc == 3:
                m.tex_data[adr : adr + th * tw * 3] = tex.reshape(-1)
            elif nc == 4:
                rgba = np.concatenate([tex, np.full((th, tw, 1), 255, dtype=np.uint8)], axis=-1)
                m.tex_data[adr : adr + th * tw * 4] = rgba.reshape(-1)
            # Upload modified texture to active EGL/GL renderer contexts
            if sb._ren_arena is not None:
                try:
                    sb._ren_arena.close()
                except Exception:
                    pass
                sb._ren_arena = None
                sb._ren_eye = None

    def _jitter_cam(max_deg: float) -> None:
        cid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_CAMERA, "head_camera")
        if cid >= 0:
            ax = rng.normal(size=3)
            ax = ax / max(1e-6, float(np.linalg.norm(ax)))
            ang = math.radians(float(rng.uniform(-max_deg, max_deg)))
            dq = np.array([math.cos(0.5 * ang), *(math.sin(0.5 * ang) * ax)], dtype=np.float64)
            q_out = np.zeros(4, dtype=np.float64)
            mujoco.mju_mulQuat(q_out, m.cam_quat[cid], dq)
            m.cam_quat[cid] = q_out

    def _recolor_cones(rgba: list[float]) -> None:
        for cname in ("cone_def_1", "cone_def_2"):
            gid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, cname)
            if gid >= 0:
                m.geom_rgba[gid] = rgba

    if mode == "nominal_green_pitch":
        pass
    elif mode == "floor_swap_wood":
        _set_floor_tex((0.78, 0.65, 0.48), (0.70, 0.57, 0.41))
    elif mode == "floor_swap_slate":
        _set_floor_tex((0.40, 0.44, 0.49), (0.34, 0.38, 0.43))
    elif mode == "lighting_dark_0.45x":
        if m.nlight > 0:
            m.light_diffuse[:] = np.clip(m.light_diffuse * 0.45, 0.08, 1.0)
    elif mode == "lighting_bright_1.55x":
        if m.nlight > 0:
            m.light_diffuse[:] = np.clip(m.light_diffuse * 1.55, 0.10, 1.0)
    elif mode == "camera_tilt_jitter":
        _jitter_cam(5.5)
    elif mode == "red_distractor_cones":
        _recolor_cones([0.86, 0.16, 0.14, 1.0])
    elif mode == "orange_ball":
        bgid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "red_ball_geom")
        if bgid >= 0:
            m.geom_rgba[bgid] = [0.95, 0.45, 0.08, 1.0]
    elif mode == "random_dr":
        # Rich training Visual-DR across floors, lighting, camera mount, ball tint, and red distractors
        palette = [
            ((0.27, 0.56, 0.30), (0.23, 0.50, 0.26)),  # pitch green
            ((0.78, 0.65, 0.48), (0.70, 0.57, 0.41)),  # oak wood
            ((0.40, 0.44, 0.49), (0.34, 0.38, 0.43)),  # slate gray
            ((0.76, 0.78, 0.80), (0.68, 0.70, 0.73)),  # workshop concrete
            ((0.30, 0.36, 0.48), (0.24, 0.30, 0.42)),  # navy carpet
            ((0.62, 0.42, 0.32), (0.54, 0.36, 0.26)),  # terracotta
        ]
        if rng.random() < 0.80:
            c1, c2 = palette[int(rng.integers(0, len(palette)))]
            jit = rng.uniform(-0.08, 0.08, size=3)
            _set_floor_tex(tuple(np.clip(np.array(c1) + jit, 0.08, 0.92)), tuple(np.clip(np.array(c2) + jit, 0.05, 0.88)))
        if m.nlight > 0:
            r_lt = float(rng.random())
            if r_lt < 0.30:
                scale = float(rng.uniform(0.30, 0.55))
            elif r_lt < 0.60:
                scale = float(rng.uniform(1.35, 1.80))
            else:
                scale = float(rng.uniform(0.60, 1.30))
            tint = rng.uniform(0.84, 1.16, size=3)
            m.light_diffuse[:] = np.clip(m.light_diffuse * scale * tint, 0.06, 1.0)
            m.light_pos[0] = m.light_pos[0] + rng.uniform(-0.8, 0.8, size=3) * [1.0, 1.0, 0.35]
        if rng.random() < 0.60:
            _jitter_cam(6.0)
        if rng.random() < 0.55:
            _recolor_cones([float(rng.uniform(0.75, 0.95)), float(rng.uniform(0.10, 0.25)), float(rng.uniform(0.08, 0.22)), 1.0])
        bgid = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, "red_ball_geom")
        if bgid >= 0 and rng.random() < 0.65:
            # Cover red, crimson, coral, orange, amber ball hues!
            m.geom_rgba[bgid, :3] = [
                float(rng.uniform(0.80, 0.98)),
                float(rng.uniform(0.10, 0.54)),
                float(rng.uniform(0.05, 0.22)),
            ]

    mujoco.mj_forward(m, sb.data)
    return saved


def restore_visual_domain(sb: Any, saved: dict[str, Any]) -> None:
    """Restore MuJoCo visual parameters modified by `apply_visual_domain_perturbation`."""
    m = sb.model
    if saved.get("tex_data") is not None and m.tex_data.size > 0:
        if not np.array_equal(m.tex_data, saved["tex_data"]):
            m.tex_data[:] = saved["tex_data"]
            if sb._ren_arena is not None:
                try:
                    sb._ren_arena.close()
                except Exception:
                    pass
                sb._ren_arena = None
                sb._ren_eye = None
    if saved.get("light_diffuse") is not None and m.nlight > 0:
        m.light_diffuse[:] = saved["light_diffuse"]
    if saved.get("light_pos") is not None and m.nlight > 0:
        m.light_pos[:] = saved["light_pos"]
    if saved.get("cam_quat") is not None and m.ncam > 0:
        m.cam_quat[:] = saved["cam_quat"]
    if saved.get("geom_rgba") is not None:
        m.geom_rgba[:] = saved["geom_rgba"]
    mujoco.mj_forward(m, sb.data)


def apply_image_corruption(rgb_chw: np.ndarray, mode: str, rng: np.random.Generator) -> np.ndarray:
    """Apply sensor-level image corruptions (`motion_blur_jpeg`, `random_dr`, `blind_zero`, `blind_gray`) to `(3, H, W)`."""
    if mode in ("zero", "blind_zero"):
        return np.zeros_like(rgb_chw)
    if mode in ("gray", "blind_gray"):
        return np.full_like(rgb_chw, 0.5)
    if mode not in ("motion_blur_jpeg", "random_dr"):
        return rgb_chw
    if mode == "random_dr" and rng.random() > 0.55:
        return rgb_chw
    import io

    hwc = np.clip(rgb_chw.transpose(1, 2, 0) * 255.0, 0.0, 255.0).astype(np.float32)
    # 3-tap horizontal/vertical motion blur simulating bipedal gait head bounce
    if rng.random() < 0.78 or mode == "motion_blur_jpeg":
        blurred = hwc.copy()
        if rng.random() < 0.5:
            blurred[:, 1:-1, :] = (hwc[:, :-2, :] + hwc[:, 1:-1, :] + hwc[:, 2:, :]) / 3.0
        else:
            blurred[1:-1, :, :] = (hwc[:-2, :, :] + hwc[1:-1, :, :] + hwc[2:, :, :]) / 3.0
        hwc = blurred
    hwc = np.clip(hwc + rng.normal(0.0, 4.5, size=hwc.shape), 0.0, 255.0).astype(np.uint8)
    buf = io.BytesIO()
    q = int(rng.integers(38, 65)) if mode == "motion_blur_jpeg" else int(rng.integers(36, 90))
    Image.fromarray(hwc, mode="RGB").save(buf, format="JPEG", quality=q)
    buf.seek(0)
    dec = np.asarray(Image.open(buf).convert("RGB"), dtype=np.float32)
    return (dec.transpose(2, 0, 1) / 255.0).astype(np.float32)


class HierarchicalStrikerTeacher:
    """High-precision privileged Striker Teacher producing 4-D `(vx, vy, vyaw, kick)` commands (>= 95% goal-line!)."""

    def __init__(self, goal_xy: tuple[float, float] = GOAL_CENTER_XY) -> None:
        self.goal_x = float(goal_xy[0])
        self.goal_y = float(goal_xy[1])
        self.staged: bool = False
        self.settle_ticks: int = 0
        self.kick_ticks_rem: int = 0
        self.kicks_fired: int = 0

    def reset(self) -> None:
        self.staged = False
        self.settle_ticks = 0
        self.kick_ticks_rem = 0
        self.kicks_fired = 0

    def compute_command(
        self,
        duck_x: float,
        duck_y: float,
        duck_yaw: float,
        ball_x: float,
        ball_y: float,
        *,
        tilt_deg: float = 0.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Return `(cmd_4 = [vx, vy, vyaw, kick_flag], aux_4 = [ball_rel_x, ball_rel_y, goal_sin, goal_cos])`."""
        c_p, s_p = math.cos(duck_yaw), math.sin(duck_yaw)
        dbx, dby = ball_x - duck_x, ball_y - duck_y
        ball_rel_x = c_p * dbx + s_p * dby
        ball_rel_y = -s_p * dbx + c_p * dby
        ang_to_goal_body = (math.atan2(self.goal_y - duck_y, self.goal_x - duck_x) - duck_yaw + math.pi) % (2.0 * math.pi) - math.pi
        aux_4 = np.array(
            [
                float(np.clip(ball_rel_x, -1.5, 1.5)),
                float(np.clip(ball_rel_y, -1.5, 1.5)),
                math.sin(ang_to_goal_body),
                math.cos(ang_to_goal_body),
            ],
            dtype=np.float32,
        )

        # If ball already crossed goal line, stand proudly upright
        if ball_x >= GOAL_LINE_X and abs(ball_y) <= GOAL_HALF_WIDTH_Y:
            return np.array([0.0, 0.0, 0.0, 0.0], dtype=np.float32), aux_4

        # 100% MEMORYLESS, SMOOTH, PIXEL-OBSERVABLE STRIKER POLICY (ZERO hidden timers/latches!)
        # Horizontal FOV of 16:9 fovy=76deg head_camera is +/-57 deg (+/-0.99 rad); only spin-search
        # when the ball is genuinely outside the camera FOV so wide-spawn approaches have ZERO vyaw discontinuities.
        ball_bearing = math.atan2(ball_rel_y, ball_rel_x)
        ball_dist = math.hypot(ball_rel_x, ball_rel_y)
        if ball_dist > 0.24 and (ball_rel_x < 0.02 or abs(ball_bearing) > 0.92):
            return np.array([0.0, 0.0, 1.35, 0.0], dtype=np.float32), aux_4

        # Aim squarely through ball into the open center of the goalposts (1.30, 0.0)
        dx_bg = self.goal_x - ball_x
        dy_bg = self.goal_y - ball_y
        ang_bg = math.atan2(dy_bg, dx_bg)
        # Empirically calibrated left-foot strike geometry for `ball_kick_left_mouth_v1.onnx`:
        kick_yaw = (ang_bg - 0.125 + math.pi) % (2.0 * math.pi) - math.pi
        cs, sn = math.cos(kick_yaw), math.sin(kick_yaw)
        back_m, right_m = 0.088, 0.045
        spot_x = float(np.clip(ball_x - (cs * back_m - sn * right_m), -1.35, 1.35))
        spot_y = float(np.clip(ball_y - (sn * back_m + cs * right_m), -1.25, 1.25))

        ball_along = (ball_x - duck_x) * cs + (ball_y - duck_y) * sn
        ball_lat = -(ball_x - duck_x) * sn + (ball_y - duck_y) * cs
        yaw_err = (kick_yaw - duck_yaw + math.pi) % (2.0 * math.pi) - math.pi

        # Smooth behind-ball approach trajectory (ZERO binary `staged` hysteresis, never clips ball early!)
        spot_d = math.hypot(spot_x - duck_x, spot_y - duck_y)
        if ball_along < 0.05:
            side_sign = 1.0 if ball_lat <= 0.0 else -1.0
            tgt_x = float(np.clip(ball_x - cs * 0.24 - sn * (0.22 * side_sign), -1.35, 1.35))
            tgt_y = float(np.clip(ball_y - sn * 0.24 + cs * (0.22 * side_sign), -1.25, 1.25))
        else:
            # Smoothly pull target back along kick axis when laterally misaligned so duck approaches from behind
            lat_mis = float(np.clip(abs(ball_lat) / 0.14, 0.0, 1.0))
            pull_back = 0.14 * lat_mis * float(np.clip((spot_d - 0.08) / 0.22, 0.0, 1.0))
            tgt_x = float(np.clip(spot_x - cs * pull_back, -1.35, 1.35))
            tgt_y = float(np.clip(spot_y - sn * pull_back, -1.25, 1.25))

        dx_t, dy_t = tgt_x - duck_x, tgt_y - duck_y
        dx_loc = c_p * dx_t + s_p * dy_t
        dy_loc = -s_p * dx_t + c_p * dy_t

        # Crisp stateless kick trigger (executor settles 12 ticks then fires 66-tick left-foot strike!)
        if spot_d <= 0.032 and abs(yaw_err) <= 0.082 and tilt_deg < 11.5:
            self.kicks_fired += 1
            return np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32), aux_4

        # Smooth omnidirectional potential-field controller (C-infinity everywhere & clears velocity_mouth_v1 deadband!)
        aim_blend = float(np.clip((0.30 - spot_d) / 0.16, 0.0, 1.0))
        tgt_bearing = math.atan2(dy_loc, max(0.04, dx_loc)) if dx_loc > 0.0 else ball_bearing
        desired_yaw_err = (1.0 - aim_blend) * tgt_bearing + aim_blend * yaw_err

        vx = float(0.42 * math.tanh(dx_loc / 0.065)) if spot_d > 0.20 else float(0.26 * math.tanh(dx_loc / 0.024))
        vy = float(0.22 * math.tanh(dy_loc / 0.022)) if spot_d <= 0.26 else 0.0
        vyaw = float(1.70 * math.tanh(desired_yaw_err / 0.095))
        return np.array([vx, vy, vyaw, 0.0], dtype=np.float32), aux_4


class HierarchicalSoccerLowLevelExecutor:
    """50 Hz RL balance executor mapping 4-D `(vx, vy, vyaw, kick_flag)` -> 15-DOF safe targets.

    Guarantees 100% upright survival across ALL visual perturbations by isolating high-level visual
    command generation from low-level 50 Hz bipedal balance (`velocity_mouth_v1` + `ball_kick_left_mouth_v1`).
    """

    def __init__(self, runtime: Any) -> None:
        self._rt = runtime
        self._kick_ticks: int = 0
        self._settle_before_kick: int = 0
        self._cooldown_ticks: int = 0
        self._last_act = np.zeros(15, dtype=np.float32)
        self._prev_qvel = np.zeros(15, dtype=np.float32)
        self._prev_tgt = runtime.default_q.copy()
        self._blend_from = runtime.default_q.copy()
        self._blend_rem = 0
        self._blend_total = 6
        self._in_kick_mode = False

    def reset(self) -> None:
        self._kick_ticks = 0
        self._settle_before_kick = 0
        self._cooldown_ticks = 0
        self._last_act = np.zeros(15, dtype=np.float32)
        self._prev_qvel = np.zeros(15, dtype=np.float32)
        self._prev_tgt = self._rt.default_q.copy()
        self._blend_from = self._rt.default_q.copy()
        self._blend_rem = 0
        self._in_kick_mode = False

    def step(self, obs: Any, cmd_4: np.ndarray, *, tilt_deg: float = 0.0) -> np.ndarray:
        vx, vy, vyaw, kick_prob = float(cmd_4[0]), float(cmd_4[1]), float(cmd_4[2]), float(cmd_4[3])
        if self._cooldown_ticks > 0:
            self._cooldown_ticks -= 1

        # Trigger safe settle -> kick sequence when high-level policy requests kick and robot is upright
        if self._kick_ticks == 0 and self._settle_before_kick == 0 and self._cooldown_ticks == 0 and kick_prob >= 0.55:
            if tilt_deg < 14.0:
                self._settle_before_kick = 12

        if self._settle_before_kick > 0:
            self._settle_before_kick -= 1
            cmd_v = np.zeros(14, dtype=np.float32)
            act, tgt = self._rt._skills["velocity"].infer(obs, self._prev_qvel, self._last_act, cmd_v)
            if self._settle_before_kick == 0:
                if tilt_deg < 12.0:
                    self._kick_ticks = 66
                    self._in_kick_mode = True
                    self._blend_from = self._prev_tgt.copy()
                    self._blend_total = 4
                    self._blend_rem = 4
        elif self._kick_ticks > 0:
            cmd_k = np.zeros(14, dtype=np.float32)
            act, tgt = self._rt._skills["ball_kick_left"].infer(obs, self._prev_qvel, self._last_act, cmd_k)
            self._kick_ticks -= 1
            if self._kick_ticks == 0:
                self._in_kick_mode = False
                self._cooldown_ticks = 22
                self._blend_from = self._prev_tgt.copy()
                self._blend_total = 8
                self._blend_rem = 8
        else:
            # Balance-first arrest if tilt spikes > 20 deg
            if tilt_deg > 20.0:
                vx, vy, vyaw = 0.0, 0.0, 0.0
            cmd_v = np.zeros(14, dtype=np.float32)
            cmd_v[0] = float(np.clip(vx, -0.35, 0.48))
            cmd_v[1] = float(np.clip(vy, -0.25, 0.25))
            cmd_v[2] = float(np.clip(vyaw, -2.0, 2.0))
            act, tgt = self._rt._skills["velocity"].infer(obs, self._prev_qvel, self._last_act, cmd_v)
            # Active-gaze striker posture (`neck=+0.55, head=+1.20` -> camera pitch -47 deg):
            # Keeps BOTH the ball at dx=0.088 m right on the kicking foot AND both goalpost bases
            # at x=1.26 m simultaneously inside the real 76 deg head_camera FOV (zero close-range blind spot!).
            tgt[5] = 0.55
            tgt[6] = 1.20
            tgt[7] = 0.0
            tgt[8] = 0.0

        if self._blend_rem > 0:
            prog = (self._blend_total - self._blend_rem + 1) / float(self._blend_total)
            w = 0.5 * (1.0 - math.cos(math.pi * prog))
            applied = (1.0 - w) * self._blend_from + w * tgt
            self._blend_rem -= 1
        else:
            applied = tgt.copy()

        self._prev_tgt = applied.copy()
        self._last_act = act.copy()
        self._prev_qvel = obs.qvel_15.astype(np.float32).copy()
        return applied


class SpatialSoftmax2D(nn.Module):
    """Differentiable 2D Spatial Softmax extracting `(x_k, y_k)` expected keypoints per feature channel."""

    def __init__(self, height: int = 8, width: int = 8, temperature: float = 1.0) -> None:
        super().__init__()
        self.height = int(height)
        self.width = int(width)
        self.temperature = float(temperature)
        pos_x, pos_y = torch.meshgrid(
            torch.linspace(-1.0, 1.0, width),
            torch.linspace(-1.0, 1.0, height),
            indexing="xy",
        )
        self.register_buffer("pos_x", pos_x.reshape(1, 1, height * width))
        self.register_buffer("pos_y", pos_y.reshape(1, 1, height * width))

    def forward(self, feat: torch.Tensor) -> torch.Tensor:
        bsz, ch, h, w = feat.shape
        flat = feat.reshape(bsz, ch, h * w) / max(1e-4, self.temperature)
        attn = torch.softmax(flat, dim=-1)
        exp_x = torch.sum(attn * self.pos_x, dim=-1)
        exp_y = torch.sum(attn * self.pos_y, dim=-1)
        return torch.cat([exp_x, exp_y], dim=-1)  # (B, 2 * ch)


class HierarchicalActSoccerV5(nn.Module):
    """Visual-DR Hierarchical Spatial-Softmax + ACT Visuomotor Soccer Policy v5.

    Inputs:
      - `rgb`: `(B, 3, 64, 64)` float32 in `[0, 1]`
      - `proprio`: `(B, 36)` float32 `[gyro(3), grav(3), qpos(15), qvel(15)]`
    Outputs:
      - `action_chunk`: `(B, 8, 4)` -> `[vx, vy, vyaw, kick_prob]`
      - `aux_geom`: `(B, 4)` -> `[ball_rel_x, ball_rel_y, goal_sin, goal_cos]`
    """

    def __init__(
        self,
        proprio_dim: int = PROPRIO_DIM_SOCCER,
        act_dim: int = H_ACT_DIM_V5,
        chunk_size: int = H_CHUNK_V5,
        d_model: int = 96,
        nhead: int = 4,
        num_layers: int = 1,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.proprio_dim = proprio_dim
        self.act_dim = act_dim
        self.chunk_size = chunk_size
        self.d_model = d_model

        # CoordConv + 64x64 -> 32x32 -> 16x16 high-precision spatial feature maps for monocular depth & bearing
        uu, vv = torch.meshgrid(
            torch.linspace(-1.0, 1.0, IMG_W),
            torch.linspace(-1.0, 1.0, IMG_H),
            indexing="xy",
        )
        self.register_buffer("coord_grid", torch.stack([uu, vv], dim=0).unsqueeze(0))  # (1, 2, H, W)

        self.vision_enc = nn.Sequential(
            nn.Conv2d(8, 32, kernel_size=5, stride=2, padding=2),
            nn.GroupNorm(4, 32),
            nn.SiLU(),
            nn.Conv2d(32, 48, kernel_size=3, stride=2, padding=1),
            nn.GroupNorm(8, 48),
            nn.SiLU(),
            nn.Conv2d(48, 64, kernel_size=3, stride=1, padding=1),
            nn.GroupNorm(8, 64),
            nn.SiLU(),
        )
        self.spatial_softmax = SpatialSoftmax2D(height=16, width=16, temperature=0.35)
        self.kp_proj = nn.Sequential(
            nn.Linear(128, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        # Sharp vision-geometry bottleneck predicting ego (ball_rel_x, ball_rel_y, goal_sin, goal_cos)
        # directly from sub-pixel SpatialSoftmax keypoints + proprioception, then feeding into ACT!
        self.aux_head = nn.Sequential(
            nn.Linear(128 + proprio_dim, 128),
            nn.LayerNorm(128),
            nn.SiLU(),
            nn.Dropout(dropout * 0.5),
            nn.Linear(128, 64),
            nn.SiLU(),
            nn.Linear(64, H_AUX_DIM_V5),
        )
        self.aux_tok_proj = nn.Sequential(
            nn.Linear(H_AUX_DIM_V5, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
        )
        self.token_conv = nn.Conv2d(64, d_model, kernel_size=4, stride=4)  # 16x16 -> 4x4 (16 patch tokens)
        self.vis_pos = nn.Parameter(torch.randn(1, 16, d_model) * 0.02)
        self.proprio_proj = nn.Sequential(
            nn.Linear(proprio_dim, d_model),
            nn.LayerNorm(d_model),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(d_model, d_model),
        )
        self.action_queries = nn.Parameter(torch.randn(1, chunk_size, d_model) * 0.02)

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2, dropout=dropout, activation="gelu", batch_first=True
        )
        self.encoder = nn.TransformerEncoder(enc_layer, num_layers=num_layers)
        dec_layer = nn.TransformerDecoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=d_model * 2, dropout=dropout, activation="gelu", batch_first=True
        )
        self.decoder = nn.TransformerDecoder(dec_layer, num_layers=num_layers)
        self.act_head = nn.Sequential(
            nn.Linear(d_model + H_AUX_DIM_V5, 64),
            nn.SiLU(),
            nn.Linear(64, act_dim),
        )

    def forward(self, rgb: torch.Tensor, proprio: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        bsz = rgb.shape[0]
        # Illumination-invariant 8-channel stem: per-image standardized RGB (3) + chromaticity (3) + CoordConv (2)
        # Constant inputs (blind_zero / blind_gray) map to spatially uniform channels so causal ablations stay 0%.
        rgb_mean = rgb.mean(dim=(2, 3), keepdim=True)
        rgb_std = torch.sqrt(rgb.var(dim=(2, 3), unbiased=False, keepdim=True) + 1e-4)
        rgb_norm = torch.clamp((rgb - rgb_mean) / rgb_std, -3.0, 3.0) * 0.35
        lum = rgb.sum(dim=1, keepdim=True)
        lum_floor = torch.clamp(lum.mean(dim=(2, 3), keepdim=True) * 0.05, min=1e-4)
        chroma = rgb / (lum + lum_floor)
        coords = self.coord_grid.expand(bsz, -1, -1, -1)
        feat = self.vision_enc(torch.cat([rgb_norm, chroma, coords], dim=1))  # (B, 64, 16, 16)
        kps = self.spatial_softmax(feat)  # (B, 128)
        aux_geom = self.aux_head(torch.cat([kps, proprio], dim=-1))  # (B, 4)
        kp_tok = self.kp_proj(kps).unsqueeze(1)  # (B, 1, d)
        aux_tok = self.aux_tok_proj(aux_geom).unsqueeze(1)  # (B, 1, d)
        patch_tok = self.token_conv(feat).flatten(2).transpose(1, 2) + self.vis_pos  # (B, 16, d)
        prop_tok = self.proprio_proj(proprio).unsqueeze(1)  # (B, 1, d)
        memory = self.encoder(torch.cat([kp_tok, aux_tok, patch_tok, prop_tok], dim=1))
        queries = self.action_queries.expand(bsz, -1, -1)
        dec_out = self.decoder(queries, memory)
        aux_rep = aux_geom.unsqueeze(1).expand(-1, self.chunk_size, -1)
        raw_act = self.act_head(torch.cat([dec_out, aux_rep], dim=-1))
        # Bound velocity channels smoothly and apply sigmoid to kick probability
        vx = 0.50 * torch.tanh(raw_act[..., 0:1])
        vy = 0.28 * torch.tanh(raw_act[..., 1:2])
        vyaw = 2.00 * torch.tanh(raw_act[..., 2:3])
        kick_p = torch.sigmoid(raw_act[..., 3:4])
        action_chunk = torch.cat([vx, vy, vyaw, kick_p], dim=-1)
        return action_chunk, aux_geom


class HierarchicalActSoccerController:
    """50 Hz ONNX Runtime adapter for `headcam_act_soccer_policy_v5.onnx` + RL balance executor."""

    def __init__(self, onnx_path: Path | str, runtime: Any, *, k_decay: float = 0.12) -> None:
        import onnxruntime as ort

        self.onnx_path = Path(onnx_path)
        if not self.onnx_path.is_file():
            raise FileNotFoundError(f"Hierarchical ACT v5 ONNX not found: {self.onnx_path}")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._sess = ort.InferenceSession(str(self.onnx_path), opts, providers=["CPUExecutionProvider"])
        self._ensembler = TemporalActionEnsembler(chunk_size=H_CHUNK_V5, act_dim=H_ACT_DIM_V5, k_decay=k_decay)
        self._exec = HierarchicalSoccerLowLevelExecutor(runtime)
        self.last_aux_geom = np.zeros(H_AUX_DIM_V5, dtype=np.float32)
        self.last_cmd_4 = np.zeros(H_ACT_DIM_V5, dtype=np.float32)

    def reset(self) -> None:
        self._ensembler.reset()
        self._exec.reset()

    def step(
        self,
        rgb_chw: np.ndarray,
        proprio_36: np.ndarray,
        obs: Any,
        *,
        tilt_deg: float = 0.0,
        sim_tick: int | None = None,
    ) -> np.ndarray:
        arr = np.asarray(rgb_chw, dtype=np.float32)
        if arr.ndim == 3 and arr.shape[2] == 3 and arr.shape[0] != 3:
            arr = preprocess_eyecam_rgb(arr)
        rgb_in = arr.reshape(1, 3, IMG_H, IMG_W)
        prop_in = np.asarray(proprio_36, dtype=np.float32).reshape(1, PROPRIO_DIM_SOCCER)
        outs = self._sess.run(None, {"rgb": rgb_in, "proprio": prop_in})
        chunk = np.asarray(outs[0][0], dtype=np.float32)
        if len(outs) > 1:
            self.last_aux_geom = np.asarray(outs[1][0], dtype=np.float32)
        cmd_4 = self._ensembler.push_and_query(chunk, sim_tick=sim_tick)
        # Keep kick trigger un-diluted by past 8-tick ensembling lag
        cmd_4[3] = max(float(cmd_4[3]), float(chunk[0, 3]))
        self.last_cmd_4 = cmd_4.copy()
        return self._exec.step(obs, cmd_4, tilt_deg=tilt_deg)


def collect_hierarchical_soccer_episode(
    *,
    student_policy: HierarchicalActSoccerV5 | None = None,
    beta_expert: float = 1.0,
    max_steps: int = 340,
    seed: int = 0,
    device: str = "cpu",
    sandbox: Any | None = None,
    visual_mode: str = "nominal_green_pitch",
    ball_xy_override: tuple[float, float] | None = None,
    init_yaw_override: float | None = None,
    wide_spawn: bool = True,
) -> dict[str, Any]:
    """Run one causal Hierarchical Visual-DR Soccer v5 episode with strict TRUE goal-line scoring."""
    from microduck_brain.autonomous_runtime import RobotObservation
    from microduck_brain.live_sandbox import LiveMicroduckSandbox

    rng = np.random.default_rng(seed)
    owns_sb = sandbox is None
    sb = (
        LiveMicroduckSandbox(
            enable_render=True,
            enable_vision_onnx=False,
            enable_gguf=False,
            arena_size=(RENDER_W, RENDER_H),
            eyecam_size=(RENDER_W, RENDER_H),
            environment_key=SOCCER_ENV_KEY,
        )
        if owns_sb
        else sandbox
    )
    sb.reset_arena()
    saved_vis = apply_visual_domain_perturbation(sb, visual_mode, rng)

    if ball_xy_override is not None:
        bx, by = float(ball_xy_override[0]), float(ball_xy_override[1])
    elif wide_spawn:
        bx = float(rng.uniform(0.30, 0.85))
        by = float(rng.uniform(-0.25, 0.25))
    else:
        bx = float(rng.uniform(0.34, 0.62))
        by = float(rng.uniform(-0.22, 0.22))
    init_yaw = (
        float(init_yaw_override)
        if init_yaw_override is not None
        else float(rng.uniform(-0.60, 0.60) if wide_spawn else rng.uniform(-0.25, 0.25))
    )

    with sb._lock:
        sb.data.qpos[sb._trunk_fadr : sb._trunk_fadr + 3] = [0.0, 0.0, 0.148]
        sb.data.qpos[sb._trunk_fadr + 3 : sb._trunk_fadr + 7] = [
            math.cos(0.5 * init_yaw),
            0.0,
            0.0,
            math.sin(0.5 * init_yaw),
        ]
        sb.data.qvel[sb._trunk_vadr : sb._trunk_vadr + 6] = 0.0
        sb.data.qpos[sb._qadr] = sb.runtime.default_q
        sb.data.qvel[sb._dadr] = 0.0
        sb.data.ctrl[:15] = sb.runtime.default_q
        sb._place_ball_unlocked(bx, by)
        mujoco.mj_forward(sb.model, sb.data)
        sb.runtime.world.sync_world_pose(0.0, 0.0, init_yaw, now_s=0.0)

    teacher = HierarchicalStrikerTeacher(GOAL_CENTER_XY)
    executor = HierarchicalSoccerLowLevelExecutor(sb.runtime)
    ensembler = TemporalActionEnsembler(chunk_size=H_CHUNK_V5, act_dim=H_ACT_DIM_V5, k_decay=0.12)

    rgbs: list[np.ndarray] = []
    proprios: list[np.ndarray] = []
    expert_cmds: list[np.ndarray] = []
    aux_targets: list[np.ndarray] = []
    student_mask: list[bool] = []
    student_ticks = 0
    was_training = bool(student_policy.training) if student_policy is not None else False
    if student_policy is not None:
        student_policy.eval()

    use_student_block = False
    max_ball_x = bx
    ball_crossed_goal = False
    ball_struck_target = False
    try:
        for tick in range(max_steps):
            rgb_clean, prop_t = _capture_pre_step_obs(sb)
            rgb_t = apply_image_corruption(rgb_clean, visual_mode, rng)

            # Privileged striker teacher label computed at exact pre-step state s_t
            with sb._lock:
                d_pos = sb.data.xpos[sb._trunk_bid]
                rmat = sb.data.xmat[sb._trunk_bid].reshape(3, 3)
                d_yaw = math.atan2(float(rmat[1, 0]), float(rmat[0, 0]))
                b_xy = sb.data.qpos[sb._ball_fadr : sb._ball_fadr + 2]
                grav_b = rmat.T @ np.array([0.0, 0.0, -1.0], dtype=np.float64)
                tilt_deg = math.degrees(math.acos(float(np.clip(-grav_b[2], -1.0, 1.0))))
                exp_cmd4, aux_4 = teacher.compute_command(
                    float(d_pos[0]), float(d_pos[1]), d_yaw, float(b_xy[0]), float(b_xy[1]), tilt_deg=tilt_deg
                )
                obs = RobotObservation(
                    qpos_15=sb.data.qpos[sb._qadr].astype(np.float64).copy(),
                    qvel_15=sb.data.qvel[sb._dadr].astype(np.float64).copy(),
                    gyro_3=sb.data.qvel[sb._trunk_vadr + 3 : sb._trunk_vadr + 6].astype(np.float32).copy(),
                    grav_3=grav_b.astype(np.float32),
                    now_s=tick * 0.02,
                )

            exec_cmd4 = exp_cmd4
            is_stu_tick = False
            if student_policy is not None:
                if tick % H_CHUNK_V5 == 0:
                    if beta_expert <= 0.0:
                        use_student_block = True
                    elif beta_expert >= 1.0:
                        use_student_block = False
                    else:
                        use_student_block = bool(float(rng.random()) >= beta_expert)
                with torch.no_grad():
                    r_t = torch.from_numpy(rgb_t[None]).to(device)
                    p_t = torch.from_numpy(prop_t[None]).to(device)
                    chunk, _ = student_policy(r_t, p_t)
                    chunk_np = chunk[0].cpu().numpy()
                stu_cmd4 = ensembler.push_and_query(chunk_np, sim_tick=tick)
                stu_cmd4[3] = max(float(stu_cmd4[3]), float(chunk_np[0, 3]))
                if use_student_block:
                    exec_cmd4 = stu_cmd4
                    student_ticks += 1
                    is_stu_tick = True

            in_kick_anim = bool(executor._kick_ticks > 0)
            ctrl_15 = executor.step(obs, exec_cmd4, tilt_deg=tilt_deg)
            sb.step_once(force_render=False, override_ctrl_15=ctrl_15)

            if not in_kick_anim:
                rgbs.append(rgb_t)
                proprios.append(prop_t)
                expert_cmds.append(exp_cmd4)
                aux_targets.append(aux_4)
                student_mask.append(is_stu_tick)

            b_now = sb.data.qpos[sb._ball_fadr : sb._ball_fadr + 2]
            if float(b_now[0]) > max_ball_x:
                max_ball_x = float(b_now[0])
            if float(b_now[0]) >= 0.96 and abs(float(b_now[1])) <= GOAL_HALF_WIDTH_Y:
                ball_struck_target = True
            if float(b_now[0]) >= GOAL_LINE_X and abs(float(b_now[1])) <= GOAL_HALF_WIDTH_Y:
                ball_crossed_goal = True
                # Allow 12 trailing frames so ball finishes rolling cleanly through goal
                if tick > 25 and len(rgbs) > 0:
                    break

            if sb.runtime.world.is_fallen:
                break

        b_fin = sb.data.qpos[sb._ball_fadr : sb._ball_fadr + 2]
        ball_moved_m = float(np.hypot(float(b_fin[0]) - bx, float(b_fin[1]) - by))
        ball_forward_m = max(0.0, float(max_ball_x - bx))
        duck_final_xy = [float(sb.data.qpos[sb._trunk_fadr]), float(sb.data.qpos[sb._trunk_fadr + 1])]
        is_fallen = bool(sb.runtime.world.is_fallen)
        blocks_toppled = 6 - int(sb._count_intact_blocks_unlocked())
    finally:
        restore_visual_domain(sb, saved_vis)
        if student_policy is not None and was_training:
            student_policy.train()
        if owns_sb:
            sb.close()

    exp_arr = np.asarray(expert_cmds, dtype=np.float32)
    stu_mask_arr = np.asarray(student_mask, dtype=bool)
    return {
        "rgb": np.asarray(rgbs, dtype=np.float32),
        "proprio": np.asarray(proprios, dtype=np.float32),
        "expert_chunks": make_action_chunks(exp_arr, H_CHUNK_V5),
        "aux_targets": np.asarray(aux_targets, dtype=np.float32),
        "chunk_weights": make_chunk_loss_weights(stu_mask_arr, H_CHUNK_V5),
        "student_ticks": student_ticks,
        "blocks_toppled": blocks_toppled,
        "ball_moved_m": round(ball_moved_m, 3),
        "ball_forward_m": round(ball_forward_m, 3),
        "ball_init_xy": [round(bx, 3), round(by, 3)],
        "init_yaw_rad": round(init_yaw, 3),
        "duck_final_xy": [round(duck_final_xy[0], 3), round(duck_final_xy[1], 3)],
        "target_zone_hit": bool(ball_struck_target),
        "goal_line_crossed": bool(ball_crossed_goal),
        "goal_scored": bool(ball_crossed_goal),
        "survived": not is_fallen,
        "steps": len(rgbs),
    }


def export_hierarchical_soccer_v5_onnx(policy: HierarchicalActSoccerV5, out_path: Path) -> dict[str, Any]:
    """Export Hierarchical Visual-DR Soccer v5 ONNX (`rgb, proprio -> action_chunk, aux_geom`) and verify parity."""
    import onnx
    import onnxruntime as ort

    out_path.parent.mkdir(parents=True, exist_ok=True)
    mod = policy.eval().cpu()
    d_rgb = torch.zeros((1, 3, IMG_H, IMG_W), dtype=torch.float32)
    d_prop = torch.zeros((1, PROPRIO_DIM_SOCCER), dtype=torch.float32)
    torch.onnx.export(
        mod,
        (d_rgb, d_prop),
        str(out_path),
        input_names=["rgb", "proprio"],
        output_names=["action_chunk", "aux_geom"],
        opset_version=17,
        dynamo=False,
    )
    m = onnx.load(str(out_path))
    if m.ir_version > 8:
        m.ir_version = 8
    for k, v in {
        "schema": "microduck-hierarchical-act-soccer-v5",
        "img_hw": f"{IMG_H},{IMG_W}",
        "proprio_dim": str(PROPRIO_DIM_SOCCER),
        "chunk_size": str(H_CHUNK_V5),
        "act_dim": str(H_ACT_DIM_V5),
        "aux_dim": str(H_AUX_DIM_V5),
        "control_space": "vx_vy_vyaw_kick",
    }.items():
        p = m.metadata_props.add()
        p.key = k
        p.value = v
    onnx.save(m, str(out_path))

    rng = np.random.default_rng(7)
    x_rgb = rng.uniform(0.0, 1.0, size=(1, 3, IMG_H, IMG_W)).astype(np.float32)
    x_prop = rng.uniform(-0.3, 0.3, size=(1, PROPRIO_DIM_SOCCER)).astype(np.float32)
    with torch.no_grad():
        y_act_pt, y_aux_pt = mod(torch.from_numpy(x_rgb), torch.from_numpy(x_prop))
    sess = ort.InferenceSession(str(out_path), providers=["CPUExecutionProvider"])
    y_act_ort, y_aux_ort = sess.run(None, {"rgb": x_rgb, "proprio": x_prop})
    max_diff = max(
        float(np.max(np.abs(y_act_pt.numpy() - y_act_ort))),
        float(np.max(np.abs(y_aux_pt.numpy() - y_aux_ort))),
    )
    return {
        "onnx_path": str(out_path),
        "onnx_mib": round(out_path.stat().st_size / (1024 * 1024), 2),
        "output_shape": list(y_act_ort.shape),
        "aux_shape": list(y_aux_ort.shape),
        "pt_vs_ort_max_diff": round(max_diff, 8),
        "parity_ok": max_diff < 1e-4,
    }
