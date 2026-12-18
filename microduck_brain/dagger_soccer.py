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
    """Lightweight sim-to-real brightness, contrast, and sensor-noise augmentation on `(B, 3, H, W)` in [0, 1]."""
    bsz = rgb.shape[0]
    dev = rgb.device
    bright = 0.85 + 0.30 * torch.rand((bsz, 1, 1, 1), device=dev)
    contrast = 0.85 + 0.30 * torch.rand((bsz, 1, 1, 1), device=dev)
    mean = rgb.mean(dim=(2, 3), keepdim=True)
    out = (rgb - mean) * contrast + mean * bright
    out = out + torch.randn_like(out) * 0.02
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
        "goal_scored": bool(blocks_toppled >= 1 or ball_crossed_goal),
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
