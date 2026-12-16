"""DAgger + Action Chunking Transformer (ACT) Visuomotor Soccer v4 Pipeline (`64x64` RGB -> 50 Hz).

Strict causal DAgger invariants (zero dead-code overrides, zero 1-step label shifts):
  1. Pre-step observation `(rgb_t, proprio_t)` is captured strictly BEFORE stepping physics at tick `t`.
  2. Student policy runs in `.eval()` + `torch.no_grad()` mode at EVERY tick `t` so
     `TemporalActionEnsembler.push_and_query(chunk, sim_tick=t)` stays clock-synchronized.
  3. Student actions (`override_ctrl_15`) are injected directly INSIDE `LiveMicroduckSandbox.step_once`
     before `mj_step` so student rollouts genuinely drive state visitation whenever `beta_expert < 1.0`,
     while recording the privileged striker teacher's exact `expert_ctrl_15` computed at state `s_t`.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import io
from pathlib import Path
from typing import Any

import mujoco
import numpy as np
from PIL import Image
import torch
import torch.nn as nn

IMG_H = 64
IMG_W = 64
PROPRIO_DIM_SOCCER = 36  # gyro(3) + grav(3) + qpos(15) + qvel(15)
ACT_DIM_SOCCER = 15
CHUNK_SIZE_SOCCER = 8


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


def _capture_pre_step_obs(sb: Any) -> tuple[np.ndarray, np.ndarray]:
    """Capture causal `(rgb_t, proprio_t)` directly from raw pre-overlay Eye Cam RGB BEFORE stepping physics."""
    with sb._lock:
        sb._init_renderers_if_needed()
        sb._render_frames_unlocked()
        raw_rgb = sb._last_eyecam_raw_rgb.copy() if sb._last_eyecam_raw_rgb is not None else None
        eye_jpg = sb._last_eyecam_jpg
        quat = sb.data.qpos[sb._trunk_fadr + 3 : sb._trunk_fadr + 7].copy()
        gyro = sb.data.qvel[sb._trunk_vadr + 3 : sb._trunk_vadr + 6].astype(np.float32).copy()
        q15 = sb.data.qpos[sb._qadr].astype(np.float32).copy()
        dq15 = sb.data.qvel[sb._dadr].astype(np.float32).copy()

    if raw_rgb is not None:
        im = Image.fromarray(raw_rgb, mode="RGB").resize((IMG_W, IMG_H), Image.BILINEAR)
    else:
        im = Image.open(io.BytesIO(eye_jpg)).convert("RGB").resize((IMG_W, IMG_H), Image.BILINEAR)
    rgb = np.asarray(im, dtype=np.float32).transpose(2, 0, 1) / 255.0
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

    def step(self, rgb_chw: np.ndarray, proprio_36: np.ndarray, *, sim_tick: int | None = None) -> np.ndarray:
        rgb_in = np.asarray(rgb_chw, dtype=np.float32).reshape(1, 3, IMG_H, IMG_W)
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
) -> dict[str, Any]:
    """Collect one strictly causal DAgger episode where student actions genuinely drive `mj_step`."""
    from microduck_brain.live_sandbox import LiveMicroduckSandbox

    rng = np.random.default_rng(seed)
    sb = LiveMicroduckSandbox(
        enable_render=True,
        enable_vision_onnx=False,
        enable_gguf=False,
        arena_size=(160, 120),
        eyecam_size=(IMG_W, IMG_H),
        environment_key="workshop",
    )
    sb.run_research_experiment("striker_drill")
    bx = 0.42 + float(rng.uniform(-0.08, 0.08))
    by = float(rng.uniform(-0.10, 0.10))
    sb.handle_arena_action({"action": "move_ball", "x": bx, "y": by})

    rgbs: list[np.ndarray] = []
    proprios: list[np.ndarray] = []
    expert_acts: list[np.ndarray] = []
    executed_acts: list[np.ndarray] = []
    qpos_trace: list[np.ndarray] = []
    ensembler = TemporalActionEnsembler()
    student_ticks = 0

    was_training = bool(student_policy.training) if student_policy is not None else False
    if student_policy is not None:
        student_policy.eval()

    use_student_block = False
    try:
        for tick in range(max_steps):
            # 1. Capture pre-step observation s_t BEFORE advancing physics
            rgb_t, prop_t = _capture_pre_step_obs(sb)

            # 2. Query student every tick (keeps ensembler clock-locked), using coherent chunk-block mixing
            override_ctrl: np.ndarray | None = None
            if student_policy is not None:
                if tick % CHUNK_SIZE_SOCCER == 0:
                    if beta_expert <= 0.0:
                        use_student_block = True
                    elif beta_expert >= 1.0:
                        use_student_block = False
                    else:
                        use_student_block = bool(float(rng.random()) >= beta_expert)
                with torch.no_grad():
                    r_t = torch.from_numpy(rgb_t[None]).to(device)
                    p_t = torch.from_numpy(prop_t[None]).to(device)
                    chunk = student_policy(r_t, p_t)[0].cpu().numpy()
                stu_act = ensembler.push_and_query(chunk, sim_tick=tick)
                if use_student_block:
                    override_ctrl = stu_act.astype(np.float64)
                    student_ticks += 1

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
            qpos_trace.append(sb.data.qpos[sb._qadr].astype(np.float32).copy())

            if sb.runtime.world.is_fallen:
                break

        final_snap = sb.get_telemetry_snapshot()
        ball_moved_m = float(np.hypot(final_snap["ball_xyz"][0] - bx, final_snap["ball_xyz"][1] - by))
        is_fallen = bool(sb.runtime.world.is_fallen)
    finally:
        if student_policy is not None and was_training:
            student_policy.train()
        sb.close()

    exp_arr = np.asarray(expert_acts, dtype=np.float32)
    return {
        "rgb": np.asarray(rgbs, dtype=np.float32),
        "proprio": np.asarray(proprios, dtype=np.float32),
        "expert_chunks": make_action_chunks(exp_arr, CHUNK_SIZE_SOCCER),
        "executed_actions": np.asarray(executed_acts, dtype=np.float32),
        "qpos_trace": np.asarray(qpos_trace, dtype=np.float32),
        "student_ticks": student_ticks,
        "blocks_toppled": 6 - int(final_snap["tower_intact"]),
        "ball_moved_m": round(ball_moved_m, 3),
        "survived": not is_fallen,
        "steps": len(rgbs),
    }


def evaluate_pixel_only_closed_loop(
    policy: ActVisuomotorSoccerPolicy,
    *,
    num_episodes: int = 4,
    max_steps: int = 120,
    device: str = "cpu",
) -> dict[str, Any]:
    """Evaluate trained pixel-only ACT student closed-loop (`beta_expert = 0.0`, 100% student control)."""
    blocks, survived, ball_moves = [], [], []
    for i in range(num_episodes):
        ep = collect_dagger_rollout_episode(
            student_policy=policy,
            beta_expert=0.0,
            max_steps=max_steps,
            seed=9000 + i,
            device=device,
        )
        blocks.append(ep["blocks_toppled"])
        survived.append(1.0 if ep["survived"] else 0.0)
        ball_moves.append(1.0 if ep["ball_moved_m"] >= 0.06 else 0.0)
    return {
        "episodes": num_episodes,
        "survival_rate": round(float(np.mean(survived)), 4),
        "ball_contact_rate": round(float(np.mean(ball_moves)), 4),
        "mean_blocks_toppled": round(float(np.mean(blocks)), 2),
        "goal_rate": round(float(np.mean([1.0 if b >= 1 else 0.0 for b in blocks])), 4),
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
