"""Turnkey Google Colab GPU Runner: Iterative DAgger + ACT Visuomotor Soccer v4 (`64x64` RGB).

Includes:
  - True causal DAgger rollouts (student drives `mj_step` via `override_ctrl_15`)
  - RGB photometric augmentation for sim-to-real transfer
  - Train/validation split with best-validation checkpoint selection
  - Mandatory closed-loop pixel-only (`beta_expert = 0.0`) evaluation logged to JSON

Fast CPU-only local contract smoke test:
    python scripts/colab_dagger_act_soccer_v4.py --smoke-test
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import os
from pathlib import Path
import sys
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from microduck_brain.dagger_soccer import (
    ActVisuomotorSoccerPolicy,
    augment_rgb_photometric,
    collect_dagger_rollout_episode,
    evaluate_pixel_only_closed_loop,
    export_act_soccer_onnx,
)


def train_dagger_act(
    *,
    out_dir: Path,
    rounds: int = 6,
    episodes_per_round: int = 24,
    max_steps_per_ep: int = 260,
    train_epochs_per_round: int = 16,
    batch_size: int = 64,
    eval_episodes: int = 20,
    eval_max_steps: int = 280,
    device: str = "cpu",
    upload_hf: bool = False,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    from microduck_brain.dagger_soccer import RENDER_H, RENDER_W, SOCCER_ENV_KEY
    from microduck_brain.live_sandbox import LiveMicroduckSandbox

    shared_sb = LiveMicroduckSandbox(
        enable_render=True,
        enable_vision_onnx=False,
        enable_gguf=False,
        arena_size=(RENDER_W, RENDER_H),
        eyecam_size=(RENDER_W, RENDER_H),
        environment_key=SOCCER_ENV_KEY,
    )
    policy = ActVisuomotorSoccerPolicy().to(device)
    opt = torch.optim.AdamW(policy.parameters(), lr=3e-4, weight_decay=1e-4)

    trn_rgb: list[np.ndarray] = []
    trn_prop: list[np.ndarray] = []
    trn_chunks: list[np.ndarray] = []
    trn_weights: list[np.ndarray] = []
    val_rgb: list[np.ndarray] = []
    val_prop: list[np.ndarray] = []
    val_chunks: list[np.ndarray] = []

    try:
        # Strictly disjoint, STATIONARY held-out validation pool collected once before Round 0
        # (n_fixed_val=6 gives stable val_l1 across wide ball-spawn & initial-yaw randomization!)
        n_fixed_val = 6 if episodes_per_round >= 6 else 1
        for vi in range(n_fixed_val):
            val_ep = collect_dagger_rollout_episode(
                student_policy=None, beta_expert=1.0, max_steps=max_steps_per_ep, seed=77777 + vi, device=device, sandbox=shared_sb
            )
            val_rgb.append(np.clip(np.rint(val_ep["rgb"] * 255.0), 0.0, 255.0).astype(np.uint8))
            val_prop.append(val_ep["proprio"])
            val_chunks.append(val_ep["expert_chunks"])
        x_val_rgb = np.concatenate(val_rgb, axis=0)
        x_val_prop = np.concatenate(val_prop, axis=0)
        y_val_chk = np.concatenate(val_chunks, axis=0)
        del val_rgb, val_prop, val_chunks
        print(
            f"[DAgger-ACT] Fixed val pool ready ({n_fixed_val} eps, {len(x_val_rgb)} transitions) "
            f"env={SOCCER_ENV_KEY} render={RENDER_W}x{RENDER_H} device={device}",
            flush=True,
        )

        round_logs: list[dict[str, Any]] = []
        best_val_loss = float("inf")
        best_closed_loop_score = -float("inf")
        best_state = copy.deepcopy(policy.state_dict())

        for r in range(rounds):
            beta = float(0.65 ** r) if r > 0 else 1.0
            ep_toppled = []
            ep_steps = 0
            ep_stu_ticks = 0
            for ep_i in range(episodes_per_round):
                ep = collect_dagger_rollout_episode(
                    student_policy=policy if r > 0 else None,
                    beta_expert=beta,
                    max_steps=max_steps_per_ep,
                    seed=r * 1000 + ep_i,
                    device=device,
                    sandbox=shared_sb,
                )
                trn_rgb.append(np.clip(np.rint(ep["rgb"] * 255.0), 0.0, 255.0).astype(np.uint8))
                trn_prop.append(ep["proprio"])
                trn_chunks.append(ep["expert_chunks"])
                trn_weights.append(ep["chunk_weights"])
                ep_toppled.append(ep["blocks_toppled"])
                ep_steps += ep["steps"]
                ep_stu_ticks += ep["student_ticks"]
                if (ep_i + 1) % 8 == 0 or (ep_i + 1) == episodes_per_round:
                    print(f"  [r={r}] collected ep {ep_i+1}/{episodes_per_round} (steps={ep['steps']}, fwd={ep['ball_forward_m']}m)", flush=True)

            x_trn_rgb = np.concatenate(trn_rgb, axis=0)
            x_trn_prop = np.concatenate(trn_prop, axis=0)
            y_trn_chk = np.concatenate(trn_chunks, axis=0)
            w_trn_chk = np.concatenate(trn_weights, axis=0)
            n_total = len(x_trn_rgb)

            rng_shuf = np.random.default_rng(100 + r)
            # Mild cosine LR decay across rounds for tighter late-round DAgger convergence
            lr_r = 3e-4 * (0.35 + 0.65 * 0.5 * (1.0 + float(np.cos(np.pi * r / max(1, rounds - 1)))))
            for pg in opt.param_groups:
                pg["lr"] = lr_r
            policy.train()
            epoch_mean_trn_loss = 0.0
            for _ in range(train_epochs_per_round):
                p_trn = rng_shuf.permutation(n_total)
                ep_loss_sum = 0.0
                ep_samples = 0
                for s in range(0, n_total, batch_size):
                    idx = p_trn[s : s + batch_size]
                    rb = augment_rgb_photometric(torch.from_numpy(x_trn_rgb[idx]).to(device, dtype=torch.float32) * (1.0 / 255.0))
                    pb = torch.from_numpy(x_trn_prop[idx]).to(device)
                    yb = torch.from_numpy(y_trn_chk[idx]).to(device)
                    wb = torch.from_numpy(w_trn_chk[idx]).to(device).unsqueeze(-1)
                    pred = policy(rb, pb)
                    elem_l1 = torch.abs(pred - yb)
                    loss = torch.sum(elem_l1 * wb) / torch.clamp(torch.sum(wb) * pred.shape[-1], min=1.0)
                    opt.zero_grad()
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(policy.parameters(), 2.0)
                    opt.step()
                    bs = len(idx)
                    ep_loss_sum += float(loss.item()) * bs
                    ep_samples += bs
                epoch_mean_trn_loss = ep_loss_sum / max(1, ep_samples)

            del x_trn_rgb, x_trn_prop, y_trn_chk, w_trn_chk
            gc.collect()

            # Mini-batched validation forward pass (zero GPU OOM risk at any dataset scale)
            policy.eval()
            val_loss_sum = 0.0
            val_count = 0
            with torch.no_grad():
                for vs in range(0, len(x_val_rgb), batch_size):
                    vr = torch.from_numpy(x_val_rgb[vs : vs + batch_size]).to(device, dtype=torch.float32) * (1.0 / 255.0)
                    vp = torch.from_numpy(x_val_prop[vs : vs + batch_size]).to(device)
                    vy = torch.from_numpy(y_val_chk[vs : vs + batch_size]).to(device)
                    bs = len(vr)
                    val_loss_sum += float(F.l1_loss(policy(vr, vp), vy).item()) * bs
                    val_count += bs
            val_loss = val_loss_sum / max(1, val_count)
            if val_loss < best_val_loss:
                best_val_loss = val_loss
            # Select best checkpoint via strictly DISJOINT validation seeds (8000+i; never peeks at 9000+i test seeds!)
            probe_eps = max(1, min(6, eval_episodes))
            probe_eval = evaluate_pixel_only_closed_loop(
                policy,
                num_episodes=probe_eps,
                max_steps=min(eval_max_steps, 240),
                seed_offset=8000,
                device=device,
                sandbox=shared_sb,
            )
            cl_score = (
                1.0 * probe_eval["survival_rate"]
                + 2.0 * probe_eval["ball_contact_rate"]
                + 2.0 * probe_eval.get("target_strike_rate", 0.0)
                + 3.0 * probe_eval["goal_rate"]
                + 1.0 * probe_eval.get("mean_ball_forward_m", 0.0)
                - 0.25 * val_loss
            )
            if cl_score > best_closed_loop_score:
                best_closed_loop_score = cl_score
                best_state = copy.deepcopy(policy.state_dict())

            round_logs.append({
                "round": r,
                "beta_expert": round(beta, 3),
                "dataset_transitions": n_total,
                "new_steps": ep_steps,
                "student_driven_ticks": ep_stu_ticks,
                "mean_blocks_toppled": round(float(np.mean(ep_toppled)), 2),
                "train_l1_loss": round(epoch_mean_trn_loss, 5),
                "val_l1_loss": round(val_loss, 5),
                "closed_loop_probe": probe_eval,
                "closed_loop_score": round(cl_score, 4),
            })
            print(
                f"[DAgger-ACT r={r}] N={n_total} beta={beta:.2f} stu_ticks={ep_stu_ticks} "
                f"trn_l1={epoch_mean_trn_loss:.5f} val_l1={val_loss:.5f} cl_score={cl_score:.3f} probe={probe_eval}",
                flush=True,
            )

        del trn_rgb, trn_prop, trn_chunks, trn_weights, x_val_rgb, x_val_prop, y_val_chk
        gc.collect()

        policy.load_state_dict(best_state)
        print(f"[DAgger-ACT eval] Running {eval_episodes}-seed pixel-only student eval...", flush=True)
        closed_loop_eval = evaluate_pixel_only_closed_loop(
            policy, num_episodes=eval_episodes, max_steps=eval_max_steps, seed_offset=9000, beta_expert=0.0, device=device, sandbox=shared_sb
        )
        print(f"[DAgger-ACT eval] Student: {closed_loop_eval}", flush=True)
        print(f"[DAgger-ACT eval] Running {eval_episodes}-seed privileged expert eval...", flush=True)
        expert_baseline_eval = evaluate_pixel_only_closed_loop(
            None, num_episodes=eval_episodes, max_steps=eval_max_steps, seed_offset=9000, beta_expert=1.0, device=device, sandbox=shared_sb
        )
        print(f"[DAgger-ACT eval] Expert: {expert_baseline_eval}", flush=True)
        # Mandatory causal vision ablations (proving closed-loop vision steering, refuting blind open-loop shortcuts!)
        ablation_eps = max(1, min(10, eval_episodes))
        steer_eps = max(1, min(6, eval_episodes))
        print(f"[DAgger-ACT eval] Running 5 causal vision ablations ({ablation_eps}/{steer_eps} eps)...", flush=True)
        blind_zero_eval = evaluate_pixel_only_closed_loop(
            policy,
            num_episodes=ablation_eps,
            max_steps=eval_max_steps,
            seed_offset=9000,
            beta_expert=0.0,
            device=device,
            sandbox=shared_sb,
            rgb_override_mode="zero",
        )
        blind_gray_eval = evaluate_pixel_only_closed_loop(
            policy,
            num_episodes=ablation_eps,
            max_steps=eval_max_steps,
            seed_offset=9000,
            beta_expert=0.0,
            device=device,
            sandbox=shared_sb,
            rgb_override_mode="gray",
        )
        no_ball_eval = evaluate_pixel_only_closed_loop(
            policy,
            num_episodes=steer_eps,
            max_steps=min(eval_max_steps, 180),
            seed_offset=9200,
            beta_expert=0.0,
            device=device,
            sandbox=shared_sb,
            ball_xy_override=(-1.0, -1.0),
            init_yaw_override=0.0,
        )
        steer_right_eval = evaluate_pixel_only_closed_loop(
            policy,
            num_episodes=steer_eps,
            max_steps=min(eval_max_steps, 220),
            seed_offset=9300,
            beta_expert=0.0,
            device=device,
            sandbox=shared_sb,
            ball_xy_override=(0.45, -0.20),
            init_yaw_override=0.0,
        )
        steer_left_eval = evaluate_pixel_only_closed_loop(
            policy,
            num_episodes=steer_eps,
            max_steps=min(eval_max_steps, 220),
            seed_offset=9400,
            beta_expert=0.0,
            device=device,
            sandbox=shared_sb,
            ball_xy_override=(0.45, +0.20),
            init_yaw_override=0.0,
        )
        causal_vision_ablations = {
            "blind_zero_rgb": blind_zero_eval,
            "blind_gray_rgb": blind_gray_eval,
            "no_ball_in_fov": no_ball_eval,
            "lateral_right_by_neg020": steer_right_eval,
            "lateral_left_by_pos020": steer_left_eval,
            "lateral_duck_y_separation_m": round(
                float(steer_left_eval["mean_duck_final_y"] - steer_right_eval["mean_duck_final_y"]), 4
            ),
            "vision_contact_gain_over_blind_zero": round(
                float(closed_loop_eval["ball_contact_rate"] - blind_zero_eval["ball_contact_rate"]), 4
            ),
            "vision_goal_gain_over_blind_zero": round(
                float(closed_loop_eval["goal_rate"] - blind_zero_eval["goal_rate"]), 4
            ),
        }
        print(f"[DAgger-ACT ablations] {json.dumps(causal_vision_ablations)}", flush=True)
    finally:
        shared_sb.close()
    onnx_path = out_dir / "headcam_act_soccer_policy_v4.onnx"
    export_info = export_act_soccer_onnx(policy, onnx_path)
    summary = {
        "device": device,
        "environment": SOCCER_ENV_KEY,
        "render_wh": [RENDER_W, RENDER_H],
        "rounds": rounds,
        "best_val_l1_loss": round(best_val_loss, 5),
        "best_closed_loop_score": round(best_closed_loop_score, 4),
        "round_logs": round_logs,
        "closed_loop_pixel_only_eval": closed_loop_eval,
        "privileged_expert_same_seed_eval": expert_baseline_eval,
        "causal_vision_ablations": causal_vision_ablations,
        "export": export_info,
    }
    (out_dir / "dagger_act_soccer_v4_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    if upload_hf:
        hf_tok = Path("/content/.hf_tok").read_text().strip() if Path("/content/.hf_tok").is_file() else os.environ.get("HF_TOKEN")
        if hf_tok:
            from huggingface_hub import HfApi
            api = HfApi(token=hf_tok)
            api.upload_file(
                path_or_fileobj=str(onnx_path),
                path_in_repo="visuomotor_v4/headcam_act_soccer_policy_v4.onnx",
                repo_id="eric-rolph/microduck-v4-checkpoints",
                repo_type="model",
                commit_message="Upload DAgger+ACT headcam_act_soccer_policy_v4.onnx",
            )
            api.upload_file(
                path_or_fileobj=str(out_dir / "dagger_act_soccer_v4_summary.json"),
                path_in_repo="visuomotor_v4/dagger_act_soccer_v4_summary.json",
                repo_id="eric-rolph/microduck-v4-checkpoints",
                repo_type="model",
                commit_message="Upload DAgger+ACT soccer v4 evaluation summary",
            )
    return summary


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DAgger + ACT Visuomotor Soccer v4 Trainer")
    parser.add_argument("--smoke-test", action="store_true", help="Fast CPU-only 2-round pipeline verification")
    parser.add_argument("--rounds", type=int, default=6)
    parser.add_argument("--episodes", type=int, default=24)
    parser.add_argument("--out-dir", type=Path, default=ROOT / "output" / "dagger_soccer_v4")
    parser.add_argument("--upload-hf", action="store_true")
    args = parser.parse_args(argv)

    if args.smoke_test:
        res = train_dagger_act(
            out_dir=args.out_dir,
            rounds=2,
            episodes_per_round=1,
            max_steps_per_ep=20,
            train_epochs_per_round=2,
            batch_size=16,
            eval_episodes=1,
            eval_max_steps=16,
            device="cpu",
            upload_hf=False,
        )
        print(json.dumps(res, indent=2))
        return 0 if res["export"]["parity_ok"] else 1

    dev = "cuda:0" if torch.cuda.is_available() else "cpu"
    res = train_dagger_act(
        out_dir=args.out_dir,
        rounds=args.rounds,
        episodes_per_round=args.episodes,
        device=dev,
        upload_hf=args.upload_hf,
    )
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
