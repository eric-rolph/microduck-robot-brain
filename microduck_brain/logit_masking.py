"""
Dynamic logit masking for precondition & hardware safety enforcement (NumPy-first, Torch-optional).
Sets the logits of physically invalid or unsafe actions to -inf prior to sampling,
running cleanly on 1 GB RK3566/CM4 SBCs with zero PyTorch dependency while transparently
supporting PyTorch tensors when installed.
"""

from __future__ import annotations

import math
from typing import Any, Mapping

import numpy as np

SAFE_FALLBACK_ACTIONS = frozenset({"STOP", "WAIT", "IDLE", "CROUCH", "SAFE_CROUCH"})


def _is_torch_tensor(obj: Any) -> bool:
    return type(obj).__module__.startswith("torch") and hasattr(obj, "detach") and hasattr(obj, "clone")


def mask_invalid_actions(
    logits: Any,
    token_to_action: Mapping[int, str],
    world_state: Mapping[str, Any],
    pickup_distance_threshold: float = 0.3,
) -> Any:
    """
    Sets logits of physically invalid or unsafe actions to -inf based on current WorldState.

    Safety & precondition rules:
    - If is_brownout_risk, is_fallen, is_thermal_critical, or cliff_detected:
      mask ALL locomotion/manipulation/acrobatic actions (only STOP/WAIT/IDLE/CROUCH remain finite).
    - PICKUP requires ball_visible=True and finite distance <= pickup_distance_threshold.
    - APPROACH requires ball_visible=True and finite distance > pickup_distance_threshold.
    - NORMAL_PACE and FAST_PACE are masked if stability == 'LOW'.
    - RETURN requires target in possession (ball_grasped=True).
    - Guarantees at least one safe token remains finite (preventing all--inf softmax NaN).
    """
    is_torch = _is_torch_tensor(logits)
    if is_torch:
        arr = logits.detach().cpu().numpy().astype(np.float64, copy=True)
    else:
        arr = np.asarray(logits, dtype=np.float64).copy()

    ball_visible = bool(world_state.get("ball_visible", False))
    raw_dist = world_state.get("distance", float("inf"))
    try:
        distance = float(raw_dist)
    except (TypeError, ValueError):
        distance = float("nan")
    dist_finite = math.isfinite(distance)
    stability = str(world_state.get("stability", "HIGH")).upper()
    ball_grasped = bool(world_state.get("ball_grasped", False))

    hard_safety_lockout = bool(
        world_state.get("is_brownout_risk", False)
        or world_state.get("is_fallen", False)
        or world_state.get("is_thermal_critical", False)
        or world_state.get("cliff_detected", False)
    )

    safe_token_ids: list[int] = []
    for token_id, action in token_to_action.items():
        action_upper = str(action).upper().strip()
        if action_upper in SAFE_FALLBACK_ACTIONS:
            safe_token_ids.append(token_id)

        if hard_safety_lockout and action_upper not in SAFE_FALLBACK_ACTIONS:
            arr[..., token_id] = float("-inf")
            continue

        if action_upper == "PICKUP":
            if (not ball_visible) or (not dist_finite) or (distance > pickup_distance_threshold):
                arr[..., token_id] = float("-inf")

        elif action_upper == "APPROACH":
            if (not ball_visible) or (not dist_finite) or (distance <= pickup_distance_threshold):
                arr[..., token_id] = float("-inf")

        elif action_upper in ("NORMAL_PACE", "FAST_PACE"):
            if stability == "LOW":
                arr[..., token_id] = float("-inf")

        elif action_upper == "RETURN":
            if not ball_grasped:
                arr[..., token_id] = float("-inf")

        elif action_upper in ("SOMERSAULT", "ROULADE", "KICK", "KICK_BALL", "SPIN"):
            if stability != "HIGH":
                arr[..., token_id] = float("-inf")

    # Guarantee at least one finite logit along the last axis to prevent all--inf softmax NaN
    if arr.size > 0:
        all_masked = ~np.any(np.isfinite(arr), axis=-1)
        if np.any(all_masked):
            fallback_tid = safe_token_ids[0] if safe_token_ids else 0
            arr[all_masked, fallback_tid] = 0.0

    if is_torch:
        import torch

        return torch.as_tensor(arr, dtype=logits.dtype, device=logits.device)
    return arr.astype(np.asarray(logits).dtype if hasattr(logits, "dtype") else np.float32)
