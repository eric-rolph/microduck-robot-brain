"""Verified Gymnasium environments for Pollen Microduck (`15-DOF mouth-v1` / `14-DOF`)."""

from __future__ import annotations

import gymnasium as gym

from .tasks import (
    LocomotionMetricsWrapper,
    MicroduckMotionTrackEnv,
    MicroduckPushRecoveryEnv,
    MicroduckSoccerEnv,
    MicroduckVelocityEnv,
)


def register_microduck_envs() -> None:
    """Register all canonical Microduck environments with `gymnasium.make(...)`."""
    specs = (
        ("MicroduckVelocity-v0", "microduck_brain.envs.tasks:MicroduckVelocityEnv"),
        ("MicroduckPushRecovery-v0", "microduck_brain.envs.tasks:MicroduckPushRecoveryEnv"),
        ("MicroduckMotionTrack-v0", "microduck_brain.envs.tasks:MicroduckMotionTrackEnv"),
        ("MicroduckSoccer-v0", "microduck_brain.envs.tasks:MicroduckSoccerEnv"),
    )
    for env_id, entry_point in specs:
        if env_id not in gym.registry:
            gym.register(id=env_id, entry_point=entry_point)


register_microduck_envs()

__all__ = [
    "LocomotionMetricsWrapper",
    "MicroduckMotionTrackEnv",
    "MicroduckPushRecoveryEnv",
    "MicroduckSoccerEnv",
    "MicroduckVelocityEnv",
    "register_microduck_envs",
]
