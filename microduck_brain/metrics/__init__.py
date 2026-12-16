"""Whole-body legged locomotion mechanics and control-theoretic diagnostics."""

from .locomotion import (
    EpisodeLocomotionSummary,
    LocomotionMetricsComputer,
    LocomotionStepMetrics,
    convex_hull_2d,
    signed_distance_to_polygon,
)

__all__ = [
    "EpisodeLocomotionSummary",
    "LocomotionMetricsComputer",
    "LocomotionStepMetrics",
    "convex_hull_2d",
    "signed_distance_to_polygon",
]
