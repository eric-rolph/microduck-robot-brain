"""Robocurve Inspect Robots embodiment adapters & benchmark tasks for Pollen Robotics Microduck.

Exposes two conformant Inspect Robots embodiments sharing morphology ``pollen-microduck-14dof``:
  * ``microduck-sim-vel`` (``MicroduckSimEmbodiment``): Real 50 Hz BAM M6 MuJoCo physics
    simulator driven at 10 Hz high-level command cadence (vx, vy, vyaw + 4D head pose)
    via Pollen's official ``velstand.onnx`` / ``ball_kick_left.onnx`` policies.
  * ``microduck-robotd`` (``MicroduckRobotdEmbodiment``): Physical robot adapter wrapping
    ``PollenRobotdClient`` (daemon-v0.24+ JSON-RPC over Unix/TCP socket) with human
    gamepad yield protection (``is_pad_driving``) and pre-flight ``robot.health`` checks.

Plus ``MicroduckSoccerTask`` and ``MicroduckSoccerPolicy`` so end-to-end auditable
``inspect_robots.eval.eval()`` runs work out of the box with zero extra setup.
"""

from .embodiment import (
    MicroduckRobotdEmbodiment,
    MicroduckSimEmbodiment,
    MicroduckSoccerPolicy,
    make_microduck_soccer_task,
)

__all__ = [
    "MicroduckSimEmbodiment",
    "MicroduckRobotdEmbodiment",
    "MicroduckSoccerPolicy",
    "make_microduck_soccer_task",
]
