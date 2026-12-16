"""Standardized multi-seed locomotion benchmark suite (`microduck-bench`)."""

from .suite import (
    bootstrap_ci95,
    evaluate_controller,
    format_comparison_latex,
    format_comparison_markdown,
    main,
    run_binary_search_push_envelope,
    run_dr_perturbation_sweep,
    run_velocity_tracking_suite,
)

__all__ = [
    "bootstrap_ci95",
    "evaluate_controller",
    "format_comparison_latex",
    "format_comparison_markdown",
    "main",
    "run_binary_search_push_envelope",
    "run_dr_perturbation_sweep",
    "run_velocity_tracking_suite",
]
