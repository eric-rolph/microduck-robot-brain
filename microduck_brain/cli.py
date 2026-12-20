"""Console script entrypoints for microduck-brain."""

from __future__ import annotations


def run_physical() -> None:
    import sys

    if "--autonomous" in sys.argv:
        sys.argv.remove("--autonomous")
        from microduck_brain.autonomous_runtime import AutonomousMicroduckRuntime

        rt = AutonomousMicroduckRuntime(enable_duckmotion=True)
        rt.run_physical_loop()
        return
    from scripts.run_physical_microduck import main
    main()


def run_sim() -> None:
    from scripts.run_mujoco_sim import main
    main()


def run_eval() -> None:
    from scripts.run_brain_eval_suite import main
    main()


def check_duck() -> None:
    from scripts.check_physical_duck import main
    main()
