"""
Action latching and event-driven replanning for Tier 2/3.
Prevents policy flip-flopping at state boundaries while guaranteeing immediate
STOP/ESTOP preemption, bounded max_ticks watchdog release, and exception-safe cleanup.
"""

from __future__ import annotations

from enum import Enum
from typing import Callable, Mapping, Optional


class SkillStatus(Enum):
    RUNNING = "RUNNING"
    SUCCESS = "SUCCESS"
    FAILURE = "FAILURE"


PREEMPT_INTENTS = frozenset({"STOP", "ESTOP", "EMERGENCY_STOP", "HALT"})


class SkillLatch:
    """
    Executes and latches active skills until completion, failure, STOP/ESTOP preemption, or watchdog timeout.
    """

    def __init__(
        self,
        skills: Mapping[str, Callable[[], SkillStatus]],
        *,
        max_ticks: int = 500,
    ):
        self.skills = dict(skills)
        self.active_skill_name: Optional[str] = None
        self.max_ticks = max(1, int(max_ticks))
        self._active_ticks: int = 0
        self.last_abort_reason: str = ""

    def execute_tick(self, requested_intent: str) -> SkillStatus:
        """
        Executes one control cycle of the active skill.
        STOP / ESTOP ALWAYS preempts any latched skill immediately.
        """
        req_upper = str(requested_intent or "").strip().upper()
        if req_upper in PREEMPT_INTENTS:
            if self.active_skill_name is not None:
                self.abort_active(reason=f"preempted_by_{req_upper}")
            if requested_intent in self.skills:
                try:
                    return self.skills[requested_intent]()
                except Exception:
                    return SkillStatus.FAILURE
            return SkillStatus.SUCCESS

        if self.active_skill_name is None:
            if requested_intent not in self.skills:
                return SkillStatus.FAILURE
            self.active_skill_name = requested_intent
            self._active_ticks = 0
            self.last_abort_reason = ""

        if self._active_ticks >= self.max_ticks:
            self.abort_active(reason="watchdog_max_ticks_exceeded")
            return SkillStatus.FAILURE

        self._active_ticks += 1
        try:
            status = self.skills[self.active_skill_name]()
        except Exception:
            self.abort_active(reason="skill_exception")
            return SkillStatus.FAILURE

        if status in (SkillStatus.SUCCESS, SkillStatus.FAILURE):
            self.active_skill_name = None
            self._active_ticks = 0

        return status

    def abort_active(self, reason: str = "external_abort") -> None:
        """Forces release of the currently latched skill on interrupt."""
        self.active_skill_name = None
        self._active_ticks = 0
        self.last_abort_reason = str(reason)
