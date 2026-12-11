"""
Qwen Computer Agent - task state model
======================================

The data model for one task: where it is in its lifecycle, what its subgoals
are, what it has already seen on screen, and how much of its budget is gone.

This lives apart from agent_step28.py because it is pure state. It reaches into
nothing but the standard library, which makes it the part most worth being able
to read and test on its own.

    TaskStatus    the lifecycle: PENDING / ACTIVE / DONE / FAILED and friends
    Subgoal       one planned step and its full execution record
    ScreenState   one remembered screen signature, never the image itself
    TaskState     the whole task: plan, counters, screen memory, timeouts

The orchestrator that drives all of this, TaskEngine, is deliberately NOT here.
It calls the planner, the screen observer, the verifier, the recovery
strategies, the safety layer and the log, so moving it out would mean importing
two dozen functions back out of agent_step28 while agent_step28 imports
TaskEngine from here. That is a circular import. Untangling it properly means
injecting those dependencies rather than importing them, which is a larger
change than relocating code and deserves its own review.

Extracted verbatim from agent_step28.py section 17. The code below the
configure() helper is unchanged; only this docstring, the imports and the
configure() shim were added.
"""

import time
from collections import deque
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional

# Resolved by agent_step28 from the environment and passed in through
# configure(), so this module never has to import the main file to read them.
# The defaults match agent_step28's own values.
MAX_STEPS_PER_SUBGOAL = 8
MAX_SCREEN_HISTORY = 12
TASK_TIMEOUT_SECONDS = 600


def configure(max_steps_per_subgoal=None, max_screen_history=None,
              task_timeout_seconds=None) -> None:
    """
    Adopt the limits the rest of the agent actually resolved.

    These are environment-overridable in agent_step28 (QWEN_AGENT_TASK_TIMEOUT
    and friends). Passing the resolved values in keeps one source of truth
    while leaving this module free of configuration logic.
    """
    global MAX_STEPS_PER_SUBGOAL, MAX_SCREEN_HISTORY, TASK_TIMEOUT_SECONDS
    if max_steps_per_subgoal is not None:
        MAX_STEPS_PER_SUBGOAL = max_steps_per_subgoal
    if max_screen_history is not None:
        MAX_SCREEN_HISTORY = max_screen_history
    if task_timeout_seconds is not None:
        TASK_TIMEOUT_SECONDS = task_timeout_seconds


class TaskStatus:
    IDLE = "IDLE"
    PLANNING = "PLANNING"
    EXECUTING = "EXECUTING"
    VERIFYING = "VERIFYING"
    RECOVERING = "RECOVERING"
    WAITING = "WAITING"
    COMPLETED = "COMPLETED"
    FAILED = "FAILED"
    UNVERIFIED = "UNVERIFIED"
    INTERRUPTED = "INTERRUPTED"


@dataclass
class Subgoal:
    """Phase 3: one subgoal carries its own full execution record."""
    index: int
    instruction: str
    status: str = "PENDING"      # PENDING / ACTIVE / DONE / FAILED
    attempts: int = 0
    note: str = ""

    # A pre-decided action, filled in when the planner emitted an action the
    # agent could validate. action_name == "" means "no action was provided",
    # in which case the vision model decides as it always has. This is what
    # lets a known request skip the model entirely: the planner has already
    # said exactly what to do, so there is nothing left to look at a screenshot
    # for.
    action_name: str = ""
    action_params: Dict[str, Any] = field(default_factory=dict)

    expected_result: str = ""
    max_attempts: int = MAX_STEPS_PER_SUBGOAL
    last_action: str = "NONE"
    last_action_result: str = ""
    verification: Dict[str, Any] = field(default_factory=dict)
    recovery_count: int = 0
    recovery_log: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    started_at: float = 0.0
    finished_at: float = 0.0

    def elapsed(self) -> float:
        if not self.started_at:
            return 0.0
        end = self.finished_at or time.time()
        return max(0.0, end - self.started_at)

    def describe_for_log(self) -> str:
        return f"{self.index}. {self.instruction}"


@dataclass
class ScreenState:
    """Phase 3 screen memory entry. Only a small hash is kept, never the image."""
    signature: str
    timestamp: float
    subgoal: int = 0
    action: str = "NONE"
    verified: bool = False
    changed: bool = True

    def age(self) -> float:
        return time.time() - self.timestamp


@dataclass
class TaskState:
    command: str
    goal: str = ""
    plan: List[Subgoal] = field(default_factory=list)
    current_step: int = 1
    status: str = TaskStatus.IDLE

    completed_steps: List[str] = field(default_factory=list)
    failed_steps: List[str] = field(default_factory=list)
    retry_count: int = 0
    last_action: str = "NONE"
    expected_result: str = ""
    last_verification: Dict[str, Any] = field(default_factory=dict)
    current_screen: Any = None
    total_actions: int = 0
    failed_routes: List[str] = field(default_factory=list)
    cancelled_actions: List[str] = field(default_factory=list)
    loop_warning: str = ""
    last_action_result: str = ""
    direct_mode: bool = False
    planner_ok: bool = True
    started_at: float = field(default_factory=time.time)
    finished_at: float = 0.0

    # Phase 3 additions.
    screen_history: deque = field(default_factory=lambda: deque(maxlen=MAX_SCREEN_HISTORY))
    recovery_history: List[str] = field(default_factory=list)
    errors: List[str] = field(default_factory=list)
    completion_doubts: int = 0
    uncorroborated_successes: int = 0
    timeouts: int = 0
    # Signatures whose outcome could not be established. A non-repeatable
    # action in this set must never be automatically replayed.
    unknown_outcomes: int = 0
    unknown_signatures: set = field(default_factory=set)

    @property
    def current_subgoal(self) -> Optional[Subgoal]:
        for subgoal in self.plan:
            if subgoal.index == self.current_step:
                return subgoal
        return None

    def next_pending(self) -> Optional[Subgoal]:
        for subgoal in self.plan:
            if subgoal.status == "PENDING":
                return subgoal
        return None

    def pending_steps(self) -> List[Subgoal]:
        return [subgoal for subgoal in self.plan
                if subgoal.status in ("PENDING", "ACTIVE")]

    def all_done(self) -> bool:
        return bool(self.plan) and all(
            subgoal.status == "DONE" for subgoal in self.plan
        )

    def elapsed(self) -> float:
        end = self.finished_at or time.time()
        return max(0.0, end - self.started_at)

    def time_remaining(self) -> float:
        return max(0.0, TASK_TIMEOUT_SECONDS - self.elapsed())

    def timed_out(self) -> bool:
        return self.elapsed() > TASK_TIMEOUT_SECONDS

    def verification_summary(self) -> str:
        if not self.last_verification:
            return "nothing verified yet"
        status = str(self.last_verification.get("status") or "").upper()
        if status in ("SUCCESS", "FAILURE", "UNKNOWN"):
            verdict = status.lower()
        else:
            verdict = ("success" if self.last_verification.get("success")
                       else "failure")
        reason = self.last_verification.get("reason", "")
        return f"{verdict} - {reason}"

    def summary(self) -> str:
        return (
            f"status={self.status} step={self.current_step}/{len(self.plan)} "
            f"actions={self.total_actions} retries={self.retry_count} "
            f"elapsed={self.elapsed():.0f}s"
        )


# ============================================================
# 18. COMMAND MANAGER (voice) - NEWEST COMMAND WINS
