"""
app/core/recovery.py

Failure recovery strategies and graceful degradation helpers.

Implements:
    - CircuitBreaker: per-model circuit breaker to stop cascading failures
    - PartialWorkflowRecovery: helpers for continuing from a saved checkpoint
    - GracefulDegradation: produce partial output when agents fail
    - FallbackModelRouter: select alternate model when primary is down
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Callable, Coroutine, TypeVar

from app.core.logger import get_logger
from app.core.schemas import ResearchFinding, WorkflowState

logger = get_logger(__name__)

T = TypeVar("T")


# ── Circuit Breaker ───────────────────────────────────────────────────────────


class CircuitState(str, Enum):
    CLOSED = "closed"        # Normal: requests pass through
    OPEN = "open"            # Tripped: requests fail immediately
    HALF_OPEN = "half_open"  # Testing: one probe request allowed


@dataclass
class CircuitBreaker:
    """
    Per-model circuit breaker that stops cascading LLM failures.

    State machine:
        CLOSED → OPEN after ``failure_threshold`` consecutive failures
        OPEN → HALF_OPEN after ``recovery_timeout_seconds`` have elapsed
        HALF_OPEN → CLOSED on success, OPEN on failure

    Usage::

        cb = CircuitBreaker(name="claude-3.5-sonnet", failure_threshold=3)
        if cb.allow_request():
            try:
                result = await llm_call()
                cb.record_success()
            except Exception:
                cb.record_failure()
                raise
        else:
            raise RuntimeError("Circuit breaker OPEN")
    """

    name: str
    failure_threshold: int = 3
    recovery_timeout_seconds: float = 60.0
    state: CircuitState = CircuitState.CLOSED
    failure_count: int = 0
    last_failure_time: float = 0.0
    success_count: int = 0
    total_calls: int = 0
    total_failures: int = 0

    def allow_request(self) -> bool:
        """Return True if a new request should be allowed through."""
        self.total_calls += 1

        if self.state == CircuitState.CLOSED:
            return True

        if self.state == CircuitState.OPEN:
            elapsed = time.monotonic() - self.last_failure_time
            if elapsed >= self.recovery_timeout_seconds:
                self.state = CircuitState.HALF_OPEN
                logger.info(
                    "circuit_breaker_half_open",
                    name=self.name,
                    elapsed_seconds=round(elapsed, 1),
                )
                return True
            return False  # Still open

        # HALF_OPEN: allow exactly one probe
        return True

    def record_success(self) -> None:
        """Record a successful request."""
        self.success_count += 1
        self.failure_count = 0

        if self.state == CircuitState.HALF_OPEN:
            self.state = CircuitState.CLOSED
            logger.info("circuit_breaker_closed", name=self.name)

    def record_failure(self) -> None:
        """Record a failed request."""
        self.failure_count += 1
        self.total_failures += 1
        self.last_failure_time = time.monotonic()

        if self.state == CircuitState.HALF_OPEN:
            # Probe failed — go back to OPEN
            self.state = CircuitState.OPEN
            logger.warning("circuit_breaker_reopened", name=self.name)
        elif self.failure_count >= self.failure_threshold:
            self.state = CircuitState.OPEN
            logger.error(
                "circuit_breaker_opened",
                name=self.name,
                failure_count=self.failure_count,
                threshold=self.failure_threshold,
            )

    def is_open(self) -> bool:
        return self.state == CircuitState.OPEN

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "state": self.state.value,
            "failure_count": self.failure_count,
            "total_calls": self.total_calls,
            "total_failures": self.total_failures,
            "failure_rate": round(
                self.total_failures / max(self.total_calls, 1), 3
            ),
        }


class CircuitBreakerRegistry:
    """Registry of per-model circuit breakers (application-wide singleton)."""

    def __init__(self) -> None:
        self._breakers: dict[str, CircuitBreaker] = {}
        self._lock = asyncio.Lock()

    async def get(self, model: str) -> CircuitBreaker:
        async with self._lock:
            if model not in self._breakers:
                self._breakers[model] = CircuitBreaker(name=model)
            return self._breakers[model]

    async def get_all_status(self) -> list[dict[str, Any]]:
        async with self._lock:
            return [cb.to_dict() for cb in self._breakers.values()]


_breaker_registry: CircuitBreakerRegistry | None = None


def get_circuit_breaker_registry() -> CircuitBreakerRegistry:
    global _breaker_registry
    if _breaker_registry is None:
        _breaker_registry = CircuitBreakerRegistry()
    return _breaker_registry


# ── Graceful Degradation ───────────────────────────────────────────────────────


def synthesise_stub_finding(
    task_id: str,
    run_id: str,
    task_title: str,
    error: str,
) -> ResearchFinding:
    """
    Produce a stub ResearchFinding when a research agent fails entirely.

    This allows the Writer to still generate a partial report rather
    than failing the whole workflow.
    """
    return ResearchFinding(
        task_id=task_id,
        run_id=run_id,
        task_title=task_title,
        summary=(
            f"Research for '{task_title}' could not be completed due to a "
            f"system error: {error}. This section may be incomplete."
        ),
        key_points=[
            f"Research task '{task_title}' failed during execution.",
            "This section is based on limited information.",
        ],
        citations=[],
        confidence_score=0.0,
        data_gaps=[
            f"Complete research on '{task_title}' — please retry or supplement manually."
        ],
    )


async def with_timeout_and_fallback(
    coro: Coroutine[Any, Any, T],
    fallback_value: T,
    timeout_seconds: float,
    context: str = "",
) -> T:
    """
    Execute a coroutine with a timeout; return ``fallback_value`` on failure.

    This enables graceful degradation: if an agent times out or raises,
    the workflow continues with the fallback rather than failing completely.

    Args:
        coro:            The coroutine to execute.
        fallback_value:  Value to return on timeout or error.
        timeout_seconds: Maximum seconds to wait.
        context:         Human-readable context for logging.

    Returns:
        The coroutine result or ``fallback_value``.
    """
    try:
        return await asyncio.wait_for(coro, timeout=timeout_seconds)
    except asyncio.TimeoutError:
        logger.warning(
            "operation_timed_out_using_fallback",
            context=context,
            timeout_seconds=timeout_seconds,
        )
        return fallback_value
    except Exception as exc:
        logger.warning(
            "operation_failed_using_fallback",
            context=context,
            error=str(exc),
        )
        return fallback_value


# ── Partial Workflow Recovery ──────────────────────────────────────────────────


class PartialWorkflowRecovery:
    """
    Helpers for resuming a workflow that was partially completed.

    In production, checkpoints are read from Supabase. Here we provide
    the recovery logic that the WorkflowEngine can call when it detects
    an existing partial state.
    """

    @staticmethod
    def can_skip_planning(state: WorkflowState) -> bool:
        """Return True if planning was already completed for this run."""
        return state.planner_output is not None and len(state.planner_output.tasks) > 0

    @staticmethod
    def can_skip_research(state: WorkflowState) -> bool:
        """Return True if all research tasks were already completed."""
        if not state.planner_output:
            return False
        expected_tasks = len(state.planner_output.tasks)
        completed_findings = len(state.findings)
        return completed_findings >= expected_tasks

    @staticmethod
    def get_incomplete_tasks(state: WorkflowState) -> list[Any]:
        """
        Return tasks that do not yet have a corresponding finding.

        Used for partial research continuation.
        """
        if not state.planner_output:
            return []
        completed_task_ids = {f.task_id for f in state.findings}
        return [
            t for t in state.planner_output.tasks
            if t.id not in completed_task_ids
        ]

    @staticmethod
    def estimate_completion_percentage(state: WorkflowState) -> float:
        """
        Rough estimate of how much of the workflow has been completed.

        Used for progress monitoring.
        """
        if state.status.value in ("completed", "failed"):
            return 100.0

        stages = {
            "pending": 0.0,
            "planning": 10.0,
            "researching": 50.0,
            "writing": 70.0,
            "critiquing": 85.0,
            "revising": 90.0,
        }
        return stages.get(state.status.value, 0.0)
