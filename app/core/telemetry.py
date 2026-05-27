"""
app/core/telemetry.py

Enhanced in-process telemetry collector.

v2 Additions:
    - Model usage breakdown (per-model call counts and token totals)
    - Estimated cost tracking (using approximate OpenRouter pricing)
    - Timeline event log (timestamped stage transitions)
    - P50/P95 latency computation
    - Rich summary dict for the /telemetry endpoint

All metrics are emitted as structured log events AND accumulated in an
in-memory store queryable by the orchestrator for WorkflowState updates.

For production deployments, plug in OpenTelemetry exporters here.
"""

from __future__ import annotations

import asyncio
import statistics
import time
from collections import defaultdict
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, AsyncGenerator

from app.core.logger import get_logger
from app.core.schemas import AgentName

logger = get_logger(__name__)

# ── Approximate token cost rates (USD per 1K tokens) ────────────────────────
# Source: OpenRouter pricing as of 2024. Update as needed.
_MODEL_COST_RATES: dict[str, dict[str, float]] = {
    "google/gemini-2.5-flash-preview":    {"prompt": 0.000075, "completion": 0.0003},
    "google/gemini-2.0-flash-exp:free":   {"prompt": 0.0,      "completion": 0.0},
    "google/gemini-flash-1.5":            {"prompt": 0.000075, "completion": 0.0003},
    "meta-llama/llama-3.1-8b-instruct:free": {"prompt": 0.0,   "completion": 0.0},
    "anthropic/claude-3.5-sonnet":        {"prompt": 0.003,     "completion": 0.015},
    "openai/gpt-4o":                      {"prompt": 0.0025,    "completion": 0.01},
    "openai/gpt-4o-mini":                 {"prompt": 0.00015,   "completion": 0.0006},
    "mistralai/mixtral-8x22b-instruct":   {"prompt": 0.0009,    "completion": 0.0009},
    # Default fallback rate
    "__default__":                         {"prompt": 0.001,     "completion": 0.002},
}

def _estimate_cost(model: str, prompt_tokens: int, completion_tokens: int) -> float:
    """Return estimated cost in USD for an LLM call."""
    rates = _MODEL_COST_RATES.get(model, _MODEL_COST_RATES["__default__"])
    cost = (prompt_tokens / 1000 * rates["prompt"]) + (completion_tokens / 1000 * rates["completion"])
    return round(cost, 8)


# ── Data Structures ───────────────────────────────────────────────────────────


@dataclass
class ModelUsageMetrics:
    """Per-model aggregated usage within a run."""

    model: str
    call_count: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    estimated_cost_usd: float = 0.0
    latencies_ms: list[float] = field(default_factory=list)
    failure_count: int = 0

    @property
    def total_tokens(self) -> int:
        return self.prompt_tokens + self.completion_tokens

    @property
    def p50_latency_ms(self) -> float:
        if not self.latencies_ms:
            return 0.0
        return round(statistics.median(self.latencies_ms), 2)

    @property
    def p95_latency_ms(self) -> float:
        if not self.latencies_ms:
            return 0.0
        sorted_lats = sorted(self.latencies_ms)
        idx = int(len(sorted_lats) * 0.95)
        return round(sorted_lats[min(idx, len(sorted_lats) - 1)], 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "call_count": self.call_count,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "total_tokens": self.total_tokens,
            "estimated_cost_usd": round(self.estimated_cost_usd, 6),
            "p50_latency_ms": self.p50_latency_ms,
            "p95_latency_ms": self.p95_latency_ms,
            "failure_count": self.failure_count,
        }


@dataclass
class TimelineEvent:
    """A single timestamped execution event in the workflow timeline."""

    timestamp: str
    run_id: str
    agent: str
    stage: str
    event: str  # "started" | "completed" | "failed"
    elapsed_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "timestamp": self.timestamp,
            "run_id": self.run_id,
            "agent": self.agent,
            "stage": self.stage,
            "event": self.event,
            "elapsed_ms": self.elapsed_ms,
            **self.metadata,
        }


@dataclass
class AgentMetrics:
    """Accumulated metrics for a single agent within one workflow run."""

    agent: str
    run_id: str
    llm_calls: int = 0
    total_prompt_tokens: int = 0
    total_completion_tokens: int = 0
    total_retries: int = 0
    total_latency_ms: float = 0.0
    latencies_ms: list[float] = field(default_factory=list)
    errors: int = 0

    @property
    def total_tokens(self) -> int:
        return self.total_prompt_tokens + self.total_completion_tokens

    @property
    def average_latency_ms(self) -> float:
        if self.llm_calls == 0:
            return 0.0
        return self.total_latency_ms / self.llm_calls

    @property
    def p50_latency_ms(self) -> float:
        if not self.latencies_ms:
            return 0.0
        return round(statistics.median(self.latencies_ms), 2)

    @property
    def p95_latency_ms(self) -> float:
        if not self.latencies_ms:
            return 0.0
        sorted_lats = sorted(self.latencies_ms)
        idx = int(len(sorted_lats) * 0.95)
        return round(sorted_lats[min(idx, len(sorted_lats) - 1)], 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "agent": self.agent,
            "run_id": self.run_id,
            "llm_calls": self.llm_calls,
            "total_prompt_tokens": self.total_prompt_tokens,
            "total_completion_tokens": self.total_completion_tokens,
            "total_tokens": self.total_tokens,
            "total_retries": self.total_retries,
            "total_latency_ms": round(self.total_latency_ms, 2),
            "average_latency_ms": round(self.average_latency_ms, 2),
            "p50_latency_ms": self.p50_latency_ms,
            "p95_latency_ms": self.p95_latency_ms,
            "errors": self.errors,
        }


@dataclass
class RunMetrics:
    """Aggregated metrics for an entire workflow run."""

    run_id: str
    by_agent: dict[str, AgentMetrics] = field(default_factory=dict)
    by_model: dict[str, ModelUsageMetrics] = field(default_factory=dict)
    timeline: list[TimelineEvent] = field(default_factory=list)
    start_time: float = field(default_factory=time.monotonic)

    @property
    def total_tokens(self) -> int:
        return sum(m.total_tokens for m in self.by_agent.values())

    @property
    def total_llm_calls(self) -> int:
        return sum(m.llm_calls for m in self.by_agent.values())

    @property
    def total_retries(self) -> int:
        return sum(m.total_retries for m in self.by_agent.values())

    @property
    def total_estimated_cost_usd(self) -> float:
        return round(sum(m.estimated_cost_usd for m in self.by_model.values()), 6)

    @property
    def elapsed_seconds(self) -> float:
        return round(time.monotonic() - self.start_time, 2)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_id": self.run_id,
            "total_tokens": self.total_tokens,
            "total_llm_calls": self.total_llm_calls,
            "total_retries": self.total_retries,
            "total_estimated_cost_usd": self.total_estimated_cost_usd,
            "elapsed_seconds": self.elapsed_seconds,
            "by_agent": {k: v.to_dict() for k, v in self.by_agent.items()},
            "by_model": {k: v.to_dict() for k, v in self.by_model.items()},
            "timeline": [e.to_dict() for e in self.timeline],
        }


# ── Telemetry Registry ────────────────────────────────────────────────────────


class TelemetryCollector:
    """
    Thread-safe in-memory telemetry collector with enhanced model tracking.

    A single instance is shared application-wide via ``get_telemetry()``.
    """

    def __init__(self) -> None:
        self._runs: dict[str, RunMetrics] = {}
        self._lock = asyncio.Lock()

    def _get_or_create_run(self, run_id: str) -> RunMetrics:
        if run_id not in self._runs:
            self._runs[run_id] = RunMetrics(run_id=run_id)
        return self._runs[run_id]

    def _get_or_create_agent(self, run_id: str, agent: str) -> AgentMetrics:
        run = self._get_or_create_run(run_id)
        if agent not in run.by_agent:
            run.by_agent[agent] = AgentMetrics(agent=agent, run_id=run_id)
        return run.by_agent[agent]

    def _get_or_create_model(self, run_id: str, model: str) -> ModelUsageMetrics:
        run = self._get_or_create_run(run_id)
        if model not in run.by_model:
            run.by_model[model] = ModelUsageMetrics(model=model)
        return run.by_model[model]

    async def record_llm_call(
        self,
        *,
        run_id: str,
        agent: str,
        model: str,
        prompt_tokens: int,
        completion_tokens: int,
        latency_ms: float,
        retries: int = 0,
        used_fallback: bool = False,
    ) -> None:
        """Record a completed LLM invocation with cost estimation."""
        cost = _estimate_cost(model, prompt_tokens, completion_tokens)

        async with self._lock:
            # Per-agent metrics
            agent_metrics = self._get_or_create_agent(run_id, agent)
            agent_metrics.llm_calls += 1
            agent_metrics.total_prompt_tokens += prompt_tokens
            agent_metrics.total_completion_tokens += completion_tokens
            agent_metrics.total_latency_ms += latency_ms
            agent_metrics.latencies_ms.append(latency_ms)
            agent_metrics.total_retries += retries

            # Per-model metrics
            model_metrics = self._get_or_create_model(run_id, model)
            model_metrics.call_count += 1
            model_metrics.prompt_tokens += prompt_tokens
            model_metrics.completion_tokens += completion_tokens
            model_metrics.estimated_cost_usd += cost
            model_metrics.latencies_ms.append(latency_ms)

        logger.info(
            "llm_call_recorded",
            run_id=run_id,
            agent=agent,
            model=model,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            latency_ms=round(latency_ms, 2),
            estimated_cost_usd=cost,
            retries=retries,
            used_fallback=used_fallback,
        )

    async def record_error(self, *, run_id: str, agent: str, error: str) -> None:
        """Record an agent-level error."""
        async with self._lock:
            metrics = self._get_or_create_agent(run_id, agent)
            metrics.errors += 1

        logger.error("agent_error_recorded", run_id=run_id, agent=agent, error=error)

    async def record_model_failure(
        self,
        *,
        run_id: str,
        agent: str,
        model: str,
        error: str,
    ) -> None:
        """Record a failed LLM invocation."""
        async with self._lock:
            # Per-agent metrics
            agent_metrics = self._get_or_create_agent(run_id, agent)
            agent_metrics.errors += 1

            # Per-model metrics
            model_metrics = self._get_or_create_model(run_id, model)
            model_metrics.failure_count += 1

        logger.info(
            "llm_call_failed_recorded",
            run_id=run_id,
            agent=agent,
            model=model,
            error=error,
        )

    async def record_timeline_event(
        self,
        *,
        run_id: str,
        agent: str,
        stage: str,
        event: str,
        elapsed_ms: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Record a stage transition in the workflow timeline."""
        te = TimelineEvent(
            timestamp=datetime.now(timezone.utc).isoformat(),
            run_id=run_id,
            agent=agent,
            stage=stage,
            event=event,
            elapsed_ms=round(elapsed_ms, 2),
            metadata=metadata or {},
        )
        async with self._lock:
            run = self._get_or_create_run(run_id)
            run.timeline.append(te)

    def get_run_metrics(self, run_id: str) -> RunMetrics | None:
        return self._runs.get(run_id)

    def get_all_runs(self) -> list[dict[str, Any]]:
        return [rm.to_dict() for rm in self._runs.values()]

    def get_run_summary(self, run_id: str) -> dict[str, Any] | None:
        """Return a rich summary dict for the /telemetry/{run_id} endpoint."""
        run = self._runs.get(run_id)
        if run is None:
            return None
        return run.to_dict()


# ── Singleton ─────────────────────────────────────────────────────────────────

_collector: TelemetryCollector | None = None


def get_telemetry() -> TelemetryCollector:
    """Return the application-wide telemetry collector singleton."""
    global _collector
    if _collector is None:
        _collector = TelemetryCollector()
    return _collector


# ── Context Manager ────────────────────────────────────────────────────────────


@asynccontextmanager
async def timed_agent_stage(
    run_id: str, agent: str, stage: str
) -> AsyncGenerator[None, None]:
    """
    Async context manager that logs and records the duration of an agent stage.

    Emits timeline events for visualization support.

    Usage::

        async with timed_agent_stage(run_id, "writer", "draft_generation"):
            draft = await writer.generate(...)
    """
    start = time.perf_counter()
    telemetry = get_telemetry()

    await telemetry.record_timeline_event(
        run_id=run_id, agent=agent, stage=stage, event="started"
    )
    logger.info("stage_started", run_id=run_id, agent=agent, stage=stage)

    try:
        yield
    except Exception as exc:
        elapsed = (time.perf_counter() - start) * 1000
        await telemetry.record_timeline_event(
            run_id=run_id,
            agent=agent,
            stage=stage,
            event="failed",
            elapsed_ms=elapsed,
            metadata={"error": str(exc)},
        )
        logger.error(
            "stage_failed",
            run_id=run_id,
            agent=agent,
            stage=stage,
            elapsed_ms=round(elapsed, 2),
            error=str(exc),
        )
        await telemetry.record_error(run_id=run_id, agent=agent, error=str(exc))
        raise
    else:
        elapsed = (time.perf_counter() - start) * 1000
        await telemetry.record_timeline_event(
            run_id=run_id,
            agent=agent,
            stage=stage,
            event="completed",
            elapsed_ms=elapsed,
        )
        logger.info(
            "stage_completed",
            run_id=run_id,
            agent=agent,
            stage=stage,
            elapsed_ms=round(elapsed, 2),
        )
