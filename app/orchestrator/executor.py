"""
app/orchestrator/executor.py

Parallel task executor with semaphore-based concurrency control.

Responsible for:
    - Running multiple Research agent tasks concurrently
    - Enforcing the ``MAX_CONCURRENT_RESEARCH_TASKS`` semaphore limit
    - Capturing individual task failures without aborting the whole run
    - Aggregating results and reporting per-task status
"""

from __future__ import annotations

import asyncio
from dataclasses import dataclass, field
from typing import Any

from app.agents.researcher import ResearchAgent
from app.core.config import get_settings
from app.core.logger import get_logger
from app.core.schemas import AgentName, PlannerTask, ResearchFinding, WorkflowState
from app.memory.cache import ResearchCache
from app.memory.supabase_store import SupabaseStore
from app.tools.scraper import WebScraper
from app.tools.web_search import WebSearchTool

logger = get_logger(__name__)


@dataclass
class TaskExecutionResult:
    """Result of executing a single research task."""

    task: PlannerTask
    finding: ResearchFinding | None = None
    error: str | None = None
    success: bool = False

    def __post_init__(self) -> None:
        self.success = self.finding is not None and self.error is None


@dataclass
class ExecutionSummary:
    """Aggregated results from a parallel research execution batch."""

    total: int
    successful: int
    failed: int
    findings: list[ResearchFinding] = field(default_factory=list)
    errors: list[dict[str, str]] = field(default_factory=list)

    @classmethod
    def from_results(cls, results: list[TaskExecutionResult]) -> "ExecutionSummary":
        findings = [r.finding for r in results if r.finding is not None]
        errors = [
            {"task": r.task.title, "error": r.error or "unknown"}
            for r in results
            if not r.success
        ]
        return cls(
            total=len(results),
            successful=len(findings),
            failed=len(errors),
            findings=findings,
            errors=errors,
        )


class ParallelExecutor:
    """
    Executes multiple research tasks in parallel with concurrency control.

    Uses ``asyncio.gather()`` with a shared semaphore to limit the number
    of concurrent LLM + web requests.

    Args:
        max_concurrent: Maximum number of tasks running simultaneously.
                        Defaults to ``MAX_CONCURRENT_RESEARCH_TASKS`` from config.
        store:          Optional Supabase store for status updates.
    """

    def __init__(
        self,
        max_concurrent: int | None = None,
        store: SupabaseStore | None = None,
    ) -> None:
        settings = get_settings()
        self._max_concurrent = max_concurrent or settings.max_concurrent_research_tasks
        self._semaphore = asyncio.Semaphore(self._max_concurrent)
        self._store = store

        # Shared tool instances — reused across all tasks in this batch
        self._scraper = WebScraper(max_concurrent=self._max_concurrent * 2)
        self._search = WebSearchTool()

    async def execute_research_batch(
        self,
        tasks: list[PlannerTask],
        state: WorkflowState,
        cache: ResearchCache,
    ) -> ExecutionSummary:
        """
        Execute all research tasks in parallel and collect results.

        Args:
            tasks:  List of ``PlannerTask`` objects from the Planner.
            state:  Current workflow state.
            cache:  Per-run cache shared across all tasks.

        Returns:
            ``ExecutionSummary`` with all findings and any per-task errors.
        """
        run_id = state.run_id

        logger.info(
            "parallel_execution_started",
            run_id=run_id,
            task_count=len(tasks),
            max_concurrent=self._max_concurrent,
        )

        # Sort by priority (highest first)
        sorted_tasks = sorted(tasks, key=lambda t: t.priority, reverse=True)

        # Launch all tasks concurrently
        coroutines = [
            self._execute_single(task=task, state=state, cache=cache)
            for task in sorted_tasks
        ]
        results: list[TaskExecutionResult] = await asyncio.gather(
            *coroutines, return_exceptions=False
        )

        summary = ExecutionSummary.from_results(results)

        logger.info(
            "parallel_execution_completed",
            run_id=run_id,
            total=summary.total,
            successful=summary.successful,
            failed=summary.failed,
        )

        if summary.errors:
            logger.warning(
                "some_tasks_failed",
                run_id=run_id,
                errors=summary.errors,
            )

        return summary

    async def _execute_single(
        self,
        task: PlannerTask,
        state: WorkflowState,
        cache: ResearchCache,
    ) -> TaskExecutionResult:
        """
        Execute a single research task within the concurrency semaphore.

        Never raises — returns a ``TaskExecutionResult`` with error info on failure.
        """
        async with self._semaphore:
            run_id = state.run_id

            # Create a fresh Research agent (stateless, cheap to instantiate)
            agent = ResearchAgent(
                scraper=self._scraper,
                search=self._search,
            )

            # Update task status in DB
            if self._store:
                await self._store.update_task_status(task.id, "in_progress")

            try:
                logger.info(
                    "task_execution_started",
                    run_id=run_id,
                    task_id=task.id,
                    task_title=task.title,
                    priority=task.priority,
                )

                finding = await agent.research(task=task, state=state, cache=cache)

                if self._store:
                    await self._store.save_finding(finding)
                    await self._store.update_task_status(task.id, "completed")

                logger.info(
                    "task_execution_completed",
                    run_id=run_id,
                    task_id=task.id,
                    confidence=finding.confidence_score,
                )

                return TaskExecutionResult(task=task, finding=finding)

            except Exception as exc:
                error_msg = f"{type(exc).__name__}: {str(exc)}"
                logger.error(
                    "task_execution_failed",
                    run_id=run_id,
                    task_id=task.id,
                    task_title=task.title,
                    error=error_msg,
                )

                if self._store:
                    await self._store.update_task_status(task.id, "failed")

                return TaskExecutionResult(task=task, error=error_msg)
