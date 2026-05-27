"""
app/memory/supabase_store.py

Async Supabase persistence layer for all workflow state.

Tables managed:
    - runs        : Top-level workflow run records
    - tasks       : Individual research subtasks
    - findings    : Research agent outputs
    - critiques   : Critic agent reviews
    - agent_logs  : Structured execution log entries

All methods are async and use the supabase-py client (which wraps httpx).

Usage::

    store = SupabaseStore()
    await store.create_run(state)
    await store.update_run_status(run_id, WorkflowStatus.COMPLETED)
"""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from supabase import AsyncClient, acreate_client

from app.core.config import get_settings
from app.core.logger import get_logger
from app.core.retry import DB_RETRY_CONFIG, TransientError, async_retry
from app.core.schemas import (
    CriticReview,
    ResearchFinding,
    WorkflowState,
    WorkflowStatus,
)

logger = get_logger(__name__)


class SupabaseStore:
    """
    Async data access layer for Supabase PostgreSQL.

    Designed to be used as a singleton via module-level ``_store`` variable
    and the ``get_store()`` factory function.
    """

    def __init__(self) -> None:
        self._settings = get_settings()
        self._client: AsyncClient | None = None

    async def _get_client(self) -> AsyncClient:
        """Lazily initialise the Supabase async client."""
        if self._client is None:
            self._client = await acreate_client(
                self._settings.supabase_url,
                self._settings.supabase_service_key,
            )
        return self._client

    # ── Run Management ────────────────────────────────────────────────────────

    @async_retry(DB_RETRY_CONFIG)
    async def create_run(self, state: WorkflowState) -> None:
        """
        Insert a new workflow run record.

        Args:
            state: The initial ``WorkflowState`` for this run.
        """
        client = await self._get_client()
        data = {
            "id": state.run_id,
            "query": state.query,
            "status": state.status.value,
            "created_at": state.created_at.isoformat(),
            "metadata": {
                "total_tokens_used": state.total_tokens_used,
                "total_llm_calls": state.total_llm_calls,
            },
        }
        try:
            await client.table("runs").insert(data).execute()
            logger.info("run_created", run_id=state.run_id, query=state.query[:80])
        except Exception as exc:
            logger.error("run_create_failed", run_id=state.run_id, error=str(exc))
            raise TransientError(f"Failed to create run: {exc}") from exc

    @async_retry(DB_RETRY_CONFIG)
    async def update_run_status(
        self,
        run_id: str,
        status: WorkflowStatus,
        *,
        final_report: str | None = None,
        error_message: str | None = None,
        token_usage: int = 0,
        llm_calls: int = 0,
    ) -> None:
        """Update the status (and optionally report/error) of an existing run."""
        client = await self._get_client()
        data: dict[str, Any] = {
            "status": status.value,
        }
        if final_report is not None:
            data["final_report"] = final_report
        if error_message is not None:
            data["error_message"] = error_message
        if status in (WorkflowStatus.COMPLETED, WorkflowStatus.FAILED):
            data["completed_at"] = datetime.now(timezone.utc).isoformat()

        try:
            await client.table("runs").update(data).eq("id", run_id).execute()
            logger.info("run_status_updated", run_id=run_id, status=status.value)
        except Exception as exc:
            logger.error("run_update_failed", run_id=run_id, error=str(exc))
            raise TransientError(f"Failed to update run: {exc}") from exc

    @async_retry(DB_RETRY_CONFIG)
    async def increment_run_telemetry(
        self,
        run_id: str,
        tokens_to_add: int,
        calls_to_add: int,
    ) -> None:
        """
        Atomically increment the telemetry tokens and LLM calls for a run.
        Uses a Postgres stored function (RPC) to bypass race conditions.
        """
        client = await self._get_client()
        try:
            await client.rpc(
                "increment_run_telemetry",
                {
                    "run_id_param": run_id,
                    "tokens_to_add": tokens_to_add,
                    "calls_to_add": calls_to_add,
                },
            ).execute()
            logger.info(
                "run_telemetry_incremented",
                run_id=run_id,
                tokens_added=tokens_to_add,
                calls_added=calls_to_add,
            )
        except Exception as exc:
            logger.error("run_telemetry_increment_failed", run_id=run_id, error=str(exc))
            raise TransientError(f"Failed to increment run telemetry: {exc}") from exc

    @async_retry(DB_RETRY_CONFIG)
    async def get_run(self, run_id: str) -> dict[str, Any] | None:
        """Fetch a single run record by ID."""
        client = await self._get_client()
        try:
            result = (
                await client.table("runs").select("*").eq("id", run_id).execute()
            )
            rows = result.data
            return rows[0] if rows else None
        except Exception as exc:
            logger.error("run_fetch_failed", run_id=run_id, error=str(exc))
            raise TransientError(f"Failed to fetch run: {exc}") from exc

    @async_retry(DB_RETRY_CONFIG)
    async def get_run_lite(self, run_id: str) -> dict[str, Any] | None:
        """
        Fetch a lightweight run record — excludes ``final_report`` and ``query``.

        Used by dashboard fragment pollers that only need status + telemetry
        metadata to keep each polling call cheap (avoids transmitting large
        markdown blobs on every 4-second tick).
        """
        client = await self._get_client()
        try:
            result = (
                await client.table("runs")
                .select("id,status,metadata,created_at,completed_at,error_message")
                .eq("id", run_id)
                .execute()
            )
            rows = result.data
            return rows[0] if rows else None
        except Exception as exc:
            logger.error("run_lite_fetch_failed", run_id=run_id, error=str(exc))
            raise TransientError(f"Failed to fetch run (lite): {exc}") from exc

    # ── Task Management ───────────────────────────────────────────────────────

    @async_retry(DB_RETRY_CONFIG)
    async def save_tasks(self, run_id: str, tasks: list[dict[str, Any]]) -> None:
        """Bulk-insert planner tasks for a run."""
        client = await self._get_client()
        records = [
            {
                "id": t["id"],
                "run_id": run_id,
                "title": t["title"],
                "description": t["description"],
                "status": "pending",
                "priority": t.get("priority", 1),
            }
            for t in tasks
        ]
        try:
            await client.table("tasks").insert(records).execute()
            logger.info("tasks_saved", run_id=run_id, count=len(records))
        except Exception as exc:
            logger.error("tasks_save_failed", run_id=run_id, error=str(exc))
            raise TransientError(f"Failed to save tasks: {exc}") from exc

    @async_retry(DB_RETRY_CONFIG)
    async def update_task_status(self, task_id: str, status: str) -> None:
        """Update the status of a single research task."""
        client = await self._get_client()
        try:
            await (
                client.table("tasks")
                .update({"status": status})
                .eq("id", task_id)
                .execute()
            )
        except Exception as exc:
            logger.warning("task_status_update_failed", task_id=task_id, error=str(exc))

    # ── Findings ──────────────────────────────────────────────────────────────

    @async_retry(DB_RETRY_CONFIG)
    async def save_finding(self, finding: ResearchFinding) -> None:
        """Persist a single research finding."""
        client = await self._get_client()
        data = {
            "id": finding.id,
            "task_id": finding.task_id,
            "run_id": finding.run_id,
            "task_title": finding.task_title,
            "summary": finding.summary,
            "key_points": finding.key_points,
            "citations": [c.model_dump(mode="json") for c in finding.citations],
            "confidence_score": finding.confidence_score,
            "data_gaps": finding.data_gaps,
            "created_at": finding.created_at.isoformat(),
        }
        try:
            await client.table("findings").insert(data).execute()
            logger.info(
                "finding_saved",
                finding_id=finding.id,
                run_id=finding.run_id,
                task=finding.task_title[:60],
            )
        except Exception as exc:
            logger.error("finding_save_failed", finding_id=finding.id, error=str(exc))
            raise TransientError(f"Failed to save finding: {exc}") from exc

    # ── Critiques ─────────────────────────────────────────────────────────────

    @async_retry(DB_RETRY_CONFIG)
    async def save_critique(self, critique: CriticReview) -> None:
        """Persist a critic review."""
        client = await self._get_client()
        data = {
            "id": critique.id,
            "run_id": critique.run_id,
            "revision_number": critique.revision_number,
            "verdict": critique.verdict.value,
            "overall_score": critique.overall_score,
            "issues": [i.model_dump(mode="json") for i in critique.issues],
            "passed": critique.approved,
            "created_at": critique.created_at.isoformat(),
        }
        try:
            await client.table("critiques").insert(data).execute()
            logger.info(
                "critique_saved",
                critique_id=critique.id,
                run_id=critique.run_id,
                verdict=critique.verdict.value,
                score=critique.overall_score,
            )
        except Exception as exc:
            logger.error("critique_save_failed", critique_id=critique.id, error=str(exc))
            raise TransientError(f"Failed to save critique: {exc}") from exc

    # ── Logs ──────────────────────────────────────────────────────────────────

    @async_retry(DB_RETRY_CONFIG)
    async def log_event(
        self,
        *,
        run_id: str,
        agent: str,
        level: str,
        message: str,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Append a structured log event to the agent_logs table."""
        client = await self._get_client()
        data = {
            "run_id": run_id,
            "agent": agent,
            "level": level,
            "message": message,
            "metadata": metadata or {},
            "created_at": datetime.now(timezone.utc).isoformat(),
        }
        try:
            await client.table("agent_logs").insert(data).execute()
        except Exception as exc:
            # Log failures are non-critical; warn but don't raise
            logger.warning("log_event_failed", run_id=run_id, error=str(exc))

    @async_retry(DB_RETRY_CONFIG)
    async def get_runs(self, limit: int = 50) -> list[dict[str, Any]]:
        """Fetch recent workflow runs."""
        client = await self._get_client()
        try:
            result = (
                await client.table("runs")
                .select("*")
                .order("created_at", desc=True)
                .limit(limit)
                .execute()
            )
            return result.data or []
        except Exception as exc:
            logger.error("runs_fetch_failed", error=str(exc))
            raise TransientError(f"Failed to fetch runs: {exc}") from exc

    @async_retry(DB_RETRY_CONFIG)
    async def get_tasks(self, run_id: str) -> list[dict[str, Any]]:
        """Fetch tasks for a specific run."""
        client = await self._get_client()
        try:
            result = (
                await client.table("tasks")
                .select("*")
                .eq("run_id", run_id)
                .order("priority", desc=False)
                .execute()
            )
            return result.data or []
        except Exception as exc:
            logger.error("tasks_fetch_failed", run_id=run_id, error=str(exc))
            raise TransientError(f"Failed to fetch tasks: {exc}") from exc

    @async_retry(DB_RETRY_CONFIG)
    async def get_findings(self, run_id: str) -> list[dict[str, Any]]:
        """Fetch findings for a specific run."""
        client = await self._get_client()
        try:
            result = (
                await client.table("findings")
                .select("*")
                .eq("run_id", run_id)
                .order("created_at", desc=False)
                .execute()
            )
            return result.data or []
        except Exception as exc:
            logger.error("findings_fetch_failed", run_id=run_id, error=str(exc))
            raise TransientError(f"Failed to fetch findings: {exc}") from exc

    @async_retry(DB_RETRY_CONFIG)
    async def get_critiques(self, run_id: str) -> list[dict[str, Any]]:
        """Fetch critiques for a specific run."""
        client = await self._get_client()
        try:
            result = (
                await client.table("critiques")
                .select("*")
                .eq("run_id", run_id)
                .order("revision_number", desc=False)
                .execute()
            )
            return result.data or []
        except Exception as exc:
            logger.error("critiques_fetch_failed", run_id=run_id, error=str(exc))
            raise TransientError(f"Failed to fetch critiques: {exc}") from exc

    @async_retry(DB_RETRY_CONFIG)
    async def get_agent_logs(self, run_id: str) -> list[dict[str, Any]]:
        """Fetch structured execution logs for a specific run."""
        client = await self._get_client()
        try:
            result = (
                await client.table("agent_logs")
                .select("*")
                .eq("run_id", run_id)
                .order("created_at", desc=False)
                .execute()
            )
            return result.data or []
        except Exception as exc:
            logger.error("agent_logs_fetch_failed", run_id=run_id, error=str(exc))
            raise TransientError(f"Failed to fetch agent logs: {exc}") from exc


# ── Singleton ─────────────────────────────────────────────────────────────────

_store: SupabaseStore | None = None


def get_store() -> SupabaseStore:
    """Return the application-wide SupabaseStore singleton."""
    global _store
    if _store is None:
        _store = SupabaseStore()
    return _store
