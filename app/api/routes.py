"""
app/api/routes.py

FastAPI route definitions for the Research Engine REST API.

Endpoints:
    POST /research          — Start a new research workflow
    GET  /research/{run_id} — Poll workflow status and retrieve report
    GET  /health            — Service health check

Design notes:
    - Workflows are started as background tasks (fire-and-forget via asyncio).
    - The in-memory ``_active_workflows`` dict tracks running state objects.
    - For production, replace in-memory tracking with Supabase polling.
    - All responses use Pydantic models for strict typing.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone
from typing import Any

from fastapi import APIRouter, BackgroundTasks, HTTPException, status

from app.core.config import get_settings
from app.core.logger import get_logger
from app.core.recovery import get_circuit_breaker_registry
from app.core.schemas import (
    HealthResponse,
    ResearchRequest,
    ResearchResponse,
    WorkflowState,
    WorkflowStatus,
    WorkflowStatusResponse,
)
from app.core.telemetry import get_telemetry
from app.memory.supabase_store import get_store
from app.orchestrator.graph import build_graph_from_state
from app.orchestrator.workflow import WorkflowEngine

logger = get_logger(__name__)
router = APIRouter()

# ── In-memory workflow registry ───────────────────────────────────────────────
# Maps run_id → WorkflowState.
# In a multi-process deployment, use Supabase as the source of truth instead.
_active_workflows: dict[str, WorkflowState] = {}


# ── Background runner ─────────────────────────────────────────────────────────


async def _run_workflow_in_background(
    state: WorkflowState,
    depth: str,
) -> None:
    """
    Execute the workflow and update the registry when done.

    This function is launched as a background task and runs independently
    of the HTTP request that created it.
    """
    run_id = state.run_id
    try:
        engine = WorkflowEngine()
        completed_state = await engine.run(state=state, depth=depth)
        _active_workflows[run_id] = completed_state
        logger.info(
            "background_workflow_finished",
            run_id=run_id,
            status=completed_state.status.value,
        )
    except Exception as exc:
        logger.error(
            "background_workflow_crashed",
            run_id=run_id,
            error=str(exc),
            exc_info=True,
        )
        if run_id in _active_workflows:
            _active_workflows[run_id].fail(f"Unhandled crash: {exc}")


# ── Route Handlers ────────────────────────────────────────────────────────────


@router.post(
    "/research",
    response_model=ResearchResponse,
    status_code=status.HTTP_202_ACCEPTED,
    summary="Start a new research workflow",
    description=(
        "Accepts a research query and asynchronously starts the multi-agent workflow. "
        "Returns immediately with a ``run_id`` you can use to poll for results."
    ),
)
async def start_research(
    request: ResearchRequest,
    background_tasks: BackgroundTasks,
) -> ResearchResponse:
    """
    Start a new autonomous research workflow.

    The workflow runs in the background. Use ``GET /research/{run_id}``
    to poll for the status and final report.
    """
    state = WorkflowState(query=request.query)
    run_id = state.run_id

    _active_workflows[run_id] = state

    # Schedule the workflow as a background task
    background_tasks.add_task(
        _run_workflow_in_background,
        state=state,
        depth=request.depth,
    )

    logger.info(
        "research_request_accepted",
        run_id=run_id,
        query=request.query[:100],
        depth=request.depth,
    )

    return ResearchResponse(
        run_id=run_id,
        status=WorkflowStatus.PENDING,
        message=(
            f"Research workflow started. "
            f"Poll GET /research/{run_id} for status and results."
        ),
        created_at=state.created_at,
    )


@router.get(
    "/research/{run_id}",
    response_model=WorkflowStatusResponse,
    summary="Get research workflow status and results",
    description=(
        "Returns the current status of a research workflow. "
        "When ``status`` is ``completed``, the ``final_report_markdown`` field "
        "contains the full research report."
    ),
)
async def get_research_status(run_id: str) -> WorkflowStatusResponse:
    """
    Poll the status of a running or completed research workflow.

    Status values:
        - ``pending``      : Workflow created, not yet started.
        - ``planning``     : Planner agent is decomposing the query.
        - ``researching``  : Research agents are executing in parallel.
        - ``writing``      : Writer agent is generating the report.
        - ``critiquing``   : Critic agent is evaluating the draft.
        - ``revising``     : Writer is revising based on critic feedback.
        - ``completed``    : Workflow finished. Report is in the response.
        - ``failed``       : Workflow encountered an unrecoverable error.
    """
    # Check in-memory registry first (fastest path)
    state = _active_workflows.get(run_id)

    if state is None:
        # Fall back to Supabase for older/completed runs
        store = get_store()
        try:
            db_record = await store.get_run(run_id)
        except Exception:
            db_record = None

        if db_record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Research run '{run_id}' not found.",
            )

        # Reconstruct a minimal response from the DB record
        return WorkflowStatusResponse(
            run_id=run_id,
            query=db_record.get("query", ""),
            status=WorkflowStatus(db_record.get("status", "pending")),
            revision_count=db_record.get("metadata", {}).get("revision_count", 0),
            total_tokens_used=db_record.get("metadata", {}).get("total_tokens_used", 0),
            total_llm_calls=db_record.get("metadata", {}).get("total_llm_calls", 0),
            final_report_markdown=db_record.get("final_report"),
            error_message=db_record.get("error_message"),
            created_at=datetime.fromisoformat(db_record["created_at"])
            if "created_at" in db_record
            else datetime.now(timezone.utc),
            completed_at=datetime.fromisoformat(db_record["completed_at"])
            if db_record.get("completed_at")
            else None,
        )

    return WorkflowStatusResponse(
        run_id=state.run_id,
        query=state.query,
        status=state.status,
        completion_percentage=state.completion_percentage,
        revision_count=state.revision_count,
        total_tokens_used=state.total_tokens_used,
        total_llm_calls=state.total_llm_calls,
        final_report_markdown=state.final_report_markdown,
        error_message=state.error_message,
        created_at=state.created_at,
        completed_at=state.completed_at,
    )


@router.get(
    "/health",
    response_model=HealthResponse,
    summary="Service health check",
    description="Returns the service health status and environment information.",
)
async def health_check() -> HealthResponse:
    """
    Health check endpoint.

    Returns ``ok`` when the service is running normally.
    In a production environment, this should also check Supabase connectivity.
    """
    settings = get_settings()

    # Quick Supabase connectivity probe (non-blocking)
    supabase_ok = True
    try:
        store = get_store()
        # Use a valid UUID to prevent Postgres syntax validation errors and retry overhead
        await asyncio.wait_for(store.get_run("00000000-0000-0000-0000-000000000000"), timeout=1.5)
    except Exception:
        supabase_ok = False  # Real exceptions or timeouts mark it as degraded

    health_status = "ok" if supabase_ok else "degraded"

    return HealthResponse(
        status=health_status,
        version="1.0.0",
        environment=settings.app_env,
    )


@router.get(
    "/telemetry",
    summary="Aggregated telemetry (all runs)",
    description="Returns LLM usage metrics aggregated across all active runs.",
)
async def get_telemetry_all() -> dict[str, Any]:
    """Return in-process telemetry for all runs."""
    telemetry = get_telemetry()
    return {
        "runs": telemetry.get_all_runs(),
        "active_workflows": len(_active_workflows),
    }


@router.get(
    "/telemetry/{run_id}",
    summary="Rich telemetry for a single run",
    description=(
        "Returns detailed per-agent and per-model metrics for a specific run, "
        "including token usage, latency percentiles, cost estimates, and the "
        "full timeline event log."
    ),
)
async def get_run_telemetry(run_id: str) -> dict[str, Any]:
    """Return rich telemetry data for a specific workflow run."""
    telemetry = get_telemetry()
    summary = telemetry.get_run_summary(run_id)
    if summary is None:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail=f"No telemetry data found for run '{run_id}'.",
        )
    return summary


@router.get(
    "/research/{run_id}/graph",
    summary="Execution DAG for a research run",
    description=(
        "Returns the execution graph (DAG) for a workflow run as a JSON object. "
        "Nodes represent agents; edges represent data flows between agents. "
        "Compatible with React Flow, D3.js, and Mermaid rendering."
    ),
)
async def get_execution_graph(run_id: str) -> dict[str, Any]:
    """
    Return the execution DAG for a workflow run.

    The graph can be used to visualise the planner → researcher(s) → writer → critic flow.
    """
    state = _active_workflows.get(run_id)

    if state is None:
        # Check Supabase
        store = get_store()
        try:
            db_record = await store.get_run(run_id)
        except Exception:
            db_record = None

        if db_record is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Research run '{run_id}' not found.",
            )
        # Return minimal graph if we only have a DB record
        return {
            "run_id": run_id,
            "query": db_record.get("query", ""),
            "status": db_record.get("status", "unknown"),
            "note": "Full graph only available while run is in-memory.",
        }

    # Build or return cached graph
    if state.execution_graph:
        return state.execution_graph

    graph = build_graph_from_state(state)
    return graph.export_dict()


@router.get(
    "/system/circuit-breakers",
    summary="Circuit breaker status",
    description="Returns the status of all per-model circuit breakers for monitoring.",
)
async def get_circuit_breaker_status() -> dict[str, Any]:
    """Return current circuit breaker states for all models."""
    registry = get_circuit_breaker_registry()
    breakers = await registry.get_all_status()
    return {
        "circuit_breakers": breakers,
        "total": len(breakers),
        "open_count": sum(1 for b in breakers if b["state"] == "open"),
    }
