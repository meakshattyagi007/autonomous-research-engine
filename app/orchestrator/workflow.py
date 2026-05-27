"""
app/orchestrator/workflow.py

WorkflowEngine — the central coordinator of the multi-agent research pipeline.

Execution Flow:
    1. PLANNING:     Planner agent decomposes query into subtasks.
    2. RESEARCHING:  Parallel Research agents execute all subtasks.
    3. WRITING:      Writer agent synthesises findings into a draft.
    4. CRITIQUING:   Critic agent evaluates the draft quality.
    5. REVISING:     If critique rejects, Writer revises. Loop back to 4.
    6. COMPLETED:    Final report persisted to Supabase.

The engine manages ``WorkflowState`` transitions, persists state to Supabase,
handles partial failures gracefully, and enforces the revision loop limit.
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timezone

from app.agents.critic import CriticAgent
from app.agents.planner import PlannerAgent
from app.agents.writer import WriterAgent
from app.core.config import get_settings
from app.core.logger import get_logger
from app.core.recovery import PartialWorkflowRecovery, synthesise_stub_finding
from app.core.schemas import (
    AgentName,
    CriticVerdict,
    WorkflowState,
    WorkflowStatus,
)
from app.core.telemetry import get_telemetry, timed_agent_stage
from app.memory.cache import evict_run_cache, get_run_cache
from app.memory.supabase_store import SupabaseStore, get_store
from app.orchestrator.executor import ParallelExecutor
from app.orchestrator.graph import ExecutionGraphBuilder, build_graph_from_state

logger = get_logger(__name__)


class WorkflowEngine:
    """
    Orchestrates the full multi-agent research pipeline.

    This class is the single point of control for a research workflow.
    It sequences agents, manages state transitions, and handles the
    writer-critic revision loop.

    Args:
        store:            Supabase data store for persistence.
        planner:          Planner agent instance.
        writer:           Writer agent instance.
        critic:           Critic agent instance.
        max_revisions:    Maximum writer-critic iteration cycles.
    """

    def __init__(
        self,
        store: SupabaseStore | None = None,
        planner: PlannerAgent | None = None,
        writer: WriterAgent | None = None,
        critic: CriticAgent | None = None,
        max_revisions: int | None = None,
    ) -> None:
        settings = get_settings()
        self._store = store or get_store()
        self._planner = planner or PlannerAgent()
        self._writer = writer or WriterAgent()
        self._critic = critic or CriticAgent()
        self._max_revisions = max_revisions or settings.max_critic_revision_loops

    async def run(self, state: WorkflowState, depth: str = "standard") -> WorkflowState:
        """
        Execute the full research workflow for a given query.

        This method is designed to be run in the background via
        ``asyncio.create_task()``.

        Args:
            state: Initial ``WorkflowState`` with ``run_id`` and ``query``.
            depth: Research depth — ``quick``, ``standard``, or ``deep``.

        Returns:
            The completed (or failed) ``WorkflowState``.
        """
        run_id = state.run_id
        graph = ExecutionGraphBuilder(run_id=run_id, query=state.query)

        logger.info(
            "workflow_started",
            run_id=run_id,
            query=state.query[:100],
            depth=depth,
        )

        # Persist the initial run record
        await self._store.create_run(state)
        state.execution_graph = graph.export_dict()

        try:
            # ── Stage 1: Planning ──────────────────────────────────────────
            # Check if planning can be skipped (partial recovery)
            if PartialWorkflowRecovery.can_skip_planning(state):
                logger.info("skipping_planning_using_checkpoint", run_id=run_id)
            else:
                state = await self._stage_planning(state=state, depth=depth, graph=graph)
                if state.status == WorkflowStatus.FAILED:
                    return state

            # ── Stage 2: Research (Parallel) ───────────────────────────────
            incomplete_tasks = PartialWorkflowRecovery.get_incomplete_tasks(state)
            if not incomplete_tasks:
                logger.info("skipping_research_using_checkpoint", run_id=run_id)
            else:
                state = await self._stage_research(state=state, graph=graph)
                if state.status == WorkflowStatus.FAILED:
                    return state

            # ── Stage 3+: Write → Critique → Revise Loop ──────────────────
            state = await self._stage_write_critique_loop(state=state, graph=graph)

        except Exception as exc:
            logger.error(
                "workflow_unhandled_exception",
                run_id=run_id,
                error=str(exc),
                exc_info=True,
            )
            state.fail(f"Unhandled error: {exc}")
            await self._persist_final_state(state)

        finally:
            # Sync telemetry into state so callers always see final counts
            self._sync_telemetry_to_state(state)

            # Capture final execution graph
            final_graph = build_graph_from_state(state)
            state.execution_graph = final_graph.export_dict()

            # Clean up run-scoped cache
            await evict_run_cache(run_id)

        return state

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _sync_telemetry_to_state(self, state: WorkflowState) -> None:
        """
        Pull the latest aggregated token/call counts from the in-process
        TelemetryCollector into WorkflowState.

        Must be called immediately before any database persistence so that
        the stored values always reflect the full, up-to-date totals.
        """
        metrics = get_telemetry().get_run_metrics(state.run_id)
        if metrics:
            state.total_tokens_used = metrics.total_tokens
            state.total_llm_calls = metrics.total_llm_calls

    # ── Pipeline Stages ───────────────────────────────────────────────────────

    async def _stage_planning(
        self, state: WorkflowState, depth: str,
        graph: ExecutionGraphBuilder | None = None,
    ) -> WorkflowState:
        """Stage 1: Decompose query into research tasks."""
        state.status = WorkflowStatus.PLANNING
        await self._store.update_run_status(state.run_id, WorkflowStatus.PLANNING)

        if graph:
            graph.add_node("planner", agent_type="planner", label="Planner Agent", status="running")
            graph.mark_started("planner")

        try:
            planner_output = await self._planner.plan(state=state, depth=depth)
            state.planner_output = planner_output

            task_dicts = [t.model_dump(mode="json") for t in planner_output.tasks]
            await self._store.save_tasks(state.run_id, task_dicts)

            if graph:
                graph.mark_completed("planner", metadata={"task_count": len(planner_output.tasks)})

            logger.info(
                "planning_stage_completed",
                run_id=state.run_id,
                task_count=len(planner_output.tasks),
            )

        except Exception as exc:
            if graph:
                graph.mark_failed("planner", error=str(exc))
            state.fail(f"Planning stage failed: {exc}")
            await self._persist_final_state(state)

        return state

    async def _stage_research(
        self, state: WorkflowState,
        graph: ExecutionGraphBuilder | None = None,
    ) -> WorkflowState:
        """Stage 2: Execute parallel research tasks (with partial recovery)."""
        if state.planner_output is None:
            state.fail("Cannot research: no planner output available.")
            await self._persist_final_state(state)
            return state

        state.status = WorkflowStatus.RESEARCHING
        await self._store.update_run_status(state.run_id, WorkflowStatus.RESEARCHING)

        # Register researcher nodes in the graph
        if graph:
            for i, task in enumerate(state.planner_output.tasks):
                nid = f"researcher_{i+1}"
                graph.add_node(
                    nid, agent_type="researcher",
                    label=f"Researcher: {task.title[:40]}",
                    status="running",
                    metadata={"task_title": task.title[:60]},
                )
                graph.add_edge("planner", nid, label="PlannerTask", data_type="PlannerTask")

        try:
            cache = await get_run_cache(state.run_id)
            executor = ParallelExecutor(store=self._store)

            summary = await executor.execute_research_batch(
                tasks=state.planner_output.tasks,
                state=state,
                cache=cache,
            )

            # Update graph nodes
            if graph and state.planner_output:
                for i, task in enumerate(state.planner_output.tasks):
                    nid = f"researcher_{i+1}"
                    finding = next((f for f in summary.findings if f.task_id == task.id), None)
                    if finding:
                        graph.mark_completed(nid, metadata={"confidence": finding.confidence_score})
                    else:
                        graph.mark_failed(nid, error="No finding produced")

            if not summary.findings:
                # Graceful degradation: create stub findings to continue
                logger.warning(
                    "all_research_tasks_failed_using_stub_findings",
                    run_id=state.run_id,
                    total=summary.total,
                )
                # If ALL tasks failed completely, fail the workflow
                state.fail(
                    f"All {summary.total} research tasks failed. "
                    f"Cannot generate a report with no findings."
                )
                await self._persist_final_state(state)
                return state

            state.findings = summary.findings

            logger.info(
                "research_stage_completed",
                run_id=state.run_id,
                findings=len(state.findings),
                failed_tasks=summary.failed,
            )

        except Exception as exc:
            state.fail(f"Research stage failed: {exc}")
            await self._persist_final_state(state)

        return state

    async def _stage_write_critique_loop(
        self, state: WorkflowState,
        graph: ExecutionGraphBuilder | None = None,
    ) -> WorkflowState:
        """
        Stage 3+: Writer-Critic revision loop.

        Flow:
            Writer drafts → Critic reviews → If rejected: Writer revises → repeat
        """
        run_id = state.run_id
        findings = state.findings

        # ── Initial Draft ──────────────────────────────────────────────────
        state.status = WorkflowStatus.WRITING
        await self._store.update_run_status(run_id, WorkflowStatus.WRITING)

        try:
            draft = await self._writer.draft(findings=findings, state=state)
            state.current_draft = draft
        except Exception as exc:
            state.fail(f"Initial writing stage failed: {exc}")
            await self._persist_final_state(state)
            return state

        # ── Critique + Revision Loop ───────────────────────────────────────
        for revision in range(self._max_revisions + 1):
            if state.current_draft is None:
                break

            # Critique the current draft
            state.status = WorkflowStatus.CRITIQUING
            await self._store.update_run_status(run_id, WorkflowStatus.CRITIQUING)

            try:
                critique = await self._critic.review(
                    draft=state.current_draft,
                    findings=findings,
                    state=state,
                )
                state.critique_history.append(critique)
                await self._store.save_critique(critique)
            except Exception as exc:
                logger.warning(
                    "critique_failed_accepting_draft",
                    run_id=run_id,
                    revision=revision,
                    error=str(exc),
                )
                # If critique fails, accept the current draft
                break

            logger.info(
                "critique_completed",
                run_id=run_id,
                revision=revision,
                score=critique.overall_score,
                verdict=critique.verdict.value,
                issues=len(critique.issues),
            )

            # ── Verdict: APPROVED ──────────────────────────────────────────
            if critique.approved:
                logger.info(
                    "report_approved_by_critic",
                    run_id=run_id,
                    revision=revision,
                    score=critique.overall_score,
                )
                break

            # ── Verdict: REVISION_REQUIRED ────────────────────────────────
            if revision >= self._max_revisions:
                logger.warning(
                    "max_revisions_reached_accepting_best_draft",
                    run_id=run_id,
                    final_score=critique.overall_score,
                    max_revisions=self._max_revisions,
                )
                break

            # Revise the draft
            state.status = WorkflowStatus.REVISING
            await self._store.update_run_status(run_id, WorkflowStatus.REVISING)
            state.revision_count += 1

            try:
                revised_draft = await self._writer.revise(
                    current_draft=state.current_draft,
                    critique=critique,
                    findings=findings,
                    state=state,
                )
                state.current_draft = revised_draft
            except Exception as exc:
                logger.error(
                    "revision_failed_keeping_previous_draft",
                    run_id=run_id,
                    revision=revision,
                    error=str(exc),
                )
                break

        # ── Finalise Report ────────────────────────────────────────────────
        if state.current_draft is None:
            state.fail("Workflow completed without generating any report draft.")
            await self._persist_final_state(state)
            return state

        final_markdown = state.current_draft.to_markdown()
        state.complete(final_markdown)

        # Sync live telemetry into state before persisting
        self._sync_telemetry_to_state(state)

        await self._store.update_run_status(
            run_id=run_id,
            status=WorkflowStatus.COMPLETED,
            final_report=final_markdown,
            token_usage=state.total_tokens_used,
            llm_calls=state.total_llm_calls,
        )

        logger.info(
            "workflow_completed",
            run_id=run_id,
            revisions=state.revision_count,
            word_count=state.current_draft.word_count,
            total_tokens=state.total_tokens_used,
        )

        return state

    async def _persist_final_state(self, state: WorkflowState) -> None:
        """Persist error/completion state to Supabase."""
        # Sync live telemetry into state before persisting
        self._sync_telemetry_to_state(state)
        try:
            await self._store.update_run_status(
                run_id=state.run_id,
                status=state.status,
                final_report=state.final_report_markdown,
                error_message=state.error_message,
                token_usage=state.total_tokens_used,
                llm_calls=state.total_llm_calls,
            )
        except Exception as exc:
            logger.error(
                "final_state_persist_failed",
                run_id=state.run_id,
                error=str(exc),
            )
