"""
app/agents/planner.py

Planner Agent — decomposes a user research query into parallelisable subtasks.

Responsibilities:
    - Understand the research objective
    - Identify key knowledge sub-domains to investigate
    - Generate concrete, specific research subtasks
    - Assign search queries to each subtask
    - Estimate task priority and research scope

The planner produces a ``PlannerOutput`` containing a list of ``PlannerTask``
objects that the Orchestrator distributes to Research agents.
"""

from __future__ import annotations

import json
from typing import Any

from app.core.config import get_settings
from app.core.llm import LLMClient, get_llm_client
from app.core.logger import get_logger
from app.core.prompts import get_prompt_registry
from app.core.schemas import (
    AgentName,
    PlannerOutput,
    PlannerTask,
    WorkflowState,
)
from app.core.telemetry import timed_agent_stage

logger = get_logger(__name__)

# Depth → number of tasks mapping
_DEPTH_TASK_COUNTS = {
    "quick": 2,
    "standard": 4,
    "deep": 7,
}


class PlannerAgent:
    """
    Decomposes a research query into structured, parallelisable subtasks.

    The planner uses an LLM to:
        1. Refine and clarify the research objective.
        2. Identify distinct sub-topics or questions.
        3. Generate concrete subtasks with targeted search queries.
        4. Assign priorities based on relevance and complexity.

    Args:
        llm_client: The shared LLM client instance.
    """

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self._llm = llm_client or get_llm_client()
        self._prompts = get_prompt_registry()
        self._settings = get_settings()

    async def plan(
        self,
        state: WorkflowState,
        depth: str = "standard",
    ) -> PlannerOutput:
        """
        Decompose the research query in ``state`` into subtasks.

        Args:
            state: Current workflow state (must have ``query`` set).
            depth: Research depth — ``quick``, ``standard``, or ``deep``.

        Returns:
            A ``PlannerOutput`` with a list of ``PlannerTask`` objects.

        Raises:
            ValueError: If the LLM returns an invalid plan structure.
        """
        target_task_count = _DEPTH_TASK_COUNTS.get(depth, 4)

        async with timed_agent_stage(state.run_id, AgentName.PLANNER, "decompose"):
            messages = self._build_messages(
                query=state.query,
                run_id=state.run_id,
                target_task_count=target_task_count,
            )

            logger.info(
                "planner_started",
                run_id=state.run_id,
                query=state.query[:100],
                depth=depth,
                target_task_count=target_task_count,
            )

            raw_output = await self._llm.complete_structured(
                messages=messages,
                schema=_PlannerLLMOutput,
                run_id=state.run_id,
                agent=AgentName.PLANNER,
                temperature=0.4,
                max_tokens=3000,
            )

        # Convert the raw LLM output into our domain model
        planner_output = self._build_planner_output(
            run_id=state.run_id,
            query=state.query,
            raw=raw_output,
        )

        logger.info(
            "planner_completed",
            run_id=state.run_id,
            task_count=len(planner_output.tasks),
            objective=planner_output.research_objective[:100],
        )

        return planner_output

    # ── Private Helpers ───────────────────────────────────────────────────────

    def _build_messages(
        self, query: str, run_id: str, target_task_count: int
    ) -> list[dict[str, str]]:
        """Construct the LLM message sequence for planning."""
        system_prompt = self._prompts.render(
            "planner_v1",
            target_task_count=target_task_count,
        )
        user_message = (
            f"Research Query: {query}\n\n"
            f"Run ID: {run_id}\n"
            f"Generate exactly {target_task_count} research subtasks to comprehensively "
            f"investigate this query. Each subtask must be distinct and independently researchable."
        )
        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]

    def _build_planner_output(
        self,
        run_id: str,
        query: str,
        raw: "_PlannerLLMOutput",
    ) -> PlannerOutput:
        """Convert the raw LLM response into typed domain objects."""
        tasks: list[PlannerTask] = []
        for i, task_data in enumerate(raw.tasks):
            tasks.append(
                PlannerTask(
                    title=task_data.title,
                    description=task_data.description,
                    search_queries=task_data.search_queries,
                    priority=task_data.priority,
                    expected_output_format=task_data.expected_output_format,
                )
            )

        return PlannerOutput(
            run_id=run_id,
            original_query=query,
            research_objective=raw.research_objective,
            tasks=tasks,
            estimated_scope=raw.estimated_scope,
        )


# ── Internal LLM Schema ───────────────────────────────────────────────────────
# Separate from the public PlannerOutput to allow the LLM more flexibility
# in its internal representation before we validate and reshape.

from pydantic import BaseModel, Field  # noqa: E402


class _PlannerTaskLLM(BaseModel):
    title: str
    description: str
    search_queries: list[str] = Field(min_length=1)
    priority: int = Field(default=3, ge=1, le=5)
    expected_output_format: str = Field(default="structured summary with citations")


class _PlannerLLMOutput(BaseModel):
    research_objective: str
    estimated_scope: str = Field(default="medium")
    tasks: list[_PlannerTaskLLM] = Field(min_length=1)
