"""
app/core/schemas.py

All Pydantic domain models used across the research engine.

Design principles:
- Every agent input/output is typed with a Pydantic model.
- No freeform dict passing between agents.
- Strict mode enabled where possible to catch type coercion bugs.
"""

from __future__ import annotations

import uuid
from datetime import datetime, timezone
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator, model_validator


# ── Enumerations ──────────────────────────────────────────────────────────────


class WorkflowStatus(str, Enum):
    """Lifecycle states of a research workflow run."""

    PENDING = "pending"
    PLANNING = "planning"
    RESEARCHING = "researching"
    WRITING = "writing"
    CRITIQUING = "critiquing"
    REVISING = "revising"
    COMPLETED = "completed"
    FAILED = "failed"


class TaskStatus(str, Enum):
    """Status of an individual research subtask."""

    PENDING = "pending"
    IN_PROGRESS = "in_progress"
    COMPLETED = "completed"
    FAILED = "failed"


class CriticVerdict(str, Enum):
    """Whether the critic approves the report or requests revision."""

    APPROVED = "approved"
    REVISION_REQUIRED = "revision_required"


class AgentName(str, Enum):
    """Canonical agent identifiers used in logging and telemetry."""

    PLANNER = "planner"
    RESEARCHER = "researcher"
    WRITER = "writer"
    CRITIC = "critic"
    ORCHESTRATOR = "orchestrator"


# ── Helpers ───────────────────────────────────────────────────────────────────


def _utcnow() -> datetime:
    return datetime.now(timezone.utc)


def _new_uuid() -> str:
    return str(uuid.uuid4())


# ── Planner Schemas ───────────────────────────────────────────────────────────


class PlannerTask(BaseModel):
    """
    A single research subtask produced by the Planner agent.

    Each task can be executed independently and in parallel.
    """

    id: str = Field(default_factory=_new_uuid)
    title: str = Field(..., description="Short, human-readable task title")
    description: str = Field(
        ..., description="Detailed description of what to research"
    )
    search_queries: list[str] = Field(
        default_factory=list,
        description="Suggested web search queries for this subtask",
        min_length=1,
    )
    priority: int = Field(
        default=1, ge=1, le=5, description="Priority from 1 (low) to 5 (critical)"
    )
    expected_output_format: str = Field(
        default="structured summary with citations",
        description="What the researcher should produce",
    )

    @field_validator("search_queries", mode="before")
    @classmethod
    def _ensure_queries(cls, v: list[str]) -> list[str]:
        if not v:
            raise ValueError("Each PlannerTask must have at least one search query.")
        return v


class PlannerOutput(BaseModel):
    """Structured response from the Planner agent."""

    run_id: str
    original_query: str
    research_objective: str = Field(
        ..., description="Refined statement of the research goal"
    )
    tasks: list[PlannerTask] = Field(
        ..., description="Ordered list of parallelizable research subtasks", min_length=1
    )
    estimated_scope: str = Field(
        default="medium", description="Complexity estimate: small | medium | large"
    )
    created_at: datetime = Field(default_factory=_utcnow)

    @field_validator("tasks", mode="before")
    @classmethod
    def _min_tasks(cls, v: list[PlannerTask]) -> list[PlannerTask]:
        if len(v) < 1:
            raise ValueError("Planner must produce at least one task.")
        return v


# ── Research Schemas ──────────────────────────────────────────────────────────


class Citation(BaseModel):
    """A single web citation attached to a research finding."""

    url: str
    title: str
    snippet: str = Field(default="", description="Relevant excerpt from the source")
    accessed_at: datetime = Field(default_factory=_utcnow)


class ResearchFinding(BaseModel):
    """
    Structured output from a single Research agent execution.

    Encapsulates everything learned about one PlannerTask.
    """

    id: str = Field(default_factory=_new_uuid)
    task_id: str
    run_id: str
    task_title: str
    summary: str = Field(
        ..., description="Comprehensive summary of findings (300-800 words)"
    )
    key_points: list[str] = Field(
        ..., description="Bullet-point key facts", min_length=1
    )
    citations: list[Citation] = Field(default_factory=list)
    confidence_score: float = Field(
        ...,
        ge=0.0,
        le=1.0,
        description="Agent self-assessed confidence in findings (0.0–1.0)",
    )
    data_gaps: list[str] = Field(
        default_factory=list,
        description="Topics the agent could not find reliable information on",
    )
    created_at: datetime = Field(default_factory=_utcnow)


# ── Writer Schemas ────────────────────────────────────────────────────────────


class ReportSection(BaseModel):
    """A single section of the final research report."""

    heading: str
    content: str = Field(..., description="Markdown-formatted section body")
    citations_used: list[str] = Field(
        default_factory=list, description="URLs referenced in this section"
    )


class ReportDraft(BaseModel):
    """
    Complete report draft produced by the Writer agent.

    Structured as markdown with explicit section breakdown.
    """

    run_id: str
    title: str
    executive_summary: str = Field(
        ..., description="1-paragraph executive summary"
    )
    sections: list[ReportSection] = Field(..., min_length=1)
    conclusion: str
    all_citations: list[Citation] = Field(default_factory=list)
    word_count: int = Field(default=0)
    revision_number: int = Field(default=0)
    created_at: datetime = Field(default_factory=_utcnow)

    @model_validator(mode="after")
    def _compute_word_count(self) -> "ReportDraft":
        total = len(self.executive_summary.split())
        for s in self.sections:
            total += len(s.content.split())
        total += len(self.conclusion.split())
        self.word_count = total
        return self

    def to_markdown(self) -> str:
        """Render the full report as a single Markdown string."""
        lines: list[str] = [f"# {self.title}", ""]
        lines.append("## Executive Summary")
        lines.append(self.executive_summary)
        lines.append("")
        for section in self.sections:
            lines.append(f"## {section.heading}")
            lines.append(section.content)
            lines.append("")
        lines.append("## Conclusion")
        lines.append(self.conclusion)
        lines.append("")
        if self.all_citations:
            lines.append("## References")
            for i, c in enumerate(self.all_citations, 1):
                lines.append(f"{i}. [{c.title}]({c.url})")
        return "\n".join(lines)


# ── Critic Schemas ────────────────────────────────────────────────────────────


class CriticIssue(BaseModel):
    """A specific quality issue identified by the Critic agent."""

    severity: Literal["low", "medium", "high", "critical"]
    category: Literal[
        "hallucination",
        "missing_citation",
        "unsupported_claim",
        "logical_inconsistency",
        "incomplete_coverage",
        "formatting",
    ]
    description: str
    location: str = Field(
        default="", description="Section or paragraph where the issue occurs"
    )
    suggested_fix: str = Field(default="")


class CriticReview(BaseModel):
    """
    Complete review from the Critic agent after evaluating a ReportDraft.
    """

    id: str = Field(default_factory=_new_uuid)
    run_id: str
    revision_number: int
    verdict: CriticVerdict
    overall_score: float = Field(
        ..., ge=0.0, le=10.0, description="Quality score out of 10"
    )
    issues: list[CriticIssue] = Field(default_factory=list)
    revision_instructions: str = Field(
        default="",
        description="Detailed instructions for the Writer on what to fix",
    )
    strengths: list[str] = Field(default_factory=list)
    created_at: datetime = Field(default_factory=_utcnow)

    @property
    def has_critical_issues(self) -> bool:
        return any(i.severity == "critical" for i in self.issues)

    @property
    def approved(self) -> bool:
        return self.verdict == CriticVerdict.APPROVED


# ── Workflow State ────────────────────────────────────────────────────────────


class WorkflowState(BaseModel):
    """
    Complete mutable state of one research workflow run.

    Passed between orchestrator stages. Persisted to Supabase.
    """

    run_id: str = Field(default_factory=_new_uuid)
    query: str
    status: WorkflowStatus = Field(default=WorkflowStatus.PENDING)

    # Stage outputs
    planner_output: PlannerOutput | None = None
    findings: list[ResearchFinding] = Field(default_factory=list)
    current_draft: ReportDraft | None = None
    critique_history: list[CriticReview] = Field(default_factory=list)
    final_report_markdown: str | None = None

    # Metrics
    total_tokens_used: int = Field(default=0)
    total_llm_calls: int = Field(default=0)
    revision_count: int = Field(default=0)
    error_message: str | None = None

    # Execution graph (built by the orchestrator for visualization)
    execution_graph: dict[str, Any] = Field(default_factory=dict)

    # Timestamps
    created_at: datetime = Field(default_factory=_utcnow)
    completed_at: datetime | None = None

    @property
    def completion_percentage(self) -> float:
        """Rough estimate of workflow progress as a percentage."""
        _stage_progress = {
            WorkflowStatus.PENDING: 0.0,
            WorkflowStatus.PLANNING: 10.0,
            WorkflowStatus.RESEARCHING: 50.0,
            WorkflowStatus.WRITING: 70.0,
            WorkflowStatus.CRITIQUING: 85.0,
            WorkflowStatus.REVISING: 90.0,
            WorkflowStatus.COMPLETED: 100.0,
            WorkflowStatus.FAILED: 100.0,
        }
        return _stage_progress.get(self.status, 0.0)

    def fail(self, message: str) -> None:
        """Transition the workflow to a failed state."""
        self.status = WorkflowStatus.FAILED
        self.error_message = message
        self.completed_at = _utcnow()

    def complete(self, report_markdown: str) -> None:
        """Transition the workflow to a completed state."""
        self.status = WorkflowStatus.COMPLETED
        self.final_report_markdown = report_markdown
        self.completed_at = _utcnow()


# ── API Schemas ───────────────────────────────────────────────────────────────


class ResearchRequest(BaseModel):
    """Incoming API request payload for POST /research."""

    query: str = Field(
        ...,
        min_length=10,
        max_length=2000,
        description="The research question or topic to investigate",
    )
    depth: Literal["quick", "standard", "deep"] = Field(
        default="standard",
        description="Research depth: quick (2 tasks), standard (4-5), deep (7+)",
    )


class ResearchResponse(BaseModel):
    """Response from POST /research — initiates the async workflow."""

    run_id: str
    status: WorkflowStatus
    message: str
    created_at: datetime


class WorkflowStatusResponse(BaseModel):
    """Response from GET /research/{run_id}."""

    run_id: str
    query: str
    status: WorkflowStatus
    completion_percentage: float = Field(default=0.0)
    revision_count: int
    total_tokens_used: int
    total_llm_calls: int
    final_report_markdown: str | None
    error_message: str | None
    created_at: datetime
    completed_at: datetime | None


class HealthResponse(BaseModel):
    """Response from GET /health."""

    status: Literal["ok", "degraded", "down"]
    version: str
    environment: str
    timestamp: datetime = Field(default_factory=_utcnow)


# ── LLM Schemas ───────────────────────────────────────────────────────────────


class LLMUsage(BaseModel):
    """Token usage metadata returned from an LLM call."""

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0

    @model_validator(mode="after")
    def _sum_total(self) -> "LLMUsage":
        if self.total_tokens == 0:
            self.total_tokens = self.prompt_tokens + self.completion_tokens
        return self


class LLMResponse(BaseModel):
    """Wrapper around a raw LLM completion, including telemetry."""

    content: str
    model_used: str
    usage: LLMUsage
    latency_ms: float
    retry_count: int = 0
    used_fallback: bool = False
