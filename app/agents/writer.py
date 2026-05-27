"""
app/agents/writer.py

Writer Agent — synthesises research findings into a professional report.

Responsibilities:
    - Receive all ``ResearchFinding`` objects from the research phase
    - Structure the report into logical sections
    - Write each section in professional, citation-backed prose
    - Produce an executive summary and conclusion
    - Compile a deduplicated reference list
    - Incorporate revision instructions from the Critic agent

The Writer operates in two modes:
    1. ``draft()``:   Initial report generation from findings
    2. ``revise()``:  Targeted revision based on Critic feedback
"""

from __future__ import annotations

from pydantic import BaseModel, Field

from app.core.llm import LLMClient, get_llm_client
from app.core.logger import get_logger
from app.core.prompts import get_prompt_registry
from app.core.schemas import (
    AgentName,
    Citation,
    CriticReview,
    ReportDraft,
    ReportSection,
    ResearchFinding,
    WorkflowState,
)
from app.core.telemetry import timed_agent_stage

logger = get_logger(__name__)


class WriterAgent:
    """
    Synthesises research findings into professional markdown reports.

    Args:
        llm_client: Shared LLM client instance.
    """

    def __init__(self, llm_client: LLMClient | None = None) -> None:
        self._llm = llm_client or get_llm_client()
        self._prompts = get_prompt_registry()

    async def draft(
        self,
        findings: list[ResearchFinding],
        state: WorkflowState,
    ) -> ReportDraft:
        """
        Generate the initial report draft from research findings.

        Args:
            findings: All ``ResearchFinding`` objects from the research phase.
            state:    Current workflow state.

        Returns:
            A structured ``ReportDraft`` with sections, citations, and word count.
        """
        run_id = state.run_id
        logger.info(
            "writer_draft_started",
            run_id=run_id,
            finding_count=len(findings),
            query=state.query[:80],
        )

        async with timed_agent_stage(run_id, AgentName.WRITER, "initial_draft"):
            messages = self._build_draft_messages(
                query=state.query,
                findings=findings,
                run_id=run_id,
            )

            raw = await self._llm.complete_structured(
                messages=messages,
                schema=_WriterLLMOutput,
                run_id=run_id,
                agent=AgentName.WRITER,
                temperature=0.5,
                max_tokens=6000,
            )

        draft = self._build_report_draft(
            run_id=run_id,
            raw=raw,
            findings=findings,
            revision_number=0,
        )

        logger.info(
            "writer_draft_completed",
            run_id=run_id,
            section_count=len(draft.sections),
            word_count=draft.word_count,
            citation_count=len(draft.all_citations),
        )
        return draft

    async def revise(
        self,
        current_draft: ReportDraft,
        critique: CriticReview,
        findings: list[ResearchFinding],
        state: WorkflowState,
    ) -> ReportDraft:
        """
        Revise the report based on Critic feedback.

        Args:
            current_draft: The draft that was reviewed.
            critique:      The ``CriticReview`` with issues and instructions.
            findings:      Original research findings (for reference).
            state:         Current workflow state.

        Returns:
            A revised ``ReportDraft`` with incremented revision number.
        """
        run_id = state.run_id
        revision_num = current_draft.revision_number + 1

        logger.info(
            "writer_revision_started",
            run_id=run_id,
            revision=revision_num,
            critic_score=critique.overall_score,
            issue_count=len(critique.issues),
        )

        async with timed_agent_stage(run_id, AgentName.WRITER, f"revision_{revision_num}"):
            messages = self._build_revision_messages(
                current_draft=current_draft,
                critique=critique,
                findings=findings,
                run_id=run_id,
            )

            raw = await self._llm.complete_structured(
                messages=messages,
                schema=_WriterLLMOutput,
                run_id=run_id,
                agent=AgentName.WRITER,
                temperature=0.4,
                max_tokens=6000,
            )

        revised = self._build_report_draft(
            run_id=run_id,
            raw=raw,
            findings=findings,
            revision_number=revision_num,
        )

        logger.info(
            "writer_revision_completed",
            run_id=run_id,
            revision=revision_num,
            word_count=revised.word_count,
        )
        return revised

    # ── Private Helpers ───────────────────────────────────────────────────────

    def _build_draft_messages(
        self,
        query: str,
        findings: list[ResearchFinding],
        run_id: str,
    ) -> list[dict[str, str]]:
        """Construct the message sequence for initial draft generation."""
        system_prompt = self._prompts.render("writer_v1")

        # Format findings as a structured context block
        findings_text = self._format_findings_for_llm(findings)

        user_message = (
            f"# Research Query\n\n{query}\n\n"
            f"# Research Findings\n\n{findings_text}\n\n"
            f"Write a comprehensive, professionally structured research report "
            f"that synthesises ALL the above findings. "
            f"The report must include an executive summary, multiple detailed sections "
            f"(one per major topic area), a conclusion, and inline citations. "
            f"Use markdown formatting throughout."
        )

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]

    def _build_revision_messages(
        self,
        current_draft: ReportDraft,
        critique: CriticReview,
        findings: list[ResearchFinding],
        run_id: str,
    ) -> list[dict[str, str]]:
        """Construct the message sequence for draft revision."""
        system_prompt = self._prompts.render("writer_v1")

        issues_text = "\n".join(
            f"- [{i.severity.upper()}] {i.category}: {i.description}"
            + (f"\n  Location: {i.location}" if i.location else "")
            + (f"\n  Fix: {i.suggested_fix}" if i.suggested_fix else "")
            for i in critique.issues
        )

        user_message = (
            f"# Current Draft (Revision {current_draft.revision_number})\n\n"
            f"{current_draft.to_markdown()[:6000]}\n\n"
            f"# Critic Review\n\n"
            f"**Score:** {critique.overall_score}/10\n"
            f"**Verdict:** {critique.verdict.value}\n\n"
            f"**Issues to Fix:**\n{issues_text}\n\n"
            f"**Revision Instructions:**\n{critique.revision_instructions}\n\n"
            f"# Original Research Findings (for reference)\n\n"
            f"{self._format_findings_for_llm(findings)[:3000]}\n\n"
            f"Please revise the report to address ALL the issues above. "
            f"Keep what is already good, and improve the flagged areas specifically."
        )

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]

    @staticmethod
    def _format_findings_for_llm(findings: list[ResearchFinding]) -> str:
        """Format research findings into a structured text block for the LLM."""
        blocks: list[str] = []
        for i, f in enumerate(findings, 1):
            key_points = "\n".join(f"  - {kp}" for kp in f.key_points)
            citations_text = "\n".join(
                f"  [{j+1}] {c.title}: {c.url}"
                for j, c in enumerate(f.citations[:5])
            )
            gaps_text = (
                "\n".join(f"  - {g}" for g in f.data_gaps)
                if f.data_gaps
                else "  None identified"
            )
            block = (
                f"## Finding {i}: {f.task_title}\n"
                f"**Confidence:** {f.confidence_score:.0%}\n\n"
                f"### Summary\n{f.summary}\n\n"
                f"### Key Points\n{key_points}\n\n"
                f"### Citations\n{citations_text}\n\n"
                f"### Data Gaps\n{gaps_text}"
            )
            blocks.append(block)
        return "\n\n---\n\n".join(blocks)

    def _build_report_draft(
        self,
        run_id: str,
        raw: "_WriterLLMOutput",
        findings: list[ResearchFinding],
        revision_number: int,
    ) -> ReportDraft:
        """Convert the raw LLM output into a typed ``ReportDraft``."""
        sections = [
            ReportSection(
                heading=s.heading,
                content=s.content,
                citations_used=s.citations_used,
            )
            for s in raw.sections
        ]

        # Collect all unique citations from findings
        all_citations: list[Citation] = []
        seen: set[str] = set()
        for finding in findings:
            for c in finding.citations:
                if c.url not in seen:
                    all_citations.append(c)
                    seen.add(c.url)

        return ReportDraft(
            run_id=run_id,
            title=raw.title,
            executive_summary=raw.executive_summary,
            sections=sections,
            conclusion=raw.conclusion,
            all_citations=all_citations,
            revision_number=revision_number,
        )


# ── Internal LLM Schema ───────────────────────────────────────────────────────


class _WriterSectionLLM(BaseModel):
    heading: str
    content: str = Field(..., description="Markdown-formatted section body")
    citations_used: list[str] = Field(default_factory=list)


class _WriterLLMOutput(BaseModel):
    title: str = Field(..., description="Report title")
    executive_summary: str = Field(
        ..., description="One-paragraph executive summary"
    )
    sections: list[_WriterSectionLLM] = Field(..., min_length=2)
    conclusion: str = Field(..., description="Concluding remarks and implications")
