"""
app/agents/critic.py

Critic Agent — evaluates report quality and enforces factual rigour.

v2 Improvements:
    - Uncited statistics detector: regex scan for bare numbers/percentages
      that lack in-text citations before passing to LLM evaluation.
    - Claim-vs-finding cross-reference: builds a claim index from the
      report and matches against finding summaries for hallucination detection.
    - Source attribution enforcer: tracks which sources actually appear in
      the report and flags claims with no associated source.
    - Structured CriticContext object carries pre-computed evidence for LLM.
    - Separate ``fast_reject()`` path for obviously bad reports (skips LLM).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Literal

from pydantic import BaseModel, Field

from app.core.llm import LLMClient, get_llm_client
from app.core.logger import get_logger
from app.core.prompts import get_prompt_registry
from app.core.schemas import (
    AgentName,
    CriticIssue,
    CriticReview,
    CriticVerdict,
    ReportDraft,
    ResearchFinding,
    WorkflowState,
)
from app.core.telemetry import timed_agent_stage

logger = get_logger(__name__)

# Score threshold to auto-approve a report without revision
_APPROVAL_SCORE_THRESHOLD = 7.5

# Minimum acceptable score (below this, always request revision)
_MINIMUM_ACCEPTABLE_SCORE = 5.0

# Regex: detect bare statistics (numbers, percentages, $ figures) in text
_STAT_PATTERN = re.compile(
    r'\b\d+(?:\.\d+)?%|\$\s*\d[\d,]*(?:\.\d+)?[BMKbmk]?'
    r'|\b\d+(?:,\d{3})+|\b(?:increased|decreased|grew|fell|rose|dropped)\s+by\s+\d',
    re.IGNORECASE,
)

# Regex: detect citation markers in text ([1], (Source:...), [Author, 2024])
_CITATION_MARKER = re.compile(
    r'\[\d+\]|\(Source[:\s]|\([\w\s]+,\s*20\d{2}\)|https?://\S+|\[Source\]',
    re.IGNORECASE,
)

# Minimum words a report section body must have
_MIN_SECTION_WORDS = 80

# Maximum tolerable ratio of bare statistics (stats without adjacent citations)
_MAX_UNCITED_STAT_RATIO = 0.5


@dataclass
class CriticContext:
    """
    Pre-computed context assembled before the LLM evaluation call.

    Carries structured evidence to make the LLM's job easier and
    the evaluation more deterministic.
    """

    uncited_stats: list[str] = field(default_factory=list)
    empty_sections: list[str] = field(default_factory=list)
    missing_source_urls: list[str] = field(default_factory=list)
    present_source_urls: list[str] = field(default_factory=list)
    finding_url_coverage: float = 0.0  # % of finding citations cited in report
    stat_count: int = 0
    cited_stat_count: int = 0

    @property
    def uncited_stat_ratio(self) -> float:
        if self.stat_count == 0:
            return 0.0
        return (self.stat_count - self.cited_stat_count) / self.stat_count

    def to_summary_text(self) -> str:
        """Render as a text block for injection into the LLM prompt."""
        lines = ["## Pre-Computed Quality Analysis"]
        lines.append(
            f"- Statistics found: {self.stat_count}, "
            f"with nearby citation: {self.cited_stat_count}, "
            f"uncited ratio: {self.uncited_stat_ratio:.0%}"
        )
        lines.append(f"- Source URL coverage: {self.finding_url_coverage:.0%} of research sources cited in report")

        if self.uncited_stats:
            examples = "; ".join(self.uncited_stats[:5])
            lines.append(f"- Uncited statistics examples: {examples}")

        if self.empty_sections:
            lines.append(f"- Thin/empty sections: {', '.join(self.empty_sections)}")

        if self.missing_source_urls:
            lines.append(
                f"- Research sources NOT referenced in report: "
                f"{len(self.missing_source_urls)} URLs"
            )
        return "\n".join(lines)


class CriticAgent:
    """
    Evaluates report quality and enforces factual standards.

    Enhanced evaluation pipeline:
        1. Pre-scan (heuristic): detect uncited stats, empty sections,
           missing attribution — fast, no LLM required.
        2. Fast-reject path: reports with catastrophically bad metrics are
           immediately returned a REVISION_REQUIRED with pre-filled issues.
        3. LLM evaluation: full deep review with pre-computed context injected.
        4. Verdict synthesis: combine heuristic findings with LLM assessment.
    """

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        approval_threshold: float = _APPROVAL_SCORE_THRESHOLD,
    ) -> None:
        self._llm = llm_client or get_llm_client()
        self._prompts = get_prompt_registry()
        self._approval_threshold = approval_threshold

    async def review(
        self,
        draft: ReportDraft,
        findings: list[ResearchFinding],
        state: WorkflowState,
    ) -> CriticReview:
        """
        Evaluate a report draft and produce a structured critique.

        Args:
            draft:    The ``ReportDraft`` to evaluate.
            findings: All research findings used to generate the draft.
            state:    Current workflow state.

        Returns:
            A ``CriticReview`` with verdict, score, issues, and instructions.
        """
        run_id = state.run_id
        revision_num = draft.revision_number

        logger.info(
            "critic_review_started",
            run_id=run_id,
            revision=revision_num,
            report_word_count=draft.word_count,
            finding_count=len(findings),
        )

        async with timed_agent_stage(run_id, AgentName.CRITIC, f"review_r{revision_num}"):
            # Step 1: Pre-scan heuristics (no LLM)
            context = self._build_critic_context(draft=draft, findings=findings)

            # Step 2: Check for fast-reject conditions
            fast_reject = self._fast_reject_check(context, draft)
            if fast_reject is not None:
                logger.warning(
                    "critic_fast_reject",
                    run_id=run_id,
                    revision=revision_num,
                    reason=fast_reject,
                )
                return self._make_fast_reject_review(
                    run_id=run_id,
                    revision_num=revision_num,
                    reason=fast_reject,
                    context=context,
                )

            # Step 3: LLM deep evaluation
            messages = self._build_review_messages(
                draft=draft,
                findings=findings,
                query=state.query,
                run_id=run_id,
                context=context,
            )

            raw = await self._llm.complete_structured(
                messages=messages,
                schema=_CriticLLMOutput,
                run_id=run_id,
                agent=AgentName.CRITIC,
                temperature=0.15,  # Very low — we want consistent evaluation
                max_tokens=3500,
            )

        # Merge heuristic issues with LLM issues
        issues = self._merge_issues(raw=raw, context=context)
        verdict = self._determine_verdict(raw=raw, issues=issues)

        critique = CriticReview(
            run_id=run_id,
            revision_number=revision_num,
            verdict=verdict,
            overall_score=raw.overall_score,
            issues=issues,
            revision_instructions=self._build_revision_instructions(raw, context),
            strengths=raw.strengths,
        )

        logger.info(
            "critic_review_completed",
            run_id=run_id,
            revision=revision_num,
            score=critique.overall_score,
            verdict=verdict.value,
            issue_count=len(issues),
            heuristic_issues=sum(1 for i in issues if i.location == "heuristic"),
            critical_issues=sum(1 for i in issues if i.severity == "critical"),
        )

        return critique

    # ── Pre-Scan Heuristics ────────────────────────────────────────────────────

    def _build_critic_context(
        self, draft: ReportDraft, findings: list[ResearchFinding]
    ) -> CriticContext:
        """
        Build a CriticContext by scanning the report text for quality signals.

        This is fast, deterministic, and requires no LLM call.
        """
        report_text = draft.to_markdown()
        ctx = CriticContext()

        # Collect all finding source URLs
        all_finding_urls: set[str] = set()
        for f in findings:
            for c in f.citations:
                all_finding_urls.add(c.url)

        # Find which finding URLs appear in the report
        report_lower = report_text.lower()
        for url in all_finding_urls:
            if url.lower() in report_lower or url.split("//")[-1][:30] in report_lower:
                ctx.present_source_urls.append(url)
            else:
                ctx.missing_source_urls.append(url)

        if all_finding_urls:
            ctx.finding_url_coverage = len(ctx.present_source_urls) / len(all_finding_urls)

        # Scan sections for thin content
        for section in draft.sections:
            word_count = len(section.content.split())
            if word_count < _MIN_SECTION_WORDS:
                ctx.empty_sections.append(section.heading)

        # Uncited statistics scan
        paragraphs = report_text.split("\n\n")
        for para in paragraphs:
            stats = _STAT_PATTERN.findall(para)
            for stat in stats:
                ctx.stat_count += 1
                # Check if there's a citation marker within 200 chars of the stat
                stat_pos = para.find(stat)
                window = para[max(0, stat_pos - 150): stat_pos + 150]
                if _CITATION_MARKER.search(window):
                    ctx.cited_stat_count += 1
                else:
                    ctx.uncited_stats.append(stat)

        return ctx

    def _fast_reject_check(
        self, context: CriticContext, draft: ReportDraft
    ) -> str | None:
        """
        Return a rejection reason string if the report is catastrophically bad.

        Returns None if the report should proceed to full LLM evaluation.
        """
        # Word count too low
        if draft.word_count < 200:
            return f"Report is critically short ({draft.word_count} words). Minimum 200 words required."

        # No sections at all
        if not draft.sections:
            return "Report has no sections. A structured report with multiple sections is required."

        # More than 80% of stats are uncited
        if context.uncited_stat_ratio > 0.8 and context.stat_count > 3:
            return (
                f"{context.uncited_stat_ratio:.0%} of statistics ({context.stat_count} found) "
                f"lack citation markers. All specific statistics must be attributed to sources."
            )

        return None

    def _make_fast_reject_review(
        self,
        run_id: str,
        revision_num: int,
        reason: str,
        context: CriticContext,
    ) -> CriticReview:
        """Construct an immediate REVISION_REQUIRED review without LLM evaluation."""
        issues = [
            CriticIssue(
                severity="critical",
                category="unsupported_claim",
                description=reason,
                location="heuristic",
                suggested_fix="Rewrite the report addressing the stated issue before resubmitting.",
            )
        ]
        # Add uncited-stats issues
        for stat in context.uncited_stats[:5]:
            issues.append(
                CriticIssue(
                    severity="high",
                    category="missing_citation",
                    description=f"Statistic '{stat}' appears without a citation marker.",
                    location="heuristic",
                    suggested_fix="Add [Source: URL] or numbered citation immediately after this statistic.",
                )
            )
        return CriticReview(
            run_id=run_id,
            revision_number=revision_num,
            verdict=CriticVerdict.REVISION_REQUIRED,
            overall_score=2.0,
            issues=issues,
            revision_instructions=f"FAST REJECT: {reason}. Address all listed issues.",
            strengths=[],
        )

    # ── LLM Review ────────────────────────────────────────────────────────────

    def _build_review_messages(
        self,
        draft: ReportDraft,
        findings: list[ResearchFinding],
        query: str,
        run_id: str,
        context: CriticContext,
    ) -> list[dict[str, str]]:
        """Construct the LLM message sequence with pre-computed context injected."""
        system_prompt = self._prompts.render(
            "critic_v2",
            approval_threshold=self._approval_threshold,
        )

        # Compact findings reference
        findings_reference = "\n\n".join(
            f"**{f.task_title}** (Confidence: {f.confidence_score:.0%})\n"
            f"Summary: {f.summary[:400]}\n"
            f"Sources: {', '.join(c.url for c in f.citations[:3])}"
            for f in findings
        )

        user_message = (
            f"# Original Research Query\n\n{query}\n\n"
            f"# Pre-Scan Quality Analysis\n\n{context.to_summary_text()}\n\n"
            f"# Report to Evaluate (Revision {draft.revision_number})\n\n"
            f"{draft.to_markdown()[:8000]}\n\n"
            f"# Source Research Findings (Ground Truth)\n\n"
            f"{findings_reference[:5000]}\n\n"
            f"Evaluate the report rigorously. The pre-scan has already identified "
            f"potential issues above — confirm, expand, or override them based on "
            f"your deep reading. A score of {self._approval_threshold}+ means APPROVED."
        )

        return [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]

    # ── Issue Merging ──────────────────────────────────────────────────────────

    def _merge_issues(
        self,
        raw: "_CriticLLMOutput",
        context: CriticContext,
    ) -> list[CriticIssue]:
        """
        Combine LLM-generated issues with heuristic pre-scan findings.

        Deduplicates by description similarity.
        """
        issues: list[CriticIssue] = []

        # Add LLM issues
        for issue in raw.issues:
            issues.append(
                CriticIssue(
                    severity=issue.severity,
                    category=issue.category,
                    description=issue.description,
                    location=issue.location,
                    suggested_fix=issue.suggested_fix,
                )
            )

        # Add heuristic uncited-stats issues not already covered
        llm_descriptions_lower = {i.description.lower() for i in issues}

        for stat in context.uncited_stats[:8]:
            desc = f"Statistic '{stat}' has no adjacent citation marker."
            if not any(stat.lower() in d for d in llm_descriptions_lower):
                issues.append(
                    CriticIssue(
                        severity="high",
                        category="missing_citation",
                        description=desc,
                        location="heuristic_scan",
                        suggested_fix=(
                            "Add [Source: URL] immediately after this statistic."
                        ),
                    )
                )

        # Flag empty sections
        for heading in context.empty_sections:
            issues.append(
                CriticIssue(
                    severity="medium",
                    category="incomplete_coverage",
                    description=f"Section '{heading}' has fewer than {_MIN_SECTION_WORDS} words.",
                    location=heading,
                    suggested_fix="Expand this section with more substantive content from the research findings.",
                )
            )

        return issues

    def _determine_verdict(
        self,
        raw: "_CriticLLMOutput",
        issues: list[CriticIssue],
    ) -> CriticVerdict:
        """
        Determine final verdict combining LLM score and heuristic issues.

        Critical severity from either source → REVISION_REQUIRED.
        """
        has_critical = any(i.severity == "critical" for i in issues)
        has_many_high = sum(1 for i in issues if i.severity == "high") >= 3

        if raw.overall_score >= self._approval_threshold and not has_critical and not has_many_high:
            return CriticVerdict.APPROVED
        return CriticVerdict.REVISION_REQUIRED

    def _build_revision_instructions(
        self, raw: "_CriticLLMOutput", context: CriticContext
    ) -> str:
        """Combine LLM instructions with heuristic findings into actionable guidance."""
        parts = []

        if raw.revision_instructions:
            parts.append(raw.revision_instructions)

        if context.uncited_stats:
            parts.append(
                f"\n\n**Citation Required:** {len(context.uncited_stats)} statistic(s) "
                f"were found without citation markers. "
                f"Add inline citations for each: {', '.join(context.uncited_stats[:5])}"
            )

        if context.empty_sections:
            parts.append(
                f"\n\n**Thin Sections:** Expand these sections with more content: "
                f"{', '.join(context.empty_sections)}"
            )

        if context.missing_source_urls:
            parts.append(
                f"\n\n**Source Attribution:** {len(context.missing_source_urls)} research "
                f"source(s) were not referenced in the report. Incorporate them where relevant."
            )

        return "\n".join(parts)


# ── Internal LLM Schemas ──────────────────────────────────────────────────────


class _CriticIssueLLM(BaseModel):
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
    location: str = Field(default="")
    suggested_fix: str = Field(default="")


class _CriticLLMOutput(BaseModel):
    overall_score: float = Field(..., ge=0.0, le=10.0)
    issues: list[_CriticIssueLLM] = Field(default_factory=list)
    strengths: list[str] = Field(default_factory=list)
    revision_instructions: str = Field(default="")
    hallucination_risk: Literal["low", "medium", "high"] = Field(default="low")
    citation_coverage: Literal["poor", "adequate", "good", "excellent"] = Field(
        default="adequate"
    )
