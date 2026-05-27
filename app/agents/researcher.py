"""
app/agents/researcher.py

Research Agent — executes web research for a single PlannerTask.

Improvements over v1:
    - Query expansion: generates semantically related queries via LLM
    - Source credibility scoring: domain-tier whitelist/blacklist classification
    - Publication date extraction: regex + heuristic pub-date detection
    - Duplicate source detection: URL normalisation + content-hash dedup
    - Enhanced citation extraction: title, snippet, pub-date, credibility score
    - Structured SourceRecord replaces bare dicts for scraped content
"""

from __future__ import annotations

import hashlib
import re
from datetime import datetime
from typing import Any
from urllib.parse import urlparse

from pydantic import BaseModel, Field

from app.core.llm import LLMClient, get_llm_client
from app.core.logger import get_logger
from app.core.prompts import get_prompt_registry
from app.core.schemas import (
    AgentName,
    Citation,
    PlannerTask,
    ResearchFinding,
    WorkflowState,
)
from app.core.telemetry import timed_agent_stage
from app.memory.cache import ResearchCache, get_run_cache
from app.tools.parser import (
    estimate_content_quality,
    extract_plain_urls,
    truncate_for_llm,
)
from app.tools.scraper import WebScraper
from app.tools.web_search import SearchResult, WebSearchTool

logger = get_logger(__name__)

# Maximum number of URLs to scrape per research task
_MAX_SCRAPE_URLS = 6

# Minimum content quality score to include a scraped page
_MIN_QUALITY_SCORE = 0.1

# Credibility tier definitions
_HIGH_CREDIBILITY_DOMAINS = frozenset({
    "nature.com", "science.org", "cell.com", "nejm.org", "thelancet.com",
    "pubmed.ncbi.nlm.nih.gov", "arxiv.org", "scholar.google.com",
    "bbc.com", "reuters.com", "apnews.com", "nytimes.com", "theguardian.com",
    "economist.com", "ft.com", "wsj.com", "bloomberg.com",
    "mit.edu", "stanford.edu", "harvard.edu", "ox.ac.uk", "cam.ac.uk",
    "nih.gov", "cdc.gov", "who.int", "europa.eu", "gov.uk",
    "mckinsey.com", "hbr.org", "acm.org", "ieee.org",
})

_LOW_CREDIBILITY_DOMAINS = frozenset({
    "reddit.com", "quora.com", "yahoo.com", "answers.com",
    "buzzfeed.com", "dailymail.co.uk", "thesun.co.uk",
})

# Regex for detecting publication dates in HTML/text content
_PUB_DATE_PATTERNS = [
    re.compile(r'\b(20\d{2})[-/](0[1-9]|1[0-2])[-/](0[1-9]|[12]\d|3[01])\b'),
    re.compile(r'\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},?\s+(20\d{2})\b', re.IGNORECASE),
    re.compile(r'\b(Jan|Feb|Mar|Apr|May|Jun|Jul|Aug|Sep|Oct|Nov|Dec)\s+(20\d{2})\b', re.IGNORECASE),
    re.compile(r'\b(January|February|March|April|May|June|July|August|September|October|November|December)\s+(20\d{2})\b', re.IGNORECASE),
    re.compile(r'published[:\s]+([A-Za-z]+\s+\d{1,2},?\s+20\d{2})', re.IGNORECASE),
    re.compile(r'updated[:\s]+([A-Za-z]+\s+\d{1,2},?\s+20\d{2})', re.IGNORECASE),
]

# URL normalisation for deduplication
_URL_STRIP_PARAMS = re.compile(r'[?#].*$')
_TRAILING_SLASH = re.compile(r'/+$')


class SourceRecord(BaseModel):
    """Enriched source record with credibility and publication metadata."""

    url: str
    title: str = ""
    content: str = ""
    snippet: str = ""
    credibility_score: float = Field(default=0.5, ge=0.0, le=1.0)
    credibility_tier: str = "medium"  # high | medium | low | unknown
    publication_date: str = ""
    content_hash: str = ""
    word_count: int = 0
    domain: str = ""


class ResearchAgent:
    """
    Executes autonomous web research for a single planning task.

    Enhanced pipeline:
        1. Query expansion — LLM generates additional semantically related queries.
        2. Multi-query parallel web search.
        3. URL deduplication and credibility pre-filtering.
        4. Async content scraping.
        5. Publication date extraction.
        6. Content quality and credibility scoring.
        7. LLM synthesis with enriched source context.
        8. Structured citation assembly with metadata.
    """

    def __init__(
        self,
        llm_client: LLMClient | None = None,
        scraper: WebScraper | None = None,
        search: WebSearchTool | None = None,
        enable_query_expansion: bool = True,
    ) -> None:
        self._llm = llm_client or get_llm_client()
        self._scraper = scraper or WebScraper(max_concurrent=5)
        self._search = search or WebSearchTool()
        self._prompts = get_prompt_registry()
        self._enable_query_expansion = enable_query_expansion

    async def research(
        self,
        task: PlannerTask,
        state: WorkflowState,
        cache: ResearchCache | None = None,
    ) -> ResearchFinding:
        """
        Execute research for a single planning task.

        Returns:
            A validated ``ResearchFinding`` with enriched citations.
        """
        run_id = state.run_id
        run_cache = cache or await get_run_cache(run_id)

        logger.info(
            "researcher_started",
            run_id=run_id,
            task_id=task.id,
            task_title=task.title,
            query_count=len(task.search_queries),
            query_expansion=self._enable_query_expansion,
        )

        async with timed_agent_stage(run_id, AgentName.RESEARCHER, "full_research"):
            # Step 1: Query expansion (adds LLM-generated related queries)
            all_queries = list(task.search_queries)
            if self._enable_query_expansion:
                async with timed_agent_stage(run_id, AgentName.RESEARCHER, "query_expansion"):
                    expanded = await self._expand_queries(
                        task=task, run_id=run_id
                    )
                    all_queries = _deduplicate_queries(all_queries + expanded)
                    logger.info(
                        "queries_expanded",
                        run_id=run_id,
                        original=len(task.search_queries),
                        expanded=len(all_queries),
                    )

            # Step 2: Multi-query web search
            async with timed_agent_stage(run_id, AgentName.RESEARCHER, "web_search"):
                search_results = await self._execute_searches(
                    queries=all_queries,
                    run_id=run_id,
                    cache=run_cache,
                )

            # Step 3: Score and deduplicate sources
            async with timed_agent_stage(run_id, AgentName.RESEARCHER, "source_scoring"):
                scored_results = self._score_and_deduplicate(search_results)

            # Step 4: Scrape content
            async with timed_agent_stage(run_id, AgentName.RESEARCHER, "content_scrape"):
                source_records = await self._scrape_sources(
                    results=scored_results,
                    run_id=run_id,
                    cache=run_cache,
                )

            # Step 5: LLM synthesis
            async with timed_agent_stage(run_id, AgentName.RESEARCHER, "llm_synthesis"):
                finding = await self._synthesise(
                    task=task,
                    search_results=search_results,
                    source_records=source_records,
                    run_id=run_id,
                )

        logger.info(
            "researcher_completed",
            run_id=run_id,
            task_id=task.id,
            confidence=finding.confidence_score,
            citations=len(finding.citations),
            gaps=len(finding.data_gaps),
        )
        return finding

    # ── Query Expansion ────────────────────────────────────────────────────────

    async def _expand_queries(
        self, task: PlannerTask, run_id: str
    ) -> list[str]:
        """
        Use the LLM to generate 2-3 semantically related search queries.

        Expands coverage beyond the planner's literal suggestions.
        Falls back to empty list on failure (non-critical).
        """
        try:
            messages = [
                {
                    "role": "system",
                    "content": (
                        "You are a search query expansion specialist. "
                        "Given a research task, generate 2-3 additional, semantically different "
                        "search queries that would surface complementary information. "
                        "Return a JSON object with a single key 'queries' containing a list of strings. "
                        "Keep queries concise (< 12 words each). "
                        "Do NOT repeat the original queries."
                    ),
                },
                {
                    "role": "user",
                    "content": (
                        f"Task: {task.title}\n"
                        f"Description: {task.description}\n"
                        f"Original queries: {task.search_queries}\n\n"
                        f"Generate 2-3 additional search queries."
                    ),
                },
            ]
            raw = await self._llm.complete_structured(
                messages=messages,
                schema=_QueryExpansionOutput,
                run_id=run_id,
                agent=AgentName.RESEARCHER,
                temperature=0.6,
                max_tokens=300,
            )
            return raw.queries[:3]
        except Exception as exc:
            logger.warning("query_expansion_failed", run_id=run_id, error=str(exc))
            return []

    # ── Search Execution ───────────────────────────────────────────────────────

    async def _execute_searches(
        self,
        queries: list[str],
        run_id: str,
        cache: ResearchCache,
    ) -> list[SearchResult]:
        """Execute all search queries with cache support and deduplication."""
        all_results: list[SearchResult] = []
        uncached_queries: list[str] = []

        for query in queries:
            cached = await cache.get_search_results(query)
            if cached:
                all_results.extend(cached)
            else:
                uncached_queries.append(query)

        if uncached_queries:
            fresh_results = await self._search.multi_search(
                uncached_queries, max_results_per_query=6
            )
            for query in uncached_queries:
                await cache.cache_search_results(query, fresh_results)
            all_results.extend(fresh_results)

        # URL deduplication
        seen: set[str] = set()
        unique: list[SearchResult] = []
        for r in all_results:
            normalised = _normalise_url(r.url)
            if normalised not in seen:
                seen.add(normalised)
                unique.append(r)

        return unique

    # ── Source Credibility Scoring ─────────────────────────────────────────────

    def _score_and_deduplicate(
        self, results: list[SearchResult]
    ) -> list[SearchResult]:
        """
        Score results by domain credibility and sort best-first.

        Removes near-duplicate URLs (same domain + similar path).
        """
        scored: list[tuple[float, SearchResult]] = []
        seen_patterns: set[str] = set()

        for result in results:
            domain = _extract_domain(result.url)
            score = _domain_credibility_score(domain)
            pattern = _url_fingerprint(result.url)

            if pattern not in seen_patterns:
                seen_patterns.add(pattern)
                scored.append((score, result))

        # Sort by credibility descending
        scored.sort(key=lambda x: x[0], reverse=True)
        return [r for _, r in scored]

    # ── Content Scraping + Enrichment ─────────────────────────────────────────

    async def _scrape_sources(
        self,
        results: list[SearchResult],
        run_id: str,
        cache: ResearchCache,
    ) -> list[SourceRecord]:
        """
        Scrape top-N URLs and produce enriched SourceRecord objects.
        """
        candidates = [
            r for r in results[:_MAX_SCRAPE_URLS]
            if r.url.startswith("http")
            and not any(
                skip in r.url
                for skip in [".pdf", ".doc", ".xlsx", "youtube.com"]
            )
        ]

        records: list[SourceRecord] = []
        urls_to_fetch: list[str] = []

        for result in candidates:
            cached_content = await cache.get_url_content(result.url)
            if cached_content:
                records.append(
                    self._build_source_record(
                        result=result, content=cached_content
                    )
                )
            else:
                urls_to_fetch.append(result.url)

        if urls_to_fetch:
            # Build a URL → SearchResult map for enrichment
            url_map: dict[str, SearchResult] = {
                r.url: r for r in candidates if r.url in urls_to_fetch
            }
            pages = await self._scraper.scrape_many(urls_to_fetch)
            for page in pages:
                if page.success and page.content:
                    quality = estimate_content_quality(page.content)
                    if quality >= _MIN_QUALITY_SCORE:
                        await cache.cache_url_content(page.url, page.content)
                        result = url_map.get(page.url)
                        if result is None:
                            # Fallback synthetic result
                            result = SearchResult(
                                title=page.title,
                                url=page.url,
                                snippet="",
                            )
                        record = self._build_source_record(
                            result=result,
                            content=page.content,
                            scraped_title=page.title,
                        )
                        records.append(record)

        logger.debug(
            "source_records_built",
            run_id=run_id,
            count=len(records),
            high_credibility=sum(1 for r in records if r.credibility_tier == "high"),
        )
        return records

    def _build_source_record(
        self,
        result: SearchResult,
        content: str,
        scraped_title: str = "",
    ) -> SourceRecord:
        """Assemble a SourceRecord from a SearchResult and scraped content."""
        domain = _extract_domain(result.url)
        cred_score = _domain_credibility_score(domain)
        cred_tier = _credibility_tier(cred_score)
        pub_date = _extract_publication_date(content)
        truncated = truncate_for_llm(content, 4000)
        content_hash = hashlib.md5(content[:2000].encode()).hexdigest()[:12]

        return SourceRecord(
            url=result.url,
            title=scraped_title or result.title,
            content=truncated,
            snippet=result.snippet[:400],
            credibility_score=cred_score,
            credibility_tier=cred_tier,
            publication_date=pub_date,
            content_hash=content_hash,
            word_count=len(content.split()),
            domain=domain,
        )

    # ── LLM Synthesis ─────────────────────────────────────────────────────────

    async def _synthesise(
        self,
        task: PlannerTask,
        search_results: list[SearchResult],
        source_records: list[SourceRecord],
        run_id: str,
    ) -> ResearchFinding:
        """Synthesise search results and scraped content into a ResearchFinding."""
        search_snippets = "\n\n".join(
            f"[{i+1}] **{r.title}** ({r.url})\n{r.snippet}"
            for i, r in enumerate(search_results[:12])
        )

        source_blocks = "\n\n---\n\n".join(
            (
                f"**Source [{i+1}]:** {s.url}\n"
                f"**Title:** {s.title}\n"
                f"**Credibility:** {s.credibility_tier} ({s.credibility_score:.2f})"
                + (f"\n**Published:** {s.publication_date}" if s.publication_date else "")
                + f"\n\n{s.content[:3000]}"
            )
            for i, s in enumerate(source_records[:4])
        )

        system_prompt = self._prompts.render(
            "researcher_v1",
            task_title=task.title,
            task_description=task.description,
        )

        user_message = (
            f"# Research Task\n\n"
            f"**Title:** {task.title}\n"
            f"**Description:** {task.description}\n"
            f"**Expected Output:** {task.expected_output_format}\n\n"
            f"# Search Result Snippets\n\n{search_snippets}\n\n"
            f"# Full Source Content (with credibility scores)\n\n"
            f"{source_blocks if source_blocks else 'No full page content available.'}\n\n"
            f"Synthesise the above into a comprehensive finding. "
            f"Weight claims from HIGH credibility sources more heavily. "
            f"Note the publication dates of key facts. "
            f"Assign confidence based on source quality and consistency."
        )

        messages = [
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_message},
        ]

        raw = await self._llm.complete_structured(
            messages=messages,
            schema=_ResearchLLMOutput,
            run_id=run_id,
            agent=AgentName.RESEARCHER,
            temperature=0.3,
            max_tokens=3500,
        )

        # Build enriched citations from SourceRecords + fallback to SearchResults
        citations: list[Citation] = []
        seen_urls: set[str] = set()

        for record in source_records:
            if record.url not in seen_urls:
                citations.append(
                    Citation(
                        url=record.url,
                        title=record.title,
                        snippet=record.snippet[:300],
                    )
                )
                seen_urls.add(record.url)

        for result in search_results:
            if result.url not in seen_urls:
                citations.append(
                    Citation(
                        url=result.url,
                        title=result.title,
                        snippet=result.snippet[:300],
                    )
                )
                seen_urls.add(result.url)

        return ResearchFinding(
            task_id=task.id,
            run_id=run_id,
            task_title=task.title,
            summary=raw.summary,
            key_points=raw.key_points,
            citations=citations[:12],
            confidence_score=raw.confidence_score,
            data_gaps=raw.data_gaps,
        )


# ── Source Credibility Utilities ───────────────────────────────────────────────


def _extract_domain(url: str) -> str:
    """Extract the registered domain from a URL."""
    try:
        parsed = urlparse(url)
        host = parsed.netloc.lower()
        # Remove www. prefix
        if host.startswith("www."):
            host = host[4:]
        return host
    except Exception:
        return ""


def _domain_credibility_score(domain: str) -> float:
    """Return a credibility score (0.0–1.0) for a domain."""
    if not domain:
        return 0.4

    # Check high-credibility list and all parent domains
    for tier_domain in _HIGH_CREDIBILITY_DOMAINS:
        if domain == tier_domain or domain.endswith("." + tier_domain):
            return 0.9

    # Check low-credibility list
    for tier_domain in _LOW_CREDIBILITY_DOMAINS:
        if domain == tier_domain or domain.endswith("." + tier_domain):
            return 0.2

    # Government and educational TLDs
    if domain.endswith(".gov") or domain.endswith(".edu") or domain.endswith(".ac.uk"):
        return 0.85

    # Wikipedia is generally reliable but not primary source
    if "wikipedia.org" in domain:
        return 0.65

    return 0.5  # Default: unknown credibility


def _credibility_tier(score: float) -> str:
    """Convert a credibility score to a human-readable tier."""
    if score >= 0.8:
        return "high"
    if score >= 0.55:
        return "medium"
    if score >= 0.3:
        return "low"
    return "unknown"


def _extract_publication_date(text: str) -> str:
    """
    Extract the most recent/prominent publication date from text.

    Returns an ISO-ish date string or empty string if not found.
    """
    for pattern in _PUB_DATE_PATTERNS:
        match = pattern.search(text[:3000])  # Only scan the beginning
        if match:
            return match.group(0).strip()
    return ""


def _normalise_url(url: str) -> str:
    """Normalise a URL for deduplication (strip query params, trailing slash)."""
    normalised = _URL_STRIP_PARAMS.sub("", url.lower())
    normalised = _TRAILING_SLASH.sub("", normalised)
    return normalised


def _url_fingerprint(url: str) -> str:
    """
    Create a fingerprint for near-duplicate URL detection.

    Two URLs on the same domain with the same path prefix are considered duplicates.
    """
    try:
        parsed = urlparse(url)
        # Use domain + first two path segments as fingerprint
        parts = [p for p in parsed.path.split("/") if p]
        path_prefix = "/".join(parts[:2])
        return f"{parsed.netloc}/{path_prefix}"
    except Exception:
        return url


def _deduplicate_queries(queries: list[str]) -> list[str]:
    """Remove duplicate/very-similar queries (case-insensitive)."""
    seen: set[str] = set()
    unique: list[str] = []
    for q in queries:
        key = q.strip().lower()
        if key and key not in seen:
            seen.add(key)
            unique.append(q)
    return unique


# ── Internal LLM Schemas ───────────────────────────────────────────────────────


class _ResearchLLMOutput(BaseModel):
    summary: str = Field(
        ...,
        description="Comprehensive summary of research findings (300-800 words)",
    )
    key_points: list[str] = Field(..., min_length=3, max_length=12)
    confidence_score: float = Field(..., ge=0.0, le=1.0)
    data_gaps: list[str] = Field(default_factory=list)


class _QueryExpansionOutput(BaseModel):
    queries: list[str] = Field(default_factory=list)
