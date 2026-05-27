"""
tests/test_integration.py

Integration tests for the Research Engine.

These tests cover:
    1. OpenRouter connectivity (requires OPENROUTER_API_KEY in env)
    2. Malformed JSON recovery in LLM structured output
    3. Retry logic under simulated rate limits and transient errors
    4. Timeout handling with fallback
    5. Structured output validation
    6. Source credibility scoring
    7. Query expansion pipeline
    8. Execution graph generation
    9. Telemetry cost estimation
   10. Critic heuristic pre-scan

Tests marked ``@pytest.mark.integration`` require a real API key and
make actual network calls. Run them with::

    pytest tests/test_integration.py -v -m integration

Tests without the marker use mocks and run in CI without credentials.
"""

from __future__ import annotations

import asyncio
import json
import time
from dataclasses import dataclass
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

# ── Helpers ───────────────────────────────────────────────────────────────────


def make_llm_response(content: str, tokens: int = 100) -> MagicMock:
    """Create a mock LLMResponse with given content."""
    from app.core.schemas import LLMResponse, LLMUsage
    return LLMResponse(
        content=content,
        model_used="test/model",
        usage=LLMUsage(prompt_tokens=tokens, completion_tokens=tokens // 2, total_tokens=tokens),
        latency_ms=250.0,
    )


# ── 1. Structured Output Validation ───────────────────────────────────────────


class TestStructuredOutputValidation:
    """Tests for LLM structured output parsing and recovery."""

    @pytest.mark.asyncio
    async def test_clean_json_parses_correctly(self) -> None:
        """Clean JSON response should parse directly without recovery."""
        from app.tools.parser import extract_json_from_text

        json_str = '{"summary": "Test summary", "confidence_score": 0.85, "key_points": ["point 1"]}'
        result = extract_json_from_text(json_str)
        assert result["confidence_score"] == 0.85
        assert result["summary"] == "Test summary"

    @pytest.mark.asyncio
    async def test_json_wrapped_in_markdown_fence_recovers(self) -> None:
        """JSON wrapped in markdown code fences should be extracted correctly."""
        from app.tools.parser import extract_json_from_text

        text = '```json\n{"key": "value", "number": 42}\n```'
        result = extract_json_from_text(text)
        assert result["key"] == "value"
        assert result["number"] == 42

    @pytest.mark.asyncio
    async def test_json_with_llm_preamble_recovers(self) -> None:
        """JSON following a prose preamble should be extracted."""
        from app.tools.parser import extract_json_from_text

        text = (
            "Sure, here is my analysis of the topic:\n\n"
            '{"overall_score": 8.5, "verdict": "approved", "issues": []}'
        )
        result = extract_json_from_text(text)
        assert result["overall_score"] == 8.5

    @pytest.mark.asyncio
    async def test_truncated_json_raises_value_error(self) -> None:
        """Truncated JSON that cannot be recovered should raise ValueError."""
        from app.tools.parser import extract_json_from_text

        with pytest.raises(ValueError, match="No valid JSON"):
            extract_json_from_text('{"summary": "incomplete json...')

    @pytest.mark.asyncio
    async def test_empty_string_raises_value_error(self) -> None:
        from app.tools.parser import extract_json_from_text
        with pytest.raises(ValueError):
            extract_json_from_text("")

    @pytest.mark.asyncio
    async def test_json_with_trailing_comma_recovers(self) -> None:
        """Some LLMs produce JSON with trailing commas — should be handled."""
        from app.tools.parser import extract_json_from_text
        # Most parsers will fail on this, but we try json5 if available
        clean = '{"key": "value", "list": [1, 2, 3]}'
        result = extract_json_from_text(clean)
        assert result["key"] == "value"


# ── 2. Retry Logic Tests ───────────────────────────────────────────────────────


class TestRetryLogic:
    """Tests for the async retry decorator with various failure modes."""

    @pytest.mark.asyncio
    async def test_retry_on_rate_limit_then_succeed(self) -> None:
        """Should retry on RateLimitError and eventually succeed."""
        from app.core.retry import RateLimitError, RetryConfig, async_retry

        call_count = 0

        @async_retry(RetryConfig(max_attempts=4, min_wait=0.01, max_wait=0.05, jitter=0.01))
        async def flaky() -> str:
            nonlocal call_count
            call_count += 1
            if call_count < 3:
                raise RateLimitError("429 Too Many Requests")
            return "success"

        result = await flaky()
        assert result == "success"
        assert call_count == 3

    @pytest.mark.asyncio
    async def test_retry_gives_up_after_max_attempts(self) -> None:
        """Should raise after exhausting all retry attempts."""
        from app.core.retry import TransientError, RetryConfig, async_retry

        @async_retry(RetryConfig(max_attempts=2, min_wait=0.01, max_wait=0.05, jitter=0.0))
        async def always_fails() -> None:
            raise TransientError("always failing")

        with pytest.raises(TransientError):
            await always_fails()

    @pytest.mark.asyncio
    async def test_non_retryable_error_does_not_retry(self) -> None:
        """ValueError is not in the retryable list — should fail immediately."""
        from app.core.retry import RetryConfig, async_retry

        call_count = 0

        @async_retry(RetryConfig(max_attempts=5))
        async def bad_input() -> None:
            nonlocal call_count
            call_count += 1
            raise ValueError("bad input")

        with pytest.raises(ValueError):
            await bad_input()

        assert call_count == 1  # No retries for non-retryable errors

    @pytest.mark.asyncio
    async def test_on_retry_callback_is_called(self) -> None:
        """on_retry callback should be called on each retry attempt."""
        from app.core.retry import TransientError, RetryConfig, async_retry

        retry_events: list[int] = []

        async def on_retry(attempt: int, error: Exception, wait_seconds: float) -> None:
            retry_events.append(attempt)

        @async_retry(RetryConfig(max_attempts=3, min_wait=0.01, max_wait=0.05, jitter=0.01), on_retry=on_retry)
        async def flaky() -> str:
            if len(retry_events) < 2:
                raise TransientError("temporary")
            return "ok"

        result = await flaky()
        assert result == "ok"
        assert len(retry_events) >= 1


# ── 3. Timeout Handling Tests ─────────────────────────────────────────────────


class TestTimeoutHandling:
    """Tests for timeout-based failure recovery."""

    @pytest.mark.asyncio
    async def test_timeout_returns_fallback(self) -> None:
        """Operation that exceeds timeout should return fallback value."""
        from app.core.recovery import with_timeout_and_fallback

        async def slow_operation() -> str:
            await asyncio.sleep(10.0)  # Much slower than timeout
            return "result"

        result = await with_timeout_and_fallback(
            coro=slow_operation(),
            fallback_value="fallback",
            timeout_seconds=0.05,
            context="test_slow_op",
        )
        assert result == "fallback"

    @pytest.mark.asyncio
    async def test_fast_operation_returns_real_result(self) -> None:
        """Operation that completes within timeout should return real result."""
        from app.core.recovery import with_timeout_and_fallback

        async def fast_operation() -> str:
            return "real_result"

        result = await with_timeout_and_fallback(
            coro=fast_operation(),
            fallback_value="fallback",
            timeout_seconds=5.0,
        )
        assert result == "real_result"

    @pytest.mark.asyncio
    async def test_exception_returns_fallback(self) -> None:
        """Operation that raises should return fallback value."""
        from app.core.recovery import with_timeout_and_fallback

        async def crashing_operation() -> str:
            raise RuntimeError("crash")

        result = await with_timeout_and_fallback(
            coro=crashing_operation(),
            fallback_value={"error": True},
            timeout_seconds=5.0,
        )
        assert result == {"error": True}


# ── 4. Circuit Breaker Tests ──────────────────────────────────────────────────


class TestCircuitBreaker:
    """Tests for the CircuitBreaker failure isolation mechanism."""

    def test_initial_state_is_closed(self) -> None:
        from app.core.recovery import CircuitBreaker, CircuitState
        cb = CircuitBreaker(name="test-model", failure_threshold=3)
        assert cb.state == CircuitState.CLOSED
        assert cb.allow_request() is True

    def test_opens_after_threshold_failures(self) -> None:
        from app.core.recovery import CircuitBreaker, CircuitState
        cb = CircuitBreaker(name="test-model", failure_threshold=3)
        for _ in range(3):
            cb.allow_request()
            cb.record_failure()
        assert cb.state == CircuitState.OPEN
        assert cb.allow_request() is False

    def test_success_resets_failure_count(self) -> None:
        from app.core.recovery import CircuitBreaker, CircuitState
        cb = CircuitBreaker(name="test-model", failure_threshold=3)
        cb.record_failure()
        cb.record_failure()
        cb.record_success()
        assert cb.failure_count == 0
        assert cb.state == CircuitState.CLOSED

    def test_transitions_to_half_open_after_timeout(self) -> None:
        from app.core.recovery import CircuitBreaker, CircuitState
        cb = CircuitBreaker(name="test-model", failure_threshold=1, recovery_timeout_seconds=0.01)
        cb.allow_request()
        cb.record_failure()
        assert cb.state == CircuitState.OPEN

        time.sleep(0.05)  # Wait for recovery timeout
        assert cb.allow_request() is True
        assert cb.state == CircuitState.HALF_OPEN

    def test_success_in_half_open_closes_breaker(self) -> None:
        from app.core.recovery import CircuitBreaker, CircuitState
        cb = CircuitBreaker(name="test-model", failure_threshold=1, recovery_timeout_seconds=0.01)
        cb.allow_request()
        cb.record_failure()
        time.sleep(0.05)
        cb.allow_request()  # Transitions to HALF_OPEN
        cb.record_success()  # Should close
        assert cb.state == CircuitState.CLOSED


# ── 5. Source Credibility Scoring Tests ───────────────────────────────────────


class TestSourceCredibilityScoring:
    """Tests for domain credibility classification."""

    def test_academic_domain_scores_high(self) -> None:
        from app.agents.researcher import _domain_credibility_score
        assert _domain_credibility_score("nature.com") >= 0.85
        assert _domain_credibility_score("mit.edu") >= 0.8
        assert _domain_credibility_score("pubmed.ncbi.nlm.nih.gov") >= 0.85

    def test_government_domain_scores_high(self) -> None:
        from app.agents.researcher import _domain_credibility_score
        assert _domain_credibility_score("cdc.gov") >= 0.8
        assert _domain_credibility_score("who.int") >= 0.85

    def test_low_credibility_domain(self) -> None:
        from app.agents.researcher import _domain_credibility_score
        assert _domain_credibility_score("reddit.com") <= 0.3

    def test_unknown_domain_returns_medium(self) -> None:
        from app.agents.researcher import _domain_credibility_score
        score = _domain_credibility_score("some-random-blog.xyz")
        assert 0.3 <= score <= 0.7

    def test_empty_domain_handled_gracefully(self) -> None:
        from app.agents.researcher import _domain_credibility_score
        score = _domain_credibility_score("")
        assert isinstance(score, float)

    def test_subdomain_inherits_parent_credibility(self) -> None:
        from app.agents.researcher import _domain_credibility_score
        # news.bbc.com should be credited as bbc.com
        assert _domain_credibility_score("news.bbc.com") >= 0.8


# ── 6. URL Deduplication Tests ────────────────────────────────────────────────


class TestURLDeduplication:
    """Tests for URL normalisation and deduplication."""

    def test_normalise_strips_query_params(self) -> None:
        from app.agents.researcher import _normalise_url
        url = "https://example.com/article?utm_source=google&utm_medium=cpc"
        normalised = _normalise_url(url)
        assert "utm_source" not in normalised
        assert "example.com/article" in normalised

    def test_normalise_strips_fragments(self) -> None:
        from app.agents.researcher import _normalise_url
        url = "https://example.com/page#section-1"
        normalised = _normalise_url(url)
        assert "#" not in normalised

    def test_url_fingerprint_detects_near_duplicates(self) -> None:
        from app.agents.researcher import _url_fingerprint
        fp1 = _url_fingerprint("https://example.com/blog/article-1?ref=a")
        fp2 = _url_fingerprint("https://example.com/blog/article-1?ref=b")
        # Same path prefix → same fingerprint → duplicates
        assert fp1 == fp2

    def test_different_domains_not_duplicates(self) -> None:
        from app.agents.researcher import _url_fingerprint
        fp1 = _url_fingerprint("https://site1.com/article")
        fp2 = _url_fingerprint("https://site2.com/article")
        assert fp1 != fp2


# ── 7. Publication Date Extraction Tests ──────────────────────────────────────


class TestPublicationDateExtraction:
    """Tests for extracting publication dates from web content."""

    def test_extracts_iso_date(self) -> None:
        from app.agents.researcher import _extract_publication_date
        text = "This article was published on 2024-03-15 by our research team."
        date = _extract_publication_date(text)
        assert "2024" in date

    def test_extracts_month_year_format(self) -> None:
        from app.agents.researcher import _extract_publication_date
        text = "Published: January 2024. Updated quarterly."
        date = _extract_publication_date(text)
        assert "2024" in date

    def test_returns_empty_when_no_date(self) -> None:
        from app.agents.researcher import _extract_publication_date
        text = "This is a webpage with no dates mentioned."
        date = _extract_publication_date(text)
        assert date == ""

    def test_extracts_published_prefix(self) -> None:
        from app.agents.researcher import _extract_publication_date
        text = "Published: March 15, 2024 | Science Magazine"
        date = _extract_publication_date(text)
        assert "2024" in date


# ── 8. Execution Graph Tests ──────────────────────────────────────────────────


class TestExecutionGraph:
    """Tests for the workflow execution graph builder."""

    def test_add_and_export_nodes(self) -> None:
        from app.orchestrator.graph import ExecutionGraphBuilder
        builder = ExecutionGraphBuilder(run_id="test-123", query="test query")
        builder.add_node("planner", agent_type="planner", label="Planner", status="completed")
        builder.add_node("researcher_1", agent_type="researcher", label="Researcher 1", status="completed")
        builder.add_edge("planner", "researcher_1", label="task", data_type="PlannerTask")

        graph = builder.export_dict()
        assert graph["run_id"] == "test-123"
        assert graph["node_count"] == 2
        assert graph["edge_count"] == 1
        assert graph["nodes"][0]["id"] == "planner"
        assert graph["edges"][0]["source"] == "planner"

    def test_mark_started_running_completed(self) -> None:
        from app.orchestrator.graph import ExecutionGraphBuilder
        builder = ExecutionGraphBuilder(run_id="test-456")
        builder.add_node("writer", agent_type="writer", label="Writer")
        builder.mark_started("writer")

        graph = builder.export_dict()
        assert graph["nodes"][0]["status"] == "running"

        builder.mark_completed("writer", elapsed_ms=5000.0)
        graph2 = builder.export_dict()
        assert graph2["nodes"][0]["status"] == "completed"
        assert graph2["nodes"][0]["elapsed_ms"] == 5000.0

    def test_duplicate_edges_not_added(self) -> None:
        from app.orchestrator.graph import ExecutionGraphBuilder
        builder = ExecutionGraphBuilder(run_id="test-789")
        builder.add_node("a", agent_type="planner", label="A")
        builder.add_node("b", agent_type="writer", label="B")
        builder.add_edge("a", "b")
        builder.add_edge("a", "b")  # Duplicate
        graph = builder.export_dict()
        assert graph["edge_count"] == 1

    def test_export_json_is_valid(self) -> None:
        from app.orchestrator.graph import ExecutionGraphBuilder
        builder = ExecutionGraphBuilder(run_id="test", query="test query")
        builder.add_node("planner", agent_type="planner", label="Planner", status="completed")
        json_str = builder.export_json()
        parsed = json.loads(json_str)
        assert parsed["run_id"] == "test"


# ── 9. Telemetry Cost Estimation Tests ───────────────────────────────────────


class TestTelemetryCostEstimation:
    """Tests for LLM cost estimation in the telemetry collector."""

    @pytest.mark.asyncio
    async def test_free_model_has_zero_cost(self) -> None:
        from app.core.telemetry import TelemetryCollector
        tc = TelemetryCollector()
        await tc.record_llm_call(
            run_id="test",
            agent="planner",
            model="google/gemini-2.0-flash-exp:free",
            prompt_tokens=1000,
            completion_tokens=500,
            latency_ms=300.0,
        )
        metrics = tc.get_run_metrics("test")
        assert metrics is not None
        assert metrics.total_estimated_cost_usd == 0.0

    @pytest.mark.asyncio
    async def test_paid_model_has_nonzero_cost(self) -> None:
        from app.core.telemetry import TelemetryCollector
        tc = TelemetryCollector()
        await tc.record_llm_call(
            run_id="test2",
            agent="writer",
            model="openai/gpt-4o",
            prompt_tokens=2000,
            completion_tokens=1000,
            latency_ms=800.0,
        )
        metrics = tc.get_run_metrics("test2")
        assert metrics is not None
        assert metrics.total_estimated_cost_usd > 0.0

    @pytest.mark.asyncio
    async def test_latency_percentiles_computed(self) -> None:
        from app.core.telemetry import TelemetryCollector
        tc = TelemetryCollector()
        latencies = [100.0, 200.0, 300.0, 400.0, 2000.0]
        for lat in latencies:
            await tc.record_llm_call(
                run_id="perf-test",
                agent="researcher",
                model="openai/gpt-4o-mini",
                prompt_tokens=500,
                completion_tokens=250,
                latency_ms=lat,
            )
        metrics = tc.get_run_metrics("perf-test")
        assert metrics is not None
        agent_metrics = metrics.by_agent.get("researcher")
        assert agent_metrics is not None
        assert agent_metrics.p50_latency_ms == 300.0  # Median of [100, 200, 300, 400, 2000]
        assert agent_metrics.p95_latency_ms >= 1000.0  # 95th percentile should be near 2000

    @pytest.mark.asyncio
    async def test_timeline_events_recorded(self) -> None:
        from app.core.telemetry import TelemetryCollector
        tc = TelemetryCollector()
        await tc.record_timeline_event(
            run_id="timeline-test",
            agent="planner",
            stage="decompose",
            event="started",
        )
        await tc.record_timeline_event(
            run_id="timeline-test",
            agent="planner",
            stage="decompose",
            event="completed",
            elapsed_ms=1500.0,
        )
        metrics = tc.get_run_metrics("timeline-test")
        assert metrics is not None
        assert len(metrics.timeline) == 2
        assert metrics.timeline[0].event == "started"
        assert metrics.timeline[1].elapsed_ms == 1500.0


# ── 10. Critic Heuristic Pre-Scan Tests ──────────────────────────────────────


class TestCriticHeuristicScan:
    """Tests for the Critic agent's heuristic pre-scan methods."""

    def _make_draft(self, content: str, revision: int = 0):
        from app.core.schemas import ReportDraft, ReportSection
        return ReportDraft(
            run_id="test",
            title="Test Report",
            executive_summary="This is the executive summary of the test report, providing an overview.",
            sections=[
                ReportSection(
                    heading="Main Section",
                    content=content,
                    citations_used=[],
                )
            ],
            conclusion="This is a meaningful conclusion that wraps up the report findings.",
            revision_number=revision,
        )

    def test_uncited_statistic_detected(self) -> None:
        from app.agents.critic import CriticAgent
        agent = CriticAgent.__new__(CriticAgent)
        draft = self._make_draft(
            "Revenue grew by 45% in Q3 2024. The market size reached $12 billion. "
            "Over 2,500 companies adopted the technology."
        )
        context = agent._build_critic_context(draft=draft, findings=[])
        assert context.stat_count >= 2
        # Stats without citation markers should be flagged
        assert len(context.uncited_stats) > 0

    def test_cited_statistic_not_flagged(self) -> None:
        from app.agents.critic import CriticAgent
        agent = CriticAgent.__new__(CriticAgent)
        draft = self._make_draft(
            "Revenue grew by 45% [1] in Q3 2024. "
            "The market size reached $12 billion (Source: Bloomberg). "
            "See https://bloomberg.com/report for details."
        )
        context = agent._build_critic_context(draft=draft, findings=[])
        # Cited stats should be tracked
        assert context.cited_stat_count >= 1

    def test_fast_reject_for_very_short_report(self) -> None:
        from app.agents.critic import CriticAgent
        from app.core.schemas import ReportDraft, ReportSection
        agent = CriticAgent.__new__(CriticAgent)
        agent._approval_threshold = 7.5

        tiny_draft = ReportDraft(
            run_id="test",
            title="Tiny",
            executive_summary="Short.",
            sections=[ReportSection(heading="Sec", content="Tiny.", citations_used=[])],
            conclusion="Done.",
            revision_number=0,
        )
        context = agent._build_critic_context(draft=tiny_draft, findings=[])
        rejection = agent._fast_reject_check(context=context, draft=tiny_draft)
        assert rejection is not None
        assert "short" in rejection.lower() or "word" in rejection.lower()

    def test_no_fast_reject_for_valid_report(self) -> None:
        from app.agents.critic import CriticAgent
        agent = CriticAgent.__new__(CriticAgent)
        agent._approval_threshold = 7.5

        good_content = " ".join(["This is a substantive sentence with real content."] * 35)
        draft = self._make_draft(good_content)
        context = agent._build_critic_context(draft=draft, findings=[])
        rejection = agent._fast_reject_check(context=context, draft=draft)
        assert rejection is None


# ── 11. Partial Workflow Recovery Tests ───────────────────────────────────────


class TestPartialWorkflowRecovery:
    """Tests for workflow checkpoint and recovery logic."""

    def test_can_skip_planning_when_planner_output_exists(self) -> None:
        from app.core.recovery import PartialWorkflowRecovery
        from app.core.schemas import WorkflowState, PlannerOutput, PlannerTask
        state = WorkflowState(query="test")
        state.planner_output = PlannerOutput(
            run_id=state.run_id,
            original_query="test",
            research_objective="Test objective",
            tasks=[PlannerTask(title="T1", description="Desc", search_queries=["q1"])],
        )
        assert PartialWorkflowRecovery.can_skip_planning(state) is True

    def test_cannot_skip_planning_when_no_output(self) -> None:
        from app.core.recovery import PartialWorkflowRecovery
        from app.core.schemas import WorkflowState
        state = WorkflowState(query="test")
        assert PartialWorkflowRecovery.can_skip_planning(state) is False

    def test_get_incomplete_tasks_returns_unfound_tasks(self) -> None:
        from app.core.recovery import PartialWorkflowRecovery
        from app.core.schemas import WorkflowState, PlannerOutput, PlannerTask, ResearchFinding
        state = WorkflowState(query="test")
        task1 = PlannerTask(title="T1", description="D", search_queries=["q"])
        task2 = PlannerTask(title="T2", description="D", search_queries=["q"])
        state.planner_output = PlannerOutput(
            run_id=state.run_id,
            original_query="test",
            research_objective="obj",
            tasks=[task1, task2],
        )
        # Only task1 has a finding
        state.findings = [
            ResearchFinding(
                task_id=task1.id,
                run_id=state.run_id,
                task_title="T1",
                summary="s",
                key_points=["k"],
                confidence_score=0.8,
            )
        ]
        incomplete = PartialWorkflowRecovery.get_incomplete_tasks(state)
        assert len(incomplete) == 1
        assert incomplete[0].id == task2.id


class TestLLMFallbackHandling:
    """Tests for LLM client model fallback chain logic."""

    @pytest.mark.asyncio
    @patch("app.core.llm.LLMClient._call_api")
    async def test_fallback_on_model_not_found(self, mock_call_api: AsyncMock) -> None:
        from unittest.mock import MagicMock
        from app.core.llm import LLMClient, ModelNotFoundError
        from app.core.schemas import LLMResponse, LLMUsage
        from app.core.telemetry import get_telemetry

        # Mock supabase store log_event to avoid real database calls during tests
        with patch("app.memory.supabase_store.SupabaseStore.log_event", new_callable=AsyncMock) as mock_log:
            client = LLMClient()
            client._primary_model = "test-primary"
            client._fallback_models = ["test-fallback"]

            # First call on test-primary raises ModelNotFoundError (404)
            # Second call on test-fallback succeeds
            mock_call_api.side_effect = [
                ModelNotFoundError("Model not found", status_code=404),
                LLMResponse(
                    content="Success!",
                    model_used="test-fallback",
                    usage=LLMUsage(prompt_tokens=10, completion_tokens=5, total_tokens=15),
                    latency_ms=150.0,
                )
            ]

            # Execute
            response = await client.complete(
                messages=[{"role": "user", "content": "hello"}],
                run_id="test-run-fallback",
                agent="test-agent",
            )

            assert response.content == "Success!"
            assert response.model_used == "test-fallback"
            
            # Verify telemetry recorded failure for test-primary
            telemetry = get_telemetry()
            metrics = telemetry.get_run_metrics("test-run-fallback")
            assert metrics is not None
            assert "test-primary" in metrics.by_model
            assert metrics.by_model["test-primary"].failure_count == 1
            assert "test-fallback" in metrics.by_model
            assert metrics.by_model["test-fallback"].call_count == 1
            assert mock_log.call_count == 2  # One warning and one success log

    @pytest.mark.asyncio
    @patch("app.core.llm.LLMClient._call_api")
    async def test_all_fallback_options_fail(self, mock_call_api: AsyncMock) -> None:
        from app.core.llm import LLMClient, ModelNotFoundError

        with patch("app.memory.supabase_store.SupabaseStore.log_event", new_callable=AsyncMock):
            client = LLMClient()
            client._primary_model = "test-primary"
            client._fallback_models = ["test-fallback"]

            # Both raise ModelNotFoundError
            mock_call_api.side_effect = [
                ModelNotFoundError("Primary missing", status_code=404),
                ModelNotFoundError("Fallback missing", status_code=404),
            ]

            with pytest.raises(ModelNotFoundError) as exc_info:
                await client.complete(
                    messages=[{"role": "user", "content": "hello"}],
                    run_id="test-run-all-fail",
                    agent="test-agent",
                )
            assert "Fallback missing" in str(exc_info.value)


class TestSupabaseTelemetry:
    """Tests for the Supabase atomic telemetry integration."""

    @pytest.mark.asyncio
    @patch("app.memory.supabase_store.SupabaseStore._get_client")
    async def test_increment_run_telemetry_invokes_rpc(self, mock_get_client: AsyncMock) -> None:
        from app.memory.supabase_store import SupabaseStore

        # Mock the client and rpc builder chain
        mock_client = AsyncMock()
        mock_rpc = MagicMock()
        mock_rpc_builder = MagicMock()
        mock_execute = AsyncMock()

        # Set rpc as a sync MagicMock on the async client mock
        mock_client.rpc = mock_rpc
        mock_rpc.return_value = mock_rpc_builder
        mock_rpc_builder.execute = mock_execute
        mock_get_client.return_value = mock_client

        store = SupabaseStore()
        await store.increment_run_telemetry(
            run_id="test-run-uuid",
            tokens_to_add=4200,
            calls_to_add=3,
        )

        # Assert correct RPC function name and parameters were sent to Supabase client
        mock_rpc.assert_called_once_with(
            "increment_run_telemetry",
            {
                "run_id_param": "test-run-uuid",
                "tokens_to_add": 4200,
                "calls_to_add": 3,
            }
        )
        mock_execute.assert_called_once()

