"""
evaluation/run_eval.py

Evaluation harness for the Autonomous Multi-Agent Research Engine.

Runs benchmark prompts against a live or local API instance and
scores responses against expected output requirements.

Usage::

    # Run all benchmarks against local instance
    python evaluation/run_eval.py --api-url http://localhost:8000

    # Run a specific benchmark
    python evaluation/run_eval.py --benchmark bench_002

    # Run with depth override
    python evaluation/run_eval.py --depth quick --max-wait 120

    # Output results to file
    python evaluation/run_eval.py --output evaluation/results_latest.json
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import httpx

# Resolve paths relative to this script
_SCRIPT_DIR = Path(__file__).parent
_BENCHMARKS_FILE = _SCRIPT_DIR / "benchmarks.json"
_DEFAULT_POLL_INTERVAL = 10  # seconds
_DEFAULT_MAX_WAIT = 600  # 10 minutes max per benchmark


@dataclass
class EvalResult:
    """Result of evaluating one benchmark."""

    benchmark_id: str
    benchmark_name: str
    query: str
    passed: bool
    run_id: str = ""
    status: str = "unknown"
    total_score: float = 0.0
    max_score: float = 0.0
    checks: list[dict[str, Any]] = field(default_factory=list)
    report_preview: str = ""
    error: str = ""
    elapsed_seconds: float = 0.0

    def score_percentage(self) -> float:
        if self.max_score == 0:
            return 0.0
        return round(self.total_score / self.max_score * 100, 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "benchmark_id": self.benchmark_id,
            "benchmark_name": self.benchmark_name,
            "query": self.query,
            "passed": self.passed,
            "run_id": self.run_id,
            "status": self.status,
            "score": f"{self.total_score:.1f}/{self.max_score:.1f} ({self.score_percentage()}%)",
            "checks": self.checks,
            "report_preview": self.report_preview[:300] + "..." if len(self.report_preview) > 300 else self.report_preview,
            "error": self.error,
            "elapsed_seconds": round(self.elapsed_seconds, 1),
        }


@dataclass
class EvalSuite:
    """Aggregated results across all benchmarks."""

    results: list[EvalResult] = field(default_factory=list)
    run_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    api_url: str = ""

    @property
    def passed_count(self) -> int:
        return sum(1 for r in self.results if r.passed)

    @property
    def total_count(self) -> int:
        return len(self.results)

    @property
    def pass_rate(self) -> float:
        if not self.results:
            return 0.0
        return round(self.passed_count / self.total_count * 100, 1)

    def to_dict(self) -> dict[str, Any]:
        return {
            "run_at": self.run_at,
            "api_url": self.api_url,
            "summary": {
                "total": self.total_count,
                "passed": self.passed_count,
                "failed": self.total_count - self.passed_count,
                "pass_rate": f"{self.pass_rate}%",
            },
            "results": [r.to_dict() for r in self.results],
        }


# ── Evaluation Logic ──────────────────────────────────────────────────────────


def _check_word_count(report: str, expected: dict) -> dict[str, Any]:
    """Check that the report meets the minimum word count."""
    words = len(report.split())
    minimum = expected.get("min_word_count", 0)
    passed = words >= minimum
    return {
        "check": "word_count",
        "passed": passed,
        "value": words,
        "required": minimum,
        "score": 1.0 if passed else 0.0,
        "max_score": 1.0,
    }


def _check_citation_count(response_data: dict, expected: dict) -> dict[str, Any]:
    """Check citation count from the API response."""
    # We check for markdown link patterns in the report
    import re
    report = response_data.get("final_report_markdown", "") or ""
    citation_pattern = re.compile(r'\[.+?\]\(https?://\S+?\)')
    citations = citation_pattern.findall(report)
    count = len(citations)
    minimum = expected.get("min_citation_count", 0)
    passed = count >= minimum
    return {
        "check": "citation_count",
        "passed": passed,
        "value": count,
        "required": minimum,
        "score": 1.0 if passed else 0.0,
        "max_score": 1.0,
    }


def _check_required_topics(report: str, expected: dict) -> dict[str, Any]:
    """Check that required topics appear in the report (loose keyword match)."""
    required_topics = expected.get("required_topics", [])
    if not required_topics:
        return {"check": "required_topics", "passed": True, "score": 1.0, "max_score": 1.0}

    report_lower = report.lower()
    found = []
    missing = []
    for topic in required_topics:
        # Check if ANY keyword from the topic appears
        keywords = topic.lower().replace("(", "").replace(")", "").split(" or ")
        topic_found = any(kw.strip() in report_lower for kw in keywords)
        (found if topic_found else missing).append(topic)

    coverage = len(found) / len(required_topics)
    passed = coverage >= 0.75  # Require 75% topic coverage

    return {
        "check": "required_topics",
        "passed": passed,
        "value": f"{len(found)}/{len(required_topics)} topics found",
        "found_topics": found,
        "missing_topics": missing,
        "coverage": round(coverage * 100, 1),
        "score": round(coverage, 2),
        "max_score": 1.0,
    }


def _check_forbidden_claims(report: str, expected: dict) -> dict[str, Any]:
    """Check that forbidden claims do not appear verbatim in the report."""
    forbidden = expected.get("forbidden_claims", [])
    if not forbidden:
        return {"check": "forbidden_claims", "passed": True, "score": 1.0, "max_score": 1.0}

    report_lower = report.lower()
    found_forbidden = [
        claim for claim in forbidden
        if any(
            keyword.strip().lower() in report_lower
            for keyword in claim.split()
            if len(keyword) > 4  # Skip short words
        )
    ]

    passed = len(found_forbidden) == 0
    return {
        "check": "forbidden_claims",
        "passed": passed,
        "found_forbidden": found_forbidden,
        "score": 0.0 if found_forbidden else 1.0,
        "max_score": 1.0,
    }


def _check_section_count(report: str, expected: dict) -> dict[str, Any]:
    """Check that the report has enough sections (## headings)."""
    import re
    sections = re.findall(r'^## .+', report, re.MULTILINE)
    count = len(sections)
    minimum = expected.get("min_sections", 2)
    passed = count >= minimum
    return {
        "check": "section_count",
        "passed": passed,
        "value": count,
        "required": minimum,
        "score": 1.0 if passed else 0.5 if count > 0 else 0.0,
        "max_score": 1.0,
    }


def _evaluate_report(
    response_data: dict,
    benchmark: dict,
) -> tuple[float, float, list[dict]]:
    """
    Run all quality checks against a completed report.

    Returns:
        (total_score, max_score, checks_list)
    """
    report = response_data.get("final_report_markdown", "") or ""
    expected = benchmark.get("expected", {})

    checks = [
        _check_word_count(report, expected),
        _check_section_count(report, expected),
        _check_required_topics(report, expected),
        _check_forbidden_claims(report, expected),
        _check_citation_count(response_data, expected),
    ]

    total_score = sum(c["score"] for c in checks)
    max_score = sum(c["max_score"] for c in checks)
    return total_score, max_score, checks


# ── API Client ────────────────────────────────────────────────────────────────


async def start_research(
    client: httpx.AsyncClient, api_url: str, query: str, depth: str
) -> str:
    """Submit a research query and return the run_id."""
    resp = await client.post(
        f"{api_url}/research",
        json={"query": query, "depth": depth},
        timeout=30.0,
    )
    resp.raise_for_status()
    data = resp.json()
    return data["run_id"]


async def poll_until_done(
    client: httpx.AsyncClient,
    api_url: str,
    run_id: str,
    poll_interval: float,
    max_wait: float,
) -> dict[str, Any]:
    """Poll the status endpoint until the workflow completes or times out."""
    deadline = time.monotonic() + max_wait
    while time.monotonic() < deadline:
        resp = await client.get(f"{api_url}/research/{run_id}", timeout=15.0)
        resp.raise_for_status()
        data = resp.json()
        st = data.get("status", "")
        pct = data.get("completion_percentage", 0.0)
        print(f"  [{run_id[:8]}] Status: {st} ({pct:.0f}%)", flush=True)

        if st in ("completed", "failed"):
            return data

        await asyncio.sleep(poll_interval)

    raise TimeoutError(f"Run {run_id} did not complete within {max_wait}s")


# ── Main Harness ──────────────────────────────────────────────────────────────


async def run_benchmark(
    client: httpx.AsyncClient,
    api_url: str,
    benchmark: dict,
    depth_override: str | None,
    poll_interval: float,
    max_wait: float,
) -> EvalResult:
    """Run a single benchmark and return its EvalResult."""
    bench_id = benchmark["id"]
    bench_name = benchmark["name"]
    query = benchmark["query"]
    depth = depth_override or benchmark.get("depth", "standard")

    print(f"\n{'='*60}")
    print(f"Benchmark: {bench_name} ({bench_id})")
    print(f"Depth: {depth}")
    print(f"Query: {query[:80]}...")

    start_time = time.monotonic()
    result = EvalResult(
        benchmark_id=bench_id,
        benchmark_name=bench_name,
        query=query,
        passed=False,
    )

    try:
        run_id = await start_research(client, api_url, query, depth)
        result.run_id = run_id
        print(f"  Run started: {run_id}")

        response_data = await poll_until_done(
            client, api_url, run_id, poll_interval, max_wait
        )
        result.status = response_data.get("status", "unknown")

        if result.status == "failed":
            result.error = response_data.get("error_message", "Unknown failure")
            print(f"  ✗ FAILED: {result.error}")
        else:
            total_score, max_score, checks = _evaluate_report(response_data, benchmark)
            result.total_score = total_score
            result.max_score = max_score
            result.checks = checks
            result.passed = (total_score / max_score) >= 0.7  # 70% pass threshold
            result.report_preview = (response_data.get("final_report_markdown") or "")[:400]

            status_icon = "✓" if result.passed else "✗"
            print(f"  {status_icon} Score: {total_score:.1f}/{max_score:.1f} ({result.score_percentage()}%)")
            for check in checks:
                check_icon = "✓" if check["passed"] else "✗"
                print(f"    {check_icon} {check['check']}: {check.get('value', check['passed'])}")

    except TimeoutError as e:
        result.error = str(e)
        result.status = "timeout"
        print(f"  ✗ TIMEOUT: {e}")
    except Exception as e:
        result.error = str(e)
        result.status = "error"
        print(f"  ✗ ERROR: {e}")

    result.elapsed_seconds = time.monotonic() - start_time
    return result


async def main(args: argparse.Namespace) -> None:
    benchmarks_data = json.loads(_BENCHMARKS_FILE.read_text())
    all_benchmarks = benchmarks_data["benchmarks"]

    # Filter if specific benchmark requested
    if args.benchmark:
        all_benchmarks = [b for b in all_benchmarks if b["id"] == args.benchmark]
        if not all_benchmarks:
            print(f"ERROR: Benchmark '{args.benchmark}' not found.")
            sys.exit(1)

    suite = EvalSuite(api_url=args.api_url)

    async with httpx.AsyncClient() as client:
        # Verify API is up
        try:
            resp = await client.get(f"{args.api_url}/health", timeout=10.0)
            resp.raise_for_status()
            print(f"✓ API is healthy at {args.api_url}")
        except Exception as e:
            print(f"✗ Cannot reach API at {args.api_url}: {e}")
            sys.exit(1)

        for benchmark in all_benchmarks:
            result = await run_benchmark(
                client=client,
                api_url=args.api_url,
                benchmark=benchmark,
                depth_override=args.depth,
                poll_interval=args.poll_interval,
                max_wait=args.max_wait,
            )
            suite.results.append(result)

    # Print summary
    print(f"\n{'='*60}")
    print("EVALUATION SUMMARY")
    print(f"{'='*60}")
    print(f"Passed: {suite.passed_count}/{suite.total_count} ({suite.pass_rate}%)")

    for result in suite.results:
        icon = "✓" if result.passed else "✗"
        print(f"  {icon} {result.benchmark_name}: {result.score_percentage()}% in {result.elapsed_seconds:.0f}s")

    # Save results
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(suite.to_dict(), indent=2))
    print(f"\nResults saved to: {output_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Research Engine Evaluation Harness")
    parser.add_argument("--api-url", default="http://localhost:8000", help="Base URL of the API")
    parser.add_argument("--benchmark", default=None, help="Run only this benchmark ID")
    parser.add_argument("--depth", default=None, help="Override depth for all benchmarks")
    parser.add_argument("--poll-interval", type=float, default=_DEFAULT_POLL_INTERVAL)
    parser.add_argument("--max-wait", type=float, default=_DEFAULT_MAX_WAIT)
    parser.add_argument("--output", default="evaluation/results_latest.json")
    args = parser.parse_args()

    asyncio.run(main(args))
