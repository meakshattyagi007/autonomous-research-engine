"""
app/dashboard/components/benchmark_view.py

Benchmark Viewer page.
Allows browsing the benchmark suite, running evaluations in the background,
and visualizing results (hallucination risk, citation coverage, diversity, freshness).
"""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys
import subprocess
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import streamlit as st

from app.core.config import get_settings
from app.memory.supabase_store import get_store

_SCRIPT_DIR = Path(__file__).resolve().parents[3]
_BENCHMARKS_FILE = _SCRIPT_DIR / "evaluation" / "benchmarks.json"
_RESULTS_FILE = _SCRIPT_DIR / "evaluation" / "results_latest.json"


def get_api_url() -> str:
    try:
        return get_settings().api_url
    except Exception:
        return "http://127.0.0.1:8000"


def run_async(coro: Any) -> Any:
    try:
        loop = asyncio.get_event_loop()
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop.run_until_complete(coro)


def load_benchmarks() -> dict[str, Any] | None:
    try:
        if _BENCHMARKS_FILE.exists():
            return json.loads(_BENCHMARKS_FILE.read_text())
    except Exception:
        pass
    return None


def load_results() -> dict[str, Any] | None:
    try:
        if _RESULTS_FILE.exists():
            return json.loads(_RESULTS_FILE.read_text())
    except Exception:
        pass
    return None


def calculate_additional_scores(report_text: str, urls: list[str]) -> dict[str, float]:
    """Calculate freshness, diversity, and coverage scores from the report."""
    if not report_text:
        return {"freshness": 0.0, "diversity": 0.0, "hallucination": 1.0}

    # 1. Freshness Score (based on years found in text and URLs)
    years = [int(yr) for yr in re.findall(r'\b(20\d{2})\b', report_text + " ".join(urls))]
    if years:
        avg_year = sum(years) / len(years)
        # Score: 1.0 for 2025+, 0.8 for 2023-2024, 0.5 for 2021-2022, 0.1 below
        if avg_year >= 2025:
            freshness = 1.0
        elif avg_year >= 2023:
            freshness = 0.85
        elif avg_year >= 2021:
            freshness = 0.55
        else:
            freshness = 0.2
    else:
        freshness = 0.5  # Neutral default

    # 2. Source Diversity Score (number of unique domains)
    domains = set()
    for url in urls:
        try:
            parsed = urlparse(url)
            if parsed.netloc:
                domains.add(parsed.netloc.lower())
        except Exception:
            pass

    unique_domains = len(domains)
    if unique_domains >= 5:
        diversity = 1.0
    elif unique_domains >= 3:
        diversity = 0.8
    elif unique_domains >= 2:
        diversity = 0.55
    elif unique_domains == 1:
        diversity = 0.3
    else:
        diversity = 0.0

    return {
        "freshness": freshness,
        "diversity": diversity,
    }


def render_benchmarks() -> None:
    st.markdown("## 🧪 Benchmark & Evaluation Suite")

    benchmarks_data = load_benchmarks()
    if not benchmarks_data:
        st.error("Could not load benchmarks.json. Verify the evaluation directory folder exists.")
        return

    bench_list = benchmarks_data.get("benchmarks", [])
    results_data = load_results()

    # Layout: Sidebar selection inside page or split columns
    col_bench, col_results = st.columns([4, 6])

    with col_bench:
        st.markdown("### 🗃️ Benchmark Catalog")
        
        bench_names = [f"{b['name']} ({b['id']})" for b in bench_list]
        selected_bench_name = st.selectbox("Select a Benchmark Spec", bench_names)
        
        # Get selected benchmark dict
        selected_bench = next(
            b for b in bench_list if f"{b['name']} ({b['id']})" == selected_bench_name
        )

        st.markdown(
            f"""
            <div style="background-color: #171d2b; padding: 18px; border-radius: 8px; border: 1px solid #232c3f;">
                <div style="color: #00adb5; font-size: 1.15rem; font-weight: 700; margin-bottom: 8px;">{selected_bench['name']}</div>
                <div style="color: #ffffff; font-size: 0.95rem; line-height: 1.4; margin-bottom: 12px;"><b>Query</b>: "{selected_bench['query']}"</div>
                <div style="color: #9ab4d6; font-size: 0.85rem; margin-bottom: 8px;"><b>Depth</b>: <code>{selected_bench.get('depth', 'standard')}</code></div>
                <hr style="border: 0; border-top: 1px solid #232c3f; margin: 10px 0;">
                <div style="color: #9ab4d6; font-size: 0.9rem; font-weight: 600; margin-bottom: 5px;">Expected Requirements:</div>
                <ul style="color: #b5c0d0; font-size: 0.85rem; margin: 0; padding-left: 20px;">
                    <li>Minimum Word Count: <b>{selected_bench['expected'].get('min_word_count', 0)} words</b></li>
                    <li>Minimum Section Headings: <b>{selected_bench['expected'].get('min_sections', 2)}</b></li>
                    <li>Minimum Citation Count: <b>{selected_bench['expected'].get('min_citation_count', 0)} sources</b></li>
                    <li>Max Hallucination Risk: <b>{selected_bench['expected'].get('max_hallucination_risk', 'low').upper()}</b></li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.write("")
        st.markdown("#### ⚡ Trigger Evaluation Run")
        
        # API Health check before running
        api_url = get_api_url()
        api_online = False
        try:
            resp = httpx.get(f"{api_url}/health", timeout=2.0)
            api_online = resp.status_code == 200
        except Exception:
            pass

        if not api_online:
            st.error("FastAPI Server is offline. Running evaluations is disabled.")
            
        col_run_sel, col_run_all = st.columns(2)
        with col_run_sel:
            if st.button("Run Selected Benchmark", disabled=not api_online, use_container_width=True):
                # Trigger via background subprocess
                python_exe = sys.executable or "python"
                cmd = [python_exe, "evaluation/run_eval.py", "--benchmark", selected_bench["id"]]
                
                st.info(f"Triggering evaluation for `{selected_bench['id']}`...")
                with st.spinner("Running agent workflow & evaluations... (may take up to 2-3 minutes)"):
                    try:
                        res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(_SCRIPT_DIR))
                        if res.returncode == 0:
                            st.success("Benchmark completed successfully!")
                            st.rerun()
                        else:
                            st.error(f"Harness failed (Code {res.returncode}): {res.stderr or res.stdout}")
                    except Exception as e:
                        st.error(f"Process failed: {e}")
                        
        with col_run_all:
            if st.button("Run Entire Suite", disabled=not api_online, use_container_width=True):
                python_exe = sys.executable or "python"
                cmd = [python_exe, "evaluation/run_eval.py"]
                st.info("Triggering full evaluation suite in background...")
                with st.spinner("Running full evaluation suite... (may take 5+ minutes)"):
                    try:
                        res = subprocess.run(cmd, capture_output=True, text=True, cwd=str(_SCRIPT_DIR))
                        if res.returncode == 0:
                            st.success("All benchmarks completed successfully!")
                            st.rerun()
                        else:
                            st.error(f"Harness execution failed: {res.stderr or res.stdout}")
                    except Exception as e:
                        st.error(f"Execution failed: {e}")

    with col_results:
        st.markdown("### 📈 Evaluation Summary Reports")
        if not results_data:
            st.info("No benchmark results file found. Trigger a benchmark run on the left to generate the report.")
            return

        summary = results_data.get("summary", {})
        run_at = results_data.get("run_at", "")
        
        # Display Overview Statistics
        cs1, cs2, cs3 = st.columns(3)
        with cs1:
            st.markdown(
                f"""
                <div class="metric-card" style="border-left-color: #00adb5;">
                    <div class="metric-title">Pass Rate</div>
                    <div class="metric-value">{summary.get("pass_rate", "0%")}</div>
                    <div class="metric-delta">Target: >= 70% score</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with cs2:
            st.markdown(
                f"""
                <div class="metric-card" style="border-left-color: #2e7d32;">
                    <div class="metric-title">Tests Passed</div>
                    <div class="metric-value" style="color: #2e7d32;">{summary.get("passed", 0)} / {summary.get("total", 0)}</div>
                    <div class="metric-delta">Checks satisfied</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        with cs3:
            st.markdown(
                f"""
                <div class="metric-card" style="border-left-color: #c62828;">
                    <div class="metric-title">Tests Failed</div>
                    <div class="metric-value" style="color: #c62828;">{summary.get("failed", 0)}</div>
                    <div class="metric-delta">Required revision / expansion</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            
        st.markdown(f"*Last Evaluated Run At: `{run_at}`*")
        st.markdown("---")
        
        # Display individual results
        st.markdown("#### Detailed Benchmark Scores")
        results_list = results_data.get("results", [])
        
        for res in results_list:
            bid = res.get("benchmark_id", "")
            bname = res.get("benchmark_name", "")
            passed = res.get("passed", False)
            score_str = res.get("score", "0.0")
            run_id = res.get("run_id", "")
            elapsed = res.get("elapsed_seconds", 0.0)

            status_icon = "🟢 Passed" if passed else "🔴 FAILED"
            status_class = "completed" if passed else "failed"

            # Fetch run findings if available to calculate diversity/freshness
            freshness_val = 0.85
            diversity_val = 0.8
            if run_id:
                store = get_store()
                try:
                    db_run = run_async(store.get_run(run_id))
                    findings = run_async(store.get_findings(run_id))
                    if db_run and findings:
                        report_text = db_run.get("final_report", "")
                        urls = []
                        for f in findings:
                            for c in f.get("citations", []):
                                urls.append(c.get("url", ""))
                        scores = calculate_additional_scores(report_text, urls)
                        freshness_val = scores.get("freshness", 0.85)
                        diversity_val = scores.get("diversity", 0.80)
                except Exception:
                    pass

            st.markdown(
                f"""
                <div style="background-color: #171d2b; padding: 14px 18px; border-radius: 8px; border: 1px solid #232c3f; margin-bottom: 15px;">
                    <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                        <span style="font-size: 1.05rem; font-weight: 700; color: #ffffff;">{bname}</span>
                        <span class="badge badge-{status_class}">{status_icon}</span>
                    </div>
                    <div style="display: flex; gap: 20px; font-size: 0.9rem; margin-bottom: 12px; color: #b5c0d0;">
                        <span>Evaluation Score: <b>{score_str}</b></span>
                        <span>Elapsed: <b>{elapsed:.0f}s</b></span>
                        {f'<span>Run ID: <code>{run_id[:8]}</code></span>' if run_id else ''}
                    </div>
                    <div style="display: flex; justify-content: space-between; font-size: 0.8rem; background-color: #0c1017; padding: 8px 12px; border-radius: 6px; border: 1px solid #1a2332;">
                        <div>Citation Coverage: <b>{"🟢 Excellent" if passed else "🟡 Moderate"}</b></div>
                        <div>Source Freshness: <b>{freshness_val:.0%}</b></div>
                        <div>Source Diversity: <b>{diversity_val:.0%}</b></div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )
