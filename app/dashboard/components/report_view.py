"""
app/dashboard/components/report_view.py

Report Viewer displaying the generated research report,
critic audit outcomes, and scraped citation source metadata.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any

import httpx
import pandas as pd
import streamlit as st

from app.core.config import get_settings
from app.memory.supabase_store import get_store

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


def render_report_viewer() -> None:
    st.markdown("## 🔍 Research Report Viewer")

    selected_run_id = st.session_state.get("selected_run_id")

    if not selected_run_id:
        st.info("💡 Select a research run on the 'Overview' tab to view its generated report.")
        return

    # Fetch run details from DB
    store = get_store()
    with st.spinner("Retrieving report details from database..."):
        try:
            run = run_async(store.get_run(selected_run_id))
            findings = run_async(store.get_findings(selected_run_id))
            critiques = run_async(store.get_critiques(selected_run_id))
        except Exception as e:
            st.error(f"Failed to fetch records: {e}")
            return

    if not run:
        st.error(f"Run '{selected_run_id}' not found.")
        return

    # Tabs for Report, Critic, and Citations
    tab_report, tab_critic, tab_sources = st.tabs(
        ["📄 Final Report", "⚖️ Critic Audits", "📚 Cited Sources Index"]
    )

    # ── Tab 1: Final Report Markdown ──────────────────────────────────────────
    with tab_report:
        report_markdown = run.get("final_report")
        status = run.get("status", "")

        if not report_markdown:
            # Check if active in memory and has a draft
            api_url = get_api_url()
            try:
                resp = httpx.get(f"{api_url}/research/{selected_run_id}", timeout=2.0)
                if resp.status_code == 200:
                    status_data = resp.json()
                    report_markdown = status_data.get("final_report_markdown")
            except Exception:
                pass

        if report_markdown:
            st.markdown(f"### {run.get('query', 'Research Report')}")
            st.write("")
            st.markdown(report_markdown, unsafe_allow_html=True)
        else:
            if status in ("completed", "failed"):
                st.warning(f"No report available for this run (Status: {status}).")
            else:
                st.info(
                    f"Research is currently in progress (Current Status: **{status.upper()}**). "
                    "Select refresh on the 'Overview' panel to check for drafts."
                )

    # ── Tab 2: Critic Audits ──────────────────────────────────────────────────
    with tab_critic:
        if not critiques:
            st.info("No critic reviews have been generated for this run yet.")
        else:
            st.markdown("### 🔍 Critic Evaluation Records")
            for crit in critiques:
                rev_num = crit.get("revision_number", 0)
                score = crit.get("overall_score", 0.0)
                verdict = crit.get("verdict", "REVISION_REQUIRED")
                passed = crit.get("passed", False)
                created_at = crit.get("created_at", "")

                verdict_color = "#2e7d32" if passed else "#c62828"
                border_color = "#2e7d32" if passed else "#c62828"

                st.markdown(
                    f"""
                    <div style="background-color: #171d2b; padding: 15px 20px; border-radius: 8px; border-left: 5px solid {border_color}; margin-bottom: 20px;">
                        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 8px;">
                            <span style="font-size: 1.15rem; font-weight: 700; color: #ffffff;">Review Revision #{rev_num}</span>
                            <span class="badge" style="background-color: {verdict_color}; color: #ffffff;">{verdict}</span>
                        </div>
                        <div style="font-size: 1.6rem; font-weight: 800; color: #ffffff; margin-bottom: 5px;">Score: {score:.1f} / 10.0</div>
                        <div style="color: #7283a0; font-size: 0.8rem; margin-bottom: 12px;">Audited on: {created_at}</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

                # Issues list
                issues = crit.get("issues")
                if issues and isinstance(issues, list):
                    # Filter out empty or non-dictionary items
                    valid_issues = [i for i in issues if isinstance(i, dict) and i]
                    if valid_issues:
                        st.markdown("##### ⚠️ Flagged Issues & Improvements")
                        df_issues = pd.DataFrame(valid_issues)
                        
                        # Ensure expected columns are present to avoid key/formatting errors
                        expected_cols = ["severity", "category", "description", "location", "suggested_fix"]
                        for col in expected_cols:
                            if col not in df_issues.columns:
                                df_issues[col] = ""

                        st.dataframe(
                            df_issues.rename(
                                columns={
                                    "severity": "Severity",
                                    "category": "Category",
                                    "description": "Issue Description",
                                    "location": "Location",
                                    "suggested_fix": "Suggested Fix",
                                }
                            ),
                            use_container_width=True,
                            hide_index=True,
                        )
                    else:
                        st.success("🎉 No issues identified! Approved with flying colors.")
                else:
                    st.success("🎉 No issues identified! Approved with flying colors.")
                
                st.write("")

    # ── Tab 3: Cited Sources Index ──────────────────────────────────────────
    with tab_sources:
        if not findings:
            st.info("No research findings or citations recorded for this run.")
        else:
            st.markdown("### 📚 Researched Sources & Citation Metadata")

            # Accumulate all citations from findings
            unique_citations: dict[str, dict[str, Any]] = {}
            for f in findings:
                c_list = f.get("citations") or []
                for c in c_list:
                    url = c.get("url", "")
                    if url and url not in unique_citations:
                        unique_citations[url] = c

            if not unique_citations:
                st.info("No explicit source URLs extracted in the citations.")
            else:
                st.write(f"Total Unique Sources Analyzed: **{len(unique_citations)}**")
                
                for idx, (url, cite) in enumerate(unique_citations.items()):
                    title = cite.get("title") or "Source Document"
                    snippet = cite.get("snippet") or "No preview snippet available."
                    pub_date = cite.get("publication_date") or "Unknown"
                    cred_score = cite.get("credibility_score", 0.5)
                    cred_tier = cite.get("credibility_tier", "medium")

                    # Map credibility tier to color
                    tier_colors = {
                        "high": "#00e676",
                        "medium": "#ff9100",
                        "low": "#ff1744",
                    }
                    tier_color = tier_colors.get(cred_tier.lower(), "#90a4ae")

                    st.markdown(
                        f"""
                        <div style="background-color: #171d2b; padding: 16px; border-radius: 8px; border: 1px solid #232c3f; margin-bottom: 15px;">
                            <div style="display: flex; justify-content: space-between; align-items: flex-start; margin-bottom: 8px;">
                                <div style="min-width: 0; flex-grow: 1;">
                                    <a href="{url}" target="_blank" style="color: #00adb5; font-size: 1.1rem; font-weight: 600; text-decoration: none; word-break: break-all;">{title}</a>
                                    <div style="color: #7283a0; font-size: 0.8rem; font-family: monospace; margin-top: 2px;">{url}</div>
                                </div>
                                <div style="text-align: right; flex-shrink: 0; padding-left: 10px;">
                                    <span class="badge" style="background-color: {tier_color}; color: #000000; font-weight: 700;">Credibility: {cred_tier.upper()} ({cred_score:.0%})</span>
                                </div>
                            </div>
                            <div style="background-color: #0c1017; padding: 10px 14px; border-radius: 6px; border-left: 3px solid #00adb5; font-size: 0.9rem; color: #b5c0d0; line-height: 1.4; margin-bottom: 8px;">
                                <i>"{snippet}"</i>
                            </div>
                            <div style="color: #7283a0; font-size: 0.75rem;">
                                📅 Published Date: <b>{pub_date}</b>
                            </div>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
