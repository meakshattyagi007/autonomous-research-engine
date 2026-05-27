"""
app/dashboard/components/overview.py

Overview page: backend health, active-run counters, query dispatcher, and
the recent-runs list.

Fragment boundary
─────────────────
  ┌─────────────────────────────────────────────────────────────────────┐
  │  [FRAGMENT — refreshes every 5 s]                                   │
  │  • API Server Status card  (online / offline badge)                 │
  │  • Active Running Tasks counter                                     │
  │  • Total Database Runs counter                                      │
  └─────────────────────────────────────────────────────────────────────┘
  ┌─────────────────────────────────────────────────────────────────────┐
  │  [STATIC — only re-renders on full Streamlit script run]            │
  │  • Launch New Research Workflow form                                 │
  │  • Recent Research Workflows list (click-to-select rows)            │
  └─────────────────────────────────────────────────────────────────────┘

The dispatcher form and the run-rows list stay outside the fragment so
that users can fill in a query or scroll through results without the
UI resetting under them during a background poll.
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any

import httpx
import streamlit as st

from app.core.config import get_settings
from app.memory.supabase_store import get_store


# ── Shared helpers ─────────────────────────────────────────────────────────────


def get_api_url() -> str:
    """Return the FastAPI base URL from settings."""
    try:
        return get_settings().api_url
    except Exception:
        return "http://127.0.0.1:8000"


def run_async(coro: Any) -> Any:
    """Execute an async coroutine inside synchronous Streamlit code."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_closed():
            raise RuntimeError("closed")
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop.run_until_complete(coro)


# ── Fragment: live header metrics (auto-refreshes every 5 s) ──────────────────


@st.fragment(run_every=5)
def _render_live_header_metrics() -> None:
    """
    Auto-refreshing metrics strip at the top of the Overview page.

    Re-executes every 5 seconds in isolation — only the three cards are
    repainted; the dispatcher form and run list below are untouched.
    """
    api_url = get_api_url()

    # ── Health probe ─────────────────────────────────────────────────────────
    try:
        resp = httpx.get(f"{api_url}/health", timeout=2.0)
        api_online = resp.status_code == 200
        health_data = resp.json() if api_online else {}
    except Exception:
        api_online = False
        health_data = {}

    # ── Fetch runs (lightweight summary) ─────────────────────────────────────
    store = get_store()
    runs: list[dict] = []
    try:
        runs = run_async(store.get_runs(50))
    except Exception:
        pass  # Errors shown on first full render below

    active_count = sum(
        1 for r in runs
        if r.get("status") not in ("completed", "failed")
    )

    col_health, col_active, col_total = st.columns(3)

    # Card 1 — API Status
    with col_health:
        if api_online:
            env_label = health_data.get("environment", "dev").upper()
            version = health_data.get("version", "1.0.0")
            st.markdown(
                f"""
                <div class="metric-card" style="border-left-color:#00e676;">
                    <div class="metric-title">API Server Status</div>
                    <div class="metric-value" style="color:#00e676;">ONLINE</div>
                    <div class="metric-delta">Env: {env_label} | v{version}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                """
                <div class="metric-card" style="border-left-color:#c62828;">
                    <div class="metric-title">API Server Status</div>
                    <div class="metric-value" style="color:#c62828;">OFFLINE</div>
                    <div class="metric-delta">FastAPI on port 8000 is unreachable</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

    # Card 2 — Active tasks
    active_color = "#ff9100" if active_count > 0 else "#9ab4d6"
    with col_active:
        st.markdown(
            f"""
            <div class="metric-card" style="border-left-color:#ff9100;">
                <div class="metric-title">Active Running Tasks</div>
                <div class="metric-value" style="color:{active_color};">{active_count}</div>
                <div class="metric-delta">Orchestrating agents in background</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Card 3 — Total runs
    with col_total:
        st.markdown(
            f"""
            <div class="metric-card" style="border-left-color:#00adb5;">
                <div class="metric-title">Total Database Runs</div>
                <div class="metric-value" style="color:#ffffff;">{len(runs)}</div>
                <div class="metric-delta">Persisted runs ready for analysis</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # Store api_online status so the static section can gate the form
    st.session_state["_overview_api_online"] = api_online


# ── Static section: dispatcher + runs list ────────────────────────────────────


def _render_dispatcher_and_runs() -> None:
    """
    Render the query dispatcher form and the recent-runs list.

    This is NOT inside a fragment — it only re-renders on explicit user
    actions (form submit, Select button click, manual page rerun).
    """
    api_url = get_api_url()

    # api_online may have been set by the fragment above; fall back gracefully
    api_online: bool = st.session_state.get("_overview_api_online", False)

    st.markdown("---")
    st.markdown("### 🚀 Launch New Research Workflow")

    if not api_online:
        st.warning(
            "⚠️ Launching new workflows is disabled while the backend API "
            "server is offline."
        )

    with st.form("new_run_form"):
        query = st.text_input(
            "Research Query / Hypothesis Topic",
            placeholder=(
                "e.g., Comparing performance of HTTP/3 vs HTTP/2 in "
                "high-latency mobile networks"
            ),
        )
        depth = st.selectbox("Research Depth", ["standard", "quick", "detailed"])
        submit_btn = st.form_submit_button(
            "Launch Research Run", disabled=not api_online
        )

        if submit_btn and api_online:
            if not query.strip():
                st.error("Please enter a valid research topic.")
            else:
                with st.spinner("Dispatching workflow to Multi-Agent Engine…"):
                    try:
                        post_resp = httpx.post(
                            f"{api_url}/research",
                            json={"query": query, "depth": depth},
                            timeout=10.0,
                        )
                        if post_resp.status_code in (200, 202):
                            res_data = post_resp.json()
                            run_id = res_data["run_id"]
                            st.success(
                                f"Workflow launched successfully! Run ID: `{run_id}`"
                            )
                            st.session_state["selected_run_id"] = run_id
                            st.rerun()
                        else:
                            st.error(f"Error starting workflow: {post_resp.text}")
                    except Exception as exc:
                        st.error(f"API Dispatch Connection Error: {exc}")

    # ── Runs grid ─────────────────────────────────────────────────────────────
    st.markdown("### 📋 Recent Research Workflows")

    store = get_store()
    runs: list[dict] = []
    try:
        runs = run_async(store.get_runs(50))
    except Exception as exc:
        st.error(f"Supabase Connection Error: {exc}")

    if not runs:
        st.info(
            "No research workflows found in the database. Submit a query "
            "above to start."
        )
        return

    _status_map = {
        "completed": "completed",
        "failed": "failed",
        "pending": "pending",
        "running": "running",
        "planning": "running",
        "researching": "running",
        "writing": "running",
        "critiquing": "running",
        "revising": "running",
    }

    for r in runs:
        run_id = r.get("id", "")
        status = r.get("status", "pending")
        query_text = r.get("query", "")
        created_at = r.get("created_at", "")
        meta = r.get("metadata") or {}

        if created_at:
            try:
                dt = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                created_str = dt.strftime("%Y-%m-%d %H:%M:%S")
            except Exception:
                created_str = created_at
        else:
            created_str = "—"

        tokens = meta.get("total_tokens_used", 0)
        calls = meta.get("total_llm_calls", 0)
        status_class = _status_map.get(status.lower(), "pending")

        is_selected = st.session_state.get("selected_run_id") == run_id
        highlight = (
            "border: 2px solid #00adb5; box-shadow: 0 0 10px rgba(0,173,181,.2);"
            if is_selected
            else "border: 1px solid #232c3f;"
        )

        col_select, col_row = st.columns([1.5, 10])

        with col_select:
            st.write("")
            btn_label = "👉 Selected" if is_selected else "Select"
            if st.button(
                btn_label,
                key=f"btn_sel_{run_id}",
                type="secondary" if is_selected else "primary",
            ):
                st.session_state["selected_run_id"] = run_id
                st.rerun()

        with col_row:
            st.markdown(
                f"""
                <div style="background-color:#171d2b;padding:12px 18px;
                     border-radius:8px;{highlight}
                     margin-bottom:12px;display:flex;align-items:center;
                     justify-content:space-between;">
                    <div style="flex-grow:1;min-width:0;padding-right:15px;">
                        <div style="display:flex;align-items:center;gap:10px;
                             margin-bottom:5px;">
                            <span class="badge badge-{status_class}">{status}</span>
                            <span style="color:#9ab4d6;font-size:.8rem;
                                 font-family:monospace;">ID: {run_id[:8]}…</span>
                            <span style="color:#7283a0;font-size:.8rem;">{created_str}</span>
                        </div>
                        <div style="color:#ffffff;font-size:1.05rem;font-weight:500;
                             white-space:nowrap;overflow:hidden;
                             text-overflow:ellipsis;" title="{query_text}">
                            {query_text}
                        </div>
                    </div>
                    <div style="display:flex;gap:20px;text-align:right;flex-shrink:0;">
                        <div style="min-width:80px;">
                            <div style="color:#9ab4d6;font-size:.75rem;
                                 text-transform:uppercase;">LLM Calls</div>
                            <div style="color:#ffffff;font-size:1.1rem;
                                 font-weight:600;">{calls}</div>
                        </div>
                        <div style="min-width:100px;">
                            <div style="color:#9ab4d6;font-size:.75rem;
                                 text-transform:uppercase;">Tokens</div>
                            <div style="color:#ffffff;font-size:1.1rem;
                                 font-weight:600;">{tokens:,}</div>
                        </div>
                    </div>
                </div>
                """,
                unsafe_allow_html=True,
            )


# ── Page entry-point ──────────────────────────────────────────────────────────


def render_overview() -> None:
    """Main render function for the Overview & Control Room page."""
    st.markdown("## 📊 Overview & Control Room")

    # ┌─────────────────────────────────────────────────────────┐
    # │  FRAGMENT — polls every 5 s; only repaints metric cards │
    # └─────────────────────────────────────────────────────────┘
    _render_live_header_metrics()

    # ┌─────────────────────────────────────────────────────────┐
    # │  STATIC — form + runs list, repaints on user action     │
    # └─────────────────────────────────────────────────────────┘
    _render_dispatcher_and_runs()
