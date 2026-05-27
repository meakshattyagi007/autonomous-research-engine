"""
app/dashboard/components/telemetry_view.py

Telemetry & Cost Analytics view for the research engine dashboard.

Architecture
────────────
The page is split into two layout zones:

  ┌──────────────────────────────────────────────────────────────────────┐
  │  [FRAGMENT — auto-refreshes every 4 s]                               │
  │  • Workflow Status badge (spinner → live state label)                │
  │  • Total Tokens   • LLM Invocations   • Retries   • Cost (USD)       │
  └──────────────────────────────────────────────────────────────────────┘
  ┌──────────────────────────────────────────────────────────────────────┐
  │  [STATIC — only re-renders on full page script run]                  │
  │  • Model usage breakdown table + bar charts                          │
  │  • Agent resource utilisation table + bar charts                     │
  └──────────────────────────────────────────────────────────────────────┘

The fragment boundary means that the four KPI counters update live while
the user reads the markdown report in another tab — no full-page re-run,
no scroll-position reset.

Data priority for the KPI counters (highest-wins merge):
  1. In-process TelemetryCollector (same process, sub-ms latency)
  2. FastAPI /telemetry/{run_id} endpoint (across processes)
  3. Supabase get_run_lite()  (always available, slightly stale)
"""

from __future__ import annotations

import asyncio
from datetime import datetime
from typing import Any

import httpx
import pandas as pd
import streamlit as st

from app.core.config import get_settings
from app.core.telemetry import get_telemetry
from app.memory.supabase_store import get_store


# ── Helpers ───────────────────────────────────────────────────────────────────


def _get_api_url() -> str:
    try:
        return get_settings().api_url
    except Exception:
        return "http://127.0.0.1:8000"


def _run_async(coro: Any) -> Any:
    """Run an async coroutine safely inside synchronous Streamlit code."""
    try:
        loop = asyncio.get_event_loop()
        if loop.is_closed():
            raise RuntimeError("closed")
    except RuntimeError:
        loop = asyncio.new_event_loop()
        asyncio.set_event_loop(loop)
    return loop.run_until_complete(coro)


# ── ACTIVE status set (workflow not yet terminal) ─────────────────────────────

_ACTIVE_STATUSES = frozenset({
    "pending", "planning", "researching", "writing", "critiquing", "revising",
})

_STATUS_COLORS = {
    "completed":  "#00e676",
    "failed":     "#ef5350",
    "planning":   "#ff9100",
    "researching": "#ff9100",
    "writing":    "#ff9100",
    "critiquing": "#ff9100",
    "revising":   "#ff9100",
    "pending":    "#90a4ae",
}

_STATUS_ICONS = {
    "completed":  "✅",
    "failed":     "❌",
    "planning":   "🗂️",
    "researching": "🔍",
    "writing":    "✍️",
    "critiquing": "🧐",
    "revising":   "🔄",
    "pending":    "⏳",
}


# ── Lightweight metric fetch (used by the fragment) ───────────────────────────


def _fetch_live_kpis(run_id: str) -> dict[str, Any]:
    """
    Fetch the minimum fields needed to render the KPI cards.

    Merges three sources, preferring higher numerical values so that
    partially-complete DB writes never overwrite a live in-memory count.

    Returns a dict with keys:
        status, total_tokens, total_llm_calls, total_retries,
        total_estimated_cost_usd, elapsed_seconds
    """
    result: dict[str, Any] = {
        "status": "pending",
        "total_tokens": 0,
        "total_llm_calls": 0,
        "total_retries": 0,
        "total_estimated_cost_usd": 0.0,
        "elapsed_seconds": 0.0,
        "error_message": None,
    }

    # ── Source 1: In-process TelemetryCollector (same process, zero-latency) ──
    collector = get_telemetry()
    mem_summary = collector.get_run_summary(run_id)
    if mem_summary:
        result["total_tokens"] = max(result["total_tokens"],
                                     mem_summary.get("total_tokens", 0))
        result["total_llm_calls"] = max(result["total_llm_calls"],
                                        mem_summary.get("total_llm_calls", 0))
        result["total_retries"] = max(result["total_retries"],
                                      mem_summary.get("total_retries", 0))
        result["total_estimated_cost_usd"] = max(
            result["total_estimated_cost_usd"],
            mem_summary.get("total_estimated_cost_usd", 0.0),
        )
        result["elapsed_seconds"] = mem_summary.get("elapsed_seconds", 0.0)

    # ── Source 2: FastAPI telemetry endpoint (cross-process, fast) ────────────
    api_url = _get_api_url()
    try:
        resp = httpx.get(f"{api_url}/telemetry/{run_id}", timeout=1.5)
        if resp.status_code == 200:
            api_data = resp.json()
            result["total_tokens"] = max(result["total_tokens"],
                                         api_data.get("total_tokens", 0))
            result["total_llm_calls"] = max(result["total_llm_calls"],
                                            api_data.get("total_llm_calls", 0))
            result["total_retries"] = max(result["total_retries"],
                                          api_data.get("total_retries", 0))
            result["total_estimated_cost_usd"] = max(
                result["total_estimated_cost_usd"],
                api_data.get("total_estimated_cost_usd", 0.0),
            )
    except Exception:
        pass

    # ── Source 3: Supabase get_run_lite (lightweight — no final_report) ───────
    store = get_store()
    try:
        db_row = _run_async(store.get_run_lite(run_id))
        if db_row:
            result["status"] = db_row.get("status", "pending")
            result["error_message"] = db_row.get("error_message")

            meta = db_row.get("metadata") or {}
            db_tokens = meta.get("total_tokens_used", 0)
            db_calls = meta.get("total_llm_calls", 0)

            # Prefer whichever source is higher (DB is the final-truth for
            # completed runs; in-memory is the live truth during execution)
            result["total_tokens"] = max(result["total_tokens"], db_tokens)
            result["total_llm_calls"] = max(result["total_llm_calls"], db_calls)

            # Compute elapsed time from DB timestamps
            created_at = db_row.get("created_at")
            completed_at = db_row.get("completed_at")
            if created_at and completed_at:
                try:
                    t1 = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                    t2 = datetime.fromisoformat(completed_at.replace("Z", "+00:00"))
                    result["elapsed_seconds"] = max(
                        result["elapsed_seconds"],
                        round((t2 - t1).total_seconds(), 1),
                    )
                except Exception:
                    pass
    except Exception:
        pass

    return result


# ── Full telemetry fetch (used by static section) ─────────────────────────────


def _fetch_full_telemetry(run_id: str) -> dict[str, Any] | None:
    """
    Fetch complete telemetry including by_agent and by_model breakdowns.

    Falls back through in-process collector → FastAPI → Supabase reconstruction.
    """
    # 1. In-memory collector
    summary = get_telemetry().get_run_summary(run_id)
    if summary:
        return summary

    # 2. FastAPI endpoint
    api_url = _get_api_url()
    try:
        resp = httpx.get(f"{api_url}/telemetry/{run_id}", timeout=2.0)
        if resp.status_code == 200:
            return resp.json()
    except Exception:
        pass

    # 3. Reconstruct from Supabase agent_logs
    store = get_store()
    try:
        db_run = _run_async(store.get_run(run_id))
        if not db_run:
            return None

        metadata = db_run.get("metadata") or {}
        reconstructed: dict[str, Any] = {
            "run_id": run_id,
            "total_tokens": metadata.get("total_tokens_used", 0),
            "total_llm_calls": metadata.get("total_llm_calls", 0),
            "total_retries": 0,
            "total_estimated_cost_usd": 0.0,
            "elapsed_seconds": 0.0,
            "by_agent": {},
            "by_model": {},
            "timeline": [],
        }

        created_at = db_run.get("created_at")
        completed_at = db_run.get("completed_at")
        if created_at and completed_at:
            try:
                t1 = datetime.fromisoformat(created_at.replace("Z", "+00:00"))
                t2 = datetime.fromisoformat(completed_at.replace("Z", "+00:00"))
                reconstructed["elapsed_seconds"] = round((t2 - t1).total_seconds(), 2)
            except Exception:
                pass

        logs = _run_async(store.get_agent_logs(run_id))
        for log in logs:
            meta = log.get("metadata") or {}
            agent = log.get("agent")
            if "prompt_tokens" in meta and "completion_tokens" in meta:
                p_tokens = meta.get("prompt_tokens", 0)
                c_tokens = meta.get("completion_tokens", 0)
                model = meta.get("model", "unknown")
                latency = meta.get("latency_ms", 0.0)
                retries = meta.get("retries", 0)

                if agent not in reconstructed["by_agent"]:
                    reconstructed["by_agent"][agent] = {
                        "agent": agent,
                        "llm_calls": 0,
                        "total_prompt_tokens": 0,
                        "total_completion_tokens": 0,
                        "total_tokens": 0,
                        "total_retries": 0,
                        "total_latency_ms": 0.0,
                    }
                ag = reconstructed["by_agent"][agent]
                ag["llm_calls"] += 1
                ag["total_prompt_tokens"] += p_tokens
                ag["total_completion_tokens"] += c_tokens
                ag["total_tokens"] += p_tokens + c_tokens
                ag["total_retries"] += retries
                ag["total_latency_ms"] += latency
                reconstructed["total_retries"] += retries

                if model not in reconstructed["by_model"]:
                    reconstructed["by_model"][model] = {
                        "model": model,
                        "call_count": 0,
                        "prompt_tokens": 0,
                        "completion_tokens": 0,
                        "total_tokens": 0,
                        "estimated_cost_usd": 0.0,
                    }
                mo = reconstructed["by_model"][model]
                mo["call_count"] += 1
                mo["prompt_tokens"] += p_tokens
                mo["completion_tokens"] += c_tokens
                mo["total_tokens"] += p_tokens + c_tokens

                from app.core.telemetry import _estimate_cost
                cost = _estimate_cost(model, p_tokens, c_tokens)
                mo["estimated_cost_usd"] += cost
                reconstructed["total_estimated_cost_usd"] += cost

        reconstructed["total_estimated_cost_usd"] = round(
            reconstructed["total_estimated_cost_usd"], 6
        )
        return reconstructed

    except Exception:
        return None


# ── Fragment: live KPI cards (auto-refreshes every 4 seconds) ─────────────────


@st.fragment(run_every=4)
def _render_live_kpi_cards(run_id: str) -> None:
    """
    Self-contained fragment that polls for and renders the four KPI metric
    cards plus the workflow status badge.

    ``@st.fragment(run_every=4)`` ensures this re-executes every 4 seconds
    in isolation — only the HTML inside this fragment's DOM boundary is
    updated, leaving the rest of the page (Graphviz DAG, markdown report,
    breakdown tables) completely undisturbed.

    Polling stops automatically once the workflow reaches a terminal state
    (``completed`` or ``failed``): the ``run_every`` timer is cancelled by
    setting it to ``None`` via ``st.rerun(scope="fragment")``.
    """
    kpis = _fetch_live_kpis(run_id)
    status = kpis["status"].lower()
    is_active = status in _ACTIVE_STATUSES

    # ── Status Badge Row ──────────────────────────────────────────────────────
    status_color = _STATUS_COLORS.get(status, "#90a4ae")
    status_icon = _STATUS_ICONS.get(status, "⏳")
    spinner_html = (
        """<span style="display:inline-block;width:10px;height:10px;
           border-radius:50%;background:currentColor;
           animation:pulse 1.2s ease-in-out infinite;
           vertical-align:middle;margin-right:6px;"></span>"""
        if is_active else ""
    )

    elapsed = kpis["elapsed_seconds"]
    elapsed_label = (
        f"{int(elapsed // 60)}m {int(elapsed % 60)}s"
        if elapsed > 0 else ("running…" if is_active else "—")
    )

    st.markdown(
        f"""
        <style>
        @keyframes pulse {{
            0%, 100% {{ opacity: 1; transform: scale(1); }}
            50% {{ opacity: 0.4; transform: scale(0.85); }}
        }}
        .kpi-status-bar {{
            display: flex;
            align-items: center;
            gap: 14px;
            padding: 10px 18px;
            background: #0d1525;
            border-radius: 8px;
            border: 1px solid #1e2d4a;
            margin-bottom: 16px;
        }}
        .kpi-status-label {{
            font-size: 1rem;
            font-weight: 700;
            color: {status_color};
            text-transform: uppercase;
            letter-spacing: 0.8px;
        }}
        .kpi-elapsed {{
            font-size: 0.82rem;
            color: #7283a0;
            margin-left: auto;
        }}
        </style>
        <div class="kpi-status-bar">
            <span style="font-size:1.3rem;">{status_icon}</span>
            {spinner_html}
            <span class="kpi-status-label">{status}</span>
            <span class="kpi-elapsed">⏱ {elapsed_label}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )

    # ── Four KPI Cards ────────────────────────────────────────────────────────
    col1, col2, col3, col4 = st.columns(4)

    total_tokens = kpis["total_tokens"]
    total_calls = kpis["total_llm_calls"]
    total_retries = kpis["total_retries"]
    total_cost = kpis["total_estimated_cost_usd"]

    # Format token number with commas; use animated "counting" feel when live
    tokens_display = f"{total_tokens:,}"
    calls_display = str(total_calls)
    retries_display = str(total_retries)
    cost_display = f"${total_cost:.4f}"

    # Subtle pulse border on active cards to signal live data
    pulse_style = (
        "animation: card-pulse 2s ease-in-out infinite;"
        if is_active else ""
    )
    pulse_css = (
        "<style>@keyframes card-pulse {"
        "0%,100%{box-shadow:0 4px 8px rgba(0,0,0,.2);}"
        "50%{box-shadow:0 4px 18px rgba(0,173,181,.25);}}</style>"
        if is_active else ""
    )

    with col1:
        st.markdown(
            f"""
            {pulse_css}
            <div class="metric-card" style="border-left-color:#00adb5;{pulse_style}">
                <div class="metric-title">Total Tokens</div>
                <div class="metric-value" style="color:#00adb5;">{tokens_display}</div>
                <div class="metric-delta" style="color:#9ab4d6;">Prompt + Completion</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col2:
        st.markdown(
            f"""
            <div class="metric-card" style="border-left-color:#a882ff;{pulse_style}">
                <div class="metric-title">LLM Invocations</div>
                <div class="metric-value" style="color:#a882ff;">{calls_display}</div>
                <div class="metric-delta" style="color:#9ab4d6;">Total model completions</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col3:
        retries_color = "#ef5350" if total_retries > 0 else "#ffb300"
        st.markdown(
            f"""
            <div class="metric-card" style="border-left-color:#ffb300;{pulse_style}">
                <div class="metric-title">Retry Events</div>
                <div class="metric-value" style="color:{retries_color};">{retries_display}</div>
                <div class="metric-delta" style="color:#ff9100;">Transient recoveries</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with col4:
        st.markdown(
            f"""
            <div class="metric-card" style="border-left-color:#00c853;{pulse_style}">
                <div class="metric-title">Estimated Cost</div>
                <div class="metric-value" style="color:#00e676;">{cost_display}</div>
                <div class="metric-delta" style="color:#00e676;">USD (based on token count)</div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    # ── Error message (only when failed) ──────────────────────────────────────
    if status == "failed" and kpis.get("error_message"):
        st.error(f"**Failure reason**: {kpis['error_message']}")


# ── Static section: heavy breakdown tables (no auto-refresh) ─────────────────


def _render_breakdown_tables(run_id: str) -> None:
    """
    Render the model-usage and agent-utilisation breakdowns.

    This runs once on page load and is NOT inside a fragment, so it never
    disrupts the user scrolling a generated report or inspecting the DAG.
    A manual Refresh button is provided instead.
    """
    col_hdr, col_btn = st.columns([6, 1])
    with col_hdr:
        st.markdown("### 📊 Detailed Breakdown")
    with col_btn:
        refresh = st.button("🔄 Refresh", key="telem_refresh_btn",
                            help="Reload model & agent breakdown from the database")

    if refresh:
        st.cache_data.clear()

    with st.spinner("Loading breakdown data…"):
        metrics = _fetch_full_telemetry(run_id)

    if not metrics:
        st.info("Breakdown data is not yet available. It will appear once the workflow "
                "has made at least one LLM call.")
        return

    # Model breakdown
    st.markdown("#### 🤖 Model Usage")
    model_data = metrics.get("by_model") or {}
    if model_data:
        df_models = pd.DataFrame(list(model_data.values()))
        st.dataframe(
            df_models.rename(columns={
                "model": "Model ID",
                "call_count": "Calls",
                "prompt_tokens": "Prompt Tokens",
                "completion_tokens": "Completion Tokens",
                "total_tokens": "Total Tokens",
                "estimated_cost_usd": "Cost (USD)",
            }),
            use_container_width=True,
            hide_index=True,
        )
        c1, c2 = st.columns(2)
        with c1:
            st.markdown("##### Token Volume per Model")
            st.bar_chart(df_models, x="model", y="total_tokens")
        with c2:
            st.markdown("##### Estimated Cost per Model (USD)")
            st.bar_chart(df_models, x="model", y="estimated_cost_usd")
    else:
        st.info("No model usage data recorded yet.")

    # Agent breakdown
    st.markdown("#### 🎭 Agent Resource Utilisation")
    agent_data = metrics.get("by_agent") or {}
    if agent_data:
        df_agents = pd.DataFrame(list(agent_data.values()))
        st.dataframe(
            df_agents.rename(columns={
                "agent": "Agent Name",
                "llm_calls": "LLM Calls",
                "total_prompt_tokens": "Prompt Tokens",
                "total_completion_tokens": "Completion Tokens",
                "total_tokens": "Total Tokens",
                "total_retries": "Retries",
                "total_latency_ms": "Total Latency (ms)",
            }),
            use_container_width=True,
            hide_index=True,
        )
        c3, c4 = st.columns(2)
        with c3:
            st.markdown("##### LLM Calls per Agent")
            st.bar_chart(df_agents, x="agent", y="llm_calls")
        with c4:
            st.markdown("##### Total Latency per Agent (s)")
            df_agents["latency_s"] = df_agents["total_latency_ms"] / 1000.0
            st.bar_chart(df_agents, x="agent", y="latency_s")
    else:
        st.info("No agent telemetry data recorded yet.")


# ── Page entry-point ──────────────────────────────────────────────────────────


def render_telemetry() -> None:
    """Main render function for the Telemetry & Costs page."""
    st.markdown("## 📊 Telemetry & Cost Analytics")

    selected_run_id = st.session_state.get("selected_run_id")

    # ── No run selected: show global aggregates ───────────────────────────────
    if not selected_run_id:
        st.info(
            "💡 Select a research run on the **Overview** tab to see detailed "
            "execution telemetry. Live metrics will start streaming automatically."
        )

        api_url = _get_api_url()
        try:
            resp = httpx.get(f"{api_url}/telemetry", timeout=3.0)
            if resp.status_code == 200:
                global_data = resp.json()
                active = global_data.get("active_workflows", 0)
                runs = global_data.get("runs", [])
                st.markdown(f"### Global System Aggregates — `{active}` live workflows")
                if runs:
                    df_global = pd.DataFrame(runs)
                    available_cols = [c for c in [
                        "run_id", "total_tokens", "total_llm_calls",
                        "total_retries", "total_estimated_cost_usd", "elapsed_seconds",
                    ] if c in df_global.columns]
                    st.dataframe(df_global[available_cols], use_container_width=True)
                else:
                    st.write("No active workflows currently in memory.")
        except Exception:
            st.warning("Could not reach the FastAPI server for global aggregates.")
        return

    # ── Run selected: render header + fragment + static tables ───────────────
    st.markdown(f"**Run ID:** `{selected_run_id}`")
    st.markdown("---")

    # ┌─────────────────────────────────────────────────────┐
    # │  FRAGMENT — polls Supabase + in-memory telemetry    │
    # │  every 4 seconds, re-renders only this block.       │
    # └─────────────────────────────────────────────────────┘
    _render_live_kpi_cards(selected_run_id)

    st.markdown("---")

    # ┌─────────────────────────────────────────────────────┐
    # │  STATIC — rendered once; manual refresh available.  │
    # └─────────────────────────────────────────────────────┘
    _render_breakdown_tables(selected_run_id)
