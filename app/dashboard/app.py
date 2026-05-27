"""
app/dashboard/app.py

Main entrypoint for the Streamlit dashboard.
Sets page configs, custom styles, and routes pages to subcomponents.
"""

from __future__ import annotations

import sys
from pathlib import Path

# Add project root to sys.path and remove the app/dashboard directory to prevent import shadowing of the 'app' package
project_root = str(Path(__file__).resolve().parents[2])
current_dir = str(Path(__file__).resolve().parent)

if current_dir in sys.path:
    sys.path.remove(current_dir)
if "" in sys.path:
    sys.path.remove("")
if "." in sys.path:
    sys.path.remove(".")

sys.path.insert(0, project_root)

import streamlit as st

from app.core.config import get_settings

# Configure page metadata
st.set_page_config(
    page_title="Multi-Agent Research Dashboard",
    page_icon="🧬",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Custom Premium Styling
st.markdown(
    """
    <style>
    /* Styling headers & premium theme colors */
    .premium-header {
        background: linear-gradient(135deg, #111e38, #0e1726, #090e17);
        padding: 24px;
        border-radius: 12px;
        border: 1px solid #1a2f54;
        margin-bottom: 25px;
        text-align: center;
        box-shadow: 0 4px 20px rgba(0, 0, 0, 0.45);
    }
    .premium-header h1 {
        color: #00adb5;
        font-family: 'Outfit', 'Inter', sans-serif;
        font-weight: 700;
        margin: 0;
        font-size: 2.3rem;
        letter-spacing: 0.5px;
    }
    .premium-header p {
        color: #b5c0d0;
        margin: 8px 0 0 0;
        font-size: 1.05rem;
        font-weight: 400;
    }

    /* Metric Cards styling */
    .metric-card {
        background-color: #171d2b;
        border-radius: 8px;
        padding: 16px 20px;
        border-left: 4px solid #00adb5;
        border-top: 1px solid #232c3f;
        border-right: 1px solid #232c3f;
        border-bottom: 1px solid #232c3f;
        box-shadow: 0 4px 8px rgba(0, 0, 0, 0.2);
        margin-bottom: 15px;
    }
    .metric-title {
        color: #9ab4d6;
        font-size: 0.85rem;
        text-transform: uppercase;
        font-weight: 600;
        margin-bottom: 6px;
        letter-spacing: 0.5px;
    }
    .metric-value {
        color: #ffffff;
        font-size: 1.8rem;
        font-weight: 700;
    }
    .metric-delta {
        font-size: 0.8rem;
        margin-top: 5px;
    }
    
    /* Status tags/badges */
    .badge {
        padding: 4px 10px;
        border-radius: 20px;
        font-size: 0.75rem;
        font-weight: 600;
        text-transform: uppercase;
        display: inline-block;
        text-align: center;
    }
    .badge-completed { background-color: #2e7d32; color: #ffffff; }
    .badge-running { background-color: #f57f17; color: #ffffff; }
    .badge-failed { background-color: #c62828; color: #ffffff; }
    .badge-pending { background-color: #455a64; color: #ffffff; }

    /* Custom scrollbar and general tweaks */
    div.stButton > button:first-child {
        background-color: #00adb5;
        color: white;
        font-weight: 600;
        border: none;
        border-radius: 6px;
        padding: 6px 16px;
        transition: all 0.3s ease;
    }
    div.stButton > button:first-child:hover {
        background-color: #008f96;
        border: none;
        transform: translateY(-1px);
        box-shadow: 0 4px 10px rgba(0, 173, 181, 0.3);
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# Header Section
st.markdown(
    """
    <div class="premium-header">
        <h1>🧬 Autonomous Multi-Agent Research Engine</h1>
        <p>Operational Control Panel & Telemetry Analytics</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Load settings
try:
    from app.core.config import get_settings
    get_settings.cache_clear()  # Ensure updated config changes are reliably reflected
    settings = get_settings()
except Exception:
    settings = None

# Sidebar Routing
with st.sidebar:
    st.markdown("### 🛠️ Control Panel")
    
    page = st.radio(
        "Navigation Menu",
        [
            "Overview & Active Runs",
            "Execution Graph",
            "Telemetry & Costs",
            "Report Viewer",
            "Benchmarks"
        ],
        index=0,
    )
    
    st.markdown("---")
    if settings:
        st.markdown(f"**Env**: `{settings.app_env.upper()}`")
        st.markdown(f"**API Endpoint**: `{settings.api_url}`")
        st.markdown(f"**Primary Model**: `{settings.primary_model.split('/')[-1]}`")
    else:
        st.markdown("**Status**: Configuration Offline")

# Lazy-load and render component views to avoid circular imports / module loads
if not settings:
    st.error("⚠️ **Configuration Error**: Missing or invalid required environment variables (e.g. Supabase URL, OpenRouter API Key).")
    st.warning("The dashboard is running in fallback mode to prevent crashes. Please check your `.env` file and restart the application.")
else:
    if page == "Overview & Active Runs":
        from app.dashboard.components.overview import render_overview
        render_overview()
    elif page == "Execution Graph":
        from app.dashboard.components.graph_view import render_graph
        render_graph()
    elif page == "Telemetry & Costs":
        from app.dashboard.components.telemetry_view import render_telemetry
        render_telemetry()
    elif page == "Report Viewer":
        from app.dashboard.components.report_view import render_report_viewer
        render_report_viewer()
    elif page == "Benchmarks":
        from app.dashboard.components.benchmark_view import render_benchmarks
        render_benchmarks()
