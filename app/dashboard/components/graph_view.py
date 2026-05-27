"""
app/dashboard/components/graph_view.py

Visualizes the multi-agent research workflow execution graph (DAG).
Converts workflow nodes and edges into a visual Graphviz flowchart and timeline cards.
"""

from __future__ import annotations

import asyncio
from typing import Any

import httpx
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


def reconstruct_graph_from_db(run_id: str) -> dict[str, Any] | None:
    """Rebuild the workflow execution graph using data from Supabase tables."""
    store = get_store()
    try:
        run = run_async(store.get_run(run_id))
        if not run:
            return None

        tasks = run_async(store.get_tasks(run_id))
        findings = run_async(store.get_findings(run_id))
        critiques = run_async(store.get_critiques(run_id))

        nodes: list[dict[str, Any]] = []
        edges: list[dict[str, Any]] = []

        # 1. Planner Node
        p_status = "completed" if len(tasks) > 0 else "pending"
        if run.get("status") == "failed" and len(tasks) == 0:
            p_status = "failed"
        nodes.append({
            "id": "planner",
            "agent_type": "planner",
            "label": "Planner Agent",
            "status": p_status,
        })

        # 2. Researcher Nodes
        for i, t in enumerate(tasks):
            node_id = f"researcher_{i+1}"
            t_id = t["id"]
            has_finding = any(f["task_id"] == t_id for f in findings)
            r_status = "completed" if has_finding else "pending"
            if run.get("status") == "failed" and not has_finding:
                r_status = "failed"

            nodes.append({
                "id": node_id,
                "agent_type": "researcher",
                "label": f"Researcher: {t['title'][:30]}...",
                "status": r_status,
            })
            edges.append({
                "source": "planner",
                "target": node_id,
                "label": "Task Specs",
                "data_type": "PlannerTask",
            })

        # 3. Writer & Critic Revision Loop
        total_revisions = len(critiques)
        
        # Initial Writer
        w0_status = "completed" if (total_revisions > 0 or run.get("status") == "completed") else "pending"
        if run.get("status") == "failed" and total_revisions == 0:
            w0_status = "failed"
        nodes.append({
            "id": "writer_r0",
            "agent_type": "writer",
            "label": "Writer Agent (Initial)",
            "status": w0_status,
        })

        # Link all researchers to initial writer
        for i in range(len(tasks)):
            edges.append({
                "source": f"researcher_{i+1}",
                "target": "writer_r0",
                "label": "Finding",
                "data_type": "ResearchFinding",
            })

        for rev in range(total_revisions):
            crit = critiques[rev]
            passed = crit.get("passed", False)
            c_node_id = f"critic_r{rev}"
            
            # Critic Review Node
            nodes.append({
                "id": c_node_id,
                "agent_type": "critic",
                "label": f"Critic Agent (Review {rev+1})",
                "status": "completed",
                "metadata": {
                    "score": crit.get("overall_score"),
                    "verdict": crit.get("verdict"),
                }
            })
            edges.append({
                "source": f"writer_r{rev}",
                "target": c_node_id,
                "label": "Draft",
                "data_type": "ReportDraft",
            })

            # If rejected, Writer revises
            if not passed:
                w_node_id = f"writer_r{rev+1}"
                w_status = "completed" if (rev + 1 < total_revisions or run.get("status") == "completed") else "pending"
                if run.get("status") == "failed" and rev + 1 == total_revisions:
                    w_status = "failed"

                nodes.append({
                    "id": w_node_id,
                    "agent_type": "writer",
                    "label": f"Writer Agent (Revision {rev+1})",
                    "status": w_status,
                })
                edges.append({
                    "source": c_node_id,
                    "target": w_node_id,
                    "label": "Critique",
                    "data_type": "CriticReview",
                })

        # 4. Final Output Node
        if run.get("status") == "completed":
            nodes.append({
                "id": "final_report",
                "agent_type": "output",
                "label": "✅ Final Report",
                "status": "completed",
            })
            last_node = f"critic_r{total_revisions-1}" if total_revisions > 0 else "writer_r0"
            edges.append({
                "source": last_node,
                "target": "final_report",
                "label": "Approved",
                "data_type": "str",
            })

        return {
            "run_id": run_id,
            "query": run.get("query", ""),
            "nodes": nodes,
            "edges": edges,
        }
    except Exception:
        return None


def fetch_graph(run_id: str) -> dict[str, Any] | None:
    """Load execution graph from API or fallback database builder."""
    api_url = get_api_url()
    try:
        resp = httpx.get(f"{api_url}/research/{run_id}/graph", timeout=2.0)
        if resp.status_code == 200:
            data = resp.json()
            if "nodes" in data:
                return data
    except Exception:
        pass
    
    return reconstruct_graph_from_db(run_id)


def export_graph_to_dot(graph: dict[str, Any]) -> str:
    """Convert JSON graph representation to Graphviz DOT script."""
    # Graphviz styling configs
    dot = [
        "digraph G {",
        '  rankdir="LR";',
        '  bgcolor="#0e1117";',
        '  edge [color="#455a64", fontname="Arial", fontsize=9, fontcolor="#90a4ae"];',
        '  node [shape=box, style="filled,rounded", fontname="Arial", fontsize=10, penwidth=1.5];',
    ]

    # Map status to color hexes matching premium dark styling
    status_border = {
        "completed": "#2e7d32",
        "running": "#f57f17",
        "failed": "#c62828",
        "pending": "#37474f",
    }
    status_bg = {
        "completed": "#1b5e20",
        "running": "#e65100",
        "failed": "#b71c1c",
        "pending": "#263238",
    }

    # Add Nodes
    for node in graph.get("nodes", []):
        nid = node["id"]
        label = node["label"]
        status = node.get("status", "pending")
        
        bg = status_bg.get(status, "#263238")
        border = status_border.get(status, "#37474f")
        
        # Clean labels to escape quotes
        safe_label = label.replace('"', '\\"')
        
        dot.append(
            f'  "{nid}" [label="{safe_label}\\n[{status.upper()}]", '
            f'color="{border}", fillcolor="{bg}", fontcolor="#ffffff"];'
        )

    # Add Edges
    for edge in graph.get("edges", []):
        src = edge["source"]
        target = edge["target"]
        lbl = edge.get("label", "")
        
        dot.append(f'  "{src}" -> "{target}" [label=" {lbl} "];')

    dot.append("}")
    return "\n".join(dot)


status_bg = {
    "pending": "#6c757d",   # Gray
    "running": "#0d6efd",   # Blue
    "completed": "#198754", # Green
    "failed": "#dc3545"     # Red
}


def render_graph() -> None:
    st.markdown("## ⎘ Execution Graph & Agent Coordination")

    selected_run_id = st.session_state.get("selected_run_id")

    if not selected_run_id:
        st.info("💡 Select a research run on the 'Overview' tab to visualize the coordination graph.")
        return

    st.markdown(f"Coordination workflow diagram for run ID: `{selected_run_id}`")

    with st.spinner("Compiling execution flowchart..."):
        graph = fetch_graph(selected_run_id)

    if not graph or not graph.get("nodes"):
        st.warning("⚠️ Full graph is only generated once the Planner Agent has decomposed the query.")
        return

    # Visualise using st.graphviz_chart
    dot_str = export_graph_to_dot(graph)
    
    st.markdown("### 🔀 Coordination Map (DAG)")
    try:
        st.graphviz_chart(dot_str, use_container_width=True)
    except Exception as e:
        st.error(f"Failed to render Graphviz: {e}")
        st.code(dot_str, language="dot")

    # Render card layout as fallback/additional visual panel
    st.markdown("### ⏳ Execution Stage Progress")
    
    nodes = graph.get("nodes", [])
    
    # Sort or categorize stages
    stages = {
        "planner": [],
        "researcher": [],
        "writer": [],
        "critic": [],
        "output": [],
    }
    
    for n in nodes:
        atype = n.get("agent_type", "orchestrator")
        if atype in stages:
            stages[atype].append(n)
            
    # Draw stages
    for stage_name, stage_nodes in stages.items():
        if not stage_nodes:
            continue
            
        st.markdown(f"#### {stage_name.upper()} STAGE")
        cols = st.columns(len(stage_nodes))
        
        for idx, node in enumerate(stage_nodes):
            with cols[idx]:
                status = node.get("status", "pending")
                lbl = node.get("label")
                
                # Assign status symbol
                status_symbol = "⏳"
                if status == "completed":
                    status_symbol = "✅"
                elif status == "running":
                    status_symbol = "⚡"
                elif status == "failed":
                    status_symbol = "❌"
                    
                st.markdown(
                    f"""
                    <div style="background-color: #171d2b; border: 1px solid #232c3f; border-top: 4px solid {status_bg.get(status, '#37474f')}; padding: 12px; border-radius: 6px;">
                        <div style="font-size: 1.1rem; margin-bottom: 5px;">{status_symbol} <b>{status.upper()}</b></div>
                        <div style="color: #b5c0d0; font-size: 0.85rem; line-height: 1.2;">{lbl}</div>
                    </div>
                    """,
                    unsafe_allow_html=True
                )
        st.write("")
