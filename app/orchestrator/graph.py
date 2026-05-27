"""
app/orchestrator/graph.py

Workflow Execution DAG (Directed Acyclic Graph) builder.

Tracks the execution of each agent stage and produces a structured
JSON representation of the execution graph for visualization.

The graph models:
    - Nodes: agents (planner, researcher×N, writer, critic)
    - Edges: data flow (planner→researcher, researcher→writer, etc.)
    - Stage events: timeline of start/complete/fail for each node

Usage::

    builder = ExecutionGraphBuilder(run_id="abc-123")
    builder.add_node("planner", status="completed", elapsed_ms=1200.0)
    builder.add_node("researcher_1", status="completed", elapsed_ms=8500.0)
    builder.add_edge("planner", "researcher_1")
    graph_json = builder.export_json()
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Literal

from app.core.schemas import WorkflowState, WorkflowStatus


NodeStatus = Literal["pending", "running", "completed", "failed", "skipped"]


@dataclass
class GraphNode:
    """A single agent node in the execution graph."""

    node_id: str
    agent_type: str  # planner | researcher | writer | critic | orchestrator
    label: str
    status: NodeStatus = "pending"
    start_time: str | None = None
    end_time: str | None = None
    elapsed_ms: float = 0.0
    metadata: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "id": self.node_id,
            "agent_type": self.agent_type,
            "label": self.label,
            "status": self.status,
            "start_time": self.start_time,
            "end_time": self.end_time,
            "elapsed_ms": round(self.elapsed_ms, 2),
            **self.metadata,
        }


@dataclass
class GraphEdge:
    """A directed data-flow edge between two graph nodes."""

    source: str
    target: str
    label: str = ""
    data_type: str = ""  # e.g., "PlannerOutput", "ResearchFinding", "ReportDraft"

    def to_dict(self) -> dict[str, Any]:
        return {
            "source": self.source,
            "target": self.target,
            "label": self.label,
            "data_type": self.data_type,
        }


class ExecutionGraphBuilder:
    """
    Builds a DAG representation of a workflow execution.

    Nodes are added as agents execute; edges represent data flows.
    The graph can be exported as JSON for consumption by frontend
    visualization tools (e.g., React Flow, D3, Mermaid).
    """

    def __init__(self, run_id: str, query: str = "") -> None:
        self.run_id = run_id
        self.query = query
        self._nodes: dict[str, GraphNode] = {}
        self._edges: list[GraphEdge] = []
        self._created_at = datetime.now(timezone.utc).isoformat()

    def add_node(
        self,
        node_id: str,
        agent_type: str,
        label: str,
        status: NodeStatus = "pending",
        elapsed_ms: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> "ExecutionGraphBuilder":
        """Add or update a node in the graph."""
        if node_id in self._nodes:
            node = self._nodes[node_id]
            node.status = status
            node.elapsed_ms = elapsed_ms
            if metadata:
                node.metadata.update(metadata)
        else:
            self._nodes[node_id] = GraphNode(
                node_id=node_id,
                agent_type=agent_type,
                label=label,
                status=status,
                elapsed_ms=elapsed_ms,
                metadata=metadata or {},
            )
        return self

    def mark_started(self, node_id: str) -> "ExecutionGraphBuilder":
        """Mark a node as currently running."""
        if node_id in self._nodes:
            self._nodes[node_id].status = "running"
            self._nodes[node_id].start_time = datetime.now(timezone.utc).isoformat()
        return self

    def mark_completed(
        self,
        node_id: str,
        elapsed_ms: float = 0.0,
        metadata: dict[str, Any] | None = None,
    ) -> "ExecutionGraphBuilder":
        """Mark a node as completed."""
        if node_id in self._nodes:
            node = self._nodes[node_id]
            node.status = "completed"
            node.elapsed_ms = elapsed_ms
            node.end_time = datetime.now(timezone.utc).isoformat()
            if metadata:
                node.metadata.update(metadata)
        return self

    def mark_failed(
        self, node_id: str, error: str = ""
    ) -> "ExecutionGraphBuilder":
        """Mark a node as failed."""
        if node_id in self._nodes:
            node = self._nodes[node_id]
            node.status = "failed"
            node.end_time = datetime.now(timezone.utc).isoformat()
            if error:
                node.metadata["error"] = error
        return self

    def add_edge(
        self,
        source: str,
        target: str,
        label: str = "",
        data_type: str = "",
    ) -> "ExecutionGraphBuilder":
        """Add a directed edge between two nodes."""
        # Avoid duplicate edges
        for existing in self._edges:
            if existing.source == source and existing.target == target:
                return self
        self._edges.append(GraphEdge(source=source, target=target, label=label, data_type=data_type))
        return self

    def export_json(self) -> str:
        """Serialize the graph to a JSON string."""
        return json.dumps(self.export_dict(), indent=2)

    def export_dict(self) -> dict[str, Any]:
        """Return the graph as a Python dictionary."""
        return {
            "run_id": self.run_id,
            "query": self.query[:120],
            "created_at": self._created_at,
            "node_count": len(self._nodes),
            "edge_count": len(self._edges),
            "nodes": [n.to_dict() for n in self._nodes.values()],
            "edges": [e.to_dict() for e in self._edges],
        }


def build_graph_from_state(state: WorkflowState) -> ExecutionGraphBuilder:
    """
    Reconstruct an execution graph from a completed (or partial) WorkflowState.

    This is used to generate the graph JSON after the workflow has run,
    using the state object as the source of truth.
    """
    builder = ExecutionGraphBuilder(run_id=state.run_id, query=state.query)

    # ── Planner Node ──────────────────────────────────────────────────────
    planner_status: NodeStatus = "pending"
    planner_meta: dict[str, Any] = {}

    if state.planner_output is not None:
        planner_status = "completed"
        planner_meta = {
            "task_count": len(state.planner_output.tasks),
            "scope": state.planner_output.estimated_scope,
        }
    elif state.status == WorkflowStatus.FAILED:
        planner_status = "failed"

    builder.add_node(
        "planner",
        agent_type="planner",
        label="Planner Agent",
        status=planner_status,
        metadata=planner_meta,
    )

    # ── Researcher Nodes ──────────────────────────────────────────────────
    if state.planner_output:
        for i, task in enumerate(state.planner_output.tasks):
            node_id = f"researcher_{i+1}"
            # Check if we have a finding for this task
            finding = next((f for f in state.findings if f.task_id == task.id), None)

            r_status: NodeStatus = "pending"
            r_meta: dict[str, Any] = {"task_title": task.title[:60]}

            if finding:
                r_status = "completed"
                r_meta["confidence_score"] = finding.confidence_score
                r_meta["citation_count"] = len(finding.citations)
            elif state.status in (WorkflowStatus.FAILED, WorkflowStatus.COMPLETED):
                r_status = "failed"  # Task ran but produced no finding

            builder.add_node(
                node_id,
                agent_type="researcher",
                label=f"Researcher: {task.title[:40]}",
                status=r_status,
                metadata=r_meta,
            )
            builder.add_edge(
                "planner", node_id,
                label="PlannerTask",
                data_type="PlannerTask",
            )

    # ── Writer Nodes ──────────────────────────────────────────────────────
    if state.current_draft is not None or state.status in (
        WorkflowStatus.WRITING, WorkflowStatus.COMPLETED
    ):
        total_revisions = state.revision_count + 1

        for rev in range(total_revisions):
            node_id = f"writer_r{rev}"
            label = "Writer Agent (Initial)" if rev == 0 else f"Writer Agent (Revision {rev})"
            w_status: NodeStatus = "completed" if rev < total_revisions else "pending"

            w_meta: dict[str, Any] = {"revision": rev}
            if rev == total_revisions - 1 and state.current_draft:
                w_meta["word_count"] = state.current_draft.word_count

            builder.add_node(
                node_id, agent_type="writer", label=label, status=w_status, metadata=w_meta
            )

            # Connect all researchers → first writer
            if rev == 0 and state.planner_output:
                for i in range(len(state.planner_output.tasks)):
                    builder.add_edge(
                        f"researcher_{i+1}", "writer_r0",
                        label="ResearchFinding",
                        data_type="ResearchFinding",
                    )
            elif rev > 0:
                # Previous critic → this writer revision
                builder.add_edge(
                    f"critic_r{rev-1}", node_id,
                    label="CriticReview",
                    data_type="CriticReview",
                )

        # ── Critic Nodes ──────────────────────────────────────────────────
        for i, critique in enumerate(state.critique_history):
            node_id = f"critic_r{i}"
            c_status: NodeStatus = "completed"
            c_meta = {
                "revision": i,
                "score": critique.overall_score,
                "verdict": critique.verdict.value,
                "issue_count": len(critique.issues),
            }

            builder.add_node(
                node_id,
                agent_type="critic",
                label=f"Critic Agent (Review {i+1})",
                status=c_status,
                metadata=c_meta,
            )
            builder.add_edge(
                f"writer_r{i}", node_id,
                label="ReportDraft",
                data_type="ReportDraft",
            )

        # Final output node
        if state.status == WorkflowStatus.COMPLETED:
            builder.add_node(
                "final_report",
                agent_type="output",
                label="✅ Final Report",
                status="completed",
                metadata={"word_count": state.current_draft.word_count if state.current_draft else 0},
            )
            last_critic = f"critic_r{len(state.critique_history)-1}" if state.critique_history else f"writer_r0"
            builder.add_edge(last_critic, "final_report", label="Approved", data_type="str")

    return builder
