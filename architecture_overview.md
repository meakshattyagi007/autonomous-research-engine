# Multi-Agent Research Engine — Architectural Deep Dive

This document details the engineering specifications, design patterns, and reliability layers of the Autonomous Multi-Agent Research Engine backend.

---

## 1. Orchestration Coordination Model

The system uses a custom state-machine orchestrator, **WorkflowEngine** (defined in [workflow.py](file:///c:/Users/thisi/OneDrive/Desktop/My%20things/autonomous%20multi%20agent%20research%20engine/app/orchestrator/workflow.py)), rather than relying on high-overhead multi-agent frameworks (e.g. LangChain, CrewAI).

This ensures:
- **Low latency**: Avoids complex message passing and framework abstractions.
- **Strict state transitions**: Runs through deterministic phases (`PLANNING` → `RESEARCHING` → `WRITING` → `CRITIQUING` → `REVISING` → `COMPLETED` / `FAILED`).
- **Resilient execution**: Per-stage checkpointing allows full resumption from database logs.

```mermaid
graph TD
    Start[User Query] --> Plan[Planner Agent]
    Plan -->|PlannerOutput| Research[Parallel Researcher Agents]
    Research -->|asyncio.gather| Write[Writer Agent]
    Write -->|ReportDraft| Critic[Critic Agent]
    Critic -->|CriticReview: Failed| Write
    Critic -->|CriticReview: Passed| Complete[✅ Final Markdown Report]
    
    style Start fill:#171d2b,stroke:#00adb5,stroke-width:2px,color:#fff
    style Plan fill:#263238,stroke:#37474f,stroke-width:1.5px,color:#fff
    style Research fill:#263238,stroke:#37474f,stroke-width:1.5px,color:#fff
    style Write fill:#263238,stroke:#37474f,stroke-width:1.5px,color:#fff
    style Critic fill:#263238,stroke:#37474f,stroke-width:1.5px,color:#fff
    style Complete fill:#1b5e20,stroke:#2e7d32,stroke-width:2px,color:#fff
```

---

## 2. Strong Data-Flow Typing

All interfaces between agents and pipelines are defined using Pydantic schemas (defined in [schemas.py](file:///c:/Users/thisi/OneDrive/Desktop/My%20things/autonomous%20multi%20agent%20research%20engine/app/core/schemas.py)). No raw dictionaries or unstructured outputs are passed between stages.

| Stage | Input Type | Output Type |
|-------|------------|-------------|
| **Planning** | `str` (User Query) | `PlannerOutput` (Contains a list of structured `PlannerTask` objects) |
| **Researching** | `PlannerTask` (Task context & query prompts) | `ResearchFinding` (Factual summary + parsed `Citation` lists) |
| **Writing** | `list[ResearchFinding]` + `CriticReview` (if revising) | `ReportDraft` (Section list + citation indicators + revision tags) |
| **Critiquing** | `ReportDraft` + `list[ResearchFinding]` (ground-truth) | `CriticReview` (Score + Passed/Failed verdict + structured `CriticIssue` lists) |

---

## 3. Reliability & Failure Isolation

To withstand API rate limits (429s), model provider timeouts, and network degradation, the engine integrates three core resilience patterns:

### 🔌 Per-Model Circuit Breaker
Implemented in [recovery.py](file:///c:/Users/thisi/OneDrive/Desktop/My%20things/autonomous%20multi%20agent%20research%20engine/app/core/recovery.py). If a model provider (e.g. OpenAI or Anthropic endpoint via OpenRouter) experiences a threshold of 3 consecutive failures, the breaker trips to `OPEN`.
- While `OPEN`, calls bypass the primary model and route immediately to the fallback model (e.g. Google Gemini or Mixtral free tiers) to prevent system lockups.
- After a cooling timeout (default: 30s), the breaker enters a `HALF_OPEN` state, routing a canary call to test the primary model's recovery.

### 🔄 Exponential Backoff
Decorated using `@async_retry` (defined in [retry.py](file:///c:/Users/thisi/OneDrive/Desktop/My%20things/autonomous%20multi%20agent%20research%20engine/app/core/retry.py)). Transient HTTP errors, database connection drops, and OpenRouter rate limits trigger retries with jittered exponential intervals to prevent thundering herd problems.

### 📥 Structured JSON Recovery Parser
Often, LLMs wrap JSON outputs inside markdown fences (` ```json `), include preambles, or generate trailing commas. The parser utility [parser.py](file:///c:/Users/thisi/OneDrive/Desktop/My%20things/autonomous%20multi%20agent%20research%20engine/app/tools/parser.py) runs multiple extraction layers:
1. Direct Pydantic parsing.
2. Code-fence regex extraction.
3. Braces matching with depth checking (balanced bracket parser).
4. Auto-trimming trailing commas and formatting correction using `json5` fallback when available.

---

## 4. Telemetry Analytics & Costs

Every API completion and agent stage transitions timeline events to [telemetry.py](file:///c:/Users/thisi/OneDrive/Desktop/My%20things/autonomous%20multi%20agent%20research%20engine/app/core/telemetry.py).
- **Latency Tracking**: Calculates P50 and P95 latency metrics per agent and per model.
- **Estimated Cost Calculation**: Accumulates prompt/completion tokens and converts them to USD prices based on model provider pricing tables.
- **Execution Logging**: Event timelines are queryable via FastAPI `/telemetry/{run_id}` or reconstructed dynamically from `agent_logs` records.
