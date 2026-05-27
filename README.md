# 🧬 Autonomous Multi-Agent Research Engine

<div align="center">

[![FastAPI](https://img.shields.io/badge/FastAPI-0.115-009688?style=for-the-badge&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.39-FF4B4B?style=for-the-badge&logo=streamlit&logoColor=white)](https://streamlit.io)
[![Supabase](https://img.shields.io/badge/Supabase-PostgreSQL-3ECF8E?style=for-the-badge&logo=supabase&logoColor=white)](https://supabase.com)
[![Python](https://img.shields.io/badge/Python-3.12-3776AB?style=for-the-badge&logo=python&logoColor=white)](https://python.org)
[![OpenRouter](https://img.shields.io/badge/OpenRouter-Gemini_2.5_Flash-FF6B35?style=for-the-badge)](https://openrouter.ai)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg?style=for-the-badge)](https://opensource.org/licenses/MIT)

**A production-grade, distributed-system-style autonomous AI research engine.**  
Multi-agent orchestration · Atomic telemetry · Real-time dashboards · Circuit-breaker fault isolation

[Architecture](#%EF%B8%8F-system-architecture) · [Engineering Deep-Dives](#-engineering-deep-dives) · [Deployment](#-deployment--configuration) · [API Reference](#-api-reference) · [Roadmap](#%EF%B8%8F-future-roadmap)

</div>

---

## 🎯 What This Is

This is **not** a toy chatbot, a RAG wrapper, or a LangChain boilerplate clone. It is a fully autonomous research pipeline that ingests a single natural-language query and returns a structured, cited, critic-reviewed research report — with zero human intervention between input and output.

The system models a distributed, reliability-first platform: agents run concurrently under strict state validation, exponential retry protections, circuit-breaker model fallbacks, and real-time operational telemetry. It was built **without** heavyweight agentic frameworks (no LangChain, CrewAI, or AutoGen) to ensure low-overhead execution, predictable data boundaries, and full debuggability at every layer.

---

## 🏗️ System Architecture

The platform decomposes, executes, synthesizes, and audits research queries through a pipeline of five architectural layers:

```
┌──────────────────────────────────────────────────────────────────────────────┐
│                          USER QUERY ENTRY POINT                              │
│                      POST /api/v1/runs  (FastAPI)                            │
└─────────────────────────────────┬────────────────────────────────────────────┘
                                  │
                         ┌────────▼────────┐
                         │  Planner Agent  │  ← Decomposes query into N subtasks
                         └────────┬────────┘
                                  │ PlannerOutput (JSON)
                    ┌─────────────▼──────────────┐
                    │   asyncio.gather()          │
                    │  ┌──────────┐ ┌──────────┐ │
                    │  │Researcher│ │Researcher│ │  ← Parallel execution (N workers)
                    │  │  Agent   │ │  Agent   │ │
                    │  └──────────┘ └──────────┘ │
                    └─────────────┬──────────────┘
                                  │ Findings[] (per task)
                         ┌────────▼────────┐
                         │  Writer Agent   │  ← Synthesizes markdown report
                         └────────┬────────┘
                                  │ ReportDraft
                         ┌────────▼────────┐
                         │  Critic Agent   │  ← Audits coverage, citations, logic
                         └────────┬────────┘
                          ┌───────┴───────┐
                    PASS ──┘               └── FAIL ──► Writer (revision loop, max 3)
                          │
                   ┌──────▼──────┐
                   │  Supabase   │  ← Persists final report, telemetry, critiques
                   └──────┬──────┘
                          │
                  ┌───────▼────────┐
                  │   Streamlit    │  ← Real-time dashboard, DAG, report viewer
                  └────────────────┘
```

### 🎭 Agent Roles

| Agent | Responsibility | Key Output |
|---|---|---|
| **Planner** | Decomposes query into parallelizable subtasks; estimates scope and word counts | `PlannerOutput` JSON |
| **Researcher** | Executes DuckDuckGo/SerpAPI search, scrapes pages (BS4 + Readability), extracts structured findings | `Finding` objects with citations & confidence scores |
| **Writer** | Synthesizes researcher findings into a structured Markdown report; applies critic revisions | Full markdown report draft |
| **Critic** | Audits uncited statistics, coverage gaps, logical consistency, hallucination risk; emits structured verdict | `CriticReview` with pass/fail and issue list |
| **Orchestrator** | State machine coordinator; manages the writer→critic revision loop (≤3 iterations); commits all states to Supabase | Run lifecycle events |

---

## ⚡ Engineering Deep-Dives

### Problem 1: Telemetry Race Condition Under Parallel Execution

**The situation:** Researcher agents run concurrently via `asyncio.gather()`. Each agent calls an LLM and should contribute its token usage to the run's aggregate totals stored in Supabase.

**The broken pattern:**
```python
# ❌ Classic "last-write-wins" race condition
run = await store.get_run(run_id)          # Thread A reads: tokens=100
run["total_tokens"] += 250                 # Thread A mutates: 350
await store.update_run(run_id, run)        # Thread A writes: 350

# Meanwhile, Thread B also read 100, added 180, wrote 280
# Final value in DB: 280 (Thread A's 250 tokens are LOST)
```

**The fix — Atomic PL/pgSQL RPC:**

All telemetry mutations now execute as a single server-side stored procedure with explicit row-level locking:

```sql
-- supabase_telemetry_patch.sql
CREATE OR REPLACE FUNCTION public.increment_run_telemetry(
    run_id_param UUID,
    tokens_to_add INT,
    calls_to_add INT
)
RETURNS void LANGUAGE plpgsql SECURITY DEFINER AS $$
BEGIN
    -- Row-level lock prevents concurrent reads of stale state
    PERFORM 1 FROM public.runs WHERE id = run_id_param FOR UPDATE;

    UPDATE public.runs
    SET
        total_tokens = COALESCE(total_tokens, 0) + tokens_to_add,
        llm_calls    = COALESCE(llm_calls,    0) + calls_to_add
    WHERE id = run_id_param;
END;
$$;
```

The Python SDK wrapper calls this atomically:
```python
# app/memory/supabase_store.py
async def increment_run_telemetry(self, run_id: str, tokens: int, calls: int):
    await self.client.rpc(
        "increment_run_telemetry",
        {"run_id_param": run_id, "tokens_to_add": tokens, "calls_to_add": calls}
    ).execute()
```

**Result:** Regardless of how many researcher agents complete simultaneously, every token count is serialized and accumulated correctly inside the database — no Python-side state is mutated.

---

### Problem 2: Health Check UUID `DataError` → Dashboard OFFLINE Loop

**The situation:** The Streamlit dashboard showed `API SERVER STATUS: OFFLINE` even when FastAPI was running. The health probe route was throwing a PostgreSQL `DataError` because it passed a non-UUID string (`"health-check"`) to a query expecting a `UUID` type column.

**The broken pattern:**
```python
# ❌ Triggers: invalid input syntax for type uuid: "health-check"
await store.get_run("health-check")
```

**The fix:**
```python
# ✅ Use a well-formed nil UUID that PostgreSQL accepts
import uuid
await store.get_run(str(uuid.UUID(int=0)))
# → "00000000-0000-0000-0000-000000000000"
```

The `@async_retry` decorator was causing the failed health check to loop silently, making the dashboard health indicator permanently `OFFLINE`. Fixing the UUID and adding proper exception handling resolved both issues.

---

### Problem 3: Streamlit Scoping `NameError` Crashes

Two separate runtime crashes were traced to Python scoping issues in Streamlit component files:

**`graph_view.py` — `NameError: name 'status_bg' is not defined`**

```python
# ❌ status_bg was defined inside a conditional block, invisible at the HTML template level

# ✅ Fix: hoisted to module-level global
STATUS_BG: dict[str, str] = {
    "completed": "#2e7d32",
    "running":   "#1565c0",
    "failed":    "#b71c1c",
    "pending":   "#37474f",
}
```

**`report_view.py` — `NameError: name 'pd' is not defined`**

```python
# ❌ pandas was used but never imported
df_issues = pd.DataFrame(issues)

# ✅ Fix: explicit import + defensive validation
import pandas as pd

issues = data if isinstance(data, list) else []
df_issues = pd.DataFrame(issues) if issues else pd.DataFrame()
```

---

### Problem 4: Model Endpoint Staleness (OpenRouter)

OpenRouter model slugs change as providers update their APIs. The system initially used `meta-llama/llama-3.1-8b-instruct:free` which had been deprecated, causing `No endpoints found` errors for every LLM call.

**The fix:** Standardized the model configuration hierarchy in `app/core/config.py` to target stable, long-lived Gemini models:

```python
PRIMARY_MODEL  = "google/gemini-2.5-flash-preview"   # High capability
FALLBACK_MODEL = "google/gemini-2.0-flash-001"        # Fast, reliable fallback
```

All agent configs and orchestration configs reference these centralized constants — no more scattered hardcoded strings across the codebase.

---

## 📊 Streamlit Operational Dashboard

The dashboard provides a real-time control room for every workflow:

```
┌─────────────────────────────────────────────────┐
│  🚀 LAUNCHPAD          API: ● ONLINE            │
│  Research query: [________________________]      │
│  Depth: ○ Quick  ● Standard  ○ Deep             │
│  [  DISPATCH RUN  ]                             │
├─────────────────────────────────────────────────┤
│  📊 TELEMETRY (auto-refreshing fragment)        │
│  ┌──────────┐ ┌──────────┐ ┌──────────────┐    │
│  │  TOKENS  │ │LLM CALLS │ │    STATUS    │    │
│  │  12,450  │ │    18    │ │  ● RUNNING   │    │
│  └──────────┘ └──────────┘ └──────────────┘    │
├─────────────────────────────────────────────────┤
│  🔀 EXECUTION DAG (Graphviz)                    │
│  [Planner] → [Researcher×3] → [Writer→Critic]  │
├─────────────────────────────────────────────────┤
│  📄 REPORT VIEWER                               │
│  # Final Research Report                        │
│  ...markdown output...                          │
│  Citations | Critic Audit Checklist             │
└─────────────────────────────────────────────────┘
```

The telemetry block uses **`@st.fragment(run_every=5)`** to auto-refresh only the metrics cards every 5 seconds — without triggering a full Streamlit script re-run that would disrupt a user reading the report output below.

---

## 🛡️ Production Reliability & Fault Isolation

Three core fault-isolation strategies keep the system stable under real-world API conditions:

| Strategy | Implementation | Effect |
|---|---|---|
| **Per-Model Circuit Breaker** | Tracks consecutive failures per model slug. After 3 failures, trips to `OPEN` and routes immediately to fallback | Prevents cascade failures when a provider is degraded |
| **Jittered Exponential Retry** | Custom `@async_retry` decorator with configurable max attempts and randomized delay | Resolves transient 429s and 503s without thread blocking |
| **State Checkpointing** | Every stage transition is persisted to Supabase before the next stage begins | Enables mid-run recovery without re-executing completed stages |
| **Structured Output Recovery** | Multi-stage JSON parser handles responses wrapped in markdown fences, containing prose preambles, or with trailing commas | Prevents agent failures from malformed but parseable LLM output |

---

## 🗃️ Database Schema

Five tables form the persistence layer, managed via `supabase_schema.sql`:

```sql
runs          -- One row per workflow execution (UUID PK, status, metadata JSONB, final_report)
tasks         -- Researcher subtasks produced by the Planner (FK → runs)
findings      -- Structured research output per task (citations JSONB, confidence_score)
critiques     -- Critic audit records with structured issue lists (FK → runs)
agent_logs    -- Append-only structured log stream (agent, level, message, metadata JSONB)
```

All tables include covering indexes on `run_id` for O(1) run-scoped queries. The `findings` and `critiques` tables use `JSONB` columns for flexible, schema-free nested data storage.

---

## 🚀 Deployment & Configuration

### Prerequisites

- Python 3.12+
- A [Supabase](https://supabase.com) project (free tier sufficient)
- An [OpenRouter](https://openrouter.ai) API key (Gemini 2.5 Flash access recommended)

### Step 1 — Clone & Install

```bash
git clone <your-repo-url>
cd autonomous-multi-agent-research-engine

# Recommended: use uv for fast dependency resolution
pip install uv
uv pip install -r requirements.txt
```

### Step 2 — Configure Environment

```bash
cp .env.example .env
```

Edit `.env` with your credentials:

```env
# OpenRouter
OPENROUTER_API_KEY=sk-or-...
PRIMARY_MODEL=google/gemini-2.5-flash-preview
FALLBACK_MODEL=google/gemini-2.0-flash-001

# Supabase
SUPABASE_URL=https://your-project.supabase.co
SUPABASE_SERVICE_KEY=eyJ...

# Optional: SerpAPI for higher-quality web search
SERPAPI_KEY=your_serpapi_key
```

### Step 3 — Initialize the Database

In your **Supabase SQL Editor**, run these two scripts in order:

```sql
-- 1. Core schema (tables, indexes, constraints)
-- Copy-paste contents of: supabase_schema.sql

-- 2. Atomic telemetry RPC (CRITICAL — required for token tracking)
-- Copy-paste contents of: supabase_telemetry_patch.sql
```

> **Why the patch is required:** Without `increment_run_telemetry`, parallel researcher agents will silently overwrite each other's token counts, leaving `LLM CALLS = 0` and `TOKENS = 0` in the dashboard — even when workflows complete successfully.

### Step 4 — Launch

```bash
# Terminal 1: FastAPI backend (port 8000)
uvicorn main:app --reload --host 127.0.0.1 --port 8000

# Terminal 2: Streamlit dashboard (port 8501)
streamlit run dashboard.py
```

Or use the included convenience script (Windows):

```bat
run_app.bat
```

Open `http://localhost:8501` in your browser.

---

## ☁️ Cloud Deployment

### Railway (FastAPI Backend)

The repository includes a pre-configured [`railway.json`](railway.json):

1. Connect your GitHub repository to [Railway](https://railway.app)
2. Set environment variables: `OPENROUTER_API_KEY`, `SUPABASE_URL`, `SUPABASE_SERVICE_KEY`
3. Railway auto-detects the build config and deploys `uvicorn main:app`

### Streamlit Community Cloud (Dashboard)

1. Push your repo to GitHub
2. Connect to [Streamlit Community Cloud](https://streamlit.io/cloud)
3. Set `API_BASE_URL` to your Railway deployment URL in the Streamlit secrets manager
4. The [`.streamlit/config.toml`](.streamlit/config.toml) is already included

### Docker (Self-Hosted)

```bash
docker-compose up --build
```

The [`docker-compose.yml`](docker-compose.yml) starts both the FastAPI backend and Streamlit dashboard in isolated containers.

---

## 📡 API Reference

| Method | Endpoint | Description |
|---|---|---|
| `POST` | `/api/v1/runs` | Submit a new research query; returns `run_id` |
| `GET` | `/api/v1/runs/{run_id}` | Fetch run status, metadata, and final report |
| `GET` | `/api/v1/runs/{run_id}/findings` | List all researcher findings for a run |
| `GET` | `/api/v1/runs/{run_id}/critiques` | List all critic audit records for a run |
| `GET` | `/api/v1/runs/{run_id}/logs` | Stream structured agent logs |
| `GET` | `/health` | Backend health probe (used by dashboard) |

Interactive docs available at `http://localhost:8000/docs` when the backend is running.

---

## 🧪 Testing

The test suite covers integration paths across orchestration, storage, and telemetry:

```bash
# Run full test suite
pytest tests/ -v

# Run with coverage report
pytest tests/ --cov=app --cov-report=term-missing

# Run only integration tests
pytest tests/test_integration.py -v
```

**74 tests passing** across:
- Orchestration lifecycle (planner → researcher → writer → critic)
- Supabase storage layer (CRUD, atomic RPC calls)
- Circuit breaker and retry logic
- Structured output parsing edge cases
- API route request/response validation

---

## 📦 Evaluation Harness

The `evaluation/` directory contains an automated output quality scoring pipeline:

| Metric | Method |
|---|---|
| **Hallucination Risk** | Checks final report against a blacklist of prohibited unverifiable claims |
| **Citation Coverage** | Verifies that statistics and specific percentages have adjacent source links |
| **Source Diversity** | Counts unique root domains (`.edu`, `.org`, `.gov`) cited |
| **Freshness Score** | Assesses publication dates of cited sources for data timeliness |

```bash
python evaluation/run_eval.py --run-id <uuid>
```

---

## 📁 Repository Structure

```
.
├── main.py                        # FastAPI app entry point, CORS config, route mounting
├── dashboard.py                   # Streamlit dashboard entry point
├── app/
│   ├── api/
│   │   └── routes.py              # REST endpoints (/runs, /health)
│   ├── core/
│   │   ├── config.py              # Centralized settings (models, URLs, keys)
│   │   └── llm.py                 # OpenRouter client, retry decorator, telemetry hook
│   ├── agents/
│   │   ├── planner.py             # Query decomposition agent
│   │   ├── researcher.py          # Search + scrape + structure agent
│   │   ├── writer.py              # Report synthesis agent
│   │   └── critic.py              # Audit and grading agent
│   ├── orchestrator/
│   │   ├── workflow.py            # State machine and workflow definition
│   │   └── executor.py            # asyncio.gather orchestration logic
│   ├── memory/
│   │   └── supabase_store.py      # Supabase CRUD + atomic RPC telemetry
│   └── dashboard/
│       └── components/
│           ├── graph_view.py      # Graphviz DAG renderer
│           └── report_view.py     # Markdown report + critic audit viewer
├── supabase_schema.sql            # Core database schema
├── supabase_telemetry_patch.sql   # Atomic PL/pgSQL RPC for token tracking
├── evaluation/                    # Output quality scoring harness
├── examples/                      # Sample queries and expected outputs
├── docker/                        # Docker and docker-compose configs
├── tests/                         # 74-test integration suite
├── requirements.txt               # Pinned production dependencies
└── .env.example                   # Environment variable template
```

---

## 🗺️ Future Roadmap

- **Vector Memory (pgvector / Chroma)** — Cross-run knowledge retention and semantically indexed context retrieval so the engine can cite its own prior research
- **Distributed Worker Queues (Celery + Redis)** — Move orchestration out of background asyncio tasks into dedicated, horizontally scalable workers
- **Live JS-Rendered Crawling (Playwright)** — Bypass scraper limits and access JavaScript-heavy pages for more complete source coverage
- **OpenTelemetry Export** — Instrument trace spans and latency histograms for export to Datadog, Prometheus, or Grafana Cloud
- **Multi-modal Research** — Extend the Researcher agent to process PDFs, academic papers (arXiv, PubMed), and image-based data sources

---

## 📄 License

MIT License — see [LICENSE](LICENSE) for details.

---

<div align="center">

Built without LangChain. Debuggable by design.

</div>
