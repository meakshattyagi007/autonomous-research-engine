# Contributing Guidelines

Thank you for your interest in contributing to the **Autonomous Multi-Agent Research Engine**! This project is designed as a production-grade multi-agent backend showcase. To maintain high code quality and architecture boundaries, please follow these guidelines when submitting issues or pull requests (PRs).

---

## 🛠️ Local Development Setup

We use **Python 3.12** and **uv** as the recommended package installer to avoid compile conflicts with prebuilt wheels.

```bash
# 1. Clone the repository
git clone https://github.com/yourusername/autonomous-multi-agent-research-engine.git
cd autonomous-multi-agent-research-engine

# 2. Create and activate a virtual environment
uv venv --python 3.12
.venv\Scripts\activate  # On Windows
source .venv/bin/activate  # On macOS/Linux

# 3. Install dependencies (including testing tools)
uv pip install -r requirements.txt

# 4. Copy environmental settings
cp .env.example .env
```

---

## 🏗️ Folder Structure Constraints

Do NOT add unstructured scripts to the project root. Adhere to the established modular layout:
- `app/core/` — Core cross-cutting layers (schemas, clients, logging, telemetry)
- `app/agents/` — Autonomous agent classes carrying specific prompts and parsing logic
- `app/tools/` — Client implementations for searching, scraping, and parsing
- `app/memory/` — Caching and database query interfaces (Supabase, local LRU)
- `app/orchestrator/` — Workflow executors and DAG graph builders
- `app/api/` — FastAPI routers and routing handlers
- `app/dashboard/` — Streamlit dashboard panels and layout modules

---

## 🧪 Coding Standards & Formatting

- **Type Annotations**: All function signatures must include type hints (`def func(arg: Type) -> RetType`). Use `from __future__ import annotations` to support clean type checks.
- **Async Safety**: Do not block the event loop. Use `async/await` for database calls, HTTP queries, and model completions.
- **Error Handling**: Wrap fallible operations (Supabase queries, OpenRouter requests) with circuit breakers and retry policies (`@async_retry`).
- **Docstrings**: Document classes and public functions using the Google Python Style Guide layout.

---

## 🚦 Testing Standards

All code updates must pass unit and integration tests. Do not submit a PR with failing tests.

```bash
# Run the entire test suite
.venv\Scripts\pytest -v
```

- Add mock tests inside [tests/test_core.py](file:///c:/Users/thisi/OneDrive/Desktop/My%20things/autonomous%20multi%20agent%20research%20engine/tests/test_core.py) when building new utilities.
- Add integration tests inside [tests/test_integration.py](file:///c:/Users/thisi/OneDrive/Desktop/My%20things/autonomous%20multi%20agent%20research%20engine/tests/test_integration.py) (marking with `@pytest.mark.integration` if they require external API key calls).

---

## 🤝 Pull Request Checklist

Before submitting your PR, ensure:
1. All lint errors and warning outputs are resolved.
2. The Streamlit dashboard compiles and runs without warnings.
3. Your branch is rebased on `main`.
4. Your commit messages follow the conventional commit standard (e.g. `feat: add chroma vector database integration`).
