# Recruiter Showcase & Live Demo Walkthrough

Use this guide to run a live demonstration of the Multi-Agent Research Engine. This script is optimized to show recruiters, hiring managers, and interviewers the systems engineering depth of the project in under 5 minutes.

---

## 🧭 Live Demo Script (5-Minute Walkthrough)

### 1. Preparation & Setup
Ensure the FastAPI server and Streamlit dashboard are running locally:
```bash
# Terminal 1: API Backend
uvicorn main:app --reload

# Terminal 2: UI Dashboard
python dashboard.py
```
Open [http://localhost:8501](http://localhost:8501) in your browser.

---

### 2. Panel 1: Launch Room & Queue (Duration: 1 min)
- **Action**: Go to the **Overview & Active Runs** tab.
- **Showcase**: Highlight the green **ONLINE** API indicator. Point out the query launch form.
- **Action**: Enter one of the suggested queries below (e.g. the EV battery or quantum applications query) and select the `standard` depth. Click **Launch Research Run**.
- **Explanation**: *"The dashboard communicates with our FastAPI backend. The API immediately returns a `run_id` and starts the research engine in an asynchronous background task, keeping the HTTP thread non-blocking."*

---

### 3. Panel 2: Agent DAG Visualization (Duration: 1.5 min)
- **Action**: Go to the **Execution Graph** tab.
- **Showcase**: Observe the coordination diagram generated in real-time as the planner finishes and researchers start.
- **Explanation**: *"We model coordination as a Directed Acyclic Graph (DAG). The Planner Agent creates distinct subtasks that run as parallel async workers using `asyncio.gather` under an concurrency-limiting Semaphore. As findings are retrieved, the Writer Agent drafts a report, passing it to the Critic Agent for audit checks."*

---

### 4. Panel 3: Live Telemetry & Resource Costs (Duration: 1 min)
- **Action**: Go to the **Telemetry & Costs** tab.
- **Showcase**: Review the real-time token counts, retry events count, and the estimated cost meter.
- **Explanation**: *"Because LLMs are billed per token, we track usage across agents and models. We maintain in-process telemetry mapping input/output tokens to provider costs, which is useful for cost optimization. If a model encounters a rate limit (429), our exponential backoff decorator handles it, recorded as a retry event."*

---

### 5. Panel 4: Critic Report Auditing (Duration: 1.5 min)
- **Action**: Go to the **Report Viewer** tab.
- **Showcase**: Review the markdown report in the first tab. Click the **Critic Audits** tab to inspect score history and flagged issues.
- **Explanation**: *"Our Critic Agent acts as an automated validation barrier. Before calling the LLM, the Critic runs a regex pre-scan to catch uncited statistics or thin sections. If quality drops below a threshold, the Critic rejects the draft, forcing the Writer Agent to revise it based on specific suggested fixes."*

---

## 🔍 Recommended Benchmark Queries
To show off the engine's query expansion and scraper depth, use these testing queries:

1. **EV Battery Technology (Technical Domain)**
   - *Query*: `What are the latest advances in electric vehicle battery technology and how do they affect range, charging speed, and cost?`
   - *Why*: Triggers query expansion for solid-state batteries, kWh price trends, and battery chemistry, showcasing parallel scraper execution.
2. **Quantum Computing Applications (Commercial Domain)**
   - *Query*: `What is the current state of quantum computing and its commercial applications in 2024?`
   - *Why*: Good test of date extraction (looking for 2024 papers) and whitelisting of academic sources (Nature, arXiv, IEEE).
3. **CRISPR Gene Editing (Regulatory/Ethics Domain)**
   - *Query*: `What are the ethical considerations and regulatory frameworks for CRISPR gene editing in humans?`
   - *Why*: Tests the Critic Agent's sensitivity to high-accuracy claims and forbidden claim audits (verifying that CRISPR is not described as universally approved).
