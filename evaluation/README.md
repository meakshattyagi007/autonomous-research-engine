# Evaluation Methodology

This directory contains benchmark prompts and an automated evaluation harness for the Autonomous Multi-Agent Research Engine.

---

## Quick Start

```bash
# Start the engine
uvicorn main:app --reload --port 8000

# Run all benchmarks (in another terminal)
python evaluation/run_eval.py

# Run only one benchmark
python evaluation/run_eval.py --benchmark bench_002

# Run quick-depth test
python evaluation/run_eval.py --depth quick --max-wait 120
```

Results are saved to `evaluation/results_latest.json`.

---

## Benchmark Structure

Each benchmark in `benchmarks.json` includes:

| Field | Description |
|-------|-------------|
| `id` | Unique identifier |
| `query` | Research query submitted to the engine |
| `depth` | `quick`, `standard`, or `deep` |
| `expected.min_word_count` | Minimum acceptable report length |
| `expected.min_sections` | Minimum number of `##` sections |
| `expected.required_topics` | Topics that must appear in the report |
| `expected.forbidden_claims` | Claims that indicate hallucination if present |
| `expected.min_citation_count` | Minimum markdown-linked citations |
| `expected.min_critic_score` | Minimum critic approval score (0–10) |

---

## Scoring Methodology

Each report is scored across 5 dimensions:

```
Score = Σ(check_scores) / Σ(max_scores)
Pass threshold = 70%
```

| Check | Weight | Passes When |
|-------|--------|-------------|
| Word count | 1.0 | `actual ≥ min_word_count` |
| Section count | 1.0 | `actual ≥ min_sections` |
| Required topics | 1.0 | ≥75% of topics found (keyword match) |
| Forbidden claims | 1.0 | Zero forbidden claims detected |
| Citation count | 1.0 | `actual ≥ min_citation_count` |

---

## Benchmark Coverage

| ID | Name | Domain | Depth |
|----|------|--------|-------|
| bench_001 | Quantum Computing | Technology | standard |
| bench_002 | LLMs in Software Engineering | Technology | standard |
| bench_003 | CRISPR Ethics | Science/Ethics | deep |
| bench_004 | EV Battery Technology | Technology | standard |
| bench_005 | Remote Work Mental Health | Social Science | standard |
| bench_006 | Climate Change Economics | Economics | deep |
| bench_007 | Cloud Market Share | Business | quick |

---

## Interpreting Results

```json
{
  "summary": {
    "total": 7,
    "passed": 6,
    "failed": 1,
    "pass_rate": "85.7%"
  }
}
```

A passing suite (≥80% pass rate) indicates:
- Agent pipeline is operational
- LLM is producing structured outputs
- Critic is enforcing citation standards
- Reports are substantively covering topics

A failing suite (< 70% pass rate) may indicate:
- Web search is returning no results (check SerpAPI key)
- LLM structured output parsing is failing (check model selection)
- Hallucination rate is high (check critic threshold settings)

---

## Adding New Benchmarks

Edit `benchmarks.json` and add a new entry:

```json
{
  "id": "bench_008",
  "name": "Your Topic Name",
  "query": "Your research question here?",
  "depth": "standard",
  "expected": {
    "min_word_count": 800,
    "min_sections": 3,
    "required_topics": ["topic1", "topic2 or alternative"],
    "forbidden_claims": ["clearly false statement"],
    "min_citation_count": 3,
    "min_confidence_score": 0.6,
    "max_hallucination_risk": "medium",
    "min_critic_score": 7.0
  },
  "evaluation_notes": "Domain-specific notes for evaluators."
}
```

The `or` syntax in `required_topics` allows flexible keyword matching.
