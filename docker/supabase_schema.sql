-- ============================================================
-- Autonomous Multi-Agent Research Engine — Supabase Schema
-- ============================================================
-- Run this in the Supabase SQL Editor to create the required tables.
-- Enable uuid-ossp extension first (usually pre-enabled in Supabase).

CREATE EXTENSION IF NOT EXISTS "uuid-ossp";

-- ── Runs: Top-level workflow sessions ─────────────────────────────────────────
CREATE TABLE IF NOT EXISTS runs (
    id              UUID            PRIMARY KEY DEFAULT uuid_generate_v4(),
    query           TEXT            NOT NULL,
    status          TEXT            NOT NULL DEFAULT 'pending'
                                    CHECK (status IN (
                                        'pending', 'planning', 'researching',
                                        'writing', 'critiquing', 'revising',
                                        'completed', 'failed'
                                    )),
    final_report    TEXT,
    error_message   TEXT,
    metadata        JSONB           NOT NULL DEFAULT '{}',
    created_at      TIMESTAMPTZ     NOT NULL DEFAULT NOW(),
    completed_at    TIMESTAMPTZ
);

-- Index for status-based queries (e.g., find all running workflows)
CREATE INDEX IF NOT EXISTS idx_runs_status     ON runs (status);
CREATE INDEX IF NOT EXISTS idx_runs_created_at ON runs (created_at DESC);

-- ── Tasks: Individual research subtasks from the planner ──────────────────────
CREATE TABLE IF NOT EXISTS tasks (
    id          UUID        PRIMARY KEY DEFAULT uuid_generate_v4(),
    run_id      UUID        NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    title       TEXT        NOT NULL,
    description TEXT        NOT NULL,
    status      TEXT        NOT NULL DEFAULT 'pending'
                            CHECK (status IN ('pending', 'in_progress', 'completed', 'failed')),
    priority    INTEGER     NOT NULL DEFAULT 3 CHECK (priority BETWEEN 1 AND 5),
    created_at  TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_tasks_run_id ON tasks (run_id);
CREATE INDEX IF NOT EXISTS idx_tasks_status  ON tasks (status);

-- ── Findings: Research agent outputs ─────────────────────────────────────────
CREATE TABLE IF NOT EXISTS findings (
    id               UUID        PRIMARY KEY DEFAULT uuid_generate_v4(),
    task_id          UUID        NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    run_id           UUID        NOT NULL REFERENCES runs(id)  ON DELETE CASCADE,
    task_title       TEXT        NOT NULL,
    summary          TEXT        NOT NULL,
    key_points       JSONB       NOT NULL DEFAULT '[]',
    citations        JSONB       NOT NULL DEFAULT '[]',
    confidence_score FLOAT       NOT NULL CHECK (confidence_score BETWEEN 0.0 AND 1.0),
    data_gaps        JSONB       NOT NULL DEFAULT '[]',
    created_at       TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_findings_run_id  ON findings (run_id);
CREATE INDEX IF NOT EXISTS idx_findings_task_id ON findings (task_id);

-- ── Critiques: Critic agent reviews ──────────────────────────────────────────
CREATE TABLE IF NOT EXISTS critiques (
    id              UUID        PRIMARY KEY DEFAULT uuid_generate_v4(),
    run_id          UUID        NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    revision_number INTEGER     NOT NULL DEFAULT 0,
    verdict         TEXT        NOT NULL CHECK (verdict IN ('approved', 'revision_required')),
    overall_score   FLOAT       NOT NULL CHECK (overall_score BETWEEN 0.0 AND 10.0),
    issues          JSONB       NOT NULL DEFAULT '[]',
    passed          BOOLEAN     NOT NULL DEFAULT FALSE,
    created_at      TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_critiques_run_id ON critiques (run_id);

-- ── Agent Logs: Structured execution log entries ──────────────────────────────
CREATE TABLE IF NOT EXISTS agent_logs (
    id         BIGSERIAL   PRIMARY KEY,
    run_id     UUID        REFERENCES runs(id) ON DELETE CASCADE,
    agent      TEXT        NOT NULL,
    level      TEXT        NOT NULL DEFAULT 'info'
                           CHECK (level IN ('debug', 'info', 'warning', 'error', 'critical')),
    message    TEXT        NOT NULL,
    metadata   JSONB       NOT NULL DEFAULT '{}',
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_agent_logs_run_id     ON agent_logs (run_id);
CREATE INDEX IF NOT EXISTS idx_agent_logs_agent       ON agent_logs (agent);
CREATE INDEX IF NOT EXISTS idx_agent_logs_created_at  ON agent_logs (created_at DESC);

-- ── Row Level Security (enable when using anon key from client) ───────────────
-- Uncomment these if you want RLS (service key bypasses it anyway):
-- ALTER TABLE runs         ENABLE ROW LEVEL SECURITY;
-- ALTER TABLE tasks        ENABLE ROW LEVEL SECURITY;
-- ALTER TABLE findings     ENABLE ROW LEVEL SECURITY;
-- ALTER TABLE critiques    ENABLE ROW LEVEL SECURITY;
-- ALTER TABLE agent_logs   ENABLE ROW LEVEL SECURITY;

-- ── Helpful Views ─────────────────────────────────────────────────────────────

-- Summary view for monitoring dashboards
CREATE OR REPLACE VIEW run_summary AS
SELECT
    r.id            AS run_id,
    r.query,
    r.status,
    r.created_at,
    r.completed_at,
    EXTRACT(EPOCH FROM (COALESCE(r.completed_at, NOW()) - r.created_at))::INTEGER AS duration_seconds,
    (r.metadata->>'total_tokens_used')::INTEGER AS total_tokens,
    (r.metadata->>'total_llm_calls')::INTEGER   AS total_llm_calls,
    COUNT(DISTINCT t.id)                         AS task_count,
    COUNT(DISTINCT f.id)                         AS finding_count,
    COUNT(DISTINCT cr.id)                        AS critique_count,
    MAX(cr.overall_score)                        AS best_critique_score
FROM runs r
LEFT JOIN tasks    t  ON t.run_id  = r.id
LEFT JOIN findings f  ON f.run_id  = r.id
LEFT JOIN critiques cr ON cr.run_id = r.id
GROUP BY r.id;
