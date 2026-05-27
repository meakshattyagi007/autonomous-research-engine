-- Supabase Schema Initialization for Autonomous Multi-Agent Research Engine
-- This schema matches the async persistence layer in app/memory/supabase_store.py

-- 1. Create runs table
CREATE TABLE IF NOT EXISTS runs (
    id UUID PRIMARY KEY,
    query TEXT NOT NULL,
    status TEXT NOT NULL,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW(),
    completed_at TIMESTAMP WITH TIME ZONE,
    metadata JSONB DEFAULT '{}'::jsonb,
    final_report TEXT,
    error_message TEXT
);

-- 2. Create tasks table
CREATE TABLE IF NOT EXISTS tasks (
    id UUID PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    title TEXT NOT NULL,
    description TEXT,
    status TEXT NOT NULL DEFAULT 'pending',
    priority INTEGER DEFAULT 1
);

-- Create index for task lookups by run_id
CREATE INDEX IF NOT EXISTS idx_tasks_run_id ON tasks(run_id);

-- 3. Create findings table
CREATE TABLE IF NOT EXISTS findings (
    id UUID PRIMARY KEY,
    task_id UUID NOT NULL REFERENCES tasks(id) ON DELETE CASCADE,
    run_id UUID NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    task_title TEXT,
    summary TEXT,
    key_points JSONB,
    citations JSONB,
    confidence_score NUMERIC,
    data_gaps JSONB,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Create index for finding lookups by run_id
CREATE INDEX IF NOT EXISTS idx_findings_run_id ON findings(run_id);

-- 4. Create critiques table
CREATE TABLE IF NOT EXISTS critiques (
    id UUID PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    revision_number INTEGER NOT NULL,
    verdict TEXT NOT NULL,
    overall_score NUMERIC,
    issues JSONB,
    passed BOOLEAN NOT NULL DEFAULT false,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Create index for critique lookups by run_id
CREATE INDEX IF NOT EXISTS idx_critiques_run_id ON critiques(run_id);

-- 5. Create agent_logs table
CREATE TABLE IF NOT EXISTS agent_logs (
    id BIGINT GENERATED ALWAYS AS IDENTITY PRIMARY KEY,
    run_id UUID NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
    agent TEXT NOT NULL,
    level TEXT NOT NULL,
    message TEXT NOT NULL,
    metadata JSONB DEFAULT '{}'::jsonb,
    created_at TIMESTAMP WITH TIME ZONE DEFAULT NOW()
);

-- Create index for log lookups by run_id and agent
CREATE INDEX IF NOT EXISTS idx_agent_logs_run_id ON agent_logs(run_id);
CREATE INDEX IF NOT EXISTS idx_agent_logs_agent ON agent_logs(agent);
CREATE INDEX IF NOT EXISTS idx_agent_logs_created_at ON agent_logs(created_at);

-- Enable Row Level Security (RLS) - Optional but recommended for Supabase
-- ALTER TABLE runs ENABLE ROW LEVEL SECURITY;
-- ALTER TABLE tasks ENABLE ROW LEVEL SECURITY;
-- ALTER TABLE findings ENABLE ROW LEVEL SECURITY;
-- ALTER TABLE critiques ENABLE ROW LEVEL SECURITY;
-- ALTER TABLE agent_logs ENABLE ROW LEVEL SECURITY;

-- Note: In a secure production environment, you should define appropriate RLS policies.
-- For local development/MVP, these can remain open or accessible via service_role key.
