-- Supabase Telemetry Patch: Atomic Stored Procedure
-- This script creates a PL/pgSQL function to atomically increment token and call counts.
-- It works with both top-level columns (total_tokens, llm_calls) and JSONB metadata keys.

CREATE OR REPLACE FUNCTION public.increment_run_telemetry(
    run_id_param UUID,
    tokens_to_add INT,
    calls_to_add INT
)
RETURNS void
LANGUAGE plpgsql
SECURITY DEFINER
AS $$
DECLARE
    has_total_tokens BOOLEAN;
BEGIN
    -- 1. Row Lock: Select the row FOR UPDATE to ensure isolation and prevent concurrent updates
    PERFORM 1 FROM public.runs WHERE id = run_id_param FOR UPDATE;

    -- 2. Check if total_tokens / llm_calls columns exist in public.runs table
    SELECT EXISTS (
        SELECT 1
        FROM information_schema.columns
        WHERE table_schema = 'public'
          AND table_name = 'runs'
          AND column_name = 'total_tokens'
    ) INTO has_total_tokens;

    -- 3. Perform atomic update based on available columns/metadata schema
    IF has_total_tokens THEN
        -- If top-level columns exist (as specified in constraints)
        UPDATE public.runs
        SET 
            total_tokens = COALESCE(total_tokens, 0) + tokens_to_add,
            llm_calls = COALESCE(llm_calls, 0) + calls_to_add
        WHERE id = run_id_param;
    ELSE
        -- If using default JSONB metadata structure
        UPDATE public.runs
        SET metadata = jsonb_set(
            jsonb_set(
                COALESCE(metadata, '{}'::jsonb),
                '{total_tokens_used}',
                (COALESCE((metadata->>'total_tokens_used')::int, 0) + tokens_to_add)::text::jsonb
            ),
            '{total_llm_calls}',
            (COALESCE((metadata->>'total_llm_calls')::int, 0) + calls_to_add)::text::jsonb
        )
        WHERE id = run_id_param;
    END IF;
END;
$$;

-- Grant execution permissions to role groups
GRANT EXECUTE ON FUNCTION public.increment_run_telemetry(UUID, INT, INT) TO service_role;
GRANT EXECUTE ON FUNCTION public.increment_run_telemetry(UUID, INT, INT) TO authenticated;
GRANT EXECUTE ON FUNCTION public.increment_run_telemetry(UUID, INT, INT) TO anon;
