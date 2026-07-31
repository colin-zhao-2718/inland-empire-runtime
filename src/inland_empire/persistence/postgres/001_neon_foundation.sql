-- Inland Empire Neon Postgres foundation schema.
--
-- This migration is intentionally not wired into application startup. It is a
-- production-readiness artifact for the future Postgres + pgvector runtime,
-- while local development continues to use SQLite + Chroma.

CREATE EXTENSION IF NOT EXISTS vector;

CREATE TABLE IF NOT EXISTS users (
    id text PRIMARY KEY,
    username text UNIQUE NOT NULL,
    password_hash text NOT NULL,
    display_name text DEFAULT 'Seeker',
    created_at timestamptz NOT NULL DEFAULT now(),
    last_login_at timestamptz
);

CREATE TABLE IF NOT EXISTS user_profiles (
    user_id text PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    intellect integer DEFAULT 3,
    psyche integer DEFAULT 3,
    physique integer DEFAULT 3,
    motorics integer DEFAULT 3,
    has_onboarded boolean DEFAULT false
);

CREATE TABLE IF NOT EXISTS thought_definitions (
    thought_definition_id text PRIMARY KEY,
    source_type text NOT NULL CHECK (source_type IN ('game_seeded', 'user_generated')),
    creator_user_id text REFERENCES users(id) ON DELETE CASCADE,
    name text NOT NULL,
    english_name text NOT NULL DEFAULT '',
    problem text NOT NULL DEFAULT '',
    resolution text NOT NULL DEFAULT '',
    research_modifiers jsonb NOT NULL DEFAULT '{}'::jsonb,
    resolution_modifiers jsonb NOT NULL DEFAULT '{}'::jsonb,
    event_buffs jsonb NOT NULL DEFAULT '{}'::jsonb,
    narrative_override text,
    required_progress integer NOT NULL DEFAULT 10,
    trigger_semantics jsonb NOT NULL DEFAULT '[]'::jsonb,
    semantic_text_version text NOT NULL DEFAULT 'v1',
    image_prompt text NOT NULL DEFAULT '',
    image_url text,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS user_thoughts (
    user_thought_id text PRIMARY KEY,
    user_id text NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    thought_definition_id text NOT NULL REFERENCES thought_definitions(thought_definition_id) ON DELETE CASCADE,
    state text NOT NULL CHECK (state IN ('discovered', 'researching', 'internalized', 'forgotten')),
    progress integer NOT NULL DEFAULT 0,
    is_activatable boolean NOT NULL DEFAULT false,
    activated_count integer NOT NULL DEFAULT 0,
    last_activated_at timestamptz,
    progress_updated_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_user_thoughts_user_id
ON user_thoughts(user_id);

CREATE INDEX IF NOT EXISTS idx_user_thoughts_user_state
ON user_thoughts(user_id, state);

CREATE INDEX IF NOT EXISTS idx_user_thoughts_definition
ON user_thoughts(thought_definition_id);

CREATE TABLE IF NOT EXISTS user_skills (
    user_id text NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    skill_name text NOT NULL,
    activated_count integer NOT NULL DEFAULT 0,
    resonated_count integer NOT NULL DEFAULT 0,
    last_activated_at timestamptz,
    last_resonated_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (user_id, skill_name)
);

CREATE INDEX IF NOT EXISTS idx_user_skills_user_id
ON user_skills(user_id);

CREATE TABLE IF NOT EXISTS chat_messages (
    id bigserial PRIMARY KEY,
    user_id text NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    role text NOT NULL,
    content text NOT NULL,
    internal_monologues jsonb NOT NULL DEFAULT '[]'::jsonb,
    env_context jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS user_memories (
    memory_id text PRIMARY KEY,
    user_id text NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    memory_class text NOT NULL CHECK (memory_class IN ('slot', 'entry')),
    slot_key text,
    topic text NOT NULL DEFAULT '',
    value_text text NOT NULL DEFAULT '',
    detail_text text NOT NULL DEFAULT '',
    normalized_value text NOT NULL DEFAULT '',
    source_type text NOT NULL CHECK (
        source_type IN (
            'explicit_user_statement',
            'high_confidence_multi_turn_inference'
        )
    ),
    confidence double precision NOT NULL,
    freshness_state text NOT NULL CHECK (freshness_state IN ('fresh', 'aging', 'stale')),
    status text NOT NULL CHECK (status IN ('current', 'superseded', 'expired', 'retracted')),
    first_seen_at timestamptz NOT NULL,
    last_seen_at timestamptz NOT NULL,
    last_reaffirmed_at timestamptz NOT NULL,
    valid_from timestamptz NOT NULL,
    valid_to timestamptz,
    superseded_at timestamptz,
    superseded_by_memory_id text REFERENCES user_memories(memory_id),
    last_used_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_user_memories_user_status
ON user_memories(user_id, status);

CREATE INDEX IF NOT EXISTS idx_user_memories_user_slot
ON user_memories(user_id, slot_key, status);

CREATE INDEX IF NOT EXISTS idx_user_memories_user_freshness
ON user_memories(user_id, freshness_state, status);

CREATE TABLE IF NOT EXISTS user_memory_evidence (
    evidence_id text PRIMARY KEY,
    memory_id text NOT NULL REFERENCES user_memories(memory_id) ON DELETE CASCADE,
    message_id bigint NOT NULL REFERENCES chat_messages(id) ON DELETE CASCADE,
    role text NOT NULL CHECK (role IN ('user', 'assistant')),
    evidence_type text NOT NULL CHECK (
        evidence_type IN ('direct_quote', 'supporting_context', 'contradiction')
    ),
    excerpt text NOT NULL DEFAULT '',
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS user_memory_checkpoints (
    user_id text PRIMARY KEY REFERENCES users(id) ON DELETE CASCADE,
    last_summarized_message_id bigint,
    pending_user_turns integer NOT NULL DEFAULT 0,
    last_user_message_at timestamptz,
    last_summary_completed_at timestamptz,
    last_idle_flush_at timestamptz,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS runtime_metadata (
    key text PRIMARY KEY,
    value jsonb NOT NULL,
    updated_at timestamptz NOT NULL DEFAULT now()
);

-- pgvector cache/reference tables. Runtime truth stays in the tables above.
-- Embedding dimensions vary by provider/model, so vector columns are
-- unconstrained until the repository layer locks a production embedding model.

CREATE TABLE IF NOT EXISTS thought_reference_corpus (
    thought_definition_id text PRIMARY KEY REFERENCES thought_definitions(thought_definition_id) ON DELETE CASCADE,
    document text NOT NULL,
    embedding vector,
    source_type text NOT NULL DEFAULT 'game_seeded',
    semantic_text_version text NOT NULL DEFAULT 'v1',
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    embedding_fingerprint jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE TABLE IF NOT EXISTS user_thought_triggers (
    user_thought_id text PRIMARY KEY REFERENCES user_thoughts(user_thought_id) ON DELETE CASCADE,
    user_id text NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    thought_definition_id text NOT NULL REFERENCES thought_definitions(thought_definition_id) ON DELETE CASCADE,
    document text NOT NULL,
    embedding vector,
    source_type text NOT NULL DEFAULT '',
    semantic_text_version text NOT NULL DEFAULT 'v1',
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    embedding_fingerprint jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_user_thought_triggers_user_id
ON user_thought_triggers(user_id);

CREATE TABLE IF NOT EXISTS skill_dialogues (
    dialogue_id text PRIMARY KEY,
    document text NOT NULL,
    embedding vector,
    skill_cn text NOT NULL DEFAULT '',
    skill_en text NOT NULL DEFAULT '',
    check_result text NOT NULL DEFAULT '',
    dialogue text NOT NULL DEFAULT '',
    subtype text NOT NULL DEFAULT '',
    context_after jsonb NOT NULL DEFAULT '[]'::jsonb,
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    embedding_fingerprint jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now(),
    updated_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_skill_dialogues_skill_result
ON skill_dialogues(skill_en, check_result);

CREATE TABLE IF NOT EXISTS memory_vectors (
    memory_vector_id text PRIMARY KEY,
    user_id text NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    document text NOT NULL,
    embedding vector,
    entities text[] NOT NULL DEFAULT '{}',
    emotion text NOT NULL DEFAULT 'unknown',
    significance double precision NOT NULL DEFAULT 0.5,
    session_id text NOT NULL DEFAULT 'default',
    metadata jsonb NOT NULL DEFAULT '{}'::jsonb,
    embedding_fingerprint jsonb NOT NULL DEFAULT '{}'::jsonb,
    created_at timestamptz NOT NULL DEFAULT now()
);

CREATE INDEX IF NOT EXISTS idx_memory_vectors_user_id
ON memory_vectors(user_id);
