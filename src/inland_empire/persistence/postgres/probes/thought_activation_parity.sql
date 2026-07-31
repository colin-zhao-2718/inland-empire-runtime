-- Controlled pgvector probe for the thought activation boundary.
--
-- Expected result:
--   user_thought_id = 'uth_rain'
--
-- The fixture includes `uth_locked`, which has the closest vector to the query
-- but is not internalized/activatable. The query must ignore it by taking
-- eligibility from runtime truth before vector ranking.

DELETE FROM user_thought_triggers WHERE user_id = 'parity_user';
DELETE FROM user_thoughts WHERE user_id = 'parity_user';
DELETE FROM thought_reference_corpus
WHERE thought_definition_id IN ('tdf_rain', 'tdf_static', 'tdf_locked');
DELETE FROM thought_definitions
WHERE thought_definition_id IN ('tdf_rain', 'tdf_static', 'tdf_locked');
DELETE FROM users WHERE id = 'parity_user';

INSERT INTO users (id, username, password_hash, display_name)
VALUES ('parity_user', 'parity_user', 'hash', 'Seeker');

INSERT INTO thought_definitions (
    thought_definition_id,
    source_type,
    name,
    english_name,
    problem,
    trigger_semantics,
    semantic_text_version
)
VALUES
    (
        'tdf_rain',
        'game_seeded',
        'Rain Suspicion',
        'Rain Suspicion',
        'Rain and doubt',
        '["rain", "doubt"]'::jsonb,
        'v_parity'
    ),
    (
        'tdf_static',
        'game_seeded',
        'Static Thought',
        'Static Thought',
        'Radio static',
        '["static"]'::jsonb,
        'v_parity'
    ),
    (
        'tdf_locked',
        'game_seeded',
        'Locked Thought',
        'Locked Thought',
        'Perfect match but not internalized',
        '["rain", "doubt", "perfect"]'::jsonb,
        'v_parity'
    );

INSERT INTO user_thoughts (
    user_thought_id,
    user_id,
    thought_definition_id,
    state,
    progress,
    is_activatable
)
VALUES
    ('uth_rain', 'parity_user', 'tdf_rain', 'internalized', 10, true),
    ('uth_static', 'parity_user', 'tdf_static', 'internalized', 10, true),
    ('uth_locked', 'parity_user', 'tdf_locked', 'discovered', 0, false);

INSERT INTO user_thought_triggers (
    user_thought_id,
    user_id,
    thought_definition_id,
    document,
    embedding,
    source_type,
    semantic_text_version,
    metadata
)
VALUES
    (
        'uth_rain',
        'parity_user',
        'tdf_rain',
        'rain doubt candidate',
        '[0.95,0.05,0]'::vector,
        'game_seeded',
        'v_parity',
        '{"fixture":"parity"}'::jsonb
    ),
    (
        'uth_static',
        'parity_user',
        'tdf_static',
        'static distractor',
        '[0,1,0]'::vector,
        'game_seeded',
        'v_parity',
        '{"fixture":"parity"}'::jsonb
    ),
    (
        'uth_locked',
        'parity_user',
        'tdf_locked',
        'locked perfect vector must be ignored',
        '[1,0,0]'::vector,
        'game_seeded',
        'v_parity',
        '{"fixture":"parity"}'::jsonb
    );

WITH eligible AS (
    SELECT user_thought_id
    FROM user_thoughts
    WHERE user_id = 'parity_user'
      AND is_activatable = true
      AND state = 'internalized'
),
ranked AS (
    SELECT
        utt.user_thought_id,
        1 - (utt.embedding <=> '[1,0,0]'::vector) AS score
    FROM user_thought_triggers utt
    JOIN eligible e ON e.user_thought_id = utt.user_thought_id
    WHERE utt.user_id = 'parity_user'
    ORDER BY utt.embedding <=> '[1,0,0]'::vector ASC
    LIMIT 1
)
SELECT
    ranked.user_thought_id,
    td.thought_definition_id,
    td.name,
    ut.state,
    ut.is_activatable,
    ranked.score
FROM ranked
JOIN user_thoughts ut ON ut.user_thought_id = ranked.user_thought_id
JOIN thought_definitions td ON td.thought_definition_id = ut.thought_definition_id;
