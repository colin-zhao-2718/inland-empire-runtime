import logging
import os
import sqlite3

from inland_empire.settings import DB_PATH as DEFAULT_DB_PATH

logger = logging.getLogger(__name__)

CONVERSATION_FTS_TABLE = "chat_messages_fts"
CONVERSATION_FTS_FINGERPRINT = "chat_messages_fts:v1:trigram"
CONVERSATION_FTS_METADATA_KEY = "conversation_fts_fingerprint"

DB_PATH = str(DEFAULT_DB_PATH)
os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)


def set_db_path(path: str) -> None:
    global DB_PATH
    DB_PATH = os.path.abspath(path)
    os.makedirs(os.path.dirname(DB_PATH), exist_ok=True)


def get_db():
    conn = sqlite3.connect(DB_PATH)
    conn.row_factory = sqlite3.Row
    return conn


def _table_has_columns(
    cursor: sqlite3.Cursor, table_name: str, expected_columns: set[str]
) -> bool:
    cursor.execute(f"PRAGMA table_info({table_name})")
    columns = {str(row[1]) for row in cursor.fetchall()}
    return expected_columns.issubset(columns)


def _drop_legacy_user_profile_json_columns(cursor: sqlite3.Cursor) -> None:
    cursor.execute("PRAGMA table_info(user_profiles)")
    columns = [str(row[1]) for row in cursor.fetchall()]
    if "skills_json" not in columns and "thoughts_json" not in columns:
        return

    expected_columns = {
        "user_id",
        "intellect",
        "psyche",
        "physique",
        "motorics",
        "has_onboarded",
    }
    if not expected_columns.issubset(set(columns)):
        logger.warning(
            "Skipping user_profiles legacy column cleanup; unexpected columns: %s",
            columns,
        )
        return

    cursor.execute(
        """
        CREATE TABLE user_profiles_new (
            user_id TEXT PRIMARY KEY,
            intellect INTEGER DEFAULT 3,
            psyche INTEGER DEFAULT 3,
            physique INTEGER DEFAULT 3,
            motorics INTEGER DEFAULT 3,
            has_onboarded BOOLEAN DEFAULT 0,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
        )
        """
    )
    cursor.execute(
        """
        INSERT INTO user_profiles_new (
            user_id,
            intellect,
            psyche,
            physique,
            motorics,
            has_onboarded
        )
        SELECT
            user_id,
            intellect,
            psyche,
            physique,
            motorics,
            has_onboarded
        FROM user_profiles
        """
    )
    cursor.execute("DROP TABLE user_profiles")
    cursor.execute("ALTER TABLE user_profiles_new RENAME TO user_profiles")


def _init_conversation_fts(cursor: sqlite3.Cursor) -> None:
    """Create the derived FTS structure without backfilling existing rows."""
    existed = cursor.execute(
        "SELECT 1 FROM sqlite_master WHERE name = ?",
        (CONVERSATION_FTS_TABLE,),
    ).fetchone()
    try:
        cursor.execute(
            f"""
            CREATE VIRTUAL TABLE IF NOT EXISTS {CONVERSATION_FTS_TABLE}
            USING fts5(
                content,
                user_id UNINDEXED,
                role UNINDEXED,
                content='chat_messages',
                content_rowid='id',
                tokenize='trigram'
            )
            """
        )
    except sqlite3.OperationalError as exc:
        logger.warning("Conversation FTS unavailable: %s", exc)
        return

    cursor.executescript(
        f"""
        CREATE TRIGGER IF NOT EXISTS chat_messages_fts_ai AFTER INSERT ON chat_messages BEGIN
          INSERT INTO {CONVERSATION_FTS_TABLE}(rowid, content, user_id, role)
          VALUES (new.id, new.content, new.user_id, new.role);
        END;
        CREATE TRIGGER IF NOT EXISTS chat_messages_fts_ad AFTER DELETE ON chat_messages BEGIN
          INSERT INTO {CONVERSATION_FTS_TABLE}({CONVERSATION_FTS_TABLE}, rowid, content, user_id, role)
          VALUES ('delete', old.id, old.content, old.user_id, old.role);
        END;
        CREATE TRIGGER IF NOT EXISTS chat_messages_fts_au AFTER UPDATE ON chat_messages BEGIN
          INSERT INTO {CONVERSATION_FTS_TABLE}({CONVERSATION_FTS_TABLE}, rowid, content, user_id, role)
          VALUES ('delete', old.id, old.content, old.user_id, old.role);
          INSERT INTO {CONVERSATION_FTS_TABLE}(rowid, content, user_id, role)
          VALUES (new.id, new.content, new.user_id, new.role);
        END;
        """
    )
    if existed is None:
        message_count = cursor.execute("SELECT COUNT(*) FROM chat_messages").fetchone()[0]
        if int(message_count) == 0:
            cursor.execute(
                """
                INSERT INTO runtime_metadata (key, value, updated_at)
                VALUES (?, ?, CURRENT_TIMESTAMP)
                ON CONFLICT(key) DO UPDATE SET
                    value = excluded.value,
                    updated_at = CURRENT_TIMESTAMP
                """,
                (CONVERSATION_FTS_METADATA_KEY, CONVERSATION_FTS_FINGERPRINT),
            )


def init_db():
    """Initializes the database tables if they do not exist."""
    conn = get_db()
    cursor = conn.cursor()

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS users (
        id TEXT PRIMARY KEY,
        username TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        display_name TEXT DEFAULT 'Seeker',
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        last_login_at DATETIME
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS user_profiles (
        user_id TEXT PRIMARY KEY,
        intellect INTEGER DEFAULT 3,
        psyche INTEGER DEFAULT 3,
        physique INTEGER DEFAULT 3,
        motorics INTEGER DEFAULT 3,
        has_onboarded BOOLEAN DEFAULT 0,
        FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
    )
    """)

    for col in [
        ("intellect", "INTEGER DEFAULT 3"),
        ("psyche", "INTEGER DEFAULT 3"),
        ("physique", "INTEGER DEFAULT 3"),
        ("motorics", "INTEGER DEFAULT 3"),
        ("has_onboarded", "BOOLEAN DEFAULT 0"),
    ]:
        try:
            cursor.execute(f"ALTER TABLE user_profiles ADD COLUMN {col[0]} {col[1]}")
        except sqlite3.OperationalError:
            pass

    if _table_has_columns(
        cursor,
        "user_profiles",
        {"user_id", "intellect", "psyche", "physique", "motorics", "has_onboarded"},
    ):
        _drop_legacy_user_profile_json_columns(cursor)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS thought_definitions (
        thought_definition_id TEXT PRIMARY KEY,
        source_type TEXT NOT NULL CHECK (source_type IN ('game_seeded', 'user_generated')),
        creator_user_id TEXT,
        name TEXT NOT NULL,
        english_name TEXT NOT NULL DEFAULT '',
        problem TEXT NOT NULL DEFAULT '',
        resolution TEXT NOT NULL DEFAULT '',
        research_modifiers_json TEXT NOT NULL DEFAULT '{}',
        resolution_modifiers_json TEXT NOT NULL DEFAULT '{}',
        event_buffs_json TEXT NOT NULL DEFAULT '{}',
        narrative_override TEXT,
        required_progress INTEGER NOT NULL DEFAULT 10,
        trigger_semantics_json TEXT NOT NULL DEFAULT '[]',
        semantic_text_version TEXT NOT NULL DEFAULT 'v1',
        image_prompt TEXT NOT NULL DEFAULT '',
        image_url TEXT,
        created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (creator_user_id) REFERENCES users (id) ON DELETE CASCADE
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS user_thoughts (
        user_thought_id TEXT PRIMARY KEY,
        user_id TEXT NOT NULL,
        thought_definition_id TEXT NOT NULL,
        state TEXT NOT NULL CHECK (state IN ('discovered', 'researching', 'internalized', 'forgotten')),
        progress INTEGER NOT NULL DEFAULT 0,
        is_activatable INTEGER NOT NULL DEFAULT 0 CHECK (is_activatable IN (0, 1)),
        activated_count INTEGER NOT NULL DEFAULT 0,
        last_activated_at DATETIME,
        progress_updated_at DATETIME,
        created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
        FOREIGN KEY (thought_definition_id) REFERENCES thought_definitions (thought_definition_id) ON DELETE CASCADE
    )
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS user_skills (
        user_id TEXT NOT NULL,
        skill_name TEXT NOT NULL,
        activated_count INTEGER NOT NULL DEFAULT 0,
        resonated_count INTEGER NOT NULL DEFAULT 0,
        last_activated_at DATETIME,
        last_resonated_at DATETIME,
        created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
        updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
        PRIMARY KEY (user_id, skill_name),
        FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
    )
    """)

    cursor.execute("""
    CREATE INDEX IF NOT EXISTS idx_user_thoughts_user_id
    ON user_thoughts(user_id)
    """)
    cursor.execute("""
    CREATE INDEX IF NOT EXISTS idx_user_thoughts_user_state
    ON user_thoughts(user_id, state)
    """)
    cursor.execute("""
    CREATE INDEX IF NOT EXISTS idx_user_thoughts_definition
    ON user_thoughts(thought_definition_id)
    """)
    cursor.execute("""
    CREATE INDEX IF NOT EXISTS idx_user_skills_user_id
    ON user_skills(user_id)
    """)

    cursor.execute("""
    CREATE TABLE IF NOT EXISTS chat_messages (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id TEXT NOT NULL,
        role TEXT NOT NULL,
        content TEXT NOT NULL,
        internal_monologues TEXT DEFAULT '[]',
        env_context TEXT DEFAULT '{}',
        created_at DATETIME DEFAULT CURRENT_TIMESTAMP,
        FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
    )
    """)

    try:
        cursor.execute(
            "ALTER TABLE chat_messages ADD COLUMN env_context TEXT DEFAULT '{}'"
        )
    except sqlite3.OperationalError:
        pass

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS user_memories (
            memory_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            memory_class TEXT NOT NULL CHECK (memory_class IN ('slot', 'entry')),
            slot_key TEXT,
            topic TEXT NOT NULL DEFAULT '',
            value_text TEXT NOT NULL DEFAULT '',
            detail_text TEXT NOT NULL DEFAULT '',
            normalized_value TEXT NOT NULL DEFAULT '',
            source_type TEXT NOT NULL CHECK (
                source_type IN (
                    'explicit_user_statement',
                    'high_confidence_multi_turn_inference'
                )
            ),
            confidence REAL NOT NULL,
            freshness_state TEXT NOT NULL CHECK (
                freshness_state IN ('fresh', 'aging', 'stale')
            ),
            status TEXT NOT NULL CHECK (
                status IN ('current', 'superseded', 'expired', 'retracted')
            ),
            first_seen_at DATETIME NOT NULL,
            last_seen_at DATETIME NOT NULL,
            last_reaffirmed_at DATETIME NOT NULL,
            valid_from DATETIME NOT NULL,
            valid_to DATETIME,
            superseded_at DATETIME,
            superseded_by_memory_id TEXT,
            last_used_at DATETIME,
            created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
            FOREIGN KEY (superseded_by_memory_id) REFERENCES user_memories (memory_id)
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS user_memory_evidence (
            evidence_id TEXT PRIMARY KEY,
            memory_id TEXT NOT NULL,
            message_id INTEGER NOT NULL,
            role TEXT NOT NULL CHECK (role IN ('user', 'assistant')),
            evidence_type TEXT NOT NULL CHECK (
                evidence_type IN ('direct_quote', 'supporting_context', 'contradiction')
            ),
            excerpt TEXT NOT NULL DEFAULT '',
            created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (memory_id) REFERENCES user_memories (memory_id) ON DELETE CASCADE,
            FOREIGN KEY (message_id) REFERENCES chat_messages (id) ON DELETE CASCADE
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS user_memory_checkpoints (
            user_id TEXT PRIMARY KEY,
            last_summarized_message_id INTEGER,
            pending_user_turns INTEGER NOT NULL DEFAULT 0,
            last_user_message_at DATETIME,
            last_summary_completed_at DATETIME,
            last_idle_flush_at DATETIME,
            created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
            updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
        )
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS memory_candidates (
            candidate_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            candidate_kind TEXT NOT NULL DEFAULT 'memory',
            payload_json TEXT NOT NULL,
            durability TEXT NOT NULL CHECK (
                durability IN ('transient', 'provisional', 'durable')
            ),
            subject_type TEXT NOT NULL CHECK (
                subject_type IN ('user', 'third_party', 'quoted_content', 'unknown')
            ),
            sensitivity TEXT NOT NULL DEFAULT 'normal',
            generalization_risk TEXT NOT NULL CHECK (
                generalization_risk IN ('low', 'medium', 'high')
            ),
            proposed_action TEXT NOT NULL,
            status TEXT NOT NULL CHECK (
                status IN ('pending_review', 'committed', 'rejected', 'discarded_by_policy', 'failed')
            ),
            policy_reason TEXT NOT NULL DEFAULT '',
            decision_actor TEXT,
            decided_at DATETIME,
            committed_memory_id TEXT,
            extraction_mode TEXT NOT NULL DEFAULT '',
            provider_fingerprint_json TEXT NOT NULL DEFAULT '{}',
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
        )
        """
    )
    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_memory_candidates_user_status
        ON memory_candidates(user_id, status, created_at)
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS memory_audit_log (
            audit_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            candidate_id TEXT,
            memory_id TEXT,
            action TEXT NOT NULL,
            actor TEXT NOT NULL,
            reason TEXT NOT NULL DEFAULT '',
            details_json TEXT NOT NULL DEFAULT '{}',
            created_at DATETIME NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
        )
        """
    )
    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_memory_audit_user_created
        ON memory_audit_log(user_id, created_at)
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS current_relational_state (
            state_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            state_type TEXT NOT NULL,
            value_text TEXT NOT NULL,
            scope TEXT NOT NULL CHECK (scope IN ('turn', 'conversation', 'day', 'week')),
            confidence REAL NOT NULL,
            evidence_message_ids_json TEXT NOT NULL DEFAULT '[]',
            promotable_to_durable INTEGER NOT NULL DEFAULT 0 CHECK (promotable_to_durable IN (0, 1)),
            observed_at DATETIME NOT NULL,
            valid_until DATETIME NOT NULL,
            cleared_at DATETIME,
            created_at DATETIME NOT NULL,
            updated_at DATETIME NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE
        )
        """
    )
    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_current_relational_state_active
        ON current_relational_state(user_id, valid_until, cleared_at)
        """
    )
    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS memory_maintenance_jobs (
            job_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            user_message_id INTEGER NOT NULL UNIQUE,
            assistant_message_id INTEGER,
            source_json TEXT NOT NULL DEFAULT '{}',
            status TEXT NOT NULL CHECK (
                status IN ('pending', 'running', 'retry_wait', 'succeeded', 'dead')
            ),
            attempt_count INTEGER NOT NULL DEFAULT 0,
            max_attempts INTEGER NOT NULL DEFAULT 3,
            available_at DATETIME NOT NULL,
            lease_owner TEXT,
            lease_expires_at DATETIME,
            last_error_code TEXT,
            last_error_type TEXT,
            result_json TEXT NOT NULL DEFAULT '{}',
            created_at DATETIME NOT NULL,
            started_at DATETIME,
            completed_at DATETIME,
            updated_at DATETIME NOT NULL,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
            FOREIGN KEY (user_message_id) REFERENCES chat_messages (id) ON DELETE CASCADE,
            FOREIGN KEY (assistant_message_id) REFERENCES chat_messages (id) ON DELETE SET NULL
        )
        """
    )
    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_memory_maintenance_jobs_ready
        ON memory_maintenance_jobs(status, available_at, created_at)
        """
    )
    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_memory_maintenance_jobs_user_order
        ON memory_maintenance_jobs(user_id, created_at, status)
        """
    )

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS runtime_metadata (
            key TEXT PRIMARY KEY,
            value TEXT NOT NULL,
            updated_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP
        )
        """
    )

    _init_conversation_fts(cursor)

    cursor.execute(
        """
        CREATE TABLE IF NOT EXISTS thought_internalization_events (
            event_id TEXT PRIMARY KEY,
            user_id TEXT NOT NULL,
            user_thought_id TEXT NOT NULL,
            thought_name TEXT NOT NULL DEFAULT '',
            created_at DATETIME NOT NULL DEFAULT CURRENT_TIMESTAMP,
            acknowledged_at DATETIME,
            FOREIGN KEY (user_id) REFERENCES users (id) ON DELETE CASCADE,
            FOREIGN KEY (user_thought_id) REFERENCES user_thoughts (user_thought_id) ON DELETE CASCADE
        )
        """
    )
    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_thought_internalization_events_pending
        ON thought_internalization_events(user_id, acknowledged_at)
        """
    )

    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_user_memories_user_status
        ON user_memories(user_id, status)
        """
    )
    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_user_memories_user_slot
        ON user_memories(user_id, slot_key, status)
        """
    )
    cursor.execute(
        """
        CREATE INDEX IF NOT EXISTS idx_user_memories_user_freshness
        ON user_memories(user_id, freshness_state, status)
        """
    )

    conn.commit()
    conn.close()
    logger.info("Database initialized.")
