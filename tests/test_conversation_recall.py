from __future__ import annotations

import sqlite3
from datetime import datetime, timezone

import pytest

from inland_empire.core.nodes.execution import execute_plan_node
from inland_empire.memory_runtime.episodic_search import explicit_recall_query
from inland_empire.memory_runtime.runtime import DefaultMemoryRuntime
from inland_empire.persistence import runtime_store as database
from inland_empire.schemas.response_analysis import ResponseAnalysis
from inland_empire.tools.conversation_recall import ConversationRecallTool
from inland_empire.tools.registry import ToolRegistry
from tests.path_helpers import build_runtime_test_paths


@pytest.fixture(autouse=True)
def restore_database_path():
    from inland_empire.persistence.sqlite import connection

    original = connection.DB_PATH
    yield
    database.set_db_path(original)


@pytest.fixture
def recall_db(tmp_path):
    db_path = build_runtime_test_paths(tmp_path).runtime_db
    database.set_db_path(str(db_path))
    database.init_db()
    yield database


def _analysis() -> ResponseAnalysis:
    return ResponseAnalysis(
        response_mode="dramatic",
        direct_answer_required=False,
        disable_lore_context=False,
        needs_background=False,
        factuality_mode="none",
        time_sensitivity="low",
    )


def test_fts_search_is_persona_scoped_role_filtered_and_cjk_capable(recall_db):
    user_a = recall_db.create_user("recall-a", "hash")
    user_b = recall_db.create_user("recall-b", "hash")
    anchor = recall_db.save_message(user_a, "user", "我们讨论了杭州项目的发布计划")
    recall_db.save_message(user_a, "assistant", "发布日期暂定九月")
    recall_db.save_message(user_b, "user", "另一个人的杭州项目")

    long_hits = recall_db.search_conversations(user_a, "杭州项目", limit=5)
    short_hits = recall_db.search_conversations(user_a, "杭州", limit=5)
    assistant_only = recall_db.search_conversations(
        user_a, "杭州项目", roles=("assistant",), limit=5
    )

    assert [hit["message_id"] for hit in long_hits] == [anchor]
    assert long_hits[0]["match_reason"] == "fts_trigram"
    assert [hit["message_id"] for hit in short_hits] == [anchor]
    assert short_hits[0]["match_reason"] == "short_cjk_like"
    assert assistant_only == []


def test_fts_triggers_follow_update_and_delete(recall_db):
    user_id = recall_db.create_user("recall-update", "hash")
    message_id = recall_db.save_message(user_id, "user", "旧的灯塔记忆")
    assert recall_db.search_conversations(user_id, "灯塔记忆")

    recall_db.update_message_content(user_id, message_id, "新的海港记忆", [])
    assert recall_db.search_conversations(user_id, "灯塔记忆") == []
    assert recall_db.search_conversations(user_id, "海港记忆")

    recall_db.rollback_messages(user_id, message_id)
    assert recall_db.search_conversations(user_id, "海港记忆") == []


def test_window_hydrates_canonical_rows_and_enforces_persona_isolation(recall_db):
    user_a = recall_db.create_user("window-a", "hash")
    user_b = recall_db.create_user("window-b", "hash")
    first = recall_db.save_message(user_a, "user", "第一条")
    anchor = recall_db.save_message(user_a, "assistant", "锚点消息")
    third = recall_db.save_message(user_a, "user", "第三条")
    recall_db.save_message(user_b, "user", "其他用户")

    window = recall_db.get_conversation_window(user_a, anchor, before=1, after=1)

    assert [row["message_id"] for row in window] == [first, anchor, third]
    assert recall_db.get_conversation_window(user_b, anchor) == []


def test_existing_history_requires_explicit_rebuild(tmp_path):
    db_path = build_runtime_test_paths(tmp_path).runtime_db
    db_path.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(db_path)
    conn.executescript(
        """
        CREATE TABLE users (
            id TEXT PRIMARY KEY, username TEXT UNIQUE NOT NULL,
            password_hash TEXT NOT NULL, display_name TEXT DEFAULT 'Seeker',
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP, last_login_at DATETIME
        );
        CREATE TABLE chat_messages (
            id INTEGER PRIMARY KEY AUTOINCREMENT, user_id TEXT NOT NULL,
            role TEXT NOT NULL, content TEXT NOT NULL,
            internal_monologues TEXT DEFAULT '[]', env_context TEXT DEFAULT '{}',
            created_at DATETIME DEFAULT CURRENT_TIMESTAMP
        );
        INSERT INTO users (id, username, password_hash) VALUES ('legacy', 'legacy', 'hash');
        INSERT INTO chat_messages (user_id, role, content) VALUES ('legacy', 'user', '历史里的海边灯塔');
        """
    )
    conn.commit()
    conn.close()

    database.set_db_path(str(db_path))
    database.init_db()
    assert database.conversation_fts_status()["status"] == "needs_rebuild"
    assert database.search_conversations("legacy", "海边灯塔") == []

    assert database.rebuild_conversation_fts()["status"] == "ready"
    assert database.search_conversations("legacy", "海边灯塔")[0]["message_id"] == 1


def test_pre_turn_recall_recovers_history_outside_recent_limit(recall_db):
    user_id = recall_db.create_user("snapshot-recall", "hash")
    anchor = recall_db.save_message(user_id, "user", "杭州项目的代号是蓝鲸计划")
    recall_db.save_message(user_id, "assistant", "我记下了这个代号")
    for index in range(10):
        recall_db.save_message(user_id, "user", f"无关的新消息 {index}")

    snapshot = DefaultMemoryRuntime().prepare_turn(
        user_id,
        "你还记得杭州项目吗？",
        source={},
        now=datetime(2026, 8, 19, tzinfo=timezone.utc),
        response_analysis=_analysis(),
    )

    assert all(row["content"] != "杭州项目的代号是蓝鲸计划" for row in snapshot.recent_history)
    assert len(snapshot.recalled_episodes) == 1
    assert snapshot.recalled_episodes[0]["anchor_message_id"] == anchor
    assert snapshot.recall_trace.items[0].kind == "episodic_memory"
    assert anchor in snapshot.recall_trace.items[0].source_message_ids


@pytest.mark.asyncio
async def test_mid_turn_tool_returns_bounded_untrusted_history(recall_db):
    user_id = recall_db.create_user("tool-recall", "hash")
    recall_db.save_message(user_id, "user", "我们决定把项目叫做灰鲸")

    result = await ConversationRecallTool(user_id)({"query": "项目叫做灰鲸"})

    assert result.ok is True
    assert len(result.evidence) == 1
    assert result.evidence[0].source_type == "conversation_history_untrusted"
    assert "灰鲸" in result.evidence[0].claim


@pytest.mark.asyncio
async def test_mid_turn_execution_records_dynamic_recall_trace(recall_db):
    user_id = recall_db.create_user("tool-trace", "hash")
    recall_db.save_message(user_id, "user", "旧对话里的火车站计划")
    registry = ToolRegistry()
    registry.register(ConversationRecallTool(user_id))
    state = {
        "investigation_plan": {
            "steps": [
                {
                    "id": "recall-1",
                    "tool": "conversation_recall",
                    "arguments": {"query": "火车站计划"},
                    "depends_on": [],
                }
            ]
        },
        "plan_valid": True,
    }

    patch = await execute_plan_node(state, tool_registry=registry)  # type: ignore[arg-type]

    assert patch["turn_trace"]["memory"]["dynamic_recalls"] == [
        {
            "step_id": "recall-1",
            "status": "ok",
            "evidence_count": 1,
            "error_code": None,
        }
    ]


@pytest.mark.parametrize(
    ("content", "expected"),
    [
        ("你还记得我们上次聊过的杭州项目吗？", "杭州项目"),
        ("普通的新问题", None),
    ],
)
def test_explicit_recall_query(content, expected):
    assert explicit_recall_query(content) == expected
