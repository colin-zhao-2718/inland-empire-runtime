from __future__ import annotations

from datetime import datetime, timezone
from unittest.mock import AsyncMock, MagicMock, patch

import pytest

from inland_empire.agent import ObservationResult
from inland_empire.memory_runtime.contracts import (
    MemoryContextSnapshot,
    RecallTraceItem,
)
from inland_empire.memory_runtime.runtime import (
    MEMORY_TOKEN_BUDGET,
    DefaultMemoryRuntime,
    estimate_tokens,
)
from inland_empire.memory_runtime.source_policy import SourceContextPolicy
from inland_empire.runtime.agent_runtime import AgentRuntime
from inland_empire.schemas.response_analysis import ResponseAnalysis


def _analysis() -> ResponseAnalysis:
    return ResponseAnalysis(
        response_mode="dramatic",
        direct_answer_required=False,
        disable_lore_context=False,
        needs_background=False,
        factuality_mode="none",
        time_sensitivity="low",
    )


def test_estimate_tokens_uses_versioned_ascii_and_unicode_formula() -> None:
    assert estimate_tokens("abcdefgh") == 2
    assert estimate_tokens("杭州") == 2
    assert estimate_tokens("abcd杭州") == 3


def test_source_policy_removes_precise_location_and_exact_ip_recursively() -> None:
    source = {
        "platform": "web",
        "ip": "203.0.113.8",
        "address": "2001:db8::1",
        "location": {"city": "杭州", "latitude": 30.274, "longitude": 120.155},
        "forwarded": ["198.51.100.2", {"client-ip": "192.0.2.1", "tag": "ok"}],
    }

    clean = SourceContextPolicy().sanitize(source)

    assert clean == {
        "platform": "web",
        "location": {"city": "杭州"},
        "forwarded": [{"tag": "ok"}],
    }


def test_prepare_turn_returns_immutable_budgeted_explainable_snapshot(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    history = [
        {"id": 2, "role": "assistant", "content": "reply", "internal_monologues": []},
        {"id": 1, "role": "user", "content": "hello", "internal_monologues": []},
    ]
    monkeypatch.setattr(
        "inland_empire.memory_runtime.runtime.database.get_chat_history",
        lambda *args, **kwargs: history,
    )
    monkeypatch.setattr(
        "inland_empire.memory_runtime.runtime.database.list_pending_internalization_events",
        lambda persona_id: [{"event_id": "evt-1", "thought_name": "灯塔"}],
    )
    monkeypatch.setattr(
        "inland_empire.memory_runtime.runtime.build_user_memory_context",
        lambda *args, **kwargs: {
            "profile_slots": [
                {
                    "memory_id": "mem-slot-1",
                    "slot_key": "preferred_city",
                    "value": "杭州",
                    "effective_confidence": 0.9,
                }
            ],
            "memory_entries": [
                {
                    "memory_id": "mem-entry-1",
                    "summary": "在做记忆项目",
                    "effective_confidence": 0.8,
                }
            ],
        },
    )

    snapshot = DefaultMemoryRuntime().prepare_turn(
        "persona-1",
        "你好",
        source={"platform": "cli", "ip_address": "203.0.113.1"},
        now=datetime(2026, 8, 19, tzinfo=timezone.utc),
        response_analysis=_analysis(),
    )

    assert snapshot.chat_history_dicts() == [
        {"role": "user", "content": "hello"},
        {"role": "assistant", "content": "reply"},
    ]
    assert snapshot.situation.as_source_dict() == {"platform": "cli"}
    assert snapshot.recall_trace.estimated_tokens <= MEMORY_TOKEN_BUDGET
    assert [item.canonical_id for item in snapshot.recall_trace.items] == [
        "mem-slot-1",
        "mem-entry-1",
    ]
    assert all(isinstance(item, RecallTraceItem) for item in snapshot.recall_trace.items)
    with pytest.raises(TypeError):
        snapshot.profile_slots[0]["value"] = "上海"  # type: ignore[index]


@pytest.mark.asyncio
async def test_agent_runtime_computes_analysis_once_and_shares_it() -> None:
    prepared_analysis = _analysis()
    memory_runtime = MagicMock()
    memory_runtime.prepare_turn.return_value = MemoryContextSnapshot()
    memory_runtime.process_persisted_turn.return_value = MagicMock(ok=True)
    session = MagicMock(persona_id="persona-1")
    session.observe = AsyncMock(
        return_value=ObservationResult(
            content="hello",
            safety={"triggered": False},
            thought_activation=None,
            response_mode="dramatic",
            needs_background=False,
            background_context={},
            active_skills=[],
            resonated_skill=None,
            monologues=[],
            response="ok",
            detected_entities=[],
            evolution_thought_id=None,
            compose_plan={},
            turn_trace={},
        )
    )
    manager = MagicMock()
    manager.get_session.return_value = session
    runtime = AgentRuntime(agent_manager=manager, memory_runtime=memory_runtime)

    with patch(
        "inland_empire.runtime.agent_runtime.analyze_response_mode",
        return_value=prepared_analysis,
    ) as analyze:
        await runtime.observe("persona-1", "hello")

    analyze.assert_called_once_with("hello")
    assert memory_runtime.prepare_turn.call_args.kwargs["response_analysis"] is prepared_analysis
    assert session.observe.call_args.kwargs["response_analysis"] is prepared_analysis
