from inland_empire.observability.turn_trace import (
    format_turn_trace,
    merge_turn_trace,
    summarize_turn_trace,
)


def test_merge_turn_trace_merges_nested_dicts_and_lists():
    merged = merge_turn_trace(
        {"thought_activation": {"eligible": ["a"]}, "degradations": ["old"]},
        {"thought_activation": {"selected": "a"}, "degradations": ["new"]},
    )

    assert merged["thought_activation"] == {
        "eligible": ["a"],
        "selected": "a",
    }
    assert merged["degradations"] == ["old", "new"]


def test_merge_turn_trace_preserves_concrete_fallback_reason():
    trace = merge_turn_trace(
        {"fallback_reason": "plan_generation_timeout"},
        {"fallback_reason": None, "evidence_count": 0},
    )

    assert trace["fallback_reason"] == "plan_generation_timeout"


def test_summarize_turn_trace_records_memory_skills_and_activation():
    trace = summarize_turn_trace(
        base_trace={"thought_activation": {}, "memory": {}, "skills": {}},
        final_result={
            "thought_activation_event": {"user_thought_id": "uth_1"},
            "turn_trace": {"degradations": ["fallback"]},
        },
        active_skills=["Logic"],
        resonated_skill="Volition",
        user_memory_context={
            "profile_slots": [{"slot_key": "location"}],
            "memory_entries": [{"topic": "preference"}],
        },
    )

    assert trace["thought_activation"]["selected"] == {"user_thought_id": "uth_1"}
    assert trace["memory"]["profile_slot_count"] == 1
    assert trace["memory"]["memory_entry_count"] == 1
    assert trace["skills"]["active_skills"] == ["Logic"]
    assert trace["skills"]["resonated_skill"] == "Volition"
    assert trace["degradations"] == ["fallback"]


def test_format_turn_trace_renders_safe_investigation_summary():
    rendered = format_turn_trace(
        {
            "mode": "investigative",
            "plan": {
                "goal": "Compare agent frameworks",
                "steps": [
                    {
                        "id": "search-1",
                        "tool": "search_web",
                        "depends_on": [],
                        "purpose": "Find primary sources",
                    }
                ],
            },
            "tool_calls": [
                {
                    "step_id": "search-1",
                    "tool": "search_web",
                    "status": "ok",
                    "evidence_count": 3,
                    "summary": "private tool response must not be rendered",
                }
            ],
            "evidence_count": 3,
            "budget": {"steps_used": 1, "max_steps": 3, "replans_used": 0, "max_replans": 1},
            "effects": ["record_thought_activation"],
        }
    )

    assert "Route      investigative" in rendered
    assert "search-1: search_web" in rendered
    assert "✓ search-1 (search_web): 3 evidence" in rendered
    assert "steps 1/3, replans 0/1" in rendered
    assert "private tool response" not in rendered
