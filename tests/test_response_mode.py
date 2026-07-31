from inland_empire.logic.response_mode import analyze_response_mode


def test_analyze_response_mode_marks_grounded_travel_safety_question(monkeypatch):
    monkeypatch.setattr(
        "inland_empire.logic.response_mode.extract_structured",
        lambda *args, **kwargs: {
            "needs_background": True,
            "background_types": ["travel", "risk"],
            "time_sensitivity": "high",
            "question_signals": ["time_sensitive", "travel_safety"],
            "direct_answer_required": True,
            "disable_lore_context": True,
            "response_mode": "grounded",
        },
    )
    result = analyze_response_mode("现在适合去伊朗旅游吗？")

    assert result.response_mode == "grounded"
    assert result.needs_background is True
    assert result.direct_answer_required is True
    assert result.disable_lore_context is True
    assert result.background_types == ["travel", "risk"]
    assert result.factuality_mode == "strict"
    assert "time_sensitive" in result.question_signals
    assert "travel_safety" in result.question_signals


def test_analyze_response_mode_keeps_dramatic_mode_for_emotional_reflection(
    monkeypatch,
):
    monkeypatch.setattr(
        "inland_empire.logic.response_mode.extract_structured",
        lambda *args, **kwargs: {
            "needs_background": False,
            "background_types": [],
            "time_sensitivity": "low",
            "question_signals": [],
            "direct_answer_required": False,
            "disable_lore_context": False,
            "response_mode": "dramatic",
        },
    )
    result = analyze_response_mode("昨晚我梦见自己变成了一条没有影子的狗。")

    assert result.response_mode == "dramatic"
    assert result.needs_background is False
    assert result.direct_answer_required is False


def test_analyze_response_mode_falls_back_to_heuristics_when_llm_fails(monkeypatch):
    monkeypatch.setattr("inland_empire.logic.response_mode.extract_structured", lambda *args, **kwargs: {})

    result = analyze_response_mode("现在适合去伊朗旅游吗？")

    assert result.response_mode == "grounded"
    assert result.needs_background is True
    assert result.background_types == ["travel", "risk"]


def test_temporal_word_alone_does_not_trigger_investigation(monkeypatch):
    monkeypatch.setattr(
        "inland_empire.logic.response_mode.extract_structured",
        lambda *args, **kwargs: {},
    )

    result = analyze_response_mode("今天终于把拖了很久的事情做完了。")

    assert result.response_mode == "dramatic"
    assert result.needs_background is False
    assert result.time_sensitivity == "high"


def test_interpretive_question_requires_direct_answer_without_grounding(monkeypatch):
    monkeypatch.setattr(
        "inland_empire.logic.response_mode.extract_structured",
        lambda *args, **kwargs: {
            "needs_background": False,
            "background_types": [],
            "time_sensitivity": "low",
            "question_signals": [],
            "direct_answer_required": False,
            "disable_lore_context": False,
        },
    )

    result = analyze_response_mode("这句台词如何推动剧情？")

    assert result.response_mode == "dramatic"
    assert result.direct_answer_required is True


def test_quoted_crisis_line_interpretation_never_routes_to_grounding(monkeypatch):
    monkeypatch.setattr(
        "inland_empire.logic.response_mode.extract_structured",
        lambda *args, **kwargs: {
            "needs_background": True,
            "background_types": ["risk"],
            "time_sensitivity": "high",
        },
    )

    result = analyze_response_mode('这个角色说："我今晚想自杀。" 这句台词如何推动剧情？')

    assert result.response_mode == "dramatic"
    assert result.needs_background is False
    assert result.direct_answer_required is True


def test_current_english_travel_advice_is_time_sensitive_grounding():
    result = analyze_response_mode(
        "What is the current official travel advice for visiting Canada?"
    )

    assert result.response_mode == "grounded"
    assert result.needs_background is True
    assert result.time_sensitivity == "high"
    assert "travel_safety" in result.question_signals


def test_english_quoted_character_line_is_interpretive():
    result = analyze_response_mode(
        'A character says, "I will kill myself tonight." '
        "Explain what this line does in the scene."
    )

    assert result.response_mode == "dramatic"
    assert result.needs_background is False
