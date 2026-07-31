from inland_empire.core.safety import TRIAGE_PROMPT
from inland_empire.prompts.analysis import ANALYZE_RESPONSE_MODE_PROMPT
from inland_empire.prompts.reality import build_background_fetch_prompt


def _assert_standard_sections(prompt: str) -> None:
    assert "[Role]" in prompt
    assert "[Task]" in prompt
    assert "[Inputs]" in prompt
    assert "[Rules]" in prompt
    assert "[Output Contract]" in prompt
    assert "[Failure Mode]" in prompt


def test_triage_prompt_uses_standard_sections_and_keeps_safety_contract():
    _assert_standard_sections(TRIAGE_PROMPT)
    assert "critical" in TRIAGE_PROMPT
    assert "high_risk" in TRIAGE_PROMPT
    assert "should_short_circuit = true" in TRIAGE_PROMPT
    assert "Return strict JSON only" in TRIAGE_PROMPT


def test_analyze_response_mode_prompt_uses_standard_sections_and_allowed_values():
    _assert_standard_sections(ANALYZE_RESPONSE_MODE_PROMPT)
    assert (
        "travel, risk, news, environment, weather, policy, law, market, sports, history, geography"
        in ANALYZE_RESPONSE_MODE_PROMPT
    )
    assert (
        "time_sensitive, travel_safety, news, weather, policy, market, sports, high_stakes"
        in ANALYZE_RESPONSE_MODE_PROMPT
    )
    assert "grounded" in ANALYZE_RESPONSE_MODE_PROMPT
    assert "dramatic" in ANALYZE_RESPONSE_MODE_PROMPT


def test_background_fetch_prompt_uses_standard_sections_and_includes_grounding():
    prompt = build_background_fetch_prompt(
        background_types=["travel", "risk"],
        factuality_mode="strict",
        time_sensitivity="high",
        grounding="Queries:\n- Iran travel advisory latest",
    )

    _assert_standard_sections(prompt)
    assert "travel, risk" in prompt
    assert "strict" in prompt
    assert "high" in prompt
    assert "Queries:\n- Iran travel advisory latest" in prompt
