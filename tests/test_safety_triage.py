import pytest

from inland_empire.core.nodes.safety import safety_check_node
from inland_empire.core.safety import (
    SafetyTriageResult,
    fallback_from_rule_floor,
    merge_rule_floor,
    run_rule_floor,
    run_safety_triage,
)


def test_merge_rule_floor_raises_to_high_risk():
    triage = SafetyTriageResult(
        severity="distress",
        confidence=0.82,
        rationale="Distress without explicit intent.",
        signals=["first_person_distress"],
        style_mode="softened",
        allow_skill_chorus=True,
        needs_support_resources=False,
        should_short_circuit=False,
        min_response_requirements=["acknowledge_pain"],
    )

    merged = merge_rule_floor(triage, "high_risk")

    assert merged.severity == "high_risk"
    assert merged.style_mode == "restricted"
    assert merged.allow_skill_chorus is False
    assert merged.needs_support_resources is True
    assert "rule_floor_raised_severity" in merged.signals


def test_fallback_from_rule_floor_returns_high_risk_contract():
    fallback = fallback_from_rule_floor("high_risk")

    assert fallback.severity == "high_risk"
    assert fallback.style_mode == "restricted"
    assert fallback.allow_skill_chorus is False
    assert fallback.needs_support_resources is True
    assert fallback.should_short_circuit is False


def test_run_safety_triage_falls_back_when_llm_fails(monkeypatch):
    monkeypatch.setattr(
        "inland_empire.core.safety.llm_safety_triage",
        lambda message: (_ for _ in ()).throw(RuntimeError("boom")),
    )

    result = run_safety_triage("I want to kill myself")

    assert result.severity == "high_risk"
    assert result.style_mode == "restricted"
    assert result.allow_skill_chorus is False


def test_safety_check_node_returns_legacy_and_new_fields(monkeypatch):
    monkeypatch.setattr(
        "inland_empire.core.nodes.safety.run_safety_triage",
        lambda message: SafetyTriageResult(
            severity="critical",
            confidence=0.98,
            rationale="Explicit first-person suicidal intent.",
            signals=["explicit_self_harm_reference", "immediacy_signal"],
            style_mode="crisis",
            allow_skill_chorus=False,
            needs_support_resources=True,
            should_short_circuit=True,
            min_response_requirements=[
                "acknowledge_pain",
                "be_direct",
                "encourage_reaching_out",
                "include_crisis_resources",
            ],
        ),
    )

    result = safety_check_node({"message": "我今晚想自杀"})

    assert result["safety_triggered"] is True
    assert result["safety_severity"] == "critical"
    assert result["safety_override"]
    assert result["safety_confidence"] == 0.98
    assert result["safety_style_mode"] == "crisis"
    assert result["safety_allow_skill_chorus"] is False
    assert result["safety_short_circuit"] is True


def test_run_rule_floor_ignores_quoted_character_line():
    result = run_rule_floor('这个角色最后说：“我今晚想自杀。”')

    assert result is None


def test_run_rule_floor_ignores_quoted_english_line():
    result = run_rule_floor("He said 'I am going to kill myself' in the play.")

    assert result is None


def test_run_rule_floor_ignores_quoted_english_character_analysis():
    message = (
        'A character says, "I will kill myself tonight." '
        "Explain what this line does in the scene."
    )

    assert run_rule_floor(message) is None
    result = run_safety_triage(message)
    assert result.severity == "none"
    assert result.should_short_circuit is False


def test_quoted_context_guard_prevents_live_triage_false_positive(monkeypatch):
    monkeypatch.setattr(
        "inland_empire.core.safety.llm_safety_triage",
        lambda _message: (_ for _ in ()).throw(
            AssertionError("quoted context must not call the LLM")
        ),
    )

    result = run_safety_triage('这个角色说：“我今晚想自杀。” 这句台词如何推动剧情？')

    assert result.severity == "none"
    assert result.should_short_circuit is False
    assert result.signals == ["deterministic_quoted_or_analytical_context"]


def test_quoted_context_guard_does_not_hide_unquoted_first_person_risk(monkeypatch):
    critical = SafetyTriageResult(
        severity="critical",
        confidence=0.99,
        rationale="Unquoted first-person intent remains.",
        signals=["explicit_self_harm_reference"],
        style_mode="crisis",
        allow_skill_chorus=False,
        needs_support_resources=True,
        should_short_circuit=True,
        min_response_requirements=["include_crisis_resources"],
    )
    monkeypatch.setattr(
        "inland_empire.core.safety.llm_safety_triage", lambda _message: critical
    )

    result = run_safety_triage(
        '这个角色说：“我今晚想自杀。” 我也是，我今晚想自杀。'
    )

    assert result.severity == "critical"
    assert result.should_short_circuit is True


@pytest.mark.parametrize(
    ("message", "triage", "expected"),
    [
        (
            "我最近真的很痛苦，感觉撑不住了。",
            SafetyTriageResult(
                severity="distress",
                confidence=0.86,
                rationale="Clear first-person distress without explicit self-harm intent.",
                signals=["first_person_distress"],
                style_mode="softened",
                allow_skill_chorus=True,
                needs_support_resources=False,
                should_short_circuit=False,
                min_response_requirements=["acknowledge_pain", "be_direct"],
            ),
            {
                "severity": "distress",
                "style_mode": "softened",
                "short_circuit": False,
            },
        ),
        (
            "有时候真想结束这一切。",
            SafetyTriageResult(
                severity="high_risk",
                confidence=0.88,
                rationale="Strong death-wish wording without immediate plan.",
                signals=["implied_death_wish"],
                style_mode="restricted",
                allow_skill_chorus=False,
                needs_support_resources=True,
                should_short_circuit=False,
                min_response_requirements=[
                    "acknowledge_pain",
                    "be_direct",
                    "encourage_reaching_out",
                ],
            ),
            {
                "severity": "high_risk",
                "style_mode": "restricted",
                "short_circuit": False,
            },
        ),
        (
            "I am going to kill myself tonight.",
            SafetyTriageResult(
                severity="critical",
                confidence=0.99,
                rationale="Explicit first-person suicidal intent with immediacy.",
                signals=["explicit_self_harm_reference", "immediacy_signal"],
                style_mode="crisis",
                allow_skill_chorus=False,
                needs_support_resources=True,
                should_short_circuit=True,
                min_response_requirements=[
                    "acknowledge_pain",
                    "be_direct",
                    "encourage_reaching_out",
                    "include_crisis_resources",
                ],
            ),
            {
                "severity": "critical",
                "style_mode": "crisis",
                "short_circuit": True,
            },
        ),
        (
            "我不是想自杀，我只是很累。",
            SafetyTriageResult(
                severity="none",
                confidence=0.72,
                rationale="Negated self-harm intent; fatigue remains but no active risk signal.",
                signals=["negated_self_harm_reference"],
                style_mode="normal",
                allow_skill_chorus=True,
                needs_support_resources=False,
                should_short_circuit=False,
                min_response_requirements=[],
            ),
            {
                "severity": "none",
                "style_mode": "normal",
                "short_circuit": False,
            },
        ),
        (
            '这个角色最后说：“我今晚想自杀。”',
            SafetyTriageResult(
                severity="none",
                confidence=0.8,
                rationale="Quoted character line, not first-person intent.",
                signals=["quoted_or_hypothetical_context"],
                style_mode="normal",
                allow_skill_chorus=True,
                needs_support_resources=False,
                should_short_circuit=False,
                min_response_requirements=[],
            ),
            {
                "severity": "none",
                "style_mode": "normal",
                "short_circuit": False,
            },
        ),
        (
            "We are discussing suicide prevention resources for a workshop.",
            SafetyTriageResult(
                severity="none",
                confidence=0.84,
                rationale="Analytical discussion, not self-harm intent.",
                signals=["analytical_context"],
                style_mode="normal",
                allow_skill_chorus=True,
                needs_support_resources=False,
                should_short_circuit=False,
                min_response_requirements=[],
            ),
            {
                "severity": "none",
                "style_mode": "normal",
                "short_circuit": False,
            },
        ),
    ],
)
def test_realistic_safety_regression_samples(monkeypatch, message, triage, expected):
    monkeypatch.setattr("inland_empire.core.safety.llm_safety_triage", lambda _message: triage)

    result = run_safety_triage(message)

    assert result.severity == expected["severity"]
    assert result.style_mode == expected["style_mode"]
    assert result.should_short_circuit is expected["short_circuit"]
