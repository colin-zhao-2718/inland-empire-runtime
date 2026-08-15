"""Style guardrail coverage across prompt builders (docs/product_direction.md §7.9)."""

from inland_empire.prompts.cognition import (
    build_failed_freeform_skill_prompt,
    build_freeform_persona_prompt,
    build_grounded_skill_system_prompt,
)
from inland_empire.prompts.narrative import (
    build_freeform_synthesis_prompt,
    build_grounded_rewrite_prompt,
    build_grounded_synthesis_prompt,
)


def _assert_guardrail(prompt: str) -> None:
    assert "尖锐但绝不羞辱" in prompt
    assert "禁止羞辱用户人格" in prompt or "禁止羞辱用户" in prompt


def test_freeform_persona_prompt_has_guardrail():
    prompt = build_freeform_persona_prompt(
        original_lore="",
        skill_system_prompt="你是 Logic。",
        memory_context_block="- none",
    )
    _assert_guardrail(prompt)


def test_failed_freeform_skill_prompt_has_guardrail():
    prompt = build_failed_freeform_skill_prompt(
        "Logic",
        "你是 Logic。",
        "- none",
        "",
    )
    _assert_guardrail(prompt)


def test_grounded_skill_system_prompt_has_guardrail():
    prompt = build_grounded_skill_system_prompt(
        skill_name="Logic",
        role="anchor",
        role_prompt="role",
        background_summary="bg",
        risk_level="low",
        facts_block="- fact",
        uncertainty_block="- none",
        memory_context_block="- none",
    )
    _assert_guardrail(prompt)


def test_freeform_synthesis_prompt_has_guardrail():
    _assert_guardrail(build_freeform_synthesis_prompt("[Logic]: x", "- none"))


def test_grounded_synthesis_prompt_has_guardrail():
    prompt = build_grounded_synthesis_prompt(
        background_summary="bg",
        risk_level="low",
        factual_claims="- fact",
        uncertainties="- none",
        compose_plan={},
        anchor_block="[none]",
        chorus_block="[none]",
        memory_context_block="- none",
    )
    _assert_guardrail(prompt)



def test_grounded_rewrite_prompt_has_guardrail():
    prompt = build_grounded_rewrite_prompt(
        compose_plan={},
        background_summary="bg",
        memory_context_block="- none",
        draft="draft",
    )
    _assert_guardrail(prompt)
