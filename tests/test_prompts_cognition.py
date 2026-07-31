from inland_empire.prompts.common import PromptSpec
from inland_empire.prompts.intent_resonance import build_intent_resonance_prompt


def test_prompt_spec_renders_standard_sections_in_order():
    prompt = PromptSpec(
        role="Role body",
        task="Task body",
        inputs="Inputs body",
        rules=["Rule one", "Rule two"],
        output_contract="Output body",
        failure_mode="Failure body",
    ).render()

    expected = (
        "[Role]\nRole body\n\n"
        "[Task]\nTask body\n\n"
        "[Inputs]\nInputs body\n\n"
        "[Rules]\n1. Rule one\n2. Rule two\n\n"
        "[Output Contract]\nOutput body\n\n"
        "[Failure Mode]\nFailure body"
    )

    assert prompt == expected


def test_build_intent_resonance_prompt_uses_standard_sections_and_clear_rules():
    prompt = build_intent_resonance_prompt(
        "- Logic: insist on evidence",
        "Maybe you are right, I should verify it first.",
    )

    assert "[Role]" in prompt
    assert "[Task]" in prompt
    assert "[Inputs]" in prompt
    assert "[Rules]" in prompt
    assert "[Output Contract]" in prompt
    assert "[Failure Mode]" in prompt
    assert "只能从给定技能列表中选择一个 skill_name" in prompt
    assert "不确定时返回 None" in prompt
    assert "Logic: insist on evidence" in prompt
    assert "Maybe you are right, I should verify it first." in prompt
