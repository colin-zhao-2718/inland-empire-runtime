from inland_empire.core.response_language import (
    response_language,
    response_language_instruction,
)


def test_response_language_defaults_to_chinese():
    state = {"env_context": {"platform": "gui"}}
    assert response_language(state) == "zh"
    assert response_language_instruction(state) == ""


def test_english_response_language_adds_strong_prompt_instruction():
    state = {"env_context": {"platform": "gui", "response_language": "en"}}
    instruction = response_language_instruction(state)
    assert response_language(state) == "en"
    assert "every natural-language output field in English" in instruction
    assert "voice_line" in instruction
