import json

from inland_empire.adapters.http_common import (
    _content_with_image_description,
    _vision_payload,
)
from inland_empire.agent import ObservationResult
from inland_empire.cli import _print_result
from inland_empire.runtime.effects import EffectIntent


def test_content_with_image_description_prepends_visual_context():
    content = "检定成功，允许毕业。"
    description = "图中有毕业照和游戏检定成功的文字。"

    result = _content_with_image_description(content, description)

    assert result == "[附图中显示：图中有毕业照和游戏检定成功的文字。] 检定成功，允许毕业。"


def test_content_with_image_description_noops_without_description():
    assert _content_with_image_description("只有文字", "") == "只有文字"


def test_vision_payload_uses_openai_compatible_shape(monkeypatch):
    monkeypatch.setattr(
        "inland_empire.adapters.http_common.llm_provider.provider_protocol",
        lambda: "openai",
    )

    payload = _vision_payload(
        model="vision-model",
        prompt="描述图片",
        image_data="data:image/png;base64,abc123",
        max_tokens=400,
    )

    assert payload["model"] == "vision-model"
    assert payload["max_tokens"] == 400
    assert payload["messages"][0]["content"][1] == {
        "type": "image_url",
        "image_url": {"url": "data:image/png;base64,abc123"},
    }


def test_json_output_includes_trace_and_effect_summary(capsys):
    result = ObservationResult(
        content="test",
        safety={"triggered": False},
        thought_activation=None,
        response_mode="grounded",
        needs_background=True,
        background_context={},
        active_skills=[],
        resonated_skill=None,
        monologues=[],
        response="answer",
        detected_entities=[],
        evolution_thought_id=None,
        compose_plan={},
        turn_trace={"mode": "investigative", "evidence_count": 2},
        effects=[
            EffectIntent(
                kind="record_thought_activation",
                payload={"private": "not-for-json"},
                idempotency_key="u:t:record_thought_activation",
            )
        ],
    )

    _print_result(result, json_output=True)
    payload = json.loads(capsys.readouterr().out)

    assert payload["turn_trace"]["mode"] == "investigative"
    assert payload["effects"][0]["kind"] == "record_thought_activation"
    assert "payload" not in payload["effects"][0]


def test_readable_trace_can_be_appended_to_normal_output(capsys):
    result = ObservationResult(
        content="test",
        safety={"triggered": False},
        thought_activation=None,
        response_mode="grounded",
        needs_background=True,
        background_context={},
        active_skills=[],
        resonated_skill=None,
        monologues=[],
        response="answer",
        detected_entities=[],
        evolution_thought_id=None,
        compose_plan={},
        turn_trace={
            "mode": "investigative",
            "evidence_count": 2,
            "budget": {"steps_used": 1, "max_steps": 3, "replans_used": 0, "max_replans": 1},
        },
        effects=[],
    )

    _print_result(result, show_trace=True)
    output = capsys.readouterr().out

    assert "answer" in output
    assert "━━━ Agent Trace ━━━" in output
    assert "Evidence   2 items" in output
