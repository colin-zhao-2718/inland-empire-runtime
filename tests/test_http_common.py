import asyncio
from types import SimpleNamespace

from inland_empire.adapters.http_common import (
    censor_text,
    observe_for_adapter,
    voices_payload,
)


def test_censor_text_replaces_banned_words():
    assert censor_text("你他妈傻逼") == "你******"
    assert censor_text("clean text") == "clean text"


def test_voices_payload_shapes_censors_and_skips_empty():
    result = SimpleNamespace(
        monologues=[
            {
                "skill_name": "Logic",
                "voice_line": "他妈你好",
                "dice_roll": "2d6",
                "passed": True,
            },
            {
                "skill_name": "Volition",
                "voice_line": "   ",
                "dice_roll": "",
                "passed": False,
            },
            {"skill_name": "Empathy", "content": "hi there", "passed": False},
        ]
    )

    voices = voices_payload(result, censor=censor_text)

    assert voices == [
        {
            "skill": "Logic",
            "skill_display_name": "逻辑思维",
            "dice": "2d6",
            "passed": True,
            "voice_line": "***你好",
        },
        {
            "skill": "Empathy",
            "skill_display_name": "通情达理",
            "dice": "",
            "passed": False,
            "voice_line": "hi there",
        },
    ]


def test_voices_payload_honors_noop_censor():
    result = SimpleNamespace(
        monologues=[{"skill_name": "Logic", "voice_line": "他妈你好"}]
    )

    voices = voices_payload(result, censor=lambda text: text)

    assert voices[0]["voice_line"] == "他妈你好"


def test_voices_payload_keeps_more_than_three_voices_for_legacy_adapter():
    result = SimpleNamespace(
        monologues=[
            {"skill_name": name, "voice_line": f"{name}回应"}
            for name in ("Logic", "Inland Empire", "Shivers", "Empathy")
        ]
    )

    voices = voices_payload(result, censor=lambda text: text)

    assert [voice["skill"] for voice in voices] == [
        "Logic",
        "Inland Empire",
        "Shivers",
        "Empathy",
    ]


def test_observe_for_adapter_delegates_with_platform_and_save_policy():
    calls: list[tuple] = []

    class FakeRuntime:
        async def observe(self, persona_name, content, *, save_policy, source):
            calls.append((persona_name, content, save_policy, source))
            return "result"

    async def run():
        return await observe_for_adapter(
            FakeRuntime(),
            "p",
            "hello",
            platform="xiaoheihe",
            save_policy="ephemeral",
        )

    result, image_description = asyncio.run(run())

    assert result == "result"
    assert image_description == ""
    assert calls == [("p", "hello", "ephemeral", {"platform": "xiaoheihe"})]
