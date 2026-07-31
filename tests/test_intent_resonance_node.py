from unittest.mock import AsyncMock, patch

import pytest

from inland_empire.core.nodes.intent_resonance import intent_resonance_node


@pytest.mark.asyncio
async def test_perfect_resonance():
    state = {
        "message": "给我来杯最烈的！",
        "last_turn_intents": [
            {"skill": "Electrochemistry", "intent": "引导宿主去要杯酒"},
            {"skill": "Logic", "intent": "分析现场痕迹"},
        ],
    }

    with patch(
        "inland_empire.core.nodes.intent_resonance.aextract_structured", new_callable=AsyncMock
    ) as mock_extract:
        mock_extract.return_value = {"skill_name": "Electrochemistry"}

        result = await intent_resonance_node(state)

        assert result["resonated_skill"] == "Electrochemistry"
        assert result["forced_volition"] is False
        mock_extract.assert_called_once()


@pytest.mark.asyncio
async def test_volition_fallback():
    state = {
        "message": "算了，我还是回去睡觉吧。",
        "last_turn_intents": [{"skill": "Half Light", "intent": "恐吓那个嫌疑人"}],
    }

    with patch(
        "inland_empire.core.nodes.intent_resonance.aextract_structured", new_callable=AsyncMock
    ) as mock_extract:
        mock_extract.return_value = {"skill_name": "None"}

        result = await intent_resonance_node(state)

        assert result["resonated_skill"] is None
        assert result["forced_volition"] is True


@pytest.mark.asyncio
async def test_empty_intents_guard():
    state = {"message": "你好", "last_turn_intents": []}

    with patch(
        "inland_empire.core.nodes.intent_resonance.aextract_structured", new_callable=AsyncMock
    ) as mock_extract:
        result = await intent_resonance_node(state)

        assert result["resonated_skill"] is None
        assert result["forced_volition"] is False
        mock_extract.assert_not_called()


@pytest.mark.asyncio
async def test_grounded_mode_skips_resonance():
    state = {
        "message": "现在去伊朗旅游合适吗？",
        "last_turn_intents": [{"skill": "Logic", "intent": "..."}],
        "response_mode": "grounded",
        "needs_background": True,
    }

    with patch(
        "inland_empire.core.nodes.intent_resonance.aextract_structured", new_callable=AsyncMock
    ) as mock_extract:
        result = await intent_resonance_node(state)

    assert result["resonated_skill"] is None
    assert result["forced_volition"] is False
    mock_extract.assert_not_called()


@pytest.mark.asyncio
async def test_invalid_skill_name_response():
    state = {
        "message": "不相关的回答",
        "last_turn_intents": [{"skill": "Logic", "intent": "..."}],
    }

    with patch(
        "inland_empire.core.nodes.intent_resonance.aextract_structured", new_callable=AsyncMock
    ) as mock_extract:
        mock_extract.return_value = {"skill_name": "Inland Empire"}

        result = await intent_resonance_node(state)

        assert result["resonated_skill"] is None
        assert result["forced_volition"] is True
