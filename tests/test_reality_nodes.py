from unittest.mock import AsyncMock, patch

import pytest

from inland_empire.core.nodes.reality import background_fetch_node, reality_gate_node


def test_reality_gate_reuses_precomputed_response_analysis():
    state = {
        "message": "现在去伊朗旅游合适吗？",
        "response_mode": "grounded",
        "direct_answer_required": True,
        "disable_lore_context": True,
        "question_signals": ["time_sensitive", "travel_safety"],
        "needs_background": True,
        "background_types": ["travel", "risk"],
        "factuality_mode": "strict",
        "time_sensitivity": "high",
        "recommended_anchor_skills": ["Encyclopedia", "Logic"],
        "suggested_chorus_skills": ["Half Light", "Inland Empire"],
    }

    result = reality_gate_node(state)

    assert result["needs_background"] is True
    assert result["background_types"] == ["travel", "risk"]
    assert result["factuality_mode"] == "strict"
    assert result["time_sensitivity"] == "high"


@pytest.mark.asyncio
async def test_background_fetch_node_builds_background_context_from_curated_sources():
    state = {
        "needs_background": True,
        "background_types": ["travel", "risk"],
        "factuality_mode": "strict",
        "time_sensitivity": "high",
        "message": "现在去伊朗旅游合适吗？",
        "chat_history": [
            {"role": "assistant", "content": "old drama"},
            {"role": "user", "content": "现在去伊朗旅游合适吗？"},
        ],
        "recommended_anchor_skills": ["Encyclopedia"],
        "suggested_chorus_skills": ["Half Light"],
    }

    search_result = {
        "queries": [
            "现在去伊朗旅游合适吗？",
            "伊朗 旅行警告 最新",
            "Iran conflict Reuters latest",
        ],
        "results": [
            {
                "title": "Iran Travel Advisory",
                "url": "https://travel.state.gov/content/travel/en/traveladvisories/traveladvisories/iran-travel-advisory.html",
                "source_tier": "tier1_official",
            },
            {
                "title": "Israel and Iran continue strikes",
                "url": "https://www.reuters.com/world/middle-east/israel-iran-live-2026-03-25/",
                "source_tier": "tier2_news",
            },
        ],
        "all_results": [
            {
                "title": "Iran Travel Advisory",
                "url": "https://travel.state.gov/content/travel/en/traveladvisories/traveladvisories/iran-travel-advisory.html",
                "source_tier": "tier1_official",
            },
            {
                "title": "Iran travel advice",
                "url": "https://www.gov.uk/foreign-travel-advice/iran",
                "source_tier": "tier1_official",
            },
            {
                "title": "Israel and Iran continue strikes",
                "url": "https://www.reuters.com/world/middle-east/israel-iran-live-2026-03-25/",
                "source_tier": "tier2_news",
            },
            {
                "title": "Iran travel notes",
                "url": "https://example-travel-blog.com/iran-trip",
                "source_tier": "tier3_web",
            },
        ],
    }

    structured_result = {
        "background_summary": "当前不建议前往伊朗。区域冲突风险高。",
        "risk_level": "high",
        "factual_claims": ["多国官方建议不要前往", "区域冲突仍在持续"],
        "uncertainties": ["局势快速变化"],
        "recommended_anchor_skills": ["Encyclopedia", "Logic"],
        "suggested_chorus_skills": ["Half Light", "Inland Empire"],
    }

    with (
        patch(
            "inland_empire.core.nodes.reality.asearch_web_queries", new_callable=AsyncMock
        ) as mock_search,
        patch(
            "inland_empire.core.nodes.reality.agenerate_structured", new_callable=AsyncMock
        ) as mock_generate,
    ):
        mock_search.return_value = search_result
        mock_generate.return_value = structured_result

        result = await background_fetch_node(state)

    assert result["background_context"]["risk_level"] == "high"
    assert result["background_context"]["factual_claims"] == [
        "多国官方建议不要前往",
        "区域冲突仍在持续",
    ]
    assert result["background_context"]["sources"][0]["source_tier"] == "tier1_official"
    assert result["background_context"]["sources"][2]["source_tier"] == "tier2_news"
    assert result["recommended_anchor_skills"] == ["Encyclopedia", "Logic"]
    assert result["suggested_chorus_skills"] == ["Half Light", "Inland Empire"]
    search_queries = mock_search.await_args.args[0]
    assert "Iran travel.state.gov travel advisory" in search_queries
    assert "Iran conflict Reuters latest" in search_queries


@pytest.mark.asyncio
async def test_background_fetch_node_normalizes_external_skill_aliases():
    state = {
        "needs_background": True,
        "background_types": ["travel", "risk"],
        "factuality_mode": "strict",
        "time_sensitivity": "high",
        "message": "现在去伊朗旅游合适吗？",
        "chat_history": [{"role": "user", "content": "现在去伊朗旅游合适吗？"}],
        "recommended_anchor_skills": ["Encyclopedia"],
        "suggested_chorus_skills": ["Half Light"],
    }

    with (
        patch(
            "inland_empire.core.nodes.reality.asearch_web_queries", new_callable=AsyncMock
        ) as mock_search,
        patch(
            "inland_empire.core.nodes.reality.agenerate_structured", new_callable=AsyncMock
        ) as mock_generate,
    ):
        mock_search.return_value = {"queries": [], "results": []}
        mock_generate.return_value = {
            "background_summary": "当前不建议前往伊朗。区域冲突风险高。",
            "risk_level": "high",
            "factual_claims": ["多国官方建议不要前往"],
            "uncertainties": ["局势快速变化"],
            "recommended_anchor_skills": [
                "travel_advisory_parser",
                "geopolitical_risk_assessor",
            ],
            "suggested_chorus_skills": [
                "fear_amplifier",
                "adventure_temptation",
                "cultural_curiosity",
            ],
        }

        result = await background_fetch_node(state)

    assert result["recommended_anchor_skills"] == ["Encyclopedia", "Logic"]
    assert result["suggested_chorus_skills"] == [
        "Half Light",
        "Endurance",
        "Inland Empire",
    ]
