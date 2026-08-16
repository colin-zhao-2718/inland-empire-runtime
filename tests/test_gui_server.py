"""End-to-end tests for the local GUI adapter (docs §3 reference experience).

Spins the stdlib server on an ephemeral port and exercises the three JSON
endpoints plus the static page, with the LLM graph nodes stubbed and an
isolated SQLite database.
"""

import threading
from unittest.mock import AsyncMock, MagicMock, patch

import httpx
import pytest

from inland_empire.agent import ObservationResult
from inland_empire.gui.server import build_observe_payload
from inland_empire.persistence import runtime_store as database
from inland_empire.runtime.agent_runtime import AgentRuntime
from tests.path_helpers import build_runtime_test_paths

MATCH_MESSAGE = "灯塔在夜航中亮起，海雾散开了"
MATCH_TRIGGERS = ["灯塔", "夜航", "海雾"]


@pytest.fixture
def isolated_db(tmp_path, monkeypatch):
    db_path = build_runtime_test_paths(tmp_path, db_name="test_gui.db").runtime_db
    monkeypatch.setattr(
        "inland_empire.persistence.sqlite.connection.DB_PATH", str(db_path)
    )
    database.init_db()
    return database


@pytest.fixture
def silent_graph_nodes():
    async def _noop_background(state):
        return {
            "background_context": {
                "summary": "",
                "risk_level": "none",
                "factual_claims": [],
                "uncertainties": [],
                "sources": [],
            }
        }

    async def _noop_routing(state, *, user_psyche=None):
        return {"active_skills": [], "anchor_skills": [], "chorus_skills": []}

    async def _noop_execute(state, *, user_psyche=None):
        return {"internal_monologues": [], "skill_outputs": []}

    async def _noop_synthesis(state, *, user_psyche=None):
        return {"response": "ok"}

    patches = [
        patch(
            "inland_empire.core.graph.safety_check_node",
            MagicMock(return_value={}),
        ),
        patch(
            "inland_empire.core.graph.background_fetch_node",
            AsyncMock(side_effect=_noop_background),
        ),
        patch(
            "inland_empire.core.graph.intent_resonance_node",
            AsyncMock(return_value={}),
        ),
        patch(
            "inland_empire.core.graph.route_skills_node",
            AsyncMock(side_effect=_noop_routing),
        ),
        patch(
            "inland_empire.core.graph.execute_skills_node",
            AsyncMock(side_effect=_noop_execute),
        ),
        patch(
            "inland_empire.core.graph.synthesis_node",
            AsyncMock(side_effect=_noop_synthesis),
        ),
    ]
    for p in patches:
        p.start()
    yield
    for p in patches:
        p.stop()


@pytest.fixture
def gui_base_url(isolated_db, silent_graph_nodes):
    from inland_empire.gui.server import GuiHandler, make_gui_server

    mock_store = MagicMock()
    mock_store.query_user_thought_triggers.return_value = None
    mock_store.sync_user_thought_triggers.return_value = None

    with patch(
        "inland_empire.managers.agent_manager.create_memory_store",
        return_value=mock_store,
    ):
        from inland_empire.managers.agent_manager import AgentManager

        manager = AgentManager()
    server = make_gui_server(0)
    GuiHandler.runtime = AgentRuntime(agent_manager=manager)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_address[1]}"
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def _make_observation(monologues: list[dict]) -> ObservationResult:
    return ObservationResult(
        content="test",
        safety={
            "triggered": False,
            "severity": "none",
            "style_mode": "normal",
            "confidence": 0.0,
            "rationale": "",
            "signals": [],
        },
        thought_activation=None,
        response_mode="dramatic",
        needs_background=False,
        background_context={},
        active_skills=[],
        resonated_skill=None,
        monologues=monologues,
        response="synthesis",
        detected_entities=[],
        evolution_thought_id=None,
        compose_plan={},
        turn_trace={},
    )


def test_build_observe_payload_caps_primary_voices_and_summarises_extras():
    result = _make_observation(
        [
            {
                "skill_name": "Logic",
                "attribute": "Intellect",
                "dice_roll": "2d6+4=12",
                "passed": True,
                "voice_line": "先把最确定的一点说出来。",
                "role": "chorus",
                "relation": "supports",
                "priority": 1,
                "intent": "保持秩序",
                "confidence": 0.9,
            },
            {
                "skill_name": "Inland Empire",
                "attribute": "Psyche",
                "dice_roll": "2d6+5=11",
                "passed": True,
                "voice_line": "梦还在门后轻轻敲门。",
                "role": "chorus",
                "relation": "echoes",
                "priority": 2,
                "intent": "制造画面",
                "confidence": 0.8,
            },
            {
                "skill_name": "Half Light",
                "attribute": "Physique",
                "dice_roll": "2d6+2=8",
                "passed": False,
                "voice_line": "别背对着那扇门。",
                "role": "chorus",
                "relation": "contrasts",
                "priority": 3,
                "intent": "制造警觉",
                "confidence": 0.7,
            },
            {
                "skill_name": "Empathy",
                "attribute": "Psyche",
                "dice_roll": "2d6+3=9",
                "passed": True,
                "voice_line": "这句话背后还有没被看见的代价。",
                "role": "chorus",
                "relation": "echoes",
                "priority": 4,
                "intent": "看见代价",
                "confidence": 0.6,
            },
        ]
    )

    payload = build_observe_payload(result)

    assert len(payload["monologues"]) == 3
    assert payload["monologues"][0]["skill_name"] == "Logic"
    assert payload["monologues"][0]["relation"] == "supports"
    assert payload["monologues"][0]["priority"] == 1
    assert payload["monologues"][0]["is_primary"] is True
    assert payload["monologues"][0]["intent"] == "保持秩序"
    assert len(payload["voice_summaries"]) == 1
    assert payload["voice_summaries"][0]["skill_name"] == "Empathy"
    assert "voice_line" not in payload["voice_summaries"][0]


def _seed_resonating_persona(db, name: str = "gui_persona") -> tuple[str, str]:
    user_id = db.create_user(name, "hash")
    db.upsert_thought_definition(
        thought_definition_id="tdf_gui_lighthouse",
        source_type="game_seeded",
        creator_user_id=None,
        name="灯塔守望",
        english_name="Lighthouse",
        problem="夜航的船总在雾里看见一座灯塔。",
        resolution="灯塔是用来提醒你有人等你返航的。",
        research_modifiers={},
        resolution_modifiers={},
        event_buffs={},
        narrative_override=None,
        required_progress=5,
        trigger_semantics=MATCH_TRIGGERS,
        semantic_text_version="v_test",
        image_prompt="",
        image_url=None,
    )
    uth = db.create_user_thought(
        user_id=user_id,
        thought_definition_id="tdf_gui_lighthouse",
        state="researching",
        progress=4,
    )
    return user_id, uth


# ---------------------------------------------------------------------------
# Static page + status
# ---------------------------------------------------------------------------


class TestPageAndStatus:
    def test_index_page_serves(self, gui_base_url):
        resp = httpx.get(gui_base_url + "/")
        assert resp.status_code == 200
        assert "text/html" in resp.headers["content-type"]
        assert "思维阁" in resp.text
        assert "交给声音们" in resp.text
        assert "🦞" not in resp.text
        assert "attribute-intellect" in resp.text
        assert 'id="langEn"' in resp.text
        assert "dice-tooltip" in resp.text

    def test_status_unknown_persona(self, gui_base_url):
        resp = httpx.get(gui_base_url + "/status?persona=nobody")
        data = resp.json()
        assert data["ok"] is True
        assert data["exists"] is False

    def test_status_reports_thought_cabinet(self, gui_base_url, isolated_db):
        _seed_resonating_persona(isolated_db)
        resp = httpx.get(gui_base_url + "/status?persona=gui_persona")
        data = resp.json()
        assert data["exists"] is True
        assert len(data["thoughts"]) == 1
        thought = data["thoughts"][0]
        assert thought["name"] == "灯塔守望"
        assert thought["state"] == "researching"
        assert thought["progress"] == 4
        assert thought["required_progress"] == 5
        assert thought["problem"]
        assert thought["resolution"]

    def test_status_reports_canonical_skill_attribute(self, gui_base_url, isolated_db):
        user_id = isolated_db.create_user("gui_skills", "hash")
        isolated_db.upsert_user_skill_stats(
            user_id=user_id,
            skill_name="Inland Empire",
            activated_count=2,
        )

        data = httpx.get(gui_base_url + "/status?persona=gui_skills").json()

        assert data["skill_stats"]["Inland Empire"]["attribute"] == "Psyche"
        assert len(data["skills"]) == 24
        inland_empire = next(
            skill for skill in data["skills"] if skill["name"] == "Inland Empire"
        )
        assert inland_empire["display_name"] == "内陆帝国"
        assert inland_empire["attribute"] == "Psyche"
        assert inland_empire["description"]
        assert inland_empire["lore_description"]


# ---------------------------------------------------------------------------
# /observe
# ---------------------------------------------------------------------------


class TestObserve:
    def test_observe_save_advances_and_returns_contract(
        self, gui_base_url, isolated_db
    ):
        _seed_resonating_persona(isolated_db)
        resp = httpx.post(
            gui_base_url + "/observe",
            json={"content": MATCH_MESSAGE, "persona": "gui_persona", "save": True},
            timeout=60,
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["ok"] is True
        assert data["response"] == "ok"
        assert isinstance(data["monologues"], list)
        assert data["thought_research_resonance_event"]["name"] == "灯塔守望"
        assert "psyche_snapshot" in data

        # the atomic effect advanced the thought (4/5 -> internalized)
        payloads = isolated_db.list_user_runtime_thought_payloads(
            isolated_db.get_user_by_username("gui_persona")["id"]
        )
        assert payloads[0]["state"] == "internalized"
        assert payloads[0]["progress"] == 5
        # pending event surfaced into the result
        assert (
            len(data["internalization_events"]) == 0
        )  # created this turn, surfaces next turn
        assert (
            len(
                isolated_db.list_pending_internalization_events(
                    isolated_db.get_user_by_username("gui_persona")["id"]
                )
            )
            == 1
        )

    def test_observe_ephemeral_leaves_storage_untouched(
        self, gui_base_url, isolated_db
    ):
        user_id, uth = _seed_resonating_persona(isolated_db)
        resp = httpx.post(
            gui_base_url + "/observe",
            json={"content": MATCH_MESSAGE, "persona": "gui_persona", "save": False},
            timeout=60,
        )
        assert resp.status_code == 200
        payload = isolated_db.get_runtime_thought_payload(uth, user_id)
        assert payload["progress"] == 4  # unchanged
        assert payload["state"] == "researching"

    def test_observe_unknown_persona_errors(self, gui_base_url):
        resp = httpx.post(
            gui_base_url + "/observe",
            json={"content": "hi", "persona": "nobody", "save": True},
        )
        assert resp.status_code == 404
        assert resp.json()["ok"] is False
        assert "不存在" in resp.json()["error"]

    def test_observe_requires_content(self, gui_base_url):
        resp = httpx.post(gui_base_url + "/observe", json={"content": "  "})
        assert resp.status_code == 400


# ---------------------------------------------------------------------------
# /demo
# ---------------------------------------------------------------------------


class TestDemo:
    def test_demo_seeds_persona(self, gui_base_url):
        resp = httpx.post(gui_base_url + "/demo")
        assert resp.status_code == 200
        assert resp.json()["ok"] is True

        status = httpx.get(gui_base_url + "/status?persona=demo").json()
        assert status["exists"] is True
        states = {t["state"] for t in status["thoughts"]}
        assert states == {"discovered", "researching", "internalized"}
        # demo persona carries real skill stats
        assert status["skill_stats"]

    def test_demo_is_idempotent(self, gui_base_url):
        assert httpx.post(gui_base_url + "/demo").json()["ok"] is True
        assert httpx.post(gui_base_url + "/demo").json()["ok"] is True


# ---------------------------------------------------------------------------
# Thought artwork serving
# ---------------------------------------------------------------------------


class TestThoughtImages:
    def test_serves_tracked_thought_image(self, gui_base_url):
        # a real game thought image shipped in data/source_data/images
        resp = httpx.get(gui_base_url + "/images/thought_aces_high.png")
        assert resp.status_code == 200
        assert resp.headers["content-type"] == "image/png"
        assert len(resp.content) > 1000

    def test_rejects_traversal(self, gui_base_url):
        resp = httpx.get(gui_base_url + "/images/..%2F..%2F.env")
        assert resp.status_code == 404
        resp = httpx.get(gui_base_url + "/images/../README.md")
        assert resp.status_code == 404

    def test_status_includes_image_url(self, gui_base_url, isolated_db):
        user_id, uth = _seed_resonating_persona(isolated_db)
        # game-seeded definitions are seeded with the /images/... convention;
        # our test definition has no image, so verify the field is present.
        status = httpx.get(gui_base_url + "/status?persona=gui_persona").json()
        assert status["thoughts"][0]["image_url"] == ""
        # a real seeded definition carries the artwork path
        isolated_db.upsert_thought_definition(
            thought_definition_id="tdf_gui_art",
            source_type="game_seeded",
            creator_user_id=None,
            name="有图思维",
            english_name="Artful",
            problem="p",
            resolution="r",
            research_modifiers={},
            resolution_modifiers={},
            event_buffs={},
            narrative_override=None,
            required_progress=10,
            trigger_semantics=["图画"],
            semantic_text_version="v_test",
            image_prompt="",
            image_url="/images/thought_aces_high.png",
        )
        isolated_db.create_user_thought(
            user_id=user_id,
            thought_definition_id="tdf_gui_art",
            state="discovered",
            progress=0,
        )
        status = httpx.get(gui_base_url + "/status?persona=gui_persona").json()
        urls = {t["name"]: t["image_url"] for t in status["thoughts"]}
        assert urls["有图思维"] == "/images/thought_aces_high.png"
