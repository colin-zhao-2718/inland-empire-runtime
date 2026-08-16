import logging

from inland_empire.core.psyche_model import Thought, UserPsyche
from inland_empire.core.response_language import response_language
from inland_empire.core.state import AgentState
from inland_empire.memory.vector_store import ChromaMemoryStore
from inland_empire.observability.trace_logging import log_trace, vector_trace_logger
from inland_empire.persistence import runtime_store as database
from inland_empire.runtime.effects import EffectIntent, build_idempotency_key

logger = logging.getLogger(__name__)
THOUGHT_TRIGGER_SCORE_THRESHOLD = 0.3


def thought_activation_node(
    state: AgentState, *, user_psyche: UserPsyche, memory_store: ChromaMemoryStore
) -> dict:
    """
    Identify whether this turn semantically activates an eligible owned thought,
    persist activation bookkeeping, and emit a turn-scoped activation event.
    """
    if state.get("needs_background") and state.get("factuality_mode") == "strict":
        logger.info("Strict factual mode active, skipping thought activation scan.")
        return {}

    user_id = state["user_id"]
    message = state["message"]
    eligible_user_thought_ids = database.list_eligible_user_thought_ids(user_id)
    trace_payload = {
        "thought_activation": {
            "eligible_user_thought_ids": eligible_user_thought_ids,
            "score_threshold": THOUGHT_TRIGGER_SCORE_THRESHOLD,
        }
    }

    if not eligible_user_thought_ids:
        log_trace(
            vector_trace_logger,
            "thought_activation_short_circuit",
            {
                "user_id": user_id,
                "message": message,
                "reason": "no_eligible_candidates",
                "eligible_user_thought_ids": [],
            },
        )
        return {"turn_trace": trace_payload}

    result = memory_store.query_user_thought_triggers(
        message,
        user_id,
        eligible_user_thought_ids,
    )
    if not result or result["score"] < THOUGHT_TRIGGER_SCORE_THRESHOLD:
        trace_payload["thought_activation"]["selected"] = None
        trace_payload["thought_activation"]["result_score"] = (
            result["score"] if result else None
        )
        return {"turn_trace": trace_payload}

    payload = database.get_runtime_thought_payload(result["id"], user_id)
    if not payload:
        log_trace(
            vector_trace_logger,
            "thought_activation_hydration_miss",
            {
                "user_id": user_id,
                "message": message,
                "candidate_user_thought_id": result["id"],
            },
        )
        trace_payload["thought_activation"]["hydration_miss"] = result["id"]
        return {"turn_trace": trace_payload}

    thought_name = payload["name"]
    display_thought_name = (
        payload.get("english_name") or thought_name
        if response_language(state) == "en"
        else thought_name
    )

    logger.info(
        "Thought activation matched %s with score %.3f",
        thought_name,
        result["score"],
    )

    inventory_present = any(
        _same_runtime_thought(thought, payload) for thought in user_psyche.thoughts
    )
    if not inventory_present:
        logger.warning(
            "Activated thought %s was missing from session inventory; emitting a turn-scoped event without inventory mutation.",
            thought_name,
        )

    whisper = (
        f'A subconscious tremor: the thought "{display_thought_name}" begins to circle your mind.'
        if response_language(state) == "en"
        else f"潜意识的震颤：思维“{thought_name}”开始在你脑海中盘旋。"
    )

    return {
        "turn_trace": {
            "thought_activation": {
                **trace_payload["thought_activation"],
                "selected_user_thought_id": payload["user_thought_id"],
                "selected_thought_definition_id": payload["thought_definition_id"],
                "selected_name": payload["name"],
                "result_score": result["score"],
            }
        },
        "thought_activation_event": _build_thought_activation_event(
            payload=payload,
            score=result["score"],
            inventory_present=inventory_present,
            surfaced_as_whisper=True,
        ),
        "effect_intents": [
            EffectIntent(
                kind="record_thought_activation",
                payload={
                    "user_thought_id": payload["user_thought_id"],
                    "thought_name": payload["name"],
                },
                idempotency_key=build_idempotency_key(
                    user_id,
                    state["turn_id"],
                    "record_thought_activation",
                ),
                phase="post_turn",
            )
        ],
        "internal_monologues": [
            {
                "skill_name": "Subconscious",
                "attribute": "Psyche",
                "dice_roll": "[Awakened]",
                "passed": True,
                "content": whisper,
                "original_lore": "",
                "role": "whisper",
                "relation": "echoes",
                "priority": 3,
                "emotional_function": "",
            }
        ],
    }


def _build_thought_activation_event(
    *,
    payload: dict,
    score: float,
    inventory_present: bool,
    surfaced_as_whisper: bool,
) -> dict:
    return {
        "user_thought_id": payload["user_thought_id"],
        "thought_definition_id": payload["thought_definition_id"],
        "name": payload["name"],
        "state": payload["state"],
        "source_type": payload.get("source_type"),
        "semantic_text_version": payload.get("semantic_text_version"),
        "score": score,
        "inventory_present": inventory_present,
        "surfaced_as_whisper": surfaced_as_whisper,
    }


def _same_runtime_thought(existing: Thought, payload: dict) -> bool:
    return any(
        candidate
        for candidate in [
            getattr(existing, "user_thought_id", None)
            == payload.get("user_thought_id"),
            getattr(existing, "thought_definition_id", None)
            == payload.get("thought_definition_id"),
            existing.id == payload.get("user_thought_id"),
            existing.name == payload.get("name"),
        ]
    )
