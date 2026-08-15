"""
Research resonance node — drives thought progress from relevant experience.

Tracer bullet for docs/product_direction.md §7.1: runtime truth lists
researching thought IDs, the deterministic matcher ranks within those
candidates, and a threshold hit emits a single `advance_thought_research`
effect. Progress/state are persisted only by that atomic effect — this node
never mutates the in-memory psyche.
"""

import logging

from inland_empire.core.state import AgentState
from inland_empire.logic.research_resonance import match_research_resonance
from inland_empire.observability.trace_logging import log_trace, vector_trace_logger
from inland_empire.persistence import runtime_store as database
from inland_empire.runtime.effects import EffectIntent, build_idempotency_key

logger = logging.getLogger("InlandEmpire.Nodes.ResearchResonance")


def research_resonance_node(state: AgentState) -> dict:
    """Match the turn's message against researching thoughts and emit the
    advance effect for the single best hit. Skips strict factual turns (same
    guard as thought activation)."""
    if state.get("needs_background") and state.get("factuality_mode") == "strict":
        logger.info("Strict factual mode active, skipping research resonance.")
        return {}

    user_id = state["user_id"]
    message = state["message"]
    researching_ids = database.list_researching_user_thought_ids(user_id)
    trace_payload = {
        "research_resonance": {
            "researching_user_thought_ids": researching_ids,
            "threshold": "any_trigger_hit",
        }
    }

    if not researching_ids:
        log_trace(
            vector_trace_logger,
            "research_resonance_short_circuit",
            {
                "user_id": user_id,
                "message": message,
                "reason": "no_researching_candidates",
            },
        )
        return {"turn_trace": trace_payload}

    payloads = [
        payload
        for payload in (
            database.get_runtime_thought_payload(thought_id, user_id)
            for thought_id in researching_ids
        )
        if payload
    ]
    matched = match_research_resonance(message, payloads)
    if matched is None:
        trace_payload["research_resonance"]["selected"] = None
        log_trace(
            vector_trace_logger,
            "research_resonance_no_match",
            {
                "user_id": user_id,
                "message": message,
                "candidate_ids": researching_ids,
            },
        )
        return {"turn_trace": trace_payload}

    logger.info(
        "Research resonance matched thought [%s] (score > 0)",
        matched["name"],
    )
    trace_payload["research_resonance"].update(
        {
            "selected_user_thought_id": matched["user_thought_id"],
            "selected_thought_definition_id": matched["thought_definition_id"],
            "selected_name": matched["name"],
        }
    )

    return {
        "turn_trace": trace_payload,
        "thought_research_resonance_event": {
            "user_thought_id": matched["user_thought_id"],
            "thought_definition_id": matched["thought_definition_id"],
            "name": matched["name"],
            "progress_before": matched["progress"],
            "required_progress": matched["required_progress"],
        },
        "effect_intents": [
            EffectIntent(
                kind="advance_thought_research",
                payload={
                    "user_thought_id": matched["user_thought_id"],
                    "thought_name": matched["name"],
                },
                idempotency_key=build_idempotency_key(
                    user_id,
                    state["turn_id"],
                    "advance_thought_research",
                ),
                phase="post_turn",
            )
        ],
    }
