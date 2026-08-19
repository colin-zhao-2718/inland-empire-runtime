import logging
import re
import time
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from typing import Literal

from pydantic import BaseModel, Field

from inland_empire.errors import MEMORY_PIPELINE_FAILED
from inland_empire.llm.structured import extract_structured
from inland_empire.persistence import runtime_store as database
from inland_empire.prompts.fact_memory import FACT_MEMORY_EXTRACTION_PROMPT

logger = logging.getLogger(__name__)

NORMAL_SUMMARY_TRIGGER_USER_TURNS = 3
IDLE_FLUSH_THRESHOLD_HOURS = 24
SUPPORTED_SLOT_KEYS = {"nickname", "occupation", "location"}
SUPPORTED_ENTRY_TOPICS = {"preference", "life_context", "interaction_preference"}
SUPPORTED_CURRENT_STATE_TOPICS = {"emotional_state", "active_concern", "boundary"}
SOURCE_EXPLICIT = "explicit_user_statement"
SOURCE_INFERRED = "high_confidence_multi_turn_inference"


class ExtractedMemory(BaseModel):
    memory_class: Literal["slot", "entry", "current_state"] | None = None
    slot_key: Literal["nickname", "occupation", "location"] | None = None
    topic: Literal[
        "identity",
        "preference",
        "life_context",
        "interaction_preference",
        "emotional_state",
        "active_concern",
        "boundary",
    ] | None = None
    value_text: str
    detail_text: str = ""
    normalized_value: str = ""
    source_type: Literal[
        "explicit_user_statement",
        "high_confidence_multi_turn_inference",
    ] = SOURCE_EXPLICIT
    confidence: float = Field(default=0.92, ge=0.0, le=1.0)
    evidence_message_ids: list[int] = Field(default_factory=list)
    candidate_kind: Literal["memory", "correction", "boundary"] = "memory"
    durability: Literal["transient", "provisional", "durable"] = "durable"
    subject_type: Literal["user", "third_party", "quoted_content", "unknown"] = "user"
    sensitivity: Literal["normal", "diagnosis_like", "credential", "secret"] = "normal"
    generalization_risk: Literal["low", "medium", "high"] = "low"
    proposed_action: Literal["add", "reaffirm", "supersede", "retract"] = "add"
    scope: Literal["turn", "conversation", "day", "week"] | None = None
    promotable_to_durable: bool = False


class ExtractedMemoryBatch(BaseModel):
    memories: list[ExtractedMemory] = Field(default_factory=list)


def _normalize_slot_value(slot_key: str, value_text: str) -> str:
    del slot_key
    compact = re.sub(r"\s+", " ", value_text.strip())
    return compact.lower()


def _normalize_entry_value(topic: str, value_text: str) -> str:
    del topic
    compact = re.sub(r"\s+", " ", value_text.strip())
    return compact.lower()


def _format_extraction_input(user_messages: list[dict[str, object]]) -> str:
    lines = []
    for message in user_messages:
        message_id = int(message["id"])
        content = str(message.get("content") or "").strip()
        lines.append(f"[message_id={message_id}] {content}")
    return "\n".join(lines)


def _mode_allows_source_type(
    *, mode: str, memory_class: str, source_type: str
) -> bool:
    if source_type == SOURCE_EXPLICIT:
        return True
    if mode != "normal_summarize":
        return False
    return memory_class == "entry" and source_type == SOURCE_INFERRED


def _extract_memory_candidates_or_raise(
    user_messages: list[dict[str, object]],
    *,
    mode: str,
) -> list[dict[str, object]]:
    if not user_messages:
        return []

    message_by_id = {
        int(message["id"]): str(message.get("content") or "") for message in user_messages
    }
    if mode == "normal_summarize":
        mode_rules = (
            "Extraction mode: normal_summarize. "
            "You may include high_confidence_multi_turn_inference for entry memories only "
            "when the inference is strongly supported across multiple turns. "
            "Never infer slot memories."
        )
    else:
        mode_rules = (
            "Extraction mode: idle_flush. "
            "Return explicit_user_statement only. "
            "Do not include inferred memories."
        )
    payload = extract_structured(
        FACT_MEMORY_EXTRACTION_PROMPT,
        f"\n\n{mode_rules}\n\nUser messages:\n{_format_extraction_input(user_messages)}",
        schema=ExtractedMemoryBatch,
    )
    if not isinstance(payload, dict) or "memories" not in payload:
        raise ValueError("Fact memory extraction returned invalid payload")

    candidates: list[dict[str, object]] = []
    for item in payload.get("memories", []):
        if not isinstance(item, dict):
            continue
        raw_evidence_ids = item.get("evidence_message_ids", [])
        evidence_message_ids = [
            int(message_id)
            for message_id in raw_evidence_ids
            if int(message_id) in message_by_id
        ]
        if not evidence_message_ids:
            continue

        value_text = str(item.get("value_text") or "").strip()
        if not value_text:
            continue

        slot_key = str(item.get("slot_key") or "").strip()
        topic = str(item.get("topic") or "").strip()
        memory_class = str(item.get("memory_class") or "").strip()
        if memory_class not in {"slot", "entry", "current_state"}:
            if slot_key in SUPPORTED_SLOT_KEYS:
                memory_class = "slot"
            elif topic in SUPPORTED_ENTRY_TOPICS:
                memory_class = "entry"
            elif topic in SUPPORTED_CURRENT_STATE_TOPICS:
                memory_class = "current_state"
            else:
                continue

        source_type = str(item.get("source_type") or "explicit_user_statement")
        if not _mode_allows_source_type(
            mode=mode,
            memory_class=memory_class,
            source_type=source_type,
        ):
            continue
        if (
            memory_class == "entry"
            and source_type == SOURCE_INFERRED
            and len(set(evidence_message_ids)) < 2
        ):
            continue

        if memory_class == "slot":
            if slot_key not in SUPPORTED_SLOT_KEYS:
                continue
            topic = "identity"
            normalized_value = str(item.get("normalized_value") or "").strip()
            if not normalized_value:
                normalized_value = _normalize_slot_value(slot_key, value_text)
            detail_text = ""
        elif memory_class == "entry":
            if topic not in SUPPORTED_ENTRY_TOPICS:
                continue
            slot_key = ""
            normalized_value = str(item.get("normalized_value") or "").strip()
            if not normalized_value:
                normalized_value = _normalize_entry_value(topic, value_text)
            detail_text = str(item.get("detail_text") or "").strip()
        else:
            if topic not in SUPPORTED_CURRENT_STATE_TOPICS:
                continue
            slot_key = ""
            normalized_value = str(item.get("normalized_value") or "").strip()
            if not normalized_value:
                normalized_value = _normalize_entry_value(topic, value_text)
            detail_text = str(item.get("detail_text") or "").strip()

        candidates.append(
            {
                "memory_class": memory_class,
                "slot_key": slot_key or None,
                "topic": topic,
                "value_text": value_text,
                "detail_text": detail_text,
                "normalized_value": normalized_value,
                "source_type": source_type,
                "confidence": float(item.get("confidence") or 0.92),
                "evidence_message_ids": evidence_message_ids,
                "evidence_excerpt_by_id": {
                    message_id: message_by_id[message_id][:240]
                    for message_id in evidence_message_ids
                },
                "candidate_kind": str(item.get("candidate_kind") or "memory"),
                "durability": (
                    "transient"
                    if memory_class == "current_state"
                    else str(item.get("durability") or "durable")
                ),
                "subject_type": str(item.get("subject_type") or "user"),
                "sensitivity": str(item.get("sensitivity") or "normal"),
                "generalization_risk": str(
                    item.get("generalization_risk") or "low"
                ),
                "proposed_action": str(item.get("proposed_action") or "add"),
                "scope": str(item.get("scope") or "day"),
                "promotable_to_durable": bool(
                    item.get("promotable_to_durable", False)
                ),
            }
        )

    return sorted(
        candidates,
        key=lambda item: min(item.get("evidence_message_ids") or [0]),
    )


def extract_explicit_slot_memory_candidates(
    user_messages: list[dict[str, object]],
) -> list[dict[str, object]]:
    try:
        return [
            candidate
            for candidate in _extract_memory_candidates_or_raise(
                user_messages,
                mode="idle_flush",
            )
            if candidate["memory_class"] == "slot"
        ]
    except Exception as exc:
        logger.warning("Fact memory extraction failed: %s", exc)
        return []


def extract_explicit_memory_candidates(
    user_messages: list[dict[str, object]],
) -> list[dict[str, object]]:
    try:
        return _extract_memory_candidates_or_raise(
            user_messages,
            mode="idle_flush",
        )
    except Exception as exc:
        logger.warning("Fact memory extraction failed: %s", exc)
        return []


def extract_memory_candidates(
    user_messages: list[dict[str, object]],
    *,
    mode: str,
) -> list[dict[str, object]]:
    try:
        return _extract_memory_candidates_or_raise(user_messages, mode=mode)
    except Exception as exc:
        logger.warning("Fact memory extraction failed: %s", exc)
        return []


@dataclass(frozen=True)
class MemoryPipelineOutcome:
    """Orthogonal result of the best-effort post-persist memory pipeline.

    The pipeline must never break turn persistence, so failure is reported as
    data (this outcome), not as an exception.
    """

    ok: bool
    error_code: str | None = None
    error_type: str | None = None
    duration_ms: float = 0.0
    candidate_counts: dict[str, int] | None = None


def run_post_persist_memory_pipeline(
    user_id: str, user_message_id: int
) -> MemoryPipelineOutcome:
    """Best-effort memory extraction after a persisted user turn.

    Returns a `MemoryPipelineOutcome`; degradation is logged with a stable
    machine code (`MEMORY_PIPELINE_FAILED`) and never raises to the caller.
    """
    started = time.monotonic()
    try:
        now = datetime.now(timezone.utc)
        checkpoint_state = database.upsert_memory_checkpoint_for_user_turn(
            user_id=user_id,
            user_message_id=user_message_id,
            now=now,
        )

        pending_user_turns = int(checkpoint_state["pending_user_turns"])
        previous_last_user_message_at = checkpoint_state["previous_last_user_message_at"]
        last_summarized_message_id = checkpoint_state["last_summarized_message_id"]

        mode: str | None = None
        if pending_user_turns >= NORMAL_SUMMARY_TRIGGER_USER_TURNS:
            mode = "normal_summarize"
        elif previous_last_user_message_at:
            previous_dt = datetime.fromisoformat(str(previous_last_user_message_at))
            if previous_dt.tzinfo is None:
                previous_dt = previous_dt.replace(tzinfo=timezone.utc)
            if now - previous_dt >= timedelta(hours=IDLE_FLUSH_THRESHOLD_HOURS):
                mode = "idle_flush"

        if mode is None:
            return MemoryPipelineOutcome(ok=True)

        unsummarized_messages = database.list_unsummarized_user_messages(
            user_id=user_id,
            last_summarized_message_id=last_summarized_message_id,
        )
        if not unsummarized_messages:
            return MemoryPipelineOutcome(ok=True)

        candidates = _extract_memory_candidates_or_raise(
            unsummarized_messages, mode=mode
        )
        staged = database.stage_memory_candidates(
            user_id=user_id,
            candidates=candidates,
            now=now,
            mode=mode,
        )
        candidate_counts: dict[str, int] = {}
        for outcome in staged:
            status = str(outcome.get("status") or "unknown")
            candidate_counts[status] = candidate_counts.get(status, 0) + 1

        last_message_id = max(int(message["id"]) for message in unsummarized_messages)
        database.mark_memory_window_summarized(
            user_id=user_id,
            last_summarized_message_id=last_message_id,
            now=now,
            mode=mode,
        )
        return MemoryPipelineOutcome(
            ok=True,
            duration_ms=round((time.monotonic() - started) * 1000, 2),
            candidate_counts=candidate_counts,
        )
    except Exception as exc:
        logger.warning(
            "memory pipeline degraded code=%s user_id=%s message_id=%s error=%s",
            MEMORY_PIPELINE_FAILED,
            user_id,
            user_message_id,
            exc,
            exc_info=True,
        )
        return MemoryPipelineOutcome(
            ok=False,
            error_code=MEMORY_PIPELINE_FAILED,
            error_type=type(exc).__name__,
            duration_ms=round((time.monotonic() - started) * 1000, 2),
        )
