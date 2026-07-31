from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from inland_empire.persistence import runtime_store as database

FRESHNESS_MULTIPLIERS: dict[str, float] = {
    "fresh": 1.0,
    "aging": 0.85,
    "stale": 0.65,
}


def _parse_iso_datetime(value: object) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        parsed = value
    else:
        normalized = str(value).replace("Z", "+00:00")
        try:
            parsed = datetime.fromisoformat(normalized)
        except ValueError:
            return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=timezone.utc)
    return parsed.astimezone(timezone.utc)


def _freshness_multiplier(freshness_state: object) -> float:
    return FRESHNESS_MULTIPLIERS.get(str(freshness_state or ""), 1.0)


def _derived_freshness_state(
    *,
    now: datetime,
    last_reaffirmed_at: object,
    fallback: object,
) -> str:
    reaffirmed_at = _parse_iso_datetime(last_reaffirmed_at)
    if reaffirmed_at is None:
        return str(fallback or "")

    delta_days = max((now - reaffirmed_at).days, 0)
    if delta_days <= 30:
        return "fresh"
    if delta_days <= 90:
        return "aging"
    return "stale"


def _effective_confidence(confidence: object, freshness_state: object) -> float:
    return round(float(confidence or 0.0) * _freshness_multiplier(freshness_state), 3)


def _days_ago_phrase(now: datetime, last_reaffirmed_at: datetime | None) -> str | None:
    if last_reaffirmed_at is None:
        return None
    delta_days = max((now - last_reaffirmed_at).days, 0)
    if delta_days == 1:
        return "1 day ago"
    return f"{delta_days} days ago"


def _freshness_note(
    *,
    source_type: object,
    freshness_state: object,
    now: datetime,
    last_reaffirmed_at: object,
) -> str:
    source = str(source_type or "")
    freshness = str(freshness_state or "")
    days_ago = _days_ago_phrase(now, _parse_iso_datetime(last_reaffirmed_at))

    if source == "explicit_user_statement":
        if freshness == "fresh" or not days_ago:
            return "Explicitly stated by the user and reaffirmed recently."
        return f"Explicitly stated by the user {days_ago}; recency may be fading."

    if source == "high_confidence_multi_turn_inference":
        if freshness == "fresh" or not days_ago:
            return "Derived from repeated recent turns."
        return f"Derived from repeated turns {days_ago}."

    if days_ago:
        return f"Observed {days_ago} ago."
    return "Observed recently."


def _is_current_row(row: dict[str, object]) -> bool:
    return str(row.get("status") or "") == "current"


def _render_profile_slot(row: dict[str, object], *, now: datetime) -> dict[str, Any]:
    freshness_state = _derived_freshness_state(
        now=now,
        last_reaffirmed_at=row.get("last_reaffirmed_at"),
        fallback=row.get("freshness_state"),
    )
    return {
        "memory_id": row.get("memory_id"),
        "slot_key": row.get("slot_key"),
        "value": row.get("value_text") or "",
        "value_text": row.get("value_text") or "",
        "topic": row.get("topic") or "",
        "source_type": row.get("source_type") or "",
        "freshness_state": freshness_state,
        "effective_confidence": _effective_confidence(
            row.get("confidence"),
            freshness_state,
        ),
        "note": _freshness_note(
            source_type=row.get("source_type"),
            freshness_state=freshness_state,
            now=now,
            last_reaffirmed_at=row.get("last_reaffirmed_at"),
        ),
        "last_reaffirmed_at": row.get("last_reaffirmed_at"),
        "status": row.get("status") or "",
    }


def _render_memory_entry(row: dict[str, object], *, now: datetime) -> dict[str, Any]:
    freshness_state = _derived_freshness_state(
        now=now,
        last_reaffirmed_at=row.get("last_reaffirmed_at"),
        fallback=row.get("freshness_state"),
    )
    return {
        "memory_id": row.get("memory_id"),
        "topic": row.get("topic") or "",
        "summary": row.get("value_text") or "",
        "detail": row.get("detail_text") or "",
        "value_text": row.get("value_text") or "",
        "detail_text": row.get("detail_text") or "",
        "source_type": row.get("source_type") or "",
        "freshness_state": freshness_state,
        "effective_confidence": _effective_confidence(
            row.get("confidence"),
            freshness_state,
        ),
        "note": _freshness_note(
            source_type=row.get("source_type"),
            freshness_state=freshness_state,
            now=now,
            last_reaffirmed_at=row.get("last_reaffirmed_at"),
        ),
        "last_reaffirmed_at": row.get("last_reaffirmed_at"),
        "status": row.get("status") or "",
    }


def build_user_memory_context(
    user_id: str,
    *,
    now: datetime,
    mode: str,
) -> dict[str, object]:
    slot_rows = [
        row
        for row in database.list_current_slot_memories(user_id)
        if isinstance(row, dict) and _is_current_row(row)
    ]
    entry_rows = [
        row
        for row in database.list_current_entry_memories(user_id)
        if isinstance(row, dict) and _is_current_row(row)
    ]

    return {
        "mode": mode,
        "profile_slots": [_render_profile_slot(row, now=now) for row in slot_rows],
        "memory_entries": [_render_memory_entry(row, now=now) for row in entry_rows],
    }
