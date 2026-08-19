"""Typed memory-write decisions applied after model-assisted extraction."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

PolicyAction = Literal["commit", "pending_review", "store_transient", "discard"]


@dataclass(frozen=True)
class MemoryPolicyDecision:
    action: PolicyAction
    reason: str


def decide_memory_candidate(candidate: dict[str, Any]) -> MemoryPolicyDecision:
    """Apply deterministic gates to constrained extraction labels."""
    subject = str(candidate.get("subject_type") or "user")
    durability = str(candidate.get("durability") or "durable")
    risk = str(candidate.get("generalization_risk") or "low")
    sensitivity = str(candidate.get("sensitivity") or "normal")
    kind = str(candidate.get("candidate_kind") or "memory")
    source_type = str(candidate.get("source_type") or "explicit_user_statement")

    if subject != "user":
        return MemoryPolicyDecision("discard", f"subject_not_user:{subject}")
    if sensitivity in {"diagnosis_like", "credential", "secret"}:
        return MemoryPolicyDecision("discard", f"sensitive:{sensitivity}")
    if risk == "high":
        return MemoryPolicyDecision("discard", "high_generalization_risk")
    if durability == "transient":
        return MemoryPolicyDecision("store_transient", "ttl_current_state")
    if kind in {"correction", "boundary"}:
        if candidate.get("slot_key") or candidate.get("target_memory_id"):
            return MemoryPolicyDecision("commit", "explicit_correction_or_boundary")
        return MemoryPolicyDecision("pending_review", "ambiguous_correction_target")
    if source_type == "high_confidence_multi_turn_inference":
        return MemoryPolicyDecision("pending_review", "inference_requires_review")
    if risk == "medium" or durability == "provisional":
        return MemoryPolicyDecision("pending_review", "provisional_or_medium_risk")
    return MemoryPolicyDecision("commit", "supported_explicit_fact")
