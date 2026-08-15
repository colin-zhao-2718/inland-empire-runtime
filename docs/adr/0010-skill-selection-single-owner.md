# ADR-0010: Skill selection single owner

- Status: accepted
- Date: 2026-08-16
- Decision log: docs/product_direction.md §10 (2026-08-16 row)

## Context

The background-type → preferred-skill mapping existed in two places with divergent defaults, so different consumers picked different voices for the same background. The mapping needs one owner.

## Decision

- `logic/skills_router.py` owns the background-type → preferred-skill mapping (`background_anchor_skills` / `background_chorus_skills`, `DEFAULT_POLYPHONY`).
- The cognition node and response-mode analysis consume it.
- Unified the duplicated copies; the live consumer's values won where they differed.
- `response_mode`'s `preferred_skills` fields are currently write-only with zero consumers.

## Consequences

- One source of truth for background-type → preferred-skill selection.
- `response_mode.preferred_skills` is write-only dead weight until a consumer appears.
