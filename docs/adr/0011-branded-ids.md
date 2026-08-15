# ADR-0011: Branded ids at the effect-application seam

- Status: accepted
- Date: 2026-08-16
- Decision log: docs/product_direction.md §10 (this-session decision — see table)

## Context

`user_id` and thought ids are bare `str` values crossing every seam. Type
confusion (a memory id passed as a user id, or vice versa) is a runtime-only
bug class with no compile-time defense.

## Decision

- `src/inland_empire/types.py` defines `UserId` / `ThoughtId` as `typing.NewType`
  brands over `str`: enforced by mypy in checked modules, transparent at runtime.
- The first branded seam is `runtime/effects.py` (the single-writer effect
  application boundary): the applier takes `UserId` and wraps payload thought
  ids with `as_thought_id()`.
- Rollout is incremental: the mypy `files` list in pyproject.toml grows as
  modules get branded. No full-repo flag day.

## Consequences

- No runtime behavior change anywhere; brands are compile-time documentation
  until a module enters the mypy file list.
- Repos are NOT branded yet — extending the mypy `files` list to persistence
  repos is the next step when typing them.
