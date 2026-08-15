"""Branded ids for values that cross module seams.

`UserId` and `ThoughtId` are `NewType` brands over `str`: mypy enforces them
in checked modules and they are transparent at runtime. Convention: values
entering a seam from untyped sources (graph state dicts, effect payloads) are
wrapped with `as_user_id()` / `as_thought_id()` at the seam entry; repo and
runtime signatures take the branded types. The rollout is incremental —
extend the mypy `files` list in pyproject.toml as modules get branded.
"""

from __future__ import annotations

from typing import NewType

UserId = NewType("UserId", str)
ThoughtId = NewType("ThoughtId", str)


def as_user_id(value: str) -> UserId:
    """Wrap a raw string as a UserId (runtime-transparent)."""
    return UserId(value)


def as_thought_id(value: str) -> ThoughtId:
    """Wrap a raw string as a ThoughtId (runtime-transparent)."""
    return ThoughtId(value)
