"""Response-mode analysis result model.

Lives in `schemas/` (a leaf package) because both `logic.response_mode`
(producer) and `schemas.state` (consumer, for initial-state seeding) need it;
`logic` may import `schemas`, never the reverse.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ResponseAnalysis(BaseModel):
    response_mode: Literal["grounded", "dramatic"]
    direct_answer_required: bool
    disable_lore_context: bool
    question_signals: list[str] = Field(default_factory=list)
    needs_background: bool
    background_types: list[str] = Field(default_factory=list)
    factuality_mode: Literal["strict", "none"]
    time_sensitivity: Literal["high", "low"]
    preferred_skills: list[str] = Field(default_factory=list)
    preferred_chorus_skills: list[str] = Field(default_factory=list)
