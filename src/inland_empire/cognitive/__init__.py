"""Framework-neutral cognitive pipeline contracts."""

from .contracts import (
    ACCUMULATOR_FIELDS,
    CARRY_FORWARD_FIELDS,
    CognitivePipeline,
    CognitiveRunResult,
    CognitiveState,
    StatePatch,
)

__all__ = [
    "ACCUMULATOR_FIELDS",
    "CARRY_FORWARD_FIELDS",
    "CognitivePipeline",
    "CognitiveRunResult",
    "CognitiveState",
    "StatePatch",
]
