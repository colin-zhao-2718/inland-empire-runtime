"""Validated cognitive-pipeline construction."""

from __future__ import annotations

from typing import Any

from inland_empire import config
from inland_empire.cognitive.contracts import CognitivePipeline
from inland_empire.core.psyche_model import UserPsyche
from inland_empire.logic.thought_cabinet import ThoughtCabinet


def build_cognitive_pipeline(
    *,
    user_psyche: UserPsyche,
    memory_store: Any,
    thought_cabinet: ThoughtCabinet,
    tool_registry: Any | None = None,
    engine: str | None = None,
) -> CognitivePipeline:
    selected = engine or config.cognitive_pipeline_engine()
    if selected == "langgraph":
        from inland_empire.cognitive.pipelines.langgraph import LangGraphPipeline

        pipeline_type = LangGraphPipeline
    elif selected == "plain":
        from inland_empire.cognitive.pipelines.plain import PlainPythonPipeline

        pipeline_type = PlainPythonPipeline
    else:
        raise ValueError(f"Unsupported cognitive pipeline engine: {selected!r}")
    return pipeline_type(
        user_psyche=user_psyche,
        memory_store=memory_store,
        thought_cabinet=thought_cabinet,
        tool_registry=tool_registry,
    )
