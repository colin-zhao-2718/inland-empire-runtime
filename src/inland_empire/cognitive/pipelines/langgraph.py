"""LangGraph implementation of the framework-neutral cognitive pipeline."""

from __future__ import annotations

from typing import Any

from langgraph.graph.state import CompiledStateGraph

from inland_empire.cognitive.accumulator import CognitiveRunAccumulator
from inland_empire.cognitive.contracts import CognitiveRunResult, CognitiveState
from inland_empire.core.graph import build_graph
from inland_empire.core.psyche_model import UserPsyche
from inland_empire.logic.thought_cabinet import ThoughtCabinet


class LangGraphPipeline:
    """Own the compiled StateGraph and adapt its updates to shared contracts."""

    name = "langgraph"

    def __init__(
        self,
        *,
        user_psyche: UserPsyche,
        memory_store: Any,
        thought_cabinet: ThoughtCabinet,
        tool_registry: Any | None = None,
    ) -> None:
        self._graph: CompiledStateGraph = build_graph(
            user_psyche=user_psyche,
            memory_store=memory_store,
            thought_cabinet=thought_cabinet,
            tool_registry=tool_registry,
        )

    async def run(self, initial_state: CognitiveState) -> CognitiveRunResult:
        accumulator = CognitiveRunAccumulator(initial_state)
        async for output in self._graph.astream(initial_state):
            for node_name, node_data in output.items():
                accumulator.record(node_name, node_data)
        return accumulator.finish()
