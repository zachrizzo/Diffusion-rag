"""LangGraph for NEP-based memory agent."""
from __future__ import annotations

import sys
from pathlib import Path
from typing import Annotated, Literal, TypedDict

from langgraph.graph import END, StateGraph
from langgraph.types import RunnableConfig
from langgraph.graph.message import add_messages

# Allow execution when loaded directly by langgraph-api without a package context
if __package__ in (None, ""):  # pragma: no cover - runtime import fix
    sys.path.append(str(Path(__file__).resolve().parent.parent))
    from nep_memory.config import get_default_config
    from nep_memory.llm_generator import LLMNEPGenerator
    from nep_memory.models import Citation, NEPIngestResult, NEPRetrieval
    from nep_memory.retrieval import entropy_guided_retrieval
    from nep_memory.store import NEPStore
    from nep_memory.summarizer import NEPSummarizer
else:  # pragma: no cover
    from .config import get_default_config
    from .llm_generator import LLMNEPGenerator
    from .models import Citation, NEPIngestResult, NEPRetrieval
    from .retrieval import entropy_guided_retrieval
    from .store import NEPStore
    from .summarizer import NEPSummarizer


class AgentState(TypedDict, total=False):
    """State for the NEP agent graph."""

    user_id: str
    text: str | None
    citations: list[Citation] | None
    top_m: int
    retrievals: list[NEPRetrieval] | None
    ingest_result: NEPIngestResult | None
    should_memorize: bool
    messages: Annotated[list, add_messages]


def create_graph(config: RunnableConfig) -> StateGraph:
    """Create the NEP agent LangGraph for langgraph-api (expects RunnableConfig).

    Flow: ingestion -> [retrieve, memory_decision] (parallel) -> retrieve -> respond ; memory_decision -> [nep?] -> __end__
    Input goes to both retrieve and memory_decision nodes in parallel.
    """

    cfg = config or {}
    llm = cfg.get("llm")
    store = NEPStore()
    nep_cfg = get_default_config()
    generator = LLMNEPGenerator(llm, embedder=store.embedder) if llm is not None else None
    summarizer = NEPSummarizer(store, nep_generator=generator)

    def retrieve_node(state: AgentState) -> AgentState:
        query = state.get("text")
        if not query:
            return {**state, "retrievals": []}
        results = entropy_guided_retrieval(
            store=store,
            user_id=state["user_id"],
            query=query,
            top_m=state.get("top_m", 8),
            config=nep_cfg,
        )
        return {**state, "retrievals": results}

    def memory_decision_node(state: AgentState) -> AgentState:
        text = state.get("text")
        if not text:
            return {**state, "should_memorize": False}
        # If an LLM is provided, delegate the "worth memorizing" decision upstream.
        should_memorize = True
        return {**state, "should_memorize": should_memorize}

    def respond_node(state: AgentState) -> AgentState:
        # Placeholder: hook your chat LLM here, using retrievals in state["retrievals"].
        return state

    def nep_node(state: AgentState) -> AgentState:
        if not state.get("text"):
            return {**state, "ingest_result": None}
        result = summarizer.ingest(
            user_id=state["user_id"],
            text=state["text"],
            citations=state.get("citations"),
        )
        return {**state, "ingest_result": result}

    def route_nep(state: AgentState) -> Literal["nep", "end"]:
        return "nep" if state.get("should_memorize") else "end"

    graph = StateGraph(AgentState)

    graph.add_node("ingestion", lambda state: state)
    graph.add_node("retrieve", retrieve_node)
    graph.add_node("respond", respond_node)
    graph.add_node("memory_decision", memory_decision_node)
    graph.add_node("nep", nep_node)

    graph.set_entry_point("ingestion")
    graph.add_edge("ingestion", "retrieve")
    graph.add_edge("ingestion", "memory_decision")
    graph.add_edge("retrieve", "respond")
    graph.add_conditional_edges(
        "memory_decision",
        route_nep,
        {
            "nep": "nep",
            "end": END,
        },
    )
    graph.add_edge("respond", END)
    graph.add_edge("nep", END)

    return graph.compile()
