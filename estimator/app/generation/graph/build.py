"""Wires the five nodes into an explicit StateGraph (Session 13, Nivel 1).

Sequential edges only — the Send API fan-out for search_budgets and the
conditional-edge branch to needs_review are separate, explicit steps (see
Nivel 3 / the live session), not folded into this base wiring.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from app.generation.graph.checkpointer import ensure_checkpointer
from app.generation.graph.nodes import (
    classify_components,
    extract_requirements,
    finalize_needs_review,
    finalize_validated,
    generate_estimate,
    route_after_validation,
    search_budgets,
    validate_and_consolidate,
)
from app.generation.graph.state import EstimationState


def build_graph(checkpointer):
    builder = StateGraph(EstimationState)
    builder.add_node("extract_requirements", extract_requirements)
    builder.add_node("classify_components", classify_components)
    builder.add_node("search_budgets", search_budgets)  # sequential for now
    builder.add_node("generate_estimate", generate_estimate)
    builder.add_node("validate_and_consolidate", validate_and_consolidate)
    # Nivel 3: two tiny terminal nodes so the validated/needs_review split is
    # a real branch in the compiled graph, not just a status string a single
    # node happened to set.
    builder.add_node("finalize_validated", finalize_validated)
    builder.add_node("finalize_needs_review", finalize_needs_review)

    builder.add_edge(START, "extract_requirements")
    builder.add_edge("extract_requirements", "classify_components")
    builder.add_edge("classify_components", "search_budgets")
    builder.add_edge("search_budgets", "generate_estimate")
    builder.add_edge("generate_estimate", "validate_and_consolidate")
    builder.add_conditional_edges(
        "validate_and_consolidate",
        route_after_validation,
        {"finalize_validated": "finalize_validated", "finalize_needs_review": "finalize_needs_review"},
    )
    builder.add_edge("finalize_validated", END)
    builder.add_edge("finalize_needs_review", END)

    return builder.compile(checkpointer=checkpointer)


_compiled_graph = None


async def ensure_graph():
    """Compile the graph once (lazily, on first real use — see
    checkpointer.ensure_checkpointer for why this isn't done at app
    startup) and cache it; StateGraph.compile() rebuilds the whole
    node/edge structure, so doing it per-request would be pure waste."""
    global _compiled_graph
    if _compiled_graph is None:
        checkpointer = await ensure_checkpointer()
        _compiled_graph = build_graph(checkpointer)
    return _compiled_graph
