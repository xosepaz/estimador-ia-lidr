"""Wires the Session 14 star topology (Session 13's linear flow,
reorganised): a supervisor that decides at runtime which specialist acts
next, each specialist reporting back to the supervisor, and a human review
gate that always ends the run.

    START -> supervisor --Command(goto)--> requirements_extractor --> supervisor
                        \-Command(goto)--> budget_searcher --------> supervisor
                        \-Command(goto)--> estimate_generator ------> supervisor
                        \-Command(goto)--> coherence_validator -----> supervisor
                        \-Command(goto)--> human_review_gate --> finalize --> END

The five `supervisor -> {...}` edges don't exist in this file — `Command`
draws them at runtime (`destinations=` below only declares them for
LangGraph's own graph introspection/visualisation, it doesn't wire them).
The four specialists' return-to-supervisor edges and the
`human_review_gate -> finalize -> END` edges are the only STATIC edges this
graph has.
"""

from __future__ import annotations

from langgraph.graph import END, START, StateGraph

from app.generation.graph.supervisor.agents import (
    budget_searcher,
    coherence_validator,
    estimate_generator,
    requirements_extractor,
)
from app.generation.graph.supervisor.gate import finalize, human_review_gate
from app.generation.graph.supervisor.state import SupervisorState
from app.generation.graph.supervisor.supervisor import supervisor


def build_supervisor_graph(checkpointer):
    builder = StateGraph(SupervisorState)

    builder.add_node(
        "supervisor",
        supervisor,
        destinations={
            "requirements_extractor": "requirements_extractor",
            "budget_searcher": "budget_searcher",
            "estimate_generator": "estimate_generator",
            "coherence_validator": "coherence_validator",
            "human_review_gate": "human_review_gate",
        },
    )
    builder.add_node("requirements_extractor", requirements_extractor)
    builder.add_node("budget_searcher", budget_searcher)
    builder.add_node("estimate_generator", estimate_generator)
    builder.add_node("coherence_validator", coherence_validator)
    builder.add_node("human_review_gate", human_review_gate, destinations=("finalize",))
    builder.add_node("finalize", finalize)

    builder.add_edge(START, "supervisor")
    # Every specialist reports back to the supervisor — it decides again
    # from the (now updated) state, rather than any specialist deciding
    # what comes after itself.
    builder.add_edge("requirements_extractor", "supervisor")
    builder.add_edge("budget_searcher", "supervisor")
    builder.add_edge("estimate_generator", "supervisor")
    builder.add_edge("coherence_validator", "supervisor")
    builder.add_edge("finalize", END)

    return builder.compile(checkpointer=checkpointer)


_compiled_graph = None


async def ensure_supervisor_graph():
    """Compile once, lazily (mirrors app.generation.graph.build.ensure_graph
    — the checkpointer's connection is itself lazy for the same Windows
    event-loop reason documented there)."""
    global _compiled_graph
    if _compiled_graph is None:
        from app.generation.graph.checkpointer import ensure_checkpointer

        checkpointer = await ensure_checkpointer()
        _compiled_graph = build_supervisor_graph(checkpointer)
    return _compiled_graph
