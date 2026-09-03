"""The hand-built supervisor (Session 14, Nivel 1) — an LLM router, enjoyed
by three deterministic brakes so it can be trusted to terminate and to
route legally, without ever hiding a decision the model made.

No ``create_supervisor`` helper: routing has to be visible in
``routing_history`` and in the trace as an explicit ``Command(goto=...)``,
not something a library did for us off-screen.
"""

from __future__ import annotations

from typing import Literal

import structlog
from langgraph.types import Command
from pydantic import BaseModel, Field

from app.generation.graph.nodes import EXTRACTION_MODEL, _client
from app.generation.graph.supervisor.state import SupervisorState

log = structlog.get_logger()

AgentName = Literal[
    "requirements_extractor",
    "budget_searcher",
    "estimate_generator",
    "coherence_validator",
    "human_review_gate",
]

# Brake 1: a step budget. Cyclic edges + an LLM router is exactly how a
# graph pings-pong forever — this is the hard ceiling under everything else.
SUPERVISOR_MAX_STEPS = 10


class SupervisorDecision(BaseModel):
    next_agent: AgentName
    reason: str = Field(description="One sentence: why this agent, given the current state.")


def _pending_work() -> list[tuple[AgentName, callable]]:
    """The dependency ladder: each agent's own "do I still have work to do"
    predicate, in the order that satisfies every agent's preconditions.
    Doubles as (a) the deterministic fallback when the LLM router can't be
    trusted, and (b) the legality check for whatever the LLM proposes — an
    agent is only a legal routing target while its own predicate is true.

    ``human_review_gate`` is deliberately the ladder's last stop, not
    conditioned on whether review actually looks necessary: the gate node
    itself owns that verdict (see gate.py) and always transitions straight
    to ``finalize`` — the supervisor's job stops at "validation is done,
    hand off to the gate", never at deciding whether a human needs to see
    it.
    """
    return [
        ("requirements_extractor", lambda s: not s["requirements"] or not s["components"]),
        (
            "budget_searcher",
            lambda s: any(
                c["name"] not in {m["component"] for m in s["budget_matches"]}
                for c in s["components"]
            ),
        ),
        ("estimate_generator", lambda s: s["estimate"] is None),
        ("coherence_validator", lambda s: s["validation"] is None),
        ("human_review_gate", lambda s: s.get("human_decision") is None),
    ]


def _legal_agent(state: SupervisorState, agent: AgentName) -> bool:
    ladder = dict(_pending_work())
    predicate = ladder.get(agent)
    return predicate(state) if predicate else False


def _deterministic_next(state: SupervisorState) -> AgentName:
    for agent, needs_work in _pending_work():
        if needs_work(state):
            return agent
    return "human_review_gate"  # unreachable given the ladder's last entry always ends True


def _state_digest(state: SupervisorState) -> str:
    """A short, factual summary of the blackboard — not the whole
    transcript or the whole estimate, so the router call stays cheap and
    the model reasons over the same relevant facts every step."""
    matched = {m["component"] for m in state["budget_matches"]}
    return (
        f"requirements={len(state['requirements'])} "
        f"components={len(state['components'])} "
        f"components_with_matches={len(matched)}/{len(state['components'])} "
        f"estimate_ready={state['estimate'] is not None} "
        f"validation_ready={state['validation'] is not None} "
        f"confidence={state.get('confidence')}"
    )


def supervisor(state: SupervisorState) -> Command[AgentName]:
    step = state.get("supervisor_steps", 0) + 1

    if step > SUPERVISOR_MAX_STEPS:
        # human_review_gate is the one safe fallback destination regardless
        # of what's actually ready: it treats a missing/incomplete
        # validation as a reason to pause for a human (see gate.py), rather
        # than the supervisor having to guess whether the run is trustworthy.
        log.warning("supervisor_step_budget_exceeded", step=step, goto="human_review_gate")
        return Command(
            goto="human_review_gate",
            update={
                "supervisor_steps": step,
                "routing_history": [
                    {
                        "step": step,
                        "agent": "human_review_gate",
                        "reason": f"step budget ({SUPERVISOR_MAX_STEPS}) exceeded",
                        "source": "limit",
                    }
                ],
            },
        )

    deterministic_choice = _deterministic_next(state)
    llm_choice: AgentName | None = None
    llm_reason = ""

    try:
        response = _client().responses.parse(
            model=EXTRACTION_MODEL,
            input=[
                {
                    "role": "system",
                    "content": (
                        "You are the supervisor of an estimation pipeline. Given the "
                        "current state of the work, pick the ONE specialist that should "
                        "act next. Route to requirements_extractor if requirements or "
                        "components are missing; budget_searcher if any component still "
                        "lacks historical matches; estimate_generator once matches exist "
                        "but no estimate has been produced; coherence_validator once an "
                        "estimate exists but hasn't been validated; human_review_gate once "
                        "validation is done (it decides for itself whether the estimate "
                        "needs a human's eyes, and always ends the run either way)."
                    ),
                },
                {"role": "user", "content": _state_digest(state)},
            ],
            text_format=SupervisorDecision,
        )
        parsed = response.output_parsed
        llm_choice, llm_reason = parsed.next_agent, parsed.reason
    except Exception as exc:  # noqa: BLE001 — a broken router must not break the graph
        log.error("supervisor_llm_routing_failed", error=str(exc)[:300])

    # Brake 2: legality guard. An illegal proposal (wrong dependency order,
    # or re-routing to an agent with nothing left to do) is silently
    # replaced — the routing_history entry says so.
    if llm_choice is not None and _legal_agent(state, llm_choice):
        goto, reason, source = llm_choice, llm_reason, "llm"
    else:
        # Brake 3: fallback ladder. Covers both an LLM failure and an
        # illegal LLM proposal with the same deterministic path.
        goto = deterministic_choice
        reason = (
            f"LLM proposed {llm_choice!r} ({llm_reason}) but it is not legal right now"
            if llm_choice is not None
            else "LLM routing failed"
        )
        source = "fallback"

    log.info("supervisor_routed", step=step, goto=goto, source=source)
    return Command(
        goto=goto,
        update={
            "supervisor_steps": step,
            "routing_history": [{"step": step, "agent": goto, "reason": reason, "source": source}],
        },
    )
