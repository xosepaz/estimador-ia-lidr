"""Typed state for the Session 14 supervisor graph — extends the Session 13
``EstimationState`` (transcript, requirements, components, budget_matches,
estimate, status, errors) rather than replacing it: the same shared
blackboard, with the fields a supervisor/workers topology additionally
needs.

Two more accumulator fields (on top of Session 13's ``budget_matches``/
``errors``): ``agent_contributions`` (Session 14 Nivel 3's audit trail) and
``routing_history`` (every supervisor decision, so routing is inspectable in
the trace rather than an act of faith).
"""

from __future__ import annotations

import operator
from typing import Annotated, Literal, Optional

from typing_extensions import TypedDict

from app.generation.graph.state import EstimationState


class AgentContribution(TypedDict):
    """One audited action — a tool call or a model-only step. Nivel 3."""

    agent: str
    action: str  # tool name, or "model_only" for extraction/classification-style steps
    input_summary: str
    outcome: Literal["ok", "denied", "error"]
    result_summary: str


class RoutingDecision(TypedDict):
    """One supervisor decision. ``source`` distinguishes the LLM's own pick
    from the deterministic brakes that can override it."""

    step: int
    agent: str
    reason: str
    source: Literal["llm", "fallback", "limit"]


class SupervisorState(EstimationState):
    agent_contributions: Annotated[list[AgentContribution], operator.add]
    routing_history: Annotated[list[RoutingDecision], operator.add]

    # Set by coherence_validator; read by human_review_gate. Kept separate
    # from `estimate` (Session 13) because validation is a judgement ABOUT
    # the estimate, not part of it.
    validation: Optional[dict]
    # Deterministic — computed by the validator from grounded_ratio + issue
    # count (see app.generation.agentic.tools.validate_estimate), never the
    # LLM's own self-reported confidence.
    confidence: Optional[float]

    # Set by human_review_gate's interrupt() payload / the resume endpoint.
    human_decision: Optional[dict]

    # Plain counter (last-write-wins, not an accumulator): the supervisor's
    # own step budget guard reads and increments this each routing decision.
    supervisor_steps: int
