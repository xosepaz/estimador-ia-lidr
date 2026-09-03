"""Human-in-the-loop review gate (Session 14, Nivel 2).

Pauses the run when — and only when — the estimate looks unreliable by one
of three deterministic signals, all read off coherence_validator's output
(never the LLM's own self-reported confidence). A gate that always pauses is
a form to fill in, not a control.
"""

from __future__ import annotations

import structlog
from langgraph.types import Command, interrupt

from app.generation.graph.supervisor.state import SupervisorState

log = structlog.get_logger()

# Configurable in a real deployment (env var / Settings); kept as module
# constants here since this is the only place that reads them.
CONFIDENCE_THRESHOLD = 0.6
MIN_GROUNDED_RATIO = 0.5


def review_reasons(state: SupervisorState) -> list[str]:
    """The three trigger conditions from the exercise spec (any one is
    enough) — a pure function so it's independently testable and so
    human_review_gate can call it before touching interrupt().
    """
    validation = state.get("validation")
    if validation is None:
        # Reachable via the supervisor's step-budget fallback: the run
        # never made it through coherence_validator. Treat "we don't know
        # if this is trustworthy" as its own reason to pause, rather than
        # crashing on a missing field or guessing.
        return ["validation is missing or incomplete"]

    reasons: list[str] = []

    confidence = state.get("confidence")
    if confidence is not None and confidence < CONFIDENCE_THRESHOLD:
        reasons.append(f"confidence {confidence} is below the {CONFIDENCE_THRESHOLD} threshold")

    high_variance = validation.get("high_variance_components") or []
    if high_variance:
        reasons.append(
            "historical references disagree too much (out of range) for: "
            + ", ".join(high_variance)
        )

    grounded_ratio = validation.get("grounded_ratio", 1.0)
    if grounded_ratio < MIN_GROUNDED_RATIO:
        reasons.append(
            f"only {grounded_ratio:.0%} of components have historical precedent "
            f"(below {MIN_GROUNDED_RATIO:.0%})"
        )

    return reasons


def human_review_gate(state: SupervisorState) -> Command:
    """Nivel 3 note on ordering: ``interrupt()`` re-executes this entire
    function from the top on resume (confirmed against LangGraph's own
    docstring — not just documentation, verified live against a minimal
    graph). ``review_reasons`` is pure and cheap, so recomputing it on
    replay is harmless; the only thing that must not happen before
    ``interrupt()`` is a state write, and there isn't one until after it.
    """
    reasons = review_reasons(state)

    if not reasons:
        log.info("human_review_skipped", confidence=state.get("confidence"))
        return Command(goto="finalize")

    decision = interrupt(
        {
            "reason": "estimate_needs_human_review",
            "reasons": reasons,
            "estimate": state["estimate"],
            "confidence": state.get("confidence"),
            "validation": state["validation"],
        }
    )
    log.info("human_review_resumed", decision=decision)
    return Command(goto="finalize", update={"human_decision": decision})


def finalize(state: SupervisorState) -> dict:
    """Terminal node: derive the final ``status`` from whatever the run
    actually produced. Only reachable once the gate has run (either
    skipping straight through, or after a resumed decision) — see build.py.
    """
    human_decision = state.get("human_decision")
    if human_decision is not None:
        outcome = human_decision.get("decision") if isinstance(human_decision, dict) else human_decision
        status = {
            "approve": "validated",
            "adjust": "validated",
            "reject": "rejected",
        }.get(outcome, "needs_review")
    else:
        validation = state.get("validation")
        status = "validated" if validation and validation.get("valid") else "needs_review"

    log.info("estimation_finalized", status=status)
    return {"status": status}
