"""POST /supervisor/estimate — Session 14: the Session 13 flow reorganised
as a supervisor/workers graph, with a human-in-the-loop pause.

Contract from the business backend's point of view: the same {estimate,
status} shape as Session 13, with one new status value —
"awaiting_human_review" — and a resume endpoint to continue past it. The
supervisor's routing decisions and every agent's tool calls are not on the
wire (they live in Postgres/Logfire); only the outcome is.
"""

from __future__ import annotations

import uuid

import structlog
from fastapi import APIRouter, HTTPException
from langgraph.types import Command

from app.generation.graph.supervisor.build import ensure_supervisor_graph
from app.generation.graph.supervisor.schemas import (
    PendingReview,
    ResumeRequest,
    SupervisorEstimateRequest,
    SupervisorEstimateResponse,
)

log = structlog.get_logger()

router = APIRouter(prefix="/supervisor", tags=["supervisor"])


def _config(thread_id: str) -> dict:
    return {"configurable": {"thread_id": thread_id}}


def _response_from_result(thread_id: str, result: dict) -> SupervisorEstimateResponse:
    interrupts = result.get("__interrupt__")
    if interrupts:
        payload = interrupts[0].value
        return SupervisorEstimateResponse(
            thread_id=thread_id,
            status="awaiting_human_review",
            pending_review=PendingReview(
                reasons=payload["reasons"],
                confidence=payload.get("confidence"),
                validation=payload.get("validation"),
                estimate=payload.get("estimate"),
            ),
            routing_history=result.get("routing_history", []),
            agent_contributions=result.get("agent_contributions", []),
        )

    return SupervisorEstimateResponse(
        thread_id=thread_id,
        status=result.get("status") or "needs_review",
        estimate=result.get("estimate"),
        routing_history=result.get("routing_history", []),
        agent_contributions=result.get("agent_contributions", []),
    )


@router.post("/estimate", response_model=SupervisorEstimateResponse)
async def start_estimation(request: SupervisorEstimateRequest) -> SupervisorEstimateResponse:
    thread_id = str(uuid.uuid4())
    graph = await ensure_supervisor_graph()

    initial_state = {
        "transcript": request.transcript,
        "requirements": [],
        "components": [],
        "budget_matches": [],
        "estimate": None,
        "status": None,
        "errors": [],
        "agent_contributions": [],
        "routing_history": [],
        "validation": None,
        "confidence": None,
        "human_decision": None,
        "supervisor_steps": 0,
    }
    result = await graph.ainvoke(initial_state, _config(thread_id))

    log.info(
        "supervisor_estimation_started",
        thread_id=thread_id,
        awaiting_review=bool(result.get("__interrupt__")),
    )
    return _response_from_result(thread_id, result)


@router.get("/estimate/{thread_id}/state", response_model=SupervisorEstimateResponse)
async def get_estimation_state(thread_id: str) -> SupervisorEstimateResponse:
    """Read-only: the pause (or the final result) survives here because it's
    persisted in the Postgres checkpoint, not held in process memory."""
    graph = await ensure_supervisor_graph()
    snapshot = await graph.aget_state(_config(thread_id))

    if not snapshot.values:
        raise HTTPException(status_code=404, detail="unknown thread_id")

    pending_interrupts = [
        interrupt for task in snapshot.tasks for interrupt in (task.interrupts or ())
    ]
    result = dict(snapshot.values)
    if pending_interrupts:
        result["__interrupt__"] = pending_interrupts
    return _response_from_result(thread_id, result)


@router.post("/estimate/{thread_id}/resume", response_model=SupervisorEstimateResponse)
async def resume_estimation(thread_id: str, request: ResumeRequest) -> SupervisorEstimateResponse:
    graph = await ensure_supervisor_graph()
    snapshot = await graph.aget_state(_config(thread_id))

    if not snapshot.values:
        raise HTTPException(status_code=404, detail="unknown thread_id")
    if not any(task.interrupts for task in snapshot.tasks):
        raise HTTPException(status_code=409, detail="no pending human review for this thread_id")

    decision_payload = {"decision": request.decision, "note": request.note}
    result = await graph.ainvoke(Command(resume=decision_payload), _config(thread_id))

    log.info("supervisor_estimation_resumed", thread_id=thread_id, decision=request.decision)
    return _response_from_result(thread_id, result)
