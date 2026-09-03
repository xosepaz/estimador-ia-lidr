"""POST /graph/estimate — Session 13: the estimation flow as an explicit LangGraph.

Contract unchanged from the business backend's point of view: a transcript
goes in, a structured estimate + status come out. What runs underneath
(five graph nodes, Postgres-checkpointed, one Logfire span per node) is not
visible on the wire.
"""

from __future__ import annotations

import uuid

import structlog
from fastapi import APIRouter
from pydantic import BaseModel

from app.generation.graph.build import ensure_graph

log = structlog.get_logger()

router = APIRouter(prefix="/graph", tags=["graph"])


class GraphEstimateRequest(BaseModel):
    transcript: str


class GraphEstimateResponse(BaseModel):
    estimate: dict | None
    status: str | None
    thread_id: str


@router.post("/estimate", response_model=GraphEstimateResponse)
async def estimate_via_graph(request: GraphEstimateRequest) -> GraphEstimateResponse:
    """Run the Session 13 graph end-to-end for one transcript.

    thread_id is the estimation's own identifier (a fresh UUID per request,
    since there's no pre-existing estimation id to reuse yet) — the
    checkpointer persists every node's state under it, so this exact run is
    resumable/inspectable later by thread_id.
    """
    thread_id = str(uuid.uuid4())
    graph = await ensure_graph()
    config = {"configurable": {"thread_id": thread_id}}

    result = await graph.ainvoke({"transcript": request.transcript}, config)

    log.info("graph_estimation_completed", thread_id=thread_id, status=result.get("status"))
    return GraphEstimateResponse(
        estimate=result.get("estimate"), status=result.get("status"), thread_id=thread_id
    )
