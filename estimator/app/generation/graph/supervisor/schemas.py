"""HTTP contract for the Session 14 supervisor endpoints.

Same shape as Session 13's {estimate, status} contract, extended with
``pending_review`` (populated only while ``status == "awaiting_human_review"``)
and the routing/audit trails, so a caller can inspect why the graph is
paused without having to separately query Postgres.
"""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel

Status = Literal["validated", "needs_review", "rejected", "awaiting_human_review"]


class SupervisorEstimateRequest(BaseModel):
    transcript: str


class PendingReview(BaseModel):
    reasons: list[str]
    confidence: float | None
    validation: dict | None
    estimate: dict | None


class SupervisorEstimateResponse(BaseModel):
    thread_id: str
    status: Status
    estimate: dict | None = None
    pending_review: PendingReview | None = None
    routing_history: list[dict] = []
    agent_contributions: list[dict] = []


class ResumeRequest(BaseModel):
    decision: Literal["approve", "adjust", "reject"]
    note: str | None = None
