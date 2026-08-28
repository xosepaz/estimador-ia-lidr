"""Typed shared state for the Session 13 estimation graph.

Same shape as the exercise's own reference skeleton: a plain TypedDict so
every node's input/output is checkable, with two accumulator fields
(``budget_matches``, ``errors``) that grow across the run via LangGraph's
``operator.add`` reducer instead of being overwritten node to node.
"""

from __future__ import annotations

import operator
from typing import Annotated, Optional

# Pydantic v2 needs typing_extensions' TypedDict (not the stdlib one) to
# generate a schema for it on Python < 3.12 — Component ends up nested
# inside a Pydantic model's field (see app.generation.graph.nodes'
# _ComponentClassification, used for Structured Outputs), so this isn't
# optional here the way it might look.
from typing_extensions import TypedDict


class Component(TypedDict):
    name: str
    category: str


class BudgetMatch(TypedDict):
    component: str
    reference_budget_id: str
    amount: float


class EstimationState(TypedDict):
    transcript: str
    requirements: list[str]
    components: list[Component]
    # Accumulator field: search_budgets appends matches per component; the
    # reducer merges each node's partial update into the running list
    # instead of the last node's return value replacing it.
    budget_matches: Annotated[list[BudgetMatch], operator.add]
    estimate: Optional[dict]
    status: Optional[str]  # "validated" | "needs_review"
    errors: Annotated[list[str], operator.add]
