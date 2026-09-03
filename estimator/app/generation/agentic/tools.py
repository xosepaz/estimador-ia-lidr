"""Tool schemas and implementations for the Session 12 hand-rolled agent.

Two tools, both wrapping infrastructure this repo already has — neither
reimplements anything:

- ``search_budgets`` wraps the Session 09-10 hybrid+rerank retriever
  (``app.generation.rag.retrieval.pipeline.retrieve``) — an LLM call
  (embedding) plus a DB query, so it's async.
- ``calculate_estimate`` is pure, deterministic Python — no LLM call, no I/O.

Tool descriptions are the only thing the model reads to decide when and how
to call each one (it never sees this file) — worded for a reader with no
access to the implementation, not for a fellow engineer.
"""

from __future__ import annotations

import statistics
from typing import Any

from sqlalchemy.ext.asyncio import AsyncSession

from app.dependencies import get_reranker
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.generation.rag.retrieval.pipeline import retrieve

# Flat contingency buffer added to every component's central estimate.
# Transparent on purpose — no hidden multipliers the agent (or a human
# reading the trace) would have to reverse-engineer.
CONTINGENCY_FACTOR = 0.15

TOOLS = [
    {
        "type": "function",
        "name": "search_budgets",
        "description": (
            "Search the historical budgets database for past projects relevant to a "
            "specific component or requirement extracted from a client meeting "
            "transcript. Call this once per distinct component you identify — a "
            "project usually has several unrelated components (e.g. a backend, a "
            "mobile app, a third-party integration), each of which needs its own "
            "search against its own historical precedent, since one search's results "
            "will not cover a different kind of component. Returns the historical "
            "budget items found, each with its amount in hours and metadata about "
            "the source project — use the returned amounts as the reference_amounts "
            "input to calculate_estimate."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": (
                        "A natural-language description of the single component or "
                        "requirement to find historical precedent for, e.g. 'OAuth2 "
                        "authentication backend with JWT and multi-tenant isolation'. "
                        "Describe one component per call, not the whole project."
                    ),
                },
                "filters": {
                    "type": ["object", "null"],
                    "description": (
                        "Optional narrowing filters. component_type: a coarse "
                        "category label for the component (e.g. 'backend', "
                        "'mobile_app', 'integration', 'analytics'). date_range: "
                        "restrict to historical budgets from a given period, e.g. "
                        "'2023-2024'. Omit (null) filters you don't need."
                    ),
                    "properties": {
                        "component_type": {"type": ["string", "null"]},
                        "date_range": {"type": ["string", "null"]},
                    },
                    "required": ["component_type", "date_range"],
                    "additionalProperties": False,
                },
            },
            "required": ["query", "filters"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "calculate_estimate",
        "description": (
            "Compute the effort estimate (in hours) for a set of project components, "
            "given the historical reference amounts search_budgets returned for each "
            "one. This is a deterministic calculation, not a guess: call it once you "
            "have gathered reference amounts for all the components you plan to "
            "include (call search_budgets for each component first). If a component "
            "has no historical references at all, still include it with an empty "
            "reference_amounts list — the tool will flag it as unbudgeted rather than "
            "silently dropping it or inventing a number for it. Returns a per-component "
            "breakdown and the total estimated hours."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "components": {
                    "type": "array",
                    "description": "One entry per project component to include in the estimate.",
                    "items": {
                        "type": "object",
                        "properties": {
                            "name": {
                                "type": "string",
                                "description": "Short component name, e.g. 'SAP ERP integration'.",
                            },
                            "reference_amounts": {
                                "type": "array",
                                "description": (
                                    "Historical hour amounts for this component, taken "
                                    "from search_budgets results. Empty if none were found."
                                ),
                                "items": {"type": "number"},
                            },
                        },
                        "required": ["name", "reference_amounts"],
                        "additionalProperties": False,
                    },
                },
            },
            "required": ["components"],
            "additionalProperties": False,
        },
        "strict": True,
    },
    {
        "type": "function",
        "name": "validate_estimate",
        "description": (
            "Check a calculate_estimate result for internal coherence before it is "
            "shown to a human. This is a deterministic sanity check, not a second "
            "opinion on the numbers: it flags unbudgeted components, checks that the "
            "component breakdown actually sums to the reported total, and computes a "
            "grounded_ratio (the fraction of components backed by real historical "
            "references) plus a deterministic confidence score derived from it. Call "
            "this once, after calculate_estimate, as the last step before finalising "
            "the estimate."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "estimate": {
                    "type": "object",
                    "description": "The exact object calculate_estimate returned.",
                    "properties": {
                        "components": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "name": {"type": "string"},
                                    "reference_count": {"type": "integer"},
                                    "estimated_hours": {"type": "number"},
                                    "unbudgeted": {"type": "boolean"},
                                    "reference_spread_ratio": {"type": "number"},
                                },
                                "required": [
                                    "name",
                                    "reference_count",
                                    "estimated_hours",
                                    "unbudgeted",
                                    "reference_spread_ratio",
                                ],
                                "additionalProperties": False,
                            },
                        },
                        "total_hours": {"type": "number"},
                    },
                    "required": ["components", "total_hours"],
                    "additionalProperties": False,
                },
            },
            "required": ["estimate"],
            "additionalProperties": False,
        },
        "strict": True,
    },
]

# Above this (max-min)/median spread among a component's own historical
# references, the references disagree with each other too much for their
# median to be a trustworthy number — "out of historical range" isn't
# measured against an external band (we don't have one), it's the
# precedents contradicting themselves.
MAX_REASONABLE_REFERENCE_SPREAD_RATIO = 1.0


def validate_estimate(args: dict[str, Any]) -> dict[str, Any]:
    """Deterministic coherence check over a calculate_estimate result.

    No LLM call. Reuses the Session 04 idea of guardrails as an explicit,
    inspectable policy layer rather than trusting the model's own
    self-reported confidence — everything here is a fact you could recompute
    by hand from the estimate object alone.
    """
    estimate = args["estimate"]
    components = estimate.get("components", [])
    issues: list[str] = []

    if not components:
        return {
            "valid": False,
            "issues": ["estimate has no components"],
            "grounded_ratio": 0.0,
            "confidence": 0.0,
            "high_variance_components": [],
        }

    grounded = [c for c in components if not c["unbudgeted"]]
    grounded_ratio = len(grounded) / len(components)

    unbudgeted_names = [c["name"] for c in components if c["unbudgeted"]]
    if unbudgeted_names:
        issues.append(f"unbudgeted components: {', '.join(unbudgeted_names)}")

    high_variance_names = [
        c["name"]
        for c in components
        if c.get("reference_spread_ratio", 0.0) > MAX_REASONABLE_REFERENCE_SPREAD_RATIO
    ]
    if high_variance_names:
        issues.append(
            f"historical references disagree too much for: {', '.join(high_variance_names)}"
        )

    computed_total = round(sum(c["estimated_hours"] for c in components), 1)
    reported_total = estimate.get("total_hours", 0.0)
    if abs(computed_total - reported_total) > 0.5:
        issues.append(
            f"component hours sum to {computed_total} but total_hours is {reported_total}"
        )

    if reported_total <= 0:
        issues.append("total_hours is zero or negative")

    # Confidence is grounded_ratio penalised per issue found — deterministic,
    # not the LLM's self-reported number, and cheap enough to recompute by
    # hand from the fields above.
    confidence = max(0.0, round(grounded_ratio - 0.15 * len(issues), 3))

    return {
        "valid": not issues,
        "issues": issues,
        "grounded_ratio": round(grounded_ratio, 3),
        "confidence": confidence,
        "high_variance_components": high_variance_names,
    }


def calculate_estimate(args: dict[str, Any]) -> dict[str, Any]:
    """Cost each component from its historical reference amounts, then total.

    Pure function, no LLM call. The median (not the mean) is the central
    estimate: a single outlier historical budget — one unusually cheap or
    expensive past project — shouldn't swing a component's number the way it
    would swing a mean, and project budgets are exactly the kind of data
    where one such outlier is common (a rushed job, a scope-creep disaster).
    """
    components = args["components"]
    breakdown: list[dict[str, Any]] = []
    total = 0.0

    for component in components:
        name = component["name"]
        refs = component.get("reference_amounts") or []

        if refs:
            central = statistics.median(refs)
            hours = round(central * (1 + CONTINGENCY_FACTOR), 1)
            unbudgeted = False
            # How much the references disagree with each other, relative to
            # their own median — a single reference has nothing to disagree
            # with, so its spread is 0 by definition, not "perfectly
            # consistent". Session 14's coherence_validator reads this to
            # flag components whose "historical precedent" is really just
            # noise.
            spread_ratio = round((max(refs) - min(refs)) / central, 3) if len(refs) > 1 else 0.0
        else:
            # No invented number: an unbudgeted component is costed at 0 and
            # flagged, so the agent (or a human reading the result) notices
            # the gap instead of trusting a silently-fabricated hour count.
            hours = 0.0
            unbudgeted = True
            spread_ratio = 0.0

        total += hours
        breakdown.append(
            {
                "name": name,
                "reference_count": len(refs),
                "estimated_hours": hours,
                "unbudgeted": unbudgeted,
                "reference_spread_ratio": spread_ratio,
            }
        )

    total = round(total, 1)
    unbudgeted_names = [c["name"] for c in breakdown if c["unbudgeted"]]
    summary = f"total={total}h across {len(breakdown)} component(s)"
    if unbudgeted_names:
        summary += f"; unbudgeted: {', '.join(unbudgeted_names)}"

    return {"components": breakdown, "total_hours": total, "summary": summary}


async def search_budgets(session: AsyncSession, args: dict[str, Any]) -> dict[str, Any]:
    """Retrieve historical budget chunks for one component via the existing
    Session 09-10 hybrid+rerank pipeline — wraps it, does not reimplement it."""
    query = args["query"]
    embedder = OpenAIEmbedder()
    query_vector = embedder.embed_one(query)

    chunks, _timing_ms = await retrieve(
        session,
        query_text=query,
        query_vector=query_vector,
        k=5,
        search_mode="hybrid",
        rerank=True,
        # Same cached singleton the /embeddings/search endpoint uses (see
        # app.dependencies.get_reranker) — without it, an agent run that
        # calls search_budgets N times reloads the cross-encoder from disk
        # N times (confirmed live: ~5.5s per reload).
        reranker=get_reranker(),
    )

    items = [
        {
            "chunk_id": str(chunk.chunk_id),
            "budget_id": chunk.metadata.get("budget_id"),
            "amount_hours": chunk.metadata.get("estimated_hours"),
            "sector": chunk.metadata.get("client_sector"),
            "main_technology": chunk.metadata.get("main_technology"),
            # The component's own name only lives in the chunk text (see
            # JSONStructuralChunker), not in the structured metadata — pass
            # a snippet so the agent can read it without a second lookup.
            "excerpt": chunk.content[:200],
        }
        for chunk in chunks
    ]
    return {"query": query, "items": items}
