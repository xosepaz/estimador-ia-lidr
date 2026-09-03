"""The five graph nodes (Session 13). Each is a pure function: it reads
``state`` and returns a partial update — LangGraph merges it in (via the
plain-overwrite or ``operator.add`` reducer, per field, as declared in
``EstimationState``). None of these reimplement retrieval or costing: they
wrap the Session 09-12 pipeline pieces that already exist.
"""

from __future__ import annotations

import logfire
from openai import OpenAI
from pydantic import BaseModel

from app.config import get_settings
from app.db.session import get_sessionmaker
from app.dependencies import get_reranker
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.generation.agentic.tools import calculate_estimate as _calculate_estimate
from app.generation.graph.state import BudgetMatch, Component, EstimationState
from app.generation.rag.retrieval.pipeline import retrieve

EXTRACTION_MODEL = "gpt-5-mini"


class _RequirementsExtraction(BaseModel):
    requirements: list[str]


class _ComponentClassification(BaseModel):
    components: list[Component]


def _client() -> OpenAI:
    return OpenAI(api_key=get_settings().OPENAI_API_KEY)


def extract_requirements(state: EstimationState) -> dict:
    """Transcript -> a flat list of requirement statements."""
    with logfire.span("node: extract_requirements"):
        response = _client().responses.parse(
            model=EXTRACTION_MODEL,
            input=[
                {
                    "role": "system",
                    "content": (
                        "Extract the explicit functional and non-functional requirements "
                        "from this client meeting transcript. One requirement per list "
                        "item, short and specific (e.g. 'OAuth 2.0 authorization code flow "
                        "with refresh tokens'). Do not group requirements into components "
                        "yet — that is a separate step. Do not invent requirements the "
                        "transcript doesn't state."
                    ),
                },
                {"role": "user", "content": state["transcript"]},
            ],
            text_format=_RequirementsExtraction,
        )
        requirements = response.output_parsed.requirements
        logfire.info("requirements_extracted", count=len(requirements))
        return {"requirements": requirements}


def classify_components(state: EstimationState) -> dict:
    """Group the extracted requirements into distinct, independently-costable components."""
    with logfire.span("node: classify_components"):
        requirements_block = "\n".join(f"- {r}" for r in state["requirements"])
        response = _client().responses.parse(
            model=EXTRACTION_MODEL,
            input=[
                {
                    "role": "system",
                    "content": (
                        "Group these requirements into distinct project components. A "
                        "component is a piece of work that would be scoped, searched for "
                        "historical precedent, and costed independently (e.g. a backend, "
                        "a mobile app, a third-party integration, an analytics dashboard). "
                        "Do not split one component into sub-parts, and do not merge "
                        "genuinely unrelated components into one. Give each component a "
                        "short name and a coarse category label (e.g. 'backend', "
                        "'mobile_app', 'integration', 'analytics')."
                    ),
                },
                {"role": "user", "content": f"Requirements:\n{requirements_block}"},
            ],
            text_format=_ComponentClassification,
        )
        components = response.output_parsed.components
        logfire.info("components_classified", count=len(components))
        return {"components": components}


async def search_budgets(state: EstimationState) -> dict:
    """For each component, retrieve historical budget matches — sequential for now
    (Session 13 Nivel 1 scope; parallelising this with the Send API is the live
    session's headline exercise, not this pre-work)."""
    matches: list[BudgetMatch] = []
    embedder = OpenAIEmbedder()
    reranker = get_reranker()

    with logfire.span("node: search_budgets", component_count=len(state["components"])):
        async with get_sessionmaker()() as session:
            for component in state["components"]:
                query = f"{component['name']} ({component['category']})"
                query_vector = embedder.embed_one(query)
                chunks, _timing_ms = await retrieve(
                    session,
                    query_text=query,
                    query_vector=query_vector,
                    k=5,
                    search_mode="hybrid",
                    rerank=True,
                    reranker=reranker,
                )
                for chunk in chunks:
                    amount = chunk.metadata.get("estimated_hours")
                    if amount is None:
                        continue
                    matches.append(
                        BudgetMatch(
                            component=component["name"],
                            reference_budget_id=str(chunk.metadata.get("budget_id")),
                            amount=float(amount),
                        )
                    )
        logfire.info("budgets_searched", matches_found=len(matches))

    return {"budget_matches": matches}


def generate_estimate(state: EstimationState) -> dict:
    """Consolidate the accumulated budget_matches into a per-component estimate.

    Reuses Session 12's deterministic calculate_estimate (median + 15%
    contingency, unbudgeted flag) — this node's only job is regrouping
    budget_matches by component into that function's input shape.
    """
    with logfire.span("node: generate_estimate"):
        amounts_by_component: dict[str, list[float]] = {}
        for component in state["components"]:
            amounts_by_component[component["name"]] = []
        for match in state["budget_matches"]:
            amounts_by_component.setdefault(match["component"], []).append(match["amount"])

        args = {
            "components": [
                {"name": name, "reference_amounts": amounts}
                for name, amounts in amounts_by_component.items()
            ]
        }
        estimate = _calculate_estimate(args)
        logfire.info("estimate_generated", total_hours=estimate["total_hours"])
        return {"estimate": estimate}


def validate_and_consolidate(state: EstimationState) -> dict:
    """Sanity-check the estimate and set the final status.

    Deliberately simple (Session 13 Nivel 3 scope, not the live session's
    serious guardrail work): any unbudgeted component, or a non-positive
    total, sends the estimate to needs_review instead of silently shipping
    a number nobody can stand behind.
    """
    with logfire.span("node: validate_and_consolidate"):
        estimate = state.get("estimate")
        errors: list[str] = []

        if not estimate or estimate.get("total_hours", 0) <= 0:
            errors.append("total_hours is zero or missing")

        unbudgeted = [c["name"] for c in (estimate or {}).get("components", []) if c.get("unbudgeted")]
        if unbudgeted:
            errors.append(f"unbudgeted components: {', '.join(unbudgeted)}")

        status = "needs_review" if errors else "validated"
        logfire.info("estimate_validated", status=status, error_count=len(errors))
        return {"status": status, "errors": errors}


def route_after_validation(state: EstimationState) -> str:
    """Nivel 3: the conditional edge out of validate_and_consolidate.

    validate_and_consolidate already decided and stored the status; this
    function only turns that decision into a graph branch, so the split is
    visible in the compiled graph's structure rather than staying implicit
    inside one node's return value.
    """
    return "finalize_needs_review" if state.get("status") == "needs_review" else "finalize_validated"


def finalize_validated(state: EstimationState) -> dict:
    with logfire.span("node: finalize_validated"):
        logfire.info("estimate_finalized", status="validated")
        return {}


def finalize_needs_review(state: EstimationState) -> dict:
    with logfire.span("node: finalize_needs_review"):
        logfire.info("estimate_finalized", status="needs_review", errors=state.get("errors"))
        return {}
