"""The four specialist agents (Session 14, Nivel 1) — the Session 13 flow's
work, redistributed under minimum privilege instead of run in fixed order.

Design choice, stated plainly: the exercise's own agent/tool table has no
separate "classify into components" agent, and its own reference
``EstimationState`` signature has no ``components`` field at all — reading
that as "component classification is not a distinct pipeline stage",
``requirements_extractor`` below does both extraction AND classification in
one structured call. Both are model-only, no-tool decisions, so folding them
doesn't cost the minimum-privilege property anything: this agent still has
zero tool access, same as a extractor that only extracted.

Every tool-touching agent goes through
``app.generation.graph.supervisor.privilege.guarded_dispatch`` — no agent
calls a tool function directly.
"""

from __future__ import annotations

from pydantic import BaseModel

from app.db.session import get_sessionmaker
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.generation.agentic.tools import calculate_estimate as _calculate_estimate
from app.generation.agentic.tools import validate_estimate as _validate_estimate
from app.generation.graph.nodes import EXTRACTION_MODEL, _client
from app.generation.graph.state import BudgetMatch, Component
from app.dependencies import get_reranker
from app.generation.graph.supervisor.privilege import guarded_dispatch
from app.generation.graph.supervisor.state import SupervisorState
from app.generation.rag.retrieval.pipeline import retrieve


class _RequirementsAndComponents(BaseModel):
    requirements: list[str]
    components: list[Component]


async def requirements_extractor(state: SupervisorState) -> dict:
    """Transcript -> requirements + components. No tools (see module docstring)."""
    response = _client().responses.parse(
        model=EXTRACTION_MODEL,
        input=[
            {
                "role": "system",
                "content": (
                    "Read this client meeting transcript. First, extract the explicit "
                    "functional and non-functional requirements it states — one "
                    "requirement per list item, short and specific, no invented "
                    "requirements. Second, group those requirements into distinct "
                    "project components: a component is a piece of work that would be "
                    "scoped, searched for historical precedent, and costed "
                    "independently (e.g. a backend, a mobile app, an integration, an "
                    "analytics dashboard). Do not split one component into sub-parts, "
                    "and do not merge unrelated components into one. Give each "
                    "component a short name and a coarse category label."
                ),
            },
            {"role": "user", "content": state["transcript"]},
        ],
        text_format=_RequirementsAndComponents,
    )
    parsed = response.output_parsed
    contribution = {
        "agent": "requirements_extractor",
        "action": "model_only",
        "input_summary": f"transcript ({len(state['transcript'])} chars)",
        "outcome": "ok",
        "result_summary": f"{len(parsed.requirements)} requirements, {len(parsed.components)} components",
    }
    return {
        "requirements": parsed.requirements,
        "components": parsed.components,
        "agent_contributions": [contribution],
    }


async def budget_searcher(state: SupervisorState) -> dict:
    """search_budgets, once per component not yet searched. Only tool: search_budgets."""
    already_searched = {match["component"] for match in state["budget_matches"]}
    pending = [c for c in state["components"] if c["name"] not in already_searched]

    matches: list[BudgetMatch] = []
    contributions = []
    embedder = OpenAIEmbedder()
    # Same cached singleton the /embeddings/search endpoint and Session 12's
    # tools.search_budgets use — without it, N components means the
    # cross-encoder reloads from disk N times (confirmed live: ~5-20s per
    # reload, same class of bug already fixed twice before in this repo).
    reranker = get_reranker()

    async with get_sessionmaker()() as session:
        for component in pending:
            query = f"{component['name']} ({component['category']})"

            async def _search(query=query, session=session):
                query_vector = embedder.embed_one(query)
                chunks, _timing_ms = await retrieve(
                    session, query_text=query, query_vector=query_vector, k=5,
                    search_mode="hybrid", rerank=True, reranker=reranker,
                )
                return chunks

            chunks, contribution = await guarded_dispatch(
                agent="budget_searcher",
                tool_name="search_budgets",
                input_summary=f"query={query!r}",
                call=_search,
                summarize_result=lambda chunks: f"{len(chunks)} historical chunk(s) found",
            )
            contributions.append(contribution)

            for chunk in chunks or []:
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

    return {"budget_matches": matches, "agent_contributions": contributions}


async def estimate_generator(state: SupervisorState) -> dict:
    """calculate_estimate over the accumulated budget_matches. Only tool: calculate_estimate."""
    amounts_by_component: dict[str, list[float]] = {c["name"]: [] for c in state["components"]}
    for match in state["budget_matches"]:
        amounts_by_component.setdefault(match["component"], []).append(match["amount"])

    args = {
        "components": [
            {"name": name, "reference_amounts": amounts}
            for name, amounts in amounts_by_component.items()
        ]
    }

    estimate, contribution = await guarded_dispatch(
        agent="estimate_generator",
        tool_name="calculate_estimate",
        input_summary=f"{len(args['components'])} component(s)",
        call=lambda: _calculate_estimate(args),
        summarize_result=lambda est: est["summary"],
    )
    return {"estimate": estimate, "agent_contributions": [contribution]}


async def coherence_validator(state: SupervisorState) -> dict:
    """validate_estimate over the generated estimate. Only tool: validate_estimate."""
    validation, contribution = await guarded_dispatch(
        agent="coherence_validator",
        tool_name="validate_estimate",
        input_summary=f"estimate total_hours={state['estimate']['total_hours'] if state['estimate'] else None}",
        call=lambda: _validate_estimate({"estimate": state["estimate"]}),
        summarize_result=lambda v: f"valid={v['valid']} confidence={v['confidence']}",
    )
    return {
        "validation": validation,
        "confidence": validation["confidence"] if validation else 0.0,
        "agent_contributions": [contribution],
    }
