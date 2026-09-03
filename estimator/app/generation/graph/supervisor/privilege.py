"""Minimum-privilege tool dispatch for the Session 14 specialist agents
(Nivel 1's allowlist, Nivel 3's enforcement + audit).

Splitting Session 12's two tools (now three, with ``validate_estimate``)
across four narrow agents isn't just tidiness — the exercise's own premise
is that a model choosing among fewer options makes fewer wrong choices. This
module makes the allowlist the actual mechanism, not documentation:
``guarded_dispatch`` checks it BEFORE a tool call is attempted, and every
attempt — allowed or denied — becomes one auditable
:class:`~app.generation.graph.supervisor.state.AgentContribution`.
"""

from __future__ import annotations

import inspect
from typing import Any, Awaitable, Callable

import structlog

from app.generation.graph.supervisor.state import AgentContribution

log = structlog.get_logger()

# None => this agent has no tool access at all (requirements_extractor,
# supervisor). A real allowlist, not a convention: guarded_dispatch is the
# only path a tool call can take, and it consults exactly this table.
AGENT_PRIVILEGES: dict[str, str | None] = {
    "requirements_extractor": None,
    "budget_searcher": "search_budgets",
    "estimate_generator": "calculate_estimate",
    "coherence_validator": "validate_estimate",
    "supervisor": None,
}


class PrivilegeViolation(Exception):
    def __init__(self, agent: str, tool: str) -> None:
        super().__init__(f"{agent} is not privileged to call {tool}")
        self.agent = agent
        self.tool = tool


def is_allowed(agent: str, tool: str) -> bool:
    return AGENT_PRIVILEGES.get(agent) == tool


async def guarded_dispatch(
    *,
    agent: str,
    tool_name: str,
    input_summary: str,
    call: Callable[[], Any | Awaitable[Any]],
    summarize_result: Callable[[Any], str] = repr,
) -> tuple[Any | None, AgentContribution]:
    """Check privilege, then call — never the other way round.

    ``call`` is a zero-arg thunk (sync or async) that actually performs the
    tool call; it is only ever invoked if the privilege check passes, so a
    denied call never reaches ``dispatch_tool`` at all. Returns
    ``(result, contribution)`` — ``result`` is ``None`` on denial or error;
    the caller folds ``contribution`` into its state update either way, so
    denials and failures are as visible in the trace as successes.
    """
    if not is_allowed(agent, tool_name):
        log.warning("agent_privilege_denied", agent=agent, tool=tool_name)
        contribution = AgentContribution(
            agent=agent,
            action=tool_name,
            input_summary=input_summary,
            outcome="denied",
            result_summary=f"{agent} is not privileged to call {tool_name}",
        )
        return None, contribution

    try:
        result = call()
        if inspect.isawaitable(result):
            result = await result
    except Exception as exc:  # noqa: BLE001 — surfaced as an audited outcome, not a crash
        log.error("agent_action_failed", agent=agent, tool=tool_name, error=str(exc)[:300])
        contribution = AgentContribution(
            agent=agent,
            action=tool_name,
            input_summary=input_summary,
            outcome="error",
            result_summary=f"{type(exc).__name__}: {exc}"[:300],
        )
        return None, contribution

    log.info("agent_action", agent=agent, tool=tool_name, outcome="ok")
    contribution = AgentContribution(
        agent=agent,
        action=tool_name,
        input_summary=input_summary,
        outcome="ok",
        result_summary=summarize_result(result)[:300],
    )
    return result, contribution
