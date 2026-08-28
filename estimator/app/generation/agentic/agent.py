"""Session 12 — a hand-rolled agent loop over the Responses API.

No framework. The loop is driven by hand exactly so that every reasoning /
action / observation step is visible and capturable — that visibility is
half the point of the exercise, and an internal agentic loop (letting the
API chain tool calls on its own) would hide it.

The loop:
  1. Call responses.create with the transcript + tools.
  2. Scan response.output for function_call items. None => the model is
     done; return its final text.
  3. Execute each tool call, wrap the result as a function_call_output
     (same call_id), append a trace step (reasoning + action + observation).
  4. Call responses.create again with previous_response_id chaining in the
     tool outputs as input. Go to 2.
  5. A max_iterations safeguard breaks the loop even if the model never
     naturally stops calling tools.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

from openai import OpenAI
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.generation.agentic.tools import TOOLS, calculate_estimate, search_budgets

# Safeguard in addition to the loop's natural termination (no more
# function_call items) — never let a misbehaving model spin forever.
MAX_ITERATIONS = 8

SYSTEM_PROMPT = """You are a senior software estimator working from a raw client meeting \
transcript. Your job is to produce a structured, itemised effort estimate.

Method — follow it exactly, in order:
1. Read the transcript and decompose the project into its distinct components. A \
component is a piece of work that would be scoped, searched for precedent, and costed \
independently of the others (e.g. a backend, a mobile app, a third-party integration, an \
analytics dashboard). Do not split one component into sub-parts, and do not merge \
genuinely unrelated components into one — a transcript describing several unrelated \
pieces of work has several components, not one.
2. For EACH component you identified, call search_budgets with a query describing that \
one component, to find historical precedent. Call it once per component, never trying \
to cover more than one component in a single search.
3. Once you have gathered reference amounts for every component (including components \
where search_budgets found nothing — pass an empty list for those rather than skipping \
them), call calculate_estimate exactly once with the full set of components and their \
reference amounts.
4. Present the final estimate to the user in plain text: the per-component breakdown and \
the total, using exactly the numbers calculate_estimate returned. Never recompute or \
adjust those numbers yourself, and never invent an hours figure for anything — only \
calculate_estimate produces numbers, and only from what search_budgets found.
"""


@dataclass
class TraceStep:
    step: int
    reasoning: str
    action: str
    observation: str

    def render(self) -> str:
        return (
            f"STEP {self.step}\n"
            f"reasoning: {self.reasoning or '(no reasoning summary emitted)'}\n"
            f"action: {self.action}\n"
            f"observation: {self.observation}\n"
        )


@dataclass
class AgentResult:
    final_text: str
    trace: list[TraceStep] = field(default_factory=list)
    iterations: int = 0

    def render_trace(self) -> str:
        return "\n".join(step.render() for step in self.trace)


def _extract_reasoning_summary(response: Any) -> str:
    """Pull the human-readable reasoning summary text out of a response, if any."""
    parts = []
    for item in response.output:
        if getattr(item, "type", None) == "reasoning":
            for summary_part in getattr(item, "summary", None) or []:
                text = getattr(summary_part, "text", None)
                if text:
                    parts.append(text)
    return " ".join(parts)


def _format_observation(tool_name: str, result: dict) -> str:
    if tool_name == "search_budgets":
        items = result.get("items", [])
        if not items:
            return "0 historical items found."
        lines = [f"{len(items)} historical item(s) found:"]
        lines += [
            f"  - budget {item.get('budget_id')}: {item.get('amount_hours')}h "
            f"({item.get('sector')}) — {(item.get('excerpt') or '')[:80]}"
            for item in items
        ]
        return "\n".join(lines)
    if tool_name == "calculate_estimate":
        return result.get("summary", json.dumps(result))
    return json.dumps(result)


async def _execute_tool_call(session: AsyncSession, call: Any) -> dict:
    args = json.loads(call.arguments)
    if call.name == "search_budgets":
        return await search_budgets(session, args)
    if call.name == "calculate_estimate":
        return calculate_estimate(args)
    return {"error": f"unknown tool {call.name!r}"}


async def run_agent(
    session: AsyncSession,
    *,
    transcript: str,
    model: str = "gpt-5",
    reasoning_effort: str = "medium",
    max_iterations: int = MAX_ITERATIONS,
    client: OpenAI | None = None,
) -> AgentResult:
    """Run the agent loop over ``transcript`` and return the final estimate + trace."""
    settings = get_settings()
    active_client = client or OpenAI(api_key=settings.OPENAI_API_KEY)

    response = active_client.responses.create(
        model=model,
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": transcript},
        ],
        tools=TOOLS,
        reasoning={"effort": reasoning_effort, "summary": "auto"},
    )

    trace: list[TraceStep] = []
    step = 0

    while True:
        function_calls = [
            item for item in response.output if getattr(item, "type", None) == "function_call"
        ]
        if not function_calls:
            break  # No more tool calls: this is the model's final answer.

        step += 1
        if step > max_iterations:
            raise RuntimeError(f"Agent exceeded max_iterations={max_iterations} without terminating")

        reasoning_summary = _extract_reasoning_summary(response)
        tool_outputs = []
        actions = []
        observations = []

        for call in function_calls:
            result = await _execute_tool_call(session, call)
            observation = _format_observation(call.name, result)
            actions.append(f"{call.name}({call.arguments})")
            observations.append(observation)
            tool_outputs.append(
                {
                    "type": "function_call_output",
                    "call_id": call.call_id,
                    "output": json.dumps(result),
                }
            )

        trace.append(
            TraceStep(
                step=step,
                reasoning=reasoning_summary,
                action="; ".join(actions),
                observation="\n".join(observations),
            )
        )

        response = active_client.responses.create(
            model=model,
            previous_response_id=response.id,
            input=tool_outputs,
            tools=TOOLS,
            reasoning={"effort": reasoning_effort, "summary": "auto"},
        )

    return AgentResult(final_text=response.output_text, trace=trace, iterations=step)
