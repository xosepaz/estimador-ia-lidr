"""POST /api/v1/estimate — typed input, validated structured output.

Error handling mapping:

- ``InputGuardrailViolation`` → HTTP 400 with ``{reason, message}`` so the cliente
  can render a clear actionable message (the regex caught a prompt injection,
  PII, or moderation flagged the content).
- Anything else from the pipeline → HTTP 502 (the LLM upstream failed,
  including ``InstructorRetryException`` when the model couldn't satisfy
  validators within ``max_retries``).
"""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator

import structlog
import tiktoken
from fastapi import APIRouter, Depends, HTTPException
from openai import OpenAI
from sse_starlette.sse import EventSourceResponse

from app.dependencies import get_estimation_service, get_llm_wrapper, get_openai_client
from app.guardrails.input import InputGuardrailViolation, check_input
from app.prompts.loader import render_estimation_examples, render_estimation_prompt
from app.schemas.estimation import EstimationRequest, EstimationResponse, StreamEstimationRequest
from app.services.estimation import EstimationService
from app.services.llm_wrapper import LLMWrapper

log = structlog.get_logger()

router = APIRouter(prefix="/api/v1", tags=["estimations"])

# Placeholder request used only to render the read-only sidebar preview of the
# chat's system prompt (GET /estimate/context). ``description`` is never used
# by system.j2 — only user.j2 needs it, and that half is discarded here.
_CONTEXT_PREVIEW_REQUEST = StreamEstimationRequest(
    description="Paste a meeting transcription to generate a live estimation."
)


def _count_tokens(text: str, *, model: str) -> int:
    """Approximate token count for the sidebar metrics panel.

    Not the provider-reported usage (LiteLLM doesn't reliably surface usage
    on streamed responses across providers) — good enough for a UI estimate.
    """
    try:
        encoding = tiktoken.encoding_for_model(model)
    except KeyError:
        encoding = tiktoken.get_encoding("cl100k_base")
    return len(encoding.encode(text))


@router.post("/estimate", response_model=EstimationResponse)
def create_estimation(
    request: EstimationRequest,
    service: EstimationService = Depends(get_estimation_service),
) -> EstimationResponse:
    """Run the full estimation pipeline and return the structured response."""
    log.info(
        "estimation_request_received",
        project_type=request.project_type.value,
        detail_level=request.detail_level.value,
        output_format=request.output_format.value,
        description_chars=len(request.description),
    )

    try:
        return service.estimate(request)
    except InputGuardrailViolation as exc:
        log.info(
            "estimation_blocked_by_input_guardrail",
            reason=exc.reason,
            message=exc.message,
        )
        raise HTTPException(
            status_code=400, detail={"reason": exc.reason, "message": exc.message}
        ) from exc
    except Exception as exc:
        log.error(
            "estimation_endpoint_error",
            error=str(exc)[:400],
            error_type=type(exc).__name__,
        )
        raise HTTPException(status_code=502, detail="Upstream LLM call failed") from exc


@router.get("/estimate/context")
def get_estimation_context() -> dict:
    """Read-only view of the chat's system prompt and static CAG examples.

    Feeds the Streamlit sidebar (Nivel 3): the exact system prompt the chat
    uses (same defaults as ``StreamEstimationRequest``, minus the JSON-schema
    block) and the static example estimations injected via ``examples.j2``.
    """
    system_prompt, _ = render_estimation_prompt(_CONTEXT_PREVIEW_REQUEST, structured_output=False)
    return {
        "system_prompt": system_prompt,
        "static_context": render_estimation_examples(),
    }


@router.post("/estimate/stream")
async def create_estimation_stream(
    request: StreamEstimationRequest,
    wrapper: LLMWrapper = Depends(get_llm_wrapper),
    openai_client: OpenAI | None = Depends(get_openai_client),
) -> EventSourceResponse:
    """Stream a free-text estimation token by token, for the Streamlit chat demo.

    Intentionally simpler than ``POST /estimate``: it skips Instructor's
    structured validation, since partial JSON tokens aren't renderable and
    the whole point here is visible streaming. Same input guardrails and the
    same ``render_estimation_prompt`` system prompt as the typed endpoint.
    """
    try:
        check_input(request.description, openai_client=openai_client)
    except InputGuardrailViolation as exc:
        log.info(
            "estimation_stream_blocked_by_input_guardrail",
            reason=exc.reason,
            message=exc.message,
        )
        raise HTTPException(
            status_code=400, detail={"reason": exc.reason, "message": exc.message}
        ) from exc

    system_prompt, user_prompt = render_estimation_prompt(request, structured_output=False)

    async def event_generator() -> AsyncIterator[dict]:
        loop = asyncio.get_running_loop()
        chunks = wrapper.complete_stream(system_prompt=system_prompt, user_message=user_prompt)
        full_response = ""
        t0 = time.perf_counter()

        def _next_chunk() -> str | None:
            try:
                return next(chunks)
            except StopIteration:
                return None

        try:
            while True:
                chunk = await loop.run_in_executor(None, _next_chunk)
                if chunk is None:
                    break
                full_response += chunk
                yield {"event": "token", "data": chunk}
            metrics = {
                "model": wrapper.primary_model,
                "input_tokens": _count_tokens(
                    system_prompt + user_prompt, model=wrapper.primary_model
                ),
                "output_tokens": _count_tokens(full_response, model=wrapper.primary_model),
                "latency_ms": int((time.perf_counter() - t0) * 1000),
            }
            yield {"event": "meta", "data": json.dumps(metrics)}
            yield {"event": "done", "data": "[DONE]"}
        except Exception as exc:
            log.error(
                "estimate_stream_failed", error=str(exc)[:400], error_type=type(exc).__name__
            )
            yield {"event": "error", "data": str(exc)[:400]}

    return EventSourceResponse(event_generator())
