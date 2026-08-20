"""Streamlit chat UI for the estimator.

Streamlit acts as an HTTP client of the FastAPI service: it POSTs to
``/api/v1/estimate/stream`` and renders the SSE chunks live with a
placeholder + delta pattern. The endpoint URL is read from
``ESTIMATOR_API_BASE_URL`` (loaded from the same ``.env`` as the API), so the
same UI works against a local uvicorn or against docker-compose.
"""

from __future__ import annotations

import json
import os
from collections.abc import Iterator

import httpx
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("ESTIMATOR_API_BASE_URL", "http://localhost:8000")
STREAM_ENDPOINT = f"{API_BASE_URL.rstrip('/')}/api/v1/estimate/stream"
CONTEXT_ENDPOINT = f"{API_BASE_URL.rstrip('/')}/api/v1/estimate/context"

st.set_page_config(page_title="Software Estimator", page_icon="📊")
st.title("Software Estimator")
st.caption(
    "Paste a meeting transcription. The answer streams token by token from the "
    "FastAPI service over Server-Sent Events."
)


def stream_estimation(description: str, meta_out: dict) -> Iterator[str]:
    """POST to the SSE endpoint and yield text chunks as they arrive.

    Per the SSE spec, a single message with internal newlines is serialised as
    multiple ``data:`` lines, and the client must join them with ``\\n`` to
    reconstruct the original payload. A blank line terminates the message.

    ``meta_out`` is filled in-place with the last-call metrics event (model,
    token counts, latency) so the caller can read it after the generator is
    exhausted — a generator can only ever yield one kind of value, and here
    that's the visible text chunks.
    """
    payload = {"description": description}
    with httpx.stream(
        "POST",
        STREAM_ENDPOINT,
        json=payload,
        timeout=httpx.Timeout(120.0, connect=10.0),
        headers={"Accept": "text/event-stream"},
    ) as response:
        if response.status_code >= 400:
            response.read()
            response.raise_for_status()
        current_event = "token"
        data_lines: list[str] = []
        for raw_line in response.iter_lines():
            if raw_line == "":
                if data_lines:
                    payload_text = "\n".join(data_lines)
                    data_lines = []
                    if current_event == "token":
                        yield payload_text
                    elif current_event == "meta":
                        try:
                            meta_out.update(json.loads(payload_text))
                        except json.JSONDecodeError:
                            pass
                    elif current_event == "error":
                        yield f"\n\n[error] {payload_text}"
                    elif current_event == "done":
                        return
                current_event = "token"
                continue
            if raw_line.startswith("event:"):
                current_event = raw_line[6:].strip()
            elif raw_line.startswith("data:"):
                # The SSE spec defines exactly one space after `data:` as
                # framing, not payload — preserve any further whitespace.
                data_lines.append(
                    raw_line[6:] if raw_line.startswith("data: ") else raw_line[5:]
                )


@st.cache_data(ttl=300)
def fetch_context() -> dict | None:
    """Read-only system prompt + static CAG examples for the sidebar (Nivel 3)."""
    try:
        response = httpx.get(CONTEXT_ENDPOINT, timeout=httpx.Timeout(10.0))
        response.raise_for_status()
        return response.json()
    except httpx.HTTPError:
        return None


if "messages" not in st.session_state:
    st.session_state.messages = []
if "last_call_metrics" not in st.session_state:
    st.session_state.last_call_metrics = None

for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Paste your meeting transcription here..."):
    st.session_state.messages.append({"role": "user", "content": prompt})
    with st.chat_message("user"):
        st.markdown(prompt)

    with st.chat_message("assistant"):
        placeholder = st.empty()
        full_response = ""
        metrics: dict = {}
        try:
            for chunk in stream_estimation(prompt, metrics):
                full_response += chunk
                placeholder.markdown(full_response + "▍")
            placeholder.markdown(full_response)
            if metrics:
                st.session_state.last_call_metrics = metrics
        except httpx.HTTPStatusError as exc:
            full_response = f"Service returned {exc.response.status_code}: {exc.response.text}"
            placeholder.error(full_response)
        except httpx.HTTPError as exc:
            full_response = f"Could not reach the estimator at `{STREAM_ENDPOINT}`: {exc}"
            placeholder.error(full_response)
        response = full_response

    st.session_state.messages.append({"role": "assistant", "content": response})


with st.sidebar:
    st.header("Service")
    st.code(STREAM_ENDPOINT, language="text")
    primary = os.getenv("PRIMARY_MODEL", "gpt-4o-mini")
    fallback = os.getenv("FALLBACK_MODEL", "claude-haiku-4-5-20251001")
    st.markdown(f"**Primary model:** `{primary}`")
    st.markdown(f"**Fallback model:** `{fallback}`")
    st.markdown(f"**Cache TTL:** `{os.getenv('CACHE_TTL', '86400')}s`")
    if st.button("Clear chat history"):
        st.session_state.messages = []
        st.session_state.last_call_metrics = None
        st.rerun()

    st.divider()
    st.header("CAG context")
    context = fetch_context()
    if context is None:
        st.warning("Could not load context from the estimator service.")
    else:
        with st.expander("Active system prompt"):
            st.text_area(
                "system_prompt",
                value=context["system_prompt"],
                height=300,
                disabled=True,
                label_visibility="collapsed",
            )
        with st.expander("Static context (CAG examples)"):
            st.text_area(
                "static_context",
                value=context["static_context"],
                height=300,
                disabled=True,
                label_visibility="collapsed",
            )

    st.divider()
    st.header("Last call metrics")
    metrics = st.session_state.last_call_metrics
    if metrics is None:
        st.caption("No calls yet — send a message to see metrics here.")
    else:
        st.markdown(f"**Model:** `{metrics['model']}`")
        col1, col2 = st.columns(2)
        col1.metric("Input tokens", metrics["input_tokens"])
        col2.metric("Output tokens", metrics["output_tokens"])
        st.metric("Response time", f"{metrics['latency_ms'] / 1000:.1f}s")
