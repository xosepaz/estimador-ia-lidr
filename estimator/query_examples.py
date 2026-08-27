#!/usr/bin/env python
"""Session 8 — five representative semantic-search queries against /search.

Replaces Session 7's compare.py (text-pair cosine similarity) now that the
pipeline persists chunks in Postgres/pgvector and answers real queries
instead of comparing two isolated strings.

Usage:
  # Inside container:
  docker compose run --rm estimator python query_examples.py

  # Outside container (from estimator/, with the estimator service reachable
  # at ESTIMATOR_API_BASE_URL, default http://localhost:8000):
  uv run python query_examples.py
"""

from __future__ import annotations

import os

import httpx
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("ESTIMATOR_API_BASE_URL", "http://localhost:8000")
SEARCH_ENDPOINT = f"{API_BASE_URL.rstrip('/')}/embeddings/search"

# Five angles on the same corpus, per the exercise spec:
QUERIES = [
    (
        "Direct known component",
        "REST API development with JWT authentication for financial sector",
    ),
    (
        "Semantic reformulation",
        "secure backend service with token-based access control for banking applications",
    ),
    (
        "Different domain",
        "mobile application for restaurant reservations",
    ),
    (
        "Ambiguous query",
        "integration with external system",
    ),
    (
        "Very specific query",
        "migration from monolith to microservices architecture using Kubernetes",
    ),
]

K = 5
CONTENT_PREVIEW_CHARS = 120


def run_query(label: str, query: str) -> str:
    response = httpx.post(SEARCH_ENDPOINT, json={"query": query, "k": K}, timeout=30.0)
    response.raise_for_status()
    body = response.json()

    lines = [
        f"=== {label} ===",
        f'Query: "{query}"',
        f"search_time_ms: {body['search_time_ms']}",
        "",
    ]
    for rank, result in enumerate(body["results"], start=1):
        preview = result["content"].replace("\n", " ")[:CONTENT_PREVIEW_CHARS]
        lines.append(
            f"  {rank}. chunk_id={result['chunk_id']:<5} "
            f"distance={result['distance']:.4f}  "
            f"chunk_type={result['chunk_type']}"
        )
        lines.append(f"     {preview}...")
    lines.append("")
    return "\n".join(lines)


def main() -> None:
    sections = [run_query(label, query) for label, query in QUERIES]
    output = "\n".join(sections)
    print(output)


if __name__ == "__main__":
    main()
