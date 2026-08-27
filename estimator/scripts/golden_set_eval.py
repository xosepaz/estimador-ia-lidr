#!/usr/bin/env python
"""Session 10, Paso 4 — run the golden set against the four configurations
(vector/hybrid x rerank off/on) and report precision@5 + latency.

Usage:
  uv run python scripts/golden_set_eval.py
  docker compose run --rm estimator python scripts/golden_set_eval.py

Reads ESTIMATOR_API_BASE_URL like the rest of the client scripts (default
http://localhost:8000).
"""

from __future__ import annotations

import os
import statistics
from dataclasses import dataclass

import httpx
from dotenv import load_dotenv

load_dotenv()

API_BASE_URL = os.getenv("ESTIMATOR_API_BASE_URL", "http://localhost:8000")
SEARCH_ENDPOINT = f"{API_BASE_URL.rstrip('/')}/embeddings/search"

K = 5


@dataclass
class GoldenQuery:
    label: str
    query: str
    relevant_budget_ids: set[str]


# Hand-annotated against the actual 15-budget/62-chunk corpus (data/budgets_sample.json)
# ingested in Session 08. "Relevant" = a historical budget whose project would
# genuinely inform an estimate for this query, not just same-sector coincidence.
GOLDEN_SET = [
    GoldenQuery(
        label="e-commerce marketplace",
        query=(
            "Building a multi-vendor online marketplace with product catalog, "
            "shopping cart, checkout and dynamic pricing across vendors."
        ),
        relevant_budget_ids={"BUD-2023-003"},
    ),
    GoldenQuery(
        label="mobile banking auth",
        query=(
            "Mobile banking application requiring OAuth 2.0 authentication, "
            "PSD2 compliance and secure API access for European customers."
        ),
        relevant_budget_ids={"BUD-2024-001"},
    ),
    GoldenQuery(
        label="IoT sensor monitoring",
        query=(
            "Industrial platform ingesting real-time sensor telemetry to monitor "
            "equipment and predict anomalies or failures before they happen."
        ),
        # Same technical pattern (IoT sensors -> real-time ingestion -> predictive
        # model) shows up in two different domains: factory floor and farming.
        relevant_budget_ids={"BUD-2024-003", "BUD-2022-008"},
    ),
    GoldenQuery(
        label="SaaS event risk-scoring",
        query=(
            "B2B SaaS product that ingests large volumes of event or log data and "
            "surfaces real-time risk scores or alerts to business users."
        ),
        relevant_budget_ids={"BUD-2024-005", "BUD-2024-008"},
    ),
    GoldenQuery(
        label="fleet GPS tracking",
        query=(
            "Platform to track a delivery fleet in real time with GPS and optimise "
            "routes for last-mile delivery efficiency."
        ),
        relevant_budget_ids={"BUD-2023-004"},
    ),
]

CONFIGS = [
    ("A", "vector", False),
    ("B", "hybrid", False),
    ("C", "vector", True),
    ("D", "hybrid", True),
]


def run_search(client: httpx.Client, query: str, search_mode: str, rerank: bool) -> dict:
    response = client.post(
        SEARCH_ENDPOINT,
        json={"query": query, "k": K, "search_mode": search_mode, "rerank": rerank},
        timeout=60.0,
    )
    response.raise_for_status()
    return response.json()


def precision_at_k(results: list[dict], relevant_budget_ids: set[str]) -> float:
    hits = sum(1 for r in results if r["metadata"].get("budget_id") in relevant_budget_ids)
    return hits / len(results) if results else 0.0


def main() -> None:
    with httpx.Client() as client:
        # Warm up the reranker singleton once so its one-time model-load cost
        # (~15s on first use, confirmed live) doesn't pollute config C/D timing.
        run_search(client, "warmup", "vector", True)

        per_config: dict[str, list[tuple[float, int]]] = {label: [] for label, _, _ in CONFIGS}

        print(f"{'label':<24}{'cfg':<5}{'precision@5':>12}{'latency_ms':>12}")
        for gq in GOLDEN_SET:
            for label, search_mode, rerank in CONFIGS:
                body = run_search(client, gq.query, search_mode, rerank)
                precision = precision_at_k(body["results"], gq.relevant_budget_ids)
                latency = body["search_time_ms"]
                per_config[label].append((precision, latency))
                print(f"{gq.label:<24}{label:<5}{precision:>12.2f}{latency:>12}")

        print()
        print(f"{'cfg':<5}{'mean precision@5':>18}{'median latency_ms':>20}{'mean latency_ms':>18}")
        for label, _, _ in CONFIGS:
            precisions = [p for p, _ in per_config[label]]
            latencies = [lat for _, lat in per_config[label]]
            print(
                f"{label:<5}"
                f"{statistics.mean(precisions):>18.2f}"
                f"{statistics.median(latencies):>20.0f}"
                f"{statistics.mean(latencies):>18.0f}"
            )


if __name__ == "__main__":
    main()
