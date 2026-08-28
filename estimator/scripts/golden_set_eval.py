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
    # Session 11, Parte 2.1: reference estimate for RAGAS's ground_truth input.
    # Written in Spanish (the golden set's prose is allowed to be, per the
    # exercise) directly off the real historical hours in the relevant
    # budget(s) above — the same precedent-based reasoning an expert would
    # actually use, not an independently invented number.
    ground_truth: str = ""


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
        ground_truth=(
            "Estimación esperada (~720h), basada en el precedente BUD-2023-003: "
            "catálogo de producto (~180h), carrito y checkout con múltiples pasarelas "
            "de pago (~200h), búsqueda full-text con filtros facetados (~140h), motor "
            "de precios dinámicos y promociones (~120h), y storefront React con SSR/SEO "
            "(~80h)."
        ),
    ),
    GoldenQuery(
        label="mobile banking auth",
        query=(
            "Mobile banking application requiring OAuth 2.0 authentication, "
            "PSD2 compliance and secure API access for European customers."
        ),
        relevant_budget_ids={"BUD-2024-001"},
        ground_truth=(
            "Estimación esperada (~480h), basada en el precedente BUD-2024-001: "
            "backend de autenticación OAuth 2.0 (~120h), servicio de iniciación de "
            "pagos PSD2 (~200h), notificaciones push (~80h) y auditoría/reporting de "
            "cumplimiento normativo (~80h)."
        ),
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
        ground_truth=(
            "Estimación esperada (~380-420h), apoyada en dos precedentes con el mismo "
            "patrón (ingesta de sensores + modelo predictivo): BUD-2024-003 (planta "
            "industrial: ingesta MQTT ~120h, detección de anomalías ~160h, dashboard "
            "~80h, informes ~40h) y BUD-2022-008 (agro: ingesta de sensores de suelo "
            "~100h, modelo de predicción de cosecha ~160h, recomendación de riego "
            "~80h, gestión de parcelas ~40h)."
        ),
    ),
    GoldenQuery(
        label="SaaS event risk-scoring",
        query=(
            "B2B SaaS product that ingests large volumes of event or log data and "
            "surfaces real-time risk scores or alerts to business users."
        ),
        relevant_budget_ids={"BUD-2024-005", "BUD-2024-008"},
        ground_truth=(
            "Estimación esperada (~500-680h), apoyada en dos precedentes con el mismo "
            "patrón (ingesta de eventos/logs + modelo de riesgo + alertas): "
            "BUD-2024-005 (analítica SaaS: ingesta de eventos ~160h, modelo de "
            "predicción de churn ~200h, visualización de métricas ~120h, alertas "
            "~80h) y BUD-2024-008 (SIEM: ingesta y normalización de logs ~200h, motor "
            "de correlación de amenazas ~240h, automatización SOAR ~160h, dashboard "
            "de operaciones de seguridad ~80h)."
        ),
    ),
    GoldenQuery(
        label="fleet GPS tracking",
        query=(
            "Platform to track a delivery fleet in real time with GPS and optimise "
            "routes for last-mile delivery efficiency."
        ),
        relevant_budget_ids={"BUD-2023-004"},
        ground_truth=(
            "Estimación esperada (~640h), basada en el precedente BUD-2023-004: "
            "ingesta de datos GPS (~160h), motor de optimización de rutas (~240h), "
            "backend de la app móvil del conductor (~120h) e informes/analítica de "
            "KPIs (~120h)."
        ),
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
