from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field


class ClientMetadata(BaseModel):
    name: str
    sector: Literal[
        "finance",
        "healthcare",
        "e-commerce",
        "industrial",
        "education",
        "logistics",
        "retail",
        "saas",
        "media",
        "other",
    ]
    country: str


class BudgetComponent(BaseModel):
    component_id: str
    name: str
    description: str
    tech_stack: list[str]
    estimated_hours: int
    complexity: Literal["low", "medium", "high"]
    dependencies: list[str] = Field(default_factory=list)


class Budget(BaseModel):
    budget_id: str
    client_metadata: ClientMetadata
    project_summary: str
    main_technology: str
    year: int
    total_estimated_hours: int
    components: list[BudgetComponent]


class Chunk(BaseModel):
    chunk_id: str
    text: str
    metadata: dict
    token_count: int


class EmbeddedChunk(Chunk):
    embedding: list[float]


class IngestRequest(BaseModel):
    """One document per request — Session 8 persists instead of returning
    raw vectors, so there's no more value in batching several budgets into
    a single call."""

    source_path: str = Field(description="Stable identifier used to detect re-ingestion.")
    document_type: str
    content: Budget


class IngestResponse(BaseModel):
    document_id: int
    chunks_created: int
    embedding_dimension: int
    ingestion_time_ms: int


class SearchRequest(BaseModel):
    query: str = Field(min_length=1)
    k: int = Field(default=5, ge=1, le=50)
    # Session 10: independent toggles, reproducible per-request without
    # touching code — the four configurations of the golden-set evaluation
    # are just the four (search_mode, rerank) combinations.
    search_mode: Literal["vector", "hybrid"] = Field(
        default="vector", description="'vector' (Session 08 baseline) or 'hybrid' (RRF-fused with lexical)."
    )
    rerank: bool = Field(
        default=False, description="Recall-then-rerank with the cross-encoder (Session 10, Paso 3)."
    )


class SearchResult(BaseModel):
    chunk_id: int
    document_id: int
    chunk_type: str
    content: str
    # A single cosine distance only means something for pure vector search.
    # Hybrid mode ranks by fused RRF score (not a distance), and reranked
    # results are ordered by cross-encoder score — both leave this None
    # rather than reporting a number that would misleadingly imply a
    # comparable distance metric.
    distance: float | None = None
    metadata: dict


class SearchResponse(BaseModel):
    query: str
    k: int
    search_mode: str
    rerank: bool
    search_time_ms: int
    timing_ms: dict[str, int] = Field(default_factory=dict)
    results: list[SearchResult]
