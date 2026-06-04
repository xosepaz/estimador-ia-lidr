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
    budgets: list[Budget]


class IngestResponse(BaseModel):
    chunks: list[EmbeddedChunk]
    stats: dict
