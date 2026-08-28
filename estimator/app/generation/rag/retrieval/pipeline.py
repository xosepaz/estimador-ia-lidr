"""Session 10 retrieve() entrypoint — composes vector search, lexical search,
RRF fusion and cross-encoder reranking behind two independent toggles:

- ``search_mode``: "vector" (Session 08 baseline) or "hybrid" (Paso 2: fuses
  vector + lexical rankings via Reciprocal Rank Fusion).
- ``rerank``: off (whatever ranking search_mode produced, cut to k) or on
  (recall a wide candidate pool first, then let the cross-encoder reorder
  and cut to k — the recall-then-rerank pattern from Paso 3).

Both toggles are request-time parameters, not code branches the caller has
to pick between at import time.
"""

from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Literal

from sqlalchemy import func, select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import Chunk
from app.generation.rag.retrieval.fusion import DEFAULT_RRF_K, reciprocal_rank_fusion
from app.generation.rag.retrieval.reranker import CrossEncoderReranker

# Paso 3: wide recall pool before reranking narrows it down.
RECALL_WIDTH = 50

SearchMode = Literal["vector", "hybrid"]


@dataclass
class RetrievedChunk:
    chunk_id: int
    document_id: int
    chunk_type: str
    content: str
    metadata: dict
    # Only set for pure vector search: hybrid's fused ranking and reranked
    # results have no single comparable "distance" value.
    distance: float | None = None


async def _vector_search(
    session: AsyncSession, query_vector: list[float], limit: int
) -> list:
    stmt = (
        select(
            Chunk.id,
            Chunk.document_id,
            Chunk.chunk_type,
            Chunk.content,
            Chunk.chunk_metadata,
            Chunk.embedding.cosine_distance(query_vector).label("distance"),
        )
        .order_by(Chunk.embedding.cosine_distance(query_vector))
        .limit(limit)
    )
    return (await session.execute(stmt)).all()


async def _lexical_search(session: AsyncSession, query_text: str, limit: int) -> list:
    # websearch_to_tsquery tolerates free-form query text (quotes, "-word",
    # bare phrases) without raising on malformed operator syntax the way
    # to_tsquery would — the right choice when the query is a project
    # description, not a hand-written search expression.
    tsquery = func.websearch_to_tsquery("english", query_text)
    stmt = (
        select(
            Chunk.id,
            Chunk.document_id,
            Chunk.chunk_type,
            Chunk.content,
            Chunk.chunk_metadata,
            func.ts_rank(Chunk.content_tsv, tsquery).label("rank"),
        )
        .where(Chunk.content_tsv.op("@@")(tsquery))
        .order_by(func.ts_rank(Chunk.content_tsv, tsquery).desc())
        .limit(limit)
    )
    return (await session.execute(stmt)).all()


def _to_retrieved_chunk(row, *, distance: float | None = None) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=row.id,
        document_id=row.document_id,
        chunk_type=row.chunk_type,
        content=row.content,
        metadata=row.chunk_metadata,
        distance=distance,
    )


async def retrieve(
    session: AsyncSession,
    *,
    query_text: str,
    query_vector: list[float],
    k: int,
    search_mode: SearchMode = "vector",
    rerank: bool = False,
    recall_width: int = RECALL_WIDTH,
    rrf_k: int = DEFAULT_RRF_K,
    reranker: CrossEncoderReranker | None = None,
) -> tuple[list[RetrievedChunk], dict[str, int]]:
    """Retrieve the k best chunks for a query. Returns ``(chunks, timing_ms)``.

    ``timing_ms`` has whichever of ``vector_ms``/``lexical_ms``/``rerank_ms``
    actually ran, so callers (the golden-set runner in particular) can
    attribute latency to a specific stage instead of only seeing the total.
    """
    timing: dict[str, int] = {}
    # Reranking needs a wide pool to rescue candidates that recall ranked
    # low; without reranking there is no point recalling more than k.
    candidate_width = recall_width if rerank else k

    t0 = time.perf_counter()
    vector_rows = await _vector_search(session, query_vector, candidate_width)
    timing["vector_ms"] = int((time.perf_counter() - t0) * 1000)

    by_id = {row.id: row for row in vector_rows}

    if search_mode == "vector":
        ranking = [row.id for row in vector_rows]
    elif search_mode == "hybrid":
        t1 = time.perf_counter()
        lexical_rows = await _lexical_search(session, query_text, candidate_width)
        timing["lexical_ms"] = int((time.perf_counter() - t1) * 1000)
        for row in lexical_rows:
            by_id.setdefault(row.id, row)
        fused = reciprocal_rank_fusion(
            [[row.id for row in vector_rows], [row.id for row in lexical_rows]],
            k=rrf_k,
        )
        ranking = [chunk_id for chunk_id, _score in fused]
    else:
        raise ValueError(f"unknown search_mode: {search_mode!r}")

    # Only pure vector search (no fusion, no rerank) has one distance value
    # per chunk that's still meaningful to report back to the caller.
    report_distance = search_mode == "vector" and not rerank
    candidates = [
        _to_retrieved_chunk(
            by_id[chunk_id],
            distance=float(by_id[chunk_id].distance) if report_distance else None,
        )
        for chunk_id in ranking
        if chunk_id in by_id
    ]

    if rerank:
        t2 = time.perf_counter()
        active_reranker = reranker or CrossEncoderReranker.from_settings()
        candidates = active_reranker.rerank(
            query_text, candidates, top_n=k, text_of=lambda c: c.content
        )
        timing["rerank_ms"] = int((time.perf_counter() - t2) * 1000)
    else:
        candidates = candidates[:k]

    return candidates, timing
