import time

import structlog
from fastapi import APIRouter, Depends, HTTPException
from fastapi.responses import JSONResponse
from sqlalchemy import select
from sqlalchemy.ext.asyncio import AsyncSession

from app.db.models import EMBEDDING_DIMENSIONS
from app.db.models import Chunk as ChunkRow
from app.db.models import Document
from app.db.session import get_db_session
from app.embedding_pipeline.chunker import JSONStructuralChunker
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.embedding_pipeline.schemas import (
    IngestRequest,
    IngestResponse,
    SearchRequest,
    SearchResponse,
    SearchResult,
)

router = APIRouter(prefix="/embeddings", tags=["embeddings"])
log = structlog.get_logger()

# One budget component = one chunk (see JSONStructuralChunker) — the only
# chunk_type this pipeline produces so far.
BUDGET_COMPONENT_CHUNK_TYPE = "budget_component"


@router.post("/ingest", response_model=IngestResponse)
async def ingest_budget(
    request: IngestRequest,
    session: AsyncSession = Depends(get_db_session),
) -> IngestResponse | JSONResponse:
    """Chunk, embed and persist one budget document in a single transaction.

    A failure in the embedder (network, rate limit exhausted) must not leave
    a document row with no chunks: the document insert and all chunk inserts
    share one transaction, committed only after the embedder call succeeds.
    """
    t0 = time.perf_counter()

    existing_id = await session.scalar(
        select(Document.id).where(Document.source_path == request.source_path)
    )
    if existing_id is not None:
        log.info("ingest_duplicate_source_path", source_path=request.source_path)
        return JSONResponse(
            status_code=409,
            content={"detail": "Document already ingested", "document_id": existing_id},
        )

    document = Document(source_path=request.source_path, document_type=request.document_type)
    session.add(document)

    try:
        await session.flush()  # assign document.id without ending the transaction

        chunker = JSONStructuralChunker()
        chunks = chunker.chunk([request.content])

        embedder = OpenAIEmbedder()
        embedded_chunks = embedder.embed_many(chunks)

        session.add_all(
            ChunkRow(
                document_id=document.id,
                chunk_type=BUDGET_COMPONENT_CHUNK_TYPE,
                content=c.text,
                embedding=c.embedding,
                chunk_metadata=c.metadata,
            )
            for c in embedded_chunks
        )
        await session.commit()
    except Exception as exc:
        await session.rollback()
        log.error("ingest_failed", source_path=request.source_path, error=str(exc)[:400])
        raise HTTPException(status_code=500, detail="Embedding pipeline failed") from exc

    ingestion_time_ms = int((time.perf_counter() - t0) * 1000)
    log.info(
        "ingest_complete",
        document_id=document.id,
        chunks_created=len(embedded_chunks),
        ingestion_time_ms=ingestion_time_ms,
    )
    return IngestResponse(
        document_id=document.id,
        chunks_created=len(embedded_chunks),
        embedding_dimension=EMBEDDING_DIMENSIONS,
        ingestion_time_ms=ingestion_time_ms,
    )


@router.post("/search", response_model=SearchResponse)
async def search_chunks(
    request: SearchRequest,
    session: AsyncSession = Depends(get_db_session),
) -> SearchResponse:
    """Embed the query and return the k nearest chunks by cosine distance.

    No vector index yet (deliberate — see README): this is a sequential scan
    over ``chunks.embedding``, acceptable at this corpus size and the
    explicit baseline the live session measures the HNSW index against.
    """
    t0 = time.perf_counter()

    embedder = OpenAIEmbedder()
    query_vector = embedder.embed_one(request.query)

    stmt = (
        select(
            ChunkRow.id,
            ChunkRow.document_id,
            ChunkRow.chunk_type,
            ChunkRow.content,
            ChunkRow.chunk_metadata,
            ChunkRow.embedding.cosine_distance(query_vector).label("distance"),
        )
        .order_by(ChunkRow.embedding.cosine_distance(query_vector))
        .limit(request.k)
    )
    rows = (await session.execute(stmt)).all()

    search_time_ms = int((time.perf_counter() - t0) * 1000)
    log.info(
        "search_complete",
        query_chars=len(request.query),
        k=request.k,
        results=len(rows),
        search_time_ms=search_time_ms,
    )
    return SearchResponse(
        query=request.query,
        k=request.k,
        search_time_ms=search_time_ms,
        results=[
            SearchResult(
                chunk_id=row.id,
                document_id=row.document_id,
                chunk_type=row.chunk_type,
                content=row.content,
                distance=row.distance,
                metadata=row.chunk_metadata,
            )
            for row in rows
        ],
    )
