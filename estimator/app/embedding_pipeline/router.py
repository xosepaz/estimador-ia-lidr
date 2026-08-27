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
from app.dependencies import get_reranker
from app.generation.rag.retrieval.pipeline import retrieve
from app.generation.rag.retrieval.reranker import CrossEncoderReranker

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
    reranker: CrossEncoderReranker = Depends(get_reranker),
) -> SearchResponse:
    """Embed the query and return the k best chunks.

    ``search_mode`` and ``rerank`` (Session 10) are independent request-time
    toggles over ``app.generation.rag.retrieval.pipeline.retrieve`` — vector
    search alone has no vector index yet (deliberate — see README): with it
    off, this is a sequential scan over ``chunks.embedding``, acceptable at
    this corpus size and the explicit baseline the live session measures the
    HNSW index against.
    """
    t0 = time.perf_counter()

    embedder = OpenAIEmbedder()
    query_vector = embedder.embed_one(request.query)

    chunks, timing_ms = await retrieve(
        session,
        query_text=request.query,
        query_vector=query_vector,
        k=request.k,
        search_mode=request.search_mode,
        rerank=request.rerank,
        reranker=reranker,
    )

    search_time_ms = int((time.perf_counter() - t0) * 1000)
    log.info(
        "search_complete",
        query_chars=len(request.query),
        k=request.k,
        search_mode=request.search_mode,
        rerank=request.rerank,
        results=len(chunks),
        search_time_ms=search_time_ms,
        **timing_ms,
    )
    return SearchResponse(
        query=request.query,
        k=request.k,
        search_mode=request.search_mode,
        rerank=request.rerank,
        search_time_ms=search_time_ms,
        timing_ms=timing_ms,
        results=[
            SearchResult(
                chunk_id=chunk.chunk_id,
                document_id=chunk.document_id,
                chunk_type=chunk.chunk_type,
                content=chunk.content,
                distance=chunk.distance,
                metadata=chunk.metadata,
            )
            for chunk in chunks
        ],
    )
