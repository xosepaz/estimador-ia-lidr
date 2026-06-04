import structlog
from fastapi import APIRouter, HTTPException

from app.embedding_pipeline.chunker import JSONStructuralChunker
from app.embedding_pipeline.embedder import COST_PER_MILLION_TOKENS_USD, OpenAIEmbedder
from app.embedding_pipeline.schemas import IngestRequest, IngestResponse

router = APIRouter(prefix="/embeddings", tags=["embeddings"])
log = structlog.get_logger()


@router.post("/ingest", response_model=IngestResponse)
async def ingest_budgets(request: IngestRequest) -> IngestResponse:
    """Chunk budgets structurally and return embedded vectors for each component."""
    try:
        chunker = JSONStructuralChunker()
        chunks = chunker.chunk(request.budgets)

        embedder = OpenAIEmbedder()
        embedded_chunks = embedder.embed_many(chunks)

        total_tokens = sum(c.token_count for c in chunks)
        stats = {
            "total_budgets": len(request.budgets),
            "total_chunks": len(embedded_chunks),
            "total_tokens": total_tokens,
            "estimated_cost_usd": round(
                (total_tokens / 1_000_000) * COST_PER_MILLION_TOKENS_USD, 6
            ),
        }
        log.info("ingest_complete", **stats)
        return IngestResponse(chunks=embedded_chunks, stats=stats)

    except Exception as exc:
        log.error("ingest_failed", error=str(exc))
        raise HTTPException(status_code=500, detail="Embedding pipeline failed") from exc
