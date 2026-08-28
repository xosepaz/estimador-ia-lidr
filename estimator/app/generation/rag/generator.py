"""RAG-grounded estimate generator using OpenAI's Responses API (Session 11).

Retrieves context via the Session 10 hybrid+rerank retriever, then asks the
model for a structured ``Estimate`` whose every line cites the retrieved
chunk(s) it's grounded in. Session 9's live-session query reformulation,
expansion, multi-index routing and temporal filtering are out of scope for
this repo (that live session was never run here — see
``arquitectura-actual.md``): this generator consumes whatever
``search_mode``/``rerank`` the Session 10 retriever returns, nothing more.
"""

from __future__ import annotations

from dataclasses import dataclass

from openai import OpenAI
from sqlalchemy.ext.asyncio import AsyncSession

from app.config import get_settings
from app.embedding_pipeline.embedder import OpenAIEmbedder
from app.generation.rag.retrieval.pipeline import RetrievedChunk, retrieve
from app.generation.rag.retrieval.reranker import CrossEncoderReranker
from app.generation.rag.schemas import Estimate

GENERATION_MODEL = "gpt-4o-mini"

SYSTEM_PROMPT = """You are a senior software estimator. You produce a line-by-line \
effort estimate for the described project, grounded ONLY in the historical budget \
excerpts provided as context below.

Rules, no exceptions:
- Every line item must be attributed to one or more of the provided chunks by their \
exact chunk_id. Never invent a chunk_id, and never cite a chunk_id that is not listed \
in the context below.
- The `evidence` field must be a verbatim span or figure copied from the cited chunk's \
text — not a paraphrase, not a summary.
- If no provided chunk gives you enough basis to size a line item, set grounded=false, \
hours=0, and leave sources empty. Do not guess a number "to be safe": an empty, honest \
line is correct; an invented one is not.
- Do not draw on any knowledge of software estimation beyond what the context below \
supports. If the context is thin, the estimate should be thin too.
"""


def _format_context(chunks: list[RetrievedChunk]) -> str:
    blocks = [
        f'<chunk id="{chunk.chunk_id}" document_id="{chunk.document_id}">\n'
        f"{chunk.content}\n"
        f"</chunk>"
        for chunk in chunks
    ]
    return "\n\n".join(blocks)


@dataclass
class GenerationResult:
    estimate: Estimate
    retrieved_chunks: list[RetrievedChunk]

    @property
    def retrieved_chunk_ids(self) -> set[str]:
        # SourceReference.chunk_id is a str (Responses API structured output
        # field); RetrievedChunk.chunk_id is the int primary key — normalise
        # to str here so verify_citations compares like with like.
        return {str(chunk.chunk_id) for chunk in self.retrieved_chunks}

    @property
    def contexts(self) -> list[str]:
        """Retrieved chunk texts, in retrieval order — the ``contexts`` RAGAS expects."""
        return [chunk.content for chunk in self.retrieved_chunks]


async def generate_estimate(
    session: AsyncSession,
    *,
    query: str,
    k: int = 5,
    search_mode: str = "vector",
    rerank: bool = False,
    reranker: CrossEncoderReranker | None = None,
    client: OpenAI | None = None,
) -> GenerationResult:
    """Retrieve context for ``query`` and generate a line-cited Estimate."""
    settings = get_settings()
    embedder = OpenAIEmbedder()
    query_vector = embedder.embed_one(query)

    chunks, _timing_ms = await retrieve(
        session,
        query_text=query,
        query_vector=query_vector,
        k=k,
        search_mode=search_mode,
        rerank=rerank,
        reranker=reranker,
    )

    active_client = client or OpenAI(api_key=settings.OPENAI_API_KEY)
    response = active_client.responses.parse(
        model=GENERATION_MODEL,
        input=[
            {"role": "system", "content": SYSTEM_PROMPT},
            {
                "role": "user",
                "content": (
                    f"Project to estimate:\n{query}\n\n"
                    f"Historical budget excerpts (context):\n{_format_context(chunks)}"
                ),
            },
        ],
        text_format=Estimate,
    )

    return GenerationResult(estimate=response.output_parsed, retrieved_chunks=chunks)
