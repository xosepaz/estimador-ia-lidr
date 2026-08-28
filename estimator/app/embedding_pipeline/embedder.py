import time

import structlog
from openai import OpenAI, RateLimitError

from app.config import get_settings
from app.embedding_pipeline.schemas import Chunk, EmbeddedChunk

EMBEDDING_MODEL = "text-embedding-3-small"
COST_PER_MILLION_TOKENS_USD = 0.02  # https://openai.com/pricing — update when pricing changes
BATCH_SIZE = 100

log = structlog.get_logger()


class OpenAIEmbedder:
    def __init__(self) -> None:
        settings = get_settings()
        self._client = OpenAI(api_key=settings.OPENAI_API_KEY)

    def embed_one(self, text: str) -> list[float]:
        response = self._client.embeddings.create(model=EMBEDDING_MODEL, input=[text])
        return response.data[0].embedding

    def embed_many(self, chunks: list[Chunk]) -> list[EmbeddedChunk]:
        embedded: list[EmbeddedChunk] = []
        total_tokens = 0

        for batch_start in range(0, len(chunks), BATCH_SIZE):
            batch = chunks[batch_start : batch_start + BATCH_SIZE]
            texts = [c.text for c in batch]
            batch_tokens = sum(c.token_count for c in batch)

            start = time.monotonic()
            response = self._call_with_retry(texts)
            latency = time.monotonic() - start
            total_tokens += response.usage.total_tokens

            for chunk, emb_obj in zip(batch, response.data):
                embedded.append(EmbeddedChunk(**chunk.model_dump(), embedding=emb_obj.embedding))

            log.info(
                "embedding_batch_processed",
                batch_index=batch_start // BATCH_SIZE,
                batch_size=len(batch),
                batch_tokens=batch_tokens,
                latency_s=round(latency, 3),
            )

        estimated_cost = (total_tokens / 1_000_000) * COST_PER_MILLION_TOKENS_USD
        log.info(
            "embedding_complete",
            total_chunks=len(embedded),
            total_tokens=total_tokens,
            estimated_cost_usd=round(estimated_cost, 6),
        )
        return embedded

    def _call_with_retry(self, texts: list[str]):
        delays = [1, 2, 4]
        for attempt, delay in enumerate(delays):
            try:
                return self._client.embeddings.create(model=EMBEDDING_MODEL, input=texts)
            except RateLimitError:
                if attempt == len(delays) - 1:
                    raise
                log.warning("embedding_rate_limit_retry", retry_in_s=delay, attempt=attempt + 1)
                time.sleep(delay)
