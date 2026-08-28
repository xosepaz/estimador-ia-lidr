#!/usr/bin/env python
"""Session 11, Parte 2 — RAGAS evaluation of the RAG generator over the golden set.

For each of the 5 golden queries (scripts/golden_set_eval.py, now carrying a
ground_truth reference estimate), runs the real generator end-to-end and
scores the result with RAGAS's four core metrics:

  faithfulness       — does the answer's content follow from the retrieved
                       contexts (not the model's outside knowledge)?
  answer_relevancy   — does the answer actually address the question asked?
  context_precision  — how much of the retrieved context was relevant?
  context_recall     — how much of the reference answer is covered by the
                       retrieved context?

Usage:
  uv run python scripts/ragas_eval.py
  docker compose run --rm estimator python scripts/ragas_eval.py
"""

from __future__ import annotations

import asyncio
import os
import sys
from pathlib import Path

# Ensure `app` is importable when running as `python scripts/ragas_eval.py`
# (script mode puts scripts/ itself on sys.path, not estimator/).
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ragas import EvaluationDataset, SingleTurnSample, evaluate  # noqa: E402
from ragas.embeddings import embedding_factory  # noqa: E402
from ragas.llms import llm_factory  # noqa: E402
from ragas.metrics import answer_relevancy, context_precision, context_recall, faithfulness  # noqa: E402

from app.config import get_settings  # noqa: E402
from app.db.session import get_sessionmaker  # noqa: E402
from app.generation.rag.generator import GenerationResult, generate_estimate  # noqa: E402
from app.generation.rag.schemas import Estimate  # noqa: E402
from scripts.golden_set_eval import GOLDEN_SET  # noqa: E402

JUDGE_MODEL = "gpt-4o-mini"
EMBEDDING_MODEL = "text-embedding-3-small"


def estimate_to_text(estimate: Estimate) -> str:
    """Flatten the structured Estimate into the plain-text "answer" RAGAS scores."""
    lines = [
        f"- {line.component}: {line.hours}h "
        f"({'grounded' if line.grounded else 'insufficient context'}) — {line.rationale}"
        for line in estimate.lines
    ]
    return f"{estimate.summary}\n" + "\n".join(lines)


async def build_dataset() -> list[SingleTurnSample]:
    samples = []
    async with get_sessionmaker()() as session:
        for golden_query in GOLDEN_SET:
            result: GenerationResult = await generate_estimate(session, query=golden_query.query, k=5)
            samples.append(
                SingleTurnSample(
                    user_input=golden_query.query,
                    response=estimate_to_text(result.estimate),
                    retrieved_contexts=result.contexts,
                    reference=golden_query.ground_truth,
                )
            )
    return samples


def main() -> None:
    settings = get_settings()
    # ragas' OpenAI wrappers build their own openai.OpenAI() client, which
    # reads OPENAI_API_KEY from the process environment — pydantic-settings
    # loads it from .env into Settings, not into os.environ, so it has to be
    # bridged across explicitly here.
    if settings.OPENAI_API_KEY:
        os.environ.setdefault("OPENAI_API_KEY", settings.OPENAI_API_KEY)

    samples = asyncio.run(build_dataset())
    dataset = EvaluationDataset(samples=samples)

    judge_llm = llm_factory(model=JUDGE_MODEL)
    judge_embeddings = embedding_factory(model=EMBEDDING_MODEL)

    result = evaluate(
        dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=judge_llm,
        embeddings=judge_embeddings,
    )

    df = result.to_pandas()
    df.insert(0, "label", [gq.label for gq in GOLDEN_SET])

    metric_cols = ["faithfulness", "answer_relevancy", "context_precision", "context_recall"]
    print(df[["label", *metric_cols]].to_string(index=False))
    print()
    print("Average:")
    print(df[metric_cols].mean().to_string())


if __name__ == "__main__":
    main()
