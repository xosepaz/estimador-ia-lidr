#!/usr/bin/env python
"""Compare two texts via cosine similarity of their text-embedding-3-small embeddings.

Usage:
  # Inside container:
  docker compose exec estimator python scripts/compare.py --text-a "..." --text-b "..."

  # Outside container (from estimator/ directory):
  uv run python scripts/compare.py --text-a "..." --text-b "..."
"""
import argparse
import math
import sys
from pathlib import Path

# Ensure `app` package is importable when running from estimator/ or scripts/
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.embedding_pipeline.embedder import OpenAIEmbedder  # noqa: E402


def cosine_similarity(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    norm_a = math.sqrt(sum(x * x for x in a))
    norm_b = math.sqrt(sum(x * x for x in b))
    if norm_a == 0.0 or norm_b == 0.0:
        return 0.0
    return dot / (norm_a * norm_b)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Compute cosine similarity between two texts using OpenAI embeddings."
    )
    parser.add_argument("--text-a", required=True, help="First text to compare")
    parser.add_argument("--text-b", required=True, help="Second text to compare")
    args = parser.parse_args()

    embedder = OpenAIEmbedder()
    emb_a = embedder.embed_one(args.text_a)
    emb_b = embedder.embed_one(args.text_b)
    similarity = cosine_similarity(emb_a, emb_b)

    print(f"Text A: {args.text_a}")
    print(f"Text B: {args.text_b}")
    print(f"Cosine similarity: {similarity:.4f}")


if __name__ == "__main__":
    main()
