"""Session 10 — hybrid search + cross-encoder reranking, layered on the
Session 08 vector retriever (``app/embedding_pipeline`` + ``app/db``).

- ``reranker`` — cross-encoder wrapper (given as a prerequisite, not built
  in this exercise).
- ``lexical`` — full-text keyword search over ``chunks``' generated
  ``tsvector`` column (Session 10, Paso 1-2).
- ``fusion`` — Reciprocal Rank Fusion combining the vector and lexical
  rankings into one (Session 10, Paso 2).
"""
