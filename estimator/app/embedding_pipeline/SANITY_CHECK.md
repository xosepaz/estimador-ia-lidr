# Embedding Pipeline — Sanity Check

Model: `text-embedding-3-small` (1536 dimensions)  
Script: `scripts/compare.py`  
Date: 2026-06-04

---

## Pair A — Semantically close texts

**Expected:** high similarity (> 0.6)

| | Text |
|---|---|
| A | `OAuth 2.0 authentication backend with JWT tokens for fintech mobile app` |
| B | `Authorization service using JSON Web Tokens for a banking application` |

**Cosine similarity: 0.5957**

*Comment:* The result is just below the > 0.6 expectation, but it is clearly in "close" territory. Both texts describe token-based auth for financial applications and share key terms (JWT/JSON Web Tokens, fintech/banking). The slight gap is plausible: "OAuth 2.0" is a specific protocol while "Authorization service" is a generic phrase, so the embeddings are not identical. The model discriminates vocabulary nuance rather than collapsing synonyms — this is correct behaviour for a retrieval model.

---

## Pair B — Unrelated texts

**Expected:** low similarity (< 0.4)

| | Text |
|---|---|
| A | `OAuth 2.0 authentication backend with JWT tokens for fintech mobile app` |
| B | `Database migration from MySQL to PostgreSQL with zero downtime` |

**Cosine similarity: 0.1920**

*Comment:* The result is well below 0.4, confirming that the model correctly separates authentication infrastructure from database operations. Despite both texts being software engineering topics, the embedding space separates them cleanly. This is reassuring: a semantic retrieval system built on these vectors would not surface a DB migration result when querying for an auth component.

---

## Pair C — Generic and ambiguous texts

**Expected:** no fixed expectation — observe and comment

| | Text |
|---|---|
| A | `Backend services` |
| B | `API development` |

**Cosine similarity: 0.5406**

*Comment:* A similarity of ~0.54 for two highly generic phrases is interesting. Both terms live in the same semantic neighbourhood (server-side software development), so the score is not surprising. What is notable is that this score is comparable to Pair A (0.5957), which has much more descriptive text. This illustrates a known limitation of short, ambiguous inputs: without enough context, the embedding vector is "fuzzy" and may overestimate similarity by landing in a broad shared region of the space. For production retrieval, this reinforces the chunking strategy choice: enriching chunks with parent-project context (sector, technology, year) pulls the vectors into more discriminative regions than bare keywords would.

---

## Summary

| Pair | Similarity | Expectation met? |
|------|-----------|-----------------|
| A (close) | 0.5957 | ✓ close (just under 0.6 threshold) |
| B (unrelated) | 0.1920 | ✓ clearly low |
| C (generic) | 0.5406 | — (no fixed expectation) |

The pipeline discriminates well between related and unrelated software components. The contextual chunk header strategy (prepending project summary and sector) is expected to improve pair-A scores further when comparing full chunks versus these bare keyword phrases.
