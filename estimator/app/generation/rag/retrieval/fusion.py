"""Reciprocal Rank Fusion (Session 10, Paso 2).

Combines two or more independently-ranked result lists (e.g. vector search
and lexical search) into a single ranking, using only each item's RANK in
each list — not the raw scores. This sidesteps the problem of cosine
distance and ts_rank living on completely different, incomparable scales.
"""

from __future__ import annotations

# Standard smoothing constant from the original RRF paper (Cormack et al.,
# 2009) — large enough that a single top-of-one-list hit doesn't dominate a
# item that ranks respectably in both lists. Exposed as a parameter, not
# hardcoded, so it can be tuned per corpus.
DEFAULT_RRF_K = 60


def reciprocal_rank_fusion(
    rankings: list[list[int]], *, k: int = DEFAULT_RRF_K
) -> list[tuple[int, float]]:
    """Fuse ranked id lists (best first) into one ranking.

    For each list, an id at 1-based rank ``r`` contributes ``1 / (k + r)`` to
    its fused score; scores from every list it appears in are summed. An id
    missing from a list simply contributes 0 from that list — it does not
    need to appear in all of them.

    Returns ``(id, fused_score)`` pairs sorted by score, descending.
    """
    scores: dict[int, float] = {}
    for ranking in rankings:
        for position, item_id in enumerate(ranking, start=1):
            scores[item_id] = scores.get(item_id, 0.0) + 1.0 / (k + position)
    return sorted(scores.items(), key=lambda pair: pair[1], reverse=True)
