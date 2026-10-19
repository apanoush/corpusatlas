"""Semantic search and similarity over the cached document embeddings.

Everything here is a pure function over an already L2-normalized ``(N, D)`` matrix plus
the aligned document metadata, so the module touches neither the database, nor the
model, nor the CLI. The document vectors are normalized once by :class:`Embedder`, which
is what makes cosine similarity a plain dot product.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class Hit:
    """One ranked document."""

    item_id: int
    path: str
    title: str
    score: float


def cosine_scores(query: np.ndarray, matrix: np.ndarray) -> np.ndarray:
    """Cosine similarity between a ``(D,)`` query and an ``(N, D)`` matrix.

    Assumes both sides are already L2-normalized, in which case the cosine equals the
    dot product. Returns an ``(N,)`` array of scores in ``[-1, 1]``.
    """
    return matrix @ query


def top_k(scores: np.ndarray, k: int) -> list[tuple[int, float]]:
    """Return up to ``k`` ``(index, score)`` pairs, highest score first.

    Uses a partial sort when ``k`` is small relative to the corpus, so ranking stays
    cheap as the corpus grows. Returns an empty list for a non-positive ``k`` or an
    empty score array.
    """
    if k <= 0 or scores.size == 0:
        return []
    if k >= scores.size:
        order = np.argsort(scores)[::-1]
    else:
        order = np.argpartition(scores, -k)[-k:]
        order = order[np.argsort(scores[order])[::-1]]
    return [(int(i), float(scores[i])) for i in order]


def rank(
    query: np.ndarray,
    matrix: np.ndarray,
    item_ids: list[int],
    paths: list[str],
    titles: list[str],
    k: int = 10,
    exclude_index: int | None = None,
) -> list[Hit]:
    """Rank documents by cosine similarity to ``query``.

    ``item_ids``, ``paths`` and ``titles`` must be aligned with the rows of ``matrix``.
    ``exclude_index`` drops one row from the result, which is how document-to-document
    similarity avoids returning the reference document itself.
    """
    scores = cosine_scores(query, matrix)
    if exclude_index is not None:
        scores = scores.copy()
        scores[exclude_index] = -np.inf

    hits: list[Hit] = []
    for index, score in top_k(scores, k + (exclude_index is not None)):
        if index == exclude_index:
            continue
        hits.append(Hit(item_ids[index], paths[index], titles[index], score))
        if len(hits) == k:
            break
    return hits
