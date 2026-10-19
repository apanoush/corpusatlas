"""Unit tests for semantic search and similarity over cached embeddings."""

import numpy as np
import pytest
from sklearn.metrics.pairwise import cosine_similarity

from corpus_atlas.retrieval import cosine_scores, rank, top_k


def _normalize(matrix: np.ndarray) -> np.ndarray:
    return matrix / np.linalg.norm(matrix, axis=1, keepdims=True)


class TestCosineScores:
    def test_identical_vector_scores_one(self):
        vector = np.array([1.0, 0.0, 0.0])
        assert cosine_scores(vector, np.vstack([vector, vector])).tolist() == [1.0, 1.0]

    def test_orthogonal_vector_scores_zero(self):
        a = np.array([1.0, 0.0])
        b = np.array([0.0, 1.0])
        assert cosine_scores(a, np.vstack([a, b])).tolist() == [1.0, 0.0]

    def test_matches_sklearn_cosine(self):
        rng = np.random.default_rng(0)
        matrix = _normalize(rng.standard_normal((5, 8)))
        query = matrix[2]

        expected = cosine_similarity(matrix, query.reshape(1, -1)).ravel()

        assert np.allclose(cosine_scores(query, matrix), expected)


class TestTopK:
    def test_descending_order(self):
        scores = np.array([0.1, 0.9, 0.5, 0.7])
        assert top_k(scores, 2) == [(1, 0.9), (3, 0.7)]

    def test_k_larger_than_n_returns_all_sorted(self):
        scores = np.array([0.2, 0.8, 0.4])
        assert top_k(scores, 10) == [(1, 0.8), (2, 0.4), (0, 0.2)]

    def test_non_positive_k_returns_nothing(self):
        scores = np.array([1.0, 2.0])
        assert top_k(scores, 0) == []
        assert top_k(scores, -3) == []

    def test_empty_scores(self):
        assert top_k(np.array([]), 3) == []


def _fixture() -> tuple[np.ndarray, list[int], list[str], list[str]]:
    rng = np.random.default_rng(1)
    matrix = _normalize(rng.standard_normal((6, 16)))
    ids = list(range(100, 106))
    paths = [f"/docs/{i}.md" for i in range(6)]
    titles = [f"doc {i}" for i in range(6)]
    return matrix, ids, paths, titles


class TestRank:
    def test_returns_hits_with_metadata(self):
        matrix, ids, paths, titles = _fixture()

        hits = rank(matrix[0], matrix, ids, paths, titles, k=3)

        assert len(hits) == 3
        assert hits[0].item_id == 100
        assert hits[0].path == "/docs/0.md"
        assert hits[0].title == "doc 0"
        assert hits[0].score == pytest.approx(1.0, abs=1e-6)
        assert hits[0].score >= hits[1].score >= hits[2].score

    def test_exclude_index_drops_self_and_still_returns_k(self):
        matrix, ids, paths, titles = _fixture()

        hits = rank(matrix[0], matrix, ids, paths, titles, k=3, exclude_index=0)

        assert len(hits) == 3
        assert 100 not in [hit.item_id for hit in hits]

    def test_k_larger_than_corpus(self):
        matrix, ids, paths, titles = _fixture()

        hits = rank(matrix[0], matrix, ids, paths, titles, k=100)

        assert len(hits) == 6

    def test_exclude_index_with_k_larger_than_corpus(self):
        matrix, ids, paths, titles = _fixture()

        hits = rank(matrix[0], matrix, ids, paths, titles, k=100, exclude_index=0)

        assert len(hits) == 5
        assert 100 not in [hit.item_id for hit in hits]

    def test_empty_corpus(self):
        matrix = np.empty((0, 16), dtype=np.float32)

        hits = rank(np.zeros(16, dtype=np.float32), matrix, [], [], [], k=5)

        assert hits == []
