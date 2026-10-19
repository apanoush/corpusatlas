"""Unit tests for the topic modeling stage.

They cover the degenerate inputs that used to raise: a corpus smaller than
``min_samples``, a corpus where HDBSCAN finds no cluster at all, and clusters whose text
reduces to nothing once stopwords are removed. No test loads an LLM; label generation is
exercised through its pure helpers.
"""

import numpy as np
import pytest

from corpus_atlas.topic_modeler import (
    MAX_LABEL_CHARS,
    _build_stopwords,
    _clean_label,
    _fallback_label,
    _keyword_label,
    _pipeline_device,
    run_topic_modeling,
)

DIM = 384


def _normalized(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    vectors = rng.standard_normal(shape)
    return vectors / np.linalg.norm(vectors, axis=1, keepdims=True)


def _make_clusters(
    rng: np.random.Generator,
    n_clusters: int,
    per_cluster: int = 12,
    noise: float = 0.02,
) -> np.ndarray:
    centers = _normalized(rng, (n_clusters, DIM))
    stacked = np.vstack(
        [c + noise * rng.standard_normal((per_cluster, DIM)) for c in centers]
    )
    return stacked / np.linalg.norm(stacked, axis=1, keepdims=True)


def _topic_ids(topics: np.ndarray) -> list[int]:
    return sorted(int(t) for t in set(topics.tolist()) if t != -1)


class TestDegenerateInputs:
    """The clustering stage must degrade instead of raising."""

    def test_single_document(self):
        rng = np.random.default_rng(0)
        embeddings = _normalized(rng, (1, DIM))

        topics, labels, keywords = run_topic_modeling(
            embeddings, ["a single document"], min_samples=1
        )

        assert topics.tolist() == [-1]
        assert labels == {-1: "Outliers"}
        assert keywords == {}

    def test_documents_equal_to_min_samples(self):
        rng = np.random.default_rng(1)
        embeddings = _normalized(rng, (3, DIM))
        docs = [f"document {i} alpha" for i in range(3)]

        topics, labels, keywords = run_topic_modeling(
            embeddings, docs, min_topic_size=2, min_samples=3
        )

        assert topics.tolist() == [-1, -1, -1]
        assert labels == {-1: "Outliers"}
        assert keywords == {}

    def test_more_topics_than_documents(self):
        rng = np.random.default_rng(2)
        embeddings = _normalized(rng, (4, DIM))
        docs = [f"document {i} alpha beta" for i in range(4)]

        topics, labels, keywords = run_topic_modeling(
            embeddings, docs, min_topic_size=10, min_samples=1
        )

        assert _topic_ids(topics) == []
        assert labels == {-1: "Outliers"}
        assert keywords == {}

    def test_clusters_with_no_surviving_tokens(self):
        rng = np.random.default_rng(3)
        embeddings = _make_clusters(rng, n_clusters=3)
        docs = ["the of and to a in"] * len(embeddings)

        topics, labels, keywords = run_topic_modeling(
            embeddings, docs, min_topic_size=5
        )

        assert _topic_ids(topics) == [0, 1, 2]
        assert keywords == {0: [], 1: [], 2: []}
        assert labels[0] == "Topic 0"
        assert labels[-1] == "Outliers"


class TestHealthyCorpus:
    def test_recovers_the_expected_number_of_topics(self):
        rng = np.random.default_rng(4)
        embeddings = _make_clusters(rng, n_clusters=3, per_cluster=15)

        topics, labels, keywords = run_topic_modeling(
            embeddings,
            [f"document {i}" for i in range(len(embeddings))],
            min_topic_size=5,
        )

        assert _topic_ids(topics) == [0, 1, 2]
        assert set(labels) == {0, 1, 2, -1}
        assert set(keywords) == {0, 1, 2}

    def test_each_topic_keeps_its_own_vocabulary(self):
        rng = np.random.default_rng(5)
        embeddings = _make_clusters(rng, n_clusters=2, per_cluster=15, noise=0.01)
        docs = ["graph vertices edges connectivity shortest path"] * 15 + [
            "protein folding enzyme sequence biology"
        ] * 15

        _topics, _labels, keywords = run_topic_modeling(
            embeddings, docs, min_topic_size=5
        )

        topic_sets = [set(keywords[t]) for t in _topic_ids(_topics)]
        assert len(topic_sets) == 2
        assert any(
            s & {"graph", "vertices", "edges", "connectivity"} for s in topic_sets
        )
        assert any(s & {"protein", "enzyme", "folding", "sequence"} for s in topic_sets)
        assert topic_sets[0] != topic_sets[1]

    def test_topic_ids_are_plain_ints(self):
        rng = np.random.default_rng(6)
        embeddings = _make_clusters(rng, n_clusters=2, per_cluster=15)

        _topics, labels, keywords = run_topic_modeling(
            embeddings,
            [f"document {i}" for i in range(len(embeddings))],
            min_topic_size=5,
        )

        assert all(type(t) is int for t in labels)
        assert all(type(t) is int for t in keywords)
        assert type(next(iter(labels))) is int

    def test_is_deterministic(self):
        rng = np.random.default_rng(7)
        embeddings = _make_clusters(rng, n_clusters=3, per_cluster=15)
        docs = [f"document {i} alpha beta" for i in range(len(embeddings))]

        first = run_topic_modeling(embeddings, docs, min_topic_size=5)
        second = run_topic_modeling(embeddings, docs, min_topic_size=5)

        assert first[0].tolist() == second[0].tolist()
        assert first[1] == second[1]
        assert first[2] == second[2]

    def test_keyword_labels_fall_back_to_four_terms(self):
        rng = np.random.default_rng(8)
        embeddings = _make_clusters(rng, n_clusters=2, per_cluster=15)
        docs = ["graph vertices edges connectivity shortest path"] * 15 + [
            "protein folding enzyme sequence biology"
        ] * 15

        _topics, labels, keywords = run_topic_modeling(
            embeddings, docs, min_topic_size=5
        )

        for tid in _topic_ids(_topics):
            expected = " ".join(keywords[tid][:4])
            assert labels[tid] == expected


class TestLabelCleaning:
    """`_clean_label` is the guard between raw model output and the printed label."""

    @pytest.mark.parametrize(
        "raw,expected",
        [
            ("", ""),
            ("   ", ""),
            ("\n\n", ""),
            ("Simple label", "Simple label"),
            ("  Padded label  ", "Padded label"),
            ('"Quoted label"', "Quoted label"),
            ("First line only\nignored tail", "First line only"),
            ("x" * (MAX_LABEL_CHARS + 1), ""),
            ("x" * MAX_LABEL_CHARS, "x" * MAX_LABEL_CHARS),
        ],
    )
    def test_clean_label(self, raw: str, expected: str):
        assert _clean_label(raw) == expected

    def test_keyword_label_uses_first_four(self):
        assert _keyword_label(["a", "b", "c", "d", "e"]) == "a b c d"

    def test_keyword_label_of_empty_list(self):
        assert _keyword_label([]) == ""

    def test_fallback_label_uses_topic_id_when_keywords_empty(self):
        assert _fallback_label(3, []) == "Topic 3"
        assert _fallback_label(12, ["alpha", "beta"]) == "alpha beta"

    def test_stopword_sets_are_disjoint_enough_to_matter(self):
        stopwords = _build_stopwords(extra=["customterm"])
        assert "the" in stopwords
        assert "ceux" in stopwords
        assert "infty" in stopwords
        assert "customterm" in stopwords


class TestPipelineDevice:
    def test_cpu_maps_to_sentinel(self):
        assert _pipeline_device("cpu") == -1

    def test_other_devices_pass_through(self):
        assert _pipeline_device("cuda") == "cuda"
        assert _pipeline_device("cuda:1") == "cuda:1"
        assert _pipeline_device("mps") == "mps"
