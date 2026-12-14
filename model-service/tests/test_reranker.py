"""LazyReranker 的排序/top_n 边界（假模型，不加载 torch）。"""

from __future__ import annotations

import numpy as np
import pytest

from app.reranker import LazyReranker


class FakeCrossEncoder:
    def __init__(self, scores):
        self.scores = np.asarray(scores, dtype=np.float32)
        self.calls: list[tuple[list[tuple[str, str]], dict]] = []

    def predict(self, pairs, **kwargs):
        self.calls.append((list(pairs), dict(kwargs)))
        return self.scores


def make_reranker(scores):
    reranker = LazyReranker("fake-model", "cpu")
    reranker._model = FakeCrossEncoder(scores)
    return reranker


def test_empty_documents_returns_empty_without_loading():
    reranker = LazyReranker("fake-model", "cpu")
    assert reranker.rerank_sync("q", [], 10) == []
    assert reranker.is_loaded is False


def test_scores_are_sorted_descending():
    reranker = make_reranker([0.1, 0.9, 0.5])

    results = reranker.rerank_sync("q", ["a", "b", "c"], 0)

    assert [item["index"] for item in results] == [1, 2, 0]
    assert [item["score"] for item in results] == pytest.approx([0.9, 0.5, 0.1])


def test_top_n_limits_results():
    reranker = make_reranker([0.1, 0.9, 0.5])

    results = reranker.rerank_sync("q", ["a", "b", "c"], 2)

    assert [item["index"] for item in results] == [1, 2]


def test_top_n_larger_than_documents_is_clamped():
    reranker = make_reranker([0.1, 0.9])

    results = reranker.rerank_sync("q", ["a", "b"], 99)

    assert len(results) == 2


def test_predict_gets_progress_and_batch_options():
    reranker = make_reranker([0.2])

    reranker.rerank_sync("q", ["doc"], 1)

    _, kwargs = reranker._model.calls[0]
    assert kwargs["show_progress_bar"] is False
    assert kwargs["batch_size"] == 32


def test_non_finite_score_raises_value_error():
    reranker = make_reranker([0.2, np.nan])

    with pytest.raises(ValueError, match="非有限"):
        reranker.rerank_sync("q", ["a", "b"], 0)
