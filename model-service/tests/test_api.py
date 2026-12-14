"""FastAPI 路由与错误映射（TestClient，不加载真实模型）。

TestClient 不进入 lifespan，所以这里直接给 app.state 注入假组件：
测试不会 import torch、不会下载 embedding/reranker 权重。
"""

from __future__ import annotations

import numpy as np
import pytest
from fastapi.testclient import TestClient

from app.config import Settings
from app.embedder import QueueFullError
from app.main import app


class FakeEmbedder:
    name = "fake-embedding"
    dimension = 4


class FakeBatcher:
    def __init__(self) -> None:
        self.alive = True
        self.error: BaseException | None = None
        self.last_texts: list[str] | None = None

    def is_alive(self) -> bool:
        return self.alive

    async def encode(self, texts):
        if self.error is not None:
            raise self.error
        self.last_texts = list(texts)
        return np.zeros((len(texts), 4), dtype=np.float32)

    def stats(self) -> dict:
        return {
            "batches": 2,
            "texts": 5,
            "max_observed_batch": 4,
            "average_batch_size": 2.5,
        }


class FakeReranker:
    def __init__(self) -> None:
        self.is_loaded = True
        self.error: BaseException | None = None
        self.results = [
            {"index": 1, "score": 0.9},
            {"index": 0, "score": 0.1},
        ]

    def rerank_sync(self, query, documents, top_n):
        if self.error is not None:
            raise self.error
        return self.results[:top_n] if top_n > 0 else self.results


@pytest.fixture
def client():
    app.state.settings = Settings()
    app.state.embedder = FakeEmbedder()
    app.state.batcher = FakeBatcher()
    app.state.reranker = FakeReranker()
    app.state.rerank_semaphore = None
    app.state.rerank_executor = None

    test_client = TestClient(app)
    yield test_client
    test_client.close()

    executor = getattr(app.state, "rerank_executor", None)
    if executor is not None and not getattr(executor, "_shutdown", False):
        executor.shutdown(wait=False, cancel_futures=True)


def test_health_ok(client):
    response = client.get("/health")

    assert response.status_code == 200
    body = response.json()
    assert body["status"] == "ok"
    assert body["dimension"] == 4
    assert body["reranker_loaded"] is True


def test_health_returns_503_when_worker_dead(client):
    app.state.batcher.alive = False

    response = client.get("/health")

    assert response.status_code == 503
    assert response.json()["status"] == "degraded"


def test_embed_success(client):
    response = client.post("/embed", json={"texts": ["a", "b"]})

    assert response.status_code == 200
    body = response.json()
    assert body["dimension"] == 4
    assert body["model"] == "fake-embedding"
    assert len(body["vectors"]) == 2
    assert len(body["vectors"][0]) == 4


def test_embed_queue_full_maps_to_503(client):
    app.state.batcher.error = QueueFullError("队列满了")

    response = client.post("/embed", json={"texts": ["a"]})

    assert response.status_code == 503
    detail = response.json()["detail"]
    assert detail["error"] == "queue_full"
    assert "队列" in detail["message"]


def test_embed_worker_dead_maps_to_503(client):
    app.state.batcher.error = RuntimeError("worker 已退出")

    response = client.post("/embed", json={"texts": ["a"]})

    assert response.status_code == 503
    assert response.json()["detail"]["error"] == "batcher_unavailable"


def test_embed_invalid_output_maps_to_500(client):
    app.state.batcher.error = ValueError("shape mismatch")

    response = client.post("/embed", json={"texts": ["a"]})

    assert response.status_code == 500
    assert response.json()["detail"]["error"] == "invalid_embedding_output"


def test_rerank_success(client):
    response = client.post(
        "/rerank",
        json={"query": "q", "documents": ["a", "b"], "top_n": 2},
    )

    assert response.status_code == 200
    results = response.json()["results"]
    assert results[0] == {"index": 1, "score": 0.9}
    assert results[1] == {"index": 0, "score": 0.1}


def test_rerank_invalid_output_maps_to_500(client):
    app.state.reranker.error = ValueError("NaN score")

    response = client.post(
        "/rerank",
        json={"query": "q", "documents": ["a"], "top_n": 1},
    )

    assert response.status_code == 500
    assert response.json()["detail"]["error"] == "invalid_rerank_output"


def test_rerank_accepts_empty_document_text(client):
    response = client.post(
        "/rerank",
        json={"query": "q", "documents": ["", "doc"], "top_n": 1},
    )

    assert response.status_code == 200


def test_stats_returns_batcher_counters(client):
    response = client.get("/stats")

    assert response.status_code == 200
    assert response.json()["texts"] == 5


def test_validation_rejects_negative_top_n(client):
    response = client.post(
        "/rerank",
        json={"query": "q", "documents": ["a"], "top_n": -1},
    )

    assert response.status_code == 422


def test_validation_rejects_empty_query(client):
    response = client.post(
        "/rerank",
        json={"query": "", "documents": ["a"]},
    )

    assert response.status_code == 422


def test_validation_rejects_oversized_embed_batch(client):
    response = client.post("/embed", json={"texts": ["x"] * 257})

    assert response.status_code == 422


def test_validation_rejects_empty_embed_texts(client):
    response = client.post("/embed", json={"texts": []})

    assert response.status_code == 422


def test_validation_rejects_oversized_rerank_documents(client):
    response = client.post(
        "/rerank",
        json={"query": "q", "documents": ["d"] * 201},
    )

    assert response.status_code == 422


def test_validation_rejects_long_query(client):
    response = client.post(
        "/rerank",
        json={"query": "q" * 10_001, "documents": ["d"]},
    )

    assert response.status_code == 422
