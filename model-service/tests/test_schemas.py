"""Pydantic 请求 schema 的边界约束。"""

from __future__ import annotations

import pytest
from pydantic import ValidationError

from app.schemas import EmbedRequest, RerankRequest


def test_embed_accepts_256_texts():
    request = EmbedRequest(texts=["x"] * 256)
    assert len(request.texts) == 256


def test_embed_rejects_257_texts():
    with pytest.raises(ValidationError):
        EmbedRequest(texts=["x"] * 257)


def test_embed_rejects_empty_list():
    with pytest.raises(ValidationError):
        EmbedRequest(texts=[])


def test_embed_accepts_50000_char_text():
    request = EmbedRequest(texts=["a" * 50_000])
    assert len(request.texts[0]) == 50_000


def test_embed_rejects_50001_char_text():
    with pytest.raises(ValidationError):
        EmbedRequest(texts=["a" * 50_001])


def test_rerank_valid_request():
    request = RerankRequest(query="q", documents=["", "doc"], top_n=2)
    assert request.top_n == 2
    assert request.documents[0] == ""


def test_rerank_rejects_empty_query():
    with pytest.raises(ValidationError):
        RerankRequest(query="", documents=["d"])


def test_rerank_rejects_query_over_10000():
    with pytest.raises(ValidationError):
        RerankRequest(query="q" * 10_001, documents=["d"])


def test_rerank_accepts_200_documents_and_rejects_201():
    assert len(RerankRequest(query="q", documents=["d"] * 200).documents) == 200
    with pytest.raises(ValidationError):
        RerankRequest(query="q", documents=["d"] * 201)


def test_rerank_rejects_empty_documents():
    with pytest.raises(ValidationError):
        RerankRequest(query="q", documents=[])


def test_rerank_document_length_bounds():
    assert len(RerankRequest(query="q", documents=["a" * 50_000]).documents[0]) == 50_000
    with pytest.raises(ValidationError):
        RerankRequest(query="q", documents=["a" * 50_001])


def test_rerank_top_n_bounds():
    assert RerankRequest(query="q", documents=["d"], top_n=0).top_n == 0
    assert RerankRequest(query="q", documents=["d"], top_n=200).top_n == 200
    with pytest.raises(ValidationError):
        RerankRequest(query="q", documents=["d"], top_n=-1)
    with pytest.raises(ValidationError):
        RerankRequest(query="q", documents=["d"], top_n=201)
