"""HTTP 接口的数据契约。

字段名与 Java 侧 client/dto 下的 record 严格对应 ——
改这里的任何一个字段名，都必须同步改 Java 侧，否则会在运行时报错。

## 为什么把上限写死在 schema

这些数字不是拍脑袋的：
- 单条文本 50000 字符：再长应该由客户端切块，整篇塞进来会让一次 forward
  的显存/内存不可控；
- 单次 /embed 最多 256 条：Java 上传接口按 64 条一批切分，256 已经留了余量；
- /rerank 最多 200 个候选：cross-encoder 是逐条前向，200 条已经是秒级操作。
超出上限直接 422，比在模型层 OOM 好排查得多。
"""

from __future__ import annotations

from typing import Annotated

from pydantic import BaseModel, Field, StringConstraints

# 单条文本上限。Embed 与 Rerank 共用；rerank 允许空字符串（原文缺失的占位）。
Text = Annotated[str, StringConstraints(max_length=50_000)]


class EmbedRequest(BaseModel):
    texts: list[Text] = Field(
        ...,
        min_length=1,
        max_length=256,
        description="待编码文本，单批最多 256 条",
    )


class EmbedResponse(BaseModel):
    vectors: list[list[float]]
    dimension: int
    model: str


class RerankRequest(BaseModel):
    query: str = Field(..., min_length=1, max_length=10_000)
    documents: list[Text] = Field(
        ...,
        min_length=1,
        max_length=200,
        description="候选文档，单次最多 200 条；允许空字符串（原文缺失）",
    )
    # Java 侧发过来是 top_n（snake_case），保持一致
    top_n: int = Field(0, ge=0, le=200)


class RerankItem(BaseModel):
    index: int
    score: float


class RerankResponse(BaseModel):
    results: list[RerankItem]


class HealthResponse(BaseModel):
    status: str
    embedding_model: str
    dimension: int
    device: str
    # 新增字段给运维页判断 reranker 是否已懒加载；老客户端忽略未知字段即可
    reranker_loaded: bool = False


class BatchStats(BaseModel):
    """批处理统计，用于验证「动态批处理真的把请求攒起来了」。"""

    batches: int
    texts: int
    max_observed_batch: int
    average_batch_size: float
