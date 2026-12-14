"""模型服务配置。

刻意不引入 pydantic-settings：环境变量一共就这么几项，
一个 dataclass 足够，少一个依赖就少一个版本冲突的可能。

## 为什么用 field(default_factory=...)

如果写成 `max_batch_size: int = _env_int("MAX_BATCH_SIZE", 32)`，
默认值在**模块导入时**只求值一次。之后测试或脚本再改 os.environ，
`Settings()` 读到的还是导入时的旧值。用 default_factory 让每次
`Settings()` 都重新读当前环境，配置才是真正「动态」的。
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass, field

# HuggingFace 官方域名在国内直连不通（实测连接超时），必须在
# huggingface_hub 被导入之前把镜像写进环境变量，否则模型下载会静默挂住，
# 表现为服务启动时卡住十几分钟然后报一个看不懂的连接错误。
#
# 这段代码依赖一个前提：config 是所有 sentence_transformers / transformers
# 导入之前第一个被加载的模块。main.py 的 import 顺序保证了这一点，
# 改动导入顺序时务必保持 config 在最前面。
# 需要切回官方源时：设置环境变量 HF_ENDPOINT=https://huggingface.co
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")

logger = logging.getLogger(__name__)


def _env_int(name: str, default: int) -> int:
    """读整数环境变量；非法值记一条 warning 后回退默认值。

    静默回退是排查噩梦：环境变量拼错（"32 " 还好，``"32条"``）时
    服务照常启动、用的是默认值，测出来的性能数字跟配置对不上，
    而且没有任何线索。至少要在日志里留下证据。
    """
    raw = os.getenv(name)
    if raw is None or raw.strip() == "":
        return default
    try:
        return int(raw)
    except ValueError:
        logger.warning(
            "环境变量 %s=%r 不是合法整数，回退默认值 %d", name, raw, default
        )
        return default


@dataclass(frozen=True)
class Settings:
    """服务运行参数，全部可由环境变量覆盖。"""

    # ---- 模型 ----
    # BGE-small-zh-v1.5 输出 **512** 维（不是 768；768 是 bge-base-zh-v1.5），
    # 必须与 Java 侧 vector-search.index.dimension 保持一致，
    # 否则会在写入索引时报「向量维度不匹配」。
    embedding_model: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-zh-v1.5")
    )
    reranker_model: str = field(
        default_factory=lambda: os.getenv("RERANKER_MODEL", "BAAI/bge-reranker-base")
    )
    device: str = field(
        default_factory=lambda: os.getenv("EMBEDDING_DEVICE", "cpu")
    )

    # ---- 动态批处理 ----
    # 攒够 max_batch_size 条文本就立刻发车；否则最多等 batch_timeout_ms 毫秒。
    # 这两个值是延迟与吞吐的权衡旋钮：
    #   调大批量 -> 吞吐更高、单条请求延迟更高
    #   调小超时 -> 延迟更低、批量更难攒满、吞吐下降
    #
    # 注意 max_batch_size 是「软目标」：请求不可拆分，所以单个超大请求
    # 仍然会被处理；但**不会**为了凑满而把另一个大请求硬并进来。
    # 见 embedder.py 的说明。
    max_batch_size: int = field(
        default_factory=lambda: max(1, _env_int("MAX_BATCH_SIZE", 32))
    )
    batch_timeout_ms: int = field(
        default_factory=lambda: _env_int("BATCH_TIMEOUT_MS", 10)
    )
    # 有界队列：满了由 DynamicBatcher 抛 QueueFullError -> HTTP 503。
    # 无界队列在过载时只会把内存吃光，最后整个进程一起死。
    max_queue_size: int = field(
        default_factory=lambda: max(1, _env_int("MAX_QUEUE_SIZE", 256))
    )

    # ---- 精排 ----
    # rerank 用独立线程池 + Semaphore 限流，默认 1：cross-encoder 很重，
    # 并发跑多个只会互相抢 CPU，还会把 embedding 的线程饿死。
    rerank_max_concurrency: int = field(
        default_factory=lambda: max(1, _env_int("RERANK_MAX_CONCURRENCY", 1))
    )

    # ---- 模型内部分批（硬约束）----
    # 一次 forward 太大会撑爆内存，这里再切一刀 —— 这才是真正防 OOM 的边界，
    # 无论上游攒了多大的批，送进模型的永远不超过 encode_chunk_size 条。
    encode_chunk_size: int = field(
        default_factory=lambda: max(1, _env_int("ENCODE_CHUNK_SIZE", 64))
    )


_settings: Settings | None = None


def get_settings() -> Settings:
    """进程级单例。测试里要验证动态环境请直接构造 ``Settings()``。"""
    global _settings
    if _settings is None:
        _settings = Settings()
    return _settings


def reset_settings() -> None:
    """清掉单例缓存（测试/热重载用）。"""
    global _settings
    _settings = None
