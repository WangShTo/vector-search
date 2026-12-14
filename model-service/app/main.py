"""向量检索模型服务。

职责边界**刻意收得很窄**：这里只做模型推理，不做检索。
索引、BM25、融合排序全部在 Java 侧 —— 那样才能展示后端的存储与并发能力，
而不是写一个"AI 项目"然后所有逻辑都塞进 Python。

接口：
    GET  /health   探活
    POST /embed    批量文本 -> 向量
    POST /rerank   精排候选
    GET  /stats    批处理统计
"""

from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from contextlib import asynccontextmanager

# config 必须在这里第一个被导入：它在模块级设置 HF_ENDPOINT，
# 必须早于任何会 import huggingface_hub / transformers 的模块。
from .config import get_settings
from fastapi import FastAPI, HTTPException, Response
from fastapi.responses import JSONResponse

from .embedder import DynamicBatcher, EmbeddingModel, QueueFullError
from .reranker import LazyReranker
from .schemas import (
    BatchStats,
    EmbedRequest,
    EmbedResponse,
    HealthResponse,
    RerankItem,
    RerankRequest,
    RerankResponse,
)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s %(levelname)-7s %(name)s: %(message)s",
)
logger = logging.getLogger(__name__)


def _new_rerank_executor(settings) -> ThreadPoolExecutor:
    """rerank 专用线程池：不与 embedding 共用，避免互相饿死。"""
    return ThreadPoolExecutor(
        max_workers=max(1, settings.rerank_max_concurrency),
        thread_name_prefix="rerank",
    )


@asynccontextmanager
async def lifespan(app: FastAPI):
    settings = get_settings()
    logger.info(
        "启动模型服务: model=%s device=%s max_batch=%d timeout=%dms max_queue=%d",
        settings.embedding_model,
        settings.device,
        settings.max_batch_size,
        settings.batch_timeout_ms,
        settings.max_queue_size,
    )

    # embedding 模型在启动时加载：它是每次检索的必经路径，没有懒加载的意义，
    # 早点失败（比如模型名写错、显存不够）比运行到一半才炸好
    embedder = EmbeddingModel(
        settings.embedding_model,
        settings.device,
        settings.encode_chunk_size,
    )
    batcher = DynamicBatcher(
        embedder.encode_sync,
        settings.max_batch_size,
        settings.batch_timeout_ms,
        max_queue_size=settings.max_queue_size,
    )
    await batcher.start()

    rerank_executor = _new_rerank_executor(settings)

    app.state.settings = settings
    app.state.embedder = embedder
    app.state.batcher = batcher
    # reranker 懒加载，见 reranker.py 的说明
    app.state.reranker = LazyReranker(settings.reranker_model, settings.device)
    # 精排限流：默认 1，防止多个 rerank 同时抢 CPU 把 embedding 饿死
    app.state.rerank_semaphore = asyncio.Semaphore(
        max(1, settings.rerank_max_concurrency)
    )
    app.state.rerank_executor = rerank_executor

    logger.info("模型服务就绪，向量维度 %d", embedder.dimension)
    try:
        yield
    finally:
        await batcher.stop()
        rerank_executor.shutdown(wait=False, cancel_futures=True)
        logger.info("模型服务已停止")


app = FastAPI(
    title="向量检索模型服务",
    description="BGE embedding + rerank，供 Java 检索服务批量调用",
    version="0.1.0",
    lifespan=lifespan,
)


@app.exception_handler(QueueFullError)
async def _handle_queue_full(_request, exc: QueueFullError) -> JSONResponse:
    """队列满 = 背压信号，返回 503 让调用方稍后重试。"""
    logger.warning("拒绝请求：%s", exc)
    return JSONResponse(
        status_code=503,
        content={
            "detail": {
                "error": "queue_full",
                "message": str(exc),
            }
        },
    )


@app.get("/health", response_model=HealthResponse)
async def health(response: Response) -> HealthResponse:
    embedder = app.state.embedder
    batcher = app.state.batcher
    reranker = app.state.reranker
    alive = bool(batcher.is_alive())
    if not alive:
        # 503 而不是 200 + status=degraded：Java 侧 isHealthy() 只看状态码，
        # 返回 200 会让它把「worker 已死」当成健康。
        response.status_code = 503
    return HealthResponse(
        status="ok" if alive else "degraded",
        embedding_model=embedder.name,
        dimension=embedder.dimension,
        device=app.state.settings.device,
        reranker_loaded=bool(getattr(reranker, "is_loaded", False)),
    )


@app.post("/embed", response_model=EmbedResponse)
async def embed(request: EmbedRequest) -> EmbedResponse:
    """批量编码。请求会进入动态批处理队列，与同时到达的其他请求合并成一批。"""
    try:
        vectors = await app.state.batcher.encode(request.texts)
    except QueueFullError:
        # 交给全局 handler，返回统一的 503 + JSON detail
        raise
    except RuntimeError as exc:
        # worker 未启动/已停止/异常退出：服务暂时不可用，调用方可以重试
        raise HTTPException(
            status_code=503,
            detail={"error": "batcher_unavailable", "message": str(exc)},
        ) from exc
    except ValueError as exc:
        # 模型输出形状错误/NaN/Inf：这是服务端问题，不能把非法数值写进响应
        raise HTTPException(
            status_code=500,
            detail={"error": "invalid_embedding_output", "message": str(exc)},
        ) from exc

    embedder = app.state.embedder
    return EmbedResponse(
        # tolist() 把 numpy 数组转成原生 float，否则 JSON 序列化会失败
        vectors=vectors.tolist(),
        dimension=embedder.dimension,
        model=embedder.name,
    )


def _rerank_semaphore() -> asyncio.Semaphore:
    """取精排限流器；测试不跑 lifespan 时惰性创建。"""
    semaphore = getattr(app.state, "rerank_semaphore", None)
    if semaphore is None:
        semaphore = asyncio.Semaphore(
            max(1, app.state.settings.rerank_max_concurrency)
        )
        app.state.rerank_semaphore = semaphore
    return semaphore


def _rerank_executor() -> ThreadPoolExecutor:
    """取精排专用线程池；测试不跑 lifespan 时惰性创建。"""
    executor = getattr(app.state, "rerank_executor", None)
    if executor is None or getattr(executor, "_shutdown", False):
        executor = _new_rerank_executor(app.state.settings)
        app.state.rerank_executor = executor
    return executor


@app.post("/rerank", response_model=RerankResponse)
async def rerank(request: RerankRequest) -> RerankResponse:
    """精排。首次调用会触发 reranker 模型加载，会明显慢一些。"""
    loop = asyncio.get_running_loop()
    try:
        async with _rerank_semaphore():
            results = await loop.run_in_executor(
                _rerank_executor(),
                app.state.reranker.rerank_sync,
                request.query,
                request.documents,
                request.top_n,
            )
    except ValueError as exc:
        # 非有限分数等：不能让 NaN/Inf 进入 JSON
        raise HTTPException(
            status_code=500,
            detail={"error": "invalid_rerank_output", "message": str(exc)},
        ) from exc
    except RuntimeError as exc:
        raise HTTPException(
            status_code=503,
            detail={"error": "rerank_unavailable", "message": str(exc)},
        ) from exc
    except Exception as exc:  # noqa: BLE001 - 模型加载等外部失败要变成可读的 503
        logger.exception("精排失败")
        raise HTTPException(
            status_code=503,
            detail={"error": "rerank_failed", "message": str(exc)},
        ) from exc

    return RerankResponse(results=[RerankItem(**item) for item in results])


@app.get("/stats", response_model=BatchStats)
async def stats() -> BatchStats:
    """批处理统计。

    平均批大小是验证动态批处理是否生效的关键指标：
    如果它长期接近 1，说明请求根本没被攒起来，多半是
    uvicorn 的 worker 数 > 1，每个 worker 各有一个队列，请求被打散了。
    """
    return BatchStats(**app.state.batcher.stats())
