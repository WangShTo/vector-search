"""动态批处理 + embedding。

## 为什么需要动态批处理

模型推理的成本几乎全部在「一次 forward」的固定开销上，不在文本条数上。
如果每个 HTTP 请求各自调用一次模型：

    100 个并发请求 -> 100 次 forward -> 每次只处理 1 条文本 -> 吞吐极低

动态批处理把时间窗口内到达的请求攒成一批，一次 forward 全部处理：

    100 个并发请求 -> 1 次 forward 处理 100 条文本 -> 吞吐提升一个数量级

代价是每个请求多等最多 batch_timeout_ms 毫秒。这就是**吞吐与延迟的权衡**，
也是这类系统最经典的面试题。

## 实现要点

- worker 是**单线程事件循环 + 专用线程池执行推理**：推理是阻塞的 CPU/GPU 操作，
  直接放在事件循环里会卡死整个服务；专用线程池也保证 rerank 不会和 embed 抢线程
- 用 future 把「攒批」和「等待结果」解耦，调用方看起来仍在 await 自己的请求
- 每个请求拿回的向量切片严格对应它自己的 texts，靠 offset 累积保证顺序不错乱

## 生命周期与背压

- 队列有界（默认 256）。满了立刻抛 `QueueFullError`，由 HTTP 层转 503；
  **绝不无限排队** —— 无限队列在过载时只会把内存吃光，然后整个进程一起死。
- `encode()` 会检查 worker 是否还活着。worker 异常退出后再调用会立刻
  `RuntimeError`，而不是把 future 挂在一个永远不会有人处理的队列里。
- `stop()` 取消 worker 后会把队列里剩余的、以及正在推理的 future 全部
  以异常结束。调用方要么拿到结果，要么拿到异常，不存在第三种状态。
"""

from __future__ import annotations

import asyncio
import logging
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from typing import Callable, Sequence

import numpy as np

logger = logging.getLogger(__name__)


class QueueFullError(RuntimeError):
    """动态批处理队列已满 —— 背压信号，调用方应稍后重试。"""


@dataclass(slots=True)
class _QueuedRequest:
    """队列里的一项。

    ``enqueued_at`` 是入队时刻：攒批的 deadline 必须从**请求入队时**算起，
    而不是从 worker 取到它时算起。否则一个在队列里排了很久的请求
    还要再等一个完整超时，延迟被无谓放大。
    """

    texts: list[str]
    future: asyncio.Future[np.ndarray]
    enqueued_at: float


class DynamicBatcher:
    """把并发的小请求聚合成大 batch。"""

    def __init__(
        self,
        encode_fn: Callable[[Sequence[str]], np.ndarray],
        max_batch_size: int,
        timeout_ms: int,
        max_queue_size: int = 256,
        executor: ThreadPoolExecutor | None = None,
    ) -> None:
        self._encode = encode_fn
        self._max_batch_size = max(1, max_batch_size)
        self._timeout_s = max(0.0, timeout_ms / 1000.0)
        self._max_queue_size = max(1, max_queue_size)
        self._queue: asyncio.Queue[_QueuedRequest] = asyncio.Queue(
            maxsize=self._max_queue_size
        )
        self._buffered: _QueuedRequest | None = None
        self._worker_task: asyncio.Task[None] | None = None
        self._worker_error: BaseException | None = None
        self._started = False
        self._stopped = False
        self._executor = executor or self._new_executor()
        self._executor_shutdown = False
        self._inflight: set[asyncio.Future[np.ndarray]] = set()
        self._batches = 0
        self._texts = 0
        self._max_observed = 0

    def _new_executor(self) -> ThreadPoolExecutor:
        return ThreadPoolExecutor(max_workers=1, thread_name_prefix="embedding")

    # ------------------------------------------------------------------
    # 生命周期
    # ------------------------------------------------------------------

    async def start(self) -> None:
        if self._worker_task is not None and not self._worker_task.done():
            return
        if self._stopped or self._executor_shutdown:
            # 允许 stop 之后重新 start：队列和线程池都要换新的，
            # 旧队列里残留的请求在 stop 时已经被失败掉了
            self._queue = asyncio.Queue(maxsize=self._max_queue_size)
            self._buffered = None
            self._executor = self._new_executor()
            self._executor_shutdown = False
        self._started = True
        self._stopped = False
        self._worker_error = None
        self._worker_task = asyncio.create_task(self._run(), name="dynamic-batcher")
        logger.info(
            "动态批处理已启动: max_batch_size=%d, timeout=%.1fms, max_queue=%d",
            self._max_batch_size,
            self._timeout_s * 1000,
            self._max_queue_size,
        )

    async def stop(self) -> None:
        """停止 worker，并让所有排队/在途请求立刻拿到异常。"""
        self._stopped = True
        task = self._worker_task
        if task is not None:
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
            finally:
                self._worker_task = None
        # worker 的 finally 已经失败过一轮；这里再兜底一次，
        # 覆盖「stop 时队列里又进来一条」的窗口
        self._fail_pending(RuntimeError("DynamicBatcher 已停止"))
        if not self._executor_shutdown:
            # wait=False：不阻塞事件循环去等一个可能卡在模型 forward 里的线程。
            # 调用方的 future 已经在上面被失败掉，不会挂住。
            self._executor.shutdown(wait=False, cancel_futures=True)
            self._executor_shutdown = True
        logger.info("动态批处理已停止")

    def is_alive(self) -> bool:
        """worker 是否在运行。用于 /health 与 encode 的生命周期守卫。"""
        task = self._worker_task
        return (
            self._started
            and not self._stopped
            and task is not None
            and not task.done()
        )

    def _ensure_available(self) -> None:
        if not self._started:
            raise RuntimeError("DynamicBatcher 尚未启动，请先 await start()")
        if self._stopped:
            raise RuntimeError("DynamicBatcher 已停止，不能继续提交请求")
        task = self._worker_task
        if task is None or task.done():
            detail = f"（worker 异常: {self._worker_error!r}）" if self._worker_error else ""
            raise RuntimeError(f"DynamicBatcher worker 已退出{detail}")

    # ------------------------------------------------------------------
    # 调用入口
    # ------------------------------------------------------------------

    async def encode(self, texts: Sequence[str]) -> np.ndarray:
        """编码一批文本。调用方感知不到攒批过程，只是 await 自己的结果。"""
        self._ensure_available()
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)

        loop = asyncio.get_running_loop()
        future: asyncio.Future[np.ndarray] = loop.create_future()
        request = _QueuedRequest(list(texts), future, loop.time())
        try:
            # put_nowait + QueueFull：队列满时**立刻**失败，不 await、不阻塞。
            # 用 await put() 会在队列满时把 HTTP 请求挂起，过载时越积越多。
            self._queue.put_nowait(request)
        except asyncio.QueueFull:
            future.cancel()
            raise QueueFullError(
                f"动态批处理队列已满（上限 {self._max_queue_size} 条请求），请稍后重试"
            ) from None

        # 入队和 worker 退出之间存在窗口：worker 可能在 finally 里刚把队列排空，
        # 这条请求才进来。再检查一次，否则它会永远挂在队列里。
        if not self.is_alive():
            future.cancel()
            raise RuntimeError("DynamicBatcher worker 已退出，请求未被处理")

        try:
            return await future
        except asyncio.CancelledError:
            # 调用方被取消：把 future 也取消，dispatch 会跳过它，
            # 不再为一个没人要的结果调用模型
            future.cancel()
            raise

    # ------------------------------------------------------------------
    # worker
    # ------------------------------------------------------------------

    async def _run(self) -> None:
        try:
            await self._worker_loop()
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # noqa: BLE001 - worker 不能静默死掉
            self._worker_error = exc
            logger.exception("动态批处理 worker 异常退出")
        finally:
            # 正常取消、异常退出都要把残留请求结束掉。
            # 这里用 RuntimeError 包装：调用方需要的是「服务不可用」，
            # 而不是一个内部实现细节。
            self._fail_pending(RuntimeError("DynamicBatcher worker 已退出"))

    async def _worker_loop(self) -> None:
        loop = asyncio.get_running_loop()
        while True:
            first = self._buffered
            self._buffered = None
            if first is None:
                first = await self._queue.get()

            batch = [first]
            pending_texts = len(first.texts)
            # deadline 从入队时刻算起，见 _QueuedRequest 的说明
            deadline = first.enqueued_at + self._timeout_s

            while pending_texts < self._max_batch_size:
                if self._buffered is not None:
                    item = self._buffered
                    self._buffered = None
                elif self._timeout_s <= 0:
                    # timeout=0 的正确语义是「不等待，但把已经就绪的都拿走」。
                    # 用 wait_for(timeout=0) 只会立刻超时，队列里已有的请求
                    # 要等下一条新请求进来才被处理 —— 这就是吞吐塌掉的原因。
                    try:
                        item = self._queue.get_nowait()
                    except asyncio.QueueEmpty:
                        break
                else:
                    remaining = deadline - loop.time()
                    if remaining <= 0:
                        break
                    try:
                        item = await asyncio.wait_for(
                            self._queue.get(), timeout=remaining
                        )
                    except asyncio.TimeoutError:
                        break

                # 请求不可拆分。若合并会让批次超过软目标，就把它留到下一批：
                # 强行合并会让一个大请求把后面的小请求全部堵在同一个 forward 里
                #（队头阻塞），而直接丢弃又不行 —— 缓冲 peek 是最好的折中。
                if (
                    pending_texts > 0
                    and pending_texts + len(item.texts) > self._max_batch_size
                ):
                    self._buffered = item
                    break

                batch.append(item)
                pending_texts += len(item.texts)

            await self._dispatch(batch)

    async def _dispatch(self, batch: list[_QueuedRequest]) -> None:
        # 调用方已经取消/超时的请求不能浪费一次模型 forward。
        # 必须在拼 flat 之前过滤，否则 shape 校验和切片都会错位。
        batch = [request for request in batch if not request.future.done()]
        if not batch:
            return

        flat: list[str] = [text for request in batch for text in request.texts]
        futures = [request.future for request in batch]
        self._inflight.update(futures)

        self._batches += 1
        self._texts += len(flat)
        self._max_observed = max(self._max_observed, len(flat))
        logger.debug("执行批次: %d 个请求 / %d 条文本", len(batch), len(flat))

        loop = asyncio.get_running_loop()
        try:
            # 推理是阻塞调用，必须扔到专用线程池，否则会阻塞事件循环、
            # 导致攒批机制本身失效（新请求进不来，永远攒不满）
            raw = await loop.run_in_executor(self._executor, self._encode, flat)
            vectors = self._validate_output(raw, len(flat))
        except asyncio.CancelledError:
            self._fail_batch(batch, RuntimeError("批量编码被取消"))
            raise
        except BaseException as exc:  # noqa: BLE001 - 必须把异常传给每个等待者
            logger.exception("批量编码失败，共 %d 条文本", len(flat))
            self._fail_batch(
                batch,
                exc if isinstance(exc, Exception) else RuntimeError(f"批量编码失败: {exc!r}"),
            )
            if not isinstance(exc, Exception):
                raise
            return
        finally:
            self._inflight.difference_update(futures)

        # 按 offset 切回各请求自己的那一段，顺序严格对应
        offset = 0
        for request in batch:
            size = len(request.texts)
            chunk = vectors[offset : offset + size]
            offset += size
            if not request.future.done():
                request.future.set_result(chunk)

    @staticmethod
    def _validate_output(vectors: object, expected_rows: int) -> np.ndarray:
        """encode_fn 的输出必须是「行数正确、全部有限」的二维数组。

        这是 Java 侧无法补救的一类错误：NaN/Inf 一旦进了 JSON，
        要么被序列化成非法 JSON，要么在余弦计算里静默传播。
        """
        array = np.asarray(vectors)
        if array.ndim != 2:
            raise ValueError(
                f"encode_fn 返回值必须是二维数组，实际是 {array.ndim} 维"
            )
        if array.shape[0] != expected_rows:
            raise ValueError(
                f"encode_fn 返回的向量行数 {array.shape[0]} 与文本条数 {expected_rows} 不一致"
            )
        try:
            finite = bool(np.all(np.isfinite(array)))
        except TypeError as exc:
            raise ValueError("encode_fn 返回了非数值数组") from exc
        if not finite:
            raise ValueError("encode_fn 返回了 NaN/Infinity，拒绝返回给调用方")
        return array

    def _fail_batch(self, batch: list[_QueuedRequest], exc: BaseException) -> None:
        for request in batch:
            self._fail_future(request.future, exc)

    def _fail_pending(self, exc: BaseException) -> None:
        pending: list[_QueuedRequest] = []
        while True:
            try:
                pending.append(self._queue.get_nowait())
            except asyncio.QueueEmpty:
                break
        if self._buffered is not None:
            pending.append(self._buffered)
            self._buffered = None
        for request in pending:
            self._fail_future(request.future, exc)
        for future in list(self._inflight):
            self._fail_future(future, exc)

    @staticmethod
    def _fail_future(
        future: asyncio.Future[np.ndarray], exc: BaseException
    ) -> None:
        if future.done():
            return
        try:
            future.set_exception(exc)
        except (RuntimeError, asyncio.InvalidStateError):
            # future 在检查与 set 之间被取消：忽略，调用方已经不需要结果了
            pass

    # ------------------------------------------------------------------
    # 观测
    # ------------------------------------------------------------------

    def stats(self) -> dict[str, float | int]:
        return {
            "batches": self._batches,
            "texts": self._texts,
            "max_observed_batch": self._max_observed,
            "average_batch_size": (self._texts / self._batches) if self._batches else 0.0,
        }


class EmbeddingModel:
    """BGE 句向量模型封装。"""

    def __init__(self, model_name: str, device: str, chunk_size: int = 64) -> None:
        # 延迟 import：让 --help / 配置校验之类的路径不必加载 torch
        from sentence_transformers import SentenceTransformer

        logger.info("正在加载 embedding 模型: %s (device=%s)", model_name, device)
        self._model = SentenceTransformer(model_name, device=device)
        self._model_name = model_name
        self._chunk_size = max(1, chunk_size)
        self._dimension = int(self._model.get_sentence_embedding_dimension())
        logger.info("模型加载完成，输出维度 %d", self._dimension)

    @property
    def dimension(self) -> int:
        return self._dimension

    @property
    def name(self) -> str:
        return self._model_name

    def encode_sync(self, texts: Sequence[str]) -> np.ndarray:
        """同步编码 —— 由 DynamicBatcher 在线程池里调用。

        normalize_embeddings=True 让输出直接是单位向量，
        这样内积就等于余弦相似度，Java 侧不必再做一次归一化。
        （Java 侧仍会归一化，是幂等的，属于防御性冗余。）
        """
        return self._model.encode(
            list(texts),
            batch_size=self._chunk_size,
            normalize_embeddings=True,
            convert_to_numpy=True,
            show_progress_bar=False,
        )
