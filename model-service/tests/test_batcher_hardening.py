"""DynamicBatcher 加固后的边界用例。

覆盖：背压、生命周期、优雅停止、取消、timeout=0、队头阻塞隔离、
输出形状/有限性校验、专用线程池。

所有测试都用注入的 encode_fn，不 import torch、不下载模型。
"""

from __future__ import annotations

import asyncio
import threading
import time

import numpy as np
import pytest

from app.embedder import DynamicBatcher, QueueFullError


def run(coro):
    return asyncio.run(coro)


class RecordingEncoder:
    def __init__(self, dimension: int = 3) -> None:
        self.calls: list[list[str]] = []
        self.threads: list[str] = []
        self.dimension = dimension

    def __call__(self, texts):
        texts = list(texts)
        self.calls.append(texts)
        self.threads.append(threading.current_thread().name)
        out = np.zeros((len(texts), self.dimension), dtype=np.float32)
        for i, text in enumerate(texts):
            out[i, 0] = float(len(text))
        return out

    @property
    def max_batch(self) -> int:
        return max((len(c) for c in self.calls), default=0)


class GatedEncoder(RecordingEncoder):
    """第一次调用会阻塞，直到 release 被 set —— 用来制造在途/排队状态。"""

    def __init__(self, release: threading.Event, dimension: int = 3) -> None:
        super().__init__(dimension)
        self.release = release

    def __call__(self, texts):
        texts = list(texts)
        if any(text == "block" for text in texts):
            self.release.wait(timeout=3.0)
        return super().__call__(texts)


def test_encode_before_start_raises_runtime_error():
    batcher = DynamicBatcher(RecordingEncoder(), max_batch_size=8, timeout_ms=10)

    with pytest.raises(RuntimeError, match="尚未启动"):
        run(batcher.encode(["x"]))

    run(batcher.stop())


def test_encode_after_stop_raises_runtime_error():
    async def main():
        batcher = DynamicBatcher(RecordingEncoder(), max_batch_size=8, timeout_ms=10)
        await batcher.start()
        await batcher.stop()
        with pytest.raises(RuntimeError, match="已停止"):
            await batcher.encode(["x"])

    run(main())


def test_is_alive_tracks_lifecycle():
    async def main():
        batcher = DynamicBatcher(RecordingEncoder(), max_batch_size=8, timeout_ms=10)
        assert batcher.is_alive() is False
        await batcher.start()
        assert batcher.is_alive() is True
        await batcher.stop()
        assert batcher.is_alive() is False

    run(main())


def test_worker_death_is_detected_and_encode_fails_fast():
    async def main():
        batcher = DynamicBatcher(RecordingEncoder(), max_batch_size=8, timeout_ms=10)
        await batcher.start()
        task = batcher._worker_task
        assert task is not None
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task

        with pytest.raises(RuntimeError, match="worker 已退出"):
            await batcher.encode(["x"])
        assert batcher.is_alive() is False
        await batcher.stop()

    run(main())


def test_queue_full_raises_immediately_without_waiting():
    async def main():
        release = threading.Event()
        batcher = DynamicBatcher(
            GatedEncoder(release),
            max_batch_size=1,
            timeout_ms=5,
            max_queue_size=2,
        )
        await batcher.start()
        tasks = []
        try:
            # 先让第一条真正进入推理线程（否则它可能还在队列里，
            # 后面的请求会先把它挤掉，测试就变成看调度运气）
            tasks.append(asyncio.create_task(batcher.encode(["block"])))
            await asyncio.sleep(0.05)
            tasks += [
                asyncio.create_task(batcher.encode([f"t{i}"])) for i in range(2)
            ]
            await asyncio.sleep(0.05)
            started = time.monotonic()
            with pytest.raises(QueueFullError):
                await batcher.encode(["overflow"])
            assert time.monotonic() - started < 0.5, "队列满必须立刻失败，不能挂住"
        finally:
            release.set()
            await batcher.stop()
            await asyncio.gather(*tasks, return_exceptions=True)

    run(main())


def test_stop_fails_queued_and_inflight_futures():
    async def main():
        release = threading.Event()
        batcher = DynamicBatcher(
            GatedEncoder(release),
            max_batch_size=1,
            timeout_ms=0,
            max_queue_size=16,
        )
        await batcher.start()
        first = asyncio.create_task(batcher.encode(["block"]))
        await asyncio.sleep(0.03)  # 第一条进入 worker，推理线程被阻塞
        queued = [asyncio.create_task(batcher.encode(["q"])) for _ in range(3)]
        await asyncio.sleep(0.03)  # 其余三条排进队列

        await batcher.stop()
        release.set()

        results = await asyncio.gather(first, *queued, return_exceptions=True)
        assert all(isinstance(r, RuntimeError) for r in results), results

    run(main())


def test_cancelled_client_is_skipped_before_encode():
    async def main():
        encoder = RecordingEncoder()
        batcher = DynamicBatcher(encoder, max_batch_size=8, timeout_ms=20)
        await batcher.start()
        try:
            cancelled = asyncio.create_task(batcher.encode(["cancelled"]))
            await asyncio.sleep(0)  # 让它入队并开始等待
            cancelled.cancel()
            with pytest.raises(asyncio.CancelledError):
                await cancelled

            result = await batcher.encode(["kept"])
            assert result.shape[0] == 1
            flat = [text for call in encoder.calls for text in call]
            assert "cancelled" not in flat, "已取消的请求不该调用模型"
            assert flat.count("kept") == 1
        finally:
            await batcher.stop()

    run(main())


def test_timeout_zero_drains_ready_queue():
    async def main():
        release = threading.Event()
        encoder = GatedEncoder(release)
        batcher = DynamicBatcher(encoder, max_batch_size=10, timeout_ms=0)
        await batcher.start()
        try:
            blocker = asyncio.create_task(batcher.encode(["block"]))
            await asyncio.sleep(0.03)  # 确保 worker 正在执行第一条
            waiting = [
                asyncio.create_task(batcher.encode([f"t{i}"])) for i in range(5)
            ]
            await asyncio.sleep(0.03)  # 五条都已在队列里就绪
            release.set()

            await asyncio.gather(blocker, *waiting)
            assert encoder.max_batch == 5, f"timeout=0 应一次取走 5 条，实际 {encoder.max_batch}"
        finally:
            release.set()
            await batcher.stop()

    run(main())


def test_bulk_request_is_buffered_not_merged_into_small_batch():
    async def main():
        encoder = RecordingEncoder()
        batcher = DynamicBatcher(encoder, max_batch_size=32, timeout_ms=30)
        await batcher.start()
        try:
            small = batcher.encode([f"s{i}" for i in range(20)])
            await asyncio.sleep(0.03)  # 让 worker 先拿到 small
            big = batcher.encode([f"b{i}" for i in range(50)])

            results = await asyncio.gather(small, big)
            assert results[0].shape[0] == 20
            assert results[1].shape[0] == 50

            lengths = sorted(len(call) for call in encoder.calls)
            assert lengths == [20, 50], f"大请求应被缓冲到下一批，实际批次 {lengths}"
            assert encoder.max_batch <= 50
        finally:
            await batcher.stop()

    run(main())


def test_encode_output_must_be_2d():
    async def main():
        batcher = DynamicBatcher(
            lambda texts: np.zeros(len(texts)), max_batch_size=8, timeout_ms=5
        )
        await batcher.start()
        try:
            with pytest.raises(ValueError, match="二维"):
                await batcher.encode(["a", "b"])
        finally:
            await batcher.stop()

    run(main())


def test_encode_output_row_count_must_match():
    async def main():
        batcher = DynamicBatcher(
            lambda texts: np.zeros((len(texts) + 1, 3), dtype=np.float32),
            max_batch_size=8,
            timeout_ms=5,
        )
        await batcher.start()
        try:
            with pytest.raises(ValueError, match="行数"):
                await batcher.encode(["a", "b"])
        finally:
            await batcher.stop()

    run(main())


def test_encode_output_must_be_finite():
    def nan_encoder(texts):
        out = np.zeros((len(texts), 3), dtype=np.float32)
        out[0, 0] = np.nan
        return out

    async def main():
        batcher = DynamicBatcher(nan_encoder, max_batch_size=8, timeout_ms=5)
        await batcher.start()
        try:
            with pytest.raises(ValueError, match="NaN/Infinity"):
                await batcher.encode(["a"])
        finally:
            await batcher.stop()

    run(main())


def test_embedding_runs_on_dedicated_executor_thread():
    async def main():
        encoder = RecordingEncoder()
        batcher = DynamicBatcher(encoder, max_batch_size=8, timeout_ms=5)
        await batcher.start()
        try:
            await batcher.encode(["x"])
        finally:
            await batcher.stop()

        assert encoder.threads, "encode_fn 没有被调用"
        assert all(name.startswith("embedding") for name in encoder.threads), (
            f"推理应在专用线程池执行，实际线程 {encoder.threads}"
        )

    run(main())
