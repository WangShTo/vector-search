"""Settings 的动态环境变量与非法值回退。"""

from __future__ import annotations

import logging

from app.config import Settings, get_settings, reset_settings


def test_settings_reads_current_environment_each_time(monkeypatch):
    monkeypatch.setenv("MAX_BATCH_SIZE", "7")
    assert Settings().max_batch_size == 7

    # 关键：同一个进程里改环境变量后，新实例必须读到新值。
    # 旧实现把 os.getenv 写在类体里，导入后永远读到的是旧值。
    monkeypatch.setenv("MAX_BATCH_SIZE", "9")
    assert Settings().max_batch_size == 9


def test_settings_defaults_when_env_absent(monkeypatch):
    for name in (
        "MAX_BATCH_SIZE",
        "BATCH_TIMEOUT_MS",
        "MAX_QUEUE_SIZE",
        "RERANK_MAX_CONCURRENCY",
        "ENCODE_CHUNK_SIZE",
    ):
        monkeypatch.delenv(name, raising=False)

    settings = Settings()

    assert settings.max_batch_size == 32
    assert settings.batch_timeout_ms == 10
    assert settings.max_queue_size == 256
    assert settings.rerank_max_concurrency == 1
    assert settings.encode_chunk_size == 64


def test_settings_reads_new_fields(monkeypatch):
    monkeypatch.setenv("MAX_QUEUE_SIZE", "64")
    monkeypatch.setenv("RERANK_MAX_CONCURRENCY", "3")

    settings = Settings()

    assert settings.max_queue_size == 64
    assert settings.rerank_max_concurrency == 3


def test_invalid_int_falls_back_and_logs_warning(monkeypatch, caplog):
    monkeypatch.setenv("MAX_BATCH_SIZE", "三十二")

    with caplog.at_level(logging.WARNING):
        settings = Settings()

    assert settings.max_batch_size == 32
    assert "MAX_BATCH_SIZE" in caplog.text


def test_queue_and_concurrency_are_clamped_to_positive(monkeypatch):
    monkeypatch.setenv("MAX_QUEUE_SIZE", "0")
    monkeypatch.setenv("RERANK_MAX_CONCURRENCY", "-2")

    settings = Settings()

    assert settings.max_queue_size == 1
    assert settings.rerank_max_concurrency == 1


def test_removed_batch_timeout_seconds_property():
    # 这个 property 没有任何调用方，留着只会让人以为还有第二套超时语义
    assert not hasattr(Settings(), "batch_timeout_seconds")


def test_reset_settings_reloads_environment(monkeypatch):
    monkeypatch.setenv("MAX_BATCH_SIZE", "11")
    reset_settings()
    assert get_settings().max_batch_size == 11

    monkeypatch.setenv("MAX_BATCH_SIZE", "12")
    reset_settings()
    assert get_settings().max_batch_size == 12
    reset_settings()
