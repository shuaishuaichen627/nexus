"""Integration-style tests for response cache (same Redis client mock, set then get)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from services.response_cache import (
    response_cache_key,
    store_cached_answer_sync,
    try_get_cached_answer_sync,
)


@patch("services.response_cache.redis_sync.Redis")
def test_store_then_get_same_key(mock_redis_cls: MagicMock) -> None:
    """模拟同一 Redis：写入后读出，验证键一致且命中。"""
    storage: dict[str, str] = {}

    def _from_url(*_a, **_k):
        client = MagicMock()

        def _get(key: str):
            return storage.get(key)

        def _set(key: str, val: str, ex: int | None = None):
            storage[key] = val
            return True

        client.get.side_effect = _get
        client.set.side_effect = _set
        client.close = MagicMock()
        return client

    mock_redis_cls.from_url.side_effect = lambda *a, **k: _from_url()

    settings = MagicMock()
    settings.response_cache_enabled = True
    settings.redis_url = "redis://mock:6379/0"
    settings.response_cache_key_prefix = "nexus:resp:int:"
    settings.response_cache_ttl_seconds = 300

    chat_id = "oc_test_room"
    question = "今天天气如何"
    answer = "请查看本地气象应用。"

    store_cached_answer_sync(settings, "feishu", chat_id, question, answer)
    assert len(storage) == 1
    expected_key = response_cache_key(settings, "feishu", chat_id, question)
    assert expected_key in storage
    assert storage[expected_key] == answer

    got = try_get_cached_answer_sync(settings, "feishu", chat_id, question)
    assert got == answer


@patch("services.response_cache.redis_sync.Redis")
def test_different_chat_id_no_cross_read(mock_redis_cls: MagicMock) -> None:
    storage: dict[str, str] = {}

    def _from_url(*_a, **_k):
        client = MagicMock()
        client.get.side_effect = lambda k: storage.get(k)
        client.set.side_effect = lambda k, v, ex=None: storage.__setitem__(k, v) or True
        client.close = MagicMock()
        return client

    mock_redis_cls.from_url.side_effect = lambda *a, **k: _from_url()

    settings = MagicMock()
    settings.response_cache_enabled = True
    settings.redis_url = "redis://mock:6379/0"
    settings.response_cache_key_prefix = "nexus:resp:int:"
    settings.response_cache_ttl_seconds = 300

    store_cached_answer_sync(settings, "http", "chat_a", "hello", "reply-a")
    assert try_get_cached_answer_sync(settings, "http", "chat_b", "hello") is None
    assert try_get_cached_answer_sync(settings, "http", "chat_a", "hello") == "reply-a"
