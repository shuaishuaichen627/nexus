"""Unit tests for ``services.response_cache`` (normalize, keys, Redis get/set with mocks)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

import pytest

from services.response_cache import (
    normalize_question,
    response_cache_key,
    store_cached_answer_sync,
    try_get_cached_answer_sync,
)


def test_normalize_question_collapses_whitespace() -> None:
    assert normalize_question("  a   b  ") == "a b"
    assert normalize_question("") == ""


def test_response_cache_key_differs_by_chat_and_scope() -> None:
    s = MagicMock()
    s.response_cache_key_prefix = "p:"
    k1 = response_cache_key(s, "feishu", "oc_1", "hello")
    k2 = response_cache_key(s, "feishu", "oc_2", "hello")
    k3 = response_cache_key(s, "http", "oc_1", "hello")
    assert k1 != k2
    assert k1 != k3


def test_response_cache_key_same_for_equivalent_whitespace() -> None:
    s = MagicMock()
    s.response_cache_key_prefix = "p:"
    assert response_cache_key(s, "http", "c", "a  b") == response_cache_key(s, "http", "c", "a b")


@patch("services.response_cache.redis_sync.Redis")
def test_try_get_returns_string(mock_redis_cls: MagicMock) -> None:
    mock_client = MagicMock()
    mock_client.get.return_value = "cached answer"
    mock_redis_cls.from_url.return_value = mock_client

    settings = MagicMock()
    settings.response_cache_enabled = True
    settings.redis_url = "redis://localhost:6379/0"
    settings.response_cache_key_prefix = "nexus:resp:test:"

    out = try_get_cached_answer_sync(settings, "http", "chat-1", "question?")
    assert out == "cached answer"
    mock_client.close.assert_called_once()


@patch("services.response_cache.redis_sync.Redis")
def test_try_get_disabled_returns_none(mock_redis_cls: MagicMock) -> None:
    settings = MagicMock()
    settings.response_cache_enabled = False
    settings.redis_url = "redis://localhost:6379/0"
    assert try_get_cached_answer_sync(settings, "http", "c", "q") is None
    mock_redis_cls.from_url.assert_not_called()


@patch("services.response_cache.redis_sync.Redis")
def test_store_sets_with_ttl(mock_redis_cls: MagicMock) -> None:
    mock_client = MagicMock()
    mock_redis_cls.from_url.return_value = mock_client

    settings = MagicMock()
    settings.response_cache_enabled = True
    settings.redis_url = "redis://localhost:6379/0"
    settings.response_cache_key_prefix = "nexus:resp:test:"
    settings.response_cache_ttl_seconds = 120

    store_cached_answer_sync(settings, "feishu", "oc_x", "hi", "there")
    mock_client.set.assert_called_once()
    args, kwargs = mock_client.set.call_args
    assert args[1] == "there"
    assert kwargs.get("ex") == 120
    mock_client.close.assert_called_once()
