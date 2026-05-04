"""Tests for ``services.feishu_dedupe`` (Redis SET NX mocked)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from services.feishu_dedupe import (
    release_feishu_duplicate_claim,
    should_skip_feishu_duplicate,
)


@patch("services.feishu_dedupe.redis_sync.Redis")
def test_release_deletes_redis_key(mock_redis_cls: MagicMock) -> None:
    mock_client = MagicMock()
    mock_redis_cls.from_url.return_value = mock_client
    settings = MagicMock()
    settings.feishu_dedupe_redis_enabled = True
    settings.redis_url = "redis://localhost:6379/0"
    settings.feishu_dedupe_redis_key_prefix = "nexus:feishu:dedupe:"

    release_feishu_duplicate_claim(settings, "mid-x")
    mock_client.delete.assert_called_once_with("nexus:feishu:dedupe:mid-x")
    mock_client.close.assert_called_once()


@patch("services.feishu_dedupe.redis_sync.Redis")
def test_skip_duplicate_when_set_returns_none(mock_redis_cls: MagicMock) -> None:
    """SET NX returns None when key exists → duplicate → should_skip True."""
    mock_client = MagicMock()
    mock_client.set.return_value = None
    mock_redis_cls.from_url.return_value = mock_client

    settings = MagicMock()
    settings.feishu_dedupe_redis_enabled = True
    settings.redis_url = "redis://localhost:6379/0"
    settings.feishu_dedupe_ttl_seconds = 60

    assert should_skip_feishu_duplicate(settings, "mid-1") is True
    mock_client.set.assert_called_once()


@patch("services.feishu_dedupe.redis_sync.Redis")
def test_not_skip_when_set_succeeds(mock_redis_cls: MagicMock) -> None:
    mock_client = MagicMock()
    mock_client.set.return_value = True
    mock_redis_cls.from_url.return_value = mock_client

    settings = MagicMock()
    settings.feishu_dedupe_redis_enabled = True
    settings.redis_url = "redis://localhost:6379/0"
    settings.feishu_dedupe_ttl_seconds = 60

    assert should_skip_feishu_duplicate(settings, "mid-new") is False
