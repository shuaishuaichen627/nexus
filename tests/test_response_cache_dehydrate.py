"""Tests for response-cache key dehydration (gateway small completion)."""

from __future__ import annotations

from unittest.mock import MagicMock, patch

from pydantic import SecretStr

from services.response_cache import normalize_question
from services.response_cache_dehydrate import sync_resolve_response_cache_question_key


def _settings_base() -> MagicMock:
    s = MagicMock()
    s.response_cache_dehydrate_enabled = False
    s.openai_api_key = SecretStr("sk-test")
    s.openai_base_url = "https://gw.example/v1"
    s.response_cache_dehydrate_model = "gpt-4o-mini"
    s.litellm_skip_provider_prefix = False
    s.response_cache_dehydrate_timeout_seconds = 20.0
    s.response_cache_dehydrate_max_context_chars = 8000
    return s


def test_dehydrate_disabled_equals_normalize_last_user() -> None:
    s = _settings_base()
    s.response_cache_dehydrate_enabled = False
    out = sync_resolve_response_cache_question_key(
        s,
        last_user_text="  hello   world  ",
        context_blob="ignored",
    )
    assert out == normalize_question("  hello   world  ")


def test_dehydrate_disabled_empty_last_user() -> None:
    s = _settings_base()
    s.response_cache_dehydrate_enabled = False
    assert (
        sync_resolve_response_cache_question_key(s, last_user_text="   ", context_blob="x")
        == ""
    )


@patch("services.response_cache_dehydrate.httpx.Client")
def test_dehydrate_enabled_uses_first_line(mock_client_cls: MagicMock) -> None:
    s = _settings_base()
    s.response_cache_dehydrate_enabled = True

    mock_resp = MagicMock()
    mock_resp.raise_for_status = MagicMock()
    mock_resp.json.return_value = {
        "choices": [{"message": {"content": "  查询上月账单明细  \nextra"}}]
    }
    mock_http = MagicMock()
    mock_http.post.return_value = mock_resp
    mock_http.__enter__.return_value = mock_http
    mock_http.__exit__.return_value = None
    mock_client_cls.return_value = mock_http

    with patch(
        "services.response_cache_dehydrate._normalize_litellm_model",
        return_value="openai/gpt-4o-mini",
    ):
        out = sync_resolve_response_cache_question_key(
            s,
            last_user_text="账单呢？",
            context_blob="human: 你好",
        )

    assert out == normalize_question("查询上月账单明细")
    mock_http.post.assert_called_once()
    url = mock_http.post.call_args[0][0]
    assert url.endswith("/chat/completions")


@patch("services.response_cache_dehydrate.httpx.Client")
def test_dehydrate_enabled_http_error_falls_back(mock_client_cls: MagicMock) -> None:
    s = _settings_base()
    s.response_cache_dehydrate_enabled = True

    mock_http = MagicMock()
    mock_http.post.side_effect = RuntimeError("network down")
    mock_http.__enter__.return_value = mock_http
    mock_http.__exit__.return_value = None
    mock_client_cls.return_value = mock_http

    with patch(
        "services.response_cache_dehydrate._normalize_litellm_model",
        return_value="openai/gpt-4o-mini",
    ):
        out = sync_resolve_response_cache_question_key(
            s,
            last_user_text="  x y  ",
            context_blob="",
        )

    assert out == normalize_question("x y")


def test_dehydrate_enabled_missing_key_skips_http() -> None:
    s = _settings_base()
    s.response_cache_dehydrate_enabled = True
    s.openai_api_key = None

    with patch("services.response_cache_dehydrate.httpx.Client") as mock_client_cls:
        out = sync_resolve_response_cache_question_key(
            s,
            last_user_text="only last",
            context_blob="ctx",
        )
    mock_client_cls.assert_not_called()
    assert out == normalize_question("only last")
