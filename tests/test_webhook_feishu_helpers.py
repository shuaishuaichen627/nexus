"""Tests for pure Feishu payload helpers in ``api.webhook``."""

from __future__ import annotations

from unittest.mock import MagicMock

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage

from api.webhook import (
    _extract_feishu_chat_id,
    _feishu_bot_mentioned,
    _feishu_should_run_and_text,
    _final_state_used_tools,
)
from core.config import Settings


def test_feishu_http_webhook_disabled_by_default() -> None:
    f = Settings.model_fields.get("feishu_http_webhook_enabled")
    assert f is not None
    assert f.default is False


def test_feishu_bot_mentioned_explicit_type_bot_without_open_id_filter() -> None:
    payload = {
        "event": {
            "message": {
                "mentions": [
                    {"mentioned_type": "bot", "id": {"open_id": "ou_any"}},
                ],
            },
        },
    }
    assert _feishu_bot_mentioned(payload, None) is True


def test_feishu_bot_mentioned_missing_type_matches_configured_open_id() -> None:
    """lark-oapi marshal 后常无 mentioned_type，长连接群聊依赖 open_id 兜底。"""
    payload = {
        "event": {
            "message": {
                "mentions": [
                    {"id": {"open_id": "ou_my_bot"}, "name": "Bot"},
                ],
            },
        },
    }
    assert _feishu_bot_mentioned(payload, "ou_my_bot") is True
    assert _feishu_bot_mentioned(payload, "ou_other") is False


def test_feishu_bot_mentioned_missing_type_without_open_id_not_guessed() -> None:
    payload = {
        "event": {
            "message": {
                "mentions": [{"id": {"open_id": "ou_human"}, "name": "User"}],
            },
        },
    }
    assert _feishu_bot_mentioned(payload, None) is False


def test_group_plain_text_not_run_without_group_no_mention_opt_in() -> None:
    m = MagicMock()
    m.feishu_reply_trigger = "mention_or_command"
    m.feishu_command_prefix = ""
    m.feishu_bot_open_id = None
    m.feishu_group_without_mentions_as_direct = False
    payload = {
        "header": {"event_type": "im.message.receive_v1"},
        "event": {
            "message": {
                "chat_type": "group",
                "message_id": "x",
                "content": '{"text":"hi"}',
            },
        },
    }
    run, _ = _feishu_should_run_and_text(payload, "hi", m)
    assert run is False


def test_group_plain_text_runs_when_group_no_mention_opt_in() -> None:
    """少数「单聊」会话仍标为 group 且无 mentions 时，需显式开启配置。"""
    m = MagicMock()
    m.feishu_reply_trigger = "mention_or_command"
    m.feishu_command_prefix = ""
    m.feishu_bot_open_id = None
    m.feishu_group_without_mentions_as_direct = True
    payload = {
        "header": {"event_type": "im.message.receive_v1"},
        "event": {
            "message": {
                "chat_type": "group",
                "message_id": "x",
                "content": '{"text":"hi"}',
            },
        },
    }
    run, txt = _feishu_should_run_and_text(payload, "hi", m)
    assert run is True
    assert txt == "hi"


def test_extract_feishu_message_id_falls_back_to_root_id() -> None:
    from api.webhook import _extract_feishu_message_id

    payload = {
        "event": {
            "message": {
                "root_id": "om_root_fallback",
                "chat_type": "p2p",
            }
        }
    }
    assert _extract_feishu_message_id(payload) == "om_root_fallback"


def test_extract_feishu_chat_id_prefers_chat_id() -> None:
    payload = {
        "event": {
            "message": {
                "chat_id": "oc_abc",
                "open_chat_id": "oc_backup",
            }
        }
    }
    assert _extract_feishu_chat_id(payload) == "oc_abc"


def test_extract_feishu_chat_id_falls_back_to_open_chat_id() -> None:
    payload = {"event": {"message": {"open_chat_id": "oc_only"}}}
    assert _extract_feishu_chat_id(payload) == "oc_only"


def test_extract_feishu_chat_id_missing() -> None:
    assert _extract_feishu_chat_id({"event": {"message": {}}}) is None


def test_final_state_used_tools_detects_tool_message() -> None:
    state = {
        "messages": [
            HumanMessage(content="q"),
            AIMessage(content=""),
            ToolMessage(content="{}", tool_call_id="1", name="search_web"),
        ]
    }
    assert _final_state_used_tools(state) is True


def test_final_state_used_tools_false_without_tools() -> None:
    state = {"messages": [HumanMessage(content="q"), AIMessage(content="ok")]}
    assert _final_state_used_tools(state) is False
