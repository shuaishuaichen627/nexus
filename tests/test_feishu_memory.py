"""Feishu Redis memory helpers (uses live Redis when available)."""

from __future__ import annotations

import asyncio
import uuid

import pytest
import redis as redis_sync
from langchain_core.messages import AIMessage, HumanMessage

from core.config import Settings, get_settings
from services.feishu_memory import (
    append_feishu_memory_exchange,
    build_feishu_messages_with_memory,
    feishu_memory_session_id,
)


def test_feishu_memory_session_id() -> None:
    assert feishu_memory_session_id("oc_abc") == "nexus:conv:feishu:oc_abc"


def test_feishu_memory_session_id_empty_raises() -> None:
    with pytest.raises(ValueError):
        feishu_memory_session_id("")


def test_build_without_chat_id() -> None:
    s = Settings.model_construct()
    out = asyncio.run(build_feishu_messages_with_memory(s, None, "你好"))
    assert len(out) == 1
    assert isinstance(out[0], HumanMessage)
    assert out[0].content == "你好"


def test_build_blank_chat_id() -> None:
    s = Settings.model_construct()
    out = asyncio.run(build_feishu_messages_with_memory(s, "   ", "第二轮"))
    assert len(out) == 1
    assert out[0].content == "第二轮"


def test_roundtrip_sliding_memory() -> None:
    get_settings.cache_clear()
    s = get_settings()
    r = redis_sync.Redis.from_url(
        str(s.redis_url),
        decode_responses=True,
        socket_connect_timeout=5,
        socket_timeout=5,
    )
    try:
        r.ping()
    except Exception as exc:  # pragma: no cover
        pytest.skip(f"Redis 不可达: {type(exc).__name__}: {exc}")
    finally:
        r.close()

    cid = f"oc_mem_{uuid.uuid4().hex[:16]}"
    key = feishu_memory_session_id(cid)

    async def _run() -> None:
        m1 = await build_feishu_messages_with_memory(s, cid, "第一轮问题")
        assert len(m1) == 1 and m1[0].content == "第一轮问题"
        await append_feishu_memory_exchange(s, cid, "第一轮问题", "第一轮回答")
        m2 = await build_feishu_messages_with_memory(s, cid, "关键方案详细点")
        assert len(m2) == 3
        assert isinstance(m2[0], HumanMessage)
        assert m2[0].content == "第一轮问题"
        assert isinstance(m2[1], AIMessage)
        assert m2[1].content == "第一轮回答"
        assert isinstance(m2[2], HumanMessage)
        assert m2[2].content == "关键方案详细点"

    try:
        asyncio.run(_run())
    finally:
        r2 = redis_sync.Redis.from_url(
            str(s.redis_url),
            decode_responses=True,
            socket_connect_timeout=5,
            socket_timeout=5,
        )
        try:
            r2.delete(key)
        finally:
            r2.close()
