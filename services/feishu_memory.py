"""Feishu 会话：按 chat_id 使用 Redis 滑动记忆（与 MemoryService 一致）。"""

from __future__ import annotations

from typing import Any

import redis.asyncio as redis
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage

from core.config import Settings
from services.memory_service import MemoryService


def feishu_memory_session_id(chat_id: str) -> str:
    """Redis LIST 键；带前缀避免与裸 chat_id 撞库。"""
    cid = (chat_id or "").strip()
    if not cid:
        raise ValueError("chat_id required for feishu_memory_session_id")
    return f"nexus:conv:feishu:{cid}"


def _row_to_message(row: dict[str, Any]) -> BaseMessage | None:
    role = str(row.get("role") or "").strip().lower()
    content = str(row.get("content") or "")
    if not content:
        return None
    if role in ("user", "human"):
        return HumanMessage(content=content)
    if role in ("assistant", "ai"):
        return AIMessage(content=content)
    return None


async def build_feishu_messages_with_memory(
    settings: Settings,
    chat_id: str | None,
    latest_user_text: str,
) -> list[BaseMessage]:
    """历史（Redis）+ 当前用户句 → LangGraph ``messages`` 初始列表。"""
    text = (latest_user_text or "").strip()
    if not text:
        return [HumanMessage(content="")]
    if not (chat_id or "").strip():
        return [HumanMessage(content=text)]

    url = str(settings.redis_url)
    client = redis.from_url(url, decode_responses=True)
    try:
        mem = MemoryService(client, settings)
        sid = feishu_memory_session_id(chat_id)
        hist = await mem.get_history(sid)
        out: list[BaseMessage] = []
        for row in hist:
            m = _row_to_message(row)
            if m is not None:
                out.append(m)
        out.append(HumanMessage(content=text))
        return out
    finally:
        await client.aclose()


async def append_feishu_memory_exchange(
    settings: Settings,
    chat_id: str | None,
    user_text: str,
    assistant_text: str,
) -> None:
    """本轮用户句 + 助手回复写入 Redis（滑动窗口由 MemoryService 维护）。"""
    if not (chat_id or "").strip():
        return
    u = (user_text or "").strip()
    a = (assistant_text or "").strip()
    if not u or not a:
        return

    url = str(settings.redis_url)
    client = redis.from_url(url, decode_responses=True)
    try:
        mem = MemoryService(client, settings)
        sid = feishu_memory_session_id(chat_id)
        await mem.save_message(sid, "user", u)
        await mem.save_message(sid, "assistant", a)
    finally:
        await client.aclose()
