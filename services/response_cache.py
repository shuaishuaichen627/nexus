"""Nexus 侧「答」缓存：按 chat_id + 规范化用户句，命中则不调模型/工具。"""

from __future__ import annotations

import hashlib
import logging
from typing import TYPE_CHECKING

import redis as redis_sync

if TYPE_CHECKING:
    from core.config import Settings

_log = logging.getLogger(__name__)


def normalize_question(text: str) -> str:
    """用于键的稳定化：去首尾空白、折叠连续空白。"""
    return " ".join((text or "").strip().split())


def _redis_safe_chat_id(chat_id: str) -> str:
    return "".join(c if c.isalnum() or c in "._-:" else "_" for c in chat_id)[:180]


def response_cache_key(settings: "Settings", scope: str, chat_id: str, question: str) -> str:
    """scope: ``feishu`` | ``http``。"""
    prefix = (settings.response_cache_key_prefix or "nexus:resp:v1:").strip()
    norm = normalize_question(question)
    digest = hashlib.sha256(norm.encode("utf-8")).hexdigest()[:32]
    return f"{prefix}{scope}:{_redis_safe_chat_id(chat_id)}:{digest}"


def try_get_cached_answer_sync(settings: "Settings", scope: str, chat_id: str, question: str) -> str | None:
    if not settings.response_cache_enabled:
        return None
    cid = (chat_id or "").strip()
    if not cid or not normalize_question(question):
        return None
    key = response_cache_key(settings, scope, cid, question)
    try:
        r = redis_sync.Redis.from_url(
            str(settings.redis_url),
            decode_responses=True,
            socket_connect_timeout=2.0,
            socket_timeout=2.0,
        )
        try:
            v = r.get(key)
            if isinstance(v, str) and v.strip():
                _log.info("response_cache_hit key=%s", key)
                return v
        finally:
            r.close()
    except Exception as e:
        _log.warning("response_cache_get_failed key=%s err=%s", key, type(e).__name__)
    return None


def store_cached_answer_sync(
    settings: "Settings",
    scope: str,
    chat_id: str,
    question: str,
    answer: str,
) -> None:
    if not settings.response_cache_enabled:
        return
    cid = (chat_id or "").strip()
    text = (answer or "").strip()
    if not cid or not normalize_question(question) or not text:
        return
    key = response_cache_key(settings, scope, cid, question)
    ttl = int(settings.response_cache_ttl_seconds)
    try:
        r = redis_sync.Redis.from_url(
            str(settings.redis_url),
            decode_responses=True,
            socket_connect_timeout=2.0,
            socket_timeout=2.0,
        )
        try:
            r.set(key, text, ex=ttl)
            _log.info("response_cache_set key=%s ttl=%s", key, ttl)
        finally:
            r.close()
    except Exception as e:
        _log.warning("response_cache_set_failed key=%s err=%s", key, type(e).__name__)
