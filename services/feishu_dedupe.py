"""Feishu im.message.receive_v1 按 message_id 去重（跨 HTTP 与 WS worker 进程）。"""

from __future__ import annotations

import logging
import threading
import time
from typing import TYPE_CHECKING

import redis as redis_sync

if TYPE_CHECKING:
    from core.config import Settings

_log = logging.getLogger(__name__)

_memory_lock = threading.Lock()
_memory_seen_at: dict[str, float] = {}
_MEMORY_MAX_KEYS = 4096


def _memory_should_skip(mid: str, ttl_sec: float) -> bool:
    now = time.monotonic()
    with _memory_lock:
        if len(_memory_seen_at) > _MEMORY_MAX_KEYS:
            cutoff = now - ttl_sec
            dead = [k for k, t in _memory_seen_at.items() if t < cutoff]
            for k in dead[: _MEMORY_MAX_KEYS // 2]:
                _memory_seen_at.pop(k, None)
        prev = _memory_seen_at.get(mid)
        if prev is not None and (now - prev) < ttl_sec:
            return True
        _memory_seen_at[mid] = now
    return False


def should_skip_feishu_duplicate(settings: "Settings", message_id: str | None) -> bool:
    """
    若应跳过本次投递（重复 message_id），返回 True。
    优先 Redis SET NX + EX；失败或未启用时回退进程内内存（仅单进程有效）。
    """
    if not message_id or not str(message_id).strip():
        return False
    mid = str(message_id).strip()
    ttl = int(settings.feishu_dedupe_ttl_seconds)
    prefix = (settings.feishu_dedupe_redis_key_prefix or "nexus:feishu:dedupe:").strip()
    key = f"{prefix}{mid}"

    if settings.feishu_dedupe_redis_enabled:
        try:
            r = redis_sync.Redis.from_url(
                str(settings.redis_url),
                decode_responses=True,
                socket_connect_timeout=2.0,
                socket_timeout=2.0,
            )
            try:
                # True = 首次设置成功 → 不跳过；None = 键已存在 → 跳过
                ok = r.set(key, "1", nx=True, ex=ttl)
                return ok is None
            finally:
                r.close()
        except Exception as e:
            _log.warning(
                "feishu_dedupe_redis_fallback key=%s err=%s: %s",
                key,
                type(e).__name__,
                e,
            )

    return _memory_should_skip(mid, float(ttl))


def release_feishu_duplicate_claim(settings: "Settings", message_id: str | None) -> None:
    """
    释放 ``should_skip_feishu_duplicate`` 占用的去重键（处理失败或未能发出回复时调用，
    避免同一 message_id 在 TTL 内被永久跳过）。
    """
    if not message_id or not str(message_id).strip():
        return
    mid = str(message_id).strip()
    prefix = (settings.feishu_dedupe_redis_key_prefix or "nexus:feishu:dedupe:").strip()
    key = f"{prefix}{mid}"

    if settings.feishu_dedupe_redis_enabled:
        try:
            r = redis_sync.Redis.from_url(
                str(settings.redis_url),
                decode_responses=True,
                socket_connect_timeout=2.0,
                socket_timeout=2.0,
            )
            try:
                r.delete(key)
            finally:
                r.close()
        except Exception as e:
            _log.warning(
                "feishu_dedupe_release_failed key=%s err=%s: %s",
                key,
                type(e).__name__,
                e,
            )

    with _memory_lock:
        _memory_seen_at.pop(mid, None)
