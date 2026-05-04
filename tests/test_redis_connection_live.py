"""连真实 ``NEXUS_REDIS_URL`` 的冒烟测试（读项目根 ``.env``）。连不上则 skip。"""

from __future__ import annotations

import uuid

import pytest
import redis as redis_sync

from core.config import get_settings
from services.feishu_dedupe import should_skip_feishu_duplicate
from services.response_cache import (
    response_cache_key,
    store_cached_answer_sync,
    try_get_cached_answer_sync,
)


def _redis_client():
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
    except Exception:
        r.close()
        raise
    return s, r


def test_real_redis_ping() -> None:
    """验证 .env 中的 Redis 可达。"""
    r = None
    try:
        _, r = _redis_client()
    except Exception as exc:  # pragma: no cover - 环境相关
        pytest.skip(f"Redis 不可达: {type(exc).__name__}: {exc}")
    finally:
        if r is not None:
            r.close()


def test_real_redis_response_cache_roundtrip() -> None:
    """答缓存：真实 SET/GET，结束后删除测试键。"""
    try:
        base_settings, r = _redis_client()
    except Exception as exc:
        pytest.skip(f"Redis 不可达: {type(exc).__name__}: {exc}")

    suffix = uuid.uuid4().hex[:12]
    chat_id = f"oc_test_{suffix}"
    question = f"pytest live question {suffix}"
    answer = f"pytest live answer {suffix}"

    settings = base_settings.model_copy(update={"response_cache_enabled": True})

    try:
        store_cached_answer_sync(settings, "http", chat_id, question, answer)
        key = response_cache_key(settings, "http", chat_id, question)
        raw = r.get(key)
        assert raw == answer, f"GET 与写入不一致: key={key}"

        got = try_get_cached_answer_sync(settings, "http", chat_id, question)
        assert got == answer

        r.delete(key)
        assert r.get(key) is None
    finally:
        r.close()


def test_real_redis_feishu_dedupe_nx() -> None:
    """飞书去重：SET NX 两次，第二次应视为重复（并清理键）。"""
    try:
        base_settings, r = _redis_client()
    except Exception as exc:
        pytest.skip(f"Redis 不可达: {type(exc).__name__}: {exc}")

    mid = f"om_pytest_{uuid.uuid4().hex[:16]}"
    prefix = (base_settings.feishu_dedupe_redis_key_prefix or "nexus:feishu:dedupe:").strip()
    key = f"{prefix}{mid}"

    settings = base_settings.model_copy(update={"feishu_dedupe_redis_enabled": True})

    try:
        assert should_skip_feishu_duplicate(settings, mid) is False
        assert should_skip_feishu_duplicate(settings, mid) is True
        assert r.get(key) == "1"
        r.delete(key)
    finally:
        r.close()
