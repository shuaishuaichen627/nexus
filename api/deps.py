"""Shared FastAPI dependencies (auth, DB sessions, settings)."""

import time
from typing import Annotated

import redis.asyncio as redis
from fastapi import Depends, HTTPException, Request, status

from core.config import Settings, get_settings
from core.security import CurrentSubjectDep
from services.memory_service import MemoryService


def get_app_settings() -> Settings:
    return get_settings()


def get_redis(request: Request) -> redis.Redis:
    return request.app.state.redis


def get_memory_service(
    redis_client: Annotated[redis.Redis, Depends(get_redis)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> MemoryService:
    return MemoryService(redis_client, settings)


async def enforce_chat_rate_limit(
    subject: CurrentSubjectDep,
    redis_client: Annotated[redis.Redis, Depends(get_redis)],
    settings: Annotated[Settings, Depends(get_app_settings)],
) -> str:
    """Redis fixed-window counter per JWT user (sub), max N requests per UTC minute bucket."""
    if settings.rate_limit_fail_open:
        return subject

    bucket = int(time.time()) // 60
    key = f"{settings.rate_limit_key_prefix}{subject}:{bucket}"
    try:
        n = await redis_client.incr(key)
        if n == 1:
            await redis_client.expire(key, 75)
    except Exception as exc:  # pragma: no cover
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail={
                "error": {
                    "message": "Rate limit store unavailable",
                    "type": "api_error",
                    "param": None,
                    "code": "redis_unavailable",
                }
            },
        ) from exc

    limit = max(1, settings.rate_limit_per_minute)
    if n > limit:
        raise HTTPException(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            detail={
                "error": {
                    "message": f"Rate limit exceeded: max {limit} requests per minute.",
                    "type": "rate_limit_error",
                    "param": None,
                    "code": "rate_limit_exceeded",
                }
            },
        )
    return subject


SettingsDep = Annotated[Settings, Depends(get_app_settings)]
RedisDep = Annotated[redis.Redis, Depends(get_redis)]
MemoryServiceDep = Annotated[MemoryService, Depends(get_memory_service)]
RateLimitedSubjectDep = Annotated[str, Depends(enforce_chat_rate_limit)]
