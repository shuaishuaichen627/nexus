"""Sliding-window conversation memory backed by Redis (async)."""

from __future__ import annotations

import json
from typing import Any

import redis.asyncio as redis

from core.config import Settings


class MemoryService:
    """
    Per-session chat history stored as a Redis LIST (chronological).

    Key: ``session_id`` (exact Redis key name).
    Sliding window: after each append, LTRIM keeps the last ``memory_window_max_messages``.
    """

    def __init__(self, client: redis.Redis, settings: Settings) -> None:
        self._redis = client
        self._settings = settings

    def _key(self, session_id: str) -> str:
        return session_id

    async def save_message(
        self,
        session_id: str,
        role: str,
        content: str,
        *,
        metadata: dict[str, Any] | None = None,
    ) -> None:
        """Append one message and trim to the configured window size."""
        key = self._key(session_id)
        record: dict[str, Any] = {"role": role, "content": content}
        if metadata:
            record["metadata"] = metadata
        payload = json.dumps(record, ensure_ascii=False)
        max_msgs = self._settings.memory_window_max_messages
        pipe = self._redis.pipeline(transaction=True)
        pipe.rpush(key, payload)
        pipe.ltrim(key, -max_msgs, -1)
        ttl = self._settings.memory_ttl_seconds
        if ttl is not None:
            pipe.expire(key, ttl)
        await pipe.execute()

    async def get_history(self, session_id: str) -> list[dict[str, Any]]:
        """Return messages in chronological order (oldest first)."""
        key = self._key(session_id)
        raw = await self._redis.lrange(key, 0, -1)
        return [json.loads(item) for item in raw]
