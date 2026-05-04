"""Ping Redis from NEXUS_REDIS_URL / .env."""

import asyncio
import sys

import redis.asyncio as redis

sys.path.insert(0, ".")
from core.config import get_settings  # noqa: E402


async def main() -> int:
    s = get_settings()
    url = str(s.redis_url)
    client = redis.from_url(url, decode_responses=True)
    try:
        pong = await client.ping()
        print("REDIS_OK", repr(pong), "url_host=", url.split("@")[-1] if "@" in url else url)
        return 0
    except Exception as e:
        print("REDIS_FAIL", type(e).__name__, str(e)[:200])
        return 1
    finally:
        await client.aclose()


if __name__ == "__main__":
    raise SystemExit(asyncio.run(main()))
