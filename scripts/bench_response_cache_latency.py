"""
两次相同 POST /v1/chat/stream（同 nexus_chat_id + 同一句用户话），打印整段 SSE 收完的耗时。

第一次预期走 LangGraph（较慢）；在答缓存开启且本轮未走工具时，第二次预期命中 Redis（明显更快）。

用法（服务须已启动，且 .env 里 Redis/网关可用）::

    python scripts/bench_response_cache_latency.py

可选::

    python scripts/bench_response_cache_latency.py --base-url http://127.0.0.1:8001
"""

from __future__ import annotations

import argparse
import os
import sys
import time

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

import httpx

from core.config import get_settings
from core.security import create_access_token


def _drain_sse(url: str, headers: dict[str, str], json_body: dict) -> tuple[int, int]:
    """返回 (http_status, 从发起到收完最后一个字节的毫秒)。"""
    t0 = time.perf_counter()
    with httpx.Client(timeout=httpx.Timeout(300.0, connect=10.0)) as client:
        with client.stream("POST", url, headers=headers, json=json_body) as r:
            status = r.status_code
            for _ in r.iter_bytes():
                pass
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return status, elapsed_ms


def main() -> int:
    ap = argparse.ArgumentParser(description="Bench /v1/chat/stream response cache (2 identical calls).")
    ap.add_argument(
        "--base-url",
        default="",
        help="例如 http://127.0.0.1:8001；默认用本机 NEXUS_HTTP_LISTEN_PORT",
    )
    ap.add_argument(
        "--nexus-chat-id",
        default="bench-response-cache-latency",
        help="固定会话 id，保证两次请求落在同一答缓存桶",
    )
    ap.add_argument(
        "--question",
        default="按公司内部合规要求只回复两个字：好的",
        help="用户句；须能走通模型且尽量不走工具，第二次才会写入/命中答缓存",
    )
    args = ap.parse_args()

    s = get_settings()
    base = (args.base_url or "").strip().rstrip("/")
    if not base:
        base = f"http://127.0.0.1:{s.http_listen_port}"
    url = f"{base}/v1/chat/stream"
    token = create_access_token(s, subject="bench-response-cache-subject")
    headers = {
        "Authorization": f"Bearer {token}",
        "Content-Type": "application/json",
    }
    body: dict = {
        "model": s.openai_model,
        "nexus_chat_id": args.nexus_chat_id,
        "messages": [{"role": "user", "content": args.question}],
        "stream": True,
    }

    print("POST", url)
    print("nexus_chat_id:", body["nexus_chat_id"])
    print("model:", body["model"])
    print("cache_enabled:", s.response_cache_enabled, "dehydrate:", s.response_cache_dehydrate_enabled)
    print()

    for i in (1, 2):
        status, ms = _drain_sse(url, headers, body)
        print(f"round {i}: HTTP {status}  total_ms={ms}")
        if status != 200:
            print("非 200 时请看服务端日志；常见：网关/模型不可达、JWT 不一致、限流。")
            return 1

    print()
    print(
        "解读：若 round 2 明显短于 round 1（通常数量级），说明 Nexus 答缓存命中。"
        "若 NEXUS_RESPONSE_CACHE_DEHYDRATE_ENABLED=true，两轮都会在查缓存前各打一次脱水小请求，"
        "round 2 仍会省掉主 LangGraph 调用。"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
