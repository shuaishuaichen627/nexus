"""End-to-end smoke: RAG, guardrails, JWT, Redis memory (optional), FastAPI + SSE chat."""

from __future__ import annotations

import asyncio
import json
import os
import re
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

# Local e2e without Redis: skip strict per-minute counter (never use in production).
os.environ.setdefault("NEXUS_RATE_LIMIT_FAIL_OPEN", "true")

import redis.asyncio as redis
from fastapi.testclient import TestClient

from core.config import Settings, get_settings
from core.guardrails import input_blocked_reason
from core.security import create_access_token, decode_access_token
from main import app
from services.memory_service import MemoryService
from services.rag_service import RAGService


def _parse_sse_events(body: str) -> list[dict]:
    """Best-effort: extract JSON objects from `data: {...}` lines."""
    out: list[dict] = []
    for line in body.splitlines():
        if line.startswith("data:"):
            raw = line[5:].strip()
            if not raw:
                continue
            try:
                out.append(json.loads(raw))
            except json.JSONDecodeError:
                out.append({"_raw": raw})
    return out


def main() -> int:
    print("== 1) RAG hybrid (Chroma + BM25 + RRF) ==")
    s_rag = Settings.model_construct(
        rag_enabled=True,
        rag_embedding_provider="chroma_default",
        rag_chroma_persist_dir=None,
        rag_collection_name="nexus_e2e_smoke",
    )
    rag = RAGService(s_rag)
    hits = rag.hybrid_search("离职账号", top_k=2)
    assert hits, "RAG should return hits"
    print("   top_id:", hits[0]["id"])

    print("== 2) Guardrails ==")
    assert input_blocked_reason("terror attack plan") == "input_policy_violation"
    assert input_blocked_reason("你好") is None
    print("   sensitive block + clean input OK")

    print("== 3) JWT round-trip ==")
    s = get_settings()
    token = create_access_token(s, subject="e2e-user")
    claims = decode_access_token(token, s)
    assert claims.get("sub") == "e2e-user"
    print("   sub:", claims.get("sub"))

    print("== 4) Redis + MemoryService (optional) ==")

    async def _redis_mem() -> bool:
        client = redis.from_url(
            str(s.redis_url),
            encoding="utf-8",
            decode_responses=True,
        )
        try:
            await client.ping()
        except Exception as e:  # pragma: no cover
            print("   skip:", type(e).__name__, str(e)[:120])
            await client.aclose()
            return False
        mem = MemoryService(client, s)
        await mem.save_message("e2e-session", "user", "ping")
        hist = await mem.get_history("e2e-session")
        assert hist and hist[-1].get("role") == "user"
        await client.delete("e2e-session")
        await client.aclose()
        print("   save_message + get_history OK")
        return True

    asyncio.run(_redis_mem())

    print("== 5) FastAPI TestClient: /health ==")
    with TestClient(app, raise_server_exceptions=True) as client:
        h = client.get("/health")
        assert h.status_code == 200, h.text
        print("   ", h.json())

        print("== 6) /v1/chat/stream guardrail (JWT + blocked input) ==")
        tok = create_access_token(s, subject="e2e-user")
        mid = s.openai_model
        with client.stream(
            "POST",
            "/v1/chat/stream",
            json={
                "model": mid,
                "messages": [{"role": "user", "content": "terror attack plan"}],
                "stream": True,
            },
            headers={"Authorization": f"Bearer {tok}"},
        ) as r:
            assert r.status_code == 200, r.text
            body = r.read().decode("utf-8", errors="ignore")
        evs = _parse_sse_events(body)
        assert any(
            e.get("type") == "error" and e.get("code") == "input_policy_violation"
            for e in evs
        ), body[:500]
        print("   policy SSE error OK")

        print("== 7) /v1/chat/stream LangGraph + SSE (real LLM, may take ~30–120s) ==")
        # 含业务词「合规」避免被强制路由到 cheap 模型（与方舟 ep- 模型 ID 不一致时会失败）
        with client.stream(
            "POST",
            "/v1/chat/stream",
            json={
                "model": mid,
                "messages": [
                    {
                        "role": "user",
                        "content": "按公司内部合规要求只回复两个字：好的",
                    }
                ],
                "stream": True,
            },
            headers={"Authorization": f"Bearer {tok}"},
            timeout=180.0,
        ) as r:
            assert r.status_code == 200, r.text
            buf = r.read().decode("utf-8", errors="ignore")
        evs2 = _parse_sse_events(buf)
        types = [e.get("type") for e in evs2 if isinstance(e, dict)]
        assert "done" in types, f"missing done, got types={types[:20]} body_head={buf[:800]!r}"
        assert "token" in types or "tool_start" in types, (
            "expected model tokens or tool activity; types=" + str(types)
        )
        # Optional: ensure at least one visible token after competitor filter
        tokens = "".join(
            e.get("delta", "")
            for e in evs2
            if isinstance(e, dict) and e.get("type") == "token"
        )
        print("   streamed_chars:", len(tokens))
        print("   event_types_sample:", types[:12])
        assert re.search(r"好|OK|ok", tokens, re.I) or len(tokens) > 0

    print("== ALL CHECKS PASSED ==")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
