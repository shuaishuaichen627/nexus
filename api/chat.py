"""Streaming chat over LangGraph with JWT + SSE (OpenAI-compatible request body)."""

from __future__ import annotations

import asyncio
import json
import time
from collections.abc import AsyncIterator
from typing import Any

from fastapi import APIRouter
from fastapi.responses import JSONResponse, StreamingResponse
from langchain_core.messages import BaseMessage

from api.deps import RateLimitedSubjectDep, SettingsDep
from core.escalation import ESCALATION_USER_MESSAGE, EscalationException
from core.guardrails import filter_competitor_terms, input_blocked_reason
from models.chat_openai import ChatCompletionRequest
from services.agent_graph import get_compiled_agent_graph
from services.audit import append_audit_async
from services.intent_router import resolve_effective_model
from services.message_adapters import last_user_text, openai_messages_to_lc
from services.response_cache import (
    store_cached_answer_sync,
    try_get_cached_answer_sync,
)
from services.response_cache_dehydrate import (
    lc_messages_to_context_blob,
    sync_resolve_response_cache_question_key,
)

router = APIRouter(prefix="/v1", tags=["chat"])

_SSE_HEADERS = {
    "Cache-Control": "no-cache",
    "Connection": "keep-alive",
    "X-Accel-Buffering": "no",
}


def _openai_error_json(
    status_code: int, message: str, err_type: str, code: str | None = None
) -> JSONResponse:
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": message,
                "type": err_type,
                "param": None,
                "code": code,
            }
        },
    )


def _format_sse(payload: dict[str, Any], *, event: str | None = None) -> str:
    lines: list[str] = []
    if event:
        lines.append(f"event: {event}")
    lines.append(f"data: {json.dumps(payload, ensure_ascii=False)}")
    lines.append("")
    lines.append("")
    return "\n".join(lines)


def _extract_chunk_text(chunk: Any) -> str:
    content = getattr(chunk, "content", "")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                if block.get("type") == "text":
                    parts.append(str(block.get("text") or ""))
            elif isinstance(block, str):
                parts.append(block)
        return "".join(parts)
    return str(content or "")


def _rough_in_tokens_from_lc(messages: list[BaseMessage]) -> int:
    total = 0
    for m in messages:
        c = getattr(m, "content", "") or ""
        if isinstance(c, str):
            total += len(c)
        else:
            total += len(str(c))
    return max(1, total // 3)


async def _stream_langgraph_events(
    *,
    lc_messages: list,
    subject: str,
    settings,
    lite_model: str,
    temperature: float | None,
    last_user_text_for_guard: str,
    audit_stats: dict[str, Any],
    litellm_user: str | None,
) -> AsyncIterator[str]:
    reason = input_blocked_reason(last_user_text_for_guard)
    if reason:
        yield _format_sse(
            {"type": "error", "code": reason, "message": "输入未通过安全策略校验"},
            event="error",
        )
        yield _format_sse({"type": "done"}, event="done")
        return

    graph = get_compiled_agent_graph(
        settings,
        lite_model=lite_model,
        temperature=temperature,
        litellm_user=litellm_user,
    )
    initial: dict[str, Any] = {"messages": lc_messages}
    config: dict[str, Any] = {"configurable": {"thread_id": subject}}

    try:
        async for ev in graph.astream_events(initial, config=config, version="v2"):
            et = ev.get("event")
            if et == "on_chat_model_stream":
                chunk = ev.get("data", {}).get("chunk")
                delta = filter_competitor_terms(_extract_chunk_text(chunk))
                if delta:
                    audit_stats["out_chars"] = audit_stats.get("out_chars", 0) + len(delta)
                    audit_stats["assistant_text"] = (
                        audit_stats.get("assistant_text", "") + delta
                    )
                    yield _format_sse({"type": "token", "delta": delta}, event="token")
            elif et == "on_tool_start":
                audit_stats["tool_used"] = True
                data = ev.get("data") or {}
                name = ev.get("name") or data.get("name")
                tool_input = data.get("input")
                yield _format_sse(
                    {
                        "type": "tool_start",
                        "name": name,
                        "input": tool_input,
                    },
                    event="tool_start",
                )
            elif et == "on_tool_end":
                data = ev.get("data") or {}
                name = ev.get("name") or data.get("name")
                output = data.get("output")
                if output is not None and not isinstance(
                    output, (str, int, float, bool, type(None))
                ):
                    try:
                        output = str(output)
                    except Exception:  # pragma: no cover
                        output = None
                out_text = (
                    filter_competitor_terms(str(output))
                    if output is not None
                    else None
                )
                yield _format_sse(
                    {"type": "tool_end", "name": name, "output": out_text},
                    event="tool_end",
                )
    except EscalationException:
        yield _format_sse(
            {
                "type": "escalation",
                "code": "human_handoff",
                "message": ESCALATION_USER_MESSAGE,
            },
            event="escalation",
        )
        yield _format_sse({"type": "done"}, event="done")
        return

    yield _format_sse({"type": "done"}, event="done")


@router.post("/chat/stream")
async def chat_stream(
    body: ChatCompletionRequest,
    subject: RateLimitedSubjectDep,
    settings: SettingsDep,
):
    """
    JWT + Redis 限流；请求体兼容 OpenAI `POST /v1/chat/completions`；
    响应仍为 Nexus SSE（`event` + `data` JSON）。
    """
    if not body.stream:
        return _openai_error_json(
            400,
            "This endpoint only supports streaming; set stream=true.",
            "invalid_request_error",
            "stream_required",
        )
    if not body.messages:
        return _openai_error_json(
            400,
            "messages must be a non-empty array.",
            "invalid_request_error",
            "empty_messages",
        )

    try:
        lc_messages = openai_messages_to_lc(body.messages)
    except ValueError as e:
        return _openai_error_json(
            400,
            str(e),
            "invalid_request_error",
            "invalid_messages",
        )

    last_u = last_user_text(body.messages)
    effective = resolve_effective_model(
        requested_model=body.model,
        messages=body.messages,
        settings=settings,
    )

    async def gen():
        t0 = time.perf_counter()
        audit_stats: dict[str, Any] = {
            "out_chars": 0,
            "tool_used": False,
            "assistant_text": "",
        }
        chat_id = (body.nexus_chat_id or "").strip() or f"sub:{subject}"
        hit_cache = False
        cache_key_fingerprint: str | None = None
        try:
            if settings.response_cache_enabled and last_u.strip():
                blob = await asyncio.to_thread(
                    lc_messages_to_context_blob,
                    lc_messages,
                    settings.response_cache_dehydrate_max_context_chars,
                )
                cache_key_fingerprint = await asyncio.to_thread(
                    sync_resolve_response_cache_question_key,
                    settings,
                    last_user_text=last_u,
                    context_blob=blob,
                )
            if (
                not input_blocked_reason(last_u)
                and cache_key_fingerprint is not None
            ):
                cached = await asyncio.to_thread(
                    try_get_cached_answer_sync,
                    settings,
                    "http",
                    chat_id,
                    cache_key_fingerprint,
                )
                if cached:
                    hit_cache = True
                    filtered = filter_competitor_terms(cached)
                    audit_stats["out_chars"] = len(filtered)
                    for i in range(0, len(filtered), 64):
                        chunk = filtered[i : i + 64]
                        yield _format_sse({"type": "token", "delta": chunk}, event="token")
                    yield _format_sse({"type": "done"}, event="done")

            if not hit_cache:
                async for line in _stream_langgraph_events(
                    lc_messages=lc_messages,
                    subject=subject,
                    settings=settings,
                    lite_model=effective,
                    temperature=body.temperature,
                    last_user_text_for_guard=last_u,
                    audit_stats=audit_stats,
                    litellm_user=chat_id,
                ):
                    yield line
        finally:
            duration_ms = int((time.perf_counter() - t0) * 1000)
            in_est = _rough_in_tokens_from_lc(lc_messages)
            out_est = max(0, audit_stats.get("out_chars", 0) // 3)
            audit_row: dict[str, Any] = {
                "event": "chat_stream",
                "path": "/v1/chat/stream",
                "duration_ms": duration_ms,
                "model": effective,
                "estimated_input_tokens": in_est,
                "estimated_output_tokens": out_est,
                "user_sub": subject,
                "response_cache_hit": hit_cache,
            }
            if (
                settings.response_cache_enabled
                and cache_key_fingerprint is not None
                and not hit_cache
                and not audit_stats.get("tool_used")
            ):
                atxt = (audit_stats.get("assistant_text") or "").strip()
                if atxt and "处理时出现异常" not in atxt and "模型未返回" not in atxt:
                    await asyncio.to_thread(
                        store_cached_answer_sync,
                        settings,
                        "http",
                        chat_id,
                        cache_key_fingerprint,
                        atxt,
                    )
            await append_audit_async(settings.audit_log_path, audit_row)

    return StreamingResponse(
        gen(),
        media_type="text/event-stream; charset=utf-8",
        headers=_SSE_HEADERS,
    )
