"""用网关上的小模型把上下文压成一句，仅用于答缓存键（不参与主对话）。"""

from __future__ import annotations

import logging
from typing import Any

import httpx
from langchain_core.messages import BaseMessage

from core.config import Settings
from services.agent_graph import _normalize_litellm_model
from services.response_cache import normalize_question

_log = logging.getLogger(__name__)


def lc_messages_to_context_blob(messages: list[BaseMessage], max_chars: int) -> str:
    """把 LangChain 消息列表压成可读文本，供脱水提示使用。"""
    lines: list[str] = []
    for m in messages[-40:]:
        role = getattr(m, "type", None) or m.__class__.__name__.lower().replace("message", "")
        c = getattr(m, "content", "")
        if isinstance(c, str):
            body = c
        else:
            body = str(c)
        body = (body or "").strip().replace("\n", " ")
        if body:
            lines.append(f"{role}: {body}")
    s = "\n".join(lines)
    return s[:max_chars] if max_chars > 0 else s


def sync_resolve_response_cache_question_key(
    settings: Settings,
    *,
    last_user_text: str,
    context_blob: str,
) -> str:
    """
    返回用于 ``response_cache`` 哈希键的「问题指纹」字符串。
    未启用脱水时 = ``normalize_question(last_user_text)``；
    启用时经网关 ``/v1/chat/completions`` 调小模型生成一句摘要（失败则回退规范化末句）。
    """
    base_last = normalize_question(last_user_text)
    if not settings.response_cache_dehydrate_enabled:
        return base_last
    if not base_last:
        return base_last

    api_key = (
        settings.openai_api_key.get_secret_value()
        if settings.openai_api_key is not None
        else ""
    ).strip()
    base_url = (settings.openai_base_url or "").strip().rstrip("/")
    if not api_key or not base_url:
        _log.warning("response_cache_dehydrate_skipped missing_api_base_or_key")
        return base_last

    model = _normalize_litellm_model(
        (settings.response_cache_dehydrate_model or "").strip(),
        base_url,
        skip_provider_prefix=settings.litellm_skip_provider_prefix,
    )
    if not model:
        return base_last

    url = f"{base_url}/chat/completions"
    ctx = (context_blob or "").strip()
    max_ctx = max(500, int(settings.response_cache_dehydrate_max_context_chars))
    if len(ctx) > max_ctx:
        ctx = ctx[:max_ctx] + "\n…(truncated)"

    system = (
        "你是缓存键生成器。根据下方对话摘录与用户最后一句话，"
        "输出**单独一行**中文：概括用户当前要解决的问题或意图（不超过 80 字）。"
        "不要解释、不要前缀、不要引号。"
    )
    user_block = f"对话摘录：\n{ctx}\n\n用户最后一句：\n{last_user_text.strip()}"

    body: dict[str, Any] = {
        "model": model,
        "messages": [
            {"role": "system", "content": system},
            {"role": "user", "content": user_block},
        ],
        "max_tokens": 120,
        "temperature": 0.0,
    }

    timeout = float(settings.response_cache_dehydrate_timeout_seconds)
    try:
        with httpx.Client(timeout=timeout) as client:
            r = client.post(
                url,
                headers={
                    "Authorization": f"Bearer {api_key}",
                    "Content-Type": "application/json",
                },
                json=body,
            )
            r.raise_for_status()
            data = r.json()
        content = (
            (data.get("choices") or [{}])[0]
            .get("message", {})
            .get("content", "")
        )
        if isinstance(content, list):
            parts: list[str] = []
            for block in content:
                if isinstance(block, dict) and block.get("type") == "text":
                    parts.append(str(block.get("text") or ""))
            content = "".join(parts)
        line = str(content or "").strip().splitlines()[0].strip() if str(content or "").strip() else ""
        if not line:
            return base_last
        out = normalize_question(line)
        if not out:
            return base_last
        _log.info("response_cache_dehydrate_ok fingerprint_len=%s", len(out))
        return out
    except Exception as e:
        _log.warning(
            "response_cache_dehydrate_failed err=%s fallback=normalize_last_user",
            type(e).__name__,
        )
        return base_last
