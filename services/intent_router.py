"""Application-layer intent / cost routing for chat models."""

from __future__ import annotations

from core.config import Settings
from models.chat_openai import ChatCompletionMessageParam
from services.message_adapters import last_user_text


def resolve_effective_model(
    *,
    requested_model: str,
    messages: list[ChatCompletionMessageParam],
    settings: Settings,
) -> str:
    """
    If the latest user query is very short and has no business keywords,
    force a cheap model (e.g. doubao-pro). Otherwise use the client `model`
    (or default `gpt-4o` when missing).
    """
    req = (requested_model or "").strip()
    if not req:
        req = settings.default_chat_model

    if not settings.app_intent_routing_enabled:
        return req

    q = last_user_text(messages)
    if not q:
        return req

    max_chars = max(1, settings.routing_short_max_chars)
    keywords = [
        k.strip()
        for k in settings.routing_business_keywords.replace("，", ",").split(",")
        if k.strip()
    ]
    if len(q) <= max_chars and not any(kw in q for kw in keywords):
        cheap = (settings.routing_cheap_model or "").strip()
        return cheap or "doubao-pro"
    return req
