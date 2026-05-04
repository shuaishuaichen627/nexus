"""Map OpenAI-style chat messages to LangChain `BaseMessage` objects."""

from __future__ import annotations

import json
from typing import Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage, ToolMessage

from models.chat_openai import ChatCompletionMessageParam


def normalize_openai_content(content: Any) -> str:
    """Flatten `content` to plain text for routing / guardrails."""
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, dict):
                t = block.get("type")
                if t == "text":
                    parts.append(str(block.get("text") or ""))
                elif t in ("image_url", "input_audio", "file"):
                    parts.append(f"[{t}]")
                else:
                    parts.append(str(block))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)
    return str(content)


def _tool_calls_to_lc(openai_calls: list[Any]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for call in openai_calls or []:
        if not isinstance(call, dict):
            continue
        fn = call.get("function") if isinstance(call.get("function"), dict) else {}
        name = str(fn.get("name") or "")
        tid = str(call.get("id") or "")
        raw_args = fn.get("arguments", "{}")
        if isinstance(raw_args, str):
            try:
                args = json.loads(raw_args) if raw_args.strip() else {}
            except json.JSONDecodeError:
                args = {"_raw": raw_args}
        elif isinstance(raw_args, dict):
            args = raw_args
        else:
            args = {"_raw": raw_args}
        out.append({"name": name, "args": args, "id": tid, "type": "tool_call"})
    return out


def openai_messages_to_lc(messages: list[ChatCompletionMessageParam]) -> list[BaseMessage]:
    """Best-effort conversion for agent runs (system/user/assistant/tool)."""
    out: list[BaseMessage] = []
    for m in messages:
        role = (m.role or "").strip().lower()
        text = normalize_openai_content(m.content)
        if role in ("system", "developer"):
            out.append(SystemMessage(content=text))
        if role == "user":
            if m.name:
                out.append(HumanMessage(content=text, name=m.name))
            else:
                out.append(HumanMessage(content=text))
        elif role == "assistant":
            tc = _tool_calls_to_lc(m.tool_calls or [])
            out.append(
                AIMessage(
                    content=text,
                    tool_calls=tc if tc else None,
                    name=m.name or None,
                )
            )
        elif role == "tool":
            tid = (m.tool_call_id or "").strip()
            if not tid:
                raise ValueError("tool messages require tool_call_id")
            out.append(ToolMessage(content=text, tool_call_id=tid, name=m.name))
        else:
            raise ValueError(f"unsupported message role: {m.role!r}")
    return out


def last_user_text(messages: list[ChatCompletionMessageParam]) -> str:
    """Last user turn content (normalized), for routing and guardrails."""
    for m in reversed(messages):
        if (m.role or "").strip().lower() == "user":
            return normalize_openai_content(m.content).strip()
    return ""
