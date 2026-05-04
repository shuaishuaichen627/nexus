"""LangGraph agent DAG with LiteLLM-backed chat models (multi-tenant gateway)."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Annotated, Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_litellm import ChatLiteLLM
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import NotRequired, TypedDict

from core.config import Settings
from core.escalation import EscalationException
from services.tools import list_agent_tools


def _normalize_litellm_model(
    model: str, api_base: str | None, *, skip_provider_prefix: bool
) -> str:
    """
    LiteLLM ``completion()`` must resolve a provider; bare names like ``nexus-chat``
    with a custom ``api_base`` (e.g. local LiteLLM proxy) require ``openai/<logical>`` so
    the client uses the OpenAI-compatible adapter while the proxy still receives the
    logical model id.

    ``litellm_skip_provider_prefix`` only applies when **no** custom ``api_base`` is set
    (official OpenAI or env-default routing).
    """
    m = (model or "").strip()
    if not m:
        return m
    if "/" in m:
        return m
    if api_base and str(api_base).strip():
        return f"openai/{m}"
    if skip_provider_prefix:
        return m
    return m


class AgentState(TypedDict):
    """Agent state: messages + optional SOP fields for CS workflow."""

    messages: Annotated[list[BaseMessage], add_messages]
    order_id: NotRequired[str | None]
    user_sentiment: NotRequired[str | None]


_EXTREME_MARKERS = (
    "极其愤怒",
    "气炸了",
    "投诉到底",
    "垃圾服务",
    "黑心",
    "法院见",
    "你们全是骗子",
    "杀了你",
)


def _last_user_plain_text(messages: list[BaseMessage]) -> str:
    for m in reversed(messages):
        if isinstance(m, HumanMessage):
            c = m.content
            if isinstance(c, str):
                return c
            if isinstance(c, list):
                parts: list[str] = []
                for block in c:
                    if isinstance(block, dict) and block.get("type") == "text":
                        parts.append(str(block.get("text") or ""))
                return "\n".join(parts)
            return str(c or "")
    return ""


def _is_extremely_angry_text(text: str) -> bool:
    t = text.strip()
    if not t:
        return False
    if any(m in t for m in _EXTREME_MARKERS):
        return True
    if re.search(r"(草泥马|操你|去死|弄死你)", t):
        return True
    return False


def _route_after_llm(state: AgentState):
    last = state["messages"][-1]
    if isinstance(last, AIMessage) and last.tool_calls:
        return "tool"
    return END


_UNSUPPORTED_MSG_BLOCK_TYPES = frozenset({"thinking", "reasoning"})


def _litellm_safe_messages(messages: list[BaseMessage]) -> list[BaseMessage]:
    """Drop ``thinking`` / ``reasoning`` parts from multimodal assistant content.

    Router 后的模型可能在 assistant 消息里带上 ``type: thinking``；下一轮再经
    LiteLLM 打到仅支持 ``text`` / ``image_url`` 的 OpenAI 兼容接口时会 400。
    """
    out: list[BaseMessage] = []
    for m in messages:
        content = getattr(m, "content", None)
        if not isinstance(content, list):
            out.append(m)
            continue
        filtered = [
            block
            for block in content
            if not (
                isinstance(block, dict)
                and str(block.get("type", "")).lower() in _UNSUPPORTED_MSG_BLOCK_TYPES
            )
        ]
        if len(filtered) == len(content):
            out.append(m)
            continue
        new_content: str | list[Any] = filtered if filtered else ""
        out.append(m.model_copy(update={"content": new_content}))
    return out


@lru_cache(maxsize=256)
def _compile_agent_graph(
    lite_model: str,
    api_key: str,
    base_url: str,
    temperature: float,
    streaming: bool,
) -> object:
    tools = list_agent_tools()
    base = base_url.strip() if base_url else None
    key = api_key.strip() if api_key else None
    llm = ChatLiteLLM(
        model=lite_model,
        api_key=key,
        api_base=base,
        temperature=temperature,
        streaming=streaming,
    ).bind_tools(tools)

    def sop_node(state: AgentState) -> dict[str, Any]:
        explicit = (state.get("user_sentiment") or "").strip().lower()
        if explicit in ("extremely_angry", "极其愤怒"):
            raise EscalationException(explicit or "extremely_angry")
        text = _last_user_plain_text(state["messages"])
        if _is_extremely_angry_text(text):
            raise EscalationException("inferred_extreme_anger")
        inferred = "neutral"
        if any(w in text for w in ("不满", "差评", "失望", "生气")):
            inferred = "concerned"
        sent = explicit or inferred
        return {"user_sentiment": sent}

    def llm_node(state: AgentState) -> dict[str, list[BaseMessage]]:
        reply = llm.invoke(_litellm_safe_messages(state["messages"]))
        return {"messages": [reply]}

    tool_node = ToolNode(tools)

    graph = StateGraph(AgentState)
    graph.add_node("sop", sop_node)
    graph.add_node("llm", llm_node)
    graph.add_node("tool", tool_node)
    graph.add_edge(START, "sop")
    graph.add_edge("sop", "llm")
    graph.add_conditional_edges(
        "llm",
        _route_after_llm,
        {"tool": "tool", END: END},
    )
    graph.add_edge("tool", "llm")
    return graph.compile()


def get_compiled_agent_graph(
    settings: Settings,
    *,
    lite_model: str,
    temperature: float | None = None,
    streaming: bool = True,
):
    """Compile graph for a resolved LiteLLM model id (cached per key/base/model/temp/streaming).

    Webhook / 同步 ``invoke`` 路径请传 ``streaming=False``，否则部分 LiteLLM 模型在
    非流式调用下可能得到空的 ``AIMessage.content``，导致飞书侧无可见回复。
    """
    key = (
        settings.openai_api_key.get_secret_value()
        if settings.openai_api_key is not None
        else ""
    )
    bu = (settings.openai_base_url or "").strip()
    t = float(temperature) if temperature is not None else 0.0
    t_round = round(max(0.0, min(2.0, t)), 2)
    lm = _normalize_litellm_model(
        lite_model,
        bu or None,
        skip_provider_prefix=settings.litellm_skip_provider_prefix,
    )
    return _compile_agent_graph(lm, key, bu, t_round, streaming)
