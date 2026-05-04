"""LangGraph agent DAG with LiteLLM-backed chat models (multi-tenant gateway)."""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Annotated, Any

from langchain_core.messages import AIMessage, BaseMessage, HumanMessage, SystemMessage
from langchain_litellm import ChatLiteLLM
from langgraph.graph import END, START, StateGraph
from langgraph.graph.message import add_messages
from langgraph.prebuilt import ToolNode
from typing_extensions import NotRequired, TypedDict

from core.config import Settings, get_settings
from core.escalation import EscalationException
from services.rag_router import rag_prefetch_should_trigger
from services.rag_service import get_rag_service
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
    rag_context_preamble: NotRequired[str | None]
    rag_preamble_used: NotRequired[bool]
    rag_retry_round: NotRequired[int]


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


def _aimessage_plain_text(msg: AIMessage) -> str:
    c = msg.content
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts: list[str] = []
        for block in c:
            if isinstance(block, dict) and str(block.get("type", "")).lower() == "text":
                parts.append(str(block.get("text") or ""))
            elif isinstance(block, str):
                parts.append(block)
        return "\n".join(parts)
    return str(c or "")


def _user_query_suggests_internal_doc(question: str, settings: Settings) -> bool:
    """Heuristic: user likely expects grounded content from the knowledge base."""
    q = (question or "").strip()
    if not q:
        return False
    ql = q.lower()
    quick = (
        "pdf",
        "论文",
        "文档",
        "上传",
        "知识库",
        "主要内容",
        "摘要",
        "这篇",
        "这份",
        "全文",
        "依据",
        "里面",
        "讲了什么",
        "写了什么",
        "根据资料",
        "章节",
        "条款",
        "rag",
        "数据库",
        "有没有",
        "是否存在",
        "相关内容",
        "向量",
        "入库",
    )
    if any(m in q or m.lower() in ql for m in quick):
        return True
    kws = [
        k.strip()
        for k in (settings.rag_heuristic_keywords or "").replace("，", ",").split(",")
        if k.strip()
    ]
    return any(kw in q for kw in kws)


def _reply_suggests_missing_grounding(text: str) -> bool:
    """Heuristic: model admits it did not read internal / uploaded material."""
    t = (text or "").strip()
    if not t:
        return True
    needles = (
        "未检索到",
        "公开网络",
        "没有找到",
        "无法获取",
        "仅凭标题",
        "字面含义",
        "基于标题",
        "根据标题",
        "没有访问",
        "未能读取",
        "没有具体",
        "缺少具体",
        "infer",
        "推断",
        "no official",
        "could not find",
        "couldn't find",
        "not been able to find",
        "unable to find",
        "did not find",
        "based on the title",
        "based solely on",
    )
    if any(n in t for n in needles):
        return True
    if re.search(r"(未找到|找不到).{0,20}(论文|文档|原文|全文|内容)", t):
        return True
    if "网络" in t and ("未" in t or "没有" in t or "无" in t) and (
        "检索" in t or "找到" in t or "资料" in t
    ):
        return True
    return False


def _is_extremely_angry_text(text: str) -> bool:
    t = text.strip()
    if not t:
        return False
    if any(m in t for m in _EXTREME_MARKERS):
        return True
    if re.search(r"(草泥马|操你|去死|弄死你)", t):
        return True
    return False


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
    litellm_user: str,
) -> object:
    tools = list_agent_tools()
    base = base_url.strip() if base_url else None
    key = api_key.strip() if api_key else None
    model_kw: dict[str, Any] = {}
    u = (litellm_user or "").strip()[:256]
    if u:
        model_kw["user"] = u
    llm = ChatLiteLLM(
        model=lite_model,
        api_key=key,
        api_base=base,
        temperature=temperature,
        streaming=streaming,
        model_kwargs=model_kw,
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

    def rag_prefetch_node(state: AgentState) -> dict[str, Any]:
        """Light timed RAG before the main LLM when ``rag_route_mode=prefetch``."""
        s = get_settings()
        if not s.rag_enabled or s.rag_route_mode != "prefetch":
            return {}
        query = _last_user_plain_text(state["messages"])
        if not rag_prefetch_should_trigger(query, s):
            return {}
        try:
            rag = get_rag_service()
            ctx = rag.format_context_timed(
                query,
                top_k=max(1, s.rag_top_k_prefetch),
                timeout_seconds=float(s.rag_retrieve_timeout_seconds),
                bm25_only=bool(s.rag_bm25_only_when_prefetch),
                max_chars=max(200, int(s.rag_prefetch_max_chars)),
            )
        except Exception:
            return {}
        if not (ctx or "").strip():
            return {}
        preamble = (
            "以下片段来自内部检索（有超时与条数限制），请结合用户问题使用；"
            "若与用户问题无关请忽略。\n\n" + ctx.strip()
        )
        cap = max(200, int(s.rag_prefetch_max_chars)) + 200
        if len(preamble) > cap:
            preamble = preamble[:cap] + "…"
        return {"rag_context_preamble": preamble, "rag_preamble_used": False}

    def llm_node(state: AgentState) -> dict[str, Any]:
        msgs = _litellm_safe_messages(state["messages"])
        preamble = (state.get("rag_context_preamble") or "").strip()
        used = bool(state.get("rag_preamble_used"))
        extra: dict[str, Any] = {}
        if preamble and not used:
            msgs = [SystemMessage(content=preamble)] + msgs
            extra["rag_preamble_used"] = True
        reply = llm.invoke(msgs)
        return {"messages": [reply], **extra}

    tool_node = ToolNode(tools)

    def rag_backfill_node(state: AgentState) -> dict[str, Any]:
        s = get_settings()
        if not s.rag_enabled:
            return {"rag_retry_round": 1}
        q = _last_user_plain_text(state["messages"])
        try:
            rag = get_rag_service()
            ctx = rag.format_context_timed(
                q,
                top_k=max(1, s.rag_top_k_tool),
                timeout_seconds=float(s.rag_tool_timeout_seconds),
                bm25_only=False,
                max_chars=min(28_000, max(8000, int(s.rag_prefetch_max_chars) * 12)),
            )
        except Exception:
            ctx = ""
        ctx = (ctx or "").strip()
        if ctx:
            block = (
                "【系统自动知识库检索】上一轮回答缺少可引用的正文依据，以下为检索片段；"
                "请根据用户上一问与这些片段重新完整作答；若仍无关请明确说明检索未命中。\n\n"
                + ctx
            )
            cap = 24_000
            if len(block) > cap:
                block = block[: cap - 1] + "…"
            return {
                "messages": [SystemMessage(content=block)],
                "rag_retry_round": 1,
            }
        note = (
            "【系统自动知识库检索】未在知识库中找到与当前问题明显相关的片段；"
            "请据此向用户简要说明，并避免编造正文。"
        )
        return {"messages": [SystemMessage(content=note)], "rag_retry_round": 1}

    def route_after_llm(state: AgentState):
        last = state["messages"][-1]
        if isinstance(last, AIMessage) and last.tool_calls:
            return "tool"
        s = get_settings()
        if not s.rag_enabled or not s.rag_auto_retry_retrieve:
            return END
        if int(state.get("rag_retry_round") or 0) >= 1:
            return END
        if not isinstance(last, AIMessage):
            return END
        q = _last_user_plain_text(state["messages"])
        if not _user_query_suggests_internal_doc(q, s):
            return END
        body = _aimessage_plain_text(last)
        if not _reply_suggests_missing_grounding(body):
            return END
        return "rag_backfill"

    graph = StateGraph(AgentState)
    graph.add_node("sop", sop_node)
    graph.add_node("rag_prefetch", rag_prefetch_node)
    graph.add_node("llm", llm_node)
    graph.add_node("rag_backfill", rag_backfill_node)
    graph.add_node("tool", tool_node)
    graph.add_edge(START, "sop")
    graph.add_edge("sop", "rag_prefetch")
    graph.add_edge("rag_prefetch", "llm")
    graph.add_conditional_edges(
        "llm",
        route_after_llm,
        {"tool": "tool", "rag_backfill": "rag_backfill", END: END},
    )
    graph.add_edge("rag_backfill", "llm")
    graph.add_edge("tool", "llm")
    return graph.compile()


def get_compiled_agent_graph(
    settings: Settings,
    *,
    lite_model: str,
    temperature: float | None = None,
    streaming: bool = True,
    litellm_user: str | None = None,
):
    """Compile graph for a resolved LiteLLM model id (cached per key/base/model/temp/streaming).

    Webhook / 同步 ``invoke`` 路径请传 ``streaming=False``，否则部分 LiteLLM 模型在
    非流式调用下可能得到空的 ``AIMessage.content``，导致飞书侧无可见回复。

    ``litellm_user`` 会写入 OpenAI 兼容请求的 ``user`` 字段，便于 LiteLLM 网关缓存
    按会话区分；与 Nexus 业务层 ``response_cache`` 策略不同。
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
    u = (litellm_user or "").strip()[:256]
    return _compile_agent_graph(lm, key, bu, t_round, streaming, u)
