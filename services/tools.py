"""LangChain tools: internal RAG + DuckDuckGo web search."""

from __future__ import annotations

from langchain_core.tools import tool
from duckduckgo_search import DDGS

from services.rag_service import get_rag_service


@tool
def search_internal_regulations(query: str) -> str:
    """查询公司内部规章、合规条款与制度说明（基于向量+BM25混合检索）。"""
    rag = get_rag_service()
    return rag.format_context(query, top_k=5)


@tool
def search_web(query: str) -> str:
    """使用 DuckDuckGo 检索互联网公开信息（新闻、文档、网页摘要）。"""
    with DDGS() as ddgs:
        rows = list(ddgs.text(query, max_results=5))
    if not rows:
        return "（无公开检索结果）"
    lines: list[str] = []
    for r in rows:
        title = str(r.get("title") or "")
        body = str(r.get("body") or "")
        href = str(r.get("href") or "")
        lines.append(f"- {title}: {body} ({href})")
    return "\n".join(lines)


def list_agent_tools():
    """Tools bound to the decision agent."""
    return [search_internal_regulations, search_web]
