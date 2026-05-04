"""LangChain tools: internal RAG + DuckDuckGo web search."""

from __future__ import annotations

from langchain_core.tools import tool
from duckduckgo_search import DDGS

from core.config import get_settings
from services.rag_service import get_rag_service


@tool
def search_internal_regulations(query: str) -> str:
    """检索「内部知识库」中的片段（向量 + BM25 混合，带超时）。

    知识库包含：用户上传的 PDF/Word、制度与技术文档、论文式长文等。凡用户问到
    「某份文件/论文/PDF 里写了什么」「主要内容、摘要、方法、结论」「依据上传资料」
    「RAG / 知识库里有没有某文档、某英文文件名、某关键词」「文件名里的关键词在文档中如何论述」
    ——**必须先调用本工具**，把用户句中的
    主题词、英文文件名中的关键词、或整句压缩成检索 query 传入，再结合返回片段作答；
    禁止在未检索的情况下仅凭文件名或标题臆测正文。

    涉及公司制度、合规、流程、安全、账号与离职等传统规章话题时，同样优先调用本工具。
    """
    settings = get_settings()
    if not settings.rag_enabled:
        return "（知识库检索已关闭。）"
    rag = get_rag_service()
    return rag.format_context_timed(
        query,
        top_k=max(1, settings.rag_top_k_tool),
        timeout_seconds=float(settings.rag_tool_timeout_seconds),
        bm25_only=False,
        max_chars=12_000,
    )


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
