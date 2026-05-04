"""RAG prefetch heuristic gate."""

from __future__ import annotations

from core.config import Settings
from services.rag_router import rag_prefetch_should_trigger


def test_prefetch_heuristic_keywords() -> None:
    s = Settings.model_construct(
        rag_enabled=True,
        rag_route_mode="prefetch",
        rag_prefetch_trigger="heuristic",
        rag_heuristic_keywords="规章,查询",
    )
    assert rag_prefetch_should_trigger("公司规章怎么说？", s) is True
    assert rag_prefetch_should_trigger("今天天气", s) is False


def test_prefetch_always() -> None:
    s = Settings.model_construct(
        rag_enabled=True,
        rag_route_mode="prefetch",
        rag_prefetch_trigger="always",
        rag_heuristic_keywords="x",
    )
    assert rag_prefetch_should_trigger("hi", s) is True


def test_disabled_route() -> None:
    s = Settings.model_construct(
        rag_enabled=True,
        rag_route_mode="llm_tools_only",
        rag_prefetch_trigger="always",
    )
    assert rag_prefetch_should_trigger("规章", s) is False


def test_heuristic_triggers_doc_content_phrases() -> None:
    """Uploaded-doc style questions should match expanded default keyword set intent."""
    s = Settings.model_construct(
        rag_enabled=True,
        rag_route_mode="prefetch",
        rag_prefetch_trigger="heuristic",
        rag_heuristic_keywords="主要内容,PDF",
    )
    assert rag_prefetch_should_trigger("某论文PDF主要内容是什么", s) is True
