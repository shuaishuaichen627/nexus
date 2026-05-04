"""Regression: 拼团-related user phrasing should prefetch + hybrid recall (no Feishu)."""

from __future__ import annotations

import pytest

from core.config import Settings
from services.rag_router import rag_prefetch_should_trigger
from services.rag_service import RAGService, reset_rag_service_for_tests


USER_PHRASE = "向量数据库中有没有关于拼团系统的内容"


@pytest.fixture(autouse=True)
def _reset_singleton() -> None:
    reset_rag_service_for_tests()
    yield
    reset_rag_service_for_tests()


def test_prefetch_triggers_on_user_phrase_with_you_meiyou_keyword() -> None:
    """与默认启发词一致：句中含「有没有」须触发 prefetch 门。"""
    s = Settings.model_construct(
        rag_enabled=True,
        rag_route_mode="prefetch",
        rag_prefetch_trigger="heuristic",
        rag_heuristic_keywords="规章,有没有,知识库",
    )
    assert rag_prefetch_should_trigger(USER_PHRASE, s) is True


def test_hybrid_search_recalls_pin_tuan_chunk(tmp_path) -> None:
    s = Settings.model_construct(
        rag_enabled=True,
        rag_route_mode="prefetch",
        rag_prefetch_trigger="heuristic",
        rag_embedding_provider="chroma_default",
        rag_chroma_persist_dir=str(tmp_path / "chroma_pin_tuan_test"),
        rag_collection_name="nexus_knowledge_pin_tuan_test",
        rag_heuristic_keywords="有没有",
        rag_retrieve_timeout_seconds=5.0,
        rag_top_k_prefetch=5,
        rag_prefetch_max_chars=2000,
        rag_bm25_only_when_prefetch=False,
    )
    rag = RAGService(s)
    rag.upsert_child_documents(
        [
            (
                "pin-case-1",
                "本文描述拼团系统的试算、下单与结算流程，供面试准备。",
                {
                    "parent_id": "pin-p0",
                    "parent_text": "拼团系统章节摘要",
                    "document_id": "doctest-pin",
                    "chunk_role": "child",
                },
            )
        ],
        reload_lexical=True,
    )
    hits = rag.hybrid_search("拼团系统", top_k=8)
    assert hits, "expected at least one hybrid hit"
    assert any("拼团" in (h.get("text") or "") for h in hits)

    ctx = rag.format_context_timed(
        USER_PHRASE,
        top_k=5,
        timeout_seconds=5.0,
        bm25_only=False,
        max_chars=2000,
    )
    assert "拼团" in (ctx or ""), "prefetch-style context should mention 拼团"
